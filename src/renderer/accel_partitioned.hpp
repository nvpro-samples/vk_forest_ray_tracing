/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

// nvvk::PartitionedAccelerationStructure — header-only helper around
// VK_NV_partitioned_acceleration_structure (PTLAS).
//
// PTLAS organizes top-level instances into N spatial partitions plus one
// global partition (index VK_PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_
// INDEX_GLOBAL_NV). Per-frame work is split into up to three GPU operations:
//
//   1. WRITE_INSTANCE  — populate `instanceWriteInfo` with the instance
//      descriptors that should appear in the AS this frame; the count is
//      driven by compute shaders that fan out per scene-level subsystem
//      (forest / terrain / lights / aircraft / scattered).
//   2. (optional) WRITE_PARTITION_TRANSLATION — set per-partition translation
//      vectors, used when partitions are kept world-relative but the camera
//      moves so that each partition's local origin can shift to keep
//      precision close to the eye.
//   3. (compiled out, see FOREST_PTLAS_UPDATE_PATH below) UPDATE_INSTANCE —
//      re-point the BLAS / hit-group offset of instances that are already
//      resident and did not move, instead of rewriting them.
//
// The operations are pushed via vkCmdBuildPartitionedAccelerationStructures
// using indirect buffers (`operationsInfo` + `operationsCount`).
//
// OMM wiring is orthogonal: instance descriptors here reference BLAS
// addresses that may already have OMMs attached; OMM descriptor build
// happens at BLAS time in buildOmmDescsForGeometry()
// (src/forest/forest_vk_accel.cpp). PTLAS itself is OMM-agnostic.

#include <span>
#include <utility>
#include <vector>

#include <volk.h>

#include "nvvk/check_error.hpp"
#include "nvvk/resource_allocator.hpp"
#include "nvvk/uploader_interface.hpp"


// Opt-in workaround for drivers that require out-of-place PTLAS updates.
// Vulkan permits in-place updates, which avoid allocating a second full-size
// PTLAS. Override to 1 at compile time only when testing such a workaround.
#ifndef VKFOREST_ENABLE_PTLAS_PING_PONG
#define VKFOREST_ENABLE_PTLAS_PING_PONG 0
#endif

// PTLAS update path. Resident instances that keep their partition and
// transform (typically a LOD switch) are refreshed with UPDATE_INSTANCE
// records that re-point BLAS and hit-group offset instead of being rewritten,
// and the build may use the smaller update scratch. Compiled out: the path
// loses the device on hybrid systems, and the forest, its only writer, frees
// a plant's items on every LOD switch, so its `useUpdate` test never holds
// (see forest_6_write_instances). Everything that exists only for it is behind this switch
// (update fields here and in acceleration_structures.*, the UPDATE_INSTANCE
// op slot in Renderer::resetPtlasOpsIfNeeded, ForestVk's update targets and
// the shader branch). ForestVk::recompilePipelines() forwards the value to the
// shader as the macro of the same name; re-validate on the target drivers
// before enabling.
#ifndef FOREST_PTLAS_UPDATE_PATH
#define FOREST_PTLAS_UPDATE_PATH 0
#endif


namespace nvvk {

class PartitionedAccelerationStructure
{
public:
  void init(VkDevice device) { m_device = device; }

  void deinit() { *this = {}; }

  // PTLAS description used to query the build sizes
  struct BuildSizeQuery
  {
    // Total number of instances
    uint32_t instanceCount;
    // Total number of partitions
    uint32_t partitionCount;
    // Maximum number of instances in any given partition
    uint32_t maxInstancesPerPartition;
    // Maximum number of instances in the global partition (index ~0u), which typically holds dynamic objects
    // that cannot easily be organized spatially
    uint32_t maxInstancesInGlobalPartition;
    // Maximum number of instance write records consumed by one indirect
    // build/update. This can exceed instanceCount when multiple subsystems
    // emit removals and replacements in the same frame.
    uint32_t maxInstanceWriteCount{0};
#if FOREST_PTLAS_UPDATE_PATH
    // Maximum number of instance update records consumed by one indirect
    // build/update. Defaults to instanceCount when updates are enabled.
    uint32_t maxInstanceUpdateCount{0};
#endif
    // Maximum number of simultaneous operations to perform on the AS: up to one each for instance writes,
    // partition writes and instance updates (the app passes 3).
    uint32_t maxOperations;
    // Build flags for the acceleration structure
    VkBuildAccelerationStructureFlagsKHR buildFlags = {};
#if FOREST_PTLAS_UPDATE_PATH
    // If true, allow a fast path for updating the BLAS underlying the instances
    bool allowInstanceUpdate{false};
#endif
    // If true, allow using per-partition translation vectors
    bool allowPartitionTranslation{false};
    // Flags for the PTLAS
    VkPartitionedAccelerationStructureFlagsNV ptlasFlags = {VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_FLAGS_NV};
  };


  // Size information for the PTLAS buffers
  struct BuildSizeInfo
  {
    // Buffers for the actual build:
    //   Acceleration structure storage
    VkDeviceSize accelerationStructureSize;
    //   Scratch memory used for AS build
    VkDeviceSize buildScratchSize;
#if FOREST_PTLAS_UPDATE_PATH
    //   (Optional) Scratch memory used for AS update
    VkDeviceSize updateScratchSize;
#endif

    // Auxiliary buffers holding build operations, instance and partition info:
    //   Operations to perform on the AS (write, update of instances and partitions)
    VkDeviceSize operationInfoSize;
    //   Number of operations to perform
    VkDeviceSize operationCountSize;
    //   Instance information to write into the AS
    VkDeviceSize instanceWriteInfoSize;
#if FOREST_PTLAS_UPDATE_PATH
    //   (Optional) Instance update information to update the BLAS of the instances
    VkDeviceSize instanceUpdateInfoSize;
#endif
    //   (Optional) Partition information to write into the AS
    VkDeviceSize partitionWriteInfoSize;
  };


  // Storage of the PTLAS along with its auxiliary buffers
  struct Buffers
  {
    // Buffers for the actual build:
    //   Active acceleration structure storage (latest build destination)
    nvvk::LargeBuffer accelerationStructure;
#if VKFOREST_ENABLE_PTLAS_PING_PONG
    //   Staging/source acceleration structure storage (previous build output)
    nvvk::LargeBuffer accelerationStructurePrevious;
#endif
    //   Scratch memory used for AS build
    nvvk::Buffer buildScratch;
#if FOREST_PTLAS_UPDATE_PATH
    //   (Optional) Scratch memory used for AS update
    nvvk::Buffer updateScratch;
#endif

    // Auxiliary buffers holding build operations, instance and partition info:
    //   Operations to perform on the AS (write, update of instances and partitions)
    nvvk::Buffer operationsInfo;
    //   Number of operations to perform
    nvvk::Buffer operationsCount;
    //   Instance information to write into the partition AS
    nvvk::Buffer instanceWriteInfo;
#if FOREST_PTLAS_UPDATE_PATH
    //   (Optional) Instance update information to update the BLAS of the instances
    nvvk::Buffer instanceUpdateInfo;
#endif
    //   (Optional) Partition information to write into the AS
    nvvk::Buffer partitionWriteInfo;
  };

  // Returns the sizes for the AS itself (storage + scratch) and for every
  // auxiliary buffer the indirect build needs (operations info/count,
  // per-instance write/update info, optional per-partition translation
  // info). Driver-provided sizes go through vkGetPartitionedAcceleration
  // StructuresBuildSizesNV; the indirect-buffer sizes are derived from
  // the worst-case instance/operation counts in the query.
  BuildSizeInfo getBuildSizes(const BuildSizeQuery& buildSizeQuery)
  {

    BuildSizeInfo buildSizes{};

    m_ptlasFlags = buildSizeQuery.ptlasFlags;

    m_inputInfo                = {VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCES_INPUT_NV};
    m_inputInfo.flags          = buildSizeQuery.buildFlags;
    m_inputInfo.instanceCount  = buildSizeQuery.instanceCount;
    m_inputInfo.partitionCount = buildSizeQuery.partitionCount;
    m_inputInfo.maxInstancePerPartitionCount      = buildSizeQuery.maxInstancesPerPartition;
    m_inputInfo.maxInstanceInGlobalPartitionCount = buildSizeQuery.maxInstancesInGlobalPartition;
    m_inputInfo.pNext                             = &m_ptlasFlags;

    VkAccelerationStructureBuildSizesInfoKHR ptlasSizeInfo = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetPartitionedAccelerationStructuresBuildSizesNV(m_device, &m_inputInfo, &ptlasSizeInfo);

    buildSizes.accelerationStructureSize = ptlasSizeInfo.accelerationStructureSize;

    buildSizes.buildScratchSize = ptlasSizeInfo.buildScratchSize;
#if FOREST_PTLAS_UPDATE_PATH
    buildSizes.updateScratchSize = ptlasSizeInfo.updateScratchSize;
#endif
    buildSizes.operationInfoSize = buildSizeQuery.maxOperations * sizeof(VkBuildPartitionedAccelerationStructureIndirectCommandNV);
    buildSizes.operationCountSize = sizeof(uint32_t);
    const uint32_t maxInstanceWriteCount =
        buildSizeQuery.maxInstanceWriteCount != 0 ? buildSizeQuery.maxInstanceWriteCount : buildSizeQuery.instanceCount;
    buildSizes.instanceWriteInfoSize = maxInstanceWriteCount * sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV);
#if FOREST_PTLAS_UPDATE_PATH
    const uint32_t maxInstanceUpdateCount =
        buildSizeQuery.maxInstanceUpdateCount != 0 ? buildSizeQuery.maxInstanceUpdateCount : buildSizeQuery.instanceCount;
    if(buildSizeQuery.allowInstanceUpdate)
    {
      buildSizes.instanceUpdateInfoSize = maxInstanceUpdateCount * sizeof(VkPartitionedAccelerationStructureUpdateInstanceDataNV);
    }
#endif
    if(buildSizeQuery.allowPartitionTranslation)
    {
      buildSizes.partitionWriteInfoSize =
          (buildSizeQuery.partitionCount + 1) * sizeof(VkPartitionedAccelerationStructureWritePartitionTranslationDataNV);
    }
    return buildSizes;
  }


  void setBuffers(const Buffers& buffers)
  {
    m_buffers      = buffers;
    m_hasBuiltOnce = false;
  }


  const Buffers& getBuffers() const { return m_buffers; }

  // Append the instance write records, the optional per-partition translation
  // vectors and the indirect operation list to `uploader` (the operation count
  // is written into `cmd` directly); the caller flushes the uploads before
  // cmdBuild() reads operationsInfo.
  void uploadPtlasData(nvvk::UploaderInterface*                                                  uploader,
                       VkCommandBuffer                                                           cmd,
                       const std::vector<VkPartitionedAccelerationStructureWriteInstanceDataNV>& instances,
                       const std::vector<VkPartitionedAccelerationStructureWritePartitionTranslationDataNV>& partitions = {})
  {
    const uint32_t instanceCount = uint32_t(instances.size());

    uploadBuffer(uploader, m_buffers.instanceWriteInfo, instances);

    if(!partitions.empty())
    {
      uploadBuffer(uploader, m_buffers.partitionWriteInfo, partitions);
    }

    // At most two operations: the instance write, plus an optional partition
    // translation write. Even when instanceCount == 0 the WRITE_INSTANCE op is
    // kept with argCount=0 so the PTLAS build still materializes a valid
    // (empty) AS that later builds (and, with FOREST_PTLAS_UPDATE_PATH,
    // UPDATE_INSTANCE passes) can safely use as source.
    const uint32_t operationCount = partitions.empty() ? 1 : 2;
    vkCmdUpdateBuffer(cmd, m_buffers.operationsCount.buffer, 0, sizeof(uint32_t), &operationCount);

    std::vector<VkBuildPartitionedAccelerationStructureIndirectCommandNV> srcOperations(operationCount);

    // Instance write
    srcOperations[0]                       = {};
    srcOperations[0].opType                = VK_PARTITIONED_ACCELERATION_STRUCTURE_OP_TYPE_WRITE_INSTANCE_NV;
    srcOperations[0].argCount              = instanceCount;
    srcOperations[0].argData.startAddress  = m_buffers.instanceWriteInfo.address;
    srcOperations[0].argData.strideInBytes = sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV);

    if(operationCount > 1)
    {
      // Partition write
      srcOperations[1]          = {};
      srcOperations[1].opType   = VK_PARTITIONED_ACCELERATION_STRUCTURE_OP_TYPE_WRITE_PARTITION_TRANSLATION_NV;
      srcOperations[1].argCount = uint32_t(partitions.size());
      srcOperations[1].argData.startAddress = m_buffers.partitionWriteInfo.address;
      srcOperations[1].argData.strideInBytes = sizeof(VkPartitionedAccelerationStructureWritePartitionTranslationDataNV);
    }
    uploadBuffer(uploader, m_buffers.operationsInfo, srcOperations);
  }

  // Record the PTLAS build/update into `cmd`. The first build has no source;
  // subsequent builds update the PTLAS in place unless the opt-in ping-pong
  // workaround is enabled. With FOREST_PTLAS_UPDATE_PATH, `update` selects the
  // update scratch once the PTLAS has been built once.
#if FOREST_PTLAS_UPDATE_PATH
  void cmdBuild(VkCommandBuffer cmd, bool update = false)
#else
  void cmdBuild(VkCommandBuffer cmd)
#endif
  {
#if VKFOREST_ENABLE_PTLAS_PING_PONG
    if(m_hasBuiltOnce)
    {
      std::swap(m_buffers.accelerationStructure, m_buffers.accelerationStructurePrevious);
    }
#endif

    VkBuildPartitionedAccelerationStructureInfoNV commandInfo = {VK_STRUCTURE_TYPE_BUILD_PARTITIONED_ACCELERATION_STRUCTURE_INFO_NV};
    commandInfo.input = m_inputInfo;
#if VKFOREST_ENABLE_PTLAS_PING_PONG
    commandInfo.srcAccelerationStructureData = m_hasBuiltOnce ? m_buffers.accelerationStructurePrevious.address : 0;
#else
    commandInfo.srcAccelerationStructureData = m_hasBuiltOnce ? m_buffers.accelerationStructure.address : 0;
#endif
    commandInfo.dstAccelerationStructureData = m_buffers.accelerationStructure.address;
#if FOREST_PTLAS_UPDATE_PATH
    const bool canUseUpdateScratch = update && m_hasBuiltOnce && m_buffers.updateScratch.buffer != VK_NULL_HANDLE;
    commandInfo.scratchData = canUseUpdateScratch ? m_buffers.updateScratch.address : m_buffers.buildScratch.address;
#else
    commandInfo.scratchData = m_buffers.buildScratch.address;
#endif
    commandInfo.srcInfos      = m_buffers.operationsInfo.address;
    commandInfo.srcInfosCount = m_buffers.operationsCount.address;

    vkCmdBuildPartitionedAccelerationStructuresNV(cmd, &commandInfo);
    m_hasBuiltOnce = true;
  }

private:
  template <typename T>
  void uploadBuffer(nvvk::UploaderInterface* uploader, const nvvk::Buffer& dst, const std::vector<T>& src)
  {
    if(src.size() > 0 && dst.buffer != VK_NULL_HANDLE)
    {
      NVVK_CHECK(uploader->appendBuffer(dst, 0, std::span(src)));
    }
  }

  // Storage buffers for acceleration structure and auxiliary data
  Buffers m_buffers;
  bool    m_hasBuiltOnce = false;

  // Instance and partition info for AS build
  VkPartitionedAccelerationStructureInstancesInputNV m_inputInfo{VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCES_INPUT_NV};

  VkPartitionedAccelerationStructureFlagsNV m_ptlasFlags = {VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_FLAGS_NV};

  VkDevice m_device = VK_NULL_HANDLE;
};

}  // namespace nvvk
