/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// forest_vk_accel.cpp --- BLAS / micromap construction and OMM bake
// orchestration for ForestVk.  Every ommlod_* call of the OMM bake lives in
// this TU, except the bake-context create / destroy in forest_vk_pipelines.cpp.
//
// Helpers defined here (all members of ForestVk unless noted):
//   - allocateElementScratch          : one shared scratch buffer, sized for the largest build
//   - fillAccelerationStructureBuildData / createElementAccelerationStructures
//   - createOpacityMicromapBuffer     : VkMicromapEXT build (usage histogram, scratch, storage)
//   - buildOmmDescsForGeometry        : ommlod_OmmDesc construction (static)
//   - generateOpacityMicromapData     : thin orchestrator over the OMM bake
//                                       phase helpers below
//   - prepareOmmAllocatorBuffers, appendMicromapGeometryBakeInputs,
//     buildOmmBakeTlas, uploadOmmBakeParams, dispatchOmmBakePasses,
//     finalizeOmmBakeAndReadback     : phase helpers driving one bake call
//   - uploadOpacityMicromapDesc / uploadElementGeometries
//   - readOmmData / writeOmmData      : disk cache
//   - trackGeometryMemory / discardBakingGeometry
//
// Cross-TU helpers this file relies on:
//   - convertGeometryAOStoSOA                   : forest_vk.cpp
//   - buildGeometryTriangleClusters / buildGeometryClusterBlas :
//                                              forest_vk_clusters.cpp
//   - ForestVk::init orchestration            : forest_vk_init.cpp
//
// Invariants:
//   - Every ommlod_* call that can fail is checked; failures propagate by
//     returning false (caller logs and aborts forest init).
//   - On a bake, m_ommSparseDataBuffer is only sized after a non-zero readback from
//     ommDataAllocator; a zero readback is treated as an allocator failure
//     (a 0-byte VkBuffer would crash downstream device-address dereferences
//     without a recoverable error).
//   - buildOmmDescsForGeometry is the only place that builds ommlod_OmmDesc.
//   - Per-geometry modelRadius comes from ommlod_computeBakeInstances and is
//     threaded into ommlod_fillOmmBakeParams; never hard-coded.

#include <cstring>
#include "forest_vk.hpp"
#include "forest_lod_config.h"
#include "accel_buildinfo.hpp"
#include "resources.hpp"
#include "resource_heap_manager.hpp"
#include "scene_vk.hpp"
#include "forest_generator.hpp"
#include "shaders/forest/forest_shaderio.h"
#include "shaders/terrain/stamp_utils.h"
#include "scene.hpp"
#include "cache_stream.hpp"
#include <ommlod.h>
#include <ommlod_gpu_types.h>
#include <ommlod_vk.h>
#include "nvvk/barriers.hpp"
#include "nvvk/commands.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"
#include <cassert>
#include <fstream>
#include <filesystem>
#include <cereal/archives/binary.hpp>
#include <cereal/types/vector.hpp>
#include "shaders/scene/scene_shaderio.h"

// The GLSL readers of the sparse OMM records (shaders/scene/scene_shaderio.h)
// mirror the bake shader's packing constants; keep the two in lock step.
static_assert(scene_shaderio::OMM_SPARSE_NORMAL_BITS == OMMLOD_SPARSE_NORMAL_BITS);
static_assert(scene_shaderio::OMM_SPARSE_NORMAL_MASK == OMMLOD_SPARSE_NORMAL_MASK);
static_assert(scene_shaderio::OMM_SPARSE_MATERIAL_SHIFT == OMMLOD_SPARSE_MATERIAL_SHIFT);
static_assert(scene_shaderio::OMM_SPARSE_UV_MASK == OMMLOD_SPARSE_UV_MASK);
static_assert(scene_shaderio::OMM_SPARSE_UV_V_SHIFT == OMMLOD_SPARSE_UV_V_SHIFT);
static_assert(scene_shaderio::OMM_SPARSE_AO_MASK == OMMLOD_SPARSE_AO_MASK);
static_assert(scene_shaderio::OMM_SPARSE_AO_SHIFT == OMMLOD_SPARSE_AO_SHIFT);
static_assert(scene_shaderio::OMM_SPARSE_AO_SCALE == OMMLOD_SPARSE_AO_SCALE);
// stamp_utils.h decodes plant materials (materialIndex <= -STAMP_MATERIAL_ID_FIRST)
// from the boundary ommlod encodes micromap materials down from.
static_assert(OMMLOD_OMM_MATERIAL_MICROMAP_BASE == uint32_t(-int32_t(STAMP_MATERIAL_ID_FIRST)));
// Kept triangles carry ommlod's opaque index straight into the Vulkan index
// buffer, and the GLSL sparse readers index the buffers ommlod sizes.
static_assert(OMMLOD_OMM_INDEX_FULLY_OPAQUE == uint32_t(VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE_EXT));
static_assert(sizeof(scene_shaderio::OmmSparseData) == sizeof(ommlod_GpuOmmSparseData));
static_assert(sizeof(scene_shaderio::OmmSparseBlock) == sizeof(ommlod_GpuOmmSparseBlock));

// Histogram size for VkMicromapUsageEXT: one bucket per subdivision level the
// 2-state opacity micromap format allows, 0 .. maxOpacity2StateSubdivisionLevel,
// which VK_EXT_opacity_micromap caps at 12. Distinct from
// OMMLOD_BAKE_HISTOGRAM_SIZE (14), the bake library's own array bound.
static constexpr uint32_t kMaxOmm2StateSubdivisionLevel = 12u;
static constexpr uint32_t kOmmSubdivisionLevelCount     = kMaxOmm2StateSubdivisionLevel + 1u;

// ommlod bakes a front and a back target (and params entry) per OMM, interleaved.
static constexpr size_t kOmmBakeFaceCount = 2;
// Bake-space offset between consecutive micromap geometries in the bake TLAS;
// ommlod requires at least 1 + 2 * modelRadius (5 for its radius of 2).
static constexpr float kOmmBakeInstanceSpacing = 8.f;

void ForestVk::allocateElementScratch(Resources&                   res,
                                      const std::vector<uint32_t>& ommGeometryIndices,
                                      const std::vector<uint32_t>& regularGeometryIndices)
{
  if(ommGeometryIndices.empty() && regularGeometryIndices.empty())
  {
    return;
  }
  size_t maxScratchSize = 0;

  {
    AccelerationStructureBuildData blasBuildData;
    fillAccelerationStructureBuildData(res, blasBuildData, ommGeometryIndices);
    maxScratchSize = std::max(maxScratchSize, size_t(blasBuildData.maxScratchSize));
  }

  {
    AccelerationStructureBuildData blasBuildData;
    fillAccelerationStructureBuildData(res, blasBuildData, regularGeometryIndices);
    maxScratchSize = std::max(maxScratchSize, size_t(blasBuildData.maxScratchSize));
  }

  NVVK_CHECK(res.allocator->createBuffer(m_elementScratchBuffer, maxScratchSize,
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                         VMA_MEMORY_USAGE_AUTO, {}, accelScratchAlignment(res)));
  NVVK_DBG_NAME(m_elementScratchBuffer.buffer);
  // Released once the last element BLAS is built (runOpacityMicromapBaking).
  res.memoryTracker.addResource("Plant element BLAS scratch", {MemoryTracker::eDeviceBuffer, maxScratchSize});
}

void ForestVk::fillAccelerationStructureBuildData(Resources&                      res,
                                                  AccelerationStructureBuildData& blasBuildData,
                                                  const std::vector<uint32_t>&    geometryIndices)
{
  size_t geometryCount = geometryIndices.size();

  // BLAS - Storing each primitive in a geometry
  blasBuildData.blasBuildData.reserve(geometryCount);
  blasBuildData.micromapInfos.reserve(geometryCount);

  // Get the build information for all the BLAS
  VkDeviceSize maxScratchSize = 0;
  for(uint32_t p_idx : geometryIndices)
  {
    nvvk::AccelerationStructureBuildData& data = blasBuildData.blasBuildData.emplace_back();
    data.asType                                = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

    nvvk::AccelerationStructureGeometryInfo geometryInfo = {};

    geometryInfo = primitiveToGeometry(m_forest->geometries[p_idx], m_elementGeometries[p_idx].positions.address,
                                       m_elementGeometries[p_idx].triangles.address);

    MicromapUsageRange ommRange = m_geometryOpacityMicromapUsageRanges[p_idx];
    if(ommRange.count)
    {
      VkAccelerationStructureTrianglesOpacityMicromapEXT& micromapInfo = blasBuildData.micromapInfos.emplace_back();

      micromapInfo = VkAccelerationStructureTrianglesOpacityMicromapEXT{
          .sType            = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT,
          .indexType        = VK_INDEX_TYPE_UINT32,
          .indexBuffer      = m_elementGeometries[p_idx].perTriangleOmmIndex.address,
          .indexStride      = sizeof(uint32_t),
          .usageCountsCount = ommRange.count,
          .pUsageCounts     = &m_opacityMicromapUsages[ommRange.start],
          .micromap         = m_micromap,
      };
      geometryInfo.geometry.geometry.triangles.pNext = &micromapInfo;
    }
    data.addGeometry(geometryInfo);


    const VkBuildAccelerationStructureFlagsKHR flags =
        VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR
        | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo = data.finalizeGeometry(res.device, flags);
    maxScratchSize                                    = std::max(maxScratchSize, sizeInfo.buildScratchSize);
  }

  blasBuildData.maxScratchSize = maxScratchSize;
}

void ForestVk::createElementAccelerationStructures(VkCommandBuffer cmd, Resources& res, const std::vector<uint32_t>& geometryIndices)
{
  AccelerationStructureBuildData blasBuildData;
  fillAccelerationStructureBuildData(res, blasBuildData, geometryIndices);

  // Create the acceleration structures
  {
    for(uint32_t gi = 0; gi < geometryIndices.size(); ++gi)
    {
      nvvk::AccelerationStructureBuildData& data  = blasBuildData.blasBuildData[gi];
      uint32_t                              p_idx = geometryIndices[gi];

      NVVK_CHECK(res.allocator->createAcceleration(m_elementAccelerationStructures[p_idx].original, data.makeCreateInfo()));
      NVVK_DBG_NAME(m_elementAccelerationStructures[p_idx].original.accel);
      data.cmdBuildAccelerationStructure(cmd, m_elementAccelerationStructures[p_idx].original.accel,
                                         m_elementScratchBuffer.address);

      if(m_forest->geometries[p_idx].geometryKind == forestgen::eGeometryTriangle
         || m_forest->geometries[p_idx].geometryKind == forestgen::eGeometryHero)
      {
        m_elementAccelerationStructures[p_idx].memTrackerName =
            std::format("Plant element BLAS LOD {}/Geo LOD {}", m_forest->geometries[p_idx].lod,
                        m_forest->geometries[p_idx].geometryLod);
        m_elementAccelerationStructures[p_idx].resourceCategory =
            (m_forest->geometries[p_idx].lod == 0) ? MemoryTracker::eCategoryLod0 : MemoryTracker::eCategoryLod1AndAbove;
      }
      memoryBarrier(cmd);
    }
  }
}

void ForestVk::createOpacityMicromapBuffer(VkCommandBuffer cmd, Resources& res)
{
  if(!m_opacityMicromapDescs.empty())
  {
    std::vector<VkMicromapUsageEXT> usage(kOmmSubdivisionLevelCount,
                                          VkMicromapUsageEXT{.count = 0, .format = VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT});
    for(uint32_t subdivisionLevel = 0; subdivisionLevel < kOmmSubdivisionLevelCount; subdivisionLevel++)
      usage[subdivisionLevel].subdivisionLevel = subdivisionLevel;
    for(const VkMicromapTriangleEXT& desc : m_opacityMicromapDescs)
    {
      usage[desc.subdivisionLevel].count++;
    }

    VkMicromapBuildInfoEXT buildInfo{
        .sType            = VK_STRUCTURE_TYPE_MICROMAP_BUILD_INFO_EXT,
        .type             = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT,
        .flags            = VK_BUILD_MICROMAP_PREFER_FAST_TRACE_BIT_EXT,
        .mode             = VK_BUILD_MICROMAP_MODE_BUILD_EXT,
        .usageCountsCount = (uint32_t)usage.size(),
        .pUsageCounts     = usage.data(),
    };

    VkMicromapBuildSizesInfoEXT sizeInfo{VK_STRUCTURE_TYPE_MICROMAP_BUILD_SIZES_INFO_EXT};
    vkGetMicromapBuildSizesEXT(res.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &sizeInfo);

    // Create the scratch buffer
    NVVK_CHECK(res.allocator->createBuffer(m_ommScratchBuffer, sizeInfo.buildScratchSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                               | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                           VMA_MEMORY_USAGE_AUTO, {}, accelScratchAlignment(res)));
    NVVK_DBG_NAME(m_ommScratchBuffer.buffer);
    res.memoryTracker.addResource("OMM scratch buffer",
                                  {MemoryTracker::eDeviceBuffer, sizeInfo.buildScratchSize, MemoryTracker::eCategoryOmm});

    // Create the result buffer
    NVVK_CHECK(res.allocator->createBuffer(m_ommBuffer, sizeInfo.micromapSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                               | VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT));
    NVVK_DBG_NAME(m_ommBuffer.buffer);
    res.memoryTracker.addResource("OMM storage", {MemoryTracker::eDeviceBuffer, sizeInfo.micromapSize, MemoryTracker::eCategoryOmm});

    VkMicromapCreateInfoEXT createInfo{
        .sType  = VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT,
        .buffer = m_ommBuffer.buffer,
        .size   = sizeInfo.micromapSize,
        .type   = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT,
    };

    NVVK_CHECK(vkCreateMicromapEXT(res.device, &createInfo, nullptr, &m_micromap));

    buildInfo.scratchData.deviceAddress   = m_ommScratchBuffer.address;
    buildInfo.triangleArray.deviceAddress = m_ommDescs.address;
    buildInfo.triangleArrayStride         = sizeof(VkMicromapTriangleEXT);
    buildInfo.data.deviceAddress          = m_ommData.address;
    buildInfo.dstMicromap                 = m_micromap;

    vkCmdBuildMicromapsEXT(cmd, 1u, &buildInfo);
    // The BLAS and CLAS builds read the micromap through the micromap access
    // bits, which only exist in synchronization2.
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                           VK_ACCESS_2_MICROMAP_WRITE_BIT_EXT, VK_ACCESS_2_MICROMAP_READ_BIT_EXT);
    memoryBarrier(cmd);
  }
}

// Fill ommlod_OmmDesc[] from the app's micromap geometry; shared by the
// bake-TLAS setup (appendMicromapGeometryBakeInputs) and uploadOmmBakeParams.
static void buildOmmDescsForGeometry(std::vector<ommlod_OmmDesc>&                        out,
                                     const forestgen::PlantOpacityMicroMapGeometry&      micromapGeometry,
                                     const std::vector<forestgen::PlantOpacityMicroMap>& micromap,
                                     const std::vector<ForestVk::MicromapWriteInfo>&     microMapInfo,
                                     const std::vector<VkMicromapTriangleEXT>&           opacityMicromapDescs,
                                     uint32_t                                            baseMaterialIndex)
{
  size_t numMicromaps = micromapGeometry.micromaps.size();
  out.resize(numMicromaps);
  for(size_t si = 0; si < numMicromaps; ++si)
  {
    uint32_t                               microMapIndex = micromapGeometry.micromaps[si];
    const forestgen::PlantOpacityMicroMap& ommSrc        = micromap[microMapIndex];
    const ForestVk::MicromapWriteInfo&     ommInfo       = microMapInfo[microMapIndex];
    const VkMicromapTriangleEXT&           vkDesc        = opacityMicromapDescs[microMapIndex];

    out[si].subdivisionLevel         = ommInfo.subdivisionLevel;
    out[si].micromapSubdivisionLevel = vkDesc.subdivisionLevel;
    out[si].groupIndex               = ommInfo.group;
    out[si].baseMaterialIndex        = ommInfo.baseMaterialIndex - baseMaterialIndex;
    out[si].geometryTriangleIndex    = ommSrc.geometryTriangleIndex;
    out[si].minDistance              = ommInfo.distanceRange.x;
    out[si].maxDistance              = ommInfo.distanceRange.y;
  }
}


// Cross-phase scratch state for generateOpacityMicromapData(); lives only for
// the duration of one bake call. Carries the buffers and
// CPU-side arrays accumulated across the per-geometry input loop, the
// bake TLAS that the dispatch phase binds, and the per-OMM parameter
// array + histogram driven into ommlod_vk_recordBake.
struct ForestVk::OmmBakeContext
{
  // -------- phase 1: allocator counter --------
  nvvk::Buffer ommDataAllocator;
  nvvk::Buffer ommDataAllocatorReadback;
  // Initial value for the sparse-data allocator counter and the readback
  // landing site once pass 0 finishes.
  std::vector<uint32_t> allocator{0u};

  // -------- phase 2: per-geometry scratch (filled across the loop) --------
  std::vector<nvvk::Buffer> groupData;
  std::vector<nvvk::Buffer> groupOffsetsData;
  std::vector<nvvk::Buffer> perSourceTriangleMaterialBuffer;
  // Per-micromap-geometry first VkAccelerationStructureInstanceKHR slot in
  // the cross-geometry instances[] array; consumed by phase 4 when packing
  // bake params.
  std::vector<uint32_t> firstInstanceIndex;
  // Per-geometry model radius observed by ommlod_computeBakeInstances and
  // threaded through to ommlod_fillOmmBakeParams (defaults to 2.f for
  // geometries we never enter the loop for).
  std::vector<float>                              modelRadii;
  std::vector<VkAccelerationStructureInstanceKHR> instances;
  std::vector<ommlod_GpuOmmTarget>                targets;
  std::vector<uint32_t>                           perMicromapGeometryGroupOffsets;
  std::vector<uint32_t>                           perMicromapGeometryGroupOffsetStart;
  // Running bake-space offset: ommlod_computeBakeInstances advances it by
  // kOmmBakeInstanceSpacing per micromap geometry, one bake-grid cell each.
  float instanceOffset = 0.f;

  // -------- phase 3: bake-TLAS device buffers --------
  nvvk::Buffer                        ommBakingInstancesBuffer;
  nvvk::Buffer                        ommBakingTargetBuffer;
  nvvk::Buffer                        ommPerMicromapGeometryGroupOffsetsBuffer;
  nvvk::Buffer                        ommPerMicromapGeometryGroupOffsetStartBuffer;
  nvvk::TopLevelAccelerationStructure ommBakingTopLevelAS;

  // -------- phase 4: bake parameters --------
  std::vector<ommlod_GpuOmmBakeParams> ommParams;
  uint32_t                             histogram[OMMLOD_BAKE_HISTOGRAM_SIZE] = {};
  nvvk::Buffer                         ommParamsBuffer;
};

void ForestVk::prepareOmmAllocatorBuffers(Resources& res, OmmBakeContext& ctx)
{
  NVVK_CHECK(res.allocator->createBuffer(ctx.ommDataAllocator, std::span(ctx.allocator).size_bytes(),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
  NVVK_CHECK(res.uploader->appendBuffer(ctx.ommDataAllocator, 0, std::span(ctx.allocator)));

  NVVK_CHECK(res.allocator->createBuffer(ctx.ommDataAllocatorReadback, sizeof(uint32_t),
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                                         VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT));
  NVVK_DBG_NAME(ctx.ommDataAllocatorReadback.buffer);
}

// Frees everything the bake dispatch itself consumed (TLAS, instance / target /
// group buffers).  The allocator counter buffers are kept: finalizeOmmBakeAndReadback
// still reads them back after the pass.
void ForestVk::destroyOmmBakeDispatchBuffers(Resources& res, OmmBakeContext& ctx)
{
  res.allocator->destroyAcceleration(ctx.ommBakingTopLevelAS.m_buffers.accelerationStructure);
  res.allocator->destroyBuffer(ctx.ommBakingTopLevelAS.m_buffers.buildScratch);
  res.allocator->destroyBuffer(ctx.ommBakingInstancesBuffer);
  res.allocator->destroyBuffer(ctx.ommBakingTargetBuffer);
  res.allocator->destroyBuffer(ctx.ommPerMicromapGeometryGroupOffsetsBuffer);
  res.allocator->destroyBuffer(ctx.ommPerMicromapGeometryGroupOffsetStartBuffer);
  res.allocator->destroyBuffer(ctx.ommParamsBuffer);

  for(nvvk::Buffer& buf : ctx.groupData)
    res.allocator->destroyBuffer(buf);
  for(nvvk::Buffer& buf : ctx.groupOffsetsData)
    res.allocator->destroyBuffer(buf);
  for(nvvk::Buffer& buf : ctx.perSourceTriangleMaterialBuffer)
    res.allocator->destroyBuffer(buf);
}

void ForestVk::destroyOmmBakeContext(Resources& res, OmmBakeContext& ctx)
{
  destroyOmmBakeDispatchBuffers(res, ctx);
  res.allocator->destroyBuffer(ctx.ommDataAllocator);
  res.allocator->destroyBuffer(ctx.ommDataAllocatorReadback);
}

bool ForestVk::appendMicromapGeometryBakeInputs(Resources& res, OmmBakeContext& ctx, uint32_t mi, uint32_t baseMaterialIndex)
{
  const forestgen::PlantOpacityMicroMapGeometry& micromapGeometry = m_forest->micromapGeometries[mi];
  const forestgen::PlantElementGeometry&         geometry = m_forest->geometries[micromapGeometry.geometryIndex];

  ctx.firstInstanceIndex[mi] = (uint32_t)ctx.instances.size();

  nvvk::Buffer& ommBakingGroupBuffer = ctx.groupData.emplace_back();
  NVVK_CHECK(res.allocator->createBuffer(ommBakingGroupBuffer, std::span(micromapGeometry.groups).size_bytes(),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_CHECK(res.uploader->appendBuffer(ommBakingGroupBuffer, 0, std::span(micromapGeometry.groups)));

  nvvk::Buffer& ommBakingGroupOffsetsBuffer = ctx.groupOffsetsData.emplace_back();
  NVVK_CHECK(res.allocator->createBuffer(
      ommBakingGroupOffsetsBuffer, std::span(micromapGeometry.perGeometryGroupOffset).size_bytes(),
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_CHECK(res.uploader->appendBuffer(ommBakingGroupOffsetsBuffer, 0, std::span(micromapGeometry.perGeometryGroupOffset)));

  nvvk::Buffer& ommBakingPerSourceTriangleMaterialBuffer = ctx.perSourceTriangleMaterialBuffer.emplace_back();
  NVVK_CHECK(res.allocator->createBuffer(
      ommBakingPerSourceTriangleMaterialBuffer, std::span(micromapGeometry.perSourceTriangleMaterialIndex).size_bytes(),
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_CHECK(res.uploader->appendBuffer(ommBakingPerSourceTriangleMaterialBuffer, 0,
                                        std::span(micromapGeometry.perSourceTriangleMaterialIndex)));

  size_t                srcCount = micromapGeometry.sourceGeometryIndices.size();
  std::vector<float>    srcAabbMin(srcCount * 3);
  std::vector<float>    srcAabbMax(srcCount * 3);
  std::vector<float>    srcTransforms(srcCount * 16);
  std::vector<uint32_t> srcGeoIndices(srcCount);

  for(size_t s = 0; s < srcCount; s++)
  {
    uint32_t                               sgi    = micromapGeometry.sourceGeometryIndices[s];
    const forestgen::PlantElementGeometry& srcGeo = m_forest->geometries[sgi];
    memcpy(&srcAabbMin[s * 3], &srcGeo.aabbMin, 3 * sizeof(float));
    memcpy(&srcAabbMax[s * 3], &srcGeo.aabbMax, 3 * sizeof(float));
    memcpy(&srcTransforms[s * 16], &micromapGeometry.sourceGeometryTransforms[s], 16 * sizeof(float));
    srcGeoIndices[s] = sgi;
  }

  float                            bakeTransform[12];
  float                            bakeScale   = 1.f;
  float                            modelRadius = 2.f;
  std::vector<ommlod_BakeInstance> bakeInsts(srcCount + 1);
  // Build the source-mesh BLAS instance set + 1 OMM-proxy instance and recover the per-geometry model radius
  // used to scale bake rays.  modelRadius is a constant in normalized bake space; it is threaded out of
  // ommlod_computeBakeInstances rather than hard-coded here so the library owns how it is derived.
  size_t instanceCount =
      ommlod_computeBakeInstances(bakeInsts.data(), bakeTransform, &bakeScale, &modelRadius, srcAabbMin.data(),
                                  srcAabbMax.data(), srcTransforms.data(), srcGeoIndices.data(), srcCount,
                                  &ctx.instanceOffset, kOmmBakeInstanceSpacing, m_firstGeometryIndex);
  // Mismatch means ommlod could not lay out the bake TLAS (e.g. degenerate AABBs); abort bring-up.
  if(instanceCount != srcCount + 1)
  {
    LOGE("ommlod_computeBakeInstances returned %zu, expected %zu for micromap geometry %u\n", instanceCount, srcCount + 1, mi);
    return false;
  }
  ctx.modelRadii[mi] = modelRadius;

  for(size_t bi = 0; bi < bakeInsts.size(); bi++)
  {
    const ommlod_BakeInstance& bakeInst = bakeInsts[bi];

    VkAccelerationStructureInstanceKHR vkInst{};
    memcpy(&vkInst.transform, bakeInst.transform, sizeof(float) * 12);
    vkInst.mask                = bakeInst.mask;
    vkInst.instanceCustomIndex = bakeInst.customIndex;

    uint32_t geoIdx;
    if(bakeInst.sourceIndex != ~0u)
      geoIdx = micromapGeometry.sourceGeometryIndices[bakeInst.sourceIndex];
    else
      geoIdx = micromapGeometry.geometryIndex;

    // Pass 0 runs before the OMM-baked BLASes exist: the target instance has a
    // null reference (inactive) until pass 1. A cluster-kind target
    // (enableMergedOmmBaking with useLodClusters) never gets a per-geometry
    // BLAS, so its pass-1 imposter AO rays hit nothing.
    vkInst.accelerationStructureReference = m_elementAccelerationStructures[geoIdx].current().address;
    ctx.instances.push_back(vkInst);
  }

  size_t                      numMicromaps = micromapGeometry.micromaps.size();
  std::vector<ommlod_OmmDesc> ommDescs;
  // Per-OMM bake target metadata (uploadOmmBakeParams rebuilds the same descs).
  buildOmmDescsForGeometry(ommDescs, micromapGeometry, m_forest->micromap, m_micromapInfo, m_opacityMicromapDescs, baseMaterialIndex);

  // Feed ommlod directly from the interleaved proxy vertex buffer via stride; copying into a flat float[] would
  // duplicate megabytes of vertex data.  ommlod requires the position field at offset 0 of the vertex struct.
  static_assert(offsetof(scene::Vertex, position) == 0, "ommlod_fillOmmBakeTargets needs position at offset 0");

  std::vector<ommlod_GpuOmmTarget> localTargets(numMicromaps * kOmmBakeFaceCount);
  const size_t                     targetCount =
      ommlod_fillOmmBakeTargets(localTargets.data(), reinterpret_cast<const float*>(geometry.vertices.data()),
                                sizeof(scene::Vertex), (const uint32_t*)geometry.triangles.data(), ommDescs.data(),
                                numMicromaps, bakeTransform, bakeScale, /*frontAndBack=*/1);
  if(targetCount != localTargets.size())
  {
    LOGE("ommlod_fillOmmBakeTargets returned %zu, expected %zu for micromap geometry %u\n", targetCount, localTargets.size(), mi);
    return false;
  }

  // First call is a size query (offsets=nullptr); second call writes the offsets in place.
  size_t groupOffsetsCount = ommlod_sortTargetsByGroup(localTargets.data(), localTargets.size(), nullptr);
  if(groupOffsetsCount == 0 && !localTargets.empty())
  {
    LOGE("ommlod_sortTargetsByGroup rejected the bake targets of micromap geometry %u\n", mi);
    return false;
  }

  ctx.perMicromapGeometryGroupOffsetStart.push_back(uint32_t(ctx.perMicromapGeometryGroupOffsets.size()));

  if(!localTargets.empty())
  {
    size_t offsetStart = ctx.perMicromapGeometryGroupOffsets.size();
    ctx.perMicromapGeometryGroupOffsets.resize(offsetStart + groupOffsetsCount, ~0u);
    ommlod_sortTargetsByGroup(localTargets.data(), localTargets.size(), &ctx.perMicromapGeometryGroupOffsets[offsetStart]);
    ctx.targets.insert(ctx.targets.end(), localTargets.begin(), localTargets.end());
  }

  return true;
}

void ForestVk::buildOmmBakeTlas(Resources& res, OmmBakeContext& ctx, VkCommandBuffer cmd)
{
  NVVK_CHECK(res.allocator->createBuffer(ctx.ommBakingInstancesBuffer, std::span(ctx.instances).size_bytes(),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_CHECK(res.uploader->appendBuffer(ctx.ommBakingInstancesBuffer, 0, std::span(ctx.instances)));
  NVVK_CHECK(res.allocator->createBuffer(ctx.ommBakingTargetBuffer, std::span(ctx.targets).size_bytes(),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_CHECK(res.uploader->appendBuffer(ctx.ommBakingTargetBuffer, 0, std::span(ctx.targets)));

  NVVK_CHECK(res.allocator->createBuffer(
      ctx.ommPerMicromapGeometryGroupOffsetsBuffer, std::span(ctx.perMicromapGeometryGroupOffsets).size_bytes(),
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_CHECK(res.uploader->appendBuffer(ctx.ommPerMicromapGeometryGroupOffsetsBuffer, 0,
                                        std::span(ctx.perMicromapGeometryGroupOffsets)));

  NVVK_CHECK(res.allocator->createBuffer(
      ctx.ommPerMicromapGeometryGroupOffsetStartBuffer, std::span(ctx.perMicromapGeometryGroupOffsetStart).size_bytes(),
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_CHECK(res.uploader->appendBuffer(ctx.ommPerMicromapGeometryGroupOffsetStartBuffer, 0,
                                        std::span(ctx.perMicromapGeometryGroupOffsetStart)));

  res.flushUploads();
  memoryBarrier(cmd);

  nvvk::TopLevelAccelerationStructure::BuildSizeQuery sizeQuery{};
  ctx.ommBakingTopLevelAS.init(res.device);
  sizeQuery.buildFlags    = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  sizeQuery.instanceCount = (uint32_t)ctx.instances.size();
  ctx.ommBakingTopLevelAS.setBuildFlags(sizeQuery.buildFlags);

  nvvk::TopLevelAccelerationStructure::BuildSizeInfo sizeInfo = ctx.ommBakingTopLevelAS.getBuildSizes(sizeQuery);

  VkAccelerationStructureCreateInfoKHR createInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
  createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  createInfo.size = sizeInfo.accelerationStructureSize;

  nvvk::TopLevelAccelerationStructure::Buffers buffers;
  NVVK_CHECK(res.allocator->createAcceleration(buffers.accelerationStructure, createInfo));
  NVVK_CHECK(res.allocator->createBuffer(buffers.buildScratch, sizeInfo.buildScratchSize,
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                         VMA_MEMORY_USAGE_AUTO, {}, accelScratchAlignment(res)));

  ctx.ommBakingTopLevelAS.setBuffers(buffers);
  ctx.ommBakingTopLevelAS.build(cmd, ctx.ommBakingInstancesBuffer.address, (uint32_t)ctx.instances.size());
  memoryBarrier(cmd);
}

bool ForestVk::uploadOmmBakeParams(Resources& res, OmmBakeContext& ctx, uint32_t baseMaterialIndex)
{
  for(uint32_t mi = 0, targetOffset = 0; mi < m_forest->micromapGeometries.size(); mi++)
  {
    const forestgen::PlantOpacityMicroMapGeometry& micromapGeometry = m_forest->micromapGeometries[mi];
    size_t                                         numMicromaps     = micromapGeometry.micromaps.size();

    std::vector<ommlod_OmmDesc> ommDescs;
    buildOmmDescsForGeometry(ommDescs, micromapGeometry, m_forest->micromap, m_micromapInfo, m_opacityMicromapDescs, baseMaterialIndex);

    std::vector<ommlod_OmmBakePerOmm> perOmm(numMicromaps);
    for(size_t si = 0; si < numMicromaps; si++)
    {
      uint32_t                           microMapIndex = micromapGeometry.micromaps[si];
      const VkMicromapTriangleEXT&       vkDesc        = m_opacityMicromapDescs[microMapIndex];
      const ForestVk::MicromapWriteInfo& ommInfo       = m_micromapInfo[microMapIndex];

      perOmm[si].opacityDataAddress = m_ommData.address + vkDesc.dataOffset;
      perOmm[si].sparseBlockBaseAddress = m_ommSparseBlocks.address + ommInfo.sparseBlockIndex * sizeof(ommlod_GpuOmmSparseBlock);
    }

    ommlod_OmmBakeAddresses addresses{};
    addresses.targets                        = ctx.ommBakingTargetBuffer.address;
    addresses.sparseData                     = m_ommSparseDataBuffer.address;
    addresses.sparseAllocator                = ctx.ommDataAllocator.address;
    addresses.perMicromapGeoGroupOffsets     = ctx.ommPerMicromapGeometryGroupOffsetsBuffer.address;
    addresses.perMicromapGeoGroupOffsetStart = ctx.ommPerMicromapGeometryGroupOffsetStartBuffer.address;
    addresses.sourceTriangleGroup            = ctx.groupData[mi].address;
    addresses.groupInstanceOffsets           = ctx.groupOffsetsData[mi].address;
    addresses.materialIndex                  = ctx.perSourceTriangleMaterialBuffer[mi].address;

    size_t paramsCount = numMicromaps * kOmmBakeFaceCount;
    size_t prevSize    = ctx.ommParams.size();
    ctx.ommParams.resize(prevSize + paramsCount);

    // Pack the GPU-side bake parameters.  modelRadii[mi] is the normalized-bake-space radius
    // ommlod_computeBakeInstances returned for this geometry; the library owns how it is derived.
    const size_t written =
        ommlod_fillOmmBakeParams(&ctx.ommParams[prevSize], ommDescs.data(), numMicromaps, perOmm.data(), &addresses,
                                 ctx.firstInstanceIndex[mi], mi, ctx.modelRadii[mi], targetOffset,
                                 micromapGeometry.ommsPerProjection * uint32_t(kOmmBakeFaceCount), /*frontAndBack=*/1);
    if(written != paramsCount)
    {
      LOGE("ommlod_fillOmmBakeParams returned %zu, expected %zu for micromap geometry %u\n", written, paramsCount, mi);
      return false;
    }

    targetOffset += (uint32_t)paramsCount;
  }

  // Sort by subdivision level so each dispatch has a uniform per-thread workload.
  std::sort(ctx.ommParams.begin(), ctx.ommParams.end(), [](const ommlod_GpuOmmBakeParams& a, const ommlod_GpuOmmBakeParams& b) {
    return a.subdivisionLevel < b.subdivisionLevel;
  });

  // Histogram lets us issue one dispatch per subdivision level (workgroup sizing depends on it).
  ommlod_computeOmmBakeHistogram(ctx.histogram, ctx.ommParams.data(), ctx.ommParams.size());

  NVVK_CHECK(res.allocator->createBuffer(ctx.ommParamsBuffer, std::span(ctx.ommParams).size_bytes(),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_CHECK(res.uploader->appendBuffer(ctx.ommParamsBuffer, 0, std::span(ctx.ommParams)));
  res.finishUploads();
  return true;
}

bool ForestVk::dispatchOmmBakePasses(Resources& res, SceneVk& scene, OmmBakeContext& ctx, uint32_t pass)
{
  nvvk::ScopeCommandBuffer cmd(res.device, res.queue);

  // The bake pipeline is heap-only: the bake TLAS travels as a device address
  // in `constants.tlasAddress` and the Slang shader synthesizes a
  // RaytracingAccelerationStructure from it at every TraceRayInline site.
  // The pipeline still carries VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT,
  // so the heaps are bound once before the dispatch loop even though the
  // shader reads no heap resources.
  assert(res.resourceHeap != nullptr && "OMM bake requires ResourceHeapManager.");
  res.resourceHeap->cmdBindHeaps(cmd);
  const VkDeviceAddress bakeTlasAddress = ctx.ommBakingTopLevelAS.m_buffers.accelerationStructure.address;
  memoryBarrier(cmd);

  uint32_t baseIndex = 0;
  for(uint32_t subdivLevel = 0; subdivLevel < OMMLOD_BAKE_HISTOGRAM_SIZE; baseIndex += ctx.histogram[subdivLevel++])
  {
    if(ctx.histogram[subdivLevel] == 0)
      continue;

    ommlod_GpuOmmBakeConstants constants{};
    constants.paramsBufferAddress         = ctx.ommParamsBuffer.address + baseIndex * sizeof(ommlod_GpuOmmBakeParams);
    constants.sceneAddress                = scene.sceneBuffer.address;
    constants.tlasAddress                 = bakeTlasAddress;
    constants.subdivisionLevel            = subdivLevel;
    constants.superSampleSubdivisionLevel = lodOmmOpacitySuperSampleSubdivisionLevel;
    constants.passIndex                   = pass;
    constants.ommCount                    = ctx.histogram[subdivLevel];

    const int32_t result = ommlod_vk_recordBake(m_ommBakeCtx, cmd, &constants);
    if(result != 0)
    {
      LOGE("ommlod_vk_recordBake failed (%d) for subdivision level %u, pass %u\n", result, subdivLevel, pass);
      return false;
    }
    memoryBarrier(cmd);
  }
  return true;
}

bool ForestVk::finalizeOmmBakeAndReadback(Resources& res, OmmBakeContext& ctx, uint32_t pass)
{
  destroyOmmBakeDispatchBuffers(res, ctx);

  if(pass == 0)
  {
    {
      nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
      VkBufferCopy             cpy{};
      cpy.size = sizeof(uint32_t);
      vkCmdCopyBuffer(cmd, ctx.ommDataAllocator.buffer, ctx.ommDataAllocatorReadback.buffer, 1, &cpy);
      memoryBarrier(cmd);
      transferToHostBarrier(cmd);
    }
    NVVK_CHECK(res.allocator->autoInvalidateBuffer(ctx.ommDataAllocatorReadback));
    const uint32_t* allocatorReadback = (const uint32_t*)ctx.ommDataAllocatorReadback.mapping;
    memcpy(ctx.allocator.data(), allocatorReadback, sizeof(uint32_t));

    // The bake stores a front and a back record per allocated fragment, interleaved.
    size_t sparseDataSizeInBytes = kOmmBakeFaceCount * size_t(ctx.allocator[0]) * sizeof(ommlod_GpuOmmSparseData);

    // A zero readback means the sparse allocator never observed a single OMM block --- typically
    // because pass 0 dispatched without a valid TLAS or with invalid OmmDesc/instances.
    // Returning false here aborts bring-up cleanly instead of binding a 0-byte buffer to pass 1.
    if(sparseDataSizeInBytes == 0)
    {
      LOGE("Failed to allocate sparse OMM data, allocator output size is 0.\n");
      res.allocator->destroyBuffer(ctx.ommDataAllocator);
      res.allocator->destroyBuffer(ctx.ommDataAllocatorReadback);
      return false;
    }

    NVVK_CHECK(res.allocator->createBuffer(m_ommSparseDataBuffer, (VkDeviceSize)(sparseDataSizeInBytes),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                               | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
    res.memoryTracker.addResource("OMM sparse data",
                                  {MemoryTracker::eDeviceBuffer, sparseDataSizeInBytes, MemoryTracker::eCategoryOmm});
  }

  res.allocator->destroyBuffer(ctx.ommDataAllocator);
  res.allocator->destroyBuffer(ctx.ommDataAllocatorReadback);

  return true;
}

bool ForestVk::generateOpacityMicromapData(Resources& res, SceneVk& scene, uint32_t baseMaterialIndex, uint32_t pass)
{
  if(m_forest->micromapGeometries.empty())
    return true;

  OmmBakeContext ctx;
  ctx.firstInstanceIndex.resize(m_forest->micromapGeometries.size());
  ctx.modelRadii.assign(m_forest->micromapGeometries.size(), 2.f);

  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    prepareOmmAllocatorBuffers(res, ctx);
    for(uint32_t mi = 0; mi < m_forest->micromapGeometries.size(); mi++)
    {
      if(!appendMicromapGeometryBakeInputs(res, ctx, mi, baseMaterialIndex))
      {
        // The appended copies target buffers about to be destroyed: they complete first.
        res.finishUploads();
        destroyOmmBakeContext(res, ctx);
        return false;
      }
    }
    buildOmmBakeTlas(res, ctx, cmd);
  }

  if(!uploadOmmBakeParams(res, ctx, baseMaterialIndex) || !dispatchOmmBakePasses(res, scene, ctx, pass))
  {
    destroyOmmBakeContext(res, ctx);
    return false;
  }
  return finalizeOmmBakeAndReadback(res, ctx, pass);
}


void ForestVk::trackGeometryMemory(Resources& res)
{
  for(size_t i = 0; i < m_forest->geometries.size(); i++)
  {
    if(m_forest->geometries[i].geometryKind != forestgen::eGeometryTemporary)
    {
      MemoryTracker::ResourceCategory geometryCategory =
          (m_forest->geometries[i].lod == 0) ? MemoryTracker::eCategoryLod0 : MemoryTracker::eCategoryLod1AndAbove;
      trackGeometryBufferMemory(res, m_elementGeometries[i], geometryCategory);
    }
  }
}

void ForestVk::discardBakingGeometry(Resources& res)
{

  for(size_t i = 0; i < m_forest->geometries.size(); i++)
  {
    if(m_forest->geometries[i].geometryKind == forestgen::eGeometryTemporary)
    {

      // Runs before compaction, so the BLAS is still the original one.
      res.allocator->destroyAcceleration(m_elementAccelerationStructures[i].original);
      res.allocator->destroyAcceleration(m_elementAccelerationStructures[i].compacted);

      res.allocator->destroyBuffer(m_elementGeometries[i].positions);
      res.allocator->destroyBuffer(m_elementGeometries[i].texcoordNormals);
      res.allocator->destroyBuffer(m_elementGeometries[i].triangles);
      res.allocator->destroyBuffer(m_elementGeometries[i].perTriangleOmmIndex);
      res.allocator->destroyBuffer(m_elementGeometries[i].clusters);
      res.allocator->destroyBuffer(m_elementGeometries[i].perTriangleMaterialIndex);
    }
  }
}


bool ForestVk::uploadOpacityMicromapDesc(Resources& res, uint32_t baseMaterialIndex)
{
  m_opacityMicromapDescs.clear();
  m_micromapInfo.clear();
  // 64-bit so an overflow is detected: VkMicromapTriangleEXT::dataOffset is 32-bit.
  uint64_t numOmmDataBytes = 0;
  uint32_t numSparseBlocks = 0;

  for(const auto& elements : m_forest->micromap)
  {
    uint32_t subdivisionLevel = elements.micromapSubdivisionLevel;

    MicromapWriteInfo& meta = m_micromapInfo.emplace_back();
    // Fragment (shading) subdivision level; the OMM itself is super-sampled
    // lodOmmOpacitySuperSampleSubdivisionLevel levels finer.
    meta.subdivisionLevel  = elements.subdivisionLevel;
    meta.baseMaterialIndex = elements.baseMaterialIndex + baseMaterialIndex;
    meta.sparseBlockIndex  = numSparseBlocks;
    meta.group             = elements.groupIndex;
    meta.distanceRange.x   = elements.minDistance;
    meta.distanceRange.y   = elements.maxDistance;

    VkMicromapTriangleEXT& omm = m_opacityMicromapDescs.emplace_back();
    omm.subdivisionLevel       = subdivisionLevel;
    omm.format                 = VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT;
    omm.dataOffset             = uint32_t(numOmmDataBytes);
    if(subdivisionLevel >= kOmmSubdivisionLevelCount)
    {
      LOGE("Opacity micromap subdivision level %u exceeds the supported %u levels\n", subdivisionLevel, kOmmSubdivisionLevelCount);
      return false;
    }

    uint32_t bytes        = 1u << std::max(0, (2 * (int32_t)omm.subdivisionLevel - 3));
    uint32_t numFragments = 1u << (2 * (int32_t)meta.subdivisionLevel);

    numSparseBlocks += (numFragments + 31) / 32;
    numOmmDataBytes += bytes;
    numOmmDataBytes = (numOmmDataBytes + 3) & ~uint64_t(3);  // 4-byte align for atomicOr
    if(numOmmDataBytes > UINT32_MAX)
    {
      LOGE("Opacity micromap data exceeds the 4 GiB addressable by VkMicromapTriangleEXT::dataOffset\n");
      return false;
    }
  }

  if(!m_opacityMicromapDescs.empty())
  {
    // vkCmdBuildMicromapsEXT reads the triangle array and the data at 256-byte aligned addresses.
    constexpr VkDeviceSize kMicromapInputAlignment = 256;
    NVVK_CHECK(res.allocator->createBuffer(m_ommDescs, std::span(m_opacityMicromapDescs).size_bytes(),
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                               | VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT,
                                           VMA_MEMORY_USAGE_AUTO, {}, kMicromapInputAlignment));
    NVVK_CHECK(res.uploader->appendBuffer(m_ommDescs, 0, std::span(m_opacityMicromapDescs)));
    NVVK_DBG_NAME(m_ommDescs.buffer);
    res.memoryTracker.addResource("OMM descriptors",
                                  {MemoryTracker::eDeviceBuffer, m_ommDescs.bufferSize, MemoryTracker::eCategoryOmm});

    std::vector<uint8_t> ommData(numOmmDataBytes, 0);
    NVVK_CHECK(res.allocator->createBuffer(m_ommData, std::span(ommData).size_bytes(),
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                               | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                               | VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT,
                                           VMA_MEMORY_USAGE_AUTO, {}, kMicromapInputAlignment));
    NVVK_CHECK(res.uploader->appendBuffer(m_ommData, 0, std::span(ommData)));
    NVVK_DBG_NAME(m_ommData.buffer);
    res.memoryTracker.addResource("OMM data buffer",
                                  {MemoryTracker::eDeviceBuffer, m_ommData.bufferSize, MemoryTracker::eCategoryOmm});

    size_t sparseBlockSizeInBytes = numSparseBlocks * sizeof(ommlod_GpuOmmSparseBlock);
    NVVK_CHECK(res.allocator->createBuffer(m_ommSparseBlocks, (VkDeviceSize)(sparseBlockSizeInBytes),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                               | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    res.memoryTracker.addResource("OMM sparse blocks",
                                  {MemoryTracker::eDeviceBuffer, sparseBlockSizeInBytes, MemoryTracker::eCategoryOmm});
  }
  return true;
}

void ForestVk::uploadElementGeometries(Resources& res, uint32_t baseMaterialIndex)
{
  m_opacityMicromapUsages.clear();
  m_geometryOpacityMicromapUsageRanges.clear();

  m_elementGeometries.resize(m_forest->geometries.size(), {});
  m_geometryOpacityMicromapUsageRanges.resize(m_forest->geometries.size(), {});
  // Allocate those buffers which will be destroyed before the first frame contiguously, so that
  // the pool-based allocator can free them effectively.
  for(size_t i = 0; i < m_forest->geometries.size(); i++)
  {
    if(!isElementGeometryUploadable(m_forest->geometries[i], i, /*logUnexpectedEmpty=*/true))
      continue;

    m_elementGeometries[i].numNonOMMVertices = m_forest->geometries[i].numNonOMMVertices;

    m_elementGeometries[i].triangleCount = (uint32_t)m_forest->geometries[i].triangles.size();
    NVVK_CHECK(res.allocator->createBuffer(
        m_elementGeometries[i].triangles, std::span(m_forest->geometries[i].triangles).size_bytes(),
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
    NVVK_CHECK(res.uploader->appendBuffer(m_elementGeometries[i].triangles, 0, std::span(m_forest->geometries[i].triangles)));
    NVVK_DBG_NAME(m_elementGeometries[i].triangles.buffer);

    m_elementGeometries[i].vertexCount = (uint32_t)m_forest->geometries[i].vertices.size();

    MicromapUsageRange usageRange = {};
    if(!m_forest->geometries[i].ommIndices.empty())
    {
      usageRange.start = (uint32_t)m_opacityMicromapUsages.size();

      std::array<VkMicromapUsageEXT, kOmmSubdivisionLevelCount> usages;
      for(uint32_t subdivisionLevel = 0; subdivisionLevel < kOmmSubdivisionLevelCount; subdivisionLevel++)
        usages[subdivisionLevel] =
            (VkMicromapUsageEXT{.count = 0, .subdivisionLevel = subdivisionLevel, .format = VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT});
      for(uint32_t ommIdx : m_forest->geometries[i].ommIndices)
      {
        if((int32_t)ommIdx >= 0)
          usages[m_opacityMicromapDescs[ommIdx].subdivisionLevel].count++;
      }
      for(VkMicromapUsageEXT usage : usages)
      {
        if(usage.count)
        {
          usageRange.count++;
          m_opacityMicromapUsages.push_back(usage);
        }
      }
      NVVK_CHECK(res.allocator->createBuffer(
          m_elementGeometries[i].perTriangleOmmIndex, std::span(m_forest->geometries[i].ommIndices).size_bytes(),
          VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
      NVVK_CHECK(res.uploader->appendBuffer(m_elementGeometries[i].perTriangleOmmIndex, 0,
                                            std::span(m_forest->geometries[i].ommIndices)));
      NVVK_DBG_NAME(m_elementGeometries[i].perTriangleOmmIndex.buffer);
    }

    m_geometryOpacityMicromapUsageRanges[i] = usageRange;

    {
      // This loop only uploads the (transient) positions buffer; the other
      // stream stays empty.
      std::vector<scene_shaderio::VertexPosition>       positions;
      std::vector<scene_shaderio::VertexTexcoordNormal> texcoordNormals;
      convertGeometryAOStoSOA(m_forest->geometries[i].vertices, positions, texcoordNormals,
                              m_forest->geometries[i].numNonOMMVertices, /*computePositions=*/true,
                              /*computeTexcoordNormals=*/false);

      NVVK_CHECK(res.allocator->createBuffer(m_elementGeometries[i].positions, std::span(positions).size_bytes(),
                                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                                 | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
      NVVK_CHECK(res.uploader->appendBuffer(m_elementGeometries[i].positions, 0, std::span(positions)));
      NVVK_DBG_NAME(m_elementGeometries[i].positions.buffer);
    }
  }

  for(size_t i = 0; i < m_forest->geometries.size(); i++)
  {
    if(!isElementGeometryUploadable(m_forest->geometries[i], i, /*logUnexpectedEmpty=*/false))
      continue;

    {
      // This loop only uploads the (persistent) texcoordNormals buffer; the other
      // stream stays empty.
      std::vector<scene_shaderio::VertexPosition>       positions;
      std::vector<scene_shaderio::VertexTexcoordNormal> texcoordNormals;
      convertGeometryAOStoSOA(m_forest->geometries[i].vertices, positions, texcoordNormals,
                              m_forest->geometries[i].numNonOMMVertices, /*computePositions=*/false,
                              /*computeTexcoordNormals=*/true);

      if(m_forest->geometries[i].numNonOMMVertices > 0)
      {
        NVVK_CHECK(res.allocator->createBuffer(
            m_elementGeometries[i].texcoordNormals, m_forest->geometries[i].numNonOMMVertices * sizeof(scene_shaderio::VertexTexcoordNormal),
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
        NVVK_CHECK(res.uploader->appendBuffer(m_elementGeometries[i].texcoordNormals, 0,
                                              std::span(texcoordNormals.data(), m_forest->geometries[i].numNonOMMVertices)));
        NVVK_DBG_NAME(m_elementGeometries[i].texcoordNormals.buffer);
      }
      else
        m_elementGeometries[i].texcoordNormals.address = 0;
    }

    if(!m_forest->geometries[i].perTriangleMaterialId.empty())
    {
      std::vector<uint32_t> perTriangleMaterialIndex(m_forest->geometries[i].perTriangleMaterialId.size());
      for(size_t t = 0; t < perTriangleMaterialIndex.size(); t++)
      {
        int32_t materialIndex = m_forest->geometries[i].perTriangleMaterialId[t];
        if(materialIndex >= 0)
          materialIndex += baseMaterialIndex;
        perTriangleMaterialIndex[t] = materialIndex;
      }

      NVVK_CHECK(res.allocator->createBuffer(m_elementGeometries[i].perTriangleMaterialIndex,
                                             std::span(perTriangleMaterialIndex).size_bytes(),
                                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
      NVVK_CHECK(res.uploader->appendBuffer(m_elementGeometries[i].perTriangleMaterialIndex, 0, std::span(perTriangleMaterialIndex)));
      NVVK_DBG_NAME(m_elementGeometries[i].perTriangleMaterialIndex.buffer);
    }

    m_elementGeometries[i].name =
        std::format("Plant LOD {}/Geo LOD {} {}", m_forest->geometries[i].lod, m_forest->geometries[i].geometryLod,
                    m_forest->geometries[i].ommIndices.empty() ? "" : "(OMM)");
  }
}

std::array<std::pair<nvvk::Buffer*, std::string>, forestgen::kForestOmmDataCacheRecordCount> ForestVk::getOmmBuffers()
{
  return {{{&m_ommSparseBlocks, "OMM sparse blocks"}, {&m_ommSparseDataBuffer, "OMM sparse data"}, {&m_ommData, "OMM data"}}};
}

uint64_t ForestVk::getOmmSparseBlocksAddress() const
{
  return m_ommSparseBlocks.bufferSize ? m_ommSparseBlocks.address : 0;
}
uint64_t ForestVk::getOmmSparseDataAddress() const
{
  return m_ommSparseDataBuffer.bufferSize ? m_ommSparseDataBuffer.address : 0;
}
uint32_t ForestVk::getOmmSparseBlockCount() const
{
  return m_ommSparseBlocks.bufferSize ? uint32_t(m_ommSparseBlocks.bufferSize / sizeof(ommlod_GpuOmmSparseBlock)) : 0;
}
uint32_t ForestVk::getOmmSparseDataCount() const
{
  return m_ommSparseDataBuffer.bufferSize ? uint32_t(m_ommSparseDataBuffer.bufferSize / sizeof(ommlod_GpuOmmSparseData)) : 0;
}

bool ForestVk::readOmmData(Resources& res)
{
  const std::string filename = forestgen::getForestOmmDataCacheFileName(m_forest->createInfo);
  std::ifstream     file(scene::extendedLengthPath(filename), std::ios::binary);
  if(!file.is_open())
  {
    return false;
  }

  LOGI("Reading OMM data from cache file %s\n", filename.c_str());

  // The header's length and hash check runs before any record is trusted; the
  // bytes go straight into GPU buffers, so damage has to be caught here.
  const char* error = "";
  if(!scene::verifyCacheHeader(file, scene::kRawCacheMagic, &error))
  {
    LOGW("OMM data cache '%s': %s, re-baking.\n", filename.c_str(), error);
    return false;
  }

  const auto targetBuffers = getOmmBuffers();

  // There is no independently-known size for these payloads -- the sparse pool
  // counts are derived from whatever the buffers end up being -- so the file
  // length is the bound we have.  Read and validate every payload before
  // creating a single buffer, so sizing an allocation from a bad record is a
  // cache miss instead of a std::length_error.
  file.seekg(0, std::ios::end);
  const std::streamoff fileSize = file.tellg();
  file.seekg(std::streamoff(sizeof(scene::CacheStreamHeader)), std::ios::beg);

  std::vector<std::vector<uint8_t>> payloads(targetBuffers.size());

  for(size_t i = 0; i < targetBuffers.size(); i++)
  {
    size_t byteCount = 0;
    file.read(reinterpret_cast<char*>(&byteCount), sizeof(size_t));
    if(file.fail())
    {
      LOGW("OMM data cache '%s': truncated header for '%s', re-baking.\n", filename.c_str(), targetBuffers[i].second.c_str());
      return false;
    }

    const std::streamoff remaining = fileSize - file.tellg();
    if(byteCount > size_t(std::max<std::streamoff>(0, remaining)))
    {
      LOGW("OMM data cache '%s': '%s' claims %zu bytes but only %lld remain, re-baking.\n", filename.c_str(),
           targetBuffers[i].second.c_str(), byteCount, (long long)remaining);
      return false;
    }
    if(byteCount == 0)
    {
      // A bake never produces an empty record, and a zero-sized buffer cannot be created.
      LOGW("OMM data cache '%s': '%s' is empty, re-baking.\n", filename.c_str(), targetBuffers[i].second.c_str());
      return false;
    }

    // m_ommData and m_ommSparseBlocks already exist, sized from the current
    // micromap layout; a stale record of another size would overflow the upload.
    const nvvk::Buffer& existing = *targetBuffers[i].first;
    if(existing.buffer != VK_NULL_HANDLE && byteCount != existing.bufferSize)
    {
      LOGW("OMM data cache '%s': '%s' has %zu bytes, expected %llu, re-baking.\n", filename.c_str(),
           targetBuffers[i].second.c_str(), byteCount, (unsigned long long)existing.bufferSize);
      return false;
    }

    payloads[i].resize(byteCount);
    file.read(reinterpret_cast<char*>(payloads[i].data()), byteCount);
    if(file.fail() || size_t(file.gcount()) != byteCount)
    {
      LOGW("OMM data cache '%s': '%s' payload is short, re-baking.\n", filename.c_str(), targetBuffers[i].second.c_str());
      return false;
    }
  }

  // Everything validated; commit.  Nothing above this point has touched the GPU,
  // so a rejected cache leaves the bake path a clean slate.
  for(size_t i = 0; i < targetBuffers.size(); i++)
  {
    if(targetBuffers[i].first->buffer == VK_NULL_HANDLE)
    {
      NVVK_CHECK(res.allocator->createBuffer(*targetBuffers[i].first, (VkDeviceSize)(payloads[i].size()),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                                 | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
      res.memoryTracker.addResource(targetBuffers[i].second,
                                    {MemoryTracker::eDeviceBuffer, payloads[i].size(), MemoryTracker::eCategoryOmm});
    }

    NVVK_CHECK(res.uploader->appendBuffer(*targetBuffers[i].first, 0, std::span(payloads[i])));
  }

  res.finishUploads();

  return true;
}


bool ForestVk::writeOmmData(Resources& res)
{
  // Only called after a bake, which needs micromap geometry (runOpacityMicromapBaking).
  assert(!m_forest->micromapGeometries.empty());

  const auto                sourceBuffers = getOmmBuffers();
  std::vector<nvvk::Buffer> hostBuffers(sourceBuffers.size());

  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    for(size_t i = 0; i < sourceBuffers.size(); i++)
    {
      // A failed allocation leaves the mapping null; the check below then skips the cache write.
      if(NVVK_FAIL_REPORT(res.allocator->createBuffer(hostBuffers[i], sourceBuffers[i].first->bufferSize,
                                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                                      VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT))
         != VK_SUCCESS)
        continue;
      VkBufferCopy cpy{};
      cpy.size = sourceBuffers[i].first->bufferSize;
      vkCmdCopyBuffer(cmd, sourceBuffers[i].first->buffer, hostBuffers[i].buffer, 1, &cpy);
    }
    transferToHostBarrier(cmd);
  }
  const auto destroyHostBuffers = [&]() {
    for(nvvk::Buffer& hostBuffer : hostBuffers)
      res.allocator->destroyBuffer(hostBuffer);
  };

  // Checked before the file is opened, so a failure leaves no partial cache file behind.
  for(size_t i = 0; i < hostBuffers.size(); i++)
  {
    if(hostBuffers[i].mapping == nullptr)
    {
      LOGE("OMM cache: readback buffer %zu is not host-mapped; the cache is not written\n", i);
      destroyHostBuffers();
      return false;
    }
  }
  for(nvvk::Buffer& hostBuffer : hostBuffers)
    NVVK_CHECK(res.allocator->autoInvalidateBuffer(hostBuffer));

  const std::string filename = forestgen::getForestOmmDataCacheFileName(m_forest->createInfo);
  LOGI("Writing OMM data to cache file %s\n", filename.c_str());

  // Container header first (see cache_stream.hpp), then one {byte count,
  // payload} record per buffer, all folded into the header's hash.
  const bool written = scene::writeCacheFile(filename, "OMM data cache", [&](std::ofstream& file) {
    scene::RawCacheWriter writer(file);
    for(const nvvk::Buffer& hostBuffer : hostBuffers)
    {
      const size_t byteCount = size_t(hostBuffer.bufferSize);
      writer.write(&byteCount, sizeof(byteCount));
      writer.write(hostBuffer.mapping, byteCount);
    }
    writer.finish();
  });
  destroyHostBuffers();
  return written;
}
