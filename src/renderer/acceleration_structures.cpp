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

// AccelerationStructures implementation.
//
// The PTLAS path packs every per-frame "what does the TLAS look like now?"
// instruction (instance writes, partition translations, operation counts)
// into device buffers that the driver consumes. Sizing those buffers is
// done up-front in allocatePtlasBuffers() based on the worst-case instance
// budget reported by every scene-level manager (forest / terrain / lights /
// aircraft / scattered). The regular TLAS path is intentionally simpler:
// one big linear instance-descriptor buffer, sized to the same total.
//
// OMM wiring: forest plant geometry that supports opacity micromaps has
// per-geometry OMM descriptors attached at BLAS build time, see
// buildOmmDescsForGeometry() in src/forest/forest_vk_accel.cpp. The PTLAS
// itself does not see OMMs directly — instances reference BLASes that have
// already been bound to their OMMs.

#include "acceleration_structures.hpp"

#include <algorithm>
#include <vector>

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "accel_buildinfo.hpp"
#include "resources.hpp"
#include "scene_vk.hpp"
// forest_vk.hpp is deliberately not included (see create() in the header);
// the forest's global-partition budget arrives as a plain uint32_t.
#include "terrain_vk.hpp"
#include "light_vk.hpp"
#include "aircraft_vk.hpp"
#include "scattered_objects_vk.hpp"

namespace {

// Memory-tracker names of the PTLAS buffer set. allocatePtlasBuffers registers
// under these and destroyPtlasBuffers removes by them, so keep both in sync.
constexpr const char* kTrackerPtlas              = "PTLAS";
constexpr const char* kTrackerPtlasPrevious      = "PTLAS previous";
constexpr const char* kTrackerBuildScratch       = "PTLAS scratch";
constexpr const char* kTrackerOperationsInfo     = "PTLAS operation info";
constexpr const char* kTrackerOperationsCount    = "PTLAS operation count";
constexpr const char* kTrackerInstanceWriteInfo  = "PTLAS instance write info";
constexpr const char* kTrackerPartitionWriteInfo = "PTLAS partition write info";
#if FOREST_PTLAS_UPDATE_PATH
constexpr const char* kTrackerUpdateScratch      = "PTLAS update scratch";
constexpr const char* kTrackerInstanceUpdateInfo = "PTLAS instance update info";
#endif

}  // namespace


AccelerationStructures::InstanceBudget AccelerationStructures::computeInstanceBudget(Resources& res, uint32_t maxInstancesPerZone)
{
  InstanceBudget budget{};

  // Instance budget comes from SceneVk's monotonic allocator. It already
  // includes every reserved ID range (forest/terrain/lights/aircraft/scatter),
  // so do not add scattered capacity again here.
  budget.maxInstanceCount = res.sceneVk->uniqueInstanceCount;

  // Per-partition budget: max of the app-level zone budget and the terrain's
  // global-partition count (terrain can land in either partition type).
  budget.maxInstancesPerPartition = std::max(maxInstancesPerZone, res.terrainVk->getMaxInstancesInGlobalPartition());

  budget.partitionCount = res.sceneVk->getPartitionCount();
  return budget;
}

void AccelerationStructures::allocateForCurrentMode(Resources& res, const InstanceBudget& budget, uint32_t forestMaxInstancesInGlobalPartition)
{
  if(m_useRegularTlas)
  {
    allocateRegularTlasBuffers(res, budget.maxInstanceCount);
  }
  else
  {
    allocatePtlasBuffers(res, budget.maxInstanceCount, budget.maxInstancesPerPartition, budget.partitionCount,
                         forestMaxInstancesInGlobalPartition);
  }
}

void AccelerationStructures::create(Resources& res, uint32_t maxInstancesPerZone, uint32_t forestMaxInstancesInGlobalPartition)
{
  SCOPED_TIMER(__FUNCTION__);

  m_partitionedAS.init(res.device);
  m_topLevelAS.init(res.device);

  const InstanceBudget budget = computeInstanceBudget(res, maxInstancesPerZone);
  LOGI("Max inst count: %u\n", budget.maxInstanceCount);
  LOGI("Max inst per partition: %u\n", budget.maxInstancesPerPartition);
  LOGI("Partition count: %u\n", budget.partitionCount);

  if(m_useRegularTlas)
    LOGI("Allocating regular TLAS buffers\n");
  else
    LOGI("Allocating PTLAS buffers\n");
  allocateForCurrentMode(res, budget, forestMaxInstancesInGlobalPartition);

  // The regular TLAS starts from zeroed instance descriptors. The PTLAS needs
  // nothing here: every frame rewrites its operation list
  // (Renderer::resetPtlasOpsIfNeeded) before the first build.
  if(m_useRegularTlas)
  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    vkCmdFillBuffer(cmd, m_instanceDescriptors.buffer, 0, VK_WHOLE_SIZE, 0);
  }

  // The buffers match the current mode; drop requests made by the config before create().
  m_needRebuild = false;
}

void AccelerationStructures::deinit(Resources& res)
{
  releaseBuffers(res);
  m_partitionedAS.deinit();
  // TopLevelAccelerationStructure has no device-side state of its own; its
  // wrapper just caches the device handle and the last build inputs.
  m_topLevelAS.deinit();
}

void AccelerationStructures::releaseBuffers(Resources& res)
{
  destroyPtlasBuffers(res);
  destroyRegularTlasBuffers(res);
}

void AccelerationStructures::rebuild(Resources& res, VkCommandBuffer cmd, uint32_t maxInstancesPerZone, uint32_t forestMaxInstancesInGlobalPartition)
{
  SCOPED_TIMER(__FUNCTION__);

  releaseBuffers(res);
  allocateForCurrentMode(res, computeInstanceBudget(res, maxInstancesPerZone), forestMaxInstancesInGlobalPartition);

  if(m_useRegularTlas)
  {
    vkCmdFillBuffer(cmd, m_instanceDescriptors.buffer, 0, VK_WHOLE_SIZE, 0);
  }
  else
  {
    // Per-partition translation is disabled (allocatePtlasBuffers); upload with
    // the default-empty partitions argument.
    m_partitionedAS.uploadPtlasData(res.uploader, cmd, {});
    // uploadPtlasData only *appends* the operation descriptors to the
    // uploader; they must be flushed before the build consumes
    // operationsInfo, otherwise the PTLAS build reads stale data.
    res.flushUploads();
    memoryBarrier(cmd);
    m_partitionedAS.cmdBuild(cmd);
  }
}

void AccelerationStructures::allocatePtlasBuffers(Resources& res,
                                                  uint32_t   maxInstanceCount,
                                                  uint32_t   maxInstancesPerPartition,
                                                  uint32_t   partitionCount,
                                                  uint32_t   forestMaxInstancesInGlobalPartition)
{
  SCOPED_TIMER(__FUNCTION__);

  nvvk::PartitionedAccelerationStructure::BuildSizeQuery sizeQuery{};
  sizeQuery.instanceCount             = maxInstanceCount;
  sizeQuery.partitionCount            = partitionCount;
  sizeQuery.maxInstancesPerPartition  = maxInstancesPerPartition;
  sizeQuery.allowPartitionTranslation = false;
  // Operation slots (see Renderer::resetPtlasOpsIfNeeded): 0 = the per-frame
  // WRITE_INSTANCE op, 1 = the UPDATE_INSTANCE op of the compiled-out update
  // path (FOREST_PTLAS_UPDATE_PATH), 2 = headroom for the
  // WRITE_PARTITION_TRANSLATION op uploadPtlasData emits once partition
  // translation is enabled. Kept at 3 in both configurations so the operation
  // buffer layout does not depend on the switch.
  sizeQuery.maxOperations         = 3;
  sizeQuery.maxInstanceWriteCount = maxInstanceCount + res.scatteredVk->getMaxInstancesInGlobalPartition();
#if FOREST_PTLAS_UPDATE_PATH
  sizeQuery.maxInstanceUpdateCount = maxInstanceCount;
#endif

  sizeQuery.maxInstancesInGlobalPartition = std::max(maxInstancesPerPartition, forestMaxInstancesInGlobalPartition);
  sizeQuery.maxInstancesInGlobalPartition += res.terrainVk->getMaxInstancesInGlobalPartition();
  sizeQuery.maxInstancesInGlobalPartition += res.lightsVk->getMaxLightCount();
  sizeQuery.maxInstancesInGlobalPartition += res.aircraftVk->getMaxInstancesInGlobalPartition();
  sizeQuery.maxInstancesInGlobalPartition += res.scatteredVk->getMaxInstancesInGlobalPartition();
  sizeQuery.ptlasFlags.enablePartitionTranslation = false;
#if FOREST_PTLAS_UPDATE_PATH
  sizeQuery.allowInstanceUpdate = true;
#endif
  sizeQuery.buildFlags = m_preferFastTrace ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR :
                                             VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;

  // Scattered-object headroom: the same count is added a second time to
  // leave slack for in-flight registration copies; with less, heavy
  // scattered-object scenes can overflow the global partition.
  sizeQuery.maxInstancesInGlobalPartition += res.scatteredVk->getMaxInstancesInGlobalPartition();

  nvvk::PartitionedAccelerationStructure::BuildSizeInfo sizeInfo = m_partitionedAS.getBuildSizes(sizeQuery);
  m_stats.ptlasBuildScratchSize          = sizeInfo.buildScratchSize;
  m_stats.ptlasAccelerationStructureSize = sizeInfo.accelerationStructureSize;

  m_stats.tlasAccelerationStructureSize = 0;
  m_stats.tlasBuildScratchSize          = 0;

  nvvk::PartitionedAccelerationStructure::Buffers buffers;

  // Buffer + debug name + memory-tracker entry, mirrored by destroyTracked in
  // destroyPtlasBuffers. The acceleration structure itself is a LargeBuffer
  // and is created separately below.
  const auto createTracked = [&](nvvk::Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage, const char* name,
                                 MemoryTracker::ResourceCategory category, VkDeviceSize minAlignment = 0) {
    NVVK_CHECK(res.allocator->createBuffer(buffer, size, usage, VMA_MEMORY_USAGE_AUTO, {}, minAlignment));
    NVVK_DBG_CUSTOM_NAME(buffer.buffer, name);
    res.memoryTracker.addResource(name, {MemoryTracker::eDeviceBuffer, size, category});
  };

  // LargeBuffer may use vkQueueBindSparse when the requested PTLAS exceeds
  // maxMemoryAllocationSize. Keep that optional queue operation on nvapp's
  // render thread just like command-buffer submission during staged loading.
  LoadingScreen::instance().dispatchToMainThreadAndWait([&] {
    NVVK_CHECK(res.allocator->createLargeBuffer(buffers.accelerationStructure, sizeInfo.accelerationStructureSize,
                                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                                    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                                res.queue.queue));
  });
  NVVK_DBG_CUSTOM_NAME(buffers.accelerationStructure.buffer, kTrackerPtlas);
  res.memoryTracker.addResource(kTrackerPtlas, {MemoryTracker::eDeviceBuffer, sizeInfo.accelerationStructureSize,
                                                MemoryTracker::eCategoryPtlasData});

#if VKFOREST_ENABLE_PTLAS_PING_PONG
  LoadingScreen::instance().dispatchToMainThreadAndWait([&] {
    NVVK_CHECK(res.allocator->createLargeBuffer(buffers.accelerationStructurePrevious, sizeInfo.accelerationStructureSize,
                                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                                    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                                res.queue.queue));
  });
  NVVK_DBG_CUSTOM_NAME(buffers.accelerationStructurePrevious.buffer, kTrackerPtlasPrevious);
  res.memoryTracker.addResource(kTrackerPtlasPrevious, {MemoryTracker::eDeviceBuffer, sizeInfo.accelerationStructureSize,
                                                        MemoryTracker::eCategoryPtlasData});
#endif

  createTracked(buffers.buildScratch, sizeInfo.buildScratchSize,
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                kTrackerBuildScratch, MemoryTracker::eCategoryPtlasData, accelScratchAlignment(res));

#if FOREST_PTLAS_UPDATE_PATH
  if(sizeInfo.updateScratchSize != 0)
  {
    createTracked(buffers.updateScratch, sizeInfo.updateScratchSize,
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                      | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                  kTrackerUpdateScratch, MemoryTracker::eCategoryPtlasData, accelScratchAlignment(res));
  }
#endif

  // The indirect-build inputs: written by vkCmdUpdateBuffer / the instance
  // writer compute passes, read by the PTLAS build.
  const VkBufferUsageFlags indirectInputUsage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                                | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                                | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

  createTracked(buffers.operationsInfo, sizeInfo.operationInfoSize,
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                kTrackerOperationsInfo, MemoryTracker::eCategoryPtlasData);
  createTracked(buffers.operationsCount, sizeInfo.operationCountSize, indirectInputUsage, kTrackerOperationsCount,
                MemoryTracker::eCategoryPtlasData);
  createTracked(buffers.instanceWriteInfo, sizeInfo.instanceWriteInfoSize, indirectInputUsage,
                kTrackerInstanceWriteInfo, MemoryTracker::eCategoryInstanceData);

#if FOREST_PTLAS_UPDATE_PATH
  if(sizeInfo.instanceUpdateInfoSize > 0)
  {
    createTracked(buffers.instanceUpdateInfo, sizeInfo.instanceUpdateInfoSize, indirectInputUsage,
                  kTrackerInstanceUpdateInfo, MemoryTracker::eCategoryInstanceData);
  }
#endif

  if(sizeInfo.partitionWriteInfoSize > 0)
  {
    createTracked(buffers.partitionWriteInfo, sizeInfo.partitionWriteInfoSize, indirectInputUsage,
                  kTrackerPartitionWriteInfo, MemoryTracker::eCategoryPtlasData);
  }

  m_partitionedAS.setBuffers(buffers);
}

void AccelerationStructures::destroyPtlasBuffers(Resources& res)
{
  nvvk::PartitionedAccelerationStructure::Buffers ptlas = m_partitionedAS.getBuffers();

  // Mirror of createTracked in allocatePtlasBuffers; no-op for a buffer that
  // was never created.
  const auto destroyTracked = [&](nvvk::Buffer& buffer, const char* name) {
    if(buffer.buffer == VK_NULL_HANDLE)
      return;
    res.memoryTracker.removeResource(name);
    res.allocator->destroyBuffer(buffer);
  };
  const auto destroyTrackedLarge = [&](nvvk::LargeBuffer& buffer, const char* name) {
    if(buffer.buffer == VK_NULL_HANDLE)
      return;
    res.memoryTracker.removeResource(name);
    res.allocator->destroyLargeBuffer(buffer);
  };

  destroyTrackedLarge(ptlas.accelerationStructure, kTrackerPtlas);
#if VKFOREST_ENABLE_PTLAS_PING_PONG
  destroyTrackedLarge(ptlas.accelerationStructurePrevious, kTrackerPtlasPrevious);
#endif
  destroyTracked(ptlas.buildScratch, kTrackerBuildScratch);
  destroyTracked(ptlas.operationsInfo, kTrackerOperationsInfo);
  destroyTracked(ptlas.operationsCount, kTrackerOperationsCount);
  destroyTracked(ptlas.instanceWriteInfo, kTrackerInstanceWriteInfo);
  destroyTracked(ptlas.partitionWriteInfo, kTrackerPartitionWriteInfo);
#if FOREST_PTLAS_UPDATE_PATH
  destroyTracked(ptlas.updateScratch, kTrackerUpdateScratch);
  destroyTracked(ptlas.instanceUpdateInfo, kTrackerInstanceUpdateInfo);
#endif

  nvvk::PartitionedAccelerationStructure::Buffers empty{};
  m_partitionedAS.setBuffers(empty);
}

void AccelerationStructures::allocateRegularTlasBuffers(Resources& res, uint32_t maxInstanceCount)
{
  SCOPED_TIMER(__FUNCTION__);

  m_instanceCount                     = maxInstanceCount;
  VkDeviceSize instanceDescriptorSize = maxInstanceCount * sizeof(VkAccelerationStructureInstanceKHR);
  // TRANSFER_SRC: the FOREST_DEBUG_TLAS readback copies from it.
  NVVK_CHECK(res.allocator->createBuffer(m_instanceDescriptors, instanceDescriptorSize,
                                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                             | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                             | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                         VMA_MEMORY_USAGE_GPU_ONLY));
  NVVK_DBG_NAME(m_instanceDescriptors.buffer);
  res.memoryTracker.addResource("TLAS Instance Descriptors",
                                {MemoryTracker::eDeviceBuffer, instanceDescriptorSize, MemoryTracker::eCategoryInstanceData});

  VkBuildAccelerationStructureFlagsKHR tlasBuildFlags = m_preferFastTrace ?
                                                            VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR :
                                                            VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
  nvvk::TopLevelAccelerationStructure::BuildSizeQuery tlasSizeQuery{};
  tlasSizeQuery.instanceCount = maxInstanceCount;
  tlasSizeQuery.buildFlags    = tlasBuildFlags;

  nvvk::TopLevelAccelerationStructure::BuildSizeInfo tlasSizeInfo = m_topLevelAS.getBuildSizes(tlasSizeQuery);
  m_topLevelAS.setBuildFlags(tlasBuildFlags);

  m_stats.tlasAccelerationStructureSize = tlasSizeInfo.accelerationStructureSize;
  m_stats.tlasBuildScratchSize          = tlasSizeInfo.buildScratchSize;

  m_stats.ptlasAccelerationStructureSize = 0;
  m_stats.ptlasBuildScratchSize          = 0;

  VkAccelerationStructureCreateInfoKHR tlasCreateInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
  tlasCreateInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  tlasCreateInfo.size = tlasSizeInfo.accelerationStructureSize;

  nvvk::TopLevelAccelerationStructure::Buffers tlasBuffers;

  NVVK_CHECK(res.allocator->createAcceleration(tlasBuffers.accelerationStructure, tlasCreateInfo));
  NVVK_DBG_NAME(tlasBuffers.accelerationStructure.buffer.buffer);
  res.memoryTracker.addResource("Regular TLAS", {MemoryTracker::eDeviceBuffer, tlasSizeInfo.accelerationStructureSize,
                                                 MemoryTracker::eCategoryPtlasData});

  NVVK_CHECK(res.allocator->createBuffer(tlasBuffers.buildScratch, tlasSizeInfo.buildScratchSize,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         VMA_MEMORY_USAGE_AUTO, {}, accelScratchAlignment(res)));
  NVVK_DBG_NAME(tlasBuffers.buildScratch.buffer);
  res.memoryTracker.addResource("Regular TLAS scratch", {MemoryTracker::eDeviceBuffer, tlasSizeInfo.buildScratchSize,
                                                         MemoryTracker::eCategoryPtlasData});

  m_topLevelAS.setBuffers(tlasBuffers);
}

void AccelerationStructures::destroyRegularTlasBuffers(Resources& res)
{
  if(m_instanceDescriptors.buffer != VK_NULL_HANDLE)
  {
    res.memoryTracker.removeResource("TLAS Instance Descriptors");
    res.allocator->destroyBuffer(m_instanceDescriptors);
    m_instanceDescriptors = {};
  }

  if(m_topLevelAS.m_buffers.accelerationStructure.buffer.buffer != VK_NULL_HANDLE)
  {
    res.memoryTracker.removeResource("Regular TLAS");
    res.allocator->destroyAcceleration(m_topLevelAS.m_buffers.accelerationStructure);
    m_topLevelAS.m_buffers.accelerationStructure = {};
  }

  if(m_topLevelAS.m_buffers.buildScratch.buffer != VK_NULL_HANDLE)
  {
    res.memoryTracker.removeResource("Regular TLAS scratch");
    res.allocator->destroyBuffer(m_topLevelAS.m_buffers.buildScratch);
    m_topLevelAS.m_buffers.buildScratch = {};
  }
}
