/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// ForestVk::writeInstances -- the per-frame compute-dispatch
// chain that advances every active plant one frame forward.  This TU
// owns its 9 stages, which run every frame once the scene is resident:
//
//   1. Cleanup partitions (every frame; resets the zone counters)
//   2. Update groups                  (skipped without groups)
//   3. Register plants                (skipped without groups)
//   3.z1  Propagate zone occupancy (optional PTLAS path)
//   3.z2  Allocate partitions         (optional PTLAS path)
//   3.z3  Finalize partitions         (optional PTLAS path)
//   4. Cleanup items
//   5. Allocate near plants (indirect)
//   6. Write instances
//
// writeInstances() is the orchestrator: it owns the pass-selection logic,
// the timer-section nesting, the cross-pass `memoryBarrier(cmd)` calls,
// and the initial readback-counter reset / final readback copy. Each
// numbered stage above is a private dispatch helper on ForestVk (declared
// in forest_vk.hpp) that contains only the pipeline binding,
// push-data upload, dispatch, and any intra-pass barriers required by its
// internal loops.
//
// The per-frame heap binding is established once at the top of
// writeInstances(); every dispatch helper delivers its
// forest_shaderio::ShaderIO payload through pushForestShaderIO
// (vkCmdPushDataEXT).

#include "forest_vk.hpp"
#include "resource_heap_manager.hpp"  // ResourceHeapManager::cmdBindHeaps for the heap-only dispatches.

namespace {
// The forest compute pipelines are heap-only and have no
// VkPipelineLayout.  Push data is delivered via vkCmdPushDataEXT with
// the payload layout inferred from each shader's SPIR-V push_constant
// block (forest_shaderio::ShaderIO).  All dispatch helpers funnel
// through this one inline so the call sites stay short and a single
// grep finds every payload site when ShaderIO grows or shrinks.
inline void pushForestShaderIO(VkCommandBuffer cmd, const forest_shaderio::ShaderIO& shaderIO)
{
  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &shaderIO, .size = sizeof(forest_shaderio::ShaderIO)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);
}
}  // namespace

void ForestVk::resetReadbackCounters(VkCommandBuffer cmd, const InstanceWriteInfo& info)
{
  const uint32_t zero = 0u;
  vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                    offsetof(forest_shaderio::ForestShaderOutput, instanceCountInPtlas), sizeof(uint32_t), &zero);


  vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                    offsetof(forest_shaderio::ForestShaderOutput, writeInstanceCount), sizeof(uint32_t), &zero);
  vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                    offsetof(forest_shaderio::ForestShaderOutput, updateInstanceCount), sizeof(uint32_t), &zero);
  vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer, offsetof(forest_shaderio::ForestShaderOutput, updatedZones),
                    sizeof(uint32_t), &zero);
  vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                    offsetof(forest_shaderio::ForestShaderOutput, playerWakePushedBones), sizeof(uint32_t), &zero);
  // Reset here, before any dispatch and behind the barrier that follows, so the
  // value read back corresponds to one frame's cancellations: forest_2 is the
  // first pass to increment it, and a reset from inside a later pass would both
  // wipe that count and race its own workgroups.
  vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                    offsetof(forest_shaderio::ForestShaderOutput, canceledAllocations), sizeof(uint32_t), &zero);

  if(info.resetPtlas)
  {
    vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                      offsetof(forest_shaderio::ForestShaderOutput, numGroupsActiveAsGeometry), sizeof(uint32_t), &zero);
    vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                      offsetof(forest_shaderio::ForestShaderOutput, numGroupsActiveAsHeightmap), sizeof(uint32_t), &zero);
  }

  for(uint32_t i = 0; i < m_allocBucketCount; i++)
  {
    vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                      offsetof(forest_shaderio::ForestShaderOutput, allocBucketInfo[i].currentAllocRequestCount),
                      sizeof(uint32_t), &zero);
    vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                      offsetof(forest_shaderio::ForestShaderOutput, allocBucketInfo[i].allocKernelGroupCount.x),
                      sizeof(uint32_t), &zero);
  }
  if(info.resetPtlas)
  {
    for(uint32_t i = 0; i < forest_shaderio::RENDER_LOD_COUNT; i++)
    {
      vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                        offsetof(forest_shaderio::ForestShaderOutput, lodInfo[i].usedSlots), sizeof(uint32_t), &zero);
    }
  }


  uint32_t invalidIndex = ~0u;
  vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer,
                    offsetof(forest_shaderio::ForestShaderOutput, pickResultNodeIndex), sizeof(uint32_t), &invalidIndex);

  const uint32_t invalidLodDiagnostics[8] = {0, ~0u, ~0u, ~0u, 0, 0, 0, 0};
  vkCmdUpdateBuffer(cmd, m_readbackBufferDevice.buffer, offsetof(forest_shaderio::ForestShaderOutput, invalidLodCount),
                    sizeof(invalidLodDiagnostics), invalidLodDiagnostics);
}

// Setup: adaptive LOD budget. Runs before the passes read lodSwitchDistanceFactor,
// on the readback of the previous frame (headless runs wait for it in
// ForestElement::onUIRender).
// - Occupancy u above the high threshold shrinks the throttle by up to 2% per
//   frame, in proportion to how far u is into the remaining headroom.
// - Canceled allocations (plants missing this frame) add a 3% step, at most once
//   per readback round trip so the step does not repeat on readbacks that
//   predate the previous one.
// - Below the low threshold the throttle recovers by 0.2% per frame up to 1.
// LOD switches have no cross-fade, so the per-frame steps stay within what a
// walking camera already moves the LOD boundaries by.
void ForestVk::updateLodBudgetThrottle(const InstanceWriteInfo& info)
{
  constexpr float    kMaxProportionalStep   = 0.02f;
  constexpr float    kEmergencyStep         = 0.03f;
  constexpr float    kRecoveryStep          = 0.002f;
  constexpr uint32_t kReadbackLatencyFrames = 2;
  constexpr uint32_t kLogPeriodFrames       = 120;

  if(m_lodBudgetFramesSinceLog != ~0u)
    ++m_lodBudgetFramesSinceLog;
  if(m_lodBudgetFramesSinceEmergency != ~0u)
    ++m_lodBudgetFramesSinceEmergency;

  if(!info.adaptiveLodBudget)
  {
    m_lodBudgetThrottle = 1.f;
  }
  else if(info.resetPtlas)
  {
    // The reset frame frees every item and the next one reallocates them, so the
    // readbacks around it do not describe the steady state: hold the throttle.
    m_lodBudgetStaleReadbackFrames = kReadbackLatencyFrames + 1;
  }
  else if(m_lodBudgetStaleReadbackFrames > 0)
  {
    --m_lodBudgetStaleReadbackFrames;
  }
  // Frozen or hidden vegetation does not respond to the factor, and the max LOD
  // override can demand more than any factor saves.
  else if(m_readback != nullptr && m_itemCount != 0 && info.enabled && !info.freezeLod && !info.useMaxLodOverride)
  {
    const float high      = std::clamp(info.adaptiveLodBudgetHighOccupancy, 0.f, 0.999f);
    const float low       = std::min(info.adaptiveLodBudgetLowOccupancy, high);
    const float minFactor = std::clamp(info.adaptiveLodBudgetMinFactor, 0.01f, 1.f);
    const float occupancy = getItemOccupancy();

    float throttle = m_lodBudgetThrottle;
    if(occupancy > high)
      throttle *= 1.f - kMaxProportionalStep * std::min(1.f, (occupancy - high) / (1.f - high));
    if(m_readback->canceledAllocations != 0 && m_lodBudgetFramesSinceEmergency >= kReadbackLatencyFrames)
    {
      throttle *= 1.f - kEmergencyStep;
      m_lodBudgetFramesSinceEmergency = 0;
    }
    if(occupancy < low)
      throttle = std::min(1.f, throttle + kRecoveryStep);
    m_lodBudgetThrottle = std::clamp(throttle, minFactor, 1.f);
  }

  m_lodBudgetThrottleMin = std::min(m_lodBudgetThrottleMin, m_lodBudgetThrottle);

  const bool throttling = m_lodBudgetThrottle < 1.f;
  if(throttling != m_lodBudgetThrottling && m_lodBudgetFramesSinceLog >= kLogPeriodFrames)
  {
    if(throttling)
      LOGI("Forest LOD budget: item pool %.1f%% full, pulling LOD distances in\n", 100.f * getItemOccupancy());
    else
      LOGI("Forest LOD budget: LOD distances restored (lowest factor %.3f)\n", m_lodBudgetThrottleMin);
    m_lodBudgetThrottling     = throttling;
    m_lodBudgetFramesSinceLog = 0;
    if(!throttling)
      m_lodBudgetThrottleMin = 1.f;
  }
}

void ForestVk::buildShaderParameters(const InstanceWriteInfo& info, forest_shaderio::ShaderParameters& shaderParams) const
{
  shaderParams.activeGroups = m_numActiveGroups;

  shaderParams.groups                       = m_groups.address;
  shaderParams.groupStates                  = m_groupStates.address;
  shaderParams.plants                       = m_plants.address;
  shaderParams.uniquePlants                 = m_uniquePlants.address;
  shaderParams.plantStates                  = m_plantStates.address;
  shaderParams.plantNodes                   = m_plantNodes.address;
  shaderParams.writeInstances               = info.instanceWrites;
  shaderParams.writeInstancesCounterAddress = info.instanceWriteCountAddress;
#if FOREST_PTLAS_UPDATE_PATH
  shaderParams.updateInstances               = info.instanceUpdates;
  shaderParams.updateInstancesCounterAddress = info.instanceUpdateCountAddress;
#endif
  shaderParams.tlasInstanceDescriptors = info.tlasInstanceDescriptors;
  shaderParams.useRegularTlas          = info.useRegularTlas ? 1 : 0;

  shaderParams.eyePosition       = info.eyePosition;
  shaderParams.baseInstanceIndex = m_baseInstanceIndex;
  shaderParams.frameIndex        = info.frameIndex;

  for(uint32_t i = 0; i < forest_shaderio::RENDER_LOD_COUNT; i++)
  {
    shaderParams.lodSpecs[i].flags = forest_shaderio::LOD_FLAG_NONE;
  }
  shaderParams.allocBucketCount          = m_allocBucketCount;
  shaderParams.maxAllocRequestsPerBucket = m_maxAllocRequestsPerBucket;
  for(uint32_t i = 0; i < m_allocBucketCount; i++)
    shaderParams.allocBucketSlotSizes[i] = m_allocBucketSlotSizes[i];

  shaderParams.selectedPlantIndex       = info.selectedPlantIndex;
  shaderParams.selectedNodeIndexInPlant = info.selectedNodeIndexInPlant;
  shaderParams.pickQueryInstanceIndex   = info.pickQueryInstanceIndex;
  shaderParams.touchedPartitionsWritten = info.touchedPartitionsWritten;
  shaderParams.touchedPartitionsUpdated = info.touchedPartitionsUpdated;
  shaderParams.partitionCount           = info.partitionCount;

  shaderParams.sceneSizeX      = uint32_t(m_forest->size.x);
  shaderParams.sceneSizeZ      = uint32_t(m_forest->size.y);
  shaderParams.scene           = info.scene->sceneBuffer.address;
  shaderParams.windMode        = info.windMode;
  shaderParams.windStrength    = info.windStrength;
  shaderParams.windResolutionX = info.windResolution.x;
  shaderParams.windResolutionZ = info.windResolution.y;
  shaderParams.playerWake      = info.playerWake;

  shaderParams.terrainPhysicalToTexture =
      glm::vec2(float(double(1) / double(m_terrain->size.x)), float(double(1) / double(m_terrain->size.y)));
  shaderParams.terrainHeightScale    = m_terrain->maxHeight;
  shaderParams.terrainInstanceOffset = glm::vec2(-m_terrain->size.x * 0.5f, -m_terrain->size.y * 0.5f);

  // make sure the lod counts match between generator and rendering
  static_assert(forest_shaderio::RENDER_LOD_COUNT - 1 == PLANT_LODS);

  for(uint32_t i = 0; i < forest_shaderio::RENDER_LOD_COUNT; i++)
  {
    const LodWriteInfo& lodInfo = info.lodWriteInfos[i];

    forest_shaderio::LodSpec& lodSpec = shaderParams.lodSpecs[i];

    lodSpec.minimalScreenCoverage     = lodInfo.minimalScreenCoverage;
    lodSpec.animMinimalScreenCoverage = lodInfo.animMinimalScreenCoverage;

    if(info.enabled && lodInfo.enabled)
    {
      lodSpec.flags |= forest_shaderio::LOD_FLAG_ENABLED;
    }

    if(lodInfo.globalPartition)
    {
      lodSpec.flags |= forest_shaderio::LOD_FLAG_GLOBAL_PARTITION;
    }
  }


  shaderParams.freezeLod = info.freezeLod ? 1 : 0;


  shaderParams.animationStopDistance = info.animationStopDistance;

  shaderParams.viewProjection = info.viewProjection;


  shaderParams.useVisibilityBasedUpdate = info.useVisibilityBasedUpdate;

  shaderParams.resetPtlas      = info.resetPtlas;
  shaderParams.timeMs          = info.timeMs;
  shaderParams.itemsListsCount = m_itemCount;

  shaderParams.minLodOverride                 = info.useMinLodOverride ? uint32_t(info.minLodOverride) : ~0u;
  shaderParams.maxLodOverride                 = info.useMaxLodOverride ? uint32_t(info.maxLodOverride) : ~0u;
  shaderParams.lodSwitchDistanceFactor        = info.lodSwitchDistanceFactor * m_lodBudgetThrottle;
  shaderParams.outOfFrustumDistanceMultiplier = info.outOfFrustumDistanceMultiplier;

  // Wind-based LOD influence parameters
  shaderParams.windLodInfluence    = info.windLodInfluence;
  shaderParams.windLodMaxReduction = info.windLodMaxReduction;

  shaderParams.groupOps            = m_groupOpsBuffer.address;
  shaderParams.groupOpCountAddress = m_groupOpsDispatchBuffer.address;  // VkDispatchIndirectCommand::x

  shaderParams.textureSize         = m_textureBakerInfo.textureSize;
  shaderParams.groupHeightMaps     = m_textureBaker.groupHeightMapBuffer.address;
  shaderParams.groupStampDeltas    = m_textureBaker.groupStampDeltaBuffer.address;
  shaderParams.heightMap           = m_textureBaker.accumulatedHeightMapBuffer.address;
  shaderParams.stampMap            = m_textureBaker.accumulatedStampMapBuffer.address;
}

// Pass 1 (forest_1_cleanup_partitions): zero the per-zone instance counters
// before forest_2 / forest_3 repopulate them; on frame 0 also reset the
// zone->partition table.  Dispatched on the TLAS and PTLAS paths alike.
void ForestVk::dispatchCleanupPartitions(VkCommandBuffer cmd, const InstanceWriteInfo& info, const forest_shaderio::ShaderIO& shaderIO)
{
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines[e1CleanupPartitions]);
  pushForestShaderIO(cmd, shaderIO);

  uint32_t threadCount = std::max(scene_shaderio::getTotalZoneCount(), info.partitionCount);

  uint32_t groupCount = uint32_t((threadCount + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

  vkCmdDispatch(cmd, groupCount, 1, 1);
}

// Pass 2 (forest_2_update_groups): advance each group's INDIVIDUAL / GEOMETRY /
// HEIGHTMAP state against the camera; emits group ops into m_groupOpsBuffer and
// the indirect dispatch count that drives forest_3_register_plants.
void ForestVk::dispatchUpdateGroups(VkCommandBuffer cmd, const forest_shaderio::ShaderIO& shaderIO)
{
  {
    VkDispatchIndirectCommand dispatchCommand = {};
    dispatchCommand.x                         = 0;
    dispatchCommand.y                         = 1;
    dispatchCommand.z                         = 1;
    vkCmdUpdateBuffer(cmd, m_groupOpsDispatchBuffer.buffer, 0, sizeof(dispatchCommand), &dispatchCommand);
    memoryBarrier(cmd);
  }

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines[e2UpdateGroups]);
  pushForestShaderIO(cmd, shaderIO);
  uint32_t groupCount = uint32_t((m_numActiveGroups + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

  vkCmdDispatch(cmd, groupCount, 1, 1);
}

// Pass 3 (forest_3_register_plants): consume the group ops produced by pass 2 and
// drive per-plant near/far transitions (alloc / dealloc / appear / disappear, see header).
// Indirect dispatch picks up the group-op count written by pass 2.
void ForestVk::dispatchRegisterPlants(VkCommandBuffer cmd, const forest_shaderio::ShaderIO& shaderIO)
{
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines[e3RegisterPlants]);
  pushForestShaderIO(cmd, shaderIO);
  vkCmdDispatchIndirect(cmd, m_groupOpsDispatchBuffer.buffer, 0);
}

// Pass 3.z1 / 3.z2 / 3.z3 (forest_3_z1_propagate / z2_allocate / z3_finalize_partitions):
// PTLAS-only.  Build the zone occupancy mip chain, allocate partitions for occupied zones,
// and finalize the partition layout that pass 6 will write into.  Skipped in regular-TLAS mode.
void ForestVk::dispatchPtlasPartitionPasses(VkCommandBuffer cmd, const InstanceWriteInfo& info, forest_shaderio::ShaderIO& shaderIO)
{
  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Propagate zone occupancy");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines[e3Z1PropagateZoneOccupancy]);

    for(uint32_t i = 1; i < scene_shaderio::ZONES_MIP_LEVELS; i++)
    {
      shaderIO.passId = i;
      pushForestShaderIO(cmd, shaderIO);
      uint32_t groupCount =
          uint32_t((scene_shaderio::getZoneCountAtLevel(i) + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

      vkCmdDispatch(cmd, groupCount, 1, 1);
      memoryBarrier(cmd);
    }
  }
  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Allocate partitions");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines[e3Z2AllocatePartitions]);
    pushForestShaderIO(cmd, shaderIO);
    uint32_t groupCount =
        uint32_t((scene_shaderio::getTotalZoneCount() + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

    vkCmdDispatch(cmd, groupCount, 1, 1);
    memoryBarrier(cmd);
  }
  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Finalize partitions");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines[e3Z3FinalizePartitions]);
    pushForestShaderIO(cmd, shaderIO);
    uint32_t groupCount =
        uint32_t((scene_shaderio::getLeafZoneCount() + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

    vkCmdDispatch(cmd, groupCount, 1, 1);
    memoryBarrier(cmd);
  }
}

// Pass 4 (forest_4_cleanup_items): reclaim items flagged for deallocation by passes 2
// and 3 back into the free ring, leaving holes that pass 5 will fill.
void ForestVk::dispatchCleanupItems(VkCommandBuffer cmd, const forest_shaderio::ShaderIO& shaderIO)
{
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines[e4CleanupItems]);
  pushForestShaderIO(cmd, shaderIO);
  uint32_t groupCount = uint32_t((m_itemCount + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

  vkCmdDispatch(cmd, groupCount, 1, 1);
}

// Pass 5 (forest_5_allocate_plants): pull free items from the ring and assign them
// to plants requiring allocation.  Dispatched per bucket (node-count slot sizes, see
// computeAllocBuckets); each dispatch is indirect against the alloc kernel group count
// the earlier passes accumulate atomically.
// Buckets may overlap: they share only the free-ring counters, through atomics, and
// write disjoint items and plants. The barrier after the loop is the pass's trailing one.
void ForestVk::dispatchAllocateNearPlants(VkCommandBuffer cmd, forest_shaderio::ShaderIO& shaderIO)
{
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines[e5AllocateNearPlants]);
  for(uint32_t i = 0; i < m_allocBucketCount; i++)
  {
    shaderIO.passId = i;
    pushForestShaderIO(cmd, shaderIO);

    vkCmdDispatchIndirect(cmd, m_readbackBufferDevice.buffer,
                          offsetof(forest_shaderio::ForestShaderOutput, allocBucketInfo[i].allocKernelGroupCount.x));
  }
  memoryBarrier(cmd);
}

// Pass 6 (forest_6_write_instances): emit the final VkAccelerationStructureInstanceKHR
// (regular TLAS) / partition write descriptors (PTLAS) for every item that changed, and
// the removal records.  Output of this pass is what the renderer's TLAS build / PTLAS
// update consumes.
void ForestVk::dispatchWriteInstancesPass(VkCommandBuffer cmd, const forest_shaderio::ShaderIO& shaderIO)
{
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines[e6WriteInstances]);
  pushForestShaderIO(cmd, shaderIO);

  uint32_t groupCount = uint32_t((m_itemCount + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

  vkCmdDispatch(cmd, groupCount, 1, 1);
}

void ForestVk::writeInstances(VkCommandBuffer cmd, Resources& res, const InstanceWriteInfo& info)
{
  if(m_forest->plants.empty())
  {
    return;
  }

  // Every forest dispatch below runs on a heap-only pipeline
  // (VK_NULL_HANDLE layout, VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT).
  // cmdBindHeaps invalidates any descriptor-set state that earlier passes
  // left bound; downstream descriptor-set consumers re-establish their state.
  // DLSS-RR gets the explicit flip in Renderer::flipHeapToClassicBinding.
  assert(res.resourceHeap != nullptr && "ForestVk::writeInstances requires ResourceHeapManager.");
  res.resourceHeap->cmdBindHeaps(cmd);

  if(m_readback != nullptr)
    m_maxInstanceCountInPtlas = std::max(m_maxInstanceCountInPtlas, m_readback->instanceCountInPtlas);

  // The warnings below repeat at most once per this many frames.
  static constexpr uint32_t kWarningLogPeriodFrames = 120;

  if(m_readback != nullptr && m_readback->invalidLodCount != 0)
  {
    if(m_invalidLodLogCountdown == 0)
    {
      // frameIndex is the frame *consuming* the readback; the counters were
      // produced by the previous frame.
      LOGW("Forest invalid LOD: frame=%u count=%u firstPass=%u item=%u plant=%u lod=%u flags=0x%08x state=0x%08x\n",
           info.frameIndex, m_readback->invalidLodCount, m_readback->firstInvalidLodPass,
           m_readback->firstInvalidLodItemIndex, m_readback->firstInvalidLodPlantIndex, m_readback->firstInvalidLod,
           m_readback->firstInvalidLodItemFlags, m_readback->firstInvalidLodPlantState);
      m_invalidLodLogCountdown = kWarningLogPeriodFrames;
    }
    else
    {
      --m_invalidLodLogCountdown;
    }
  }

  // Rate-limited because a sustained overflow fires every frame. Which of the
  // two limits is hit tells them apart: freeItemsCount at or below zero is the
  // item pool, otherwise it is a per-bucket request list. Both mean the frame
  // asked for more plant instances than the budget estimated at load time, and
  // the max-LOD override is the fastest way to provoke it.
  if(m_readback != nullptr && m_readback->canceledAllocations != 0)
  {
    if(m_allocOverflowLogCountdown == 0)
    {
      LOGW("Forest allocation overflow: canceled=%u freeItems=%d itemsListsCount=%u maxAllocRequestsPerBucket=%u\n",
           m_readback->canceledAllocations, m_readback->freeItemsCount, m_itemCount, m_maxAllocRequestsPerBucket);
      m_allocOverflowLogCountdown = kWarningLogPeriodFrames;
    }
    else
    {
      --m_allocOverflowLogCountdown;
    }
  }

  // Outline: forest_2 moves each group between INDIVIDUAL, GEOMETRY and
  // HEIGHTMAP and records the changes as group ops; forest_3 re-selects the LOD
  // of every plant in those groups and, on a change, queues an allocation
  // request in the plant's slot-size bucket. forest_4 returns the items of
  // plants whose render mode changed to the free-item ring, forest_5 binds
  // queued requests to free items, and forest_6 writes the instance descriptors.

  updateLodBudgetThrottle(info);

  resetReadbackCounters(cmd, info);

  memoryBarrier(cmd);

  forest_shaderio::ShaderParameters shaderParams{};
  buildShaderParameters(info, shaderParams);

  // Zero-init: tlasAddress, bindlessTextureSlotsAddress and bindlessTextureCount
  // are only used by the terrain texture baker, which shares this push block.
  // The forest kernels never trace or sample through them and leave them zero.
  forest_shaderio::ShaderIO shaderIO{};
  shaderIO.params   = m_uniformBuffer.address;
  shaderIO.readback = m_readbackBufferDevice.address;
  // Forest reads the terrain height map through the descriptor heap.
  // Slots are owned by TerrainVk and wired into ForestVk by the
  // renderer's createScene path; they are stable across the per-frame
  // writeInstances call.
  shaderIO.terrainHeightMapTexSlot     = m_terrainHeightMapTexSlot;
  shaderIO.terrainHeightMapSamplerSlot = m_terrainHeightMapSamplerSlot;

  {
    vkCmdUpdateBuffer(cmd, m_uniformBuffer.buffer, 0, sizeof(forest_shaderio::ShaderParameters), &shaderParams);
    memoryBarrier(cmd);
  }

  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Cleanup partitions");
    dispatchCleanupPartitions(cmd, info, shaderIO);
    memoryBarrier(cmd);
  }

  // The group-op buffers only exist when there are groups (uploadRuntimeBuffers),
  // and pass 3 consumes what pass 2 writes, so both are skipped together.
  if(m_numActiveGroups != 0)
  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Update groups");
    dispatchUpdateGroups(cmd, shaderIO);
    memoryBarrier(cmd);
  }

  if(m_numActiveGroups != 0)
  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Register plants");
    dispatchRegisterPlants(cmd, shaderIO);
    memoryBarrier(cmd);
  }

  if(!info.useRegularTlas)
  {
    dispatchPtlasPartitionPasses(cmd, info, shaderIO);
  }

  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Cleanup");
    dispatchCleanupItems(cmd, shaderIO);
    memoryBarrier(cmd);
  }

  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Element allocation");
    dispatchAllocateNearPlants(cmd, shaderIO);
  }

  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Instance writes");
    dispatchWriteInstancesPass(cmd, shaderIO);
    memoryBarrier(cmd);
  }

  // Stage the per-frame counters back to host memory for the CPU-side statistics,
  // warnings and the adaptive LOD budget (instanceCountInPtlas, canceledAllocations, etc).
  VkBufferCopy cpy{};
  cpy.size = sizeof(forest_shaderio::ForestShaderOutput);
  vkCmdCopyBuffer(cmd, m_readbackBufferDevice.buffer, m_readbackBufferHost.buffer, 1, &cpy);
  transferToHostBarrier(cmd);
}
