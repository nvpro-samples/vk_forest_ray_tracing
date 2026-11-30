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

#pragma once

// accel_compaction.hpp --- BLAS compaction helper.
//
// Kept separate from scene_vk.hpp so that only the TU that compacts BLASes
// (forest_vk_init.cpp) compiles its body; the many other consumers of
// scene_vk.hpp do not pay for it.
//
// `CompactableAccel` is defined in scene_vk.hpp: it is the element type of
// ForestVk's m_elementAccelerationStructures container, so it must be visible
// wherever forest_vk.hpp is.

#include <cassert>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "nvutils/timers.hpp"
#include "nvvk/check_error.hpp"
#include "nvvk/debug_util.hpp"
#include "nvvk/resource_allocator.hpp"

#include "accel_buildinfo.hpp"
#include "resources.hpp"
#include "scene_vk.hpp"  // CompactableAccel

// Reads compacted-size queries from `qpool`, allocates a smaller AS for
// each entry, and copies (mode = COMPACT) the original into it.  Returns
// the total compacted byte count for memory tracking.
inline uint64_t compactAccelerationStructures(Resources&                     res,
                                              std::vector<CompactableAccel>& as,
                                              size_t                         querySize,
                                              VkQueryPool                    qpool,
                                              uint32_t                       queryIndex,
                                              bool                           destroyOriginal = true)
{
  if(querySize == 0)
    return 0;
  uint64_t                  compactSizeTotal = 0;
  nvutils::ScopedTimer      st("Compacting acceleration structures");
  std::vector<VkDeviceSize> compactSizes(querySize);
  const VkResult queryResult = vkGetQueryPoolResults(res.device, qpool, queryIndex, (uint32_t)compactSizes.size(),
                                                     compactSizes.size() * sizeof(VkDeviceSize), compactSizes.data(),
                                                     sizeof(VkDeviceSize), VK_QUERY_RESULT_WAIT_BIT);
  if(queryResult != VK_SUCCESS)
  {
    // Without the sizes every BLAS would be "compacted" into a zero-byte copy.
    LOGE("Compacted-size query failed (VkResult %d); keeping the uncompacted acceleration structures\n", int32_t(queryResult));
    return 0;
  }
  size_t allocFailures = 0;
  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    size_t                   internalQueryIndex = 0;
    for(size_t i = 0; i < as.size(); i++)
    {
      if(as[i].original.accel == VK_NULL_HANDLE)
      {
        continue;
      }
      // One query per non-null original, in order, querySize in total.
      if(internalQueryIndex >= compactSizes.size())
      {
        LOGE("More compactable BLASes than compacted-size queries (%zu); keeping the rest uncompacted\n", querySize);
        break;
      }
      VkDeviceSize compactSize = compactSizes[internalQueryIndex++];
      if(compactSize > 0)
      {
        VkAccelerationStructureCreateInfoKHR asCreateInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        asCreateInfo.size = compactSize;
        asCreateInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        // On failure `compacted` stays empty and the original is kept below.
        if(res.allocator->createAcceleration(as[i].compacted, asCreateInfo) != VK_SUCCESS)
        {
          allocFailures++;
          continue;
        }
        NVVK_DBG_CUSTOM_NAME(as[i].compacted.accel, as[i].memTrackerName);
        compactSizeTotal += compactSize;
        res.memoryTracker.addResource(as[i].memTrackerName, {MemoryTracker::eDeviceBuffer, compactSize, as[i].resourceCategory});

        VkCopyAccelerationStructureInfoKHR copyInfo{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
        copyInfo.src  = as[i].original.accel;
        copyInfo.dst  = as[i].compacted.accel;
        copyInfo.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
        // The copies are independent; the scope's submit-and-wait completes them all.
        vkCmdCopyAccelerationStructureKHR(cmd, &copyInfo);
      }
      else
      {
        // A zero compacted size means the size query failed; keep the original
        // acceleration structure rather than creating a zero-sized copy.
        LOGE("Compacted size query returned 0 for BLAS %zu; keeping the uncompacted BLAS\n", i);
      }
    }
  }
  if(allocFailures > 0)
    LOGE("Could not allocate %zu compacted BLASes; keeping them uncompacted\n", allocFailures);
  if(destroyOriginal)
  {
    for(size_t i = 0; i < as.size(); i++)
    {
      // A BLAS whose compaction was skipped (zero size query, failed
      // allocation) lives on in `original`; only the ones that were copied can go.
      if(as[i].compacted.accel != VK_NULL_HANDLE)
        res.allocator->destroyAcceleration(as[i].original);
    }
  }
  return compactSizeTotal;
}
