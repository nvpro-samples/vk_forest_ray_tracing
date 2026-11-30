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

// FogRayMarch — implementation.  First post-process stage in the chain (see
// postprocess.hpp).  Reads the AO + color GBuffer attachments, the sky
// env-map, the noise volume, the terrain heightmap, and FrameInfo /
// SkyParameters / FroxelConfig — all through descriptor-heap slots and BDA
// ferried via FogComputePushConstant.

#include "fog_ray_march.hpp"

#include <algorithm>
#include <cassert>

#include "nvvk/check_error.hpp"
#include "nvvk/debug_util.hpp"
#include "nvvk/default_structs.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "resources.hpp"
#include "resource_heap_manager.hpp"


bool FogRayMarch::recompile(Resources& res, bool dlssOffAccumulation)
{
  nvutils::ScopedTimer st("Compiling fog compute pipeline");

  // The output-image macros select the heapStorageImages2D_rgba16f vs
  // heapStorageImages2D_rgba32f array in heap_resources.h.
  res.glslCompiler->defaultOptions();
  shaderc::CompileOptions options = res.outputImageCompileOptions(dlssOffAccumulation);

  // The march and the apply pass are separate SPIR-V modules, not one kernel
  // demuxed on a passId: the march carries the ray-query + light-grid register
  // footprint, and the apply pass runs veilDivisor^2 times as many threads.
  // Sharing a pipeline would run those threads at the march's occupancy.
  const bool marchOk = res.rebuildHeapComputePipeline(pipeline, "shaders/postprocess/fog_raymarch.comp.glsl", &options);
  const bool applyOk = res.rebuildHeapComputePipeline(applyPipeline, "shaders/postprocess/fog_apply.comp.glsl", &options);
  return marchOk && applyOk;
}


void FogRayMarch::releaseVeil(Resources& res)
{
  for(uint32_t i = 0; i < 2; i++)
  {
    if(res.resourceHeap != nullptr && m_veilSlot[i] != ResourceHeapManager::kInvalidImageSlot)
      res.resourceHeap->releaseImageSlot(m_veilSlot[i]);
    m_veilSlot[i] = ResourceHeapManager::kInvalidImageSlot;

    if(m_veil[i].image != VK_NULL_HANDLE)
    {
      res.memoryTracker.removeResource(i == 0 ? "Fog veil buffer" : "Fog veil history buffer");
      res.allocator->destroyImage(m_veil[i]);
      m_veil[i] = {};
    }
  }
  m_veilExtent   = {0, 0};
  m_veilCur      = 0;
  m_historyValid = false;
}


void FogRayMarch::resizeVeil(Resources& res, const nvvk::QueueInfo& queue, VkExtent2D renderSize, uint32_t divisor)
{
  vkDeviceWaitIdle(res.device);

  // The heap slot tracks the underlying VkImage one-to-one, so it has to be
  // released before the image is recreated and re-acquired against the fresh
  // handle (same contract Compositing::resizeOutput follows).
  releaseVeil(res);

  m_veilDivisor = std::max(1u, divisor);
  if(renderSize.width == 0 || renderSize.height == 0)
    return;

  // Round UP: the last veil texel along each axis may represent a partial
  // block, and its representative render pixel is clamped into range by the
  // shader. Rounding down would leave the right/bottom edge with no veil.
  m_veilExtent = {(renderSize.width + m_veilDivisor - 1) / m_veilDivisor, (renderSize.height + m_veilDivisor - 1) / m_veilDivisor};

  if(res.resourceHeap == nullptr)
  {
    LOGE("FogRayMarch::resizeVeil: resource heap not available — heap-only pipeline can't be used.\n");
    m_veilExtent = {0, 0};
    return;
  }

  VkImageCreateInfo veilInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  veilInfo.imageType   = VK_IMAGE_TYPE_2D;
  veilInfo.format      = VK_FORMAT_R16G16B16A16_SFLOAT;
  veilInfo.extent      = VkExtent3D{m_veilExtent.width, m_veilExtent.height, 1};
  veilInfo.mipLevels   = 1;
  veilInfo.arrayLayers = 1;
  veilInfo.samples     = VK_SAMPLE_COUNT_1_BIT;
  veilInfo.tiling      = VK_IMAGE_TILING_OPTIMAL;
  // SAMPLED_BIT is mandatory under the typeless-slot contract documented in
  // resource_heap_manager.hpp -- every heap-bound image must carry it even
  // though both fog shaders only imageLoad/imageStore through the storage
  // array (heapStorageImages2D_rgba16f).
  veilInfo.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  veilInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
  veilInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

  // Two veils (ping-pong: this frame's march writes one, reads the other as the
  // temporal history). A failed allocation leaves veilReady() false, and the
  // fog passes are skipped.
  for(uint32_t i = 0; i < 2; i++)
  {
    if(res.allocator->createImage(m_veil[i], veilInfo, DEFAULT_VkImageViewCreateInfo) != VK_SUCCESS)
    {
      LOGE("FogRayMarch::resizeVeil: failed to create the fog veil\n");
      releaseVeil(res);
      return;
    }
    NVVK_DBG_NAME(m_veil[i].image);
    res.memoryTracker.addResource(i == 0 ? "Fog veil buffer" : "Fog veil history buffer",
                                  {MemoryTracker::eDeviceImage, VkDeviceSize(m_veilExtent.width) * m_veilExtent.height * 8});

    {
      nvvk::ScopeCommandBuffer scopeCmd(res.device, queue);
      VkImageMemoryBarrier     barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      barrier.srcAccessMask    = 0;
      barrier.dstAccessMask    = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
      barrier.oldLayout        = VK_IMAGE_LAYOUT_UNDEFINED;
      barrier.newLayout        = VK_IMAGE_LAYOUT_GENERAL;
      barrier.image            = m_veil[i].image;
      barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      vkCmdPipelineBarrier(scopeCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                           nullptr, 0, nullptr, 1, &barrier);
    }

    m_veilSlot[i] = res.resourceHeap->acquireImageSlot();
    NVVK_CHECK(res.resourceHeap->writeStorageImage(m_veilSlot[i], m_veil[i].image, veilInfo.format, VK_IMAGE_LAYOUT_GENERAL));
  }
}


// Shared by both dispatches — only the pipeline and the grid differ.
static void dispatchOne(VkCommandBuffer cmd, Resources& res, VkPipeline pipe, glm::uvec3 blockCount, const render_shaderio::FogComputePushConstant& pc)
{
  // Re-establish the heap binding before the pipeline is bound (for both
  // dispatches; cmdBindHeaps on an already-bound heap is near-free). Caller is
  // responsible for restoring descriptor-set state afterwards: per
  // VK_EXT_descriptor_heap, cmdBindHeaps invalidates currently-bound sets, and
  // DLSS-RR / Streamline expect descriptor-set state before they run. See
  // Renderer::runFogCompute for the flip-back call.
  if(pipe == VK_NULL_HANDLE)
    return;  // The shader failed to compile; fog is skipped until a recompile succeeds.
  assert(res.resourceHeap != nullptr && "FogRayMarch requires ResourceHeapManager (heap-only pipeline).");
  res.resourceHeap->cmdBindHeaps(cmd);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);

  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &pc, .size = sizeof(pc)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);

  vkCmdDispatch(cmd, blockCount.x, blockCount.y, blockCount.z);
}


void FogRayMarch::dispatch(VkCommandBuffer cmd, Resources& res, glm::uvec3 blockCount, const render_shaderio::FogComputePushConstant& pc)
{
  dispatchOne(cmd, res, pipeline, blockCount, pc);
}


void FogRayMarch::dispatchApply(VkCommandBuffer cmd, Resources& res, glm::uvec3 blockCount, const render_shaderio::FogComputePushConstant& pc)
{
  dispatchOne(cmd, res, applyPipeline, blockCount, pc);
}


void FogRayMarch::deinit(Resources& res)
{
  vkDestroyPipeline(res.device, pipeline, nullptr);
  pipeline = VK_NULL_HANDLE;
  vkDestroyPipeline(res.device, applyPipeline, nullptr);
  applyPipeline = VK_NULL_HANDLE;
  releaseVeil(res);
}
