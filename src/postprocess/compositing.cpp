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

// Final display-resolution postprocess between DLSS-RR/fog and optional frame
// generation or capture. It builds bloom and local exposure, applies fog blur,
// tone maps, and writes the active output GBuffer.
//
// The heap-only pipeline receives resource slots through CompositingShaderIO;
// per-dispatch parameters are uploaded to the BDA-backed parameter buffer.

#include "compositing.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

#include "nvvk/check_error.hpp"
#include "nvvk/debug_util.hpp"
#include "nvvk/default_structs.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "resources.hpp"
#include "resource_heap_manager.hpp"


bool Compositing::recompile(Resources& res, bool dlssOffAccumulation, bool& invalidShaderNotified)
{
  nvutils::ScopedTimer st("Compiling compositing pipeline");

  // The shader picks the G-buffer heap array matching the output format.
  res.glslCompiler->defaultOptions();
  shaderc::CompileOptions options = res.outputImageCompileOptions(dlssOffAccumulation);

  // First-time failure: clear the latch so the render loop reports it (RayTracingPipeline::invalidShaderNotified).
  const bool rebuilt = res.rebuildHeapComputePipeline(pipeline, "shaders/postprocess/compositing.comp.glsl", &options);
  if(!rebuilt && pipeline == VK_NULL_HANDLE)
    invalidShaderNotified = false;
  return rebuilt;
}


bool Compositing::init(Resources& res)
{
  if(res.resourceHeap == nullptr || !res.resourceHeap->isSupported())
  {
    LOGE("Compositing::init: resource heap not available — pipeline requires VK_EXT_descriptor_heap.\n");
    return false;
  }

  // Idempotent: aux-pipeline recompile loops can call this multiple times.
  // Both the params buffer and the guide sampler slot live until deinit(),
  // so the first allocation is kept.
  if(m_paramsBuffer.buffer != VK_NULL_HANDLE)
  {
    return true;
  }

  // Per-pass UBO for CompositingShaderData, updated by vkCmdUpdateBuffer at
  // the head of each Compositing::dispatch.  Sized with headroom above the
  // struct so growing it does not require a resize every time.
  constexpr VkDeviceSize kParamsBufferSize = 320;
  static_assert(sizeof(render_shaderio::CompositingShaderData) <= kParamsBufferSize,
                "CompositingShaderData must fit in the per-pass UBO (resize kParamsBufferSize if expanded)");

  NVVK_CHECK(res.allocator->createBuffer(m_paramsBuffer, kParamsBufferSize,
                                         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
  NVVK_DBG_NAME(m_paramsBuffer.buffer);
  m_paramsAddress = m_paramsBuffer.address;

  // Shared linear / clamp-to-edge sampler reused by every guide-buffer
  // read in the compositing shader (mip 0 only).
  VkSamplerCreateInfo guideSamplerInfo{
      .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter    = VK_FILTER_LINEAR,
      .minFilter    = VK_FILTER_LINEAR,
      .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod       = 0.0f,
      .borderColor  = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
  };
  m_guideSamplerSlot = res.resourceHeap->acquireSamplerSlot(guideSamplerInfo);
  return true;
}


void Compositing::dispatch(VkCommandBuffer                               cmd,
                           Resources&                                    res,
                           glm::uvec3                                    blockCount,
                           const render_shaderio::CompositingShaderData& params,
                           render_shaderio::CompositingShaderIO          slots)
{
  // Every pass reuses the same BDA-backed parameter range. Complete the prior
  // shader read before overwriting that range for the next dispatch. The
  // tonemapping pass also clears the luminance partials: subgroups that never
  // reach the luminance code leave their slot untouched.
  const bool clearLumaPartials = params.passId == PASS_TONEMAPPING && m_lumaPartials.buffer != VK_NULL_HANDLE;
  VkBufferMemoryBarrier overwriteBarriers[2]{
      {
          .sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask       = VK_ACCESS_SHADER_READ_BIT,
          .dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer              = m_paramsBuffer.buffer,
          .offset              = 0,
          .size                = sizeof(params),
      },
      {
          .sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask       = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer              = m_lumaPartials.buffer,
          .offset              = 0,
          .size                = VK_WHOLE_SIZE,
      },
  };
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                       clearLumaPartials ? 2 : 1, overwriteBarriers, 0, nullptr);

  // vkCmdUpdateBuffer captures the CPU payload while recording; the barriers
  // on both sides make it a per-dispatch snapshot on the GPU.
  vkCmdUpdateBuffer(cmd, m_paramsBuffer.buffer, 0, sizeof(params), &params);
  if(clearLumaPartials)
  {
    vkCmdFillBuffer(cmd, m_lumaPartials.buffer, 0, VK_WHOLE_SIZE, 0u);
  }

  // Synchronize the transfer writes before the dispatch reads them through
  // buffer_reference; otherwise the shader could observe stale parameters.
  VkBufferMemoryBarrier uploadBarriers[2]{
      {
          .sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
          .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer              = m_paramsBuffer.buffer,
          .offset              = 0,
          .size                = sizeof(params),
      },
      {
          .sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
          .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer              = m_lumaPartials.buffer,
          .offset              = 0,
          .size                = VK_WHOLE_SIZE,
      },
  };
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                       clearLumaPartials ? 2 : 1, uploadBarriers, 0, nullptr);

  // Resolve the BDAs into the IO struct, then bind + push + dispatch.  The
  // renderer never needs to know the params and partials buffers exist.
  slots.paramsAddress        = m_paramsAddress;
  slots.lumaPartialsAddress  = m_lumaPartials.address;
  slots.lumaPartialsPerGroup = m_lumaPartialsPerGroup;

  assert(res.resourceHeap != nullptr && "Compositing::dispatch requires ResourceHeapManager (heap-only pipeline).");
  res.resourceHeap->cmdBindHeaps(cmd);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &slots, .size = sizeof(slots)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);

  vkCmdDispatch(cmd, blockCount.x, blockCount.y, blockCount.z);
}


void Compositing::releaseScratchHeapSlots(Resources& res)
{
  if(res.resourceHeap == nullptr)
    return;

  const auto release = [&](uint32_t& slot) {
    if(slot != ResourceHeapManager::kInvalidImageSlot)
    {
      res.resourceHeap->releaseImageSlot(slot);
      slot = ResourceHeapManager::kInvalidImageSlot;
    }
  };
  release(m_bloomASlot);
  release(m_bloomBSlot);
  release(m_fogBlurSlot);
  release(m_localLumaWriteSlot);
  release(m_localLumaSampledSlot);
  for(uint32_t& slot : m_localBaseScratchSlots)
    release(slot);
  for(uint32_t& slot : m_localBaseHistorySlots)
    release(slot);
  if(m_localLumaSamplerSlot != ResourceHeapManager::kInvalidImageSlot)
  {
    res.resourceHeap->releaseSamplerSlot(m_localLumaSamplerSlot);
    m_localLumaSamplerSlot = ResourceHeapManager::kInvalidImageSlot;
  }
}


void Compositing::resizeOutput(Resources& res, const nvvk::QueueInfo& queue, VkExtent2D outputSize, VkFormat beautyFormat)
{
  vkDeviceWaitIdle(res.device);
  invalidateLocalBaseHistory();

  // Heap slots track the underlying VkImage one-to-one — when the image
  // is recreated below, the slots must be released first and re-acquired
  // against the fresh handles.  Sampler slot is also released because
  // the maxLod we hand the descriptor depends on the mip count of the
  // freshly allocated localLuma image.
  releaseScratchHeapSlots(res);
  destroyOutputResources(res);

  // ---- bloom ping-pong buffers, 1/BLOOM_DOWNSCALE resolution -------------
  const uint32_t bloomWidth  = (outputSize.width + BLOOM_DOWNSCALE - 1) / BLOOM_DOWNSCALE;
  const uint32_t bloomHeight = (outputSize.height + BLOOM_DOWNSCALE - 1) / BLOOM_DOWNSCALE;

  VkImageCreateInfo bloomInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  bloomInfo.imageType     = VK_IMAGE_TYPE_2D;
  bloomInfo.format        = VK_FORMAT_R16G16B16A16_SFLOAT;
  bloomInfo.extent        = VkExtent3D{bloomWidth, bloomHeight, 1};
  bloomInfo.mipLevels     = 1;
  bloomInfo.arrayLayers   = 1;
  bloomInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
  bloomInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
  bloomInfo.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  bloomInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
  bloomInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

  NVVK_CHECK(res.allocator->createImage(bloomA, bloomInfo, DEFAULT_VkImageViewCreateInfo));
  NVVK_DBG_NAME(bloomA.image);
  NVVK_CHECK(res.allocator->createImage(bloomB, bloomInfo, DEFAULT_VkImageViewCreateInfo));
  NVVK_DBG_NAME(bloomB.image);
  {
    const VkDeviceSize bloomSize = VkDeviceSize(bloomWidth) * bloomHeight * 8;  // R16G16B16A16_SFLOAT = 8 bpp
    res.memoryTracker.addResource("Bloom buffer A", {MemoryTracker::eDeviceImage, bloomSize});
    res.memoryTracker.addResource("Bloom buffer B", {MemoryTracker::eDeviceImage, bloomSize});
  }


  // ---- fog blur intermediate (full output resolution) --------------------
  VkImageCreateInfo fogBlurInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  fogBlurInfo.imageType = VK_IMAGE_TYPE_2D;
  // Follows the beauty attachment, not a hard-coded rgba16f: this image is
  // the vkCmdCopyImage destination for it (see resizeOutput's declaration).
  fogBlurInfo.format      = beautyFormat;
  fogBlurInfo.extent      = VkExtent3D{outputSize.width, outputSize.height, 1};
  fogBlurInfo.mipLevels   = 1;
  fogBlurInfo.arrayLayers = 1;
  fogBlurInfo.samples     = VK_SAMPLE_COUNT_1_BIT;
  fogBlurInfo.tiling      = VK_IMAGE_TILING_OPTIMAL;
  // SAMPLED_BIT is mandatory under the typeless-slot contract
  // documented in resource_heap_manager.hpp -- every heap-bound image
  // must carry it, regardless of whether the shader samples from it
  // or only `imageLoad`s/`imageStore`s through the storage arrays
  // (the compositing shader only does the latter here, via
  // `COMPOSITING_IMAGE_FOG_BLUR_INPUT = HEAP_RW_IMAGES[...]`, the same
  // format-forked array the beauty buffer uses).
  // TRANSFER_DST is for the pre-blur color copy.
  fogBlurInfo.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  fogBlurInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
  fogBlurInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

  NVVK_CHECK(res.allocator->createImage(fogBlurBuffer, fogBlurInfo, DEFAULT_VkImageViewCreateInfo));
  NVVK_DBG_NAME(fogBlurBuffer.image);
  const VkDeviceSize fogBlurBpp = (beautyFormat == VK_FORMAT_R32G32B32A32_SFLOAT) ? 16 : 8;
  res.memoryTracker.addResource("Fog blur buffer", {MemoryTracker::eDeviceImage,
                                                    VkDeviceSize(outputSize.width) * outputSize.height * fogBlurBpp});

  // ---- local adaptive grading luminance + mip chain ----------------------
  const uint32_t lumaW              = outputSize.width;
  const uint32_t lumaH              = outputSize.height;
  const uint32_t availableMipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max({lumaW, lumaH, 1u})))) + 1;
  const uint32_t mipCount           = std::min(availableMipLevels, 3u);
  localLumaMipLevels                = mipCount;

  VkImageCreateInfo lumaInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  lumaInfo.imageType     = VK_IMAGE_TYPE_2D;
  lumaInfo.format        = VK_FORMAT_R16_SFLOAT;
  lumaInfo.extent        = VkExtent3D{lumaW, lumaH, 1};
  lumaInfo.mipLevels     = mipCount;
  lumaInfo.arrayLayers   = 1;
  lumaInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
  lumaInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
  lumaInfo.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                           | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  lumaInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
  lumaInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

  NVVK_CHECK(res.allocator->createImage(localLuma, lumaInfo, DEFAULT_VkImageViewCreateInfo));
  NVVK_DBG_NAME(localLuma.image);
  {
    VkDeviceSize lumaTotalSize = 0;
    uint32_t     mw = lumaW, mh = lumaH;
    for(uint32_t m = 0; m < mipCount; m++)
    {
      lumaTotalSize += VkDeviceSize(mw) * mh * 2;  // R16_SFLOAT = 2 bpp
      mw = std::max(1u, mw / 2);
      mh = std::max(1u, mh / 2);
    }
    res.memoryTracker.addResource("Local luminance image", {MemoryTracker::eDeviceImage, lumaTotalSize});
  }

  const uint32_t    baseWidth  = (outputSize.width + LOCAL_EXPOSURE_DOWNSCALE - 1) / LOCAL_EXPOSURE_DOWNSCALE;
  const uint32_t    baseHeight = (outputSize.height + LOCAL_EXPOSURE_DOWNSCALE - 1) / LOCAL_EXPOSURE_DOWNSCALE;
  VkImageCreateInfo baseScratchInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  baseScratchInfo.imageType     = VK_IMAGE_TYPE_2D;
  baseScratchInfo.format        = VK_FORMAT_R16_SFLOAT;
  baseScratchInfo.extent        = VkExtent3D{baseWidth, baseHeight, 1};
  baseScratchInfo.mipLevels     = 1;
  baseScratchInfo.arrayLayers   = 1;
  baseScratchInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
  baseScratchInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
  baseScratchInfo.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  baseScratchInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
  baseScratchInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

  const VkDeviceSize baseScratchSize = VkDeviceSize(baseWidth) * baseHeight * 2;
  for(uint32_t i = 0; i < localBaseScratch.size(); i++)
  {
    NVVK_CHECK(res.allocator->createImage(localBaseScratch[i], baseScratchInfo, DEFAULT_VkImageViewCreateInfo));
    NVVK_DBG_NAME(localBaseScratch[i].image);
    res.memoryTracker.addResource(i == 0 ? "Local exposure scratch A" : "Local exposure scratch B",
                                  {MemoryTracker::eDeviceImage, baseScratchSize});
  }
  for(uint32_t i = 0; i < localBaseHistory.size(); i++)
  {
    NVVK_CHECK(res.allocator->createImage(localBaseHistory[i], baseScratchInfo, DEFAULT_VkImageViewCreateInfo));
    NVVK_DBG_NAME(localBaseHistory[i].image);
    res.memoryTracker.addResource(i == 0 ? "Local exposure history A" : "Local exposure history B",
                                  {MemoryTracker::eDeviceImage, baseScratchSize});
  }

  // ---- eye-adaptation partials of the tonemapping pass ------------------
  {
    // One slot per subgroup at the smallest subgroup size the device may run
    // the tonemapping pass with.
    VkPhysicalDeviceVulkan13Properties props13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceProperties2        props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &props13};
    vkGetPhysicalDeviceProperties2(res.allocator->getPhysicalDevice(), &props2);
    const uint32_t minSubgroupSize = std::max(4u, props13.minSubgroupSize);
    m_lumaPartialsPerGroup = std::max(1u, (COMPOSITING_BLOCK_SIZE_X * COMPOSITING_BLOCK_SIZE_Y) / minSubgroupSize);

    const uint32_t     groupsX = (outputSize.width + COMPOSITING_BLOCK_SIZE_X - 1) / COMPOSITING_BLOCK_SIZE_X;
    const uint32_t     groupsY = (outputSize.height + COMPOSITING_BLOCK_SIZE_Y - 1) / COMPOSITING_BLOCK_SIZE_Y;
    const VkDeviceSize bytes   = VkDeviceSize(groupsX) * groupsY * m_lumaPartialsPerGroup * sizeof(glm::vec2);
    NVVK_CHECK(res.allocator->createBuffer(m_lumaPartials, bytes,
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                           VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
    NVVK_DBG_NAME(m_lumaPartials.buffer);
    res.memoryTracker.addResource("Compositing luma partials", {MemoryTracker::eDeviceBuffer, bytes});
  }

  // Linear filtering is used when mip 2 is resampled into the 1/8-resolution
  // exposure base.
  VkSamplerCreateInfo lumaSamplerInfo = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  lumaSamplerInfo.magFilter           = VK_FILTER_LINEAR;
  lumaSamplerInfo.minFilter           = VK_FILTER_LINEAR;
  lumaSamplerInfo.mipmapMode          = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  lumaSamplerInfo.addressModeU        = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  lumaSamplerInfo.addressModeV        = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  lumaSamplerInfo.addressModeW        = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  lumaSamplerInfo.maxLod              = static_cast<float>(mipCount - 1);

  // Every output image lives in GENERAL: each one is storage-written by one
  // pass and sampled or transferred by another. History persists across
  // frames; the scratch images are overwritten every frame.
  {
    const std::array<VkImage, 8> images{bloomA.image,
                                        bloomB.image,
                                        fogBlurBuffer.image,
                                        localLuma.image,
                                        localBaseScratch[0].image,
                                        localBaseScratch[1].image,
                                        localBaseHistory[0].image,
                                        localBaseHistory[1].image};

    const VkAccessFlags access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT
                                 | VK_ACCESS_TRANSFER_WRITE_BIT;
    std::array<VkImageMemoryBarrier, images.size()> toGeneral{};
    for(size_t i = 0; i < images.size(); i++)
    {
      VkImageMemoryBarrier& barrier = toGeneral[i];
      barrier                       = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      barrier.dstAccessMask         = access;
      barrier.oldLayout             = VK_IMAGE_LAYOUT_UNDEFINED;
      barrier.newLayout             = VK_IMAGE_LAYOUT_GENERAL;
      barrier.srcQueueFamilyIndex   = VK_QUEUE_FAMILY_IGNORED;
      barrier.dstQueueFamilyIndex   = VK_QUEUE_FAMILY_IGNORED;
      barrier.image                 = images[i];
      barrier.subresourceRange      = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
    }
    nvvk::ScopeCommandBuffer scopeCmd(res.device, queue);
    vkCmdPipelineBarrier(scopeCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, uint32_t(toGeneral.size()), toGeneral.data());
  }

  // ---- (re)acquire heap slots for the freshly created images ------------
  // Each heap slot is written against the new VkImage handle, since the
  // image it pointed at was destroyed above.  Sampled and storage access of
  // the same image share a slot — heap descriptors are typeless, the shader
  // picks the array.
  if(res.resourceHeap == nullptr || !res.resourceHeap->isSupported())
  {
    LOGE("Compositing::resizeOutput: resource heap not available — heap-only pipeline can't be used.\n");
    return;
  }

  m_bloomASlot  = res.resourceHeap->acquireImageSlot();
  m_bloomBSlot  = res.resourceHeap->acquireImageSlot();
  m_fogBlurSlot = res.resourceHeap->acquireImageSlot();
  NVVK_CHECK(res.resourceHeap->writeStorageImage(m_bloomASlot, bloomA.image, bloomInfo.format, VK_IMAGE_LAYOUT_GENERAL));
  NVVK_CHECK(res.resourceHeap->writeStorageImage(m_bloomBSlot, bloomB.image, bloomInfo.format, VK_IMAGE_LAYOUT_GENERAL));
  NVVK_CHECK(res.resourceHeap->writeStorageImage(m_fogBlurSlot, fogBlurBuffer.image, fogBlurInfo.format, VK_IMAGE_LAYOUT_GENERAL));

  // Local luma: two slots needed.
  //   writeSlot   : storage view, mip 0 — PASS_LUMA_WRITE imageStore target
  //                (heapStorageImages2D_r16f_wo, format-qualified r16f).
  //   sampledSlot : three-mip sampled view used by the base downsample pass.
  m_localLumaWriteSlot   = res.resourceHeap->acquireImageSlot();
  m_localLumaSampledSlot = res.resourceHeap->acquireImageSlot();
  NVVK_CHECK(res.resourceHeap->writeStorageImage(m_localLumaWriteSlot, localLuma.image, lumaInfo.format, VK_IMAGE_LAYOUT_GENERAL));
  NVVK_CHECK(res.resourceHeap->writeSampledImageWithMips(m_localLumaSampledSlot, localLuma.image, lumaInfo.format,
                                                         VK_IMAGE_LAYOUT_GENERAL, mipCount, 1, VK_IMAGE_VIEW_TYPE_2D));

  // Sampler slots are deduplicated by VkSamplerCreateInfo; maxLod tracks the
  // new mip count, so a different mip count yields a different slot.
  m_localLumaSamplerSlot = res.resourceHeap->acquireSamplerSlot(lumaSamplerInfo);

  for(uint32_t i = 0; i < localBaseScratch.size(); i++)
  {
    m_localBaseScratchSlots[i] = res.resourceHeap->acquireImageSlot();
    NVVK_CHECK(res.resourceHeap->writeStorageImage(m_localBaseScratchSlots[i], localBaseScratch[i].image,
                                                   baseScratchInfo.format, VK_IMAGE_LAYOUT_GENERAL));
  }
  for(uint32_t i = 0; i < localBaseHistory.size(); i++)
  {
    m_localBaseHistorySlots[i] = res.resourceHeap->acquireImageSlot();
    NVVK_CHECK(res.resourceHeap->writeStorageImage(m_localBaseHistorySlots[i], localBaseHistory[i].image,
                                                   baseScratchInfo.format, VK_IMAGE_LAYOUT_GENERAL));
  }
}


void Compositing::deinit(Resources& res)
{
  invalidateLocalBaseHistory();
  vkDestroyPipeline(res.device, pipeline, nullptr);
  pipeline = VK_NULL_HANDLE;

  releaseScratchHeapSlots(res);

  if(res.resourceHeap != nullptr && m_guideSamplerSlot != ResourceHeapManager::kInvalidImageSlot)
  {
    res.resourceHeap->releaseSamplerSlot(m_guideSamplerSlot);
    m_guideSamplerSlot = ResourceHeapManager::kInvalidImageSlot;
  }

  if(m_paramsBuffer.buffer != VK_NULL_HANDLE)
  {
    res.allocator->destroyBuffer(m_paramsBuffer);
    m_paramsBuffer  = {};
    m_paramsAddress = 0;
  }
  destroyOutputResources(res);
}


void Compositing::destroyOutputResources(Resources& res)
{
  const auto destroyImage = [&](nvvk::Image& image, const char* name) {
    if(image.image != VK_NULL_HANDLE)
    {
      res.memoryTracker.removeResource(name);
      res.allocator->destroyImage(image);
      image = {};
    }
  };
  destroyImage(bloomA, "Bloom buffer A");
  destroyImage(bloomB, "Bloom buffer B");
  destroyImage(fogBlurBuffer, "Fog blur buffer");
  destroyImage(localLuma, "Local luminance image");
  localLumaMipLevels = 0;
  destroyImage(localBaseScratch[0], "Local exposure scratch A");
  destroyImage(localBaseScratch[1], "Local exposure scratch B");
  destroyImage(localBaseHistory[0], "Local exposure history A");
  destroyImage(localBaseHistory[1], "Local exposure history B");

  if(m_lumaPartials.buffer != VK_NULL_HANDLE)
  {
    res.memoryTracker.removeResource("Compositing luma partials");
    res.allocator->destroyBuffer(m_lumaPartials);
    m_lumaPartials = {};
  }
}
