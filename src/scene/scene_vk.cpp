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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>

// stb_image / stb_dxt implementations live in scene_vk_textures.cpp
// (the TU that actually consumes stbi_load / stb_compress_dxt_block).
#include "scene_vk.hpp"
#include "resources.hpp"
#include "resource_heap_manager.hpp"  // ResourceHeapManager::kInvalidImageSlot for per-texture slot release.
#include "nvvk/mipmaps.hpp"           // nvvk::mipLevels

using bc_compress_shaderio::BcCompressPush;

// Generate mips 1..N-1 for `image` via vkCmdBlitImage2 (LINEAR), given a
// fully-populated mip 0 already in `srcLayoutOfMip0`.  On exit *every*
// mip (including 0) is in SHADER_READ_ONLY_OPTIMAL so the BC compression
// dispatch can sample it directly; a single mip only gets that transition.
//
// Used by the BC1/3 and BC5 compression paths, the displacement
// normalization path and the plain texture upload in scene_vk_textures.cpp.
void cmdBlitGenerateMipChain(VkCommandBuffer cmd, VkImage image, uint32_t w, uint32_t h, uint32_t mipLevels, VkImageLayout srcLayoutOfMip0)
{
  if(mipLevels <= 1)
  {
    // Also orders the readers after whatever wrote mip 0 (e.g. the
    // displacement normalization, which leaves it in GENERAL).
    if(srcLayoutOfMip0 != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      nvvk::cmdImageMemoryBarrier(cmd, {image, srcLayoutOfMip0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
    return;
  }

  VkImageSubresourceRange subresourceRange{
      .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel   = 0,
      .levelCount     = 1,
      .baseArrayLayer = 0,
      .layerCount     = 1,
  };

  VkImageMemoryBarrier2 barrier = nvvk::makeImageMemoryBarrier(
      {.image = image, .oldLayout = srcLayoutOfMip0, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, .subresourceRange = subresourceRange});

  VkDependencyInfo depInfo{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier};
  vkCmdPipelineBarrier2(cmd, &depInfo);

  // Only mip 0 contains uploaded data; the generated levels discard their previous contents.
  barrier.oldLayout                     = VK_IMAGE_LAYOUT_UNDEFINED;
  barrier.newLayout                     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  barrier.dstAccessMask                 = VK_ACCESS_2_TRANSFER_WRITE_BIT;
  barrier.subresourceRange.baseMipLevel = 1;
  barrier.subresourceRange.levelCount   = VK_REMAINING_MIP_LEVELS;
  vkCmdPipelineBarrier2(cmd, &depInfo);

  int32_t mipWidth = int32_t(w), mipHeight = int32_t(h);

  VkImageBlit2 blitRegion{
      .sType          = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
      .srcSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
      .dstSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
  };
  VkBlitImageInfo2 blitInfo{
      .sType          = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
      .srcImage       = image,
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage       = image,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount    = 1,
      .pRegions       = &blitRegion,
      .filter         = VK_FILTER_LINEAR,
  };

  for(uint32_t i = 1; i < mipLevels; i++)
  {
    blitRegion.srcSubresource.mipLevel = i - 1;
    blitRegion.srcOffsets[1]           = {mipWidth, mipHeight, 1};
    blitRegion.dstSubresource.mipLevel = i;
    blitRegion.dstOffsets[1]           = {mipWidth > 1 ? mipWidth / 2 : 1, mipHeight > 1 ? mipHeight / 2 : 1, 1};
    vkCmdBlitImage2(cmd, &blitInfo);

    barrier.subresourceRange.baseMipLevel = i;
    barrier.subresourceRange.levelCount   = 1;
    barrier.oldLayout                     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout                     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcStageMask                  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.srcAccessMask                 = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask                  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.dstAccessMask                 = VK_ACCESS_2_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier2(cmd, &depInfo);

    if(mipWidth > 1)
      mipWidth /= 2;
    if(mipHeight > 1)
      mipHeight /= 2;
  }

  // All mips end up in SHADER_READ_ONLY_OPTIMAL so the BC compression
  // dispatch can sample them.  The destination stage/access are inferred
  // from the target layout via nvvk's standard helper.
  const std::tuple<VkPipelineStageFlags2, VkAccessFlags2> transition =
      nvvk::inferPipelineStageAccessTuple(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  barrier.subresourceRange.baseMipLevel = 0;
  barrier.subresourceRange.levelCount   = VK_REMAINING_MIP_LEVELS;
  barrier.oldLayout                     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  barrier.newLayout                     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  barrier.srcStageMask                  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
  barrier.srcAccessMask                 = VK_ACCESS_2_TRANSFER_READ_BIT;
  barrier.dstStageMask                  = std::get<0>(transition);
  barrier.dstAccessMask                 = std::get<1>(transition);
  vkCmdPipelineBarrier2(cmd, &depInfo);
}

namespace {

float srgb8ToLinear(uint8_t v)
{
  const float srgb = float(v) / 255.0f;
  if(srgb <= 0.04045f)
    return srgb / 12.92f;
  return std::pow((srgb + 0.055f) / 1.055f, 2.4f);
}

uint8_t linearToByte(float v)
{
  v = std::clamp(v, 0.0f, 1.0f);
  return uint8_t(std::lround(v * 255.0f));
}

uint8_t linearToSrgb8(float v)
{
  v                = std::clamp(v, 0.0f, 1.0f);
  const float srgb = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
  return linearToByte(srgb);
}

float decodeColorByte(uint8_t v, bool srgb)
{
  return srgb ? srgb8ToLinear(v) : float(v) / 255.0f;
}

uint8_t encodeColorByte(float v, bool srgb)
{
  return srgb ? linearToSrgb8(v) : linearToByte(v);
}

}  // namespace

std::vector<std::vector<uint8_t>> SceneVk::generateAlphaWeightedColorMipChain(const uint8_t* rgbaData,
                                                                              uint32_t       w,
                                                                              uint32_t       h,
                                                                              uint32_t       mipLevels,
                                                                              bool           srgb)
{
  std::vector<std::vector<uint8_t>> mips;
  mips.reserve(mipLevels);
  mips.emplace_back(rgbaData, rgbaData + size_t(w) * h * 4);

  uint32_t srcW = w;
  uint32_t srcH = h;
  for(uint32_t mip = 1; mip < mipLevels; ++mip)
  {
    const uint32_t dstW = std::max(1u, srcW / 2u);
    const uint32_t dstH = std::max(1u, srcH / 2u);

    const std::vector<uint8_t>& src = mips.back();
    std::vector<uint8_t>        dst(size_t(dstW) * dstH * 4);

    for(uint32_t y = 0; y < dstH; ++y)
    {
      const float    srcY0 = float(y) * float(srcH) / float(dstH);
      const float    srcY1 = float(y + 1) * float(srcH) / float(dstH);
      const uint32_t iy0   = uint32_t(std::floor(srcY0));
      const uint32_t iy1   = std::min(srcH, uint32_t(std::ceil(srcY1)));

      for(uint32_t x = 0; x < dstW; ++x)
      {
        const float    srcX0 = float(x) * float(srcW) / float(dstW);
        const float    srcX1 = float(x + 1) * float(srcW) / float(dstW);
        const uint32_t ix0   = uint32_t(std::floor(srcX0));
        const uint32_t ix1   = std::min(srcW, uint32_t(std::ceil(srcX1)));

        float alphaSum       = 0.0f;
        float coverageSum    = 0.0f;
        float alphaWeightSum = 0.0f;
        float weightedRgb[3] = {0.0f, 0.0f, 0.0f};
        float fallbackRgb[3] = {0.0f, 0.0f, 0.0f};

        for(uint32_t sy = iy0; sy < iy1; ++sy)
        {
          const float yWeight = std::max(0.0f, std::min(float(sy + 1), srcY1) - std::max(float(sy), srcY0));
          for(uint32_t sx = ix0; sx < ix1; ++sx)
          {
            const float xWeight = std::max(0.0f, std::min(float(sx + 1), srcX1) - std::max(float(sx), srcX0));
            const float weight  = xWeight * yWeight;
            if(weight <= 0.0f)
              continue;

            const size_t srcIdx = (size_t(sy) * srcW + sx) * 4;
            const float  alpha  = float(src[srcIdx + 3]) / 255.0f;
            const float  aw     = alpha * weight;

            const float rgb[3] = {decodeColorByte(src[srcIdx + 0], srgb), decodeColorByte(src[srcIdx + 1], srgb),
                                  decodeColorByte(src[srcIdx + 2], srgb)};
            weightedRgb[0] += rgb[0] * aw;
            weightedRgb[1] += rgb[1] * aw;
            weightedRgb[2] += rgb[2] * aw;
            fallbackRgb[0] += rgb[0] * weight;
            fallbackRgb[1] += rgb[1] * weight;
            fallbackRgb[2] += rgb[2] * weight;
            alphaWeightSum += aw;
            alphaSum += alpha * weight;
            coverageSum += weight;
          }
        }

        const size_t dstIdx = (size_t(y) * dstW + x) * 4;
        if(alphaWeightSum > 0.0f)
        {
          dst[dstIdx + 0] = encodeColorByte(weightedRgb[0] / alphaWeightSum, srgb);
          dst[dstIdx + 1] = encodeColorByte(weightedRgb[1] / alphaWeightSum, srgb);
          dst[dstIdx + 2] = encodeColorByte(weightedRgb[2] / alphaWeightSum, srgb);
        }
        else
        {
          dst[dstIdx + 0] = encodeColorByte(coverageSum > 0.0f ? fallbackRgb[0] / coverageSum : 0.0f, srgb);
          dst[dstIdx + 1] = encodeColorByte(coverageSum > 0.0f ? fallbackRgb[1] / coverageSum : 0.0f, srgb);
          dst[dstIdx + 2] = encodeColorByte(coverageSum > 0.0f ? fallbackRgb[2] / coverageSum : 0.0f, srgb);
        }
        dst[dstIdx + 3] = linearToByte(coverageSum > 0.0f ? alphaSum / coverageSum : 0.0f);
      }
    }

    mips.push_back(std::move(dst));
    srcW = dstW;
    srcH = dstH;
  }

  return mips;
}

// Uploads one tightly packed level per entry of `rgbaMips` into a newly created
// `image`; the uploader takes each level from UNDEFINED through TRANSFER_DST to
// SHADER_READ_ONLY_OPTIMAL around its copy.
void SceneVk::uploadRgbaMipChain(Resources& res, nvvk::Image& image, const std::vector<std::vector<uint8_t>>& rgbaMips, uint32_t w, uint32_t h, uint32_t mipLevels)
{
  for(uint32_t mip = 0; mip < mipLevels; ++mip)
  {
    const uint32_t mipW = std::max(1u, w >> mip);
    const uint32_t mipH = std::max(1u, h >> mip);
    VkImageSubresourceLayers subresource{.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = mip, .baseArrayLayer = 0, .layerCount = 1};
    // The uploader tracks one layout per image; every level starts out undefined.
    image.descriptor.imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    NVVK_CHECK(res.uploader->appendImageSub(image, {0, 0, 0}, {mipW, mipH, 1}, subresource, rgbaMips[mip].size(),
                                            rgbaMips[mip].data(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
  }

  res.flushUploads();
}


// Big hammer barrier covering shader / transfer / acceleration-structure
// stages.  Declared in scene_vk.hpp.
void memoryBarrier(VkCommandBuffer cmd)
{
  VkMemoryBarrier      mb{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT
                                      | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR
                                      | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT
                                      | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
                                      | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
  VkPipelineStageFlags srcDstStage{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
  vkCmdPipelineBarrier(cmd, srcDstStage, srcDstStage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}


namespace {

// Hard cap of lights per grid cell; the compute shader drops (and rolls back)
// inserts above it.  lightGridIndices costs numCells x 2 KiB.
constexpr uint32_t kMaxLightsPerCell = 512;

// Estimates the longest light list in the grid: each light registers into its home cell and the 8
// neighbors (scene_update_light_grid.comp.glsl), so a cell collects the lights homed around it.
uint32_t maxLightGridListLength(const std::vector<light_shaderio::LightRenderData>& lights, glm::vec2 terrainSize, glm::uvec2 resolution)
{
  if(lights.empty() || resolution.x == 0 || resolution.y == 0 || terrainSize.x <= 0.0f || terrainSize.y <= 0.0f)
    return 0;
  std::vector<uint32_t> homeCount(size_t(resolution.x) * resolution.y, 0);
  for(const light_shaderio::LightRenderData& light : lights)
  {
    const glm::vec2  normalized = (glm::vec2(light.position.x, light.position.z) + terrainSize * 0.5f) / terrainSize;
    const glm::uvec2 cell =
        glm::uvec2(glm::clamp(normalized * glm::vec2(resolution), glm::vec2(0.0f), glm::vec2(resolution) - 1.0f));
    homeCount[size_t(cell.y) * resolution.x + cell.x]++;
  }
  uint32_t longest = 0;
  for(int32_t y = 0; y < int32_t(resolution.y); y++)
  {
    for(int32_t x = 0; x < int32_t(resolution.x); x++)
    {
      uint32_t list = 0;
      for(int32_t dy = -1; dy <= 1; dy++)
        for(int32_t dx = -1; dx <= 1; dx++)
        {
          const int32_t nx = x + dx;
          const int32_t ny = y + dy;
          if(nx >= 0 && ny >= 0 && nx < int32_t(resolution.x) && ny < int32_t(resolution.y))
            list += homeCount[size_t(ny) * resolution.x + nx];
        }
      longest = std::max(longest, list);
    }
  }
  return longest;
}

}  // namespace

// Allocates the spatial light grid (cell offsets, indices, atomic
// counters), uploads the per-cell offsets (i * kMaxLightsPerCell), and creates the
// `scene_update_light_grid.comp.glsl` compute pipeline.  Idempotent: calling
// it again tears the previous grid down (`deinitLightGrid`) and rebuilds it
// at the new size; the light buffers themselves are left alone.
void SceneVk::initLightGrid(Resources& res, glm::vec2 terrainSize, float cellSize)
{
  deinitLightGrid(res);

  // Whole cells covering the terrain; at least one so a degenerate size still
  // gets valid buffers.
  lightGridResolution = glm::max(glm::uvec2(1u), glm::uvec2(glm::ceil(terrainSize / cellSize)));
  // getLightGridCell maps positions with terrainSize / gridResolution, so the
  // real cell is at most cellSize wide; publish that width so registration
  // radii (range / cellSize) never under-cover.
  const glm::vec2 effectiveCell = terrainSize / glm::vec2(lightGridResolution);
  if(effectiveCell.x > 0.0f && effectiveCell.y > 0.0f)
    cellSize = std::min(effectiveCell.x, effectiveCell.y);

  uint32_t numCells = lightGridResolution.x * lightGridResolution.y;

  NVVK_CHECK(res.allocator->createBuffer(lightGridCellOffsets, sizeof(uint32_t) * numCells,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                             | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
  NVVK_DBG_NAME(lightGridCellOffsets.buffer);
  res.memoryTracker.addResource("Light grid cell offsets", {MemoryTracker::eDeviceBuffer, sizeof(uint32_t) * numCells});

  NVVK_CHECK(res.allocator->createBuffer(lightGridIndices, sizeof(uint32_t) * numCells * kMaxLightsPerCell,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                             | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
  NVVK_DBG_NAME(lightGridIndices.buffer);
  res.memoryTracker.addResource("Light grid indices", {MemoryTracker::eDeviceBuffer, sizeof(uint32_t) * numCells * kMaxLightsPerCell});

  // Atomic insertion counters live in their own buffer so we can clear
  // them with a single `vkCmdFillBuffer` at the start of `updateLightGrid`.
  NVVK_CHECK(res.allocator->createBuffer(lightGridCellCounters, sizeof(uint32_t) * numCells,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                             | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
  NVVK_DBG_NAME(lightGridCellCounters.buffer);
  res.memoryTracker.addResource("Light grid cell counters", {MemoryTracker::eDeviceBuffer, sizeof(uint32_t) * numCells});

  // Seed render data with valid buffer addresses but `lights = 0` and
  // `lightCount = 0` — the sampling shaders short-circuit when the count
  // is zero, so this is safe to bind before any lights are uploaded.
  // `lightBaseMaterialIndex` keeps the value Renderer::initLightsVk set.
  lightGridRenderData.terrainSize            = terrainSize;
  lightGridRenderData.gridResolution         = lightGridResolution;
  lightGridRenderData.cellSize               = cellSize;
  lightGridRenderData.cellOffsets            = lightGridCellOffsets.address;
  lightGridRenderData.indices                = lightGridIndices.address;
  lightGridRenderData.lights                 = 0;
  lightGridRenderData.cellCounters           = lightGridCellCounters.address;
  lightGridRenderData.lightCount             = 0u;
  lightGridRenderData._pad1                  = 0u;


  // SHADER_DEVICE_ADDRESS is needed because the heap-only RT pipeline
  // reaches this UBO through `rtb.lightGridConfigAddress`. Without it
  // `lightGridConfigBuffer.address` reads back as 0 and rgen/rchit fault
  // on the first `lightGridConfig.*` dereference.
  NVVK_CHECK(res.allocator->createBuffer(lightGridConfigBuffer, sizeof(light_shaderio::LightGridRenderData),
                                         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                             | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
  NVVK_DBG_NAME(lightGridConfigBuffer.buffer);
  res.memoryTracker.addResource("Light grid config", {MemoryTracker::eDeviceBuffer, sizeof(light_shaderio::LightGridRenderData)});

  // Pre-populate the config buffer so shaders that bind it before
  // `updateLightGrid` runs (e.g. on the very first frame) don't read garbage.
  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    vkCmdUpdateBuffer(cmd, lightGridConfigBuffer.buffer, 0, sizeof(light_shaderio::LightGridRenderData), &lightGridRenderData);
  }

  // Each cell pre-claims a fixed-size slot in `lightGridIndices`; we
  // never reshuffle, the compute shader just appends within its slot
  // up to `kMaxLightsPerCell`.
  std::vector<uint32_t> offsets(numCells);
  for(uint32_t i = 0; i < numCells; i++)
  {
    offsets[i] = i * kMaxLightsPerCell;
  }

  {
    NVVK_CHECK(res.uploader->appendBuffer(lightGridCellOffsets, 0, std::span(offsets)));
    res.finishUploads();
  }
  res.uploader->releaseCompletedAllocations();

  // Compile shader
  shaderc::SpvCompilationResult shaderModule =
      res.compileShader("shaders/scene/scene_update_light_grid.comp.glsl", shaderc_compute_shader);
  if(shaderModule.GetCompilationStatus() != shaderc_compilation_status_success)
  {
    LOGE("Failed to compile scene_update_light_grid.comp.glsl: %s\n", shaderModule.GetErrorMessage().c_str());
    return;
  }

  // Heap-only pipeline (pipelineLayout = VK_NULL_HANDLE); the
  // LightGridRenderData UBO is reached through the push block's
  // gridConfigAddress, the same buffer the RT pipeline dereferences through
  // RtLightGridConfigBuf.
  lightGridPipeline = res.createHeapComputePipeline(shaderModule);
  if(lightGridPipeline == VK_NULL_HANDLE)
  {
    LOGE("Failed to create light grid compute pipeline\n");
  }
}

// Waits for the device to go idle before a light-buffer teardown.  During
// staged startup this runs on the loader worker (initLightGrid) while the
// render thread is still submitting splash frames. Vulkan requires
// device-idle calls to be externally synchronized with every queue, so the
// wait is handed to the queue-owning thread in that case (and runs inline
// when the loading dispatcher is not active).
static void waitForLightBuffersIdle(Resources& res)
{
  LoadingScreen::instance().dispatchToMainThreadAndWait([&] { NVVK_CHECK(vkDeviceWaitIdle(res.device)); });
}

void SceneVk::deinitLightGrid(Resources& res)
{
  // The grid buffers may still be in flight in command buffers from
  // previous frames; wait for the GPU to drain before tearing them down.
  waitForLightBuffersIdle(res);

  if(lightGridPipeline)
  {
    vkDestroyPipeline(res.device, lightGridPipeline, nullptr);
    lightGridPipeline = VK_NULL_HANDLE;
  }

  res.memoryTracker.removeResource("Light grid cell offsets");
  res.memoryTracker.removeResource("Light grid indices");
  res.memoryTracker.removeResource("Light grid config");
  res.memoryTracker.removeResource("Light grid cell counters");

  if(lightGridCellOffsets.buffer)
    res.allocator->destroyBuffer(lightGridCellOffsets);
  if(lightGridIndices.buffer)
    res.allocator->destroyBuffer(lightGridIndices);
  if(lightGridConfigBuffer.buffer)
    res.allocator->destroyBuffer(lightGridConfigBuffer);
  if(lightGridCellCounters.buffer)
    res.allocator->destroyBuffer(lightGridCellCounters);

  lightGridCellOffsets  = {};
  lightGridIndices      = {};
  lightGridConfigBuffer = {};
  lightGridCellCounters = {};
}

// Releases the light render / metadata buffers, their host-visible staging
// mirrors and anything still parked in `bufferDestroyQueue`.  Only `deinit`
// calls this: the buffers are (re)allocated on demand by
// `uploadLightRenderData`, so a light-grid resize must leave them alone.
void SceneVk::deinitLightBuffers(Resources& res)
{
  waitForLightBuffersIdle(res);

  res.memoryTracker.removeResource("Light render data");
  res.memoryTracker.removeResource("Light render staging");
  res.memoryTracker.removeResource("Light metadata");
  res.memoryTracker.removeResource("Light metadata staging");

  for(nvvk::Buffer& buffer : bufferDestroyQueue)
  {
    res.allocator->destroyBuffer(buffer);
  }
  bufferDestroyQueue.clear();

  if(lightRenderBuffer.buffer)
    res.allocator->destroyBuffer(lightRenderBuffer);
  if(lightMetadataBuffer.buffer)
    res.allocator->destroyBuffer(lightMetadataBuffer);
  if(lightRenderStagingBuffer.buffer)
    res.allocator->destroyBuffer(lightRenderStagingBuffer);
  if(lightMetadataStagingBuffer.buffer)
    res.allocator->destroyBuffer(lightMetadataStagingBuffer);

  lightRenderBuffer          = {};
  lightMetadataBuffer        = {};
  lightRenderStagingBuffer   = {};
  lightMetadataStagingBuffer = {};
}

// Allocates `buffer` with `capacityBytes` when it is missing or too small
// for `requiredBytes`, queueing the old one for deferred destruction. Sizing
// by capacity rather than by need lets uploadLightRange append the per-frame
// dynamic tail without the buffers ever growing again. Returns true when a
// new buffer was created so the caller can name it.
static bool ensureLightBufferCapacity(Resources&                 res,
                                      nvvk::Buffer&              buffer,
                                      size_t                     requiredBytes,
                                      size_t                     capacityBytes,
                                      bool                       hostStaging,
                                      const char*                trackerName,
                                      std::vector<nvvk::Buffer>& destroyQueue)
{
  if(buffer.buffer != VK_NULL_HANDLE && buffer.bufferSize >= requiredBytes)
    return false;
  if(buffer.buffer != VK_NULL_HANDLE)
    destroyQueue.push_back(buffer);

  res.memoryTracker.removeResource(trackerName);
  if(hostStaging)
  {
    NVVK_CHECK(res.allocator->createBuffer(buffer, capacityBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU,
                                           VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));
  }
  else
  {
    NVVK_CHECK(res.allocator->createBuffer(buffer, capacityBytes,
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                               | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
  }
  res.memoryTracker.addResource(trackerName, {hostStaging ? MemoryTracker::eHostBuffer : MemoryTracker::eDeviceBuffer, capacityBytes});
  return true;
}

// Makes freshly transferred ranges of the two light buffers visible to the
// compute and ray-tracing stages. The render buffer also gets SHADER_WRITE
// because lights_update.comp.glsl rewrites positions in it; a null metadata
// buffer skips the second barrier.
static void lightBufferTransferBarrier(VkCommandBuffer cmd,
                                       VkBuffer        renderBuffer,
                                       VkDeviceSize    renderOffset,
                                       VkDeviceSize    renderBytes,
                                       VkBuffer        metadataBuffer,
                                       VkDeviceSize    metadataOffset,
                                       VkDeviceSize    metadataBytes)
{
  VkBufferMemoryBarrier barriers[2]  = {{.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                         .srcAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
                                         .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                         .buffer              = renderBuffer,
                                         .offset              = renderOffset,
                                         .size                = renderBytes},
                                        {.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                         .srcAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
                                         .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
                                         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                         .buffer              = metadataBuffer,
                                         .offset              = metadataOffset,
                                         .size                = metadataBytes}};
  const uint32_t        barrierCount = (metadataBuffer != VK_NULL_HANDLE) ? 2u : 1u;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 0,
                       nullptr, barrierCount, barriers, 0, nullptr);
}

// Re-uploads `lights` and `lightMetadata` to GPU in full through the
// host-visible staging mirrors.  The device buffers are grown on demand to
// hold max(lights.size(), capacityLights) entries; retired buffers go through
// `bufferDestroyQueue` so they are only destroyed after a `vkDeviceWaitIdle`
// on the next call (no in-flight use-after-free).  Called when the static
// prefix of the light list changes; the per-frame dynamic tail goes through
// uploadLightRange instead.
void SceneVk::uploadLightRenderData(VkCommandBuffer cmd, Resources& res, uint32_t capacityLights)
{
  if(!bufferDestroyQueue.empty())
  {
    // Retired buffers are released after a device-wide wait, which stalls the
    // device whenever the light list grows; the light list changes rarely.
    waitForLightBuffersIdle(res);
    for(auto& b : bufferDestroyQueue)
    {
      res.allocator->destroyBuffer(b);
    }
    bufferDestroyQueue.clear();
  }

  // No lights: tear the buffers down (queued for deferred destroy) and
  // bail out.  Shaders see `lightCount = 0` via the config buffer and
  // skip the sampling path entirely.
  if(lights.empty())
  {
    for(nvvk::Buffer* buffer : {&lightRenderBuffer, &lightMetadataBuffer, &lightRenderStagingBuffer, &lightMetadataStagingBuffer})
    {
      if(buffer->buffer)
      {
        bufferDestroyQueue.push_back(*buffer);
        *buffer = {};
      }
    }
    return;
  }

  // Grow-only, sized for the capacity hint: a shrinking list keeps its
  // oversized buffers, so dynamic lights spawning and despawning never
  // thrash allocations.
  const size_t capacity      = std::max<size_t>(lights.size(), capacityLights);
  const size_t renderBytes   = lights.size() * sizeof(light_shaderio::LightRenderData);
  const size_t metadataBytes = lightMetadata.size() * sizeof(light_shaderio::LightMetadata);
  if(ensureLightBufferCapacity(res, lightRenderBuffer, renderBytes, capacity * sizeof(light_shaderio::LightRenderData),
                               false, "Light render data", bufferDestroyQueue))
    NVVK_DBG_NAME(lightRenderBuffer.buffer);
  if(ensureLightBufferCapacity(res, lightRenderStagingBuffer, renderBytes, capacity * sizeof(light_shaderio::LightRenderData),
                               true, "Light render staging", bufferDestroyQueue))
    NVVK_DBG_NAME(lightRenderStagingBuffer.buffer);
  if(!lightMetadata.empty())
  {
    if(ensureLightBufferCapacity(res, lightMetadataBuffer, metadataBytes, capacity * sizeof(light_shaderio::LightMetadata),
                                 false, "Light metadata", bufferDestroyQueue))
      NVVK_DBG_NAME(lightMetadataBuffer.buffer);
    if(ensureLightBufferCapacity(res, lightMetadataStagingBuffer, metadataBytes, capacity * sizeof(light_shaderio::LightMetadata),
                                 true, "Light metadata staging", bufferDestroyQueue))
      NVVK_DBG_NAME(lightMetadataStagingBuffer.buffer);
  }

  memcpy(lightRenderStagingBuffer.mapping, lights.data(), renderBytes);
  VkBufferCopy lightCopyRegion{.srcOffset = 0, .dstOffset = 0, .size = renderBytes};
  vkCmdCopyBuffer(cmd, lightRenderStagingBuffer.buffer, lightRenderBuffer.buffer, 1, &lightCopyRegion);

  if(!lightMetadata.empty())
  {
    memcpy(lightMetadataStagingBuffer.mapping, lightMetadata.data(), metadataBytes);
    VkBufferCopy metadataCopyRegion{.srcOffset = 0, .dstOffset = 0, .size = metadataBytes};
    vkCmdCopyBuffer(cmd, lightMetadataStagingBuffer.buffer, lightMetadataBuffer.buffer, 1, &metadataCopyRegion);
  }

  lightBufferTransferBarrier(cmd, lightRenderBuffer.buffer, 0, renderBytes,
                             lightMetadata.empty() ? VK_NULL_HANDLE : lightMetadataBuffer.buffer, 0, metadataBytes);

  // Overflowing inserts are dropped in atomic order, so the surviving lights
  // change from frame to frame: they flicker and the light estimator is biased.
  const uint32_t longestList = maxLightGridListLength(lights, lightGridRenderData.terrainSize, lightGridResolution);
  if(longestList > kMaxLightsPerCell)
    LOGW("Light grid: up to %u lights share one cell list (capacity %u); lower the light density\n", longestList, kMaxLightsPerCell);
}

// Re-sends lights[first, first + count) and their metadata straight from the
// command buffer with vkCmdUpdateBuffer, so no staging memory is shared
// between frames in flight.  The range must fit the existing device buffers
// (lightBufferCapacity) and kMaxLightRangeUpload; the caller falls back to
// uploadLightRenderData otherwise.
void SceneVk::uploadLightRange(VkCommandBuffer cmd, uint32_t first, uint32_t count)
{
  if(count == 0)
    return;
  assert(count <= kMaxLightRangeUpload && first + count <= lightBufferCapacity());
  assert(first + count <= lights.size() && first + count <= lightMetadata.size());

  const VkDeviceSize renderOffset   = VkDeviceSize(first) * sizeof(light_shaderio::LightRenderData);
  const VkDeviceSize renderBytes    = VkDeviceSize(count) * sizeof(light_shaderio::LightRenderData);
  const VkDeviceSize metadataOffset = VkDeviceSize(first) * sizeof(light_shaderio::LightMetadata);
  const VkDeviceSize metadataBytes  = VkDeviceSize(count) * sizeof(light_shaderio::LightMetadata);
  vkCmdUpdateBuffer(cmd, lightRenderBuffer.buffer, renderOffset, renderBytes, lights.data() + first);
  vkCmdUpdateBuffer(cmd, lightMetadataBuffer.buffer, metadataOffset, metadataBytes, lightMetadata.data() + first);

  lightBufferTransferBarrier(cmd, lightRenderBuffer.buffer, renderOffset, renderBytes, lightMetadataBuffer.buffer,
                             metadataOffset, metadataBytes);
}

uint32_t SceneVk::lightBufferCapacity() const
{
  if(lightRenderBuffer.buffer == VK_NULL_HANDLE || lightMetadataBuffer.buffer == VK_NULL_HANDLE)
    return 0;
  return uint32_t(std::min(lightRenderBuffer.bufferSize / sizeof(light_shaderio::LightRenderData),
                           lightMetadataBuffer.bufferSize / sizeof(light_shaderio::LightMetadata)));
}

// Per-frame: clears the atomic insertion counters, refreshes the
// config UBO with the live `lightCount` and addresses, then dispatches
// `scene_update_light_grid.comp.glsl` (one workgroup per
// LIGHT_GRID_WORKGROUP_SIZE lights).  Ends with one barrier on the index
// and counter buffers whose destination covers the ray-tracing shaders and
// the froxel compute pass.
void SceneVk::updateLightGrid(VkCommandBuffer cmd, Resources& res)
{
  if(lightGridPipeline == VK_NULL_HANDLE)
    return;

  // Makes the vkCmdUpdateBuffer of the config buffer visible to `dstStages`, which
  // read it through buffer references (storage reads) as well as a uniform binding.
  auto configBarrier = [&](VkPipelineStageFlags dstStages) {
    VkBufferMemoryBarrier barrier{
        .sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer              = lightGridConfigBuffer.buffer,
        .offset              = 0,
        .size                = VK_WHOLE_SIZE,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, dstStages, 0, 0, nullptr, 1, &barrier, 0, nullptr);
  };

  if(lights.empty())
  {
    if(lightGridRenderData.lightCount == 0u)
      return;

    lightGridRenderData.lightCount = 0u;
    lightGridRenderData.lights     = 0;
    vkCmdUpdateBuffer(cmd, lightGridConfigBuffer.buffer, 0, sizeof(light_shaderio::LightGridRenderData), &lightGridRenderData);

    configBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR);
    return;
  }

  vkCmdFillBuffer(cmd, lightGridCellCounters.buffer, 0, VK_WHOLE_SIZE, 0);

  VkBufferMemoryBarrier fillBarrier{
      .sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer              = lightGridCellCounters.buffer,
      .offset              = 0,
      .size                = VK_WHOLE_SIZE,
  };
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1,
                       &fillBarrier, 0, nullptr);

  lightGridRenderData.cellOffsets  = lightGridCellOffsets.address;
  lightGridRenderData.indices      = lightGridIndices.address;
  lightGridRenderData.lightCount   = static_cast<uint32_t>(lights.size());
  lightGridRenderData.lights       = lightRenderBuffer.address;
  lightGridRenderData.cellCounters = lightGridCellCounters.address;

  vkCmdUpdateBuffer(cmd, lightGridConfigBuffer.buffer, 0, sizeof(light_shaderio::LightGridRenderData), &lightGridRenderData);

  configBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR);

  // Heap-only pipeline.  cmdBindHeaps re-establishes the heap even
  // though this dispatch doesn't sample any images — required by
  // VK_EXT_descriptor_heap whenever a VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT
  // pipeline is bound after descriptor-set state was last touched.
  assert(res.resourceHeap != nullptr && "SceneVk::updateLightGrid requires ResourceHeapManager (heap-only pipeline).");
  res.resourceHeap->cmdBindHeaps(cmd);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lightGridPipeline);

  light_shaderio::LightGridPush pushConst{
      .lightCount        = static_cast<uint32_t>(lights.size()),
      .maxLightsPerCell  = kMaxLightsPerCell,
      .lights            = lightRenderBuffer.address,
      .cellCounters      = lightGridCellCounters.address,
      .gridConfigAddress = lightGridConfigBuffer.address,
  };

  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &pushConst, .size = sizeof(pushConst)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);

  constexpr uint32_t kGroupSize = light_shaderio::LIGHT_GRID_WORKGROUP_SIZE;
  uint32_t           workGroups = std::max(1u, (static_cast<uint32_t>(lights.size()) + kGroupSize - 1) / kGroupSize);
  vkCmdDispatch(cmd, workGroups, 1, 1);

  // Two-stage downstream: ray-tracing shaders sample the grid for
  // direct lighting, the froxel compute pass samples it for
  // volumetric.  Both must see the writes from the dispatch above.
  VkBufferMemoryBarrier gridBarriers[2] = {
      {
          .sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask       = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer              = lightGridIndices.buffer,
          .offset              = 0,
          .size                = VK_WHOLE_SIZE,
      },
      {
          .sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask       = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer              = lightGridCellCounters.buffer,
          .offset              = 0,
          .size                = VK_WHOLE_SIZE,
      },
  };

  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                       nullptr, 2, gridBarriers, 0, nullptr);
}


// ============================================================================
// GPU texture compression (BC1 / BC3 / BC4 / BC5 with mipmap generation).
// ============================================================================

bool SceneVk::initGpuCompression(Resources& res)
{

  if(bcCompressPipeline != VK_NULL_HANDLE)
    return true;
  if(bcCompressPipelineFailed)
    return false;

  nvutils::ScopedTimer timer("Compiling BC compression pipeline");
  res.glslCompiler->defaultOptions();
  shaderc::SpvCompilationResult result = res.compileShader("shaders/scene/bc_compress.comp.glsl", shaderc_compute_shader);
  if(result.GetCompilationStatus() != shaderc_compilation_status_success)
  {
    LOGW("GPU BC compression shader compilation failed: %s\n", result.GetErrorMessage().c_str());
    LOGW("GPU BC compression pipeline unavailable; textures fall back to single-mip CPU compression\n");
    bcCompressPipelineFailed = true;
    return false;
  }

  // Heap-only pipeline: the shader reaches its source image + sampler through
  // the heap and its compressed-output buffer through an address, all carried
  // in BcCompressPush.
  bcCompressPipeline = res.createHeapComputePipeline(result);
  if(bcCompressPipeline == VK_NULL_HANDLE)
  {
    LOGW("GPU BC compression pipeline unavailable; textures fall back to single-mip CPU compression\n");
    bcCompressPipelineFailed = true;
    return false;
  }

  VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  samplerInfo.magFilter  = VK_FILTER_NEAREST;
  samplerInfo.minFilter  = VK_FILTER_NEAREST;
  samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  samplerInfo.maxLod     = VK_LOD_CLAMP_NONE;
  NVVK_CHECK(vkCreateSampler(res.device, &samplerInfo, nullptr, &bcCompressSampler));

  // Acquire a persistent heap sampler slot — the BC + normalize
  // pipelines both use this same sampler.  Acquire is dedup'd through
  // nvvk::DescriptorHeap, so calling acquireSamplerSlot() with the same
  // VkSamplerCreateInfo returns the same slot if anything else asked
  // for it; either way we release once when the BC pipeline is
  // destroyed.
  if(res.resourceHeap != nullptr && res.resourceHeap->isSupported())
  {
    bcCompressSamplerSlot = res.resourceHeap->acquireSamplerSlot(samplerInfo);
  }

  return true;
}

void SceneVk::deinitGpuCompression(Resources& res)
{
  bcCompressPipelineFailed = false;
  if(bcCompressPipeline != VK_NULL_HANDLE)
  {
    vkDestroyPipeline(res.device, bcCompressPipeline, nullptr);
    bcCompressPipeline = VK_NULL_HANDLE;
  }
  if(bcCompressSampler != VK_NULL_HANDLE)
  {
    vkDestroySampler(res.device, bcCompressSampler, nullptr);
    bcCompressSampler = VK_NULL_HANDLE;
  }
  if(bcCompressSamplerSlot != ResourceHeapManager::kInvalidImageSlot && res.resourceHeap != nullptr)
  {
    res.resourceHeap->releaseSamplerSlot(bcCompressSamplerSlot);
    bcCompressSamplerSlot = ResourceHeapManager::kInvalidImageSlot;
  }
}

bool SceneVk::dispatchBcMipChain(VkCommandBuffer        cmd,
                                 Resources&             res,
                                 const nvvk::Image&     srcImage,
                                 VkImage                dstImage,
                                 nvvk::Buffer&          compBuffer,
                                 uint32_t               w,
                                 uint32_t               h,
                                 uint32_t               mipLevels,
                                 uint32_t               mode,
                                 bool                   encodeSrgbColor,
                                 std::vector<uint32_t>& slotsInUse,
                                 uint32_t               srcMipOffset)
{
  // Per-mip pattern (loop body, identical across BC1/3/4/5 except for `mode`):
  //   1. dispatch BC compression compute (writes block stream to compBuffer)
  //   2. compute → transfer barrier on compBuffer
  //   3. copy compBuffer → dstImage mip
  //   4. transfer → compute barrier on compBuffer (so the next mip can reuse it)
  //
  // Caller must have already transitioned dstImage to TRANSFER_DST_OPTIMAL
  // and the source mip pyramid to SHADER_READ_ONLY_OPTIMAL.
  //
  // Acquire a sampled-image slot for the source mip pyramid (single
  // descriptor write covers all mips — texelFetch picks the mip by
  // index), bind heaps once, push the IO per mip and dispatch; the caller
  // releases the slot after the submission.
  assert(res.resourceHeap != nullptr && "SceneVk::dispatchBcMipChain requires ResourceHeapManager (heap-only pipeline).");
  const uint32_t srcSlot = res.resourceHeap->acquireImageSlot();
  if(srcSlot == ResourceHeapManager::kInvalidImageSlot)
  {
    LOGE("SceneVk::dispatchBcMipChain: out of heap image slots\n");
    return false;
  }
  NVVK_CHECK(res.resourceHeap->writeSampledImageWithMips(srcSlot, srcImage.image, srcImage.format,
                                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mipLevels + srcMipOffset));
  res.resourceHeap->cmdBindHeaps(cmd);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bcCompressPipeline);

  constexpr uint32_t kGroupSize = bc_compress_shaderio::BC_COMPRESS_WORKGROUP_SIZE;

  for(uint32_t mip = 0; mip < mipLevels; mip++)
  {
    uint32_t mipW    = std::max(1u, w >> mip);
    uint32_t mipH    = std::max(1u, h >> mip);
    uint32_t blocksX = (mipW + 3) / 4;
    uint32_t blocksY = (mipH + 3) / 4;

    BcCompressPush pc{
        .outputBufferAddress = compBuffer.address,
        .mipLevel            = int32_t(mip + srcMipOffset),
        .texWidth            = mipW,
        .texHeight           = mipH,
        .blocksX             = blocksX,
        .compressionMode     = mode,
        .srcImageSlot        = srcSlot,
        .samplerSlot         = bcCompressSamplerSlot,
        .srgbColor           = encodeSrgbColor ? 1u : 0u,
        .pad0                = 0u,
    };
    VkPushDataInfoEXT pushInfo{
        .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
        .offset = 0,
        .data   = {.address = &pc, .size = sizeof(pc)},
    };
    vkCmdPushDataEXT(cmd, &pushInfo);
    vkCmdDispatch(cmd, (blocksX + kGroupSize - 1) / kGroupSize, (blocksY + kGroupSize - 1) / kGroupSize, 1);

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

    VkBufferImageCopy region{};
    region.bufferOffset                    = 0;
    region.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel       = mip;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount     = 1;
    region.imageExtent                     = {mipW, mipH, 1};
    vkCmdCopyBufferToImage(cmd, compBuffer.buffer, dstImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    if(mip + 1 < mipLevels)
    {
      mb.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    }
  }

  slotsInUse.push_back(srcSlot);
  return true;
}

namespace {

// Releases the heap image slots of a completed submission.
void releaseImageSlots(Resources& res, const std::vector<uint32_t>& slots)
{
  for(uint32_t slot : slots)
    res.resourceHeap->releaseImageSlot(slot);
}

// CPU compression fallback used when the BC compute pipeline can't be
// initialized (e.g. shader compilation failed).  Produces a single-mip
// image and finishes its own upload.
nvvk::Image cpuCompressBc3Fallback(SceneVk& scene, Resources& res, const uint8_t* rgbaData, uint32_t w, uint32_t h, bool srgb)
{
  nvvk::Image                result{};
  VkFormat                   compressedFormat;
  const std::vector<uint8_t> compressedData = scene.compressTexture(rgbaData, w, h, 4, compressedFormat, srgb);

  VkImageCreateInfo ci = DEFAULT_VkImageCreateInfo;
  ci.extent            = VkExtent3D{w, h, 1};
  ci.format            = compressedFormat;
  ci.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

  NVVK_CHECK(res.allocator->createImage(result, ci, DEFAULT_VkImageViewCreateInfo));
  {
    NVVK_CHECK(res.uploader->appendImage(result, std::span(compressedData), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    NVVK_DBG_NAME(result.image);
    res.finishUploads();
  }
  res.uploader->releaseCompletedAllocations();
  return result;
}

}  // namespace

// Pipeline:
//   1. Upload RGBA8 to `tempImage` mip 0. sRGB color textures use an
//      R8G8B8A8_SRGB temp image so Vulkan's blit filters RGB in linear light.
//   2. `cmdBlitGenerateMipChain` populates tempImage mips 1..N via vkCmdBlitImage2 (LINEAR),
//      or albedo RGBA inputs can provide CPU-built alpha-weighted RGB mips.
//   3. `dispatchBcMipChain` runs per-mip BC1/BC3 compression into `compBuffer`,
//      re-encoding fetched linear RGB for sRGB outputs before copying
//      `compBuffer` to `result` mip N.
// The intermediate RGBA8 image is required because the BC compression
// shader samples a regular texture; it cannot read from the BC image
// we are writing to.  Falls back to CPU compression (single-mip) if
// the GPU compute pipeline can't be initialized.
nvvk::Image SceneVk::gpuCompressBC1or3WithMipmaps(Resources&     res,
                                                  const uint8_t* rgbaData,
                                                  uint32_t       w,
                                                  uint32_t       h,
                                                  uint32_t       originalComp,
                                                  bool           srgb,
                                                  bool           alphaWeightedColorMips,
                                                  uint32_t       maxSize)
{
  if(!initGpuCompression(res))
  {
    return cpuCompressBc3Fallback(*this, res, rgbaData, w, h, srgb);
  }

  const bool     hasAlpha         = (originalComp == 4);
  const uint32_t bytesPerBlock    = hasAlpha ? 16u : 8u;
  const uint32_t mipLevels        = nvvk::mipLevels(VkExtent2D{w, h});
  // The source chain keeps every mip; the result starts at the first one that fits.
  const uint32_t droppedMips      = mipsAboveSize(w, h, maxSize);
  const uint32_t outW             = std::max(1u, w >> droppedMips);
  const uint32_t outH             = std::max(1u, h >> droppedMips);
  const bool     useAlphaWeighted = alphaWeightedColorMips && srgb && hasAlpha && mipLevels > 1;
  const VkFormat compressedFormat = hasAlpha ? (srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK) :
                                               (srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK);

  // Allocate work resources: temp RGBA8 (sampled by the compute shader),
  // final BC image (the function's return value), and a scratch
  // `compBuffer` sized for the largest mip's BC blocks.
  nvvk::Image tempImage{};
  {
    VkImageCreateInfo tempInfo = DEFAULT_VkImageCreateInfo;
    tempInfo.extent            = VkExtent3D{w, h, 1};
    tempInfo.format            = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    tempInfo.mipLevels         = mipLevels;
    tempInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    NVVK_CHECK(res.allocator->createImage(tempImage, tempInfo, DEFAULT_VkImageViewCreateInfo));
    NVVK_DBG_NAME(tempImage.image);
  }

  nvvk::Image result{};
  {
    VkImageCreateInfo ci = DEFAULT_VkImageCreateInfo;
    ci.extent            = VkExtent3D{outW, outH, 1};
    ci.format            = compressedFormat;
    ci.mipLevels         = mipLevels - droppedMips;
    ci.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    NVVK_CHECK(res.allocator->createImage(result, ci, DEFAULT_VkImageViewCreateInfo));
    NVVK_DBG_NAME(result.image);
  }

  const uint32_t     maxBlocksX = (outW + 3) / 4;
  const uint32_t     maxBlocksY = (outH + 3) / 4;
  const VkDeviceSize bufferSize = VkDeviceSize(maxBlocksX) * maxBlocksY * bytesPerBlock;
  nvvk::Buffer       compBuffer{};
  // Address bit so the BC compute shader can write the block
  // stream via buffer_reference.
  NVVK_CHECK(res.allocator->createBuffer(compBuffer, bufferSize,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                             | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));

  bool                  compressed = false;
  std::vector<uint32_t> heapSlotsInUse;
  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);

    if(useAlphaWeighted)
    {
      std::vector<std::vector<uint8_t>> rgbaMips = generateAlphaWeightedColorMipChain(rgbaData, w, h, mipLevels, srgb);
      uploadRgbaMipChain(res, tempImage, rgbaMips, w, h, mipLevels);
    }
    else
    {
      // Upload mip 0, which the uploader leaves in SHADER_READ_ONLY_OPTIMAL.
      NVVK_CHECK(res.uploader->appendImage(tempImage, std::span(rgbaData, size_t(w) * h * 4), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
      res.flushUploads();

      cmdBlitGenerateMipChain(cmd, tempImage.image, w, h, mipLevels, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    // Per-mip BC compression dispatch into the final image.
    nvvk::cmdImageMemoryBarrier(cmd, {result.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL});
    compressed = dispatchBcMipChain(cmd, res, tempImage, result.image, compBuffer, outW, outH, mipLevels - droppedMips,
                                    hasAlpha ? bc_compress_shaderio::BC_COMPRESS_MODE_BC3 : bc_compress_shaderio::BC_COMPRESS_MODE_BC1,
                                    srgb, heapSlotsInUse, droppedMips);

    result.descriptor.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    nvvk::cmdImageMemoryBarrier(cmd, {result.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
  }
  // ScopeCommandBuffer submitted and queue idle - safe to destroy temp resources
  releaseImageSlots(res, heapSlotsInUse);
  res.allocator->destroyImage(tempImage);
  res.allocator->destroyBuffer(compBuffer);
  res.uploader->releaseCompletedAllocations();

  // The image holds no blocks when the dispatch could not run; use the CPU path.
  if(!compressed)
  {
    res.allocator->destroyImage(result);
    return cpuCompressBc3Fallback(*this, res, rgbaData, w, h, srgb);
  }
  return result;
}

nvvk::Image SceneVk::gpuCompressBC5WithMipmaps(Resources& res, uint32_t w, uint32_t h, const std::vector<std::vector<uint8_t>>& rgbaMips)
{
  nvvk::Image result{};

  // -------- Step 1: validate inputs and ensure the BC compute pipeline is up --------
  if(rgbaMips.empty())
    return result;

  if(!initGpuCompression(res))
  {
    LOGW("GPU BC5 compression unavailable\n");
    return result;
  }

  // -------- Step 2: allocate temp RGBA8 image, final BC5 image, and compression buffer --------
  uint32_t bytesPerBlock   = 16;  // BC5: 16 bytes per 4x4 block
  uint32_t mipLevels       = nvvk::mipLevels(VkExtent2D{w, h});
  bool     allMipsProvided = (rgbaMips.size() >= mipLevels);

  nvvk::Image tempImage{};
  {
    VkImageCreateInfo tempInfo = DEFAULT_VkImageCreateInfo;
    tempInfo.extent            = VkExtent3D{w, h, 1};
    tempInfo.format            = VK_FORMAT_R8G8B8A8_UNORM;
    tempInfo.mipLevels         = mipLevels;
    tempInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    NVVK_CHECK(res.allocator->createImage(tempImage, tempInfo, DEFAULT_VkImageViewCreateInfo));
    NVVK_DBG_NAME(tempImage.image);
  }

  {
    VkImageCreateInfo ci = DEFAULT_VkImageCreateInfo;
    ci.extent            = VkExtent3D{w, h, 1};
    ci.format            = VK_FORMAT_BC5_UNORM_BLOCK;
    ci.mipLevels         = mipLevels;
    ci.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    NVVK_CHECK(res.allocator->createImage(result, ci, DEFAULT_VkImageViewCreateInfo));
    NVVK_DBG_NAME(result.image);
  }

  uint32_t     maxBlocksX = (w + 3) / 4;
  uint32_t     maxBlocksY = (h + 3) / 4;
  VkDeviceSize bufferSize = VkDeviceSize(maxBlocksX) * maxBlocksY * bytesPerBlock;
  nvvk::Buffer compBuffer{};
  // Address bit so the BC compute shader can write the block
  // stream via buffer_reference.
  NVVK_CHECK(res.allocator->createBuffer(compBuffer, bufferSize,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                             | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));

  bool                  compressed = false;
  std::vector<uint32_t> heapSlotsInUse;
  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);

    // -------- Step 3: upload mip pyramid (pre-built or blit-generated) --------
    if(allMipsProvided)
    {
      uploadRgbaMipChain(res, tempImage, rgbaMips, w, h, mipLevels);
    }
    else
    {
      // Upload mip 0 only, generate remaining mips via blit
      NVVK_CHECK(res.uploader->appendImage(tempImage, std::span(rgbaMips[0]), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
      res.flushUploads();

      cmdBlitGenerateMipChain(cmd, tempImage.image, w, h, mipLevels, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    // -------- Step 4: per-mip BC5 compression dispatch + buffer→image copy --------
    nvvk::cmdImageMemoryBarrier(cmd, {result.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL});
    compressed = dispatchBcMipChain(cmd, res, tempImage, result.image, compBuffer, w, h, mipLevels,
                                    bc_compress_shaderio::BC_COMPRESS_MODE_BC5, false, heapSlotsInUse);

    result.descriptor.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    nvvk::cmdImageMemoryBarrier(cmd, {result.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
  }
  releaseImageSlots(res, heapSlotsInUse);

  res.allocator->destroyImage(tempImage);
  res.allocator->destroyBuffer(compBuffer);
  res.uploader->releaseCompletedAllocations();

  // An empty image tells the caller there is no BC5 texture to bind.
  if(!compressed)
  {
    LOGE("gpuCompressBC5WithMipmaps: compression skipped, no BC5 image\n");
    res.allocator->destroyImage(result);
  }
  return result;
}

// ============================================================================
// Displacement texture normalization (mean → 0.5) + mipmap + BC4
// compression on GPU.  Re-uses the BC pipeline's sampler / device handle.
// ============================================================================

bool SceneVk::initNormalizationPipeline(Resources& res)
{

  if(normalizeDispPipeline != VK_NULL_HANDLE)
    return true;

  nvutils::ScopedTimer timer("Compiling displacement normalization pipeline");
  // initGpuCompression provides the shared sampler and its persistent heap
  // slot.  Without it the heap-only pipeline cannot resolve
  // `bcCompressSamplerSlot`.
  if(!initGpuCompression(res))
    return false;

  res.glslCompiler->defaultOptions();
  shaderc::SpvCompilationResult result =
      res.compileShader("shaders/terrain/normalize_displacement.comp.glsl", shaderc_compute_shader);
  if(result.GetCompilationStatus() != shaderc_compilation_status_success)
  {
    LOGW("Normalize displacement shader compilation failed: %s\n", result.GetErrorMessage().c_str());
    return false;
  }

  // Heap-only pipeline: the shader resolves source sampler + destination
  // storage image via heap slots pushed through `NormalizeDispPush`, and the
  // reduction sum is reached by address.
  normalizeDispPipeline = res.createHeapComputePipeline(result);
  if(normalizeDispPipeline == VK_NULL_HANDLE)
    return false;

  return true;
}

void SceneVk::deinitNormalizationPipeline(Resources& res)
{
  if(normalizeDispPipeline != VK_NULL_HANDLE)
  {
    vkDestroyPipeline(res.device, normalizeDispPipeline, nullptr);
    normalizeDispPipeline = VK_NULL_HANDLE;
  }
}

// Two-pass compute over the freshly-uploaded R16 source:
//   pass 0 — sum all pixel values into `sumBuffer`,
//   pass 1 — read sum, subtract the offset, write the normalized R8
//            result into `normImage` (which is in VK_IMAGE_LAYOUT_GENERAL).
// Caller is responsible for *reaching* this state (zeroing sumBuffer,
// transitioning normImage to GENERAL, uploading srcImage to
// SHADER_READ_ONLY_OPTIMAL) and for *leaving* it (compute→transfer
// barrier on normImage before mip generation).
//
// Heap-only.  Per call we acquire two scratch heap slots (sampled
// source mip 0, storage destination mip 0), share them across both
// passes, write the sum sink by address, and hand the slots to the caller.
bool SceneVk::runDisplacementNormalizePasses(VkCommandBuffer        cmd,
                                             Resources&             res,
                                             const nvvk::Image&     srcImage,
                                             const nvvk::Image&     normImage,
                                             nvvk::Buffer&          sumBuffer,
                                             uint32_t               w,
                                             uint32_t               h,
                                             std::vector<uint32_t>& slotsInUse)
{
  assert(res.resourceHeap != nullptr && "SceneVk::runDisplacementNormalizePasses requires ResourceHeapManager (heap-only pipeline).");

  const uint32_t srcSlot = res.resourceHeap->acquireImageSlot();
  const uint32_t dstSlot = res.resourceHeap->acquireImageSlot();
  if(srcSlot == ResourceHeapManager::kInvalidImageSlot || dstSlot == ResourceHeapManager::kInvalidImageSlot)
  {
    LOGE("SceneVk::runDisplacementNormalizePasses: out of heap image slots\n");
    if(srcSlot != ResourceHeapManager::kInvalidImageSlot)
      res.resourceHeap->releaseImageSlot(srcSlot);
    if(dstSlot != ResourceHeapManager::kInvalidImageSlot)
      res.resourceHeap->releaseImageSlot(dstSlot);
    return false;
  }

  // Both passes read the R16 source as a sampled image (the shader uses
  // `texelFetch` so the sampler slot is required by the compound texture
  // type but the value never actually flows into sampling state).
  NVVK_CHECK(res.resourceHeap->writeSampledImage(srcSlot, srcImage.image, srcImage.format, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
  // Pass 1 writes the normalized R8 value as a storage image into mip 0.
  NVVK_CHECK(res.resourceHeap->writeStorageImage(dstSlot, normImage.image, normImage.format, VK_IMAGE_LAYOUT_GENERAL));

  res.resourceHeap->cmdBindHeaps(cmd);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, normalizeDispPipeline);

  using namespace normalize_displacement_shaderio;
  // One group row per texel row: a 4096^2 map would need 65536 groups in one dimension.
  const uint32_t groupsX = (w + NORMALIZE_DISP_WORKGROUP_SIZE - 1) / NORMALIZE_DISP_WORKGROUP_SIZE;

  auto doPass = [&](uint32_t mode) {
    NormalizeDispPush pc{
        .sumBufferAddress = sumBuffer.address,
        .width            = w,
        .height           = h,
        .mode             = mode,
        .srcImageSlot     = srcSlot,
        .samplerSlot      = bcCompressSamplerSlot,
        .dstImageSlot     = dstSlot,
    };
    VkPushDataInfoEXT pushInfo{
        .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
        .offset = 0,
        .data   = {.address = &pc, .size = sizeof(pc)},
    };
    vkCmdPushDataEXT(cmd, &pushInfo);
    vkCmdDispatch(cmd, groupsX, h, 1);
  };

  // Pass 0: reduction.  Each workgroup sums its texels in shared memory and adds
  // the total to sumBuffer[0] once.
  doPass(NORMALIZE_DISP_MODE_REDUCE);

  // Reduction writes → normalize reads on sumBuffer (compute → compute).
  {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }

  // Pass 1: normalize.  Reads sumBuffer[0], computes offset, writes the
  // R8 result into mip 0 of normImage.
  doPass(NORMALIZE_DISP_MODE_NORMALIZE);

  slotsInUse.push_back(srcSlot);
  slotsInUse.push_back(dstSlot);
  return true;
}

// Pipeline:
//   1. Init the normalize+BC compute pipelines (early-out on failure).
//   2. Allocate four work resources: R16 src, R8 norm (with full mip
//      chain), a 4-byte sum accumulator, and a BC4 compression scratch
//      buffer.  The R8 image's mip 0 is the live working surface; mips
//      1..N-1 get blit-generated after normalization.
//   3. Upload raw R16 → srcImage, zero `sumBuffer`, transition normImage
//      to GENERAL.
//   4. `runDisplacementNormalizePasses` performs the reduce+normalize.
//   5. `cmdBlitGenerateMipChain` blits R8 mip 0 → mips 1..N-1.
//   6. `dispatchBcMipChain(mode=BC4)` compresses every R8 mip into the
//      final BC4 image.
nvvk::Image SceneVk::gpuNormalizeDisplacementWithMipmaps(Resources& res, const uint16_t* rawData, uint32_t w, uint32_t h)
{
  nvvk::Image result{};

  if(!initNormalizationPipeline(res))
  {
    LOGW("GPU normalization unavailable\n");
    return result;
  }

  const uint32_t mipLevels = nvvk::mipLevels(VkExtent2D{w, h});

  // Allocate work resources.
  nvvk::Image srcImage{};
  {
    VkImageCreateInfo ci = DEFAULT_VkImageCreateInfo;
    ci.extent            = VkExtent3D{w, h, 1};
    ci.format            = VK_FORMAT_R16_UNORM;
    ci.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    NVVK_CHECK(res.allocator->createImage(srcImage, ci, DEFAULT_VkImageViewCreateInfo));
    NVVK_DBG_NAME(srcImage.image);
  }

  nvvk::Image normImage{};
  {
    VkImageCreateInfo ci = DEFAULT_VkImageCreateInfo;
    ci.extent            = VkExtent3D{w, h, 1};
    ci.format            = VK_FORMAT_R8_UNORM;
    ci.mipLevels         = mipLevels;
    ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    NVVK_CHECK(res.allocator->createImage(normImage, ci, DEFAULT_VkImageViewCreateInfo));
    NVVK_DBG_NAME(normImage.image);
  }

  nvvk::Buffer sumBuffer{};
  // Address bit so the normalize shader can reach the reduction
  // sink via buffer_reference.
  NVVK_CHECK(res.allocator->createBuffer(sumBuffer, sizeof(float),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                             | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));

  const uint32_t     bytesPerBlock = 8;  // BC4: 8 bytes per 4×4 block
  const uint32_t     maxBlocksX    = (w + 3) / 4;
  const uint32_t     maxBlocksY    = (h + 3) / 4;
  const VkDeviceSize compBufSize   = VkDeviceSize(maxBlocksX) * maxBlocksY * bytesPerBlock;
  nvvk::Buffer       compBuffer{};
  // Address bit so the BC shader can write the block stream.
  NVVK_CHECK(res.allocator->createBuffer(compBuffer, compBufSize,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                             | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));

  {
    VkImageCreateInfo ci = DEFAULT_VkImageCreateInfo;
    ci.extent            = VkExtent3D{w, h, 1};
    ci.format            = VK_FORMAT_BC4_UNORM_BLOCK;
    ci.mipLevels         = mipLevels;
    ci.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    NVVK_CHECK(res.allocator->createImage(result, ci, DEFAULT_VkImageViewCreateInfo));
    NVVK_DBG_NAME(result.image);
  }

  bool                  processed = false;
  std::vector<uint32_t> heapSlotsInUse;
  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);

    // Upload raw R16 + prep sum buffer / normImage layout.
    NVVK_CHECK(res.uploader->appendImage(srcImage, std::span(reinterpret_cast<const uint8_t*>(rawData), size_t(w) * h * 2),
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    res.flushUploads();

    vkCmdFillBuffer(cmd, sumBuffer.buffer, 0, sizeof(float), 0);
    {
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    }
    nvvk::cmdImageMemoryBarrier(cmd, {normImage.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL});

    processed = runDisplacementNormalizePasses(cmd, res, srcImage, normImage, sumBuffer, w, h, heapSlotsInUse);

    // Compute write → transfer read on normImage mip 0 (then blit-mip).
    {
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    }

    cmdBlitGenerateMipChain(cmd, normImage.image, w, h, mipLevels, VK_IMAGE_LAYOUT_GENERAL);

    // BC4 compression: each R8 mip → BC4 mip in `result`.
    // `cmdBlitGenerateMipChain` already left every mip of normImage in
    // SHADER_READ_ONLY_OPTIMAL, which is exactly what
    // `dispatchBcMipChain` needs for its sampled-image heap descriptor.
    nvvk::cmdImageMemoryBarrier(cmd, {result.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL});
    processed = dispatchBcMipChain(cmd, res, normImage, result.image, compBuffer, w, h, mipLevels,
                                   bc_compress_shaderio::BC_COMPRESS_MODE_BC4, false, heapSlotsInUse)
                && processed;

    result.descriptor.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    nvvk::cmdImageMemoryBarrier(cmd, {result.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
  }
  releaseImageSlots(res, heapSlotsInUse);

  res.allocator->destroyImage(srcImage);
  res.allocator->destroyImage(normImage);
  res.allocator->destroyBuffer(sumBuffer);
  res.allocator->destroyBuffer(compBuffer);
  res.uploader->releaseCompletedAllocations();

  // An empty image tells loadDisplacementTextureNormalized the GPU path failed.
  if(!processed)
    res.allocator->destroyImage(result);
  return result;
}


// ============================================================================
// Scene-wide buffer management: deinit, terrain material layout, and
// the one-shot scene `upload` that packs every CPU-side mirror into its GPU
// buffer.  Texture creation/loading lives in scene_vk_textures.cpp.
// ============================================================================

void SceneVk::setTerrainMaterialLayout(Resources&                                                 res,
                                       const terrain_shaderio::TerrainMaterialLayout&             layout,
                                       const std::vector<terrain_shaderio::TerrainMaterialEntry>& materialEntries)
{
  res.memoryTracker.removeResource("Terrain material layout");
  res.allocator->destroyBuffer(terrainMaterialLayoutBuffer);

  const size_t headerSize  = sizeof(terrain_shaderio::TerrainMaterialLayout);
  const size_t entriesSize = materialEntries.size() * sizeof(terrain_shaderio::TerrainMaterialEntry);
  const size_t totalSize   = headerSize + entriesSize;

  NVVK_CHECK(res.allocator->createBuffer(terrainMaterialLayoutBuffer, totalSize,
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
  NVVK_DBG_NAME(terrainMaterialLayoutBuffer.buffer);

  terrain_shaderio::TerrainMaterialLayout header = layout;
  header.materialEntries                         = terrainMaterialLayoutBuffer.address + headerSize;
  header.materialCount                           = static_cast<uint32_t>(materialEntries.size());

  NVVK_CHECK(res.uploader->appendBuffer(terrainMaterialLayoutBuffer, 0, std::span(&header, 1)));
  if(entriesSize > 0)
    NVVK_CHECK(res.uploader->appendBuffer(terrainMaterialLayoutBuffer, headerSize, std::span(materialEntries)));

  res.finishUploads();

  res.memoryTracker.addResource("Terrain material layout", {MemoryTracker::eDeviceBuffer, totalSize});

  sceneData.terrainMaterialLayout = terrainMaterialLayoutBuffer.address;
}

void SceneVk::deinit(Resources& res)
{
  deinitLightGrid(res);
  deinitLightBuffers(res);
  deinitNormalizationPipeline(res);
  deinitGpuCompression(res);

  res.allocator->destroyBuffer(ommBuffer);
  res.allocator->destroyBuffer(geometryBuffer);
  res.allocator->destroyBuffer(materialBuffer);
  res.allocator->destroyBuffer(materialMetadataBuffer);
  res.allocator->destroyBuffer(instanceBuffer);
  res.allocator->destroyBuffer(perInstanceIndexMetadataBuffer);
  res.allocator->destroyBuffer(sceneBuffer);
  res.allocator->destroyBuffer(terrainMaterialLayoutBuffer);
  res.allocator->destroyBuffer(instanceZoneCounters);
  res.allocator->destroyBuffer(zonePerPartition);
  res.allocator->destroyBuffer(zonePartitionInfo);

  // Release per-texture heap slots BEFORE the underlying VkImages are
  // destroyed.  ResourceHeapManager's release is a freelist push, so it
  // doesn't dereference the image — but keeping the order matches every
  // other heap-slot owner in the codebase (g_buffer, terrain_vk, ...).
  if(res.resourceHeap != nullptr)
  {
    for(uint32_t slot : textureImageHeapSlots)
    {
      if(slot != ResourceHeapManager::kInvalidImageSlot)
        res.resourceHeap->releaseImageSlot(slot);
    }
    for(uint32_t slot : textureSamplerHeapSlots)
    {
      if(slot != ResourceHeapManager::kInvalidImageSlot)
        res.resourceHeap->releaseSamplerSlot(slot);
    }
  }
  textureImageHeapSlots.clear();
  textureSamplerHeapSlots.clear();

  for(auto& tex : textures)
  {
    res.allocator->destroyImage(tex);
  }
  *this = {};
}

void SceneVk::upload(Resources& res, const UploadInfo& info)
{
  res.memoryTracker.removeResource("OMM metadata buffer");
  res.memoryTracker.removeResource("Scene geom addresses");
  res.memoryTracker.removeResource("Scene materials");
  res.memoryTracker.removeResource("Scene material metadata");
  res.memoryTracker.removeResource("Scene instances");
  res.memoryTracker.removeResource("Scene per instance index data");
  res.memoryTracker.removeResource("Scene metadata");
  res.allocator->destroyBuffer(ommBuffer);
  res.allocator->destroyBuffer(geometryBuffer);
  res.allocator->destroyBuffer(materialBuffer);
  res.allocator->destroyBuffer(materialMetadataBuffer);
  res.allocator->destroyBuffer(instanceBuffer);
  res.allocator->destroyBuffer(perInstanceIndexMetadataBuffer);
  res.allocator->destroyBuffer(sceneBuffer);

  res.memoryTracker.removeResource("Scene zone counters");
  res.memoryTracker.removeResource("Scene zone partition info");
  res.memoryTracker.removeResource("Scene zone per partition");
  res.allocator->destroyBuffer(instanceZoneCounters);
  res.allocator->destroyBuffer(zonePerPartition);
  res.allocator->destroyBuffer(zonePartitionInfo);

  if(info.partitionCount > 0)
  {
    NVVK_CHECK(res.allocator->createBuffer(instanceZoneCounters, scene_shaderio::getTotalZoneCount() * sizeof(uint32_t),
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_DBG_NAME(instanceZoneCounters.buffer);
    NVVK_CHECK(res.allocator->createBuffer(zonePartitionInfo, scene_shaderio::getTotalZoneCount() * sizeof(scene_shaderio::ZonePartitionInfo),
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_DBG_NAME(zonePartitionInfo.buffer);
    NVVK_CHECK(res.allocator->createBuffer(zonePerPartition, info.partitionCount * sizeof(uint32_t),
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_DBG_NAME(zonePerPartition.buffer);
    res.memoryTracker.addResource("Scene zone counters",
                                  {MemoryTracker::eDeviceBuffer, scene_shaderio::getTotalZoneCount() * sizeof(uint32_t)});
    res.memoryTracker.addResource("Scene zone partition info",
                                  {MemoryTracker::eDeviceBuffer,
                                   scene_shaderio::getTotalZoneCount() * sizeof(scene_shaderio::ZonePartitionInfo)});
    res.memoryTracker.addResource("Scene zone per partition",
                                  {MemoryTracker::eDeviceBuffer, info.partitionCount * sizeof(uint32_t)});
  }

  // One upload batch: the scene block below needs only the buffer addresses.
  if(!omms.empty())
  {
    NVVK_CHECK(res.allocator->createBuffer(ommBuffer, std::span(omms).size_bytes(),
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    NVVK_CHECK(res.uploader->appendBuffer(ommBuffer, 0, std::span(omms)));
    res.memoryTracker.addResource("OMM metadata buffer", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(omms),
                                                          MemoryTracker::eCategoryOmm});
  }
  NVVK_CHECK(res.allocator->createBuffer(geometryBuffer, std::span(geometryAddresses).size_bytes(),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
  NVVK_CHECK(res.uploader->appendBuffer(geometryBuffer, 0, std::span(geometryAddresses)));
  NVVK_DBG_NAME(geometryBuffer.buffer);
  res.memoryTracker.addResource("Scene geom addresses",
                                {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(geometryAddresses)});

  NVVK_CHECK(res.allocator->createBuffer(materialBuffer, std::span(materials).size_bytes(),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
  NVVK_CHECK(res.uploader->appendBuffer(materialBuffer, 0, std::span(materials)));
  NVVK_DBG_NAME(materialBuffer.buffer);
  res.memoryTracker.addResource("Scene materials", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(materials)});

  assert(materials.size() == materialMetadata.size());

  NVVK_CHECK(res.allocator->createBuffer(materialMetadataBuffer, std::span(materialMetadata).size_bytes(),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
  NVVK_CHECK(res.uploader->appendBuffer(materialMetadataBuffer, 0, std::span(materialMetadata)));
  NVVK_DBG_NAME(materialMetadataBuffer.buffer);
  res.memoryTracker.addResource("Scene material metadata",
                                {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(materialMetadata)});

  NVVK_CHECK(res.allocator->createBuffer(instanceBuffer, std::span(instances).size_bytes(),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
  NVVK_CHECK(res.uploader->appendBuffer(instanceBuffer, 0, std::span(instances)));
  NVVK_DBG_NAME(instanceBuffer.buffer);
  res.memoryTracker.addResource("Scene instances", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(instances)});

  NVVK_CHECK(res.allocator->createBuffer(perInstanceIndexMetadataBuffer, sizeof(scene_shaderio::PerInstanceIndexMetadata) * uniqueInstanceCount,
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
  NVVK_DBG_NAME(perInstanceIndexMetadataBuffer.buffer);
  res.memoryTracker.addResource("Scene per instance index data",
                                {MemoryTracker::eDeviceBuffer, sizeof(scene_shaderio::PerInstanceIndexMetadata) * uniqueInstanceCount});

  sceneData.geometries               = geometryBuffer.address;
  sceneData.materials                = materialBuffer.address;
  sceneData.materialMetadata         = materialMetadataBuffer.address;
  sceneData.materialCount            = uint32_t(materials.size());
  sceneData.instances                = instanceBuffer.address;
  sceneData.perInstanceIndexMetadata = perInstanceIndexMetadataBuffer.address;
  sceneData.perOmmMetadata           = ommBuffer.address;
  sceneData.ommMetadataCount         = uint32_t(omms.size());
  sceneData.windResolution           = info.windResolution;
  sceneData.sceneSize                = info.sceneSize;
  sceneData.airVelocity              = info.airVelocityAddress;
  sceneData.airDustDensity           = info.airDustDensityAddress;
  sceneData.plantDeflection          = info.plantDeflectionAddress;
  sceneData.windLodMagnitude         = info.windLodMagnitudeAddress;

  sceneData.instanceZoneCounters  = instanceZoneCounters.address;
  sceneData.zonePerPartition      = zonePerPartition.address;
  sceneData.zonePartitionInfo     = zonePartitionInfo.address;
  sceneData.terrainMaterialLayout = terrainMaterialLayoutBuffer.address;

  sceneData.ommSparseBlocksBase = info.ommSparseBlocksBase;
  sceneData.ommSparseDataBase   = info.ommSparseDataBase;
  sceneData.ommSparseBlockCount = info.ommSparseBlockCount;
  sceneData.ommSparseDataCount  = info.ommSparseDataCount;

  NVVK_CHECK(res.allocator->createBuffer(sceneBuffer, sizeof(scene_shaderio::Scene),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                             | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
  NVVK_CHECK(res.uploader->appendBuffer(sceneBuffer, 0, std::span(&sceneData, 1)));
  NVVK_DBG_NAME(sceneBuffer.buffer);
  res.memoryTracker.addResource("Scene metadata", {MemoryTracker::eDeviceBuffer, sizeof(scene_shaderio::Scene)});
  res.finishUploads();
}
