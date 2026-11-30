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

#include "noise_texture.hpp"
#include "nvvk/debug_util.hpp"
#include "resource_heap_manager.hpp"
#include "shaders/scene/noise_texture_shaderio.h"  // BakeNoisePush, BAKE_NOISE_WORKGROUP_SIZE

// Power-of-two size: the presummed-noise bake wraps lattice coordinates with
// `& (textureSize - 1)`, matching the REPEAT sampler.
bool NoiseTexture::init(Resources& res, uint32_t textureSize, uint32_t seed)
{
  if(textureSize == 0 || (textureSize & (textureSize - 1)) != 0)
  {
    LOGE("Noise texture size must be a power of 2, got %u\n", textureSize);
    return false;
  }

  m_textureSize = textureSize;

  // R16F: signed base value noise in [-1, 1] needs more than 8 bits (the FBM
  // octaves are applied at sample time); R32F would double the footprint
  // for no visible gain.
  const VkFormat format = VK_FORMAT_R16_SFLOAT;
  // TRANSFER_SRC: the pre-summed volume's level 1 is a copy of it.
  const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
                                  | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

  VkImageCreateInfo imageInfo = {
      .sType       = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType   = VK_IMAGE_TYPE_3D,
      .format      = format,
      .extent      = {m_textureSize, m_textureSize, m_textureSize},
      .mipLevels   = 1,
      .arrayLayers = 1,
      .samples     = VK_SAMPLE_COUNT_1_BIT,
      .tiling      = VK_IMAGE_TILING_OPTIMAL,
      .usage       = usage,
  };

  VkImageViewCreateInfo viewInfo = {
      .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .viewType         = VK_IMAGE_VIEW_TYPE_3D,
      .format           = format,
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1},
  };

  if(res.allocator->createImage(m_noiseTexture, imageInfo, viewInfo) != VK_SUCCESS)
  {
    LOGE("Failed to create the %u^3 noise texture\n", m_textureSize);
    return false;
  }
  NVVK_DBG_NAME(m_noiseTexture.image);
  NVVK_DBG_NAME(m_noiseTexture.descriptor.imageView);

  const size_t imageSizeBytes = size_t(m_textureSize) * m_textureSize * m_textureSize * 2;  // R16F = 2 B / texel
  res.memoryTracker.addResource("3D Noise Texture", {MemoryTracker::eDeviceImage, imageSizeBytes});
  VkSamplerCreateInfo samplerInfo = {
      .sType                   = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter               = VK_FILTER_LINEAR,
      .minFilter               = VK_FILTER_LINEAR,
      .mipmapMode              = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU            = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeV            = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeW            = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .mipLodBias              = 0.0f,
      .anisotropyEnable        = VK_FALSE,
      .maxAnisotropy           = 1.0f,
      .compareEnable           = VK_FALSE,
      .minLod                  = 0.0f,
      .maxLod                  = 0.0f,
      .borderColor             = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
      .unnormalizedCoordinates = VK_FALSE,
  };

  // Mirror the noise volume + its REPEAT sampler into the heap so the
  // fog / cloud / froxel pipelines can sample it, and the bake compute shader
  // can write into the same slot through heapStorageImages3D_wo[] — heap descriptors are
  // typeless (see ResourceHeapManager::writeSampledImageWithMips) so one slot covers both access
  // modes.  Layout is GENERAL because the bake pipeline writes
  // (storage) and the consumers sample (read) without an intermediate
  // transition.
  if(res.resourceHeap == nullptr || !res.resourceHeap->isSupported())
  {
    LOGE("NoiseTexture::init: resource heap not available — bake pipeline requires VK_EXT_descriptor_heap.\n");
    deinit(res);
    return false;
  }
  m_imageHeapSlot = res.resourceHeap->acquireImageSlot();
  if(m_imageHeapSlot == ResourceHeapManager::kInvalidImageSlot)
  {
    LOGE("NoiseTexture::init: heap returned no slot for the noise volume.\n");
    deinit(res);
    return false;
  }
  // 3D noise volume — pass VK_IMAGE_VIEW_TYPE_3D so the heap creates a
  // matching view; the shader samples through `texture3D` and writes
  // through `image3D` (both backed by the same descriptor slot).
  NVVK_CHECK(res.resourceHeap->writeSampledImage(m_imageHeapSlot, m_noiseTexture.image, format, VK_IMAGE_LAYOUT_GENERAL,
                                                 VK_IMAGE_VIEW_TYPE_3D));
  m_samplerHeapSlot = res.resourceHeap->acquireSamplerSlot(samplerInfo);

  if(!createPipeline(res))
  {
    LOGE("Failed to create noise texture baking pipeline\n");
    deinit(res);
    return false;
  }
  if(!createPresummedNoise(res))
  {
    deinit(res);
    return false;
  }

  // The pre-summed volume's level 0 is written through a storage view of that
  // level alone, held only for the bake.
  const uint32_t presummedStorageSlot = res.resourceHeap->acquireImageSlot();
  if(presummedStorageSlot == ResourceHeapManager::kInvalidImageSlot)
  {
    LOGE("NoiseTexture::init: heap returned no slot for the pre-summed noise bake.\n");
    deinit(res);
    return false;
  }
  NVVK_CHECK(res.resourceHeap->writeStorageImage(presummedStorageSlot, m_presummedNoise.image, VK_FORMAT_R16_SFLOAT,
                                                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_VIEW_TYPE_3D));
  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    bakeNoiseTexture(cmd, res, seed);
    bakePresummedNoise(cmd, res, presummedStorageSlot);
  }
  res.resourceHeap->releaseImageSlot(presummedStorageSlot);

  return true;
}

// 2n^3 R16F with two levels; the clouds sample it through
// m_presummedImageHeapSlot with a REPEAT, linear-mip sampler.
bool NoiseTexture::createPresummedNoise(Resources& res)
{
  const uint32_t    size      = 2 * m_textureSize;
  const VkFormat    format    = VK_FORMAT_R16_SFLOAT;
  VkImageCreateInfo imageInfo = {
      .sType       = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType   = VK_IMAGE_TYPE_3D,
      .format      = format,
      .extent      = {size, size, size},
      .mipLevels   = 2,
      .arrayLayers = 1,
      .samples     = VK_SAMPLE_COUNT_1_BIT,
      .tiling      = VK_IMAGE_TILING_OPTIMAL,
      .usage       = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
  };
  VkImageViewCreateInfo viewInfo = {
      .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .viewType         = VK_IMAGE_VIEW_TYPE_3D,
      .format           = format,
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 2, .layerCount = 1},
  };
  if(res.allocator->createImage(m_presummedNoise, imageInfo, viewInfo) != VK_SUCCESS)
  {
    LOGE("Failed to create the %u^3 pre-summed noise volume\n", size);
    return false;
  }
  NVVK_DBG_NAME(m_presummedNoise.image);
  const size_t texels = size_t(size) * size * size + size_t(m_textureSize) * m_textureSize * m_textureSize;
  res.memoryTracker.addResource("Pre-summed Noise Volume", {MemoryTracker::eDeviceImage, texels * 2});

  m_presummedImageHeapSlot = res.resourceHeap->acquireImageSlot();
  if(m_presummedImageHeapSlot == ResourceHeapManager::kInvalidImageSlot)
  {
    LOGE("NoiseTexture::init: heap returned no slot for the pre-summed noise volume.\n");
    return false;
  }
  NVVK_CHECK(res.resourceHeap->writeSampledImageWithMips(m_presummedImageHeapSlot, m_presummedNoise.image, format,
                                                         VK_IMAGE_LAYOUT_GENERAL, 2, 1, VK_IMAGE_VIEW_TYPE_3D));
  const VkSamplerCreateInfo samplerInfo = {
      .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter    = VK_FILTER_LINEAR,
      .minFilter    = VK_FILTER_LINEAR,
      .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .maxLod       = VK_LOD_CLAMP_NONE,
  };
  m_presummedSamplerHeapSlot = res.resourceHeap->acquireSamplerSlot(samplerInfo);

  if(!res.rebuildHeapComputePipeline(m_presummedBakePipeline, "shaders/scene/bake_presummed_noise.comp.glsl"))
  {
    LOGE("Failed to create the pre-summed noise baking pipeline\n");
    return false;
  }
  NVVK_DBG_NAME(m_presummedBakePipeline);
  return true;
}

void NoiseTexture::deinit(Resources& res)
{
  vkDeviceWaitIdle(res.device);

  // Release heap slots before the underlying sampler / image vanish.
  if(res.resourceHeap != nullptr)
  {
    if(m_imageHeapSlot != ResourceHeapManager::kInvalidImageSlot)
    {
      res.resourceHeap->releaseImageSlot(m_imageHeapSlot);
      m_imageHeapSlot = ResourceHeapManager::kInvalidImageSlot;
    }
    if(m_samplerHeapSlot != ResourceHeapManager::kInvalidImageSlot)
    {
      res.resourceHeap->releaseSamplerSlot(m_samplerHeapSlot);
      m_samplerHeapSlot = ResourceHeapManager::kInvalidImageSlot;
    }
    if(m_presummedImageHeapSlot != ResourceHeapManager::kInvalidImageSlot)
    {
      res.resourceHeap->releaseImageSlot(m_presummedImageHeapSlot);
      m_presummedImageHeapSlot = ResourceHeapManager::kInvalidImageSlot;
    }
    if(m_presummedSamplerHeapSlot != ResourceHeapManager::kInvalidImageSlot)
    {
      res.resourceHeap->releaseSamplerSlot(m_presummedSamplerHeapSlot);
      m_presummedSamplerHeapSlot = ResourceHeapManager::kInvalidImageSlot;
    }
  }

  if(m_bakePipeline != VK_NULL_HANDLE)
  {
    vkDestroyPipeline(res.device, m_bakePipeline, nullptr);
    m_bakePipeline = VK_NULL_HANDLE;
  }
  if(m_presummedBakePipeline != VK_NULL_HANDLE)
  {
    vkDestroyPipeline(res.device, m_presummedBakePipeline, nullptr);
    m_presummedBakePipeline = VK_NULL_HANDLE;
  }
  if(m_presummedNoise.image != VK_NULL_HANDLE)
  {
    res.allocator->destroyImage(m_presummedNoise);
    m_presummedNoise = {};
  }

  if(m_noiseTexture.image != VK_NULL_HANDLE)
  {
    res.allocator->destroyImage(m_noiseTexture);
    m_noiseTexture = {};
  }
  res.memoryTracker.removeResource("3D Noise Texture");
  res.memoryTracker.removeResource("Pre-summed Noise Volume");

  m_textureSize = 0;
}

bool NoiseTexture::createPipeline(Resources& res)
{
  // Heap-only pipeline.  Layout = VK_NULL_HANDLE; the bake shader pulls
  // the destination slot + bake parameters out of `BakeNoisePush`
  // pushed via vkCmdPushDataEXT.
  if(!res.rebuildHeapComputePipeline(m_bakePipeline, "shaders/scene/bake_noise_texture.comp.glsl"))
  {
    LOGE("Failed to create noise texture baking pipeline\n");
    return false;
  }

  NVVK_DBG_NAME(m_bakePipeline);
  return true;
}

// Single dispatch of `bake_noise_texture.comp.glsl` over the whole
// volume.  Workgroup is BAKE_NOISE_WORKGROUP_SIZE³ so the dispatch count
// is `ceil(size / BAKE_NOISE_WORKGROUP_SIZE)` per axis.  The output barrier
// transitions to the ray-tracing stage since the noise volume is sampled by
// RT shaders.
void NoiseTexture::bakeNoiseTexture(VkCommandBuffer cmd, Resources& res, uint32_t seed)
{
  VkImageMemoryBarrier barrier = {
      .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask       = 0,
      .dstAccessMask       = VK_ACCESS_SHADER_WRITE_BIT,
      .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image               = m_noiseTexture.image,
      .subresourceRange    = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1},
  };

  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &barrier);

  // Heap-only bake.  Bind the heap (the bake shader resolves its
  // destination through heapStorageImages3D_wo[m_imageHeapSlot]), bind
  // the pipeline, push the IO struct, dispatch.
  res.resourceHeap->cmdBindHeaps(cmd);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bakePipeline);

  noise_texture_shaderio::BakeNoisePush pc{
      .outImageSlot = m_imageHeapSlot,
      .textureSize  = m_textureSize,
      .seed         = seed,
      ._pad         = 0u,
  };
  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &pc, .size = sizeof(pc)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);

  constexpr uint32_t kGroupSize = noise_texture_shaderio::BAKE_NOISE_WORKGROUP_SIZE;
  uint32_t           groupCount = (m_textureSize + kGroupSize - 1) / kGroupSize;
  vkCmdDispatch(cmd, groupCount, groupCount, groupCount);

  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  barrier.oldLayout     = VK_IMAGE_LAYOUT_GENERAL;
  barrier.newLayout     = VK_IMAGE_LAYOUT_GENERAL;

  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 0,
                       nullptr, 0, nullptr, 1, &barrier);
}

// Level 0 from `bake_presummed_noise.comp.glsl`, level 1 a copy of the noise
// volume; runs after bakeNoiseTexture on the same command buffer.
void NoiseTexture::bakePresummedNoise(VkCommandBuffer cmd, Resources& res, uint32_t storageSlot)
{
  const VkImageMemoryBarrier noiseReady = {
      .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask       = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
      .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image               = m_noiseTexture.image,
      .subresourceRange    = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1},
  };
  VkImageMemoryBarrier presummed = {
      .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask       = 0,
      .dstAccessMask       = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
      .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image               = m_presummedNoise.image,
      .subresourceRange    = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 2, .layerCount = 1},
  };
  const VkImageMemoryBarrier before[] = {noiseReady, presummed};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, before);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_presummedBakePipeline);
  noise_texture_shaderio::BakePresummedNoisePush pc{
      .outImageSlot = storageSlot,
      .noiseTexSlot = m_imageHeapSlot,
      .textureSize  = m_textureSize,
      ._pad         = 0u,
  };
  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &pc, .size = sizeof(pc)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);
  constexpr uint32_t kGroupSize = noise_texture_shaderio::BAKE_NOISE_WORKGROUP_SIZE;
  const uint32_t     groupCount = (2 * m_textureSize + kGroupSize - 1) / kGroupSize;
  vkCmdDispatch(cmd, groupCount, groupCount, groupCount);

  const VkImageCopy level1 = {
      .srcSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .layerCount = 1},
      .dstSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 1, .layerCount = 1},
      .extent         = {m_textureSize, m_textureSize, m_textureSize},
  };
  vkCmdCopyImage(cmd, m_noiseTexture.image, VK_IMAGE_LAYOUT_GENERAL, m_presummedNoise.image, VK_IMAGE_LAYOUT_GENERAL, 1, &level1);

  presummed.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  presummed.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  presummed.oldLayout     = VK_IMAGE_LAYOUT_GENERAL;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 0, nullptr, 0, nullptr, 1, &presummed);
}
