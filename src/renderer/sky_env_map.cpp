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

// Sky Environment Map Generation.
//
// Pre-computes a latitude-longitude environment map from the physical sky
// model so the main RT pipeline can replace per-ray sky evaluation with a
// single sampler lookup. update() is structured as four phases (annotated
// inline below):
//   1) Upload current SkyPhysicalParameters to the GPU uniform buffer.
//   2) Insert a transfer→shader barrier covering everyone that reads the
//      uniform later this frame (RT, compositing, fog compute).
//   3) If parameters changed, dispatch the bake compute pipeline.
//   4) Insert a compute-write→shader-read barrier on the image so the next
//      RT / compute pass sees the freshly baked env map.
//
// Runs purely off VK_EXT_descriptor_heap.  No descriptor set is bound; the
// output storage image is reached through a heap slot (acquired from
// Resources::resourceHeap at init()) and the param UBO by address, both
// carried in a single SkyEnvMapPush block (shaders/renderer/sky_env_map.h).
// Pipeline layout is VK_NULL_HANDLE, as the descriptor-heap pipeline-create
// flag requires.

#include "sky_env_map.hpp"

#include "resources.hpp"
#include "nvvk/check_error.hpp"
#include "nvvk/default_structs.hpp"
#include "nvvk/debug_util.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"
#include "shaders/renderer/sky_env_map.h"

bool SkyEnvMap::init(Resources& res)
{
  m_device       = res.device;
  m_resourceHeap = res.resourceHeap;

  // 1) Uniform buffer that feeds the bake compute shader and the downstream RT
  //    and fog passes by address.
  //    SHADER_DEVICE_ADDRESS is required so the bake shader can
  //    dereference the buffer through a buffer_reference (see
  //    sky_envmap.comp.glsl: SkyParamBuf(pc.sky.skyParamAddress)).
  NVVK_CHECK(res.allocator->createBuffer(m_paramsBuffer, sizeof(shaderio::SkyPhysicalParameters),
                                         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
  NVVK_DBG_NAME(m_paramsBuffer.buffer);
  res.memoryTracker.addResource("Sky parameters", {MemoryTracker::eDeviceBuffer, sizeof(shaderio::SkyPhysicalParameters)});

  constexpr VkDeviceSize importanceBytes = VkDeviceSize(SKY_IMPORTANCE_BUFFER_FLOAT_COUNT) * sizeof(float);
  NVVK_CHECK(res.allocator->createBuffer(m_importanceTreeBuffer, importanceBytes,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
  NVVK_DBG_NAME(m_importanceTreeBuffer.buffer);
  res.memoryTracker.addResource("Sky importance tree + aliases", {MemoryTracker::eDeviceBuffer, size_t(importanceBytes)});

  // 2) HDR env-map image. RGBA32F is intentional: the sun disk can blow
  // past fp16 max so an fp16 storage format would saturate the bake.
  VkImageCreateInfo imageInfo = DEFAULT_VkImageCreateInfo;
  imageInfo.extent            = VkExtent3D{m_size.width, m_size.height, 1};
  imageInfo.format            = VK_FORMAT_R32G32B32A32_SFLOAT;
  // TRANSFER_SRC: the FOREST_DEBUG_SKY readback copies from it.
  imageInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  imageInfo.mipLevels         = 1;

  NVVK_CHECK(res.allocator->createImage(m_image, imageInfo, DEFAULT_VkImageViewCreateInfo));
  NVVK_DBG_NAME(m_image.image);

  // Transition to GENERAL so the compute shader can write to it.
  {
    nvvk::ScopeCommandBuffer cmd(m_device, res.queue);

    VkImageSubresourceRange subresourceRange{};
    subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    subresourceRange.layerCount = 1;
    subresourceRange.levelCount = 1;

    VkImageMemoryBarrier2 barrier{};
    barrier.sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask     = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    barrier.dstStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask    = VK_ACCESS_2_SHADER_WRITE_BIT;
    barrier.oldLayout        = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout        = VK_IMAGE_LAYOUT_GENERAL;
    barrier.image            = m_image.image;
    barrier.subresourceRange = subresourceRange;

    VkDependencyInfo depInfo{};
    depInfo.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    depInfo.imageMemoryBarrierCount = 1;
    depInfo.pImageMemoryBarriers    = &barrier;

    vkCmdPipelineBarrier2(cmd, &depInfo);
  }

  // lat/long sampling: U is longitude (wraps around) and V is latitude
  // (clamps to the poles to avoid sampling across the singularity).
  VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  samplerInfo.magFilter     = VK_FILTER_LINEAR;
  samplerInfo.minFilter     = VK_FILTER_LINEAR;
  samplerInfo.mipmapMode    = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  samplerInfo.addressModeU  = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  samplerInfo.addressModeV  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  samplerInfo.addressModeW  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  samplerInfo.maxAnisotropy = 1.0f;

  res.samplerPool->acquireSampler(m_image.descriptor.sampler, samplerInfo);
  m_image.descriptor.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

  // Mirror the env-map sampler into the heap (fog and later
  // post-process passes sample this image from heap-only pipelines).
  // Sampler heap entries are deduped by nvvk::DescriptorHeap so
  // re-acquiring the same VkSamplerCreateInfo elsewhere returns the
  // same slot.
  if(m_resourceHeap != nullptr && m_resourceHeap->isSupported())
  {
    m_samplerHeapSlot = m_resourceHeap->acquireSamplerSlot(samplerInfo);
  }

  res.memoryTracker.addResource("Sky Environment Map",
                                {MemoryTracker::eDeviceImage,
                                 size_t(m_size.width * m_size.height * vkFormatBytesPerPixel(imageInfo.format))});

  // Register m_image in the resource heap: the bake shader indexes
  // heapStorageImages2D_wo[] with pc.sky.outImageSlot.  The slot is acquired
  // once per init() and released in deinit(), so init/deinit cycles (env-map
  // resolution changes) re-acquire it.  Without a heap there is no fallback
  // for the heap-only bake pipeline, so init fails.
  if(m_resourceHeap == nullptr || !m_resourceHeap->isSupported())
  {
    LOGE("SkyEnvMap::init: resource heap not available — bake pipeline depends on VK_EXT_descriptor_heap.\n");
    return false;
  }
  m_outImageSlot = m_resourceHeap->acquireImageSlot();
  if(m_outImageSlot == ResourceHeapManager::kInvalidImageSlot)
  {
    LOGE("SkyEnvMap::init: heap returned no slot for the output env-map image.\n");
    return false;
  }
  NVVK_CHECK(m_resourceHeap->writeStorageImage(m_outImageSlot, m_image.image, imageInfo.format, VK_IMAGE_LAYOUT_GENERAL));

  m_paramsDirty = true;
  return true;
}

bool SkyEnvMap::resize(Resources& res, VkExtent2D newSize)
{
  if(newSize.width == m_size.width && newSize.height == m_size.height)
    return true;
  if(m_image.image == VK_NULL_HANDLE)
  {
    setSize(newSize);
    return true;
  }
  NVVK_CHECK(vkDeviceWaitIdle(res.device));
  deinit(res);
  setSize(newSize);
  return init(res);
}

void SkyEnvMap::deinit(Resources& res)
{
  if(m_resourceHeap != nullptr && m_outImageSlot != ResourceHeapManager::kInvalidImageSlot)
  {
    m_resourceHeap->releaseImageSlot(m_outImageSlot);
    m_outImageSlot = ResourceHeapManager::kInvalidImageSlot;
  }
  if(m_resourceHeap != nullptr && m_samplerHeapSlot != ResourceHeapManager::kInvalidImageSlot)
  {
    m_resourceHeap->releaseSamplerSlot(m_samplerHeapSlot);
    m_samplerHeapSlot = ResourceHeapManager::kInvalidImageSlot;
  }
  if(m_image.image != VK_NULL_HANDLE)
  {
    res.memoryTracker.removeResource("Sky Environment Map");
    res.samplerPool->releaseSampler(m_image.descriptor.sampler);  // destroyImage() clears the descriptor
    res.allocator->destroyImage(m_image);
    m_image = {};
  }
  if(m_paramsBuffer.buffer != VK_NULL_HANDLE)
  {
    res.memoryTracker.removeResource("Sky parameters");
    res.allocator->destroyBuffer(m_paramsBuffer);
    m_paramsBuffer = {};
  }
  if(m_importanceTreeBuffer.buffer != VK_NULL_HANDLE)
  {
    res.memoryTracker.removeResource("Sky importance tree + aliases");
    res.allocator->destroyBuffer(m_importanceTreeBuffer);
    m_importanceTreeBuffer = {};
  }
  m_device       = VK_NULL_HANDLE;
  m_resourceHeap = nullptr;
}

bool SkyEnvMap::initPipeline(Resources& res)
{
  nvutils::ScopedTimer st("Compiling sky environment map pipeline");

  // Heap-only pipeline: no descriptor set, no pipeline layout.  The
  // descriptor-heap spec REQUIRES `layout = VK_NULL_HANDLE` when the
  // VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT flag is set, which we
  // apply through VkPipelineCreateFlags2CreateInfo (the 32-bit
  // flags field can't carry the new bit).  Push-data layout is derived
  // straight from the shader's SPIR-V (push_constant decoration); the
  // host pushes it via vkCmdPushDataEXT in update().
  shaderc::SpvCompilationResult shaderModule = res.compileShader("shaders/renderer/sky_envmap.comp.glsl", shaderc_compute_shader);
  if(shaderModule.GetCompilationStatus() != shaderc_compilation_status_success)
  {
    LOGE("Failed to compile sky_envmap.comp.glsl: %s\n", shaderModule.GetErrorMessage().c_str());
    return false;
  }

  m_pipeline = res.createHeapComputePipeline(shaderModule);
  if(m_pipeline == VK_NULL_HANDLE)
  {
    LOGE("Failed to create sky environment map compute pipeline\n");
    return false;
  }
  NVVK_DBG_NAME(m_pipeline);

  shaderc::SpvCompilationResult importanceModule =
      res.compileShader("shaders/renderer/sky_env_importance.comp.glsl", shaderc_compute_shader);
  if(importanceModule.GetCompilationStatus() != shaderc_compilation_status_success)
  {
    LOGE("Failed to compile sky_env_importance.comp.glsl: %s\n", importanceModule.GetErrorMessage().c_str());
    return false;
  }
  m_importancePipeline = res.createHeapComputePipeline(importanceModule);
  if(m_importancePipeline == VK_NULL_HANDLE)
  {
    LOGE("Failed to create sky importance compute pipeline\n");
    return false;
  }
  NVVK_DBG_NAME(m_importancePipeline);
  return true;
}

void SkyEnvMap::deinitPipeline(Resources& /*res*/)
{
  if(m_pipeline != VK_NULL_HANDLE)
  {
    vkDestroyPipeline(m_device, m_pipeline, nullptr);
    m_pipeline = VK_NULL_HANDLE;
  }
  if(m_importancePipeline != VK_NULL_HANDLE)
  {
    vkDestroyPipeline(m_device, m_importancePipeline, nullptr);
    m_importancePipeline = VK_NULL_HANDLE;
  }
}

void SkyEnvMap::update(VkCommandBuffer cmd)
{
  // 1) Push parameters every frame even when the bake is skipped, because the
  //    RT and fog passes read the uniform buffer by address
  //    (RtBindings::skyParamAddress, FogComputePushConstant::skyParamAddress).
  // A failed init()/initPipeline() is logged at load; without its resources
  // there is nothing to upload or bake.
  if(m_paramsBuffer.buffer == VK_NULL_HANDLE)
    return;
  vkCmdUpdateBuffer(cmd, m_paramsBuffer.buffer, 0, sizeof(shaderio::SkyPhysicalParameters), &m_params);

  if(memcmp(&m_params, &m_lastParams, sizeof(m_params)) != 0)
  {
    m_paramsDirty = true;
  }

  // 2) Single transfer→shader barrier broad enough to cover every later
  //    consumer in the same frame; without this, the local bake dispatch
  //    plus Renderer's own RT/fog passes would each need to re-issue it.
  {
    VkMemoryBarrier2 memBarrier{};
    memBarrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    // vkCmdUpdateBuffer executes in the CLEAR stage, which COPY does not cover.
    memBarrier.srcStageMask  = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    memBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    memBarrier.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
                               | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    memBarrier.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT;

    VkDependencyInfo depInfo{};
    depInfo.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    depInfo.memoryBarrierCount = 1;
    depInfo.pMemoryBarriers    = &memBarrier;

    vkCmdPipelineBarrier2(cmd, &depInfo);
  }

  if(!m_paramsDirty || m_pipeline == VK_NULL_HANDLE || m_importancePipeline == VK_NULL_HANDLE
     || m_image.image == VK_NULL_HANDLE || m_outImageSlot == ResourceHeapManager::kInvalidImageSlot)
  {
    return;
  }

  // 3) Re-bake.  Heap-driven pipeline — no descriptor sets are bound.
  //    The caller must have invoked ResourceHeapManager::cmdBindHeaps()
  //    immediately before us (see Renderer::render
  //    for the per-frame ordering).  Push data carries the output heap
  //    slot + the sky-parameter address; both are read by sky_envmap.comp.glsl
  //    through the SkyEnvMapPush block in shaders/renderer/sky_env_map.h.
  shaderio::SkyEnvMapPush push{};
  push.outImageSlot          = m_outImageSlot;
  push._pad                  = 0;
  push.skyParamAddress       = m_paramsBuffer.address;
  push.importanceTreeAddress = m_importanceTreeBuffer.address;
  push.envMapTexSlot         = m_outImageSlot;
  push.envMapSamplerSlot     = m_samplerHeapSlot;

  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &push, .size = sizeof(push)},
  };

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
  vkCmdPushDataEXT(cmd, &pushInfo);

  // SKY_ENV_MAP_WORKGROUP_SIZE comes from shaders/renderer/sky_env_map.h, the
  // same polyglot header the bake shader uses to pick its local_size, so the
  // host dispatch dimensions and the device tile size cannot drift out of sync.
  constexpr uint32_t workgroupSize = SKY_ENV_MAP_WORKGROUP_SIZE;
  uint32_t           groupCountX   = (m_size.width + workgroupSize - 1) / workgroupSize;
  uint32_t           groupCountY   = (m_size.height + workgroupSize - 1) / workgroupSize;
  vkCmdDispatch(cmd, groupCountX, groupCountY, 1);

  // Make the freshly baked image visible to the one-workgroup hierarchy
  // builder, then build the equal-solid-angle luminance sum tree.
  {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    barrier.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers    = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
  }
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_importancePipeline);
  vkCmdPushDataEXT(cmd, &pushInfo);
  vkCmdDispatch(cmd, 1, 1, 1);

  // 4) Compute write of the env map image -> sampled reads by every
  //    downstream consumer (RT, compositing, fog compute).
  {
    VkMemoryBarrier2 memBarrier{};
    memBarrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    memBarrier.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    memBarrier.dstStageMask  = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                               | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;

    VkDependencyInfo depInfo{};
    depInfo.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    depInfo.memoryBarrierCount = 1;
    depInfo.pMemoryBarriers    = &memBarrier;

    vkCmdPipelineBarrier2(cmd, &depInfo);
  }

  m_paramsDirty = false;
  m_lastParams  = m_params;
}
