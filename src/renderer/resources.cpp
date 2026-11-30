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

// Out-of-line Resources members: pipeline-cache load/save and heap-only
// compute pipeline creation.

#include "resources.hpp"

#include <cstdint>
#include <fstream>
#include <limits>
#include <new>
#include <vector>

#include <vk_mem_alloc.h>

#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "nvvk/barriers.hpp"
#include "nvvk/pipeline.hpp"

#include "cache_stream.hpp"
#include "../fatal_error_log.hpp"


void Resources::initPipelineCache(const std::filesystem::path& cacheDir)
{
  // The file name carries a version tag so a cache written by a build with a
  // different pipeline feature set does not seed this one; bump it when the
  // pipeline state changes incompatibly.
  m_pipelineCachePath = cacheDir / "pipeline_cache_descriptor_heap_v2.bin";

  std::vector<uint8_t>      initialData;
  VkPipelineCacheCreateInfo createInfo{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};

  std::error_code fsError;
  if(std::filesystem::exists(scene::extendedLengthPath(m_pipelineCachePath), fsError))
  {
    std::ifstream file(scene::extendedLengthPath(m_pipelineCachePath), std::ios::binary | std::ios::ate);
    if(file.is_open())
    {
      const std::streamoff size = file.tellg();
      if(size > 0 && uintmax_t(size) <= initialData.max_size() && size <= std::numeric_limits<std::streamsize>::max())
      {
        try
        {
          initialData.resize(size_t(size));
          file.seekg(0);
          file.read(reinterpret_cast<char*>(initialData.data()), std::streamsize(size));
          if(file.gcount() == size)
          {
            createInfo.initialDataSize = initialData.size();
            createInfo.pInitialData    = initialData.data();
            LOGI("Loaded pipeline cache (%zu bytes) from %s\n", initialData.size(),
                 nvutils::utf8FromPath(m_pipelineCachePath).c_str());
          }
          else
          {
            LOGW("Pipeline cache '%s' could not be read completely, starting fresh\n",
                 nvutils::utf8FromPath(m_pipelineCachePath).c_str());
          }
        }
        catch(const std::bad_alloc&)
        {
          LOGW("Pipeline cache '%s' does not fit in host memory, starting fresh\n",
               nvutils::utf8FromPath(m_pipelineCachePath).c_str());
        }
      }
      else if(size != 0)
      {
        LOGW("Pipeline cache '%s' has an invalid or unsupported size, starting fresh\n",
             nvutils::utf8FromPath(m_pipelineCachePath).c_str());
      }
    }
  }
  else
  {
    LOGI("No pipeline cache file found at %s, starting fresh\n", nvutils::utf8FromPath(m_pipelineCachePath).c_str());
  }

  VkResult result = vkCreatePipelineCache(device, &createInfo, nullptr, &pipelineCache);
  if(result != VK_SUCCESS)
  {
    LOGW("Failed to create pipeline cache (VkResult %d), proceeding without cache\n", result);
    pipelineCache = VK_NULL_HANDLE;
  }
  else
  {
    size_t initialCacheSize = 0;
    vkGetPipelineCacheData(device, pipelineCache, &initialCacheSize, nullptr);
    LOGI("Pipeline cache created (internal size: %zu bytes, seeded: %s)\n", initialCacheSize,
         createInfo.initialDataSize > 0 ? "yes" : "no");
  }
}

void Resources::savePipelineCache()
{
  if(pipelineCache == VK_NULL_HANDLE || m_pipelineCachePath.empty())
    return;

  size_t dataSize = 0;
  if(vkGetPipelineCacheData(device, pipelineCache, &dataSize, nullptr) != VK_SUCCESS || dataSize == 0)
    return;

  std::vector<uint8_t> data(dataSize);
  if(vkGetPipelineCacheData(device, pipelineCache, &dataSize, data.data()) != VK_SUCCESS)
    return;

  std::error_code fsError;
  std::filesystem::create_directories(m_pipelineCachePath.parent_path(), fsError);
  if(fsError)
  {
    LOGW("Pipeline cache directory '%s' could not be created: %s\n",
         nvutils::utf8FromPath(m_pipelineCachePath.parent_path()).c_str(), fsError.message().c_str());
    return;
  }
  // Through a per-writer temporary file, so a failed write or a second instance
  // saving at the same time never leaves a truncated or interleaved cache behind.
  const bool written = scene::writeCacheFile(m_pipelineCachePath, "pipeline cache", [&](std::ofstream& file) {
    file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(dataSize));
  });
  if(!written)
    return;
  LOGI("Saved pipeline cache (%zu bytes) to %s\n", dataSize, nvutils::utf8FromPath(m_pipelineCachePath).c_str());
}

void Resources::deinitPipelineCache()
{
  savePipelineCache();
  if(pipelineCache != VK_NULL_HANDLE)
  {
    vkDestroyPipelineCache(device, pipelineCache, nullptr);
    pipelineCache = VK_NULL_HANDLE;
  }
}

void Resources::flushUploads() const
{
  LoadingScreen::instance().dispatchToMainThreadAndWait([this] { NVVK_CHECK(uploader->flushPending()); });
}

void Resources::finishUploads() const
{
  flushUploads();
  NVVK_CHECK(uploader->waitForCompletion());
}

void* orderUploadBatch(VkCommandBuffer cmd, uint32_t /*submitCount*/, nvvk::SemaphoreState& /*semaphoreState*/, bool begin, void* /*payload*/)
{
  if(begin)
  {
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
  }
  else
  {
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
  }
  return nullptr;
}

std::vector<uint8_t> Resources::readImageToHost(const nvvk::Image& image)
{
  std::vector<uint8_t> pixels;

  const uint32_t      bpp    = vkFormatBytesPerPixel(image.format);
  const VkImageLayout layout = image.descriptor.imageLayout;
  if(bpp == 0 || layout == VK_IMAGE_LAYOUT_UNDEFINED)
  {
    LOGE("readImageToHost: unsupported format %d or undefined layout\n", int32_t(image.format));
    return pixels;
  }

  const VkDeviceSize size = VkDeviceSize(image.extent.width) * image.extent.height * bpp;
  nvvk::Buffer       buffer;
  if(allocator->createBuffer(buffer, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                             VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT)
     != VK_SUCCESS)
  {
    return pixels;
  }

  {
    // The destructor submits and waits, so the mapping below sees the copy.
    nvvk::ScopeCommandBuffer cmd(device, queue);
    nvvk::cmdImageMemoryBarrier(cmd, {image.image, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent      = {image.extent.width, image.extent.height, 1};
    vkCmdCopyImageToBuffer(cmd, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer.buffer, 1, &region);

    nvvk::cmdImageMemoryBarrier(cmd, {image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout});
    const VkMemoryBarrier hostBarrier{.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                      .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hostBarrier, 0, nullptr, 0, nullptr);
  }

  vmaInvalidateAllocation(*allocator, buffer.allocation, 0, VK_WHOLE_SIZE);
  if(buffer.mapping != nullptr)
    pixels.assign(buffer.mapping, buffer.mapping + size);
  allocator->destroyBuffer(buffer);
  return pixels;
}

std::vector<uint8_t> Resources::readBufferToHost(const nvvk::Buffer& buffer)
{
  std::vector<uint8_t> data;
  if(buffer.buffer == VK_NULL_HANDLE || buffer.bufferSize == 0)
    return data;

  nvvk::Buffer hostReadback;
  if(allocator->createBuffer(hostReadback, buffer.bufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                             VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT)
     != VK_SUCCESS)
  {
    return data;
  }

  {
    // The destructor submits and waits, so the mapping below sees the copy.
    nvvk::ScopeCommandBuffer cmd(device, queue);
    const VkBufferCopy       copy{.size = buffer.bufferSize};
    vkCmdCopyBuffer(cmd, buffer.buffer, hostReadback.buffer, 1, &copy);
    const VkMemoryBarrier hostBarrier{.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                      .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hostBarrier, 0, nullptr, 0, nullptr);
  }

  vmaInvalidateAllocation(*allocator, hostReadback.allocation, 0, VK_WHOLE_SIZE);
  if(hostReadback.mapping != nullptr)
    data.assign(hostReadback.mapping, hostReadback.mapping + buffer.bufferSize);
  allocator->destroyBuffer(hostReadback);
  return data;
}

// fatalerrorlog::fatal ends the process with _Exit(3), which is safe from any
// thread: the ray-tracing and aux pipelines build on the render thread, the
// subsystem compute pipelines on the loader thread.
void Resources::exitOnFatalShaderFailure(const std::string& message) const
{
  LOGE("%s\n", message.c_str());
  fatalerrorlog::fatal("Shader failures are fatal in headless runs; exiting");
}

bool Resources::rebuildHeapComputePipeline(VkPipeline&                    pipeline,
                                           const std::filesystem::path&   shaderPath,
                                           shaderc::CompileOptions*       options,
                                           shaderc::SpvCompilationResult* outCompiled)
{
  shaderc::SpvCompilationResult compiled = compileShader(shaderPath, shaderc_glsl_compute_shader, options);
  if(!nvvkglsl::GlslCompiler::isValid(compiled))
  {
    LOGW("Keeping the previous pipeline: %s did not compile\n", nvutils::utf8FromPath(shaderPath).c_str());
    return false;
  }

  VkPipeline replacement = createHeapComputePipeline(compiled);
  if(replacement == VK_NULL_HANDLE)
    return false;

  if(pipeline != VK_NULL_HANDLE)
  {
    vkDeviceWaitIdle(device);
    vkDestroyPipeline(device, pipeline, nullptr);
  }
  pipeline = replacement;
  if(outCompiled != nullptr)
    *outCompiled = std::move(compiled);
  return true;
}

shaderc::CompileOptions Resources::outputImageCompileOptions(bool dlssOffAccumulation) const
{
  shaderc::CompileOptions options(glslCompiler->options());
  // OUTPUT_IMAGE_TYPE names the format for anyone reading the options (the
  // comments use it too); shaders select their arrays by OUTPUT_IMAGE_RGBA32F.
  options.AddMacroDefinition("OUTPUT_IMAGE_TYPE", dlssOffAccumulation ? "rgba32f" : "rgba16f");
  if(dlssOffAccumulation)
    options.AddMacroDefinition("OUTPUT_IMAGE_RGBA32F");
  return options;
}

VkPipeline Resources::createHeapComputePipeline(const shaderc::SpvCompilationResult& spirv) const
{
  // The descriptor-heap spec requires layout == VK_NULL_HANDLE when the heap
  // bit is set; the bit itself only exists in the 64-bit flags2 chain.
  VkPipelineCreateFlags2CreateInfo flags2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
  flags2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
  const char* dumpDir = pipelineDumpDir();
  if(dumpDir)
    flags2.flags |= VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;

  VkShaderModuleCreateInfo shaderInfo = glslCompiler->makeShaderModuleCreateInfo(spirv);

  VkComputePipelineCreateInfo compInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  compInfo.pNext       = &flags2;
  compInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  compInfo.stage.pNext = &shaderInfo;
  compInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  compInfo.stage.pName = "main";
  compInfo.layout      = VK_NULL_HANDLE;

  VkPipeline     pipeline = VK_NULL_HANDLE;
  const VkResult result   = vkCreateComputePipelines(device, pipelineCache, 1, &compInfo, nullptr, &pipeline);
  if(result != VK_SUCCESS)
  {
    LOGE("Failed to create heap-only compute pipeline (VkResult %d)\n", int32_t(result));
    if(shaderFailureIsFatal)
      exitOnFatalShaderFailure("A compute pipeline could not be created");
    return VK_NULL_HANDLE;
  }
  if(dumpDir)
  {
    static int  dumpIndex = 0;
    std::string base      = std::string(dumpDir) + "/cs" + std::to_string(dumpIndex++);
    nvvk::dumpPipelineStats(device, pipeline, base + "_stats.txt");
    nvvk::dumpPipelineInternals(device, pipeline, base);
  }
  return pipeline;
}
