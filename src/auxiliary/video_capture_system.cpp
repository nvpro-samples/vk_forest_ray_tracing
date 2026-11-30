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

// VideoCaptureSystem — readback ring allocation, per-frame readback copies and
// CPU-side hand-off of finished frames to the encoder.
//
// Device waits and semaphore queries are the caller's job (rationale in the
// header). All readback frames share captureSize; a resize goes through
// destroyReadback + initReadback.

#include "video_capture_system.hpp"

#include <algorithm>
#include <cstring>

#include <volk.h>
#include <vk_mem_alloc.h>

#include "nvutils/logger.hpp"
#include "nvvk/barriers.hpp"
#include "nvvk/debug_util.hpp"


// 16-pixel-aligned dimensions of the planes fp16_to_p010.comp.glsl writes. The
// encoder frame size is only rounded to even (capture_video.cpp), which
// repacks the planes when the two differ.
static VkExtent2D p010StorageSize(VkExtent2D size)
{
  return {(size.width + 15) & ~15u, (size.height + 15) & ~15u};
}


void VideoCaptureSystem::destroyReadback(nvvk::ResourceAllocator& alloc)
{
  for(auto& frame : readback)
  {
    if(frame.p010DeviceBuffer.buffer)
      alloc.destroyBuffer(frame.p010DeviceBuffer);
    if(frame.buffer.buffer)
      alloc.destroyBuffer(frame.buffer);
    if(frame.image.image)
      alloc.destroyImage(frame.image);
    frame = {};
  }
  readback.clear();
}


bool VideoCaptureSystem::initReadback(uint32_t frameCycleCount, nvvk::ResourceAllocator& alloc, VkExtent2D size)
{
  destroyReadback(alloc);

  readback.resize(frameCycleCount);

  if(hdr)
  {
    // HDR path: GPU compute shader converts fp16 -> P010 on the device.
    // We need a device-local storage buffer (compute shader output) and
    // a host-visible readback buffer (DMA copy target for CPU).
    // Size in bytes is Y plane (ew*eh*2) + interleaved CbCr at half-res
    // (ew*eh*1) = ew*eh*3.
    const VkExtent2D   enc      = p010StorageSize(size);
    const VkDeviceSize p010Size = VkDeviceSize(enc.width) * VkDeviceSize(enc.height) * 3;

    for(auto& frame : readback)
    {
      if(alloc.createBuffer(frame.p010DeviceBuffer, p010Size,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE)
         != VK_SUCCESS)
      {
        LOGE("Video capture: failed to create P010 device buffer\n");
        destroyReadback(alloc);
        return false;
      }
      NVVK_DBG_CUSTOM_NAME(frame.p010DeviceBuffer.buffer, "Video capture P010");

      if(alloc.createBuffer(frame.buffer, p010Size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT)
         != VK_SUCCESS)
      {
        LOGE("Video capture: failed to create P010 readback buffer\n");
        destroyReadback(alloc);
        return false;
      }
      NVVK_DBG_CUSTOM_NAME(frame.buffer.buffer, "Video capture P010 readback");

      if(!frame.buffer.mapping)
      {
        LOGE("Video capture: P010 readback buffer not mapped\n");
        destroyReadback(alloc);
        return false;
      }
    }
  }
  else
  {
    // SDR path: blit (format conversion) to an intermediate image, then copy to host buffer.
    for(auto& frame : readback)
    {
      VkImageCreateInfo imageCreateCI = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      imageCreateCI.imageType         = VK_IMAGE_TYPE_2D;
      imageCreateCI.format            = VK_FORMAT_R8G8B8A8_UNORM;
      imageCreateCI.extent.width      = size.width;
      imageCreateCI.extent.height     = size.height;
      imageCreateCI.extent.depth      = 1;
      imageCreateCI.arrayLayers       = 1;
      imageCreateCI.mipLevels         = 1;
      imageCreateCI.initialLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
      imageCreateCI.samples           = VK_SAMPLE_COUNT_1_BIT;
      imageCreateCI.tiling            = VK_IMAGE_TILING_OPTIMAL;
      imageCreateCI.usage             = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

      VmaAllocationCreateInfo imageAllocInfo = {};
      imageAllocInfo.usage                   = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

      if(alloc.createImage(frame.image, imageCreateCI, imageAllocInfo) != VK_SUCCESS)
      {
        LOGE("Video capture: failed to create readback image\n");
        destroyReadback(alloc);
        return false;
      }
      NVVK_DBG_CUSTOM_NAME(frame.image.image, "Video capture readback image");

      VkDeviceSize bufferSize = VkDeviceSize(size.width) * VkDeviceSize(size.height) * 4;
      if(alloc.createBuffer(frame.buffer, bufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT)
         != VK_SUCCESS)
      {
        LOGE("Video capture: failed to create readback buffer\n");
        destroyReadback(alloc);
        return false;
      }
      NVVK_DBG_CUSTOM_NAME(frame.buffer.buffer, "Video capture readback");

      if(!frame.buffer.mapping)
      {
        LOGE("Video capture: readback buffer not mapped\n");
        destroyReadback(alloc);
        return false;
      }
    }
  }

  return true;
}


void VideoCaptureSystem::cmdCopyFrameToReadback(VkCommandBuffer cmd, ReadbackFrame& frame)
{
  if(frame.buffer.buffer == VK_NULL_HANDLE)
    return;

  if(frame.p010DeviceBuffer.buffer != VK_NULL_HANDLE)
  {
    const VkExtent2D enc = p010StorageSize(captureSize);
    VkBufferCopy     copyRegion{};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = 0;
    copyRegion.size      = VkDeviceSize(enc.width) * VkDeviceSize(enc.height) * 3;
    vkCmdCopyBuffer(cmd, frame.p010DeviceBuffer.buffer, frame.buffer.buffer, 1, &copyRegion);
  }
  else if(frame.image.image != VK_NULL_HANDLE)
  {
    nvvk::cmdImageMemoryBarrier(cmd, {frame.image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});

    VkBufferImageCopy copyRegion{};
    copyRegion.bufferOffset      = 0;
    copyRegion.bufferRowLength   = 0;
    copyRegion.bufferImageHeight = 0;
    copyRegion.imageSubresource  = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copyRegion.imageOffset       = {0, 0, 0};
    copyRegion.imageExtent       = {captureSize.width, captureSize.height, 1};
    vkCmdCopyImageToBuffer(cmd, frame.image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, frame.buffer.buffer, 1, &copyRegion);
    frame.layoutState = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  }

  // Make the copy visible to the host read in flushReadback.
  const VkMemoryBarrier hostBarrier{.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                    .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hostBarrier, 0, nullptr, 0, nullptr);
}


void VideoCaptureSystem::stopAndDestroy(nvvk::ResourceAllocator& alloc)
{
  if(capture.isActive())
    capture.stop();
  destroyReadback(alloc);
  readbackNeedsDestroy = false;
}


void VideoCaptureSystem::flushReadback(uint64_t signalCounter, nvvk::ResourceAllocator& alloc)
{
  if(!capture.isActive() || readback.empty())
    return;

  // Frames whose render submit has reached the signal value; touching a buffer
  // before the GPU finishes writing it returns garbage. Several can be ready at
  // once (always on the final flush), so they are encoded in submit order.
  std::vector<ReadbackFrame*> readyFrames;
  for(auto& frame : readback)
  {
    if(frame.pending && signalCounter >= frame.pendingValue)
      readyFrames.push_back(&frame);
  }
  std::sort(readyFrames.begin(), readyFrames.end(),
            [](const ReadbackFrame* a, const ReadbackFrame* b) { return a->pendingValue < b->pendingValue; });

  for(ReadbackFrame* readyFrame : readyFrames)
  {
    ReadbackFrame& frame = *readyFrame;

    // Required on non-HOST_COHERENT memory; harmless on HOST_COHERENT.
    vmaInvalidateAllocation(alloc, frame.buffer.allocation, 0, VK_WHOLE_SIZE);
    frame.pending      = false;
    frame.pendingValue = 0;

    const uint32_t width  = captureSize.width;
    const uint32_t height = captureSize.height;
    const uint8_t* src    = frame.buffer.mapping;

    if(!src)
    {
      LOGW("Video capture: readback buffer mapping is null, skipping frame\n");
      continue;
    }

    // HDR: P010 planes at the 16-pixel aligned size written by the renderer's
    // compute shader (the encoder repacks them to the encode size). SDR: RGBA8,
    // whose alpha both encoders (NV12, JPEG) ignore. Either way a straight copy
    // into a recycled encoder buffer.
    size_t frameSize = size_t(width) * size_t(height) * 4;
    if(hdr)
    {
      const VkExtent2D enc = p010StorageSize({width, height});
      frameSize            = size_t(enc.width) * size_t(enc.height) * 3;
    }
    std::vector<uint8_t> pixels = capture.getRecycledBuffer(frameSize);
    std::memcpy(pixels.data(), src, frameSize);

    capture.enqueueFrame(std::move(pixels));
  }
}
