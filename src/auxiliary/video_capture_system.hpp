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

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>
#include <vulkan/vulkan_core.h>

#include "nvvk/resource_allocator.hpp"

#include "capture_video.hpp"

// VideoCaptureSystem — owner of every piece of state needed to stream the
// final composited image out to disk as a video (H.264 / H.265 SDR or HDR P010).
//
//   capture          : encoder wrapper (Media Foundation; see capture_video.hpp).
//   readback         : per-frame-cycle Vulkan staging resources (image +
//                      host-visible buffer; P010 device buffer for HDR).
//   captureSize      : resolution the readback rings were allocated for.
//   fps / codecIndex : user-visible capture settings (persisted via app_config).
//   bitrateMbps      : 0 = auto (resolution-dependent default).
//   hdr              : HEVC Main 10 + PQ path (the renderer's compute shader
//                      converts fp16 -> P010 on the GPU).
//   readbackNeedsDestroy :
//                      set when a capture stops mid-frame (render size or HDR
//                      change, P010 pass lost); the readback rings are then
//                      torn down outside the render loop.
//
// This class never waits on the device or queries the frame-signal
// semaphore. The caller owns both and decides when a wait is appropriate; the
// only Vulkan commands recorded here are the readback copies of a finished
// frame.
class VideoCaptureSystem
{
public:
  // Per-frame-cycle readback resources.  One is active at a time; indexing
  // mirrors nvapp::Application::getFrameCycleIndex().
  struct ReadbackFrame
  {
    nvvk::Image   image            = {};  // OPTIMAL-tiled blit target (SDR only: R8G8B8A8_UNORM).
    nvvk::Buffer  buffer           = {};  // Host-visible readback buffer (SDR: RGBA8, HDR: P010).
    nvvk::Buffer  p010DeviceBuffer = {};  // Device-local P010 storage buffer (HDR only; compute shader output).
    VkImageLayout layoutState      = VK_IMAGE_LAYOUT_UNDEFINED;
    bool          pending          = false;
    uint64_t      pendingValue     = 0;
  };

  // VideoCapture clamps an explicit bitrate to [kMinBitrateMbps, kMaxBitrateMbps],
  // so offering other values in the UI or accepting them from a config file
  // would only misreport the recording. 0 selects the automatic bitrate.
  static constexpr float kMinBitrateMbps = 1.0f;
  static constexpr float kMaxBitrateMbps = 300.0f;
  static float           clampBitrateMbps(float mbps)
  {
    return mbps > 0.f ? std::clamp(mbps, kMinBitrateMbps, kMaxBitrateMbps) : 0.f;
  }

  // Encoder + readback state; public so app_config.cpp can persist the
  // settings directly.
  VideoCapture               capture;
  std::vector<ReadbackFrame> readback;
  VkExtent2D                 captureSize          = {};
  int32_t                    fps                  = 60;
  float                      bitrateMbps          = 0.f;    // 0 = auto
  int32_t                    codecIndex           = 1;      // 0 = H.264, 1 = H.265
  bool                       hdr                  = false;  // HDR video capture (10-bit HEVC + PQ)
  bool                       readbackNeedsDestroy = false;

  // Allocate frameCycle worth of readback resources sized to `size`.
  // The `hdr` flag on this object decides SDR (blit+RGBA8) vs HDR (P010 compute
  // output + readback) layout.
  bool initReadback(uint32_t frameCycleCount, nvvk::ResourceAllocator& alloc, VkExtent2D size);

  // Records the copies of a finished frame into `frame.buffer` and makes them
  // visible to the host: the blit image (SDR) or the P010 device buffer (HDR).
  // The blit image arrives in TRANSFER_DST_OPTIMAL and is left in
  // TRANSFER_SRC_OPTIMAL (layoutState), the layout the next blit transitions it from.
  void cmdCopyFrameToReadback(VkCommandBuffer cmd, ReadbackFrame& frame);

  // Free every ReadbackFrame resource and clear the ring.  Safe to call
  // multiple times (idempotent).  Caller must have already waited for the
  // GPU to be done with these resources (vkDeviceWaitIdle or equivalent).
  void destroyReadback(nvvk::ResourceAllocator& alloc);

  // Convenience: stop the encoder thread and free the readback rings.
  // Caller remains responsible for vkDeviceWaitIdle before calling this.
  void stopAndDestroy(nvvk::ResourceAllocator& alloc);

  // Poll each pending readback frame; if its signal value has been reached
  // (signalCounter >= pendingValue), copy the mapped bytes into an
  // encoder-owned buffer and enqueue it.
  // `signalCounter` is the current value of the frame-signal timeline
  // semaphore, fetched by the caller via vkGetSemaphoreCounterValue.
  void flushReadback(uint64_t signalCounter, nvvk::ResourceAllocator& alloc);

  // Convenience shim so callers can treat VideoCaptureSystem as "the capture".
  bool isActive() const { return capture.isActive(); }
};
