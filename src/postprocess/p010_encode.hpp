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

#include <cstdint>
#include <vulkan/vulkan_core.h>

struct Resources;

// P010Encode — GPU fp16 -> P010 conversion pass used by HDR video
// capture. Optional terminal stage in the post-process chain (see
// postprocess.hpp): runs after Compositing has produced the final
// DISPLAY-resolution color image and packs it into a buffer the
// host-side video encoder consumes. Skipped when video capture is
// inactive.
//
// Heap-only pipeline.
// pipelineLayout = VK_NULL_HANDLE; the host pushes the source-image
// heap slot + output-buffer BDA through P010EncodeShaderIO.  The
// shader reads a floating-point source image (rgba16f, or rgba32f in
// accumulation mode) through a heapStorageImages2D_* array and packs
// it into 10-bit-per-channel P010 (Y plane + interleaved UV plane) in
// a single BDA-addressed storage buffer.
class P010Encode
{
public:
  // (Re)compile the shader and rebuild the compute pipeline. Must be
  // called again when the source image format changes (e.g. when toggling
  // Dlss::eOffAccumulation, which switches between rgba16f and rgba32f).
  // Returns false when the pipeline was not rebuilt.
  bool recompile(Resources& res, bool useAccumulation);

  // Record the dispatch + post-dispatch shader->transfer memory barrier.
  // Caller is responsible for the subsequent vkCmdCopyBuffer out of the
  // device-local P010 buffer.  Safe to call even if isActive() is false
  // (it becomes a no-op); callers typically gate on isActive() to skip
  // the surrounding bookkeeping as well.
  //
  // sourceImageSlot:    heap slot index of the source storage image (one
  //                     of gBuffer.outImageHeapSlot,
  //                     gBuffer.aoImageHeapSlot, or
  //                     gBuffer.dlssOutImageHeapSlot — picked by the
  //                     caller from getVideoCaptureSourceImageHeapSlot
  //                     in forest_element.cpp).
  // outputBufferAddress: device address of the P010 storage buffer
  //                     (must have VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT).
  void dispatch(VkCommandBuffer cmd,
                Resources&      res,
                uint32_t        sourceImageSlot,
                VkDeviceAddress outputBufferAddress,
                uint32_t        renderWidth,
                uint32_t        renderHeight,
                bool            hdrLinear);

  void deinit(Resources& res);

  // True once recompile() succeeded at least once.
  bool isActive() const { return pipeline != VK_NULL_HANDLE; }

  VkPipeline pipeline{VK_NULL_HANDLE};
};
