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

// P010Encode — implementation. See p010_encode.hpp for responsibilities.
// The pipeline is rebuilt (rather than patched) whenever the source image
// format changes between rgba16f and rgba32f so we don't have to keep
// two variants alive.

#include "p010_encode.hpp"

#include <cassert>

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "resources.hpp"
#include "resource_heap_manager.hpp"
#include "shaders/renderer/render_shaderio.h"


bool P010Encode::recompile(Resources& res, bool useAccumulation)
{
  nvutils::ScopedTimer st("Compiling P010 conversion pipeline");

  // The output-image macros select the heapStorageImages2D_rgba16f vs
  // heapStorageImages2D_rgba32f array in heap_resources.h.
  res.glslCompiler->defaultOptions();
  shaderc::CompileOptions options = res.outputImageCompileOptions(useAccumulation);

  return res.rebuildHeapComputePipeline(pipeline, "shaders/postprocess/fp16_to_p010.comp.glsl", &options);
}


void P010Encode::dispatch(VkCommandBuffer cmd,
                          Resources&      res,
                          uint32_t        sourceImageSlot,
                          VkDeviceAddress outputBufferAddress,
                          uint32_t        renderWidth,
                          uint32_t        renderHeight,
                          bool            hdrLinear)
{
  if(!isActive())
    return;

  // The P010 shader packs the image as 2x2 macro-pixel blocks and expects
  // the encode dimensions rounded up to a 16-pixel alignment.
  const uint32_t encWidth  = (renderWidth + 15) & ~15u;
  const uint32_t encHeight = (renderHeight + 15) & ~15u;

  // Per the VK_EXT_descriptor_heap mutual-exclusivity rule, re-bind the heap
  // before issuing the pipeline. Caller doesn't need to restore descriptor-set
  // state afterwards: P010 is the last GPU work in the frame's render path
  // before the buffer copy (vkCmdCopyBuffer doesn't consult descriptors).
  assert(res.resourceHeap != nullptr && "P010Encode requires ResourceHeapManager (heap-only pipeline).");
  res.resourceHeap->cmdBindHeaps(cmd);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

  render_shaderio::P010EncodeShaderIO pc{};
  pc.outputBufferAddress = outputBufferAddress;
  pc.sourceImageSlot     = sourceImageSlot;
  pc.width               = renderWidth;
  pc.height              = renderHeight;
  pc.encWidth            = encWidth;
  pc.encHeight           = encHeight;
  pc.hdrLinear           = hdrLinear ? 1u : 0u;

  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &pc, .size = sizeof(pc)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);

  // One invocation per 2x2 macro-pixel.
  constexpr uint32_t kGroup  = P010_ENCODE_GROUP_SIZE;
  const uint32_t     groupsX = (encWidth / 2 + kGroup - 1) / kGroup;
  const uint32_t     groupsY = (encHeight / 2 + kGroup - 1) / kGroup;
  vkCmdDispatch(cmd, groupsX, groupsY, 1);

  // Make the shader writes visible to the subsequent vkCmdCopyBuffer that
  // moves P010 bytes from device-local to host-visible memory.
  VkMemoryBarrier memBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  memBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &memBarrier, 0,
                       nullptr, 0, nullptr);
}


void P010Encode::deinit(Resources& res)
{
  vkDestroyPipeline(res.device, pipeline, nullptr);
  pipeline = VK_NULL_HANDLE;
}
