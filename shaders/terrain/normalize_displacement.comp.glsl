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

// normalize_displacement: zero-mean a displacement texture
// ========================================================
//
// One-shot offline two-pass kernel that recenters a displacement map
// around 0.5. The same shader runs in two modes selected by the
// `mode` push constant:
//
//   mode 0 (reduction): each workgroup reduces 256 texels of one row via
//                       shared memory, then CAS-loops a float atomic add
//                       into totalSumBits. No CPU readback needed.
//   mode 1 (normalize): rereads the accumulated sum, computes
//                       offset = 0.5 - mean, writes (texel + offset)
//                       clamped to [0,1] into the R8 dstImage.
//
// totalSumBits holds the float bit pattern: the host clears it to 0 before
// mode 0 and runs mode 1 after a barrier.
//
// Dispatch shape: ceil(width / NORMALIZE_DISP_WORKGROUP_SIZE) x height groups
// (one row per group row: Vulkan only guarantees 65535 groups per dimension).

// Heap-only pipeline: pipelineLayout = VK_NULL_HANDLE, no descriptor set.
// The host pushes the source image's heap slot, the writeonly destination
// image slot (heapStorageImages2D_wo, formatless), the dedup'd sampler slot
// and the sum-buffer BDA through the NormalizeDispPush block shared with
// src/scene/scene_vk.cpp (terrain/normalize_displacement_shaderio.h).

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference : enable

#include "shaderio_core.h"
#include "heap_resources.h"
#include "terrain/normalize_displacement_shaderio.h"

layout(local_size_x = NORMALIZE_DISP_WORKGROUP_SIZE) in;

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer SumBuffer
{
  uint32_t totalSumBits;
};

layout(push_constant, scalar) uniform PushConstants
{
  NormalizeDispPush pc;
};

// shaderIO-style helpers: keep call sites readable while routing through
// the heap arrays + BDA.  Same pattern as fog / lights / bc_compress.
#define SRC_IMAGE sampler2D(heapTextures2D[nonuniformEXT(pc.srcImageSlot)], heapSamplers[nonuniformEXT(pc.samplerSlot)])
#define TOTAL_SUM_BITS SHIO_FIELD(SumBuffer, pc.sumBufferAddress, totalSumBits)

shared float sharedSum[NORMALIZE_DISP_WORKGROUP_SIZE];

void atomicAddFloat(float value)
{
  uint32_t expected = TOTAL_SUM_BITS;
  for(;;)
  {
    float    newVal = uintBitsToFloat(expected) + value;
    uint32_t result = atomicCompSwap(TOTAL_SUM_BITS, expected, floatBitsToUint(newVal));
    if(result == expected)
      break;
    expected = result;
  }
}

void main()
{
  ivec2    coord    = ivec2(gl_GlobalInvocationID.x, gl_WorkGroupID.y);
  bool     inBounds = uint32_t(coord.x) < pc.width;
  uint32_t lid      = gl_LocalInvocationID.x;

  if(pc.mode == NORMALIZE_DISP_MODE_REDUCE)
  {
    float v = 0.0;
    if(inBounds)
      v = texelFetch(SRC_IMAGE, coord, 0).r;

    sharedSum[lid] = v;
    barrier();

    for(uint32_t s = NORMALIZE_DISP_WORKGROUP_SIZE / 2u; s > 0u; s >>= 1u)
    {
      if(lid < s)
        sharedSum[lid] += sharedSum[lid + s];
      barrier();
    }

    if(lid == 0u)
      atomicAddFloat(sharedSum[0]);
  }
  else
  {
    if(!inBounds)
      return;

    float avg    = uintBitsToFloat(TOTAL_SUM_BITS) / float(pc.width * pc.height);
    float offset = 0.5 - avg;

    float v = texelFetch(SRC_IMAGE, coord, 0).r;
    v       = clamp(v + offset, 0.0, 1.0);
    HEAP_IMG_STORE_WO(pc.dstImageSlot, coord, vec4(v, 0.0, 0.0, 0.0));
  }
}
