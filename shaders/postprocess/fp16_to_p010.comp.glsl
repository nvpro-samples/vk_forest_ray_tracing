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

/*
 * Post chain position: optional terminal pass for HDR HEVC video capture.
 *   Runs after compositing and before frame generation; reads the final
 *   scRGB fp16 image and produces a P010 (10-bit YUV 4:2:0) buffer at the
 *   16-aligned encode resolution (encWidth x encHeight) for HEVC Main 10.
 *
 * Each thread processes one 2x2 pixel block, producing:
 *   - 4 luma (Y) samples in the Y plane.
 *   - 1 chroma pair (Cb, Cr) in the interleaved UV plane.
 *
 * Output storage buffer (P010 layout):
 *   Y  plane: encWidth * encHeight  uint16 values (10-bit << 6).
 *   UV plane: encWidth * encHeight / 2 uint16 values (interleaved Cb, Cr).
 *   Buffer is accessed as uint32[] — each element packs two adjacent uint16.
 *
 * Heap-only pipeline —
 * pipelineLayout = VK_NULL_HANDLE, no descriptor set.  The host pushes the
 * source-image heap slot + output-buffer BDA through P010EncodeShaderIO
 * (see shaders/renderer/render_shaderio.h).
 *
 * Dispatched from src/postprocess/p010_encode.cpp.
 */

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference : enable

#include "renderer/render_shaderio.h"
#include "heap_resources.h"
#include "nvvkhl/shaders/dh_tonemap.h"  // toLinear

// Storage-image array selector: the source image is the post-DLSS color
// image (gBuffer.outImage / gBuffer.aoImage / dlssOut.outImage), bound at
// one of two formats depending on whether progressive accumulation is on.
// Pick the matching heap array at compile time so imageLoad sees the
// right format qualifier — same mechanism as the fog/froxel pipelines.
#if defined(OUTPUT_IMAGE_RGBA32F)
#define HEAP_SRC_IMAGES heapStorageImages2D_rgba32f
#else
#define HEAP_SRC_IMAGES heapStorageImages2D_rgba16f
#endif

layout(local_size_x = P010_ENCODE_GROUP_SIZE, local_size_y = P010_ENCODE_GROUP_SIZE) in;

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer P010OutputBuf
{
  uint32_t data[];
};

layout(push_constant, scalar) uniform P010EncodeShaderIO_
{
  P010EncodeShaderIO pc;
};

float linearToPQ(float nits)
{
  float Y  = max(nits / 10000.0, 0.0);
  float Ym = pow(Y, 0.1593017578125);
  float n  = (0.8359375 + 18.8515625 * Ym) / (1.0 + 18.6875 * Ym);
  return pow(n, 78.84375);
}

void main()
{
  uint32_t bx = gl_GlobalInvocationID.x;
  uint32_t by = gl_GlobalInvocationID.y;
  uint32_t x  = bx * 2;
  uint32_t y  = by * 2;

  if(x >= pc.encWidth || y >= pc.encHeight)
    return;

  float    pqR[4], pqG[4], pqB[4];
  uint32_t yShifted[4];

  for(int32_t k = 0; k < 4; k++)
  {
    uint32_t py = min(y + uint32_t(k >> 1), pc.height - 1);
    uint32_t px = min(x + uint32_t(k & 1), pc.width - 1);

    vec4 pixel = HEAP_IMG_LOAD_RW(HEAP_SRC_IMAGES, pc.sourceImageSlot, ivec2(px, py));
    vec3 color = pixel.rgb;

    vec3 nits;
    if(pc.hdrLinear != 0)
    {
      nits = max(color, vec3(0.0)) * 80.0;
    }
    else
    {
      nits = toLinear(color);
      nits = max(nits, vec3(0.0)) * 80.0;
    }

    // BT.709 -> BT.2020
    vec3 bt2020;
    bt2020.r = 0.6274040 * nits.r + 0.3292820 * nits.g + 0.0433136 * nits.b;
    bt2020.g = 0.0690970 * nits.r + 0.9195400 * nits.g + 0.0113612 * nits.b;
    bt2020.b = 0.0163916 * nits.r + 0.0880132 * nits.g + 0.8955950 * nits.b;

    pqR[k] = linearToPQ(max(bt2020.r, 0.0));
    pqG[k] = linearToPQ(max(bt2020.g, 0.0));
    pqB[k] = linearToPQ(max(bt2020.b, 0.0));

    float    yf   = 0.2627 * pqR[k] + 0.6780 * pqG[k] + 0.0593 * pqB[k];
    // + 0.5: round to the nearest code (the conversion truncates).
    uint32_t yVal = uint32_t(clamp(yf * 876.0 + 64.5, 64.0, 940.0));
    yShifted[k]   = yVal << 6;
  }

  // Y plane: pack two horizontally-adjacent uint16 into each uint32
  uint32_t halfW                                                      = pc.encWidth / 2;
  uint32_t yRow0                                                      = y * halfW + bx;
  uint32_t yRow1                                                      = (y + 1) * halfW + bx;
  SHIO_ARRAY_ELEM(P010OutputBuf, pc.outputBufferAddress, data, yRow0) = yShifted[0] | (yShifted[1] << 16);
  SHIO_ARRAY_ELEM(P010OutputBuf, pc.outputBufferAddress, data, yRow1) = yShifted[2] | (yShifted[3] << 16);

  // UV plane: average 2x2 block in PQ domain, interleave Cb/Cr
  float    avgR  = (pqR[0] + pqR[1] + pqR[2] + pqR[3]) * 0.25;
  float    avgG  = (pqG[0] + pqG[1] + pqG[2] + pqG[3]) * 0.25;
  float    avgB  = (pqB[0] + pqB[1] + pqB[2] + pqB[3]) * 0.25;
  float    avgY  = 0.2627 * avgR + 0.6780 * avgG + 0.0593 * avgB;
  float    cbf   = (avgB - avgY) / 1.8814;
  float    crf   = (avgR - avgY) / 1.4746;
  uint32_t cbVal = uint32_t(clamp(cbf * 896.0 + 512.5, 64.0, 960.0));
  uint32_t crVal = uint32_t(clamp(crf * 896.0 + 512.5, 64.0, 960.0));

  uint32_t uvBase                                                     = pc.encWidth * pc.encHeight / 2;
  uint32_t uvIdx                                                      = uvBase + by * halfW + bx;
  SHIO_ARRAY_ELEM(P010OutputBuf, pc.outputBufferAddress, data, uvIdx) = (cbVal << 6) | ((crVal << 6) << 16);
}
