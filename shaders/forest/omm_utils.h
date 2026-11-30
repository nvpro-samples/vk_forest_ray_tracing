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

#ifndef OMM_UTILS_H
#define OMM_UTILS_H

// Bary -> 1D micro-triangle index helpers for OMMs (Opacity Micromaps).
//
// Standard space-filling-curve helpers from the Vulkan/NVIDIA OMM spec. The
// encoding MUST match libs/ommlod/shaders/ommlod_omm_utils.slang;
// `omm_sparse_data_utils.h` uses bary2index to address the sparse pool.
//
// Pure functions, no buffer references.

// Interleave even bits from x with odd bits from y.
uint32_t interleaveBits(uint32_t x, uint32_t y)
{
  x = (x & 0xffffu) | (y << 16);
  x = ((((x >> 8) & 0x0000ff00u) | ((x << 8) & ~0x0000ff00u)) & 0x00ffff00u) | (x & ~0x00ffff00u);
  x = ((((x >> 4) & 0x00f000f0u) | ((x << 4) & ~0x00f000f0u)) & 0x0ff00ff0u) | (x & ~0x0ff00ff0u);
  x = ((((x >> 2) & 0x0c0c0c0cu) | ((x << 2) & ~0x0c0c0c0cu)) & 0x3c3c3c3cu) | (x & ~0x3c3c3c3cu);
  x = ((((x >> 1) & 0x22222222u) | ((x << 1) & ~0x22222222u)) & 0x66666666u) | (x & ~0x66666666u);
  return x;
}

// Inclusive prefix XOR over the low 16 bits: bit i becomes the XOR of bits i..15
// (log(n) XORs and shifts).
uint32_t prefixEor(uint32_t x)
{
  x ^= x >> 1;
  x ^= x >> 2;
  x ^= x >> 4;
  x ^= x >> 8;

  return x;
}

// Quantize barycentrics from float to uint32_t at the given subdivision level.
void quantizeBary(float u, float v, uint32_t level, out uint32_t iu, out uint32_t iv, out uint32_t iw)
{
  uint32_t      resolution = 1u << level;
  precise float fu         = u * float(resolution);
  precise float fv         = v * float(resolution);

  iu = uint32_t(fu);
  iv = uint32_t(fv);

  precise float uf = fu - float(iu);
  precise float vf = fv - float(iv);

  if(iu >= resolution)
    iu = resolution - 1u;
  if(iv >= resolution)
    iv = resolution - 1u;

  uint32_t iuv = iu + iv;

  if(iuv >= resolution)
    iu -= iuv - resolution + 1u;

  iw = ~(iu + iv);

  if(uf + vf > 1.0 && iuv < resolution - 1u)
    --iw;
}

// Convert discrete barycentrics to distance along the curve
uint32_t bary2index(uint32_t iu, uint32_t iv, uint32_t iw, uint32_t level)
{
  uint32_t b0 = ~(iu ^ iw);
  b0 &= ((1u << level) - 1u);

  uint32_t t  = (iu ^ iv) & b0;
  uint32_t f  = prefixEor(t);
  uint32_t b1 = ((f ^ iu) & ~b0) | t;

  return interleaveBits(b0, b1);
}

// Convert barycentrics to index along the curve
uint32_t bary2index(float u, float v, uint32_t level)
{
  uint32_t iu, iv, iw;
  quantizeBary(u, v, level, iu, iv, iw);
  return bary2index(iu, iv, iw, level);
}

#endif  // OMM_UTILS_H
