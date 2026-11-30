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

// shaders/ root utility header.
//
// Lives at shaders/ root (not in a module subfolder) because the helpers it
// holds are cross-cutting one-offs with no obvious single owner.
//
// Include semantics: the build adds `-I${shaders}` to both glslang and the
// runtime nvvkglsl/shaderc compilers, so any module shader (or host C++ unit)
// can pull this in by bare name:
//     #include "misc_utils.h"
// Subfolder-prefixed includes are reserved for module headers.
//
// Contents:
//   - wangHash: a small integer hash. Wrapped in INLINE / not gated by
//     __cplusplus on purpose so the host can call it too -
//     render_shaderio.h::sampleDeltaWangHash uses it, which is the only reason this
//     header has to be C++-friendly at all.
//   - HsbToRgb: HSV -> RGB conversion (GLSL only).
//   - rotationMatrix3x4 / multiplyAs4x4: mat3x4 helpers used by the bone
//     animation; the column-major / row-major dance lives in the matrix
//     constructor (GLSL only).
//   - computeBasis: orthonormal tangent frame from a normal (GLSL only).
//   - dotProductFma / matrixMultiplyFma: bit-exact transforms shared by the
//     shaders that must agree on a transformed position (GLSL only).
//   - M_PI (unless an earlier header defined it), luminance709 / luminance601:
//     the two luminance conventions every shader shares (GLSL only; C++ uses glm).
//   - suppressFireflies: the Rec. 601 luminance clamp shared by the beauty
//     rgen and the fog apply pass (GLSL only).

#ifndef MISC_UTILS_H
#define MISC_UTILS_H

#ifndef INLINE
#define INLINE
#endif

INLINE uint32_t wangHash(uint32_t seed)
{
  seed = (seed ^ 61) ^ (seed >> 16);
  seed *= 9;
  seed = seed ^ (seed >> 4);
  seed *= 0x27d4eb2d;
  seed = seed ^ (seed >> 15);
  return seed;
}

#ifndef __cplusplus

// multiplyAs4x4 below uses [[unroll]]; enabled here so the header is
// self-sufficient for shaders that do not include render_shaderio.h.
#extension GL_EXT_control_flow_attributes : enable

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

// Luminance of a linear RGB color. Rec. 709 is the right weighting for
// anything derived from the rendered image; Rec. 601 stays only where a tone
// curve was tuned against it.
float luminance709(vec3 c)
{
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

float luminance601(vec3 c)
{
  return dot(c, vec3(0.299, 0.587, 0.114));
}

// Firefly suppression: scales `contribution` down so its (Rec. 601) luminance
// does not exceed `maxLuminance`, preserving hue.
vec3 suppressFireflies(vec3 contribution, float maxLuminance)
{
  float lum = luminance601(contribution);
  return lum > maxLuminance ? contribution * (maxLuminance / lum) : contribution;
}

vec3 HsbToRgb(vec3 hsbColor)
{
  vec3 rgb = clamp(abs(mod((hsbColor.x * 6.0) + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
  rgb      = (rgb * rgb * (3.0 - (2.0 * rgb)));
  return (hsbColor.z * mix(vec3(1.0), rgb, hsbColor.y));
}

mat3x4 rotationMatrix3x4(vec3 axis, float angle)
{
  axis    = normalize(axis);
  float c = cos(angle);
  float s = sin(angle);
  float t = 1.0 - c;

  float x = axis.x;
  float y = axis.y;
  float z = axis.z;

  return mat3x4(t * x * x + c, t * x * y + s * z, t * x * z - s * y, 0.f, t * x * y - s * z, t * y * y + c,
                t * y * z + s * x, 0.f, t * x * z + s * y, t * y * z - s * x, t * z * z + c, 0.f);
}

mat3x4 multiplyAs4x4(mat3x4 A, mat3x4 B)
{
  mat3x4 result;
  [[unroll]]
  for(int32_t i = 0; i < 3; ++i)
  {
    for(int32_t j = 0; j < 4; ++j)
    {
      result[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] + A[i][3] * ((j == 3) ? 1.f : 0.f);
    }
  }

  return result;
}

// Orthonormal basis from a normal and a (not necessarily orthogonal) tangent.
void computeBasis(const vec3 normal, inout vec3 tangent, out vec3 bitangent)
{
  bitangent = normalize(cross(normal, tangent));
  tangent   = normalize(cross(bitangent, normal));
}

// FMA-based dot product / matrix multiply: bit-exact across the shaders that
// must agree on a transformed position (e.g. plant instance transforms).
float dotProductFma(vec4 a, vec4 b)
{
  return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, 0.0))));
}

vec4 matrixMultiplyFma(mat4 m, vec4 v)
{
  m = transpose(m);
  return vec4(dotProductFma(m[0], v), dotProductFma(m[1], v), dotProductFma(m[2], v), dotProductFma(m[3], v));
}

vec3 matrixMultiplyFma(mat4x3 m, vec4 v)
{
  mat3x4 mt = transpose(m);
  return vec3(dotProductFma(mt[0], v), dotProductFma(mt[1], v), dotProductFma(mt[2], v));
}

vec3 matrixMultiplyFma(mat3x4 m, vec4 v)
{
  // mat3x4 stores 3 vec4 columns; vec4 * mat3x4 is a vec3 whose components
  // are dot(v, column_i).
  return vec3(dotProductFma(v, m[0]), dotProductFma(v, m[1]), dotProductFma(v, m[2]));
}

#endif  // !__cplusplus

#endif  // MISC_UTILS_H
