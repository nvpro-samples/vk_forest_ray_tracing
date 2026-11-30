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

// Compile-only smoke test of the shared root headers: every shaderio_core.h
// access wrapper, heap_resources.h macro, subgroup helper, 64-bit atomic and
// an inline ray query a compute shader uses is exercised once so glslang
// validates the headers.
//   glslangValidator --target-env vulkan1.3 -Ishaders tests/shaders/compat_smoke.comp.glsl
#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_ray_query : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_EXT_shader_atomic_float : require

#include "shaderio_core.h"
#include "heap_resources.h"

struct SmokeRecord
{
  vec4     value;
  uint32_t counter;
  uint32_t pad[3];
};
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer SmokeRecordBuffer
{
  SmokeRecord d[];
};
SHIO_BUFFER_REF_DECLARE(SmokeRecordRef, SmokeRecord, , 16);
SHIO_BUFFER_REF_DECLARE_SIZE(SmokeRecord_size, SmokeRecord, 32);

struct SmokePushData
{
  uint64_t records;  // address of a SmokeRecord array
  uint64_t tlas;
  mat4     transform;
  uint32_t texSlot;
  uint32_t samplerSlot;
  uint32_t imageSlot;
  uint32_t count;
  uint8_t  flagsByte;
};

layout(push_constant, scalar) uniform SmokePushData_
{
  SmokePushData pc;
};

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

void main()
{
  uint idx = gl_GlobalInvocationID.x;
  if(idx >= pc.count)
    return;

  SmokeRecord rec = SHIO_ARRAY_ELEM(SmokeRecordBuffer, pc.records, d, idx);
  uint        u32 = SHIO_ARRAY_ELEM(uint32s_in, pc.records, d, idx);
  SmokeRecord first = SHIO_FIELD(SmokeRecordRef, pc.records, d);

  vec4 p    = pc.transform * rec.value;
  vec3 q    = p.xyz * mat3(pc.transform);
  mat4 inv  = inverse(pc.transform);
  mat3 inv3 = inverse(mat3(inv));
  p += inv * vec4(q, 1.0);
  p.xyz += inv3 * q;
  p.x += mod(p.y, 3.0) + atan(p.z, p.w) + fract(p.x) + mix(p.y, p.z, 0.5) + inversesqrt(abs(p.w) + 1.0);
  p.y += float(bitCount(u32) + findLSB(u32) + findMSB(u32)) + float(bitfieldExtract(u32, 3, 4));
  p.z += uintBitsToFloat(floatBitsToUint(p.z)) + unpackHalf2x16(packHalf2x16(p.xy)).x + unpackUnorm4x8(packUnorm4x8(p)).w;
  p.w += float(any(greaterThan(p.xy, vec2(0.5))) || all(lessThan(p.xyz, vec3(2.0))) || any(not(equal(uvec2(u32), uvec2(1u)))));
  p.x += float(pc.flagsByte & uint8_t(0xFF)) + first.value.x;

  // Subgroup helpers.
  uvec4 ballot = subgroupBallot(p.x > 0.0);
  uint  sum    = subgroupAdd(idx) + subgroupExclusiveAdd(idx) + subgroupBallotBitCount(ballot)
             + subgroupBallotExclusiveBitCount(ballot) + subgroupBallotFindLSB(ballot) + subgroupClusteredAdd(idx, 4)
             + subgroupClusteredOr(idx, 4) + subgroupShuffleXor(idx, 1u) + subgroupBroadcastFirst(idx);
  if(subgroupElect())
    sum += 1u;

  // Heap textures and images.
  vec4 tex = HEAP_TEX_SAMPLE_2D(pc.texSlot, pc.samplerSlot, p.xy);
  tex += HEAP_TEX_SAMPLE_LOD_2D(pc.texSlot, pc.samplerSlot, p.xy, 1.0);
  tex += vec4(HEAP_UTEX_SAMPLE_2D(pc.texSlot, pc.samplerSlot, p.xy));
  ivec2 size = HEAP_UTEX_SIZE_2D(pc.texSlot, pc.samplerSlot) + HEAP_IMG_SIZE_RW(heapStorageImages2D_rgba16f, pc.imageSlot)
               + HEAP_IMG_SIZE_WO(pc.imageSlot);
  tex += HEAP_IMG_LOAD_RW(heapStorageImages2D_rgba16f, pc.imageSlot, ivec2(idx, 0));
  HEAP_IMG_STORE_RW(heapStorageImages2D_rgba16f, pc.imageSlot, ivec2(idx % uint(size.x), 0), tex);
  HEAP_IMG_STORE_WO(pc.imageSlot, ivec2(0, 0), p);
  HEAP_IMG_STORE_WO_3D(pc.imageSlot, ivec3(0, 0, 0), p);

  // Ray query against a TLAS reached by address.
  rayQueryEXT rq;
  rayQueryInitializeEXT(rq, accelerationStructureEXT(pc.tlas), gl_RayFlagsNoneEXT, 0xFF, p.xyz, 0.0, vec3(0, 1, 0), 1000.0);
  rayQueryProceedEXT(rq);
  float hitT = rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT ?
                   rayQueryGetIntersectionTEXT(rq, true) :
                   -1.0;

  // Stores, atomics and byte-offset addressing.
  rec.value   = p + tex + vec4(hitT, float(sum), 0.0, 0.0);
  rec.counter = atomicAdd(SHIO_ARRAY_ELEM(SmokeRecordBuffer, pc.records, d, idx).counter, 1u);
  SHIO_ARRAY_ELEM(SmokeRecordBuffer, pc.records, d, idx) = rec;
  uint64_t elemAddr = SHIO_ADDR_OFFSET(pc.records, idx * SmokeRecord_size);
  SHIO_ARRAY_ELEM(U32Buffer, elemAddr, d, 4) = uint32_t(SHIO_ARRAY_ELEM(U8Buffer, pc.records, d, idx));
  atomicAdd(SHIO_ARRAY_ELEM(F32Buffer, pc.records, d, 0), 1.0);
  atomicMax(SHIO_ARRAY_ELEM(U32Buffer, pc.records, d, 1), idx);
  atomicAdd(SHIO_ARRAY_ELEM(U64Buffer, SHIO_ADDR_OFFSET(pc.records, 8), d, 0), uint64_t(idx));
  atomicCompSwap(SHIO_ARRAY_ELEM(U64Buffer, pc.records, d, 1), 0ul, 1ul);
  uint64_t relative = SHIO_ADDR_BYTE_OFFSET(elemAddr, SmokeRecordBuffer(pc.records));
  SHIO_REF_ELEM(uint64s_inout(pc.records), 2) = relative + SHIO_REF_ADDR_OFFSET(U32Buffer(pc.records), 4);
}
