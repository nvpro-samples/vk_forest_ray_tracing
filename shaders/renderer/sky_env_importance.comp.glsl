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

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#include "nvvkhl/shaders/dh_sky.h"
#include "renderer/sky_env_map.h"
#include "heap_resources.h"

// Builds the sky importance table (equal-solid-angle sum tree + two hemisphere
// alias tables, see sky_env_map.h) from the baked environment map, in one
// workgroup, and writes the SKY_PROBE_* radiance probes. Dispatched by
// src/renderer/sky_env_map.cpp after the bake.

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

// Coherent: lane 0 reads back leaves that other lanes of the workgroup wrote.
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer ImportanceDataBuf
{
  float value[];
};

layout(push_constant, scalar) uniform PushData_
{
  SkyEnvMapPush sky;
}
pc;

shared float tree[SKY_IMPORTANCE_TREE_SIZE];

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer SkyParamBuf
{
  PhysicalSkyParameters skyInfo;
};

// rtSampleSkyEnv (raytrace_common.h) for this pass: the baked map, or the
// analytic sky inside the sun's glow cone.
vec3 sampleSkyEnvProbe(PhysicalSkyParameters skyInfo, vec3 direction)
{
  if(dot(direction, skyInfo.sunDirection) > skyEnvGlowCosine(skyInfo.sunDiskScale))
    return evalPhysicalSky(skyInfo, direction);
  return HEAP_TEX_SAMPLE_LOD_2D(pc.sky.envMapTexSlot, pc.sky.envMapSamplerSlot, directionToLatLong(direction), 0.0f).rgb;
}

void writeSkyProbes()
{
  ImportanceDataBuf     dst     = ImportanceDataBuf(pc.sky.importanceTreeAddress);
  PhysicalSkyParameters skyInfo = SHIO_FIELD(SkyParamBuf, pc.sky.skyParamAddress, skyInfo);

  vec3 ambient = vec3(0.0f);
  for(uint i = 0u; i < 3u; ++i)
    ambient += sampleSkyEnvProbe(skyInfo, skyAmbientProbeDirection(i));
  ambient *= (1.0f / 3.0f);

  vec3 probes[3] = vec3[3](sampleSkyEnvProbe(skyInfo, vec3(0.0f, 1.0f, 0.0f)), ambient,
                           sampleSkyEnvProbe(skyInfo, normalize(skyInfo.sunDirection)));
  for(uint p = 0u; p < 3u; ++p)
    for(uint c = 0u; c < 3u; ++c)
      dst.value[SKY_PROBE_OFFSET + p * 3u + c] = probes[p][c];
}

// Build a Vose alias table for one 1024-cell hemisphere. The sum tree has
// already been copied to device memory, so its shared array can be reused as
// three compact scratch ranges: scaled probabilities, small cells, and large
// cells. List indices are exact float integers to avoid increasing shared
// memory beyond the tree's existing 16 KiB footprint.
void buildHemisphereAlias(uint firstCell, float totalWeight)
{
  ImportanceDataBuf dst           = ImportanceDataBuf(pc.sky.importanceTreeAddress);
  const uint        cellCount     = uint(SKY_IMPORTANCE_HEMISPHERE_CELL_COUNT);
  const uint        leafBase      = uint(SKY_IMPORTANCE_LEAF_COUNT - 1);
  const uint        smallBase     = cellCount;
  const uint        largeBase     = cellCount * 2u;
  const uint        thresholdBase = uint(SKY_IMPORTANCE_ALIAS_THRESHOLD_OFFSET);
  const uint        aliasBase     = uint(SKY_IMPORTANCE_ALIAS_INDEX_OFFSET);

  if(!(totalWeight > 0.0f) || isnan(totalWeight) || isinf(totalWeight))
  {
    for(uint i = 0u; i < cellCount; ++i)
    {
      uint cell                       = firstCell + i;
      dst.value[thresholdBase + cell] = 1.0f;
      dst.value[aliasBase + cell]     = float(cell);
    }
    return;
  }

  float scale = float(cellCount) / totalWeight;
  for(uint i = 0u; i < cellCount; ++i)
    tree[i] = max(dst.value[leafBase + firstCell + i], 0.0f) * scale;

  uint smallCount = 0u;
  uint largeCount = 0u;
  for(uint i = 0u; i < cellCount; ++i)
  {
    if(tree[i] < 1.0f)
    {
      tree[smallBase + smallCount] = float(i);
      ++smallCount;
    }
    else
    {
      tree[largeBase + largeCount] = float(i);
      ++largeCount;
    }
  }

  while(smallCount > 0u && largeCount > 0u)
  {
    --smallCount;
    --largeCount;
    uint small = uint(tree[smallBase + smallCount]);
    uint large = uint(tree[largeBase + largeCount]);
    uint cell  = firstCell + small;

    float threshold                 = clamp(tree[small], 0.0f, 1.0f);
    dst.value[thresholdBase + cell] = threshold;
    dst.value[aliasBase + cell]     = float(firstCell + large);

    float residual = tree[large] - (1.0f - threshold);
    tree[large]    = residual;
    if(residual < 1.0f)
    {
      tree[smallBase + smallCount] = float(large);
      ++smallCount;
    }
    else
    {
      tree[largeBase + largeCount] = float(large);
      ++largeCount;
    }
  }

  while(largeCount > 0u)
  {
    --largeCount;
    uint localCell                  = uint(tree[largeBase + largeCount]);
    uint cell                       = firstCell + localCell;
    dst.value[thresholdBase + cell] = 1.0f;
    dst.value[aliasBase + cell]     = float(cell);
  }
  while(smallCount > 0u)
  {
    --smallCount;
    uint localCell                  = uint(tree[smallBase + smallCount]);
    uint cell                       = firstCell + localCell;
    dst.value[thresholdBase + cell] = 1.0f;
    dst.value[aliasBase + cell]     = float(cell);
  }
}

void main()
{
  uint lane = gl_LocalInvocationID.x;

  for(uint leaf = lane; leaf < SKY_IMPORTANCE_LEAF_COUNT; leaf += gl_WorkGroupSize.x)
  {
    // Cell center: xi = 0.5 in both directions.
    vec3  c = HEAP_TEX_SAMPLE_LOD_2D(pc.sky.envMapTexSlot, pc.sky.envMapSamplerSlot,
                                     directionToLatLong(skyImportanceCellDirection(leaf, vec2(0.5f))), 0.0f)
                  .rgb;
    float w = luminance709(max(c, vec3(0.0f)));
    w       = (isnan(w) || isinf(w)) ? 1e-8f : max(w, 1e-8f);
    tree[SKY_IMPORTANCE_LEAF_COUNT - 1u + leaf] = w;
  }
  barrier();

  for(uint levelWidth = SKY_IMPORTANCE_LEAF_COUNT >> 1u; levelWidth > 0u; levelWidth >>= 1u)
  {
    uint first = levelWidth - 1u;
    for(uint i = lane; i < levelWidth; i += gl_WorkGroupSize.x)
    {
      uint node  = first + i;
      tree[node] = tree[node * 2u + 1u] + tree[node * 2u + 2u];
    }
    barrier();
  }

  ImportanceDataBuf dst = ImportanceDataBuf(pc.sky.importanceTreeAddress);
  for(uint i = lane; i < SKY_IMPORTANCE_TREE_SIZE; i += gl_WorkGroupSize.x)
    dst.value[i] = tree[i];

  // Make every tree/leaf write visible before lane zero reuses the shared
  // array and reads the leaves back to construct the two alias tables.
  memoryBarrierBuffer();
  barrier();
  if(lane == 0u)
  {
    float lowerTotal = tree[1];
    float upperTotal = tree[2];
    buildHemisphereAlias(0u, lowerTotal);
    buildHemisphereAlias(uint(SKY_IMPORTANCE_HEMISPHERE_CELL_COUNT), upperTotal);
  }
  else if(lane == 1u)
  {
    writeSkyProbes();
  }
}
