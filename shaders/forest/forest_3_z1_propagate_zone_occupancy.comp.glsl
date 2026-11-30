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

// forest_3_z1: propagate zone occupancy
// =====================================
//
// Side-pass after forest_3_register_plants. Walks the zone quadtree
// bottom-up: each invocation reads the four child zone counters and
// stores the sum into the parent zone counter. The mip level is passed
// in shaderIO.passId, so the host dispatches this shader once per level
// from leaves to root.
//
// Dispatch shape: 1D, workgroupSize = 96, one thread per zone at the
// current level. Threads outside getZoneCountAtLevel(passId) early-out.
//
// Reads:  scene.instanceZoneCounters at child zones.
// Writes: scene.instanceZoneCounters at the parent zones for this level.
// Consumed by: forest_3_z2_allocate_partitions (which uses the
// propagated counters to decide which zones own a PTLAS partition).

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable

#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"

void main()
{
  uint32_t zoneIndex = gl_GlobalInvocationID.x;
  if(zoneIndex >= getZoneCountAtLevel(shaderIO.passId))
  {
    return;
  }

  zoneIndex += getZoneOffsetAtLevel(shaderIO.passId);

  uvec4 children = getChildZoneIndices(zoneIndex);

  uint32_t instanceCount = 0;
  [[unroll]]
  for(uint32_t i = 0; i < 4; i++)
  {
    instanceCount +=
        SHIO_ARRAY_ELEM(U32Buffer, SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).instanceZoneCounters, d, children[i]);
  }
  SHIO_ARRAY_ELEM(U32Buffer, SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).instanceZoneCounters, d, zoneIndex) = instanceCount;
}
