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

// RT pass:    auxiliary debug visualization (RayTracingPipeline::eAuxBuffers).
// Payload:    HitPayload + FOREST_AUX_SHADER (color/primary/primaryHitId,
//             see payload.h).
// SBT routing: hit-group 0 (eClosestHit) of the eAuxBuffers SBT, bound for
//             generic geometry (forest/scattered/aircraft). Terrain and
//             light variants live in raytrace_aux_terrain.rchit.glsl /
//             raytrace_aux_lights.rchit.glsl.
//
// Specializes the generic hit logic for FrameInfo.modeFlags-driven
// visualizations (MODE_GEOMETRY_ID, MODE_PARTITION_HEATMAP, MODE_WIREFRAME,
// LOD coloring, etc.).

#version 460
#extension GL_GOOGLE_include_directive : enable

// gl_ClusterIDNV_ via SPV intrinsic — see raytrace_beauty_gi.rchit.glsl for
// the pipeline-flag requirement.
#extension GL_EXT_spirv_intrinsics : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
spirv_decorate(extensions = ["SPV_NV_cluster_acceleration_structure"], capabilities = [5437], 11, 5436) in int32_t gl_ClusterIDNV_;

#define FOREST_AUX_SHADER
#include "renderer/raytrace_common.h"

// clang-format off

layout(location = 0) rayPayloadInEXT HitPayload payload;
hitAttributeEXT vec2 attribs;
// clang-format on


#define FOREST_CLOSEST_HIT
#include "forest/raytrace_forest_utils.h"


void main()
{

  // Barycentric coordinate on the triangle
  const vec3 barycentrics = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

  uint32_t instanceID = gl_InstanceID & 0x00FFFFFF;

  Scene scene = SHIO_FIELD(SceneBuffer, pc.scene, s);

  // Retrieve the Instance buffer information
  InstanceMetadata iInfo = getHitMetadata();

  int32_t meshId = int32_t(iInfo.geometryIndex);

  HitState hit = getHitState(meshId, barycentrics, instanceID, false);

  hit.surfaceFlags = uint16_t(0);
  hit.instanceId   = instanceID;
  if(hit.materialIndex == ~0u)
  {
    hit.materialIndex = iInfo.materialIndex;
  }

  // The material index is not needed in the ID / heatmap modes, so it carries
  // the geometry ID (MODE_GEOMETRY_ID) or the zone instance count
  // (MODE_PARTITION_HEATMAP) to the rgen instead.
  if(FRAME_INFO.modeFlags == MODE_GEOMETRY_ID)
  {
    hit.materialIndex = gl_InstanceCustomIndexEXT;
  }
  else if(FRAME_INFO.modeFlags == MODE_PARTITION_HEATMAP)
  {
    hit.materialIndex = partitionHeatmapInstanceCount(scene, hit.pos);
  }
  hit.ao           = float16_t(min(min(barycentrics.x, barycentrics.y), barycentrics.z));
  payload.hitState = hit;
  payload.color    = uintToColor(gl_PrimitiveID);
}
