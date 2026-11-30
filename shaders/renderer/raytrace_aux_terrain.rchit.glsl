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
// Payload:    HitPayload + FOREST_AUX_SHADER (see payload.h).
// SBT routing: hit-group 1 (eClosestHitTerrain) of the eAuxBuffers SBT.
//             Selected via instanceContributionToHitGroupIndex set in
//             src/terrain/terrain_vk.cpp.
//
// Debug counterpart of raytrace_beauty_gi_terrain.rchit (no foliage-stamp
// promotion): writes the cluster ID color into payload.color and, in
// MODE_PARTITION_HEATMAP, the zone instance count into materialIndex; the other
// modes are shaded by shadePrimaryAuxData() in the rgen.

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_ray_tracing_position_fetch : enable
// gl_ClusterIDNV_ via SPV intrinsic — see raytrace_beauty_gi.rchit.glsl for
// the pipeline-flag requirement.
#extension GL_EXT_spirv_intrinsics : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable

#define FOREST_AUX_SHADER
#include "renderer/raytrace_common.h"

spirv_decorate(extensions = ["SPV_NV_cluster_acceleration_structure"], capabilities = [5437], 11, 5436) in int32_t gl_ClusterIDNV_;

// clang-format off

layout(location = 0) rayPayloadInEXT HitPayload payload;
hitAttributeEXT vec2 attribs;
// clang-format on

#include "terrain/raytrace_terrain_utils.h"

void main()
{
  // Barycentric coordinate on the triangle
  const vec3 barycentrics = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

  uint32_t instanceID = gl_InstanceID & 0x00FFFFFF;
  Scene    scene      = SHIO_FIELD(SceneBuffer, pc.scene, s);

  uint32_t geometryID = gl_InstanceCustomIndexEXT;

  // Retrieve the Instance buffer information
  InstanceMetadata iInfo = SHIO_ARRAY_ELEM(InstanceMetadataBuffer, scene.instances, i, geometryID);

  int32_t meshId = int32_t(iInfo.geometryIndex);

  HitState hit = getHitState(meshId, barycentrics, instanceID, false);

  // get cluster ID
  uint32_t clusterID = gl_ClusterIDNV_;

  if(FRAME_INFO.modeFlags == MODE_PARTITION_HEATMAP)
  {
    hit.materialIndex = partitionHeatmapInstanceCount(scene, hit.pos);
  }

  hit.instanceId = instanceID;

  hit.surfaceFlags = uint16_t(HIT_FLAG_TERRAIN);
  hit.ao           = float16_t(min(min(barycentrics.x, barycentrics.y), barycentrics.z));
  payload.hitState = hit;
  payload.color    = uintToColor(clusterID);
}
