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

// Smoke-test closest hit: touches every hit built-in the app's hit shaders
// read and reports hitT + tMin so the raygen sees t = 1.001 for the unit
// triangle at z = 1. SMOKE_CLUSTER_ID=0 drops the cluster-ID intrinsic on
// devices without VK_NV_cluster_acceleration_structure.
#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable

#include "compat_smoke_payload.h"

#ifndef SMOKE_CLUSTER_ID
#define SMOKE_CLUSTER_ID 1
#endif

#if SMOKE_CLUSTER_ID
// Same SPIR-V intrinsic the app's hit shaders use for gl_ClusterIDNV.
#extension GL_EXT_spirv_intrinsics : require
spirv_decorate(extensions = ["SPV_NV_cluster_acceleration_structure"], capabilities = [5437], 11, 5436) in int32_t gl_ClusterIDNV_;
#endif

layout(location = 0) rayPayloadInEXT SmokePayload payload;
hitAttributeEXT vec2 attribs;

void main()
{
  vec3   bary          = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);
  mat4x3 objectToWorld = gl_ObjectToWorldEXT;
  vec3   worldPos      = objectToWorld * vec4(bary, 1.0);
  payload.color = worldPos + float(gl_InstanceCustomIndexEXT + gl_PrimitiveID + gl_GeometryIndexEXT + gl_InstanceID);
  payload.hitT  = gl_HitTEXT + gl_RayTminEXT;
#if SMOKE_CLUSTER_ID
  payload.clusterId = uint(gl_ClusterIDNV_);
#else
  payload.clusterId = SMOKE_CLUSTER_ID_NONE;
#endif
  if(gl_HitKindEXT == gl_HitKindFrontFacingTriangleEXT)
    payload.color += gl_WorldRayDirectionEXT + gl_WorldRayOriginEXT;
}
