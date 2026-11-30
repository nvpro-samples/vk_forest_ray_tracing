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

// Smoke-test raygen: one ray per launch along +z through a TLAS reached by
// address, result (color, hitT) stored through a buffer address and a heap
// image slot. Paired with compat_smoke.rchit.glsl / compat_smoke.rmiss.glsl;
// vk_backend_test.cpp compiles the three at runtime.
#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : enable

#include "shaderio_core.h"
#include "heap_resources.h"
#include "compat_smoke_payload.h"

layout(push_constant, scalar) uniform SmokeRtPushData_
{
  SmokeRtPushData pc;
};

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer Vec4Buffer
{
  vec4 d[];
};

layout(location = 0) rayPayloadEXT SmokePayload payload;

void main()
{
  uvec3 launchId   = gl_LaunchIDEXT;
  uvec3 launchSize = gl_LaunchSizeEXT;

  vec3 origin    = vec3(launchId.xy, 0.0) / vec3(launchSize.xy, 1.0);
  vec3 direction = vec3(0.0, 0.0, 1.0);

  payload.color     = vec3(0.0);
  payload.hitT      = -1.0;
  payload.clusterId = SMOKE_CLUSTER_ID_NONE;
  traceRayEXT(accelerationStructureEXT(pc.tlas), gl_RayFlagsOpaqueEXT, 0xFF, 0, 0, 0, origin, 0.001, direction, 1e30, 0);

  uint idx                          = launchId.y * pc.width + launchId.x;
  Vec4Buffer(pc.outAddress).d[idx] = vec4(payload.color, payload.hitT);
  HEAP_IMG_STORE_WO(pc.imageSlot, ivec2(launchId.xy), vec4(payload.color, float(payload.clusterId)));
}
