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

// Push data and payload shared by the compat_smoke RT stages. GLSL only;
// vk_backend_test.cpp mirrors SmokeRtPushData by hand.
#ifndef COMPAT_SMOKE_PAYLOAD_H
#define COMPAT_SMOKE_PAYLOAD_H

#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_scalar_block_layout : require

struct SmokeRtPushData
{
  uint64_t tlas;        // acceleration structure device address
  uint64_t outAddress;  // device address of a vec4 array
  uint32_t width;
  uint32_t imageSlot;
};

struct SmokePayload
{
  vec3  color;
  float hitT;
  uint  clusterId;
};

// gl_ClusterIDNoneNV from VK_NV_cluster_acceleration_structure.
#define SMOKE_CLUSTER_ID_NONE 0xFFFFFFFFu

#endif  // COMPAT_SMOKE_PAYLOAD_H
