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

// RT pass:    minimal (RayTracingPipeline::eMinimal).
// Payload:    MinimalHitPayload (see payload.h).
// SBT routing: missIndex = 0 of the eMinimal SBT, paired with
//             raytrace_minimal.rgen.glsl. On miss, write barycentrics = (0,0),
//             which the rgen shows as vertex 0's red.

#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : enable

#include "renderer/render_shaderio.h"
#include "renderer/payload.h"


layout(location = 0) rayPayloadInEXT MinimalHitPayload payload;


void main()
{
  payload.barycentrics = vec2(0.f);
}
