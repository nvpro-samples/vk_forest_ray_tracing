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
// SBT routing: all three hit groups of the eMinimal SBT (eClosestHit,
//             eClosestHitTerrain, eClosestHitLights): the pass only reports
//             barycentrics, so generic geometry, terrain and light spheres
//             share this one shader (see getShaderFile in
//             src/renderer/ray_tracing_pipeline.cpp).

#version 460
#extension GL_GOOGLE_include_directive : enable

#include "renderer/raytrace_common.h"

hitAttributeEXT vec2 attribs;

// clang-format off
layout(location = 0) rayPayloadInEXT MinimalHitPayload payload;


void main()
{
  payload.barycentrics = attribs;
}
