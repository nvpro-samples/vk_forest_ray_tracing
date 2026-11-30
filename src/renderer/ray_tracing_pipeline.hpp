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

#pragma once

#include <cstdint>

#include <vulkan/vulkan_core.h>

#include "nvvk/resource_allocator.hpp"
#include "nvvk/sbt_generator.hpp"

#include "shader_hit_groups.hpp"

struct Resources;

// RayTracingPipeline — owns the three RT pipelines (minimal / aux buffers /
// beauty-GI) and their shader binding tables.
//
// The RT pipeline is heap-only.  No descriptor set or pipeline layout
// is created here — the pipeline is built with
// VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT and
// VkPipelineLayout = VK_NULL_HANDLE, and the renderer drives it through
// `cmdBindHeaps` + `vkCmdPushDataEXT` (see Renderer::traceRays).
// `sbtRegions(Kind)` returns the SBT region triple needed by
// vkCmdTraceRaysKHR.
//
// SBT layout (each Kind has its own SBT, but they share the same group
// indices):
//   group 0  : raygen (raytrace_<kind>.rgen.glsl)
//   group 1  : miss   (raytrace_<kind>.rmiss.glsl)
//   group 2  : closest hit (forest / scattered / aircraft) — eClosestHit
//   group 3  : closest hit (terrain)                       — eClosestHitTerrain
//   group 4  : closest hit (lights)                        — eClosestHitLights
//
// The instanceShaderBindingTableRecordOffset that registration compute
// passes write into instance descriptors selects which closest-hit group is
// used: 0 = forest/scattered/aircraft, 1 = terrain, 2 = lights. Miss
// shaders use a single record so the offset there is always 0.
class RayTracingPipeline
{
public:
  // The three RT pipelines the app cycles through. eKindCount is the size
  // of the pipelines[] / sbt[] / sbtBuffers[] arrays.
  enum Kind : uint32_t
  {
    eMinimal,                   // Diagnostic raygen — minimum work to validate the pipeline path.
    eAuxBuffers,                // Debug-view raygen (wireframe, IDs, cost / partition heatmaps, LODs).
    eBeautyGlobalIllumination,  // Full beauty + GI raygen, used as the actual render output.
    eKindCount
  };

  // Shader stage slots inside a single RT pipeline. Order matches the group
  // indices baked into the SBT; the per-instance hit-group selection uses
  // these as offsets in the SBT region. The canonical enum is
  // shader_hit_groups::Stage, kept in its own header so per-domain TUs
  // (terrain, lights, ...) can compute their hit-group offset without this
  // class; the aliases below expose it as `RayTracingPipeline::eXxx`.
  using StageIndices                               = shader_hit_groups::Stage;
  static constexpr StageIndices eRaygen            = shader_hit_groups::eRaygen;
  static constexpr StageIndices eMiss              = shader_hit_groups::eMiss;
  static constexpr StageIndices eClosestHit        = shader_hit_groups::eClosestHit;
  static constexpr StageIndices eClosestHitTerrain = shader_hit_groups::eClosestHitTerrain;
  static constexpr StageIndices eClosestHitLights  = shader_hit_groups::eClosestHitLights;
  static constexpr StageIndices eShaderGroupCount  = shader_hit_groups::eShaderGroupCount;

  // Initializes the three SBT generators.  Safe to call again after deinit().
  void initSbtGenerators(VkDevice device, const VkPhysicalDeviceRayTracingPipelinePropertiesKHR& rtProps);

  // Compile a single RT pipeline (and repopulate its SBT).  Returns true on
  // success.  dlssOffAccumulation drives the OUTPUT_IMAGE_TYPE macro (rgba32f
  // for accumulation, rgba16f otherwise).
  bool recompile(Kind kind, Resources& res, bool dlssOffAccumulation);

  // Recompile all three RT pipelines.  Returns true only if every pipeline
  // compiled.
  bool recompileAll(Resources& res, bool dlssOffAccumulation);

  // Destroys the pipelines and SBT buffers.  Also deinits the SBT
  // generators — pair with initSbtGenerators().
  void deinit(Resources& res);

  [[nodiscard]] VkPipeline                        pipeline(Kind kind) const { return pipelines[kind]; }
  [[nodiscard]] nvvk::SBTGenerator::Regions       sbtRegions(Kind kind) const { return sbt[kind].getSBTRegions(); }

  VkPipeline         pipelines[eKindCount]  = {};
  nvvk::SBTGenerator sbt[eKindCount]        = {};
  nvvk::Buffer       sbtBuffers[eKindCount] = {};  // records of sbt[], one per Kind

  // Set once the render loop has reported a missing pipeline, so it logs once
  // and the UI shows its shader-error notice. Pipeline-creation or SBT failures
  // here, a first-time Compositing failure and a fully successful recompileAll()
  // clear it so the next missing pipeline is reported; the terrain and
  // compositing checks share it.
  bool invalidShaderNotified{false};
};
