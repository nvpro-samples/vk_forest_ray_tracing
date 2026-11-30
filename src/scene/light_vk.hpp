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

#include <string>
#include <vulkan/vulkan_core.h>
#include "resources.hpp"
#include "scene_vk.hpp"
#include "light_generator.hpp"

// Number of light slots LightsVk reserves in the (P)TLAS and the per-instance
// metadata table.  The static light generator caps its output at this count
// and the renderer sizes `LightsVk::InitInfo::maxLightCount` from it. The 30 m
// spacing keeps the static set below the cap on terrains up to roughly
// 100 km^2; beyond that the dynamic tail loses its sphere instances, because
// writeInstances clamps to maxLightCount rather than write past the slots.
constexpr uint32_t kMaxStaticLights = 100000;

// Visual / animation layer for the unified light system.
//
// `LightsVk` owns the resources that turn the abstract lights stored in
// `SceneVk::lights` into something the ray tracer and the compute pipelines
// can see:
//   - one shared sphere BLAS that gets instanced once per light into the
//     PTLAS / TLAS so the user can hit-test torches, magic stones and
//     fireflies (also the source of self-emission for those "lit ball"
//     visuals);
//   - the `light_geometry_write_instances.comp.glsl` compute pass that
//     emits TLAS / PTLAS instance descriptors once per frame from
//     `SceneVk::lightRenderBuffer` (which already merges static lights from
//     the light_generator with the dynamic tail (spells, flashlight,
//     searchlights) fed by the renderer);
//   - the `lights_update.comp.glsl` compute pass that animates light
//     positions in place in `SceneVk::lightRenderBuffer` (fireflies wander,
//     torches bob), reading per-light state from `lightMetadataBuffer`.
//
// Update cadence: every frame (`writeInstances` is called from the render
// loop).  The pipelines are built once at init (R does not reload them).  The sphere
// BLAS is created once during `init` and never refit.
class LightsVk
{
public:
  struct InitInfo
  {
    uint32_t    baseInstanceIndex   = 0;
    uint32_t    uniqueInstanceStart = 0;                 // first slot in `perInstanceIndexMetadata` reserved for lights
    uint32_t    maxLightCount       = kMaxStaticLights;  // hard cap; writeInstances clamps to it
    float       sphereRadius        = 0.5f;              // shared ball radius; sphereSize (a diameter) scales it
    // The terrain heightmap is reached through the descriptor heap:
    // writeInstances queries res.terrainVk's heap slots at dispatch time.
  };

  void init(Resources& res, const InitInfo& info, SceneVk& scene);

  void deinit(Resources& res);

  struct InstanceUpdateInfo
  {
    float     currentTime;   // animation clock in milliseconds (shader converts), drives every periodic animation
    float     previousTime;  // the same clock at the previous frame, for the light motion vectors
    uint64_t  instanceWriteCountAddress;  // atomic counter shared with forest / terrain / aircraft writers
    uint64_t  instanceWrites;
    SceneVk*  scene;                             // unified light system lives in `scene->lights`
    const terraingen::Terrain* terrain;          // extent and height scale for the shader's heightmap lookup
    bool                       geometryEnabled;  // when false: active lights write removals (no visible spheres)
    bool                       lightsEnabled;    // when false: light count 0 (last frame's instances are removed)

    bool  torchBobbingEnabled   = false;
    float torchBobbingAmplitude = 0.15f;
    float torchBobbingSpeed     = 2.0f;

    uint64_t tlasInstanceDescriptors = 0;
    bool     useRegularTlas          = false;
  };

  // Dispatches `lights_update.comp.glsl` (when there are lights) and then
  // `light_geometry_write_instances.comp.glsl`.  The update pass rewrites
  // light positions in `SceneVk::lightRenderBuffer`; everything else in the
  // light buffers is owned by `SceneVk::uploadLightRenderData`.
  void writeInstances(VkCommandBuffer cmd, Resources& res, const InstanceUpdateInfo& info);

  void setHitGroupIndex(uint32_t index) { m_hitGroupIndex = index; }

  inline uint32_t getMaxLightCount() const { return m_info.maxLightCount; }
  inline uint32_t getMaterialIndex() const { return m_materialIndex; }

private:
  InitInfo m_info;
  uint32_t m_baseInstanceIndex   = 0;
  uint32_t m_hitGroupIndex       = 0;
  uint32_t m_uniqueInstanceIndex = 0;
  uint32_t m_geometryIndex       = 0;
  uint32_t m_materialIndex       = 0;

  nvvk::Buffer m_sphereVertexBuffer;
  nvvk::Buffer m_sphereIndexBuffer;

  // Single BLAS reused for every light: instanced N times into the
  // (P)TLAS by the write_instances compute shader (`.address` is the
  // device address the shader references).
  nvvk::AccelerationStructure m_sphereBlas;

  nvvk::Buffer m_shaderIOBuffer;

  struct Pipelines
  {
    VkPipeline computeWriteInstances = nullptr;
    VkPipeline computeLightUpdate    = nullptr;
  };

  Pipelines m_pipelines;
  // Both light compute pipelines run heap-only — no descriptor set, no
  // pipeline layout. Bindings travel via vkCmdPushDataEXT (LightsPush in
  // shaders/scene/light_shaderio.h) and the terrain
  // heightmap is reached through a heap slot owned by TerrainVk.

  [[nodiscard]] bool initPipelines(Resources& res);
  bool               deinitPipelines(Resources& res);

  void initSphereGeometry(Resources& res, SceneVk& scene);

  // Light count of the previous frame.  The write-instances dispatch covers
  // max(current, previous) so lights removed this frame get their stale
  // (P)TLAS instances overwritten.
  uint32_t m_previousLightCount = 0;
};
