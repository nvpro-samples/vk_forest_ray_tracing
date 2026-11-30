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

#include <algorithm>
#include <cmath>
#include "wind_vk.hpp"
#include "shaders/scene/wind_shaderio.h"
#include "scene_vk.hpp"
#include "resource_heap_manager.hpp"  // cmdBindHeaps for the heap-style dispatch.
#include <glm/gtc/constants.hpp>
#include <imgui.h>

// Wind compute shader path, shared by initPipelines and recompilePipeline.
static constexpr const char* kWindUpdateShaderPath = "shaders/scene/wind_update.comp.glsl";

// Allocates every persistent buffer (velocity, dust, water disturbance,
// plant deflection, LOD magnitude, terrain heights, emitter table, spell
// trajectory) and compiles the wind compute pipeline.  The buffers exist even
// when the pipeline fails (false), so the scene can hold their addresses and a
// hot reload can bring the simulation up.
bool WindVk::init(Resources& res, const InitInfo& info)
{
  m_resolution = info.resolution;
  m_windGridSize = info.windGridSize.x > 0 ? info.windGridSize : glm::vec2(info.terrain->size);

  m_shaderIO.params.frameIndex = 0;
  m_shaderIO.params.resolution = info.resolution;
  m_shaderIO.params.windGridSize = m_windGridSize;

  for(auto& emitter : m_emitters)
  {
    emitter = {};
  }

  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);

    VkDeviceSize bufferSize = sizeof(float) * info.resolution.x * info.resolution.y;

    // vec4 per cell: (vx, vy, vz, unused).  `vy` comes from the downward
    // emitters (aircraft, fan, walking wake); on sloped ground the wind
    // shader turns it into downhill flow, elsewhere it decays.
    NVVK_CHECK(res.allocator->createBuffer(m_velocityBuffer, 4 * bufferSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                               | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
    NVVK_DBG_NAME(m_velocityBuffer.buffer);
    res.memoryTracker.addResource("Wind - air velocities", {MemoryTracker::eDeviceBuffer, 4 * bufferSize});

    NVVK_CHECK(res.allocator->createBuffer(m_windLodMagnitudeBuffer, bufferSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    NVVK_DBG_NAME(m_windLodMagnitudeBuffer.buffer);
    res.memoryTracker.addResource("Wind - LOD magnitude", {MemoryTracker::eDeviceBuffer, bufferSize});

    NVVK_CHECK(res.allocator->createBuffer(m_dustDensityBuffer, bufferSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                               | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
    NVVK_DBG_NAME(m_dustDensityBuffer.buffer);
    res.memoryTracker.addResource("Wind - dust density", {MemoryTracker::eDeviceBuffer, bufferSize});

    // How stirred the water is, one float per cell, integrated exactly like the
    // dust above rather than read off the instantaneous divergence of the air.
    // The divergence is a statement about right now and has no memory: a wake
    // would vanish the moment a craft moved off it, and a blast would be a
    // single frame of foam. Water keeps moving after the thing that moved it has
    // gone, and that is a property of the field, not of the shading.
    NVVK_CHECK(res.allocator->createBuffer(m_waterDisturbanceBuffer, bufferSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                               | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
    NVVK_DBG_NAME(m_waterDisturbanceBuffer.buffer);
    res.memoryTracker.addResource("Wind - water disturbance", {MemoryTracker::eDeviceBuffer, bufferSize});

    // The velocity pass reads neighboring cells, which other groups of the
    // same dispatch write; it reads them from these copies instead.
    NVVK_CHECK(res.allocator->createBuffer(m_velocityPreviousBuffer, 4 * bufferSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    NVVK_DBG_NAME(m_velocityPreviousBuffer.buffer);
    NVVK_CHECK(res.allocator->createBuffer(m_dustDensityPreviousBuffer, bufferSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    NVVK_DBG_NAME(m_dustDensityPreviousBuffer.buffer);
    NVVK_CHECK(res.allocator->createBuffer(m_waterDisturbancePreviousBuffer, bufferSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    NVVK_DBG_NAME(m_waterDisturbancePreviousBuffer.buffer);
    res.memoryTracker.addResource("Wind - previous grids", {MemoryTracker::eDeviceBuffer, 6 * bufferSize});

    // vec4 per cell: (deflection.xz, velocity.xz).  Adds inertia so
    // plants do not snap to the new wind direction the instant the
    // velocity field changes — they overshoot and oscillate back.
    NVVK_CHECK(res.allocator->createBuffer(m_plantDeflectionBuffer, 4 * bufferSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    NVVK_DBG_NAME(m_plantDeflectionBuffer.buffer);
    res.memoryTracker.addResource("Wind - plant deflection", {MemoryTracker::eDeviceBuffer, 4 * bufferSize});

    VkDeviceSize emitterBufferSize = sizeof(wind_shaderio::WindEmitter) * wind_shaderio::MAX_WIND_EMITTERS;
    NVVK_CHECK(res.allocator->createBuffer(m_emitterBuffer, emitterBufferSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    NVVK_DBG_NAME(m_emitterBuffer.buffer);
    res.memoryTracker.addResource("Wind - emitters", {MemoryTracker::eDeviceBuffer, emitterBufferSize});

    VkDeviceSize spellBufferSize = sizeof(wind_shaderio::SpellTrajectoryPoint) * wind_shaderio::MAX_SPELL_TRAJECTORY_POINTS;
    NVVK_CHECK(res.allocator->createBuffer(m_spellTrajectoryBuffer, spellBufferSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    NVVK_DBG_NAME(m_spellTrajectoryBuffer.buffer);
    res.memoryTracker.addResource("Wind - spell trajectory", {MemoryTracker::eDeviceBuffer, spellBufferSize});

    // Only the custom-wind simulation's first pass seeds the grids, but the
    // water, fog and forest LOD passes read them in every wind mode: start from
    // zero. The emitter table too: the water rings read it while uploads stop
    // with the simulation.
    for(const nvvk::Buffer* grid : {&m_velocityBuffer, &m_windLodMagnitudeBuffer, &m_dustDensityBuffer, &m_waterDisturbanceBuffer,
                                    &m_velocityPreviousBuffer, &m_dustDensityPreviousBuffer, &m_waterDisturbancePreviousBuffer,
                                    &m_plantDeflectionBuffer, &m_emitterBuffer, &m_spellTrajectoryBuffer})
    {
      vkCmdFillBuffer(cmd, grid->buffer, 0, VK_WHOLE_SIZE, 0);
    }
  }

  // Cache the terrain heights into a wind-grid-sized buffer.  We do
  // not own the source terrain, so we copy rather than referencing it
  // — keeps `WindVk` independent of terrain re-allocation.
  {
    std::vector<float> heights(info.resolution.x * info.resolution.y);
    for(uint32_t y = 0; y < info.resolution.y; y++)
    {
      for(uint32_t x = 0; x < info.resolution.x; x++)
      {
        // Cell x sits at uv = x / resolution, as in `gridToWorld()`
        // (scene/wind_shaderio.h) and the bilinear readers
        // (windGridFootprint); this formula must match it exactly, otherwise
        // the wind solver and the terrain heights are off by half a cell.
        float uvX      = float(x) / float(info.resolution.x);
        float uvY      = float(y) / float(info.resolution.y);
        float terrainX = (uvX - 0.5f) * m_windGridSize.x;
        float terrainY = (uvY - 0.5f) * m_windGridSize.y;

        // Heights are meters above the terrain's lowest sample; the 0.1 m
        // floor only lifts the lowest cells.
        float height = std::max(0.1f, info.terrain->getFromAbsoluteCoordinates(terrainX, terrainY).height);
        heights[y * info.resolution.x + x] = height;
      }
    }

    NVVK_CHECK(res.allocator->createBuffer(m_heights, std::span(heights).size_bytes(), VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_CHECK(res.uploader->appendBuffer(m_heights, 0, std::span(heights)));
    NVVK_DBG_NAME(m_heights.buffer);
    res.finishUploads();
    res.memoryTracker.addResource("Wind - height map", {MemoryTracker::eDeviceBuffer, m_heights.bufferSize});
  }

  return initPipelines(res);
}

void WindVk::deinit(Resources& res)
{
  deinitPipelines(res);

  res.allocator->destroyBuffer(m_velocityBuffer);
  res.allocator->destroyBuffer(m_dustDensityBuffer);
  res.allocator->destroyBuffer(m_waterDisturbanceBuffer);
  res.allocator->destroyBuffer(m_velocityPreviousBuffer);
  res.allocator->destroyBuffer(m_dustDensityPreviousBuffer);
  res.allocator->destroyBuffer(m_waterDisturbancePreviousBuffer);
  res.allocator->destroyBuffer(m_plantDeflectionBuffer);
  res.allocator->destroyBuffer(m_windLodMagnitudeBuffer);
  res.allocator->destroyBuffer(m_heights);
  res.allocator->destroyBuffer(m_emitterBuffer);
  res.allocator->destroyBuffer(m_spellTrajectoryBuffer);

  m_shaderIO           = {};
  m_activeEmitterCount = 0;
  m_spellTrajectoryPoints.clear();
  m_explosionEmitters.clear();
}

int32_t WindVk::addEmitter(glm::vec2 position, float strength, float radius, uint32_t flags)
{
  // Linear scan for a free slot.  The fixed-size array keeps the GPU
  // upload simple; if this becomes a hotspot, switch to a free-list.
  for(uint32_t i = 0; i < wind_shaderio::MAX_WIND_EMITTERS; i++)
  {
    if((m_emitters[i].flags & wind_shaderio::EMITTER_FLAG_ACTIVE) == 0)
    {
      m_emitters[i].position  = position;
      m_emitters[i].strength  = strength;
      m_emitters[i].radius    = radius;
      m_emitters[i].frequency = 0.0f;
      m_emitters[i].phase     = 0.0f;
      m_emitters[i].flags     = flags | wind_shaderio::EMITTER_FLAG_ACTIVE;
      m_emitters[i].height    = 0.0f;

      // Exclusive upper bound of the used slots; uploadEmitters and the
      // shader scan [0, m_activeEmitterCount).
      m_activeEmitterCount = std::max(m_activeEmitterCount, i + 1);
      return static_cast<int32_t>(i);
    }
  }
  return -1;
}

void WindVk::updateEmitterWithPhase(int32_t id, glm::vec2 position, float strength, float radius, float height, float phase)
{
  if(id < 0 || id >= static_cast<int32_t>(wind_shaderio::MAX_WIND_EMITTERS))
    return;

  m_emitters[id].position = position;
  m_emitters[id].strength = strength;
  m_emitters[id].radius   = radius;
  m_emitters[id].height   = height;
  m_emitters[id].phase    = phase;
}

void WindVk::removeEmitter(int32_t id)
{
  if(id < 0 || id >= static_cast<int32_t>(wind_shaderio::MAX_WIND_EMITTERS))
    return;

  m_emitters[id].flags = 0;

  // Update active count
  m_activeEmitterCount = 0;
  for(uint32_t i = 0; i < wind_shaderio::MAX_WIND_EMITTERS; i++)
  {
    if(m_emitters[i].flags & wind_shaderio::EMITTER_FLAG_ACTIVE)
      m_activeEmitterCount = i + 1;
  }
}

int32_t WindVk::addAircraftEmitter(glm::vec2 position, float strength, float radius, float frequency)
{
  int32_t id = addEmitter(position, strength, radius, wind_shaderio::EMITTER_FLAG_ACTIVE | wind_shaderio::EMITTER_FLAG_OSCILLATE);
  if(id >= 0)
  {
    m_emitters[id].frequency = frequency;
    // Phase = (golden angle * id) mod 2π (2.39996... = 2π/φ²). Recorded with
    // the emitter; no shader reads frequency or phase for a downwash.
    float randomPhase    = std::fmod(float(id) * 2.39996323f + 0.7f, glm::two_pi<float>());
    m_emitters[id].phase = randomPhase;
  }
  return id;
}

// Reach of a blast in the air and on the water, meters.
static constexpr float kBlastRadius = 40.0f;

int32_t WindVk::addExplosionEmitter(glm::vec2 position, float strength)
{
  int32_t id = addEmitter(position, strength, kBlastRadius, wind_shaderio::EMITTER_FLAG_ACTIVE | wind_shaderio::EMITTER_FLAG_IMPULSE);
  if(id >= 0)
  {
    m_explosionEmitters.push_back({id, strength, 0.0f});
  }
  return id;
}

void WindVk::setFanEnabled(bool enabled)
{
  if(enabled && !m_fanEnabled)
  {
    // Create fan emitter
    m_fanEmitterId = addEmitter({0, 0}, 0.0f, 30.0f, wind_shaderio::EMITTER_FLAG_ACTIVE);
  }
  else if(!enabled && m_fanEnabled && m_fanEmitterId >= 0)
  {
    // Remove fan emitter
    removeEmitter(m_fanEmitterId);
    m_fanEmitterId = -1;
  }
  m_fanEnabled = enabled;
}

void WindVk::setFanPosition(glm::vec2 position, float strength, float radius)
{
  if(m_fanEmitterId >= 0 && m_fanEmitterId < static_cast<int32_t>(wind_shaderio::MAX_WIND_EMITTERS))
  {
    m_emitters[m_fanEmitterId].position = position;
    m_emitters[m_fanEmitterId].strength = strength;
    m_emitters[m_fanEmitterId].radius   = radius;
    // Ensure the emitter stays active
    m_emitters[m_fanEmitterId].flags |= wind_shaderio::EMITTER_FLAG_ACTIVE;
    // Update active count if needed
    m_activeEmitterCount = std::max(m_activeEmitterCount, static_cast<uint32_t>(m_fanEmitterId + 1));
  }
}

void WindVk::setActiveSpells(const std::vector<ActiveSpell>& spells)
{
  // Clear and rebuild spell trajectory from active spells
  m_spellTrajectoryPoints.clear();

  for(const auto& spell : spells)
  {
    if(m_spellTrajectoryPoints.size() >= wind_shaderio::MAX_SPELL_TRAJECTORY_POINTS)
      break;

    wind_shaderio::SpellTrajectoryPoint point;
    point.position = spell.position;
    point.height   = spell.height;
    point.strength = spell.strength;
    point.age      = 0.0f;  // All active spells have age 0
    point.radius   = spell.radius;

    m_spellTrajectoryPoints.push_back(point);
  }
}

void WindVk::addSpellImpact(glm::vec2 position, float strength)
{
  addExplosionEmitter(position, strength);
}

// Explosions are pure velocity impulses; the visible plant motion comes
// from the spring-damper deflection buffer, so the temporal envelope
// here is intentionally simple — no separate "decay tail", just a
// short sin-shaped burst followed by zero injection so the field
// diffuses on its own.
void WindVk::updateExplosions(float deltaTime)
{
  const float blastDuration  = 0.15f;  // sharp impulse
  const float lingerDuration = 1.0f;   // at strength 0: the water ring keeps reading its phase
  const float totalDuration  = blastDuration + lingerDuration;

  for(auto it = m_explosionEmitters.begin(); it != m_explosionEmitters.end();)
  {
    it->age += deltaTime;

    if(it->age < blastDuration)
    {
      float t = it->age / blastDuration;

      // sin(πt) gives a 0→1→0 pulse without discontinuities.
      float envelope = std::sin(t * glm::pi<float>());

      float strength = it->initialStrength * m_explosionStrength * envelope;

      m_emitters[it->id].strength = strength;
      // Seconds since detonation, published for the water surface. `phase` is
      // only meaningful to oscillating emitters, and a blast is not one, so the
      // field is free. Without it the rings would be a steady-state pattern
      // switching on across the whole blast radius at once, rather than a wave
      // leaving the impact.
      m_emitters[it->id].phase = it->age;
      // Peak strength, published for the water. `frequency` only means anything
      // to an oscillating emitter, and a blast is not one, so the field is free.
      // The water needs an amplitude that survives into the linger, when
      // `strength` is deliberately zero.
      m_emitters[it->id].frequency = it->initialStrength * m_explosionStrength;
    }
    else if(it->age < totalDuration)
    {
      // No more velocity into the air solve -- the blast is a 0.15 s impulse and
      // the field diffuses on its own from here -- but the water still needs to
      // know about it. A surface wave outlives the bang that made it by a long
      // way; gated on `strength` the ring would die 0.15 s in, having expanded
      // about 1.5 m, and a spell landing in a lake would barely show.
      m_emitters[it->id].strength = 0.0f;
      m_emitters[it->id].phase    = it->age;
    }
    else
    {
      removeEmitter(it->id);
      it = m_explosionEmitters.erase(it);
      continue;
    }
    ++it;
  }
}

void WindVk::uploadEmitters(VkCommandBuffer cmd)
{
  if(m_activeEmitterCount == 0)
    return;

  VkDeviceSize size = sizeof(wind_shaderio::WindEmitter) * m_activeEmitterCount;
  vkCmdUpdateBuffer(cmd, m_emitterBuffer.buffer, 0, size, m_emitters.data());
}

void WindVk::uploadEmitterTable(VkCommandBuffer cmd)
{
  uploadEmitters(cmd);
  memoryBarrier(cmd);
}

void WindVk::updateWithoutSolver(VkCommandBuffer cmd, float deltaTime)
{
  updateExplosions(std::min(0.5f, deltaTime));
  if(m_solverGridsLive)
  {
    for(const nvvk::Buffer* grid :
        {&m_dustDensityBuffer, &m_waterDisturbanceBuffer, &m_dustDensityPreviousBuffer, &m_waterDisturbancePreviousBuffer})
      vkCmdFillBuffer(cmd, grid->buffer, 0, VK_WHOLE_SIZE, 0u);
    m_solverGridsLive = false;
  }
  uploadEmitterTable(cmd);
}

void WindVk::uploadSpellTrajectory(VkCommandBuffer cmd)
{
  if(m_spellTrajectoryPoints.empty())
    return;

  VkDeviceSize size = sizeof(wind_shaderio::SpellTrajectoryPoint) * m_spellTrajectoryPoints.size();
  size              = std::min(size, static_cast<VkDeviceSize>(65536));  // vkCmdUpdateBuffer limit

  vkCmdUpdateBuffer(cmd, m_spellTrajectoryBuffer.buffer, 0, size, m_spellTrajectoryPoints.data());
}

// Per-frame entry point.  Records the wind compute dispatches (a one-off
// init pass when the field is reset, then the velocity pass) plus the
// pre-dispatch CPU bookkeeping for explosions, emitters and spell
// trajectories.  Bails out early when continuous updates are
// disabled and there is nothing to animate.
void WindVk::update(VkCommandBuffer cmd, Resources& res, const UpdateInfo& info)
{
  if(m_pipeline == VK_NULL_HANDLE || (!m_requestUpdate && !m_continuousUpdate && m_explosionEmitters.empty()))
  {
    // Blasts still age out (a failed wind pipeline would otherwise keep them,
    // and fill the emitter table).
    updateExplosions(std::min(0.5f, info.deltaTime));
    uploadEmitterTable(cmd);
    return;
  }

  // Cap dt at 0.5 s: the plant-deflection spring in wind_update.comp.glsl
  // (k = 3, damping 1.8, semi-implicit Euler) diverges above dt ~0.70 s, and a
  // pause or minimized window makes the host frame delta arbitrarily large.
  float cappedDeltaTime = std::min(0.5f, info.deltaTime);

  updateExplosions(cappedDeltaTime);
  m_solverGridsLive                          = true;
  m_windParams.globalWindStrength            = info.windStrength;
  m_shaderIO.params.velocity         = m_velocityBuffer.address;
  m_shaderIO.params.dustDensity      = m_dustDensityBuffer.address;
  m_shaderIO.params.waterDisturbance = m_waterDisturbanceBuffer.address;
  m_shaderIO.params.velocityPrevious         = m_velocityPreviousBuffer.address;
  m_shaderIO.params.dustDensityPrevious      = m_dustDensityPreviousBuffer.address;
  m_shaderIO.params.waterDisturbancePrevious = m_waterDisturbancePreviousBuffer.address;
  m_shaderIO.params.plantDeflection  = m_plantDeflectionBuffer.address;
  m_shaderIO.params.windLodMagnitude = m_windLodMagnitudeBuffer.address;
  m_shaderIO.params.heights          = m_heights.address;
  m_shaderIO.params.emitters         = m_emitterBuffer.address;
  m_shaderIO.params.spellTrajectory  = m_spellTrajectoryBuffer.address;
  m_shaderIO.params.windLodDecayRate = m_windLodDecayRate;

  m_shaderIO.params.resolution = m_resolution;
  m_shaderIO.params.windGridSize = m_windGridSize;

  m_shaderIO.params.windParams.terrainInfluence    = m_windParams.terrainInfluence;
  m_shaderIO.params.windParams.globalWindStrength  = m_windParams.globalWindStrength;
  m_shaderIO.params.windParams.globalWindDirection = m_windParams.globalWindDirection;

  m_shaderIO.params.deltaTime = cappedDeltaTime;
  m_shaderIO.params.timeSec   = info.timeSec;

  m_shaderIO.params.activeEmitterCount    = m_activeEmitterCount;
  m_shaderIO.params.activeSpellPointCount = static_cast<uint32_t>(m_spellTrajectoryPoints.size());

  m_shaderIO.params.breezeStrength = m_windParams.globalWindStrength * 0.15f;

  // The barrier before the velocity pass below orders these uploads before it;
  // on a paused frame the renderer's later barriers order them before their readers.
  uploadEmitters(cmd);
  uploadSpellTrajectory(cmd);

  uint32_t groupCount =
      uint32_t((m_resolution.x * m_resolution.y + wind_shaderio::workgroupSize - 1) / wind_shaderio::workgroupSize);

  // Re-assert the heap binding before any dispatch this update issues:
  // earlier passes in the frame (sky update, forest writers, ImGui, …)
  // can have invalidated it via descriptor-set binds.
  if(res.resourceHeap != nullptr)
    res.resourceHeap->cmdBindHeaps(cmd);

  // Inline helper: push the live shaderIO via vkCmdPushDataEXT.
  auto pushShaderIO = [&]() {
    VkPushDataInfoEXT pushInfo{
        .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
        .offset = 0,
        .data   = {.address = &m_shaderIO, .size = sizeof(wind_shaderio::ShaderIO)},
    };
    vkCmdPushDataEXT(cmd, &pushInfo);
  };

  // Init (scene load or reset): pass 1 seeds the velocity, plant deflection
  // and wind-LOD peak with the global wind, and clears the dust and water
  // disturbance.
  if(m_shaderIO.params.frameIndex == 0)
  {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);

    m_shaderIO.params.passIndex = 1;
    pushShaderIO();
    vkCmdDispatch(cmd, groupCount, 1, 1);

    memoryBarrier(cmd);
    m_shaderIO.params.frameIndex++;
  }

  // A paused animation hands in a zero step.  The kernel's diffusion, smoothing
  // and settling advance per frame regardless, so the field would keep evolving
  // and the water -- whose ripple phase the local wind scales -- would keep
  // moving.  Hold the state instead; the first-frame pass above still runs.
  if(cappedDeltaTime <= 0.0f)
    return;

  // Pass 0: velocity, dust, water disturbance and plant deflection. It reads
  // neighboring cells, which other groups write, so it reads the three grids
  // from copies of their current state.
  {
    const VkBufferCopy velocityCopy{0, 0, m_velocityBuffer.bufferSize};
    const VkBufferCopy cellCopy{0, 0, m_dustDensityBuffer.bufferSize};
    vkCmdCopyBuffer(cmd, m_velocityBuffer.buffer, m_velocityPreviousBuffer.buffer, 1, &velocityCopy);
    vkCmdCopyBuffer(cmd, m_dustDensityBuffer.buffer, m_dustDensityPreviousBuffer.buffer, 1, &cellCopy);
    vkCmdCopyBuffer(cmd, m_waterDisturbanceBuffer.buffer, m_waterDisturbancePreviousBuffer.buffer, 1, &cellCopy);
    memoryBarrier(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
    m_shaderIO.params.passIndex = 0;
    pushShaderIO();
    vkCmdDispatch(cmd, groupCount, 1, 1);
    memoryBarrier(cmd);
  }

  m_shaderIO.params.frameIndex++;
  m_requestUpdate = false;
}

void WindVk::onUIRender(bool solverRuns)
{
  if(ImGui::CollapsingHeader("Wind simulation"))
  {
    ImGui::TextDisabled("Live tuning: not saved by Save parameters, not restored by Reset.");
    ImGui::BeginDisabled(!solverRuns);
    if(ImGui::Button("Reset simulation"))
      requestReset();
    ImGui::SetItemTooltip("Restart the wind field from the global wind");

    ImGui::SameLine();
    ImGui::Checkbox("Continuous update", &m_continuousUpdate);
    ImGui::SetItemTooltip("Off: the field only advances on a reset or while a blast is active");

    ImGui::Separator();
    ImGui::Text("Wind field parameters");

    ImGui::SliderFloat("Terrain influence", &m_windParams.terrainInfluence, 0.0f, 1.0f);
    ImGui::SetItemTooltip("How strongly the wind is pulled downhill (at 0 slopes still deflect and slow it)");
    ImGui::EndDisabled();

    ImGui::Separator();
    ImGui::Text("Turbulence (wind audio)");

    ImGui::SliderFloat("Turbulence scale", &m_windParams.turbulenceScale, 0.01f, 1.0f);
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("Gust rate");
    ImGui::SliderFloat("Turbulence strength", &m_windParams.turbulenceStrength, 0.0f, 1.0f);
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("Gust depth");

    ImGui::BeginDisabled(!solverRuns);
    ImGui::Separator();
    ImGui::Text("Spell & explosion effects");

    ImGui::SliderFloat("Spell trail strength", &m_spellTrajectoryStrength, 0.0f, 0.1f, "%.4f");
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("Strength of wind effect from flying spells");

    ImGui::SliderFloat("Explosion strength", &m_explosionStrength, 0.0f, 0.1f, "%.4f");
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("Strength of blast wave from spell impacts");

    ImGui::Separator();
    ImGui::Text("LOD wind inertia");

    ImGui::SliderFloat("Wind LOD decay rate", &m_windLodDecayRate, 0.9f, 0.999f, "%.3f /frame", ImGuiSliderFlags_AlwaysClamp);
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("How fast peak wind decays for LOD decisions.\nHigher = slower decay, more inertia.\nTime to fall to 10%% at 60 fps: 0.98 = ~2 s, 0.995 = ~8 s");

    ImGui::Separator();
    ImGui::Text("Emitter slots in use: %u", m_activeEmitterCount);
    if(m_fanEnabled && m_fanEmitterId >= 0)
    {
      const auto& fan = m_emitters[m_fanEmitterId];
      ImGui::Text("Fan: pos(%.1f, %.1f) str=%.2f rad=%.1f", fan.position.x, fan.position.y, fan.strength, fan.radius);
    }
    ImGui::Text("Spell trail points: %zu", m_spellTrajectoryPoints.size());
    ImGui::EndDisabled();
  }
}

bool WindVk::initPipelines(Resources& res)
{
  // Heap-style pipeline: VK_NULL_HANDLE layout, push payload via
  // vkCmdPushDataEXT.  wind_update.comp.glsl uses buffer addresses only (no
  // heap-array reads), but the heap bit is required by the descriptor-heap
  // spec when the pipeline layout is null.
  return res.rebuildHeapComputePipeline(m_pipeline, kWindUpdateShaderPath);
}

bool WindVk::deinitPipelines(Resources& res)
{
  if(m_pipeline != VK_NULL_HANDLE)
  {
    vkDestroyPipeline(res.device, m_pipeline, nullptr);
    m_pipeline = VK_NULL_HANDLE;
  }

  return true;
}

// Hot reload: recompiles wind_update.comp.glsl and swaps the pipeline in.
// On a compile or creation failure the previous pipeline stays in place.
void WindVk::recompilePipeline(Resources& res)
{
  LOGI("Recompiling wind simulation pipeline\n");
  res.rebuildHeapComputePipeline(m_pipeline, kWindUpdateShaderPath);
}
