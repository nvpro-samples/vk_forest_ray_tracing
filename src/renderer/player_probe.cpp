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

// PlayerProbe — implementation. See player_probe.hpp for the role and
// shaders/scene/player_probe.comp.glsl for the query.

#include "player_probe.hpp"

#include "nvutils/timers.hpp"

#include "resources.hpp"
#include "resource_heap_manager.hpp"
#include "shaders/renderer/render_shaderio.h"

// How far above the player's feet the rays start: body height, not a tunable
// clearance. A ray that starts inside a solid prop commits on its inner
// underside, so the cell reads as ground and the prop vanishes from the
// heightfield; a ray that starts high commits on an OVERHANG's top, so a rock
// lip overhead reads as the surface underfoot and seals the player in. The
// probe therefore starts just past climb reach and tells "started inside
// solid" from "landed on a surface" by the hit's facing (see the front/back-
// face note in player_probe.comp.glsl). Canopy plays no part: foliage clears
// the solid bit (raytrace_cull_mask.h), so the probe never sees it.
static constexpr float kProbeSkyHeight = PLAYER_PROBE_HEADROOM;

// How far below the feet a ray still reports a surface. Past this the cell
// reads as PLAYER_PROBE_NO_HIT and Player falls back to the terrain heightmap,
// which is the right answer for "you are above a cliff".
static constexpr float kProbeDepth = 30.0f;


void PlayerProbe::recompile(Resources& res)
{
  nvutils::ScopedTimer st("Compiling player probe pipeline");

  res.glslCompiler->defaultOptions();
  res.rebuildHeapComputePipeline(pipeline, "shaders/scene/player_probe.comp.glsl");
}


void PlayerProbe::dispatch(VkCommandBuffer cmd, Resources& res, uint64_t tlasAddress, uint64_t readbackAddress, const glm::vec3& eyePosition, float feetY)
{
  if(!isActive() || tlasAddress == 0 || readbackAddress == 0)
    return;

  assert(res.resourceHeap != nullptr && "PlayerProbe requires ResourceHeapManager (heap-only pipeline).");
  res.resourceHeap->cmdBindHeaps(cmd);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

  render_shaderio::PlayerProbeShaderIO probeIO{};
  probeIO.tlasAddress     = tlasAddress;
  probeIO.readbackAddress = readbackAddress;
  probeIO.centerXZ        = glm::vec2(eyePosition.x, eyePosition.z);
  // Anchored to the feet rather than to the eye so crouching does not shift the
  // window the probe can see.
  probeIO.originY     = feetY + kProbeSkyHeight;
  probeIO.maxDistance = kProbeSkyHeight + kProbeDepth;
  probeIO.extent      = PLAYER_PROBE_EXTENT;
  probeIO.gridSize    = PLAYER_PROBE_GRID;

  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &probeIO, .size = sizeof(probeIO)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);

  // One workgroup: local_size is PLAYER_PROBE_GRID x PLAYER_PROBE_GRID, so the
  // whole grid is 256 lanes and there is nothing to tile.
  vkCmdDispatch(cmd, 1, 1, 1);
}


void PlayerProbe::deinit(Resources& res)
{
  vkDestroyPipeline(res.device, pipeline, nullptr);
  pipeline = VK_NULL_HANDLE;
}
