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

// AircraftProbe -- implementation. See aircraft_probe.hpp for the role and
// shaders/scene/aircraft_probe.comp.glsl for the query.

#include "aircraft_probe.hpp"

#include "nvutils/timers.hpp"

#include "resources.hpp"
#include "resource_heap_manager.hpp"
#include "shaders/renderer/render_shaderio.h"


void AircraftProbe::recompile(Resources& res)
{
  nvutils::ScopedTimer st("Compiling aircraft probe pipeline");

  res.glslCompiler->defaultOptions();
  res.rebuildHeapComputePipeline(pipeline, "shaders/scene/aircraft_probe.comp.glsl");
}


void AircraftProbe::dispatch(VkCommandBuffer cmd, Resources& res, uint64_t tlasAddress, uint64_t readbackAddress, const glm::vec3& originWS, float range)
{
  if(!isActive() || tlasAddress == 0 || readbackAddress == 0 || !(range > 0.0f))
    return;

  assert(res.resourceHeap != nullptr && "AircraftProbe requires ResourceHeapManager (heap-only pipeline).");
  res.resourceHeap->cmdBindHeaps(cmd);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

  render_shaderio::AircraftProbeShaderIO probeIO{};
  probeIO.tlasAddress     = tlasAddress;
  probeIO.readbackAddress = readbackAddress;
  probeIO.originWS        = originWS;
  probeIO.maxDistance     = range;
  probeIO.rayCount        = AIRCRAFT_PROBE_RAYS;

  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &probeIO, .size = sizeof(probeIO)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);

  static_assert(AIRCRAFT_PROBE_RAYS % AIRCRAFT_PROBE_LOCAL_SIZE == 0,
                "AIRCRAFT_PROBE_RAYS must be a multiple of AIRCRAFT_PROBE_LOCAL_SIZE: the group count below rounds down.");
  vkCmdDispatch(cmd, AIRCRAFT_PROBE_RAYS / AIRCRAFT_PROBE_LOCAL_SIZE, 1, 1);
}


void AircraftProbe::deinit(Resources& res)
{
  vkDestroyPipeline(res.device, pipeline, nullptr);
  pipeline = VK_NULL_HANDLE;
}
