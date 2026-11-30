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

// Thin wrapper around a classic monolithic VkAccelerationStructureKHR (TLAS).
// Used as the debug/reference fallback path when AccelerationStructures::
// useRegularTlas is set; the default path goes through the partitioned
// TLAS in accel_partitioned.hpp instead. Both expose a similar
// size-query / set-buffers / build surface; AccelerationStructures and
// Renderer::buildAccelerationStructure pick one by useRegularTlas.

#include "nvvk/acceleration_structures.hpp"
#include "nvvk/resource_allocator.hpp"

#include "resources.hpp"

namespace nvvk {

class TopLevelAccelerationStructure
{
public:
  void init(VkDevice device) { m_device = device; }

  void deinit() { *this = {}; }

  struct BuildSizeQuery
  {
    uint32_t                             instanceCount;
    VkBuildAccelerationStructureFlagsKHR buildFlags = {};
  };

  struct BuildSizeInfo
  {
    VkDeviceSize accelerationStructureSize;
    VkDeviceSize buildScratchSize;
  };

  struct Buffers
  {
    nvvk::Buffer                buildScratch;
    nvvk::AccelerationStructure accelerationStructure;
  };

  // Returns the storage and scratch sizes needed to host a TLAS for
  // `instanceCount` instances under the given build flags.
  BuildSizeInfo getBuildSizes(const BuildSizeQuery& buildSizeQuery);

  inline void setBuffers(const Buffers& buffers) { m_buffers = buffers; }

  void setBuildFlags(VkBuildAccelerationStructureFlagsKHR flags) { m_buildFlags = flags; }

  // Records the build of `instanceCount` VkAccelerationStructureInstanceKHR
  // records at `instanceBufferAddr` into m_buffers.accelerationStructure.
  void build(VkCommandBuffer cmd, VkDeviceAddress instanceBufferAddr, uint32_t instanceCount);

  VkDevice                             m_device = {};
  Buffers                              m_buffers;
  VkBuildAccelerationStructureFlagsKHR m_buildFlags = {};
};

}  // namespace nvvk