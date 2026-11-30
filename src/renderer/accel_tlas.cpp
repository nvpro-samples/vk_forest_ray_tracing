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

// Regular (non-partitioned) TLAS wrapper. getBuildSizes() and build() are thin
// wrappers over nvvk::AccelerationStructureBuildData configured with a single
// instance geometry pointing at the caller-provided instance descriptor buffer.

#include "accel_tlas.hpp"
using namespace nvvk;

// Records only the build itself: the caller (Renderer::buildAccelerationStructure)
// issues the post-build memory barrier through the shared scene_vk helper, which
// also covers UNIFORM_READ.
void TopLevelAccelerationStructure::build(VkCommandBuffer cmd, VkDeviceAddress instanceBufferAddr, uint32_t instanceCount)
{
  AccelerationStructureBuildData as = {
      .asType = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
  };

  as.addGeometry(as.makeInstanceGeometry(instanceCount, instanceBufferAddr));
  as.finalizeGeometry(m_device, m_buildFlags);

  as.cmdBuildAccelerationStructure(cmd, m_buffers.accelerationStructure.accel, m_buffers.buildScratch.address);
}

nvvk::TopLevelAccelerationStructure::BuildSizeInfo TopLevelAccelerationStructure::getBuildSizes(const BuildSizeQuery& buildSizeQuery)
{
  AccelerationStructureBuildData as = {
      .asType = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
  };

  // The size query only looks at the instance count; build() supplies the instance address.
  as.addGeometry(as.makeInstanceGeometry(buildSizeQuery.instanceCount, 0));

  VkAccelerationStructureBuildSizesInfoKHR sizeInfo = as.finalizeGeometry(m_device, buildSizeQuery.buildFlags);

  BuildSizeInfo buildSizeInfo{};
  buildSizeInfo.buildScratchSize          = sizeInfo.buildScratchSize;
  buildSizeInfo.accelerationStructureSize = sizeInfo.accelerationStructureSize;

  return buildSizeInfo;
}
