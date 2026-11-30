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

#include "accel_buildinfo.hpp"

#include <glm/glm.hpp>
#include <nvutils/logger.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/commands.hpp>
#include <nvvk/debug_util.hpp>

#include "resources.hpp"

VkDeviceSize accelScratchAlignment(const Resources& res)
{
  VkPhysicalDeviceAccelerationStructurePropertiesKHR accelProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
  VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &accelProps};
  vkGetPhysicalDeviceProperties2(res.physicalDevice, &props2);
  return accelProps.minAccelerationStructureScratchOffsetAlignment;
}

nvvk::AccelerationStructure buildTriangleBlas(Resources&      res,
                                              VkDeviceAddress vertexAddress,
                                              uint32_t        vertexCount,
                                              VkDeviceAddress indexAddress,
                                              uint32_t        triangleCount)
{
  nvvk::AccelerationStructure blas{};
  if(vertexCount == 0 || triangleCount == 0)
  {
    LOGE("buildTriangleBlas: empty geometry (%u vertices, %u triangles)\n", vertexCount, triangleCount);
    return blas;
  }

  VkAccelerationStructureGeometryKHR asGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
  asGeom.geometryType                    = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
  asGeom.flags                           = VK_GEOMETRY_OPAQUE_BIT_KHR;  // no ray invokes the any-hit shader
  asGeom.geometry.triangles              = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
  asGeom.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
  asGeom.geometry.triangles.vertexData.deviceAddress = vertexAddress;
  asGeom.geometry.triangles.vertexStride             = sizeof(glm::vec3);
  asGeom.geometry.triangles.maxVertex                = vertexCount - 1;
  asGeom.geometry.triangles.indexType                = VK_INDEX_TYPE_UINT32;
  asGeom.geometry.triangles.indexData.deviceAddress  = indexAddress;

  VkAccelerationStructureBuildRangeInfoKHR buildRange{};
  buildRange.primitiveCount = triangleCount;

  nvvk::AccelerationStructureBuildData buildData{};
  buildData.asType = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
  buildData.addGeometry(asGeom, buildRange);
  // Closest-hit shaders fetch vertex positions directly from every traced BLAS.
  constexpr VkBuildAccelerationStructureFlagsKHR buildFlags =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR;
  const VkAccelerationStructureBuildSizesInfoKHR sizeInfo = buildData.finalizeGeometry(res.device, buildFlags);

  VkAccelerationStructureCreateInfoKHR createInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
  createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
  createInfo.size = sizeInfo.accelerationStructureSize;
  if(res.allocator->createAcceleration(blas, createInfo) != VK_SUCCESS)
  {
    LOGE("buildTriangleBlas: failed to create a %llu byte acceleration structure\n",
         static_cast<unsigned long long>(sizeInfo.accelerationStructureSize));
    return {};
  }
  NVVK_DBG_CUSTOM_NAME(blas.accel, "triangle BLAS");

  nvvk::Buffer scratchBuffer;
  if(res.allocator->createBuffer(scratchBuffer, sizeInfo.buildScratchSize,
                                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, {}, accelScratchAlignment(res))
     != VK_SUCCESS)
  {
    LOGE("buildTriangleBlas: failed to allocate %llu bytes of build scratch\n",
         static_cast<unsigned long long>(sizeInfo.buildScratchSize));
    res.allocator->destroyAcceleration(blas);
    return {};
  }
  NVVK_DBG_CUSTOM_NAME(scratchBuffer.buffer, "triangle BLAS scratch");

  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type                      = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags                     = buildFlags;
    buildInfo.mode                      = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.dstAccelerationStructure  = blas.accel;
    buildInfo.geometryCount             = 1;
    buildInfo.pGeometries               = &asGeom;
    buildInfo.scratchData.deviceAddress = scratchBuffer.address;

    const VkAccelerationStructureBuildRangeInfoKHR* pBuildRange = &buildRange;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pBuildRange);
  }

  res.allocator->destroyBuffer(scratchBuffer);
  return blas;
}
