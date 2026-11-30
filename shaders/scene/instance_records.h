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

// Builders for the acceleration-structure instance records the instance
// writers emit (aircraft_write_instance, light_geometry_write_instances,
// scattered_objects_write_instances, terrain_write_instances and the forest
// passes): a regular TLAS instance descriptor and a PTLAS write-instance
// argument, both from the row-major 3x4 transform the shaders assemble as a
// mat3x4 (column c holds row c). GLSL only.
#ifndef SCENE_INSTANCE_RECORDS_H
#define SCENE_INSTANCE_RECORDS_H

#include "gl_nv_partitioned_acc.h"

mat3x4 zeroTransform3x4()
{
  return mat3x4(vec4(0, 0, 0, 0), vec4(0, 0, 0, 0), vec4(0, 0, 0, 0));
}

// 24-bit index plus 8-bit mask / flags, the packed words of
// VkAccelerationStructureInstanceKHR.
uint32_t tlasPackIdAndMask(uint32_t instanceId, uint32_t mask)
{
  return (instanceId & 0x00FFFFFFu) | (mask << 24);
}
uint32_t tlasPackHitGroupAndFlags(uint32_t hitGroupIndex, uint32_t flags)
{
  return (hitGroupIndex & 0x00FFFFFFu) | (flags << 24);
}

// `blas` is the BLAS device address copied from the host table.
AccelerationStructureInstanceKHR makeTlasInstanceDesc(mat3x4 transform, uint32_t instanceId, uint32_t mask, uint32_t hitGroupIndex, uint32_t flags, uint64_t blas)
{
  AccelerationStructureInstanceKHR desc;
  desc.transform                                    = transform;
  desc.instanceCustomIndex_mask                     = tlasPackIdAndMask(instanceId, mask);
  desc.instanceShaderBindingTableRecordOffset_flags = tlasPackHitGroupAndFlags(hitGroupIndex, flags);
  desc.accelerationStructureReference               = blas;
  return desc;
}

// Explicit AABB stays zero; none of the writers uses it.
PartitionedAccelerationStructureWriteInstanceDataNV makePtlasWriteInstance(mat3x4   transform,
                                                                           uint32_t instanceId,
                                                                           uint32_t mask,
                                                                           uint32_t hitGroupIndex,
                                                                           uint32_t flags,
                                                                           uint32_t instanceIndex,
                                                                           uint32_t partitionIndex,
                                                                           uint64_t blas)
{
  PartitionedAccelerationStructureWriteInstanceDataNV inst;
  inst.transform = transform;
  for(int32_t k = 0; k < 6; k++)
    inst.explicitAABB[k] = 0.0f;
  inst.instanceID                          = instanceId;
  inst.instanceMask                        = mask;
  inst.instanceContributionToHitGroupIndex = hitGroupIndex;
  inst.instanceFlags                       = flags;
  inst.instanceIndex                       = instanceIndex;
  inst.partitionIndex                      = partitionIndex;
  inst.accelerationStructure               = blas;
  return inst;
}

#endif  // SCENE_INSTANCE_RECORDS_H
