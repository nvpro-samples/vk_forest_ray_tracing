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

/*
*
* Update cadence: one dispatch per aircraft slot (player + fleet capacity)
* each frame a model is loaded, single workgroup, local_size_x=1, before the
* AS build. Dispatcher: src/scene/aircraft_vk.cpp (AircraftVk::writeInstance).
*
* Writes one aircraft as a single AS instance (regular TLAS or
* PTLAS), carrying the previous-frame transform in PerInstanceIndexMetadata
* so DLSS sees consistent motion vectors. When pc.io.enabled is 0 the
* instance mask is cleared to 0 so the aircraft becomes invisible to all
* rays without removing the entry.
*/

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable

#include "gl_nv_partitioned_acc.h"
#include "scene/scene_shaderio.h"
// Cull-mask bit allocation. Defines only -- this shader has no FrameInfo for
// the two accessors.
#define RT_CULL_MASK_DEFINES_ONLY 1
#include "renderer/raytrace_cull_mask.h"

layout(local_size_x = 1) in;

#include "scene/aircraft_shaderio.h"
#include "scene/instance_records.h"

layout(push_constant, scalar) uniform PushConstants
{
  AircraftShaderIO io;
}
pc;

layout(buffer_reference, scalar, buffer_reference_align = 8) writeonly buffer InstanceWriteBuffer
{
  PartitionedAccelerationStructureWriteInstanceDataNV instances[];
};

layout(buffer_reference, scalar) buffer AccelerationStructureInstanceKHRBuffer
{
  AccelerationStructureInstanceKHR i[];
};

void main()
{
  if(pc.io.blasAddress == 0)
    return;

  mat3x4 transform = mat3x4(pc.io.transform0, pc.io.transform1, pc.io.transform2);

  // Both collision bits deliberately CLEARED (RT_INSTANCE_MASK_AIRCRAFT):
  //
  //   SOLID -- a landed or very low aircraft would otherwise become the ground
  //     the player probe reports (its rays start PLAYER_PROBE_HEADROOM above
  //     the feet), and the ground would move with it. A landed aircraft not
  //     being solid is a much smaller loss than the ground moving with it.
  //
  //   BULKY -- the aircraft clearance probe casts its rays from INSIDE the
  //     hull. With this bit set every ray would leave through the craft's own
  //     model, come back as a back face at a few meters, and be read as "buried
  //     in geometry" on every frame in every direction.
  //
  // See renderer/raytrace_cull_mask.h.
  uint32_t instanceMask   = (pc.io.enabled != 0) ? RT_INSTANCE_MASK_AIRCRAFT : 0x00;
  uint64_t accelStructure = pc.io.blasAddress;

  // Slot of the PTLAS write operation; the regular TLAS path has none.
  uint32_t writeOffset = 0;

  if(pc.io.useRegularTlas != 0)
  {
    // Regular TLAS: Write instance descriptor directly
    AccelerationStructureInstanceKHR instanceDesc =
        makeTlasInstanceDesc(transform, pc.io.baseInstanceIndex, instanceMask, pc.io.hitGroupIndex,
                             VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV, accelStructure);
    SHIO_ARRAY_ELEM(AccelerationStructureInstanceKHRBuffer, pc.io.tlasInstanceDescriptors, i, pc.io.instanceIndex) = instanceDesc;
  }
  else
  {
    // PTLAS: Allocate and write operation
    writeOffset = atomicAdd(SHIO_ARRAY_ELEM(U32Buffer, pc.io.writeInstancesCounterAddress, d, 0), 1);

    PartitionedAccelerationStructureWriteInstanceDataNV instance =
        makePtlasWriteInstance(transform, pc.io.baseInstanceIndex, instanceMask, pc.io.hitGroupIndex,
                               VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV,
                               pc.io.instanceIndex, VK_PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV, accelStructure);
    SHIO_ARRAY_ELEM(InstanceWriteBuffer, pc.io.writeInstances, instances, writeOffset) = instance;
  }

  // Write per-instance metadata with previous frame's transform for motion vectors
  PerInstanceIndexMetadata metadata;
  metadata.previousTransform                = mat3x4(pc.io.prevTransform0, pc.io.prevTransform1, pc.io.prevTransform2);
  metadata.instanceWriteIndex_lod           = writeOffset | (INSTANCE_LOD_TERRAIN_OR_LIGHT << 24);
  metadata.partitionIndex_flags             = 0 | (INSTANCE_FLAG_NONE << 24);
  metadata.instanceForestPlantIndex_updated = 0x7FFFFFFF;
  metadata.packedPixelCounters              = 0u;

  SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer, pc.io.perInstanceIndexMetadata, i, pc.io.instanceIndex) = metadata;
}
