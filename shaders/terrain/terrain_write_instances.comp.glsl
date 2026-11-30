/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// terrain_write_instances: emit terrain TLAS / PTLAS instances
// ============================================================
//
// Final terrain pass. For each terrain instance built this frame
// (one per instanceStride block of coarse tiles), writes either a
// PartitionedAccelerationStructureWriteInstanceDataNV record (PTLAS
// path) or a VkAccelerationStructureInstanceKHR (regular TLAS path)
// pointing at the BLAS just built by terrain_blas_clusters_insert +
// vkCmdBuildClusterAccelerationStructureIndirectNV.
//
// When the terrain is disabled (build.enabled != 1), the shader writes a
// zeroed transform with mask = 0 so the instance is effectively hidden
// without removing it from the instance pool.
//
// Dispatch shape: 1D, TERRAIN_INSTANCES_WORKGROUP = 64 threads, one
// thread per terrain instance.
//
// Reads:  build.blasBuildAddresses (BLAS device address per
//         instance), TERRAIN_GEOMETRIES[0] (instance offset / box
//         scale), build.{tlasInstanceDescriptors,writeInstances}
//         depending on useRegularTlas.
// Writes: writeInstances + writeInstancesCounterAddress (PTLAS) OR
//         tlasInstanceDescriptors (regular TLAS),
//         scene.perInstanceIndexMetadata for the renderer.
// Consumed by: PTLAS / TLAS build downstream.
//
// LOD/cluster pipeline order: see terrain_coarse_lod.comp.glsl.

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable

// Heap-only pipeline.  See terrain_shaderio.h for the central definitions
// of `TERRAIN_BUILD` (BDA dereference of TerrainBuilding) and
// `TERRAIN_GEOMETRIES` (BDA-backed TerrainGeometry array).
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"
#include "scene/instance_records.h"

layout(buffer_reference, scalar) buffer PartitionedAccelerationStructureWriteInstanceDataNVBuffer
{
  PartitionedAccelerationStructureWriteInstanceDataNV wi[];
};

layout(buffer_reference, scalar) buffer AccelerationStructureInstanceKHRBuffer
{
  AccelerationStructureInstanceKHR inst[];
};

layout(local_size_x = TERRAIN_INSTANCES_WORKGROUP, local_size_y = 1, local_size_z = 1) in;

// No any-hit shader runs on the terrain, so both record kinds force opaque and
// draw both faces (regular TLAS: VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR
// | VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR).
const uint32_t kTerrainTlasInstanceFlags  = 0x1u | 0x4u;
const uint32_t kTerrainPtlasInstanceFlags = VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_FORCE_OPAQUE_BIT_NV
                                            | VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV;

void terrainWriteMergedInstance(uint32_t threadID, bool enabled)
{
  mat3x4 transform = mat3x4(1);
#if TESS_QUANTIZED_BOX
  transform[0].x = TERRAIN_GEOMETRIES[0].boxScale.x;
  transform[1].y = TERRAIN_GEOMETRIES[0].boxScale.y;
  transform[2].z = TERRAIN_GEOMETRIES[0].boxScale.z;

  transform[0].w = TERRAIN_GEOMETRIES[0].instanceOffset.x - TERRAIN_GEOMETRIES[0].boxScale.x * 0.5;
  transform[1].w = -TERRAIN_GEOMETRIES[0].boxScale.y * 0.5;
  transform[2].w = TERRAIN_GEOMETRIES[0].instanceOffset.y - TERRAIN_GEOMETRIES[0].boxScale.z * 0.5;
#else
  transform[0].w = TERRAIN_GEOMETRIES[0].instanceOffset.x;
  transform[2].w = TERRAIN_GEOMETRIES[0].instanceOffset.y;
#endif

  // 0xFF: the terrain keeps RT_INSTANCE_VISIBILITY_SELECTED_BIT, so the RT
  // filter views show the isolated plant on its ground.
  uint32_t instanceMask   = enabled ? 0xFFu : 0x0;
  uint64_t accelStructure = enabled ? SHIO_REF_ELEM(TERRAIN_BUILD.blasBuildAddresses, threadID) : 0;

  if(!enabled)
  {
    transform = zeroTransform3x4();
  }


  uint32_t instanceID    = TERRAIN_BUILD.baseInstanceIndex + threadID;
  uint32_t instanceIndex = TERRAIN_BUILD.uniqueInstanceIndex + threadID;

  PerInstanceIndexMetadata metadata;
  metadata.instanceForestPlantIndex_updated = 0x7FFFFFFF;
  metadata.packedPixelCounters              = 0u;
  metadata.previousTransform                = transform;

  if(TERRAIN_BUILD.useRegularTlas != 0)
  {
    // Regular TLAS: Write instance descriptor directly
    AccelerationStructureInstanceKHR instanceDesc =
        makeTlasInstanceDesc(transform, instanceID, instanceMask, TERRAIN_BUILD.hitGroupIndex, kTerrainTlasInstanceFlags, accelStructure);

    SHIO_ARRAY_ELEM(AccelerationStructureInstanceKHRBuffer, TERRAIN_BUILD.tlasInstanceDescriptors, inst, instanceIndex) = instanceDesc;

    metadata.partitionIndex_flags   = 0 | (INSTANCE_FLAG_NONE << 24);
    metadata.instanceWriteIndex_lod = 0 | (INSTANCE_LOD_TERRAIN_OR_LIGHT << 24);
  }
  else
  {
    uint32_t instanceWriteIndex = atomicAdd(SHIO_ARRAY_ELEM(U32Buffer, TERRAIN_BUILD.writeInstancesCounterAddress, d, 0), 1);

    const uint32_t partitionIndex =
        TERRAIN_BUILD.useGlobalPartition == 1 ? VK_PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV : 0u;
    PartitionedAccelerationStructureWriteInstanceDataNV instanceData =
        makePtlasWriteInstance(transform, instanceID, instanceMask, TERRAIN_BUILD.hitGroupIndex,
                               kTerrainPtlasInstanceFlags, instanceIndex, partitionIndex, accelStructure);

    SHIO_ARRAY_ELEM(PartitionedAccelerationStructureWriteInstanceDataNVBuffer, TERRAIN_BUILD.writeInstances, wi,
                    instanceWriteIndex) = instanceData;

    metadata.partitionIndex_flags   = (instanceData.partitionIndex & 0x00FFFFFFu) | (INSTANCE_FLAG_NONE << 24);
    metadata.instanceWriteIndex_lod = instanceWriteIndex | (INSTANCE_LOD_TERRAIN_OR_LIGHT << 24);
  }

  SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer,
                  SHIO_FIELD(SceneBuffer, TERRAIN_BUILD.scene, s).perInstanceIndexMetadata, i, instanceIndex) = metadata;
}


void main()
{
  uint32_t threadID = gl_GlobalInvocationID.x;
  if(threadID >= TERRAIN_BUILD.numInstances)
  {
    return;
  }

  terrainWriteMergedInstance(threadID, TERRAIN_BUILD.enabled == 1);
}
