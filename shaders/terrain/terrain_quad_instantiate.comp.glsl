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

// terrain_quad_instantiate: CLAS template instantiation for quad clusters
// =======================================================================
//
// Runs after terrain_coarse_lod / terrain_fine_lod for the quad-cluster
// path (TerrainQuadCluster, one cluster per cell, or up to 16 per coarse tile).
// Unpacks each TerrainQuadCluster that terrain_coarse_lod / terrain_fine_lod
// packed into build.tempInstantiations, writes its displaced vertices to
// build.genVertices and replaces the record with the CLAS template
// instantiation arguments, so vkCmdBuildClusterAccelerationStructureIndirectNV
// can build the CLAS without a gather pass.
//
// QUAD_INSTANTIATE_BATCHSIZE > 1 lets one workgroup handle multiple
// low-tessellated quads at once; this matters because low-tess clusters
// otherwise leave most lanes idle.
//
// Dispatch shape: 1D, indirect via build.dispatchQuadInstantiate.
// Reads:  build.tempInstantiations (TerrainQuadClusters packed by
//         terrain_coarse_lod / terrain_fine_lod) and the tessTable
//         pre-built CLAS templates.
// Writes: build.tempInstantiations (instantiation arguments) and the
//         displaced vertex positions in build.genVertices.
// Consumed by: vkCmdBuildClusterAccelerationStructureIndirectNV (CLAS
// build) followed by terrain_blas_setup_insertion ->
// terrain_blas_clusters_insert -> BLAS build -> terrain_write_instances.
//
// LOD/cluster pipeline order: see terrain_coarse_lod.comp.glsl.

#version 460


#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : enable
#extension GL_EXT_buffer_reference : enable
#extension GL_EXT_buffer_reference2 : enable
#extension GL_EXT_scalar_block_layout : enable
#extension GL_EXT_shader_atomic_int64 : enable
#extension GL_EXT_nonuniform_qualifier : enable

#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#include "renderer/render_shaderio.h"
// Heap-only pipeline.  See terrain_shaderio.h for the central definitions.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

#if QUAD_INSTANTIATE_BATCHSIZE > 1

layout(local_size_x = QUAD_INSTANTIATE_BATCHSIZE * SUBGROUP_SIZE) in;
#define SUBGROUP_COUNT (QUAD_INSTANTIATE_BATCHSIZE)
#define VERTEX_LOOP_STRIDE SUBGROUP_SIZE

#else

#define QUAD_INSTANTIATE_WORKGROUP 64
#define VERTEX_LOOP_STRIDE QUAD_INSTANTIATE_WORKGROUP
layout(local_size_x = QUAD_INSTANTIATE_WORKGROUP) in;

#endif

#define TESSELLATION_IMPLEMENTATION
// MAT_EVAL_TEXTURE comes from terrain_shaderio.h's TERRAIN_HEAP_PIPELINE
// block, which also reserves MAT_EVAL_TEXTURE_ARRAY so array-style texture
// access fails at compile time.

#include "terrain/terrain_tessellation.h"
#include "terrain/terrain_quad_cluster.h"

void main()
{
  uint32_t geometryID = 0;
#if QUAD_INSTANTIATE_BATCHSIZE > 1
  uint32_t laneID    = gl_SubgroupInvocationID;
  uint32_t clusterID = gl_WorkGroupID.x * SUBGROUP_COUNT + gl_SubgroupID;
  if(clusterID >= TERRAIN_BUILD.quadClusterCount)
  {
    return;
  }
#else
  uint32_t laneID    = gl_LocalInvocationID.x;
  uint32_t clusterID = gl_WorkGroupID.x;
#endif

  TerrainGeometry         geometry    = TERRAIN_GEOMETRIES[geometryID];
  TemplateInstantiateInfo tempInfo    = SHIO_REF_ELEM(TERRAIN_BUILD.tempInstantiations, clusterID);
  TerrainQuadCluster      cluster     = terrainQuadClusterUnpack(tempInfo);
  uint32_t                vertexCount = terrainQuadClusterVertexCount(cluster);

  // Every invocation of the cluster reads the packed cluster before lane 0
  // overwrites it with the instantiation arguments.
#if QUAD_INSTANTIATE_BATCHSIZE == 1
  memoryBarrierBuffer();
  barrier();
#else
  subgroupMemoryBarrierBuffer();
  subgroupBarrier();
#endif

  if(laneID == 0)
  {
    uint32_t hash = terrainMurmurHash(64684, pack32(cluster.gridPos));
    hash          = terrainMurmurHash(hash, pack32(cluster.quadOffset));

    tempInfo.clusterIdOffset = hash;

    tempInfo.geometryIndexOffset = 0;
    tempInfo.vertexBufferStride  = 12;
    tempInfo.clusterTemplateAddress =
        SHIO_REF_ELEM(TERRAIN_TESS_TABLE.templateAddresses, terrainTessTemplateIndex(u16vec2(cluster.clusterSize)));
    SHIO_REF_ELEM(TERRAIN_BUILD.tempInstantiations, clusterID) = tempInfo;
  }

  vec3 cellPos  = vec3(cluster.gridPos.x, 0, cluster.gridPos.y);
  vec3 cellSize = vec3(cluster.gridSize.x, 0, cluster.gridSize.y);

  for(uint16_t vertexID = uint16_t(laneID); vertexID < vertexCount; vertexID += uint16_t(VERTEX_LOOP_STRIDE))
  {
    u16vec2 vertexIdx = terrainQuadClusterLinearToIndex2D(cluster, vertexID) + cluster.quadOffset;

    // uv is within tile
    vec2 uv = gridSamplerUV(cluster.edgeSegments, vertexIdx, CLUSTER_PATTERN_REGULAR);
    vec3 oPos = (cellPos + vec3(uv.x, 0, uv.y) * cellSize) * vec3(geometry.gridToPhysical.x, 0, geometry.gridToPhysical.y);

    oPos.y = terrainSampleHeightMap(oPos.xz, geometry.physicalToTexture, geometry.heightScale);

    // Water XZ from the UNDISPLACED position.
    //
    // oPos is about to be moved along the surface normal by the bed's
    // displacement, and that normal has a horizontal component which varies
    // at the displacement's own centimeter scale. Feeding that XZ to the wave
    // jitters its phase at bed-detail frequency, so the water surface picks up
    // the bed's high-frequency structure and shatters into facets -- worst
    // close to the camera, which is where the fine displacement path is live.
    // The wave belongs to the water plane and must be evaluated where that
    // plane is, not where the ground under it ended up.
    vec2 waterXZ = oPos.xz + geometry.instanceOffset;

    // Displace along the heightmap normal, at every distance.
    {
      vec3 normal = terrainNormalFromHeightAtWorldPos(oPos.xz, geometry.physicalToTexture, geometry.heightScale);
      float disp = terrainSampleTriplanarDisplacementMultiForGeometry(oPos, normal, geometry.physicalToTexture, geometryID);
      oPos += normal * disp;
    }

    // Standing water is a plane; clip the finished surface to it.
    oPos.y = terrainWaterClamp(oPos.y, oPos.xz * geometry.physicalToTexture, waterXZ, TERRAIN_BUILD.timeMs,
                               TERRAIN_BUILD.windEmitters, TERRAIN_BUILD.windEmitterCount, TERRAIN_BUILD.viewPos.xz,
                               TERRAIN_BUILD.windVelocity, TERRAIN_BUILD.windResolution, TERRAIN_BUILD.windGridSize);

#if TESS_QUANTIZED_BOX
    oPos = clamp(oPos * geometry.invBoxScale + 0.5f, vec3(0.5f), vec3(uintBitsToFloat(0x3f7fffff)));
#endif

    SHIO_ARRAY_ELEM(vec3s_inout, tempInfo.vertexBufferAddress, d, vertexID) = oPos;
  }
}
