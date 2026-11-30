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

// terrain_triangle_instantiate: CLAS template instantiation for triangle clusters
// ===============================================================================
//
// Triangle-cluster counterpart of terrain_quad_instantiate. Consumes
// the TerrainTriangleCluster entries left in build.tempInstantiations
// by terrain_triangle_split (terrain_fine_lod routes every triangle
// cluster through it) and produces displaced world-space
// vertex positions + per-cluster instantiation arguments for
// vkCmdBuildClusterAccelerationStructureIndirectNV.
//
// TRIANGLE_INSTANTIATE_BATCHSIZE > 1 packs multiple low-tessellation
// triangles per workgroup so the lanes don't idle on small clusters.
//
// Dispatch shape: 1D, indirect via build.dispatchTriangleInstantiate.
// Reads:  build.tempInstantiations (packed TerrainTriangleClusters), the
//         triangle tess table, terrainHeightMap.
// Writes: build.tempInstantiations (instantiation arguments),
//         build.genVertices (displaced positions).
// Consumed by: CLAS build, then terrain_blas_setup_insertion ->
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
// Heap-only pipeline.  See terrain_shaderio.h for the central
// definitions.  This shader is only compiled when triangle splitting is on
// (TESS_USE_TRIANGLE_SPLITTING, set by terrain_vk.cpp), which is what
// exposes TERRAIN_TRI_TABLE.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

layout(local_size_x = TRIANGLE_INSTANTIATE_WORKGROUP) in;

#define TESSELLATION_IMPLEMENTATION

#include "terrain/terrain_tessellation.h"
#include "terrain/terrain_triangle_cluster.h"

#if TRIANGLE_INSTANTIATE_BATCHSIZE > 1
shared uint32_t               s_taskOffsets[TRIANGLE_INSTANTIATE_BATCHSIZE];
shared TerrainTriangleCluster s_taskClusters[TRIANGLE_INSTANTIATE_BATCHSIZE];
shared uint32_t               s_taskVertexOffsets[TRIANGLE_INSTANTIATE_BATCHSIZE];
shared uint32_t               s_numThreads;
#endif

void main()
{
#if TRIANGLE_INSTANTIATE_BATCHSIZE > 1
  uint32_t partIndex = gl_WorkGroupID.x * TRIANGLE_INSTANTIATE_BATCHSIZE + gl_SubgroupInvocationID;
  uint32_t partLoad =
      min(gl_WorkGroupID.x * TRIANGLE_INSTANTIATE_BATCHSIZE + min(gl_SubgroupInvocationID, TRIANGLE_INSTANTIATE_BATCHSIZE - 1),
          TERRAIN_BUILD.triangleClusterCount - 1);
  bool valid = partIndex == partLoad;
  partIndex += TERRAIN_BUILD.quadClusterCount;
  partLoad += TERRAIN_BUILD.quadClusterCount;
#else
  uint32_t partIndex = gl_WorkGroupID.x + TERRAIN_BUILD.quadClusterCount;
  uint32_t partLoad  = partIndex;
  bool     valid     = true;
#endif

  uint32_t        geometryID = 0;
  TerrainGeometry geometry   = TERRAIN_GEOMETRIES[geometryID];

  TemplateInstantiateInfo tempInfo = SHIO_REF_ELEM(TERRAIN_BUILD.tempInstantiations, partLoad);
  TerrainTriangleCluster  cluster  = terrainTriangleClusterUnpack(tempInfo);

#if TRIANGLE_INSTANTIATE_BATCHSIZE == 1
  // must ensure all threads have read "cluster",
  // due to code below overwriting the content of tempInfo
  memoryBarrierBuffer();
  barrier();
#endif

  uint32_t vertexCount  = partLoad == partIndex ? terrainTessConfigVertexCount(cluster.edgeConfig) : 0;
  uint32_t vertexOffset = uint32_t(SHIO_ADDR_BYTE_OFFSET(tempInfo.vertexBufferAddress, TERRAIN_BUILD.genVertices)) / 12;

  // first subgroup in workgroup handles template instantiation setup for all
  // partial triangle regions
  if(gl_LocalInvocationID.x < TRIANGLE_INSTANTIATE_BATCHSIZE && valid)
  {
    uint32_t hash            = terrainTriangleClusterHash(cluster);
    tempInfo.clusterIdOffset = hash;

    tempInfo.geometryIndexOffset = 0;
    tempInfo.vertexBufferStride  = 12;
    tempInfo.clusterTemplateAddress =
        SHIO_REF_ELEM(TERRAIN_TRI_TABLE.templateAddresses, terrainTessConfigIndex(cluster.edgeConfig));
    SHIO_REF_ELEM(TERRAIN_BUILD.tempInstantiations, partIndex) = tempInfo;
#if TRIANGLE_INSTANTIATE_BATCHSIZE > 1
    s_taskClusters[gl_LocalInvocationID.x]      = cluster;
    s_taskVertexOffsets[gl_LocalInvocationID.x] = vertexOffset;
#endif
  }

#if TRIANGLE_INSTANTIATE_BATCHSIZE > 1

  // when we batched multiple into one workgroup, then we need to
  // make the information handled by the first subgroup available to
  // all threads, via shared memory

  if(gl_LocalInvocationID.x < TRIANGLE_INSTANTIATE_BATCHSIZE)
  {
    uint32_t threadOffset = subgroupInclusiveAdd(vertexCount);
    uint32_t numThreads   = subgroupShuffle(threadOffset, TRIANGLE_INSTANTIATE_BATCHSIZE - 1);
    uvec4    voteTasks    = subgroupBallot(vertexCount != 0);
    uint32_t numTasks     = subgroupBallotBitCount(voteTasks);

    s_numThreads = numThreads;

    s_taskOffsets[gl_LocalInvocationID.x] = gl_LocalInvocationID.x < numTasks ? threadOffset - vertexCount : ~0;
  }
  barrier();
#endif

#if TRIANGLE_INSTANTIATE_BATCHSIZE > 1

  uint32_t numThreads = s_numThreads;

  if(numThreads == 0)
    return;

  // distribute the filling of vertices of multiple tasks across
  // the workgroup's subgroups

  // ensure full subgroups are executed for shuffle
  uint32_t numThreadsRun = ((numThreads + SUBGROUP_SIZE - 1) & ~(SUBGROUP_SIZE - 1));
  for(uint32_t t = gl_LocalInvocationID.x; t < numThreadsRun; t += TRIANGLE_INSTANTIATE_WORKGROUP)
  {
    uint32_t start  = 0;
    uint32_t taskID = 0;

    // Linear scan: the batch is small enough that a binary search does not pay off.
    [[unroll]] for(uint32_t i = 1; i < TRIANGLE_INSTANTIATE_BATCHSIZE; i++)
    {
      uint32_t taskOffset = s_taskOffsets[i];
      if(t >= taskOffset)
      {
        taskID = i;
        start  = taskOffset;
      }
    }

    cluster      = s_taskClusters[taskID];
    vertexOffset = s_taskVertexOffsets[taskID];

    if(t >= numThreads)
      continue;

    uint32_t vert = t - start;

#else
  // simpler setup we know we only have one task at a time
  {
#endif
    vec2 gridPositions[3];
    terrainTriangleClusterGridPositions(cluster, gridPositions);

    [[unroll]] for(uint32_t v = 0; v < 3; v++)
    {
      gridPositions[v] *= geometry.gridToPhysical.xy;
    }

#if TRIANGLE_INSTANTIATE_BATCHSIZE > 1
    // the more sophisticated distribution of vertices of multiple tasks already makes us operate
    // on a per-vertex level at this point
#else
    // otherwise we switch to iteration over all vertices of the single tessellated triangle region we operate on
    for(uint32_t vert = gl_LocalInvocationID.x; vert < vertexCount; vert += TRIANGLE_INSTANTIATE_WORKGROUP)
#endif
    {
      vec3 wuv  = terrainTessConfigVertexBarycentrics(cluster.edgeConfig, vert);
      vec3 oPos = terrainTessInterpolate(gridPositions, wuv).xxy;
      oPos.y    = terrainSampleHeightMap(oPos.xz, geometry.physicalToTexture, geometry.heightScale);

      // Water XZ from the UNDISPLACED position; see the note in
      // terrain_quad_instantiate. Sampling the wave where the bed's own
      // displacement pushed the vertex jitters its phase at the bed's detail
      // frequency and shatters the surface.
      vec2 waterXZ = oPos.xz + geometry.instanceOffset;

      vec3 normal = terrainNormalFromHeightAtWorldPos(oPos.xz, geometry.physicalToTexture, geometry.heightScale);
      float disp = terrainSampleTriplanarDisplacementMultiForGeometry(oPos, normal, geometry.physicalToTexture, geometryID);
      oPos += normal * disp;

      // Standing water is a plane; clip the finished surface to it.
      oPos.y = terrainWaterClamp(oPos.y, oPos.xz * geometry.physicalToTexture, waterXZ, TERRAIN_BUILD.timeMs,
                                 TERRAIN_BUILD.windEmitters, TERRAIN_BUILD.windEmitterCount, TERRAIN_BUILD.viewPos.xz,
                                 TERRAIN_BUILD.windVelocity, TERRAIN_BUILD.windResolution, TERRAIN_BUILD.windGridSize);

#if TESS_QUANTIZED_BOX
      oPos = clamp(oPos * geometry.invBoxScale + 0.5f, vec3(0.5f), vec3(uintBitsToFloat(0x3f7fffff)));
#endif

      // these are the vertices the template instantiation will use
      SHIO_REF_ELEM(TERRAIN_BUILD.genVertices, vert + vertexOffset) = oPos;
    }
  }
}
