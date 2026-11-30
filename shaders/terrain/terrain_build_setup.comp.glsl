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

// terrain_build_setup: clamp counters and prime indirect dispatches
// =================================================================
//
// Tiny housekeeping shader (one workgroup with one thread). The
// host launches one dispatch per BUILD_SETUP_* value (FINE_LOD,
// QUAD_INSTANTIATE, TRIANGLE_INSTANTIATE, STATS) between the major
// passes to:
//
//   * clamp the atomic counters of the previous pass (e.g. fineTileCounter,
//     splitWriteCounter) to their pool sizes and reset genClusterCounter to
//     the accepted cluster count,
//   * mirror the clamped counts into the dispatchIndirect commands
//     consumed by terrain_fine_lod / terrain_*_instantiate /
//     terrain_blas_clusters_insert, and
//   * copy the final counts into the readback for the host.
//
// Dispatch shape: 1D, local_size = 1, gridX = 1; the actual operation
// is selected with the push constant pc.terrain.buildSetup (BUILD_SETUP_*).
//
// Reads:  build.* atomic counters from previous passes.
// Writes: buildRW.dispatch* indirect commands, readback counters.
// Consumed by: vkCmdDispatchIndirect for terrain_fine_lod,
// terrain_{quad,triangle}_instantiate and terrain_blas_clusters_insert;
// terrain_triangle_split is a direct persistent dispatch that reads the
// split counters.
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

#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#include "renderer/render_shaderio.h"
// TERRAIN_HEAP_PIPELINE activates the heap+BDA interface block in
// terrain_shaderio.h.  All bindings are sourced from the push constant
// `pc.terrain.*` fields the header sets up; the buffer aliases
// (`TERRAIN_VIEW`, `TERRAIN_READBACK`, `TERRAIN_GEOMETRIES`, `TERRAIN_BUILD`,
// `TERRAIN_BUILD_RW`, `TERRAIN_TESS_TABLE`) and the push selector
// `pc.terrain.buildSetup` are provided centrally.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

layout(local_size_x = 1) in;

void main()
{
  if(pc.terrain.buildSetup == BUILD_SETUP_FINE_LOD)
  {
    uint32_t fineTileCount              = TERRAIN_BUILD.fineTileCounter;
    TERRAIN_READBACK.numFineTiles       = fineTileCount;
    fineTileCount                       = min(fineTileCount, MAX_FINE_TILES);

    TERRAIN_BUILD_RW.dispatchFineLod.gridX = fineTileCount;
    TERRAIN_BUILD_RW.dispatchFineLod.gridY = 1;
    TERRAIN_BUILD_RW.dispatchFineLod.gridZ = 1;

    TERRAIN_BUILD_RW.fineTileCounter = fineTileCount;
  }
  else if(pc.terrain.buildSetup == BUILD_SETUP_QUAD_INSTANTIATE)
  {
    TERRAIN_READBACK.numGenClusters    = TERRAIN_BUILD.genClusterCounter;
    uint32_t clusterCount              = TERRAIN_BUILD.actualClusterCounter;
    TERRAIN_READBACK.numActualClusters = clusterCount;

#if TESS_USE_TRIANGLE_SPLITTING
    uint32_t splitRequests = TERRAIN_BUILD_RW.splitWriteCounter;
    uint32_t splitCount    = min(splitRequests, MAX_SPLIT_TRIANGLES);
    // The fine LOD requests dropped past the split stack; the triangle setup
    // adds the stack's final count, so an overflow reaches the readback.
    TERRAIN_READBACK.numSplitTriangles = splitRequests - splitCount;

    // prepare triangle splitting
    TERRAIN_BUILD_RW.splitTriangleCounter = int32_t(splitCount);
    TERRAIN_BUILD_RW.splitWriteCounter    = splitCount;
    TERRAIN_BUILD_RW.splitReadCounter     = 0;
#else
    // clas insertion
    TERRAIN_BUILD_RW.dispatchBlasTempInsert.gridX = (clusterCount + CLUSTER_BLAS_INSERT_WORKGROUP - 1) / CLUSTER_BLAS_INSERT_WORKGROUP;
    TERRAIN_BUILD_RW.dispatchBlasTempInsert.gridY = 1;
    TERRAIN_BUILD_RW.dispatchBlasTempInsert.gridZ = 1;
#endif

    // quad cluster generation
    TERRAIN_BUILD_RW.dispatchQuadInstantiate.gridX = (clusterCount + QUAD_INSTANTIATE_BATCHSIZE - 1) / QUAD_INSTANTIATE_BATCHSIZE;
    TERRAIN_BUILD_RW.dispatchQuadInstantiate.gridY = 1;
    TERRAIN_BUILD_RW.dispatchQuadInstantiate.gridZ = 1;

    TERRAIN_BUILD_RW.genClusterCounter = clusterCount;
    TERRAIN_BUILD_RW.quadClusterCount  = clusterCount;
  }
  else if(pc.terrain.buildSetup == BUILD_SETUP_TRIANGLE_INSTANTIATE)
  {
    // The quad setup reset genClusterCounter to the accepted quad clusters: add
    // only the split requests to the quad requests it read back, so clusters the
    // pool rejected still count toward the overflow check.
    TERRAIN_READBACK.numGenClusters += TERRAIN_BUILD.genClusterCounter - TERRAIN_BUILD.quadClusterCount;
    uint32_t clusterCount              = TERRAIN_BUILD.actualClusterCounter;
    TERRAIN_READBACK.numActualClusters = clusterCount;

    uint32_t triangleClusterCount         = clusterCount - TERRAIN_BUILD.quadClusterCount;
    TERRAIN_BUILD_RW.triangleClusterCount = triangleClusterCount;

    // triangle cluster generation
    TERRAIN_BUILD_RW.dispatchTriangleInstantiate.gridX =
        (triangleClusterCount + TRIANGLE_INSTANTIATE_BATCHSIZE - 1) / TRIANGLE_INSTANTIATE_BATCHSIZE;
    TERRAIN_BUILD_RW.dispatchTriangleInstantiate.gridY = 1;
    TERRAIN_BUILD_RW.dispatchTriangleInstantiate.gridZ = 1;

    TERRAIN_BUILD_RW.dispatchBlasTempInsert.gridX = (clusterCount + CLUSTER_BLAS_INSERT_WORKGROUP - 1) / CLUSTER_BLAS_INSERT_WORKGROUP;
    TERRAIN_BUILD_RW.dispatchBlasTempInsert.gridY = 1;
    TERRAIN_BUILD_RW.dispatchBlasTempInsert.gridZ = 1;

    TERRAIN_BUILD_RW.genClusterCounter = clusterCount;

    TERRAIN_READBACK.numGenVertices      = TERRAIN_BUILD.genVertexCounter;
    TERRAIN_READBACK.numGenClasData      = TERRAIN_BUILD.genClusterDataCounter;
    TERRAIN_READBACK.numTriangleClusters = triangleClusterCount;
    TERRAIN_READBACK.numSplitTriangles += TERRAIN_BUILD_RW.splitWriteCounter;
  }
  else if(pc.terrain.buildSetup == BUILD_SETUP_STATS)
  {
    TERRAIN_READBACK.numGenVertices = TERRAIN_BUILD.genVertexCounter;
    TERRAIN_READBACK.numGenClasData = TERRAIN_BUILD.genClusterDataCounter;
  }
}