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

// terrain_coarse_lod: coarse-tile tessellation factor selection
// =============================================================
//
// First terrain pipeline pass. Walks every coarse tile (8x8 grid cells) and
// decides whether it can be drawn on the coarse-fast path (all edges at most
// TESS_FINE_CELL_FINE_FACTOR: one quad grid over the whole tile, split into
// up to 16 clusters), or whether it needs to be promoted to a fine tile for
// further work in terrain_fine_lod.
//
// Per coarse tile, distributes the 4 edges (8 vertices each) across the
// 32 lanes of one subgroup, computes the tessellation factor for every
// adjacent vertex pair, and reduces them per-edge with a clustered add.
// Edges whose every segment is at most the fine-cell factor get snapped to the next
// power-of-two count and tagged with bit 31 (the "snapped" sentinel), so a
// tile promoted to fine inherits the snapped counts as minEdgeSegments.
//
// Dispatch shape: 1D, local_size_x = SUBGROUP_SIZE * COARSE_BATCH_SIZE;
// one subgroup per coarse tile, COARSE_BATCH_SIZE subgroups per
// workgroup. coarseID >= geometry.coarseTileCount lanes early-out.
//
// Reads:  TerrainGeometry (tileCount, instance grid), terrainHeightMap
//         (via terrainWorldPosition), build.viewPos / viewProjMatrix
//         (distance and frustum factors).
// Writes: the quad-cluster instantiation records (tempInstantiations etc.)
//         via terrainSubgroupAppendQuadClusters (for the coarse-only path),
//         TerrainBuilding.fineTiles + fineTileCounter for tiles that
//         need fine LOD work.
// Consumed by: terrain_fine_lod (operates on the fineTiles list) and
// the quad/triangle CLAS instantiation that follows.
//
// LOD/cluster pipeline order (terrain side):
//   coarse_lod -> fine_lod -> [triangle_split] -> {quad,triangle}_instantiate ->
//   blas_setup_insertion -> blas_clusters_insert -> BLAS build ->
//   write_instances. See terrain_triangle_split / terrain_blas_* shader
//   headers for the LOD-driven split / cluster-insert / BLAS-rebuild
//   handoff.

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

#extension GL_NV_shader_subgroup_partitioned : require

#include "renderer/render_shaderio.h"
// Heap-only pipeline.  See terrain_shaderio.h for the central
// definitions of `TERRAIN_VIEW`, `TERRAIN_READBACK`, `TERRAIN_GEOMETRIES`,
// `TERRAIN_BUILD`, `TERRAIN_BUILD_RW`, `TERRAIN_TESS_TABLE`,
// `TERRAIN_HEIGHT_MAP`, `TERRAIN_MATERIAL_MAP`, `WATER_SURFACE_HEIGHT_MAP`
// and `MAT_EVAL_TEXTURE`.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

layout(local_size_x = SUBGROUP_SIZE * COARSE_BATCH_SIZE) in;

#define TESSELLATION_IMPLEMENTATION

#include "terrain/terrain_tessellation.h"
#include "terrain/terrain_tilings.h"

const uint32_t SUBGROUP_COUNT = COARSE_BATCH_SIZE;

void main()
{
  uint32_t        laneID     = gl_SubgroupInvocationID;
  uint32_t        coarseID   = gl_WorkGroupID.x * SUBGROUP_COUNT + gl_SubgroupID;
  uint32_t        geometryID = 0;
  TerrainGeometry geometry   = TERRAIN_GEOMETRIES[geometryID];

  // Walk-mode ground probe: the CPU walk physics only has the smooth heightmap, while
  // the player stands on the displaced tessellated surface. One lane re-runs the
  // terrain_quad_instantiate vertex math at the camera's XZ into the readback.
  if(gl_GlobalInvocationID.x == 0)
  {
    // terrainWorldPosition adds instanceOffset on the way out, so undo it to
    // get back to the physical space the heightmap and material map are in.
    vec2 probeXZ  = TERRAIN_BUILD.viewPos.xz - geometry.instanceOffset;
    vec3 probePos = vec3(probeXZ.x, 0.0, probeXZ.y);
    probePos.y    = terrainSampleHeightMap(probeXZ, geometry.physicalToTexture, geometry.heightScale);

    vec3  probeNormal = terrainNormalFromHeightAtWorldPos(probeXZ, geometry.physicalToTexture, geometry.heightScale);
    float probeDisp =
        terrainSampleTriplanarDisplacementMultiForGeometry(probePos, probeNormal, geometry.physicalToTexture, geometryID);

    // The vertex path displaces along the normal (oPos += normal * disp), so
    // only the vertical component of that raises the surface under the feet.
    // Deliberately NOT clamped to the water level. This probe is what the player
    // stands on, and someone wading through a pond stands on its bed -- clamping
    // it here would put them on the surface instead. The clamp belongs to the
    // rendered geometry, not to the collision height.
    TERRAIN_READBACK.probeGroundY     = probePos.y + probeNormal.y * probeDisp;
    TERRAIN_READBACK.probeXZ          = TERRAIN_BUILD.viewPos.xz;
    TERRAIN_READBACK.probeGroundValid = 1;
  }

  if(coarseID >= geometry.coarseTileCount)
    return;

  // convert coarse ID to tile coordinates.
  ivec2 tilePos     = ivec2(coarseID % geometry.tileCount.x, coarseID / geometry.tileCount.x);
  ivec2 gridBasePos = tilePos * TESS_TILE_SIZE;

  uvec2    instancePos = tilePos / geometry.instanceStride;
  uint32_t instanceID  = instancePos.x + instancePos.y * geometry.instanceCount.x;

  // distribute 4 edges each with 8 vertices of the tile across the warp.
  const ivec2 basePos[4] = ivec2[](ivec2(0, 0), ivec2(8, 0), ivec2(8, 8), ivec2(0, 8));

  const ivec2 baseShift[4] = ivec2[](ivec2(1, 0), ivec2(0, 1), ivec2(-1, 0), ivec2(0, -1));

  uint32_t edgeID   = laneID / 8;
  int32_t  vertexID = int32_t(laneID) % 8;
  ivec2    edgePos  = (basePos[edgeID] + baseShift[edgeID] * vertexID);

  vec2 gridPos   = vec2(gridBasePos + edgePos);
  vec3 worldPosA = terrainWorldPosition(gridPos, geometry);

  float viewDistanceA  = terrainViewDistance(worldPosA);
  float frustumFactorA = terrainFrustumFactor(worldPosA);

  // compute distance between consecutive vertices on the perimeter of the tile, with wrap around to first vertex of warp
  vec3  worldPosB      = subgroupShuffle(worldPosA, (laneID + 1) % SUBGROUP_SIZE);
  float viewDistanceB  = subgroupShuffle(viewDistanceA, (laneID + 1) % SUBGROUP_SIZE);
  float frustumFactorB = subgroupShuffle(frustumFactorA, (laneID + 1) % SUBGROUP_SIZE);

  float edgeLength = length(worldPosA - worldPosB);

  // compute tessellation factor
  float tessFactor =
      terrainTessFactor(edgeLength, min(viewDistanceA, viewDistanceB), max(frustumFactorA, frustumFactorB), 1.0, true);
  tessFactor = floor(tessFactor);

  uvec4 voteBelowFineFactor = subgroupBallot(tessFactor <= TESS_FINE_CELL_FINE_FACTOR);

  // Only the first lane of each 8-lane edge (laneID 0, 8, 16, 24) holds a
  // meaningful edgeSumUI; the shuffles below read exactly those lanes.
  float    edgeSum = subgroupClusteredAdd(tessFactor, 8);
  uint32_t edgeSumUI;
  // check if all 8 bits starting at laneID are set in voteBelowFineFactor
  if(((voteBelowFineFactor.x >> laneID) & 0xFF) == 0xFF)
  {
    // snap edgeSum up to the next power of two
    edgeSumUI = uint32_t(pow(2.0, ceil(log2(edgeSum)))) | (1u << 31);
  }
  else
  {
    edgeSumUI = uint32_t(edgeSum);
  }
  bool coarseTessellation = subgroupBallotBitCount(voteBelowFineFactor) == SUBGROUP_SIZE;

  uvec4   edgeSegments32 = uvec4(subgroupShuffle(edgeSumUI, 0u), subgroupShuffle(edgeSumUI, 8u),
                                 subgroupShuffle(edgeSumUI, 16u), subgroupShuffle(edgeSumUI, 24u));
  u16vec4 edgeSegments   = u16vec4(edgeSegments32 & 0x7FFFFFFFu);

  if(coarseTessellation)
  {
    if(laneID < CELL_N_LANES)
    {
      terrainSubgroupAppendQuadClusters(laneID, laneID, CELL_N_LANES - 1, edgeSegments, coarseID * TESS_TILE_CELLS,
                                        u16vec2(gridBasePos), u8vec2(TESS_TILE_SIZE), instanceID);
    }
  }
  else
  {
    if(laneID == 0)
    {
      uint32_t fineTileIndex = atomicAdd(TERRAIN_BUILD_RW.fineTileCounter, 1);
      if(fineTileIndex < MAX_FINE_TILES)
      {
        TerrainFineTile fineTile;
        uvec4           edgeSegmentSnapped = edgeSegments32 >> 31;
        fineTile.minEdgeSegments           = max(u8vec4(1), u8vec4((edgeSegments * edgeSegmentSnapped) / 8));
        fineTile.coarseTileIndex           = coarseID;
        SHIO_REF_ELEM(TERRAIN_BUILD.fineTiles, fineTileIndex) = fineTile;
      }
    }
  }
}