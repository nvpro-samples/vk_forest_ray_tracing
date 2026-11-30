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

// terrain_blas_setup_insertion: per-BLAS cluster slot allocation
// ===============================================================
//
// Bridge between CLAS template instantiation and the per-instance BLAS
// build. The tessellation passes (the LOD tilings and terrain_triangle_split)
// atomically incremented blasBuildInfos[i].clusterReferencesCount as they
// emitted clusters. This kernel hands each BLAS a contiguous slice of the
// shared blasClusterAddresses pool with one atomicAdd (the
// slice order is not deterministic), and resets the per-BLAS counter to
// zero so terrain_blas_clusters_insert can re-increment it as it fills
// the slice with CLAS addresses.
//
// Dispatch shape: 1D, BLAS_BUILD_SETUP_WORKGROUP = 64 threads, one
// thread per BLAS instance.
//
// Reads:  build.blasBuildInfos[i].clusterReferencesCount.
// Writes: build.blasBuildInfos[i].clusterReferences (start pointer),
//         resets clusterReferencesCount to 0.
// Consumed by: terrain_blas_clusters_insert (which fills the slices)
// and the indirect BLAS build (which uses the start pointer + filled
// count).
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
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#include "renderer/render_shaderio.h"
// Heap-only pipeline.  See terrain_shaderio.h for the central
// definitions.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

layout(local_size_x = BLAS_BUILD_SETUP_WORKGROUP) in;

void main()
{
  uint32_t instanceID = gl_GlobalInvocationID.x;

  if(instanceID < TERRAIN_BUILD.numInstances)
  {
    uint32_t referencesCount  = SHIO_REF_ELEM(TERRAIN_BUILD.blasBuildInfos, instanceID).clusterReferencesCount;
    uint32_t referencesOffset = atomicAdd(TERRAIN_BUILD_RW.blasClusterCounter, referencesCount);
    // reset count for insertion pass
    SHIO_REF_ELEM(TERRAIN_BUILD.blasBuildInfos, instanceID).clusterReferencesCount  = 0;
    SHIO_REF_ELEM(TERRAIN_BUILD.blasBuildInfos, instanceID).clusterReferencesStride = 8;
    SHIO_REF_ELEM(TERRAIN_BUILD.blasBuildInfos, instanceID).clusterReferences =
        SHIO_REF_ADDR_OFFSET(TERRAIN_BUILD_RW.blasClusterAddresses, referencesOffset * 8);
  }
}
