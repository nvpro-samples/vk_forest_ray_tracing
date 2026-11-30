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

// Cluster acceleration-structure builders for ForestVk.
// Two free functions, declared in forest_vk.hpp, that turn the host-side
// plant geometries into VkClusterAccelerationStructure (NV) data:
//
//   * buildGeometryTriangleClusters
//       Splits each cluster geometry into meshlets via meshoptimizer
//       (meshopt_buildMeshletsSpatial), uploads compacted per-cluster
//       vertex/index buffers, fills VkClusterAccelerationStructure-
//       TriangleClusterInputNV + per-cluster build infos, queries
//       per-cluster sizes, allocates storage, builds the clusters, and
//       records the host-assigned destination addresses of all clusters
//       per geometry into outClusterAddresses.
//
//   * buildGeometryClusterBlas
//       For every merged-cluster geometry, gathers the triangle-cluster
//       addresses produced by the previous step and builds one cluster BLAS
//       (CBLAS) per merged geometry, all in a single indirect
//       BUILD_CLUSTERS_BOTTOM_LEVEL call.
//
// Together they form the geometry-level cluster path that ForestVk::init
// uses for cluster plant elements (hero elements use the regular BLAS path in
// forest_vk_accel.cpp).  Both are free functions with no file-scope state;
// they write their results into ForestVk (m_elementGeometries,
// m_elementAccelerationStructures, m_clusterBlasData) and the caller's Geometry rows.
//
// Both entry points are decomposed into a slim orchestrator plus a sequence
// of phase helpers (anonymous namespaces below) that thread state through a
// build context: TriangleClusterBuildContext for the per-geometry triangle-
// cluster build, ClusterBlasBuildContext for the batched cluster-BLAS build.
// See the docstrings on each helper for its read/write contract.

#include <glm/gtc/packing.hpp>
#include <meshoptimizer.h>

#include "forest_vk.hpp"
#include "app_common.hpp"  // envFlagSet
#include "shaders/terrain/stamp_utils.h"

#if defined(VKFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG) || defined(VKFOREST_ENABLE_CLUSTER_BLAS_SIZE_REGRESSION_LOG)
#include <Eigen/Dense>
#include "nvutils/logger.hpp"
#endif

namespace {

// Scratch and destination alignments of the CLAS and cluster-BLAS builds.
VkPhysicalDeviceClusterAccelerationStructurePropertiesNV queryClusterProperties(const Resources& res)
{
  VkPhysicalDeviceClusterAccelerationStructurePropertiesNV clusterProps{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV};
  VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props2.pNext = &clusterProps;
  vkGetPhysicalDeviceProperties2(res.allocator->getPhysicalDevice(), &props2);
  return clusterProps;
}

// Triangle-key lookup primitives. The key is the sorted triple of vertex
// indices so that any winding/permutation of the same triangle hashes to
// the same bucket. Used for both the OMM-index resolve and the
// per-triangle-material resolve in the cluster CPU build phase.
struct TriKey
{
  uint32_t a, b, c;
  bool     operator==(const TriKey& o) const { return a == o.a && b == o.b && c == o.c; }
};

struct TriKeyHash
{
  size_t operator()(const TriKey& k) const
  {
    // simple mix
    uint64_t h = (uint64_t)k.a * 0x9E3779B185EBCA87ull ^ (uint64_t)k.b + 0xC2B2AE3D27D4EB4Full ^ (uint64_t)k.c * 0x165667B19E3779F9ull;
    return (size_t)(h ^ (h >> 32));
  }
};

// Sort the three vertex indices in ascending order so any triangle
// permutation maps to the same TriKey.
TriKey makeTriKey(uint32_t i0, uint32_t i1, uint32_t i2)
{
  if(i0 > i1)
    std::swap(i0, i1);
  if(i1 > i2)
    std::swap(i1, i2);
  if(i0 > i1)
    std::swap(i0, i1);
  return TriKey{i0, i1, i2};
}

// Per-geometry calibration sample for the optional element-buffer memory
// regression, consumed by logTriangleClusterRegression() (compiled only under
// the VKFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG build define).
struct RegressionSample
{
  double ommTriangles;
  double nonOmmTriangles;
  double nonOmmVertices;
  double ommVertices;
  double totalElementBytes;
};

// Cross-phase scratch state for buildGeometryTriangleClusters' per-geometry
// pass; lives for one geometry iteration.
struct TriangleClusterBuildContext
{
  // ---- inputs (non-owning) ----
  const forestgen::PlantElementGeometry* geom = nullptr;

  // ---- meshlet decomposition (CPU) ----
  std::unordered_map<TriKey, uint32_t, TriKeyHash> triToIndex;
  std::vector<glm::vec3>                           positions;
  std::vector<uint32_t>                            meshlet_vertices;
  std::vector<uint8_t>                             meshlet_triangles;
  std::vector<meshopt_Meshlet>                     meshlets;
  size_t                                           meshlet_count = 0;

  // ---- per-cluster CPU-side compacted arrays ----
  std::vector<scene_shaderio::VertexPosition>       clusterPositions;
  std::vector<scene_shaderio::VertexTexcoordNormal> clusterTexcoordNormals;  // non-OMM vertices only
  std::vector<uint8_t>                              clusterIndices;
  std::vector<uint32_t>                             clusterOmmIndicesConcat;
  std::vector<uint32_t>                             clusterPerTriMatConcat;
  std::vector<uint32_t>                             clusterVertexOffsets;
  std::vector<uint32_t>                             clusterTexcoordOffsets;
  std::vector<uint32_t>                             clusterIndexOffsets;
  std::vector<uint32_t>                             clusterOmmIndexOffsets;
  std::vector<uint32_t>                             clusterPerTriMatOffsets;
  std::vector<uint32_t>                             clusterVertexCounts;
  std::vector<uint32_t>                             clusterNonOmmVertexCounts;
  std::vector<uint32_t>                             clusterTriangleCounts;

  // ---- per-geometry aggregates ----
  uint32_t maxClusterVertexCount   = 0;
  uint32_t maxClusterTriangleCount = 0;
  uint64_t totalVertexCount        = 0;
  uint64_t totalTriangleCount      = 0;

  // ---- GPU buffers (some are persisted into ForestVk, others freed at end) ----
  nvvk::BufferTyped<scene_shaderio::VertexPosition>                           positionBuffer;
  nvvk::BufferTyped<scene_shaderio::VertexTexcoordNormal>                     texcoordNormalBuffer;
  nvvk::BufferTyped<uint8_t>                                                  indexBuffer;
  nvvk::BufferTyped<uint32_t>                                                 ommIndexBuffer;
  nvvk::BufferTyped<uint32_t>                                                 perTriMatBuffer;
  bool                                                                        hasPerTriMat = false;
  nvvk::BufferTyped<VkClusterAccelerationStructureBuildTriangleClusterInfoNV> buildInfosHost;
  nvvk::BufferTyped<uint32_t>                                                 buildInfosCountHost;
  nvvk::BufferTyped<uint32_t>                                                 buildSizesHost;
  nvvk::BufferTyped<uint64_t>                                                 buildAddressesHost;
  nvvk::Buffer                                                                scratchTemp;
  nvvk::Buffer                                                                implicitDataTemp;
  nvvk::Buffer                                                                deviceAddresses;
  nvvk::Buffer                                                                clustersBuffer;

  // CRITICAL lifetime: inputInfo.opInput.pTriangleClusters = &triangleInput.
  // Keep the two together; ctx outlives all dispatches that read inputInfo.
  VkClusterAccelerationStructureTriangleClusterInputNV triangleInput{};
  VkClusterAccelerationStructureInputInfoNV            inputInfo{};
};

// Build the (sorted-vertex-triple) -> triangle-index lookup once per geometry.
// Used downstream to map a meshlet triangle back to its source triangle for
// OMM-index and per-triangle-material resolution.
void buildTriToIndex(const forestgen::PlantElementGeometry& geom, std::unordered_map<TriKey, uint32_t, TriKeyHash>& out)
{
  out.clear();
  out.reserve(geom.triangles.size() * 2);
  for(uint32_t ti = 0; ti < geom.triangles.size(); ++ti)
  {
    const glm::uvec3& t = geom.triangles[ti];
    out.emplace(makeTriKey(t.x, t.y, t.z), ti);
  }
}

// Run meshopt_buildMeshletsSpatial on the geometry and trim auxiliary arrays
// to actual sizes. Returns false if the meshlet builder produced 0 clusters
// (in which case the per-geometry iteration should be skipped).
bool generateMeshlets(TriangleClusterBuildContext& ctx)
{
  const forestgen::PlantElementGeometry& geom = *ctx.geom;

  ctx.positions.resize(geom.vertices.size());
  for(size_t v = 0; v < geom.vertices.size(); ++v)
    ctx.positions[v] = geom.vertices[v].position;

  std::vector<uint32_t> indices;
  indices.reserve(geom.triangles.size() * 3);
  for(const glm::uvec3& t : geom.triangles)
  {
    indices.push_back(t.x);
    indices.push_back(t.y);
    indices.push_back(t.z);
  }

  const size_t max_vertices  = 128u;
  const size_t min_triangles = std::min<size_t>(32u, geom.triangles.size());
  const size_t max_triangles = 256u;
  const float  fill_weight   = 0.5f;  // balance fill vs SAH

  const size_t max_meshlets = meshopt_buildMeshletsBound(indices.size(), max_vertices, min_triangles);

  ctx.meshlets.assign(max_meshlets, meshopt_Meshlet{});
  ctx.meshlet_vertices.assign(indices.size(), 0u);
  ctx.meshlet_triangles.assign(indices.size(), uint8_t(0));

  ctx.meshlet_count =
      meshopt_buildMeshletsSpatial(ctx.meshlets.data(), ctx.meshlet_vertices.data(), ctx.meshlet_triangles.data(),
                                   indices.data(), indices.size(), &ctx.positions[0].x, ctx.positions.size(),
                                   sizeof(glm::vec3), max_vertices, min_triangles, max_triangles, fill_weight);

  if(ctx.meshlet_count)
  {
    const meshopt_Meshlet& last = ctx.meshlets[ctx.meshlet_count - 1];
    ctx.meshlet_vertices.resize(last.vertex_offset + last.vertex_count);
    ctx.meshlet_triangles.resize(last.triangle_offset + last.triangle_count * 3);
  }
  ctx.meshlets.resize(ctx.meshlet_count);

  return ctx.meshlet_count != 0;
}

// Emit the per-cluster CPU arrays for a single meshlet: partition vertices
// into non-OMM-then-OMM ordering, emit positions + (non-OMM only) texcoord/
// normals, then walk triangles to emit 8-bit indices and (optional) OMM
// indices and per-triangle material indices. Mutates ctx.meshlet_vertices
// in place to match the new vertex ordering.
void emitOneCluster(TriangleClusterBuildContext& ctx, uint32_t baseMaterialIndex, size_t mi)
{
  const meshopt_Meshlet&                 m    = ctx.meshlets[mi];
  const forestgen::PlantElementGeometry& geom = *ctx.geom;

  ctx.clusterVertexOffsets[mi]    = uint32_t(ctx.clusterPositions.size());
  ctx.clusterTexcoordOffsets[mi]  = uint32_t(ctx.clusterTexcoordNormals.size());
  ctx.clusterIndexOffsets[mi]     = uint32_t(ctx.clusterIndices.size());
  ctx.clusterOmmIndexOffsets[mi]  = uint32_t(ctx.clusterOmmIndicesConcat.size());
  ctx.clusterPerTriMatOffsets[mi] = uint32_t(ctx.clusterPerTriMatConcat.size());
  ctx.clusterVertexCounts[mi]     = m.vertex_count;
  ctx.clusterTriangleCounts[mi]   = m.triangle_count;

  ctx.maxClusterVertexCount   = std::max(ctx.maxClusterVertexCount, uint32_t(m.vertex_count));
  ctx.maxClusterTriangleCount = std::max(ctx.maxClusterTriangleCount, uint32_t(m.triangle_count));
  ctx.totalVertexCount += m.vertex_count;
  ctx.totalTriangleCount += m.triangle_count;

  // Partition vertices: non-OMM first (orig < geom.numNonOMMVertices), OMM last
  std::vector<uint8_t>  localIndexMap(m.vertex_count);  // oldLocal -> newLocal
  uint32_t              numOmmVertices    = 0;
  uint32_t              numNonOmmVertices = 0;
  std::vector<uint32_t> localVertices(m.vertex_count);  // newLocal -> orig
  for(uint32_t v = 0; v < m.vertex_count; ++v)
  {
    uint32_t orig = ctx.meshlet_vertices[m.vertex_offset + v];
    if(orig < geom.numNonOMMVertices)
      localIndexMap[v] = numNonOmmVertices++;
    else
      localIndexMap[v] = m.vertex_count - (++numOmmVertices);
    localVertices[localIndexMap[v]] = orig;
  }
  for(uint32_t v = 0; v < m.vertex_count; ++v)
    ctx.meshlet_vertices[m.vertex_offset + v] = localVertices[v];

  for(uint32_t v = 0; v < m.vertex_count; ++v)
  {
    uint32_t                       orig = ctx.meshlet_vertices[m.vertex_offset + v];
    scene_shaderio::VertexPosition vp{};
    vp.position = ctx.positions[orig];
    ctx.clusterPositions.push_back(vp);
    if(orig < geom.numNonOMMVertices)
    {
      scene_shaderio::VertexTexcoordNormal vtn{};
      vtn.octantNormal = geom.vertices[orig].octantNormal;
      // Same half2 packing as convertGeometryAOStoSOA and the glTF path.
      vtn.texCoords = glm::packHalf2x16(geom.vertices[orig].texCoord);
      ctx.clusterTexcoordNormals.push_back(vtn);
    }
  }
  ctx.clusterNonOmmVertexCounts[mi] = numNonOmmVertices;

  const bool     needsSourceTriangle = !geom.ommIndices.empty() || !geom.perTriangleMaterialId.empty();
  const uint8_t* triBegin            = &ctx.meshlet_triangles[m.triangle_offset];
  const size_t   triCount            = size_t(m.triangle_count);
  for(size_t t = 0; t < triCount; ++t)
  {
    uint8_t a = localIndexMap[triBegin[t * 3 + 0]];
    uint8_t b = localIndexMap[triBegin[t * 3 + 1]];
    uint8_t c = localIndexMap[triBegin[t * 3 + 2]];
    ctx.clusterIndices.push_back(a);
    ctx.clusterIndices.push_back(b);
    ctx.clusterIndices.push_back(c);

    // Source triangle of this meshlet triangle (~0u when the lookup fails); it
    // resolves the OMM index and the per-triangle material.
    uint32_t sourceTriIndex = ~0u;
    if(needsSourceTriangle)
    {
      uint32_t oa = ctx.meshlet_vertices[m.vertex_offset + a];
      uint32_t ob = ctx.meshlet_vertices[m.vertex_offset + b];
      uint32_t oc = ctx.meshlet_vertices[m.vertex_offset + c];
      auto     it = ctx.triToIndex.find(makeTriKey(oa, ob, oc));
      if(it != ctx.triToIndex.end())
        sourceTriIndex = it->second;
    }

    if(!geom.ommIndices.empty())
    {
      uint32_t ommIdx = ~0u;
      if(sourceTriIndex < geom.ommIndices.size())
        ommIdx = geom.ommIndices[sourceTriIndex];
      ctx.clusterOmmIndicesConcat.push_back(ommIdx);
    }

    if(!geom.perTriangleMaterialId.empty())
    {
      uint32_t matIdxU32 = ~0u;
      if(sourceTriIndex < geom.perTriangleMaterialId.size())
      {
        int32_t materialIndex = int32_t(geom.perTriangleMaterialId[sourceTriIndex]);
        if(materialIndex >= 0)
          materialIndex += int32_t(baseMaterialIndex);
        matIdxU32 = uint32_t(materialIndex);
      }
      ctx.clusterPerTriMatConcat.push_back(matIdxU32);
    }
  }
}

// Pre-size all per-cluster CPU arrays then emit each cluster's payload.
// After this returns, ctx.cluster*/totals are fully populated and ready
// for upload.
void buildClusterCpuArrays(TriangleClusterBuildContext& ctx, uint32_t baseMaterialIndex)
{
  const size_t triReserve = ctx.geom->triangles.size() * 3;
  ctx.clusterPositions.reserve(triReserve);
  ctx.clusterTexcoordNormals.reserve(triReserve);
  ctx.clusterIndices.reserve(triReserve);
  ctx.clusterOmmIndicesConcat.reserve(triReserve);

  ctx.clusterVertexOffsets.assign(ctx.meshlet_count, 0u);
  ctx.clusterTexcoordOffsets.assign(ctx.meshlet_count, 0u);
  ctx.clusterIndexOffsets.assign(ctx.meshlet_count, 0u);
  ctx.clusterOmmIndexOffsets.assign(ctx.meshlet_count, 0u);
  ctx.clusterPerTriMatOffsets.assign(ctx.meshlet_count, 0u);
  ctx.clusterVertexCounts.assign(ctx.meshlet_count, 0u);
  ctx.clusterNonOmmVertexCounts.assign(ctx.meshlet_count, 0u);
  ctx.clusterTriangleCounts.assign(ctx.meshlet_count, 0u);

  for(size_t mi = 0; mi < ctx.meshlet_count; ++mi)
    emitOneCluster(ctx, baseMaterialIndex, mi);
}

// Allocate the device buffers backing the compacted per-cluster CPU arrays
// and upload them with one finishUploads. Sets ctx.hasPerTriMat for
// downstream Geometry-row publishing.
void uploadClusterBuffers(Resources& res, TriangleClusterBuildContext& ctx)
{
  NVVK_CHECK(res.allocator->createBuffer(
      ctx.positionBuffer, sizeof(scene_shaderio::VertexPosition) * ctx.clusterPositions.size(),
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));

  if(!ctx.clusterTexcoordNormals.empty())
  {
    NVVK_CHECK(res.allocator->createBuffer(ctx.texcoordNormalBuffer,
                                           sizeof(scene_shaderio::VertexTexcoordNormal) * ctx.clusterTexcoordNormals.size(),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
  }

  NVVK_CHECK(res.allocator->createBuffer(ctx.indexBuffer, sizeof(uint8_t) * ctx.clusterIndices.size(),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));

  if(!ctx.clusterOmmIndicesConcat.empty())
  {
    NVVK_CHECK(res.allocator->createBuffer(ctx.ommIndexBuffer, sizeof(uint32_t) * ctx.clusterOmmIndicesConcat.size(),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                               | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  }

  ctx.hasPerTriMat = !ctx.clusterPerTriMatConcat.empty();
  if(ctx.hasPerTriMat)
  {
    NVVK_CHECK(res.allocator->createBuffer(ctx.perTriMatBuffer, sizeof(uint32_t) * ctx.clusterPerTriMatConcat.size(),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
  }

  NVVK_CHECK(res.uploader->appendBuffer(ctx.positionBuffer, 0, std::span(ctx.clusterPositions)));
  if(ctx.texcoordNormalBuffer.buffer)
    NVVK_CHECK(res.uploader->appendBuffer(ctx.texcoordNormalBuffer, 0, std::span(ctx.clusterTexcoordNormals)));
  NVVK_CHECK(res.uploader->appendBuffer(ctx.indexBuffer, 0, std::span(ctx.clusterIndices)));
  if(ctx.ommIndexBuffer.buffer)
    NVVK_CHECK(res.uploader->appendBuffer(ctx.ommIndexBuffer, 0, std::span(ctx.clusterOmmIndicesConcat)));
  if(ctx.perTriMatBuffer.buffer)
    NVVK_CHECK(res.uploader->appendBuffer(ctx.perTriMatBuffer, 0, std::span(ctx.clusterPerTriMatConcat)));
  res.finishUploads();
}

// Allocate the host-mapped per-cluster build-info buffer and fill its rows.
// `firstClusterId` is the global cluster ID at which this geometry's clusters
// start (i.e. outGeometryAddresses.size() before any push from this geometry);
// each cluster gets clusterID = firstClusterId + c.
void fillTriangleClusterBuildInfos(Resources& res, TriangleClusterBuildContext& ctx, const ForestVk& forestVk, uint32_t firstClusterId)
{
  NVVK_CHECK(res.allocator->createBuffer(
      ctx.buildInfosHost, ctx.buildInfosHost.value_size * ctx.meshlet_count,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
      VMA_MEMORY_USAGE_CPU_ONLY, VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));

  VkClusterAccelerationStructureBuildTriangleClusterInfoNV* infos = ctx.buildInfosHost.data();
  for(uint32_t c = 0; c < ctx.meshlet_count; ++c)
  {
    VkClusterAccelerationStructureBuildTriangleClusterInfoNV& info = infos[c];
    info                                                           = {};

    info.baseGeometryIndexAndGeometryFlags.geometryIndex = 0;
    info.baseGeometryIndexAndGeometryFlags.geometryFlags = VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV;
    info.clusterID                                       = firstClusterId + c;
    info.triangleCount                                   = ctx.clusterTriangleCounts[c];
    info.indexType                                       = VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV;
    info.indexBufferStride                               = 1;
    info.indexBuffer                                     = ctx.indexBuffer.addressAt(ctx.clusterIndexOffsets[c]);
    info.vertexCount                                     = ctx.clusterVertexCounts[c];
    info.vertexBufferStride                              = uint16_t(sizeof(scene_shaderio::VertexPosition));
    info.vertexBuffer                                    = ctx.positionBuffer.addressAt(ctx.clusterVertexOffsets[c]);
    info.positionTruncateBitCount                        = 0;

    if(ctx.clusterNonOmmVertexCounts[c] < ctx.clusterVertexCounts[c])
    {
      assert(ctx.ommIndexBuffer.buffer && forestVk.m_ommBuffer.buffer);

      info.opacityMicromapIndexType         = VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_32BIT_NV;
      info.opacityMicromapIndexBufferStride = uint16_t(sizeof(uint32_t));
      info.opacityMicromapIndexBuffer       = ctx.ommIndexBuffer.addressAt(ctx.clusterOmmIndexOffsets[c]);
      info.opacityMicromapArray             = forestVk.m_ommBuffer.address;
    }
  }
}

// Populate ctx.triangleInput / ctx.inputInfo and allocate the scratch buffer
// plus the host-mapped sizes/addresses buffers used by both the
// COMPUTE_SIZES and EXPLICIT_DESTINATIONS dispatches. ctx.inputInfo stores a
// pointer into ctx.triangleInput; ctx must outlive any consumer of inputInfo.
void prepareInputInfoAndScratch(Resources& res, TriangleClusterBuildContext& ctx)
{
  ctx.triangleInput              = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV};
  ctx.triangleInput.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
  ctx.triangleInput.maxClusterTriangleCount       = ctx.maxClusterTriangleCount;
  ctx.triangleInput.maxClusterVertexCount         = ctx.maxClusterVertexCount;
  ctx.triangleInput.maxTotalTriangleCount         = uint32_t(ctx.totalTriangleCount);
  ctx.triangleInput.maxTotalVertexCount           = uint32_t(ctx.totalVertexCount);
  ctx.triangleInput.minPositionTruncateBitCount   = 0;
  ctx.triangleInput.maxClusterUniqueGeometryCount = 1;
  ctx.triangleInput.maxGeometryIndexValue         = 0;

  ctx.inputInfo                               = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
  ctx.inputInfo.maxAccelerationStructureCount = uint32_t(ctx.meshlet_count);
  ctx.inputInfo.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV;
  ctx.inputInfo.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV;
  ctx.inputInfo.opInput.pTriangleClusters     = &ctx.triangleInput;
  // ALLOW_DATA_ACCESS: the hit shaders read the vertex positions from the CLAS
  // (gl_HitTriangleVertexPositionsEXT); clusters with an opacityMicromapArray
  // need ALLOW_CLUSTER_OPACITY_MICROMAPS.
  const bool hasOmm = ctx.ommIndexBuffer.buffer != VK_NULL_HANDLE;
  ctx.inputInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR
                        | (hasOmm ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_CLUSTER_OPACITY_MICROMAPS_BIT_NV : 0);

  VkAccelerationStructureBuildSizesInfoKHR sizesInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  vkGetClusterAccelerationStructureBuildSizesNV(res.device, &ctx.inputInfo, &sizesInfo);
  // The scratch buffer also serves the COMPUTE_SIZES pass, so it takes the larger of the two queries.
  VkDeviceSize scratchSize = sizesInfo.buildScratchSize;
  {
    VkClusterAccelerationStructureInputInfoNV computeInputs = ctx.inputInfo;
    computeInputs.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_COMPUTE_SIZES_NV;
    VkAccelerationStructureBuildSizesInfoKHR computeSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetClusterAccelerationStructureBuildSizesNV(res.device, &computeInputs, &computeSizes);
    scratchSize = std::max(scratchSize, computeSizes.buildScratchSize);
  }

  NVVK_CHECK(res.allocator->createBuffer(ctx.scratchTemp, scratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                         VMA_MEMORY_USAGE_AUTO, {}, queryClusterProperties(res).clusterScratchByteAlignment));
  const VkDeviceSize implicitDataSize =
      sizesInfo.accelerationStructureSize ? sizesInfo.accelerationStructureSize : VkDeviceSize(4096);
  NVVK_CHECK(res.allocator->createBuffer(ctx.implicitDataTemp, implicitDataSize,
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));

  NVVK_CHECK(res.allocator->createBuffer(ctx.buildSizesHost, sizeof(uint32_t) * ctx.meshlet_count,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY,
                                         VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));

  NVVK_CHECK(res.allocator->createBuffer(ctx.buildInfosCountHost, sizeof(uint32_t),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                         VMA_MEMORY_USAGE_CPU_ONLY,
                                         VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));
  *ctx.buildInfosCountHost.data() = uint32_t(ctx.meshlet_count);

  NVVK_CHECK(res.allocator->createBuffer(ctx.buildAddressesHost, sizeof(uint64_t) * ctx.meshlet_count,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY,
                                         VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));
}

// Issue the COMPUTE_SIZES dispatch. Fills ctx.buildSizesHost.data()[c] with
// the exact per-cluster CLAS size required by the EXPLICIT_DESTINATIONS pass.
void runComputeSizesPass(Resources& res, const TriangleClusterBuildContext& ctx)
{
  VkClusterAccelerationStructureCommandsInfoNV cmdInfo{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
  cmdInfo.srcInfosArray.deviceAddress = ctx.buildInfosHost.address;
  cmdInfo.srcInfosArray.size          = ctx.buildInfosHost.bufferSize;
  cmdInfo.srcInfosArray.stride        = sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV);
  cmdInfo.srcInfosCount               = ctx.buildInfosCountHost.address;

  cmdInfo.dstSizesArray.deviceAddress = ctx.buildSizesHost.address;
  cmdInfo.dstSizesArray.size          = ctx.buildSizesHost.bufferSize;
  cmdInfo.dstSizesArray.stride        = sizeof(uint32_t);

  cmdInfo.dstImplicitData = ctx.implicitDataTemp.address;
  cmdInfo.scratchData     = ctx.scratchTemp.address;

  VkClusterAccelerationStructureInputInfoNV infoSizes = ctx.inputInfo;
  infoSizes.opMode                                    = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_COMPUTE_SIZES_NV;

  nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
  cmdInfo.input = infoSizes;
  vkCmdBuildClusterAccelerationStructureIndirectNV(cmd, &cmdInfo);
  cmdClusterSizesToHostBarrier(cmd);
}

// Append one scene_shaderio::Geometry row per cluster into outGeometryAddresses.
// Reads the per-cluster offsets/counts from ctx and the buffer addresses for
// positions/texcoords/indices/perTriMat.
void publishGeometryAddresses(const TriangleClusterBuildContext& ctx, std::vector<scene_shaderio::Geometry>& outGeometryAddresses)
{
  for(uint32_t c = 0; c < ctx.meshlet_count; ++c)
  {
    scene_shaderio::Geometry addresses{};
    addresses.triangleCount     = ctx.clusterTriangleCounts[c];
    addresses.vertexCount       = ctx.clusterVertexCounts[c];
    addresses.numNonOMMVertices = ctx.clusterNonOmmVertexCounts[c];
    addresses.positions         = ctx.positionBuffer.addressAt(ctx.clusterVertexOffsets[c]);
    addresses.texcoordNormals =
        ctx.clusterNonOmmVertexCounts[c] ? ctx.texcoordNormalBuffer.addressAt(ctx.clusterTexcoordOffsets[c]) : 0;
    // Cluster geometries keep their 8-bit triangle indices; the hit shaders read
    // Geometry::triangles as uint8 when gl_ClusterIDNV_ identifies a cluster hit.
    addresses.triangles = ctx.indexBuffer.addressAt(ctx.clusterIndexOffsets[c]);
    addresses.perTriangleMaterialIndex = ctx.hasPerTriMat ? ctx.perTriMatBuffer.addressAt(ctx.clusterPerTriMatOffsets[c]) : 0;

    outGeometryAddresses.push_back(addresses);
  }
}

// Sum the per-cluster sizes returned by COMPUTE_SIZES, allocate the
// persistent cluster output buffer, and fill ctx.buildAddressesHost with the
// per-cluster destination addresses (offsets within clustersBuffer, CLAS-aligned).
void allocateClusterOutputAndFillDestinations(Resources& res, TriangleClusterBuildContext& ctx)
{
  const uint64_t clasAlignment = queryClusterProperties(res).clusterByteAlignment;
  uint64_t       sumClasSizes  = 0;
  for(uint32_t c = 0; c < ctx.meshlet_count; ++c)
  {
    const uint32_t sz = ctx.buildSizesHost.data()[c];
    assert(sz != 0);
    sumClasSizes += nvutils::align_up(uint64_t(sz), clasAlignment);
  }

  NVVK_CHECK(res.allocator->createBuffer(ctx.clustersBuffer, sumClasSizes, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                         VMA_MEMORY_USAGE_AUTO, {}, clasAlignment));

  uint64_t* dstAddrs = ctx.buildAddressesHost.data();
  uint64_t  offset   = 0;
  for(uint32_t c = 0; c < ctx.meshlet_count; ++c)
  {
    dstAddrs[c] = ctx.clustersBuffer.address + offset;
    offset += nvutils::align_up(uint64_t(ctx.buildSizesHost.data()[c]), clasAlignment);
  }
}

// Allocate the device-side destination address buffer, copy host->device,
// and issue the EXPLICIT_DESTINATIONS build dispatch. After this returns
// the cluster CLASes live at the addresses staged in ctx.buildAddressesHost.
void runExplicitDestinationsBuild(Resources& res, TriangleClusterBuildContext& ctx)
{
  NVVK_CHECK(res.allocator->createBuffer(ctx.deviceAddresses, sizeof(uint64_t) * ctx.meshlet_count,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));

  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);

    VkBufferCopy region{};
    region.size = sizeof(uint64_t) * ctx.meshlet_count;
    vkCmdCopyBuffer(cmd, ctx.buildAddressesHost.buffer, ctx.deviceAddresses.buffer, 1, &region);

    VkMemoryBarrier memBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    memBarrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0,
                         1, &memBarrier, 0, nullptr, 0, nullptr);

    VkClusterAccelerationStructureCommandsInfoNV cmdInfo{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
    cmdInfo.srcInfosArray.deviceAddress = ctx.buildInfosHost.address;
    cmdInfo.srcInfosArray.size          = ctx.buildInfosHost.bufferSize;
    cmdInfo.srcInfosArray.stride        = sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV);
    cmdInfo.srcInfosCount               = ctx.buildInfosCountHost.address;

    cmdInfo.dstAddressesArray.deviceAddress = ctx.deviceAddresses.address;
    cmdInfo.dstAddressesArray.size          = ctx.deviceAddresses.bufferSize;
    cmdInfo.dstAddressesArray.stride        = sizeof(uint64_t);

    cmdInfo.dstImplicitData = ctx.implicitDataTemp.address;
    cmdInfo.scratchData     = ctx.scratchTemp.address;
    cmdInfo.input           = ctx.inputInfo;  // EXPLICIT_DESTINATIONS build

    vkCmdBuildClusterAccelerationStructureIndirectNV(cmd, &cmdInfo);
  }
  // No barrier here: a fence wait makes no write visible to later submissions,
  // so buildGeometryTriangleClusters records one after the last geometry.
}

// Hand the per-geometry buffers (texcoord/normal, OMM index, per-tri material,
// 8-bit triangles, and the persistent CLAS storage) over to
// forestVk.m_elementGeometries[gi], which owns them from here on: the
// BufferTyped members are sliced into the plain nvvk::Buffer fields of the
// GeometryBuffers row, and destroyTransientBuffers leaves them alone.
// Without position fetch (FOREST_NO_TRIFETCH) the hit shaders read
// Geometry::positions, so the position buffer is handed over as well.
void persistGeometryElement(ForestVk& forestVk, size_t gi, const TriangleClusterBuildContext& ctx)
{
  GeometryBuffers& element         = forestVk.m_elementGeometries[gi];
  element.texcoordNormals          = ctx.texcoordNormalBuffer;
  element.perTriangleMaterialIndex = ctx.perTriMatBuffer;
  element.perTriangleOmmIndex      = ctx.ommIndexBuffer;
  element.triangles                = ctx.indexBuffer;
  element.clusters                 = ctx.clustersBuffer;
  if(forestNoTrifetchEnv())
    element.positions = ctx.positionBuffer;
  element.name = "Plant LOD CLAS";
}

// Append a calibration sample to `samples` if the geometry has any OMM
// triangles. Skipped for non-OMM-only geometries since the regression
// targets OMM cost. Reads the persisted element so that buffer sizes line
// up with how downstream code measures memory.
void collectRegressionSample(const forestgen::PlantElementGeometry& geom, const GeometryBuffers& element, std::vector<RegressionSample>& samples)
{
  uint64_t   ommTriCount   = 0;
  const bool hasOmmIndices = !geom.ommIndices.empty();
  if(hasOmmIndices)
  {
    for(uint32_t ommIdx : geom.ommIndices)
    {
      if(ommIdx != VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE_EXT)
        ++ommTriCount;
    }
  }
  const uint64_t triCount          = geom.triangles.size();
  const uint64_t nonOmmTriCount    = triCount - ommTriCount;
  const uint64_t nonOmmVertexCount = geom.numNonOMMVertices;
  const uint64_t ommVertexCount = geom.vertices.size() > nonOmmVertexCount ? (geom.vertices.size() - nonOmmVertexCount) : 0;

  const uint64_t totalBytes = element.triangles.bufferSize + element.texcoordNormals.bufferSize
                              + element.perTriangleOmmIndex.bufferSize + element.perTriangleMaterialIndex.bufferSize
                              + element.clusters.bufferSize;

  if(ommTriCount != 0)
  {
    samples.push_back(RegressionSample{
        double(ommTriCount),
        double(nonOmmTriCount),
        double(nonOmmVertexCount),
        double(ommVertexCount),
        double(totalBytes),
    });
  }
}

// Free temporary buffers that were not handed off to ForestVk's element row.
// With position fetch, positionBuffer is also freed here: it only backs the
// build, and the hit shaders fetch positions from the CLAS instead of the
// published Geometry::positions address.
void destroyTransientBuffers(Resources& res, TriangleClusterBuildContext& ctx)
{
  res.allocator->destroyBuffer(ctx.deviceAddresses);
  res.allocator->destroyBuffer(ctx.scratchTemp);
  res.allocator->destroyBuffer(ctx.implicitDataTemp);
  res.allocator->destroyBuffer(ctx.buildInfosHost);
  res.allocator->destroyBuffer(ctx.buildInfosCountHost);
  res.allocator->destroyBuffer(ctx.buildSizesHost);
  res.allocator->destroyBuffer(ctx.buildAddressesHost);
  if(!forestNoTrifetchEnv())
    res.allocator->destroyBuffer(ctx.positionBuffer);
}

// Calibration-only logger: prints the average triangles per cluster and
// fits a linear-regression model of total element bytes against per-OMM
// /non-OMM triangle/vertex counts. Compiled out by default; define
// VKFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG (see docs/REFERENCE.md) to enable.
// Used to derive the per-cluster memory-cost coefficients reported in the
// paper. Not part of the build/runtime path.
void logTriangleClusterRegression([[maybe_unused]] uint64_t                             totalClustersAll,
                                  [[maybe_unused]] uint64_t                             totalTrianglesAllClusters,
                                  [[maybe_unused]] const std::vector<RegressionSample>& regressionSamples)
{
#ifdef VKFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG
  if(totalClustersAll > 0)
  {
    const double avgTrianglesPerCluster = double(totalTrianglesAllClusters) / double(totalClustersAll);
    LOGI("Average triangles per cluster: %.6f (clusters=%llu, triangles=%llu)\n", avgTrianglesPerCluster,
         (uint64_t)totalClustersAll, (uint64_t)totalTrianglesAllClusters);
  }

  // totalElementBytes ~ a * ommTriangles + b * nonOmmTriangles + c * nonOmmVertices + d * ommVertices + e
  if(regressionSamples.size() >= 3)
  {
    const int32_t   N = int32_t(regressionSamples.size());
    Eigen::MatrixXd X(N, 5);
    Eigen::VectorXd y(N);
    for(int32_t i = 0; i < N; ++i)
    {
      const RegressionSample& s = regressionSamples[size_t(i)];
      X(i, 0)                   = s.ommTriangles;
      X(i, 1)                   = s.nonOmmTriangles;
      X(i, 2)                   = s.nonOmmVertices;
      X(i, 3)                   = s.ommVertices;
      X(i, 4)                   = 1.0;
      y(i)                      = s.totalElementBytes;
    }

    const Eigen::VectorXd beta = X.colPivHouseholderQr().solve(y);
    const double          a    = beta[0];
    const double          b    = beta[1];
    const double          c    = beta[2];
    const double          d    = beta[3];
    const double          e    = beta[4];

    const Eigen::VectorXd yhat  = X * beta;
    const double          yMean = y.mean();
    const double          ssTot = (y.array() - yMean).matrix().squaredNorm();
    const double          ssRes = (y - yhat).squaredNorm();
    const double          r2    = ssTot > 0.0 ? (1.0 - ssRes / ssTot) : 1.0;

    LOGI(
        "Cluster Element buffer memory regression (bytes): y = a*ommTris + b*nonOmmTris + c*nonOmmVerts + d*ommVerts + e\n"
        "  a = %.6f, b = %.6f, c = %.6f, d = %.6f, e = %.6f, R^2 = %.6f, N = %u\n",
        a, b, c, d, e, r2, (uint32_t)regressionSamples.size());
  }
#endif  // VKFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG
}

// Process one geometry end-to-end: skip-check, set up context, run every
// triangle-cluster build phase in order, and fold the per-geometry totals
// back into the running accumulators / regression samples.
// Returns true iff the geometry produced clusters (false on skip / 0 meshlets).
bool buildClustersForGeometry(Resources&                             res,
                              ForestVk&                              forestVk,
                              size_t                                 gi,
                              uint32_t                               baseMaterialIndex,
                              std::vector<scene_shaderio::Geometry>& outGeometryAddresses,
                              std::vector<uint64_t>&                 outClusterAddrs,
                              uint64_t&                              totalClustersAll,
                              uint64_t&                              totalTrianglesAllClusters,
                              std::vector<RegressionSample>&         regressionSamples)
{
  const forestgen::PlantElementGeometry& geom = forestVk.m_forest->geometries[gi];

  if(geom.geometryKind != forestgen::eGeometryCluster)
    return false;
  if(geom.triangles.empty() || geom.vertices.empty())
    return false;

  TriangleClusterBuildContext ctx{};
  ctx.geom = &geom;

  buildTriToIndex(geom, ctx.triToIndex);
  if(!generateMeshlets(ctx))
    return false;

  totalClustersAll += ctx.meshlet_count;
  for(size_t mi = 0; mi < ctx.meshlet_count; ++mi)
    totalTrianglesAllClusters += uint64_t(ctx.meshlets[mi].triangle_count);

  buildClusterCpuArrays(ctx, baseMaterialIndex);
  uploadClusterBuffers(res, ctx);

  const uint32_t firstClusterId = uint32_t(outGeometryAddresses.size());
  fillTriangleClusterBuildInfos(res, ctx, forestVk, firstClusterId);
  prepareInputInfoAndScratch(res, ctx);
  runComputeSizesPass(res, ctx);

  publishGeometryAddresses(ctx, outGeometryAddresses);

  allocateClusterOutputAndFillDestinations(res, ctx);
  runExplicitDestinationsBuild(res, ctx);
  // The per-cluster CLAS destination addresses are host-authored in
  // ctx.buildAddressesHost and only *consumed* by the EXPLICIT_DESTINATIONS
  // build (it writes CLAS data at those addresses but never changes the address
  // values), so read them straight from the host buffer instead of
  // round-tripping ctx.deviceAddresses back over the bus with a blocking
  // submit+wait.
  outClusterAddrs.assign(ctx.buildAddressesHost.data(), ctx.buildAddressesHost.data() + ctx.meshlet_count);

  persistGeometryElement(forestVk, gi, ctx);
  collectRegressionSample(geom, forestVk.m_elementGeometries[gi], regressionSamples);

  destroyTransientBuffers(res, ctx);
  return true;
}

}  // anonymous namespace

void buildGeometryTriangleClusters(Resources&                             res,
                                   ForestVk&                              forestVk,
                                   std::vector<scene_shaderio::Geometry>& outGeometryAddresses,
                                   std::vector<std::vector<uint64_t>>&    outClusterAddresses,
                                   uint32_t                               baseMaterialIndex)
{
  forestgen::Forest& forest = *forestVk.m_forest;

  outClusterAddresses.clear();
  outClusterAddresses.resize(forest.geometries.size());

  // FOREST_NO_CLUSTERS=1 keeps the cluster geometries out of the build (diagnostic).
  if(app_common::envFlagSet("FOREST_NO_CLUSTERS"))
  {
    size_t clusterGeometryCount = 0;
    for(const forestgen::PlantElementGeometry& geom : forest.geometries)
    {
      if(geom.geometryKind == forestgen::eGeometryCluster || geom.geometryKind == forestgen::eGeometryMergedCluster)
        ++clusterGeometryCount;
    }
    if(clusterGeometryCount != 0)
    {
      LOGW("FOREST_NO_CLUSTERS set: skipping %zu cluster / merged-cluster geometries; their instances stay inactive and the forest renders its regular BLAS geometries only\n",
           clusterGeometryCount);
    }
    return;
  }

  // The CLAS build runs one geometry at a time; each geometry waits for its
  // uploads, its size query and its build.

  // Running sums to compute average triangles per cluster (meshlet)
  uint64_t totalTrianglesAllClusters = 0;
  uint64_t totalClustersAll          = 0;

  std::vector<RegressionSample> regressionSamples;
  regressionSamples.reserve(forest.geometries.size());

  for(size_t gi = 0; gi < forest.geometries.size(); ++gi)
  {
    buildClustersForGeometry(res, forestVk, gi, baseMaterialIndex, outGeometryAddresses, outClusterAddresses[gi],
                             totalClustersAll, totalTrianglesAllClusters, regressionSamples);
  }

  // One full barrier orders every build above before all later submissions.
  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    memoryBarrier(cmd);
  }

  logTriangleClusterRegression(totalClustersAll, totalTrianglesAllClusters, regressionSamples);
}

namespace {

// Per-BLAS preparation record: maps a merged-cluster geometry to its slice
// within the concatenated cluster-reference array.
struct BlasPrep
{
  uint32_t geometryIndex;
  uint32_t refCount;
  uint32_t refsOffset;  // offset in concatenated references array (in elements, not bytes)
};

// Cross-phase scratch state for buildGeometryClusterBlas; lives for one
// batched cluster-BLAS build. Keeping clustersInput and inputs here is
// intentional: inputs.opInput.pClustersBottomLevel holds &clustersInput, so
// they share the same lifetime; do not split the two across helpers.
struct ClusterBlasBuildContext
{
  // ---- collected inputs ----
  std::vector<BlasPrep> blasList;
  std::vector<uint64_t> allReferences;  // concatenated per-BLAS references
  uint32_t              maxRefsPerBlas = 0;
  uint32_t              sumRefsAll     = 0;
  uint32_t              blasCount      = 0;
  uint64_t              blasAlignment  = 1;  // clusterBottomLevelByteAlignment, set by allocateClusterBlasOutput

  // ---- device / host-mapped buffers ----
  nvvk::Buffer                                                                    allRefsDevice;
  nvvk::BufferTyped<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV> buildInfosHost;
  nvvk::BufferTyped<uint32_t>                                                     buildInfosCountHost;
  nvvk::Buffer                                                                    scratchTemp;
  nvvk::BufferTyped<uint32_t>                                                     sizesHost;
  nvvk::BufferTyped<uint64_t>                                                     dstAddressesHost;
  nvvk::Buffer                                                                    implicitDataTemp;
  nvvk::Buffer                                                                    dstAddressesDevice;

  // CRITICAL lifetime: inputs.opInput.pClustersBottomLevel = &clustersInput.
  // Keep the two together; ctx outlives all dispatches that read inputs.
  VkClusterAccelerationStructureClustersBottomLevelInputNV clustersInput{};
  VkClusterAccelerationStructureInputInfoNV                inputs{};
};

// Scan forest.geometries for merged-cluster geometries, concatenate their
// cluster-reference addresses into ctx.allReferences, and record each as a
// BlasPrep. Returns true iff at least one BLAS will be built.
bool gatherClusterBlasInputs(const forestgen::Forest&                  forest,
                             const std::vector<std::vector<uint64_t>>& clusterAddressesPerGeometry,
                             ClusterBlasBuildContext&                  ctx)
{
  ctx.blasList.reserve(forest.geometries.size());
  ctx.allReferences.reserve(1 << 20);

  for(uint32_t gi = 0; gi < forest.geometries.size(); ++gi)
  {
    const forestgen::PlantElementGeometry& geom = forest.geometries[gi];
    if(geom.geometryKind != forestgen::eGeometryMergedCluster)
      continue;

    std::vector<uint64_t> references;
    for(uint32_t clusterGeomIndex : geom.clusters)
    {
      if(clusterGeomIndex >= clusterAddressesPerGeometry.size())
        continue;
      const std::vector<uint64_t>& addrs = clusterAddressesPerGeometry[clusterGeomIndex];
      references.insert(references.end(), addrs.begin(), addrs.end());
    }

    if(references.empty())
      continue;

    BlasPrep prep{};
    prep.geometryIndex = gi;
    prep.refCount      = uint32_t(references.size());
    prep.refsOffset    = uint32_t(ctx.allReferences.size());
    ctx.allReferences.insert(ctx.allReferences.end(), references.begin(), references.end());

    ctx.maxRefsPerBlas = std::max(ctx.maxRefsPerBlas, prep.refCount);
    ctx.sumRefsAll += prep.refCount;

    ctx.blasList.push_back(prep);
  }

  ctx.blasCount = uint32_t(ctx.blasList.size());
  return ctx.blasCount != 0;
}

// Upload the concatenated cluster-reference addresses into a single device
// buffer (ctx.allRefsDevice). No-op if the reference list happens to be empty
// (defensive -- gatherClusterBlasInputs guarantees non-empty when blasCount>0).
void uploadClusterBlasReferences(Resources& res, ClusterBlasBuildContext& ctx)
{
  if(ctx.allReferences.empty())
    return;

  NVVK_CHECK(res.allocator->createBuffer(ctx.allRefsDevice, sizeof(uint64_t) * ctx.allReferences.size(),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
  NVVK_CHECK(res.uploader->appendBuffer(ctx.allRefsDevice, 0, std::span(ctx.allReferences)));
  res.finishUploads();
}

// Allocate the host-mapped per-BLAS build-info buffer and fill its rows.
// Each row points at its slice within ctx.allRefsDevice.
void fillClusterBlasBuildInfos(Resources& res, ClusterBlasBuildContext& ctx)
{
  NVVK_CHECK(res.allocator->createBuffer(
      ctx.buildInfosHost, sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV) * ctx.blasCount,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
      VMA_MEMORY_USAGE_CPU_ONLY, VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));

  VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV* infos = ctx.buildInfosHost.data();
  for(uint32_t i = 0; i < ctx.blasCount; ++i)
  {
    infos[i]                        = {};
    infos[i].clusterReferencesCount = ctx.blasList[i].refCount;
    infos[i].clusterReferences      = ctx.allRefsDevice.address + sizeof(uint64_t) * ctx.blasList[i].refsOffset;
  }
}

// Populate ctx.clustersInput / ctx.inputs and allocate the scratch buffer
// used by both the COMPUTE_SIZES and EXPLICIT_DESTINATIONS dispatches.
// ctx.inputs stores a pointer into ctx.clustersInput; ctx must outlive any
// consumer of inputs.
void prepareClusterBlasInputs(Resources& res, ClusterBlasBuildContext& ctx)
{
  ctx.clustersInput = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV};
  ctx.clustersInput.maxClusterCountPerAccelerationStructure = ctx.maxRefsPerBlas;
  ctx.clustersInput.maxTotalClusterCount                    = ctx.sumRefsAll;

  ctx.inputs                               = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
  ctx.inputs.maxAccelerationStructureCount = ctx.blasCount;
  ctx.inputs.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
  ctx.inputs.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV;
  ctx.inputs.opInput.pClustersBottomLevel  = &ctx.clustersInput;
  ctx.inputs.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_NV;

  VkAccelerationStructureBuildSizesInfoKHR sizesInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  vkGetClusterAccelerationStructureBuildSizesNV(res.device, &ctx.inputs, &sizesInfo);
  // The scratch buffer also serves the COMPUTE_SIZES pass, so it takes the larger of the two queries.
  VkDeviceSize scratchSize = sizesInfo.buildScratchSize;
  {
    VkClusterAccelerationStructureInputInfoNV computeInputs = ctx.inputs;
    computeInputs.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_COMPUTE_SIZES_NV;
    VkAccelerationStructureBuildSizesInfoKHR computeSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetClusterAccelerationStructureBuildSizesNV(res.device, &computeInputs, &computeSizes);
    scratchSize = std::max(scratchSize, computeSizes.buildScratchSize);
  }

  NVVK_CHECK(res.allocator->createBuffer(ctx.scratchTemp, scratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                         VMA_MEMORY_USAGE_AUTO, {}, queryClusterProperties(res).clusterScratchByteAlignment));
  const VkDeviceSize implicitDataSize =
      sizesInfo.accelerationStructureSize ? sizesInfo.accelerationStructureSize : VkDeviceSize(4096);
  NVVK_CHECK(res.allocator->createBuffer(ctx.implicitDataTemp, implicitDataSize,
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));
  NVVK_CHECK(res.allocator->createBuffer(ctx.buildInfosCountHost, sizeof(uint32_t),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                         VMA_MEMORY_USAGE_CPU_ONLY,
                                         VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));
  *ctx.buildInfosCountHost.data() = ctx.blasCount;
}

// Allocate ctx.sizesHost and issue the COMPUTE_SIZES dispatch. Fills
// ctx.sizesHost.data()[i] with the exact per-BLAS CBLAS size required by
// the EXPLICIT_DESTINATIONS pass.
void runClusterBlasComputeSizesPass(Resources& res, ClusterBlasBuildContext& ctx)
{
  NVVK_CHECK(res.allocator->createBuffer(
      ctx.sizesHost, sizeof(uint32_t) * ctx.blasCount, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      VMA_MEMORY_USAGE_CPU_ONLY, VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));

  VkClusterAccelerationStructureCommandsInfoNV cmdInfo{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
  cmdInfo.srcInfosArray.deviceAddress = ctx.buildInfosHost.address;
  cmdInfo.srcInfosArray.size          = ctx.buildInfosHost.bufferSize;
  cmdInfo.srcInfosArray.stride        = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);
  cmdInfo.srcInfosCount               = ctx.buildInfosCountHost.address;

  cmdInfo.dstSizesArray.deviceAddress = ctx.sizesHost.address;
  cmdInfo.dstSizesArray.size          = ctx.sizesHost.bufferSize;
  cmdInfo.dstSizesArray.stride        = sizeof(uint32_t);

  cmdInfo.dstImplicitData = ctx.implicitDataTemp.address;
  cmdInfo.scratchData     = ctx.scratchTemp.address;

  VkClusterAccelerationStructureInputInfoNV inputsSizes = ctx.inputs;
  inputsSizes.opMode                                    = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_COMPUTE_SIZES_NV;

  nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
  cmdInfo.input = inputsSizes;
  vkCmdBuildClusterAccelerationStructureIndirectNV(cmd, &cmdInfo);
  cmdClusterSizesToHostBarrier(cmd);
}

// Sum the per-BLAS sizes returned by COMPUTE_SIZES, release any previous
// cluster-BLAS buffer, and (re)allocate forestVk.m_clusterBlasData. The new
// buffer is tracked in res.memoryTracker.
void allocateClusterBlasOutput(Resources& res, ForestVk& forestVk, ClusterBlasBuildContext& ctx)
{
  ctx.blasAlignment  = queryClusterProperties(res).clusterBottomLevelByteAlignment;
  uint64_t totalSize = 0;
  for(uint32_t i = 0; i < ctx.blasCount; ++i)
  {
    const uint32_t sz = ctx.sizesHost.data()[i];
    assert(sz != 0);
    totalSize += nvutils::align_up(uint64_t(sz), ctx.blasAlignment);
  }

  if(forestVk.m_clusterBlasData.buffer)
  {
    res.memoryTracker.removeResource("Forest cluster BLAS data");
    res.allocator->destroyBuffer(forestVk.m_clusterBlasData);
    forestVk.m_clusterBlasData = {};
  }

  NVVK_CHECK(res.allocator->createBuffer(forestVk.m_clusterBlasData, totalSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                         VMA_MEMORY_USAGE_AUTO, {}, ctx.blasAlignment));
  res.memoryTracker.addResource("Forest cluster BLAS data", {MemoryTracker::eDeviceBuffer, totalSize});
}

// Allocate ctx.dstAddressesHost/dstAddressesDevice and fill the host-mapped
// array with per-BLAS destination addresses inside forestVk.m_clusterBlasData.
void fillClusterBlasDestinations(Resources& res, const ForestVk& forestVk, ClusterBlasBuildContext& ctx)
{
  NVVK_CHECK(res.allocator->createBuffer(ctx.dstAddressesHost, sizeof(uint64_t) * ctx.blasCount,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY,
                                         VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));

  uint64_t offset = 0;
  for(uint32_t i = 0; i < ctx.blasCount; ++i)
  {
    ctx.dstAddressesHost.data()[i] = forestVk.m_clusterBlasData.address + offset;
    offset += nvutils::align_up(uint64_t(ctx.sizesHost.data()[i]), ctx.blasAlignment);
  }

  NVVK_CHECK(res.allocator->createBuffer(ctx.dstAddressesDevice, sizeof(uint64_t) * ctx.blasCount,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));
}

// Copy host -> device destination addresses, then issue the EXPLICIT_DESTINATIONS
// build dispatch.
void runClusterBlasExplicitDestinationsBuild(Resources& res, ClusterBlasBuildContext& ctx)
{
  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);

    VkBufferCopy region{};
    region.size = sizeof(uint64_t) * ctx.blasCount;
    vkCmdCopyBuffer(cmd, ctx.dstAddressesHost.buffer, ctx.dstAddressesDevice.buffer, 1, &region);

    VkMemoryBarrier memBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    memBarrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0,
                         1, &memBarrier, 0, nullptr, 0, nullptr);

    VkClusterAccelerationStructureCommandsInfoNV cmdInfo{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
    cmdInfo.srcInfosArray.deviceAddress     = ctx.buildInfosHost.address;
    cmdInfo.srcInfosArray.size              = ctx.buildInfosHost.bufferSize;
    cmdInfo.srcInfosArray.stride            = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);
    cmdInfo.srcInfosCount                   = ctx.buildInfosCountHost.address;
    cmdInfo.dstAddressesArray.deviceAddress = ctx.dstAddressesDevice.address;
    cmdInfo.dstAddressesArray.size          = ctx.dstAddressesDevice.bufferSize;
    cmdInfo.dstAddressesArray.stride        = sizeof(uint64_t);
    cmdInfo.dstImplicitData                 = ctx.implicitDataTemp.address;
    cmdInfo.scratchData                     = ctx.scratchTemp.address;
    cmdInfo.input                           = ctx.inputs;  // EXPLICIT_DESTINATIONS

    vkCmdBuildClusterAccelerationStructureIndirectNV(cmd, &cmdInfo);
    // A fence wait makes no write visible to later submissions: order the
    // build before them here.
    memoryBarrier(cmd);
  }
}

// Publish the per-geometry CBLAS addresses into forestVk.m_elementAccelerationStructures.
// The single m_clusterBlasData buffer owns the storage for all CBLASes; no
// per-geometry buffer assignment is performed here.
void publishClusterBlasAddresses(ForestVk& forestVk, const ClusterBlasBuildContext& ctx)
{
  for(uint32_t i = 0; i < ctx.blasCount; ++i)
  {
    const uint32_t gi                                              = ctx.blasList[i].geometryIndex;
    const uint64_t da                                              = ctx.dstAddressesHost.data()[i];
    forestVk.m_elementAccelerationStructures[gi].original.address  = da;
    forestVk.m_elementAccelerationStructures[gi].compacted.address = da;
  }
}

// Calibration-only logger: fits a linear-regression model of CBLAS size
// against cluster count. Compiled out by default; define
// VKFOREST_ENABLE_CLUSTER_BLAS_SIZE_REGRESSION_LOG (see docs/REFERENCE.md) to enable.
// Used to reproduce the per-cluster CBLAS-cost numbers in the paper. Not
// part of the build/runtime path.
void logClusterBlasSizeRegression([[maybe_unused]] const ClusterBlasBuildContext& ctx)
{
#ifdef VKFOREST_ENABLE_CLUSTER_BLAS_SIZE_REGRESSION_LOG
  // blas_size = c0 * cluster_count + c1
  if(ctx.blasCount >= 1)
  {
    Eigen::MatrixXd X(ctx.blasCount, 2);
    Eigen::VectorXd y(ctx.blasCount);
    for(uint32_t i = 0; i < ctx.blasCount; ++i)
    {
      X(i, 0) = double(ctx.blasList[i].refCount);
      X(i, 1) = 1.0;
      y(i)    = double(ctx.sizesHost.data()[i]);
    }

    const Eigen::Vector2d beta = X.colPivHouseholderQr().solve(y);
    const double          c0   = beta[0];
    const double          c1   = beta[1];

    LOGI("Cluster BLAS size regression: CBLAS size = %.6f * Cluster count + %.6f\n", c0, c1);
  }
#endif  // VKFOREST_ENABLE_CLUSTER_BLAS_SIZE_REGRESSION_LOG
}

// Free all temporary buffers allocated for the batched build. The persistent
// forestVk.m_clusterBlasData is intentionally *not* freed here.
void destroyClusterBlasTransients(Resources& res, ClusterBlasBuildContext& ctx)
{
  res.allocator->destroyBuffer(ctx.allRefsDevice);
  res.allocator->destroyBuffer(ctx.dstAddressesDevice);
  res.allocator->destroyBuffer(ctx.dstAddressesHost);
  res.allocator->destroyBuffer(ctx.implicitDataTemp);
  res.allocator->destroyBuffer(ctx.sizesHost);
  res.allocator->destroyBuffer(ctx.buildInfosHost);
  res.allocator->destroyBuffer(ctx.buildInfosCountHost);
  res.allocator->destroyBuffer(ctx.scratchTemp);
}

}  // anonymous namespace

void buildGeometryClusterBlas(Resources& res, ForestVk& forestVk, const std::vector<std::vector<uint64_t>>& clusterAddressesPerGeometry)
{
  // Build all CBLAS for all merged-cluster geometries in one indirect call:
  // 1) Gather per-BLAS cluster references into a single concatenated array.
  // 2) COMPUTE_SIZES to get exact per-BLAS sizes.
  // 3) Allocate one big output buffer and fill the destination address array.
  // 4) EXPLICIT_DESTINATIONS to produce all BLAS into the single buffer.

  ClusterBlasBuildContext ctx{};
  if(!gatherClusterBlasInputs(*forestVk.m_forest, clusterAddressesPerGeometry, ctx))
    return;

  uploadClusterBlasReferences(res, ctx);
  fillClusterBlasBuildInfos(res, ctx);
  prepareClusterBlasInputs(res, ctx);
  runClusterBlasComputeSizesPass(res, ctx);
  allocateClusterBlasOutput(res, forestVk, ctx);
  fillClusterBlasDestinations(res, forestVk, ctx);
  runClusterBlasExplicitDestinationsBuild(res, ctx);
  publishClusterBlasAddresses(forestVk, ctx);
  logClusterBlasSizeRegression(ctx);

  destroyClusterBlasTransients(res, ctx);
}
