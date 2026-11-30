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

// TerrainVk drives the GPU side of the terrain pipeline: a coarse->fine quad
// (and optional triangle-split) tessellator that produces CLAS clusters,
// merges them into BLASes, and writes one TLAS / PTLAS instance record per
// BLAS every frame. All decisions live in compute shaders under shaders/terrain/* and
// communicate through the buffers declared in terrain_shaderio.h.
//
// All terrain compute pipelines are heap-driven. Every per-dispatch input
// flows through the TerrainShaderIO push constant via vkCmdPushDataEXT:
// six buffer addresses (frameInfo, tessTable, readback, geometries,
// terrain-building and the bindless slot table of the material textures)
// plus heap slots for the three images (heightmap, material map, water
// surface) and two samplers. The bindless texture slot address is shared
// with the RT pipeline (Renderer::m_rtBindlessTextureSlotsBuffer); the
// renderer copies the address + count into InstanceUpdateInfo before calling
// writeInstances().

#include <fmt/format.h>
#include <thread>
#include <algorithm>
#include <cstdlib>

#include <nvvk/barriers.hpp>

#include "terrain_vk.hpp"
#include "app_common.hpp"             // envFlagSet
#include "resource_heap_manager.hpp"  // heap-slot registration for the heightmap.
#include "shaders/terrain/terrain_shaderio.h"
#include "shaders/scene/scene_shaderio.h"

#include "shader_hit_groups.hpp"
#include "worker_threads.hpp"

static_assert(terraingen::TILE_SIZE == TESS_TILE_SIZE, "Terrain tile size mismatch");
// The cluster builds read these shader-written records with the Vulkan struct strides.
static_assert(sizeof(terrain_shaderio::TemplateInstantiateInfo) == sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV));
static_assert(sizeof(terrain_shaderio::BlasBuildInfo) == sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV));

namespace {
// Push the heap-only TerrainShaderIO struct.  The pipelines have no
// VkPipelineLayout (heap pipelines must use VK_NULL_HANDLE per the
// VK_EXT_descriptor_heap exclusivity rule), so the push goes through
// vkCmdPushDataEXT instead of vkCmdPushConstants.  Used by prePassFillsAndBind
// (once per writeInstances) and by the dispatch helpers that refresh the
// buildSetup selector before running terrain_build_setup.comp.glsl.
void pushTerrainShaderIO(VkCommandBuffer cmd, const terrain_shaderio::TerrainShaderIO& io)
{
  VkPushDataInfoEXT pushInfo{};
  pushInfo.sType        = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT;
  pushInfo.offset       = 0;
  pushInfo.data.address = &io;
  pushInfo.data.size    = sizeof(io);
  vkCmdPushDataEXT(cmd, &pushInfo);
}

}  // namespace


// Allocates samplers, compute pipelines, the tessellation table, the
// heightmap/material/normal/albedo textures and all per-frame
// build buffers. Returns the number of TLAS instance slots the terrain will
// occupy: 0 on failure (isInitialized() stays false and Renderer::initTerrainVk
// exits), and also without cluster builds (FOREST_NO_TERRAIN).
uint32_t TerrainVk::init(Resources& res, const InitInfo& info, SceneVk& scene)
{
  m_info                           = info;
  m_terrain                        = info.terrain;
  m_info.targetGeneratedVertices   = std::min(m_info.maxGeneratedVertices, m_info.targetGeneratedVertices);
  m_pixelsPerSegmentBeforeOverflow = 0.0f;
  m_poolOverflowAtInit             = false;
  m_poolOverflowAtCoarsest         = false;
  m_coarsestOverflowFrames         = 0;

  // The height, material and normal maps are single 2D images of the sample
  // grid; a grid past the device limit cannot be uploaded.
  {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(res.allocator->getPhysicalDevice(), &props);
    const uint32_t maxDim      = props.limits.maxImageDimension2D;
    const uint32_t normalSizeX = std::max(2u, uint32_t(float(m_terrain->samples.sizeX) * info.normalMapScale));
    const uint32_t normalSizeY = std::max(2u, uint32_t(float(m_terrain->samples.sizeY) * info.normalMapScale));
    if(std::max({m_terrain->samples.sizeX, m_terrain->samples.sizeY, normalSizeX, normalSizeY}) > maxDim)
    {
      LOGE("Terrain grid %ux%u (normal map %ux%u) exceeds maxImageDimension2D %u; lower the terrain sample density or the height map resolution\n",
           m_terrain->samples.sizeX, m_terrain->samples.sizeY, normalSizeX, normalSizeY, maxDim);
      return 0;
    }
  }

  initSamplers(res);

  initMaterials(res, m_info, scene);

  if(!initPipelines(res))
  {
    // initSamplers() unconditionally acquired up to
    // four heap sampler slots before initPipelines() ran; release them here and
    // null the handles so the deinit() that Renderer::destroyResources still
    // runs at shutdown does not release them a second time.
    releaseSamplerHeapSlots(res);
    return 0;
  }

  // FOREST_NO_TERRAIN=1 runs without the terrain (diagnostic).
  const bool clusters = !app_common::envFlagSet("FOREST_NO_TERRAIN");
  m_clusters          = clusters;
  if(!clusters)
  {
    LOGW("terrain disabled: FOREST_NO_TERRAIN set\n");
  }

  if(clusters)
  {
    // Instantiation bounding box of the cluster templates: [0.5, 2.0)
    // (0x3fffffff is the largest float below 2.0). With useQuantizedBox the
    // instantiate shaders map the terrain into [0.5, 1.0), one exponent bin, so
    // the builder's position truncation is uniform, and clamp to that range.
    glm::vec3 bbox[2];
    bbox[0] = glm::vec3(0.5f);
    bbox[1] = glm::vec3(glm::uintBitsToFloat(0x3fffffff));

    m_tessTable.init(res, m_info.useTriangleSplitting, true, m_info.minPositionTruncateBitCount,
                     m_info.useQuantizedBox ? bbox : nullptr);

    LOGI("Terrain quad size %u B\n", m_tessTable.m_maxQuadClusterSize);
    LOGI("Terrain tri  size %u B\n", m_tessTable.m_maxTriangleClusterSize);
  }

  initMaps(res, m_info, scene);
  initGeometry(res, m_info, scene);

  m_maxTotalClusters = m_info.maxGeneratedClusters;

  // Every coarse tile emits at least one cluster whatever the tessellation rate,
  // so past this floor the cluster pool overflows (holes) at any rate.
  if(clusters && m_geometryShaderio.coarseTileCount > m_info.maxGeneratedClusters)
  {
    LOGW("Terrain has %u coarse tiles but the cluster pool holds %u; parts of the terrain will have holes\n",
         m_geometryShaderio.coarseTileCount, m_info.maxGeneratedClusters);
    m_poolOverflowAtInit = true;
  }

  if(clusters)
  {
    initGeneratedBlas(res, m_info);
    initGeneratedClas(res, m_info);
  }

  VkPhysicalDeviceProperties2                              props2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  VkPhysicalDeviceClusterAccelerationStructurePropertiesNV clusterProps = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV};
  props2.pNext = &clusterProps;
  vkGetPhysicalDeviceProperties2(res.allocator->getPhysicalDevice(), &props2);

  // Scratch + per-frame + persistent + CLAS pool buffers
  initBuildingBuffers(res, info, clusterProps.clusterScratchByteAlignment, clusterProps.clusterBottomLevelByteAlignment);

  // Publish the TerrainGeometry address in SceneData (the RT pipeline reads
  // it through scene.sceneData).
  initSceneAddresses(scene);

  m_initialized = true;
  return m_buildingShaderio.numInstances;
}

// Acquire the heap sampler slots for the terrain maps. All use CLAMP_TO_EDGE
// addressing and differ in filter/mipmap mode:
//   - heightmap, water-surface height: linear+mip (default)
//   - material map: nearest+mip (preserves discrete material IDs)
//   - albedo, normal: linear+mip (the heap dedups identical create infos, so
//     both slots resolve to the same sampler until one of them is tuned)
void TerrainVk::initSamplers(Resources& res)
{
  VkSamplerCreateInfo samplerCreateInfo = DEFAULT_VkSamplerCreateInfo;
  samplerCreateInfo.addressModeU        = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  samplerCreateInfo.addressModeV        = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  samplerCreateInfo.addressModeW        = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

  // The heap deduplicates on VkSamplerCreateInfo: identical create infos share
  // one reference-counted slot.  Bind sites (lights_update, scattered_objects,
  // etc.) read this slot through push data.
  if(res.resourceHeap != nullptr && res.resourceHeap->isSupported())
  {
    m_heightMapSamplerHeapSlot = res.resourceHeap->acquireSamplerSlot(samplerCreateInfo);
  }

  samplerCreateInfo.magFilter  = VK_FILTER_NEAREST;
  samplerCreateInfo.minFilter  = VK_FILTER_NEAREST;
  samplerCreateInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;

  // Heap sampler slot for the R8_UINT material map (terrain passes, scattered_objects, RT).
  if(res.resourceHeap != nullptr && res.resourceHeap->isSupported())
  {
    m_materialMapSamplerHeapSlot = res.resourceHeap->acquireSamplerSlot(samplerCreateInfo);
  }

  samplerCreateInfo              = DEFAULT_VkSamplerCreateInfo;
  samplerCreateInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  samplerCreateInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  samplerCreateInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  samplerCreateInfo.magFilter    = VK_FILTER_LINEAR;
  samplerCreateInfo.minFilter    = VK_FILTER_LINEAR;
  samplerCreateInfo.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR;

  // Heap sampler slot for the RT pipeline; nvvk::DescriptorHeap dedups, so two
  // consumers requesting the same config share the slot.
  if(res.resourceHeap != nullptr && res.resourceHeap->isSupported())
  {
    m_albedoMapSamplerHeapSlot = res.resourceHeap->acquireSamplerSlot(samplerCreateInfo);
  }

  // Normal map: same config as albedo; kept as its own slot so anisotropy /
  // LOD bias can diverge later.
  if(res.resourceHeap != nullptr && res.resourceHeap->isSupported())
  {
    m_normalMapSamplerHeapSlot = res.resourceHeap->acquireSamplerSlot(samplerCreateInfo);
  }
}

// Allocate the GPU-side buffers used by the per-frame terrain dispatch:
//   - m_buildingBuffer: TerrainBuilding, refilled every frame; also the
//     indirect dispatch arguments and the GPU counts of the cluster builds.
//     Created without cluster builds as well.
//   - m_scratchBuffer: shared CLAS-instantiate / BLAS-build scratch (both
//     builds start at offset 0 and are serialized by a barrier).
//   - m_implicitDataBuffer: dstImplicitData target for the explicit-destination
//     CLAS instantiation, which must not overlap the scratch.
//   - m_blasDataBuffer: the implicit-mode BLAS output at offset 0, followed by
//     the per-frame intermediates (genVertices, tempInstantiations,
//     tempClusterAddresses, tempInstanceIDs).
//   - m_dataBuffer: persistent per-renderer ranges (cluster pointer table,
//     fine tiles, BLAS build infos / addresses / sizes).
//   - m_clasDataBuffer: hard-capped CLAS storage pool (`maxGeneratedClasMiB`).
//   - m_splitBuffer (optional): triangle-split work stack.
// `scratchAlignment` and `blasAlignment` come from the
// VkPhysicalDeviceClusterAccelerationStructurePropertiesNV chain in init().
void TerrainVk::initBuildingBuffers(Resources& res, const InitInfo& info, uint32_t scratchAlignment, uint32_t blasAlignment)
{
  const bool clusters = m_clusters;
  if(clusters)
  {
    // One scratch serves both the CLAS-instantiate and the BLAS-build pass: the
    // barriers after the instantiation and after the cluster insert order the
    // BLAS build after the instantiation that used the same range.
    m_scratchSize = nvutils::align_up(m_scratchSize, VkDeviceSize(scratchAlignment));

    NVVK_CHECK(res.allocator->createBuffer(m_scratchBuffer, m_scratchSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                               | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));
    NVVK_DBG_NAME(m_scratchBuffer.buffer);
    res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_scratchSize});

    // The explicit-destination instantiation writes nothing through
    // dstImplicitData, but it must be a valid address that does not overlap
    // scratchData: a small dedicated AS-capable buffer proves that by handle.
    const VkDeviceSize implicitDataSize = 4096;
    NVVK_CHECK(res.allocator->createBuffer(m_implicitDataBuffer, implicitDataSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                               | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));
    NVVK_DBG_NAME(m_implicitDataBuffer.buffer);
    res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, implicitDataSize});
  }

  m_buildingShaderio = {};

  // Without cluster builds the terrain reserves no TLAS instances.
  m_buildingShaderio.numInstances =
      clusters ? uint32_t(m_geometryShaderio.instanceCount.x * m_geometryShaderio.instanceCount.y) : 0u;

  // The building buffer doubles as the indirect-dispatch and cluster-build count
  // buffer; the kernels reach it by device address.
  NVVK_CHECK(res.allocator->createBuffer(m_buildingBuffer, sizeof(m_buildingShaderio),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                             | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_DBG_NAME(m_buildingBuffer.buffer);
  res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_buildingBuffer.bufferSize});

  if(!clusters)
    return;

  // The BLAS storage and the per-frame intermediate buffers (vertices, instantiation
  // infos, cluster addresses) live in one backing allocation.
  BufferRanges rangesBlas;
  rangesBlas.append(m_blasDataSize, blasAlignment);  // BLAS storage at offset 0, the implicit build destination
  m_buildingShaderio.genVertices = rangesBlas.append(sizeof(glm::vec3) * uint32_t(info.maxGeneratedVertices), 4);
  m_buildingShaderio.tempInstantiations =
      rangesBlas.append(sizeof(terrain_shaderio::TemplateInstantiateInfo) * info.maxGeneratedClusters, 16);
  m_buildingShaderio.tempClusterAddresses = rangesBlas.append(sizeof(uint64_t) * info.maxGeneratedClusters, 8);
  m_buildingShaderio.tempInstanceIDs      = rangesBlas.append(sizeof(uint32_t) * info.maxGeneratedClusters, 4);

  NVVK_CHECK(res.allocator->createBuffer(m_blasDataBuffer, rangesBlas.tempOffset,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_DBG_NAME(m_blasDataBuffer.buffer);
  res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_blasDataBuffer.bufferSize});

  LOGI("Terrain BLAS size %u KiB\n", uint32_t(m_blasDataSize / 1024));

  m_buildingShaderio.genVertices += m_blasDataBuffer.address;
  m_buildingShaderio.tempInstantiations += m_blasDataBuffer.address;
  m_buildingShaderio.tempClusterAddresses += m_blasDataBuffer.address;
  m_buildingShaderio.tempInstanceIDs += m_blasDataBuffer.address;

  // Persistent scene-side ranges: cluster pointer table, fine tiles, BLAS
  // build infos. Live for the lifetime of the renderer (no aliasing).
  BufferRanges rangesScene;
  m_buildingShaderio.blasClusterAddresses = rangesScene.append(sizeof(uint64_t) * m_maxTotalClusters, 8);
  m_buildingShaderio.fineTiles = rangesScene.append(sizeof(terrain_shaderio::TerrainFineTile) * m_info.maxFineTiles, 4);
  m_buildingShaderio.blasBuildInfos =
      rangesScene.append(sizeof(terrain_shaderio::BlasBuildInfo) * m_buildingShaderio.numInstances, 16);
  m_buildingShaderio.blasBuildAddresses = rangesScene.append(sizeof(uint64_t) * m_buildingShaderio.numInstances, 8);
  m_buildingShaderio.blasBuildSizes     = rangesScene.append(sizeof(uint32_t) * m_buildingShaderio.numInstances, 4);

  NVVK_CHECK(res.allocator->createBuffer(m_dataBuffer, rangesScene.tempOffset,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
  NVVK_DBG_NAME(m_dataBuffer.buffer);
  res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_dataBuffer.bufferSize});

  m_buildingShaderio.blasClusterAddresses += m_dataBuffer.address;
  m_buildingShaderio.fineTiles += m_dataBuffer.address;
  m_buildingShaderio.blasBuildInfos += m_dataBuffer.address;
  m_buildingShaderio.blasBuildSizes += m_dataBuffer.address;
  m_buildingShaderio.blasBuildAddresses += m_dataBuffer.address;

  // CLAS storage pool. The per-frame cluster suballocator (in shaders) bumps offsets
  // out of this and the size cap (`maxGeneratedClasMiB`) is the actual hard memory
  // budget for terrain CLAS data.
  NVVK_CHECK(res.allocator->createBuffer(m_clasDataBuffer, size_t(info.maxGeneratedClasMiB) * 1024 * 1024,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));
  NVVK_DBG_NAME(m_clasDataBuffer.buffer);

  res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_clasDataBuffer.bufferSize});

  m_buildingShaderio.genClusterData = m_clasDataBuffer.address;

  if(m_info.useTriangleSplitting)
  {
    // Stack of pending sub-triangles, written by terrain_triangle_split.comp.glsl
    // and consumed by terrain_triangle_instantiate.comp.glsl in the same frame.
    NVVK_CHECK(res.allocator->createBuffer(m_splitBuffer, sizeof(terrain_shaderio::TerrainTriangleCluster) * info.maxSplitTriangles,
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
    NVVK_DBG_NAME(m_splitBuffer.buffer);
    res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_splitBuffer.bufferSize});

    m_buildingShaderio.splitTriangles = m_splitBuffer.address;
  }
}

// Publish the TerrainGeometry address in SceneData; SceneVk::upload, which runs
// later in createScene, uploads it with the rest of the scene.
void TerrainVk::initSceneAddresses(SceneVk& scene)
{
  scene.sceneData.terrainGeometries = m_geometryBuffer.address;
}

void TerrainVk::deinit(Resources& res)
{
  m_initialized     = false;
  m_buildSkippedLastFrame = false;
  m_blasBuilt             = false;
  // Order: buffers and images first, then the heap image slots, then the heap
  // sampler slots (ResourceHeapManager only recycles the slot index; it does
  // not touch the VkImage). The compute pipelines are heap-only, so there is
  // no descriptor set to tear down.
  m_tessTable.deinit(res);
  res.allocator->destroyBuffer(m_blasDataBuffer);
  res.allocator->destroyBuffer(m_clasDataBuffer);
  res.allocator->destroyBuffer(m_dataBuffer);
  res.allocator->destroyBuffer(m_splitBuffer);
  res.allocator->destroyBuffer(m_geometryBuffer);
  res.allocator->destroyBuffer(m_buildingBuffer);
  res.allocator->destroyBuffer(m_scratchBuffer);
  res.allocator->destroyBuffer(m_implicitDataBuffer);
  res.allocator->destroyImage(m_heightMap);
  res.allocator->destroyImage(m_materialMap);
  res.allocator->destroyImage(m_albedoMap);
  res.allocator->destroyImage(m_waterSurfaceHeight);
  res.allocator->destroyImage(m_normalMap);

  // Release the heap image slots acquired by initMaps / compressAndUploadAlbedoMap /
  // compressAndUploadNormalMap; kInvalidImageSlot marks a slot that was never
  // acquired (heap absent or optional texture missing).
  if(res.resourceHeap != nullptr && res.resourceHeap->isSupported())
  {
    auto release = [&](uint32_t& slot) {
      if(slot != ResourceHeapManager::kInvalidImageSlot)
      {
        res.resourceHeap->releaseImageSlot(slot);
        slot = ResourceHeapManager::kInvalidImageSlot;
      }
    };
    release(m_heightMapHeapSlot);
    release(m_materialMapHeapSlot);
    release(m_waterSurfaceHeapSlot);
    release(m_albedoMapHeapSlot);
    release(m_normalMapHeapSlot);
  }
  releaseSamplerHeapSlots(res);
  deinitPipelines(res);
}

// Releases the four heap sampler slots acquired by initSamplers() and resets
// them to the sentinel, so a second call (the init() failure path followed by
// the deinit() at shutdown) is a no-op. Without a heap manager the slots never
// left the sentinel and there is nothing to release.
void TerrainVk::releaseSamplerHeapSlots(Resources& res)
{
  if(res.resourceHeap == nullptr || !res.resourceHeap->isSupported())
    return;

  auto releaseSampler = [&](uint32_t& slot) {
    if(slot != ResourceHeapManager::kInvalidImageSlot)
    {
      res.resourceHeap->releaseSamplerSlot(slot);
      slot = ResourceHeapManager::kInvalidImageSlot;
    }
  };
  releaseSampler(m_heightMapSamplerHeapSlot);
  releaseSampler(m_materialMapSamplerHeapSlot);
  releaseSampler(m_albedoMapSamplerHeapSlot);
  releaseSampler(m_normalMapSamplerHeapSlot);
}

// Per-frame terrain dispatch. All compute kernels live in shaders/terrain/.
// The step numbers match the comments on the helpers below and
// IMPLEMENTATION_NOTES.md; steps 4-9 are gated by `doBuild` (skipped while the
// terrain is hidden, and while tessellation is frozen with "Skip build on
// freeze" after the first build):
//
//   1. applyTessellationRateAdaptation: tune `tessRate` so the generated
//      vertex count stays close to its target
//   2. updatePerFrameShaderio
//   3. prePassFillsAndBind: upload TerrainBuilding, clear the build ranges
//   4. terrain_coarse_lod.comp.glsl       coarse tile -> per-cell LOD pick
//      terrain_build_setup.comp.glsl     (BUILD_SETUP_FINE_LOD)
//   5. terrain_fine_lod.comp.glsl         per-fine-tile LOD + cluster slot reservation
//      terrain_build_setup.comp.glsl     (BUILD_SETUP_QUAD_INSTANTIATE)
//   6. terrain_triangle_split.comp.glsl   recursive tri split (optional)
//      terrain_quad_instantiate.comp.glsl resolves quad instantiations
//      terrain_build_setup.comp.glsl     (BUILD_SETUP_TRIANGLE_INSTANTIATE, with the split)
//      terrain_triangle_instantiate.comp.glsl  (with the split)
//   7. vkCmdBuildClusterAccelerationStructureIndirectNV
//      -> CLAS instantiation from the tessellation-table templates
//      terrain_blas_setup_insertion.comp.glsl   BLAS slot setup
//   8. terrain_blas_clusters_insert.comp.glsl   pack CLAS pointers per BLAS
//      terrain_build_setup.comp.glsl    (BUILD_SETUP_STATS, no-split path only)
//   9. vkCmdBuildClusterAccelerationStructureIndirectNV  BLAS build
//   10. terrain_write_instances.comp.glsl   write VkASInstance records to TLAS
void TerrainVk::writeInstances(VkCommandBuffer cmd, Resources& res, const InstanceUpdateInfo& info, nvvk::ProfilerGpuTimer& profiler)
{
  // init() failed or returned early: there are no pipelines to bind.
  if(!m_initialized)
    return;

  // -------- Step 1: Tessellation rate adaptation --------
  applyTessellationRateAdaptation(info);

  // A hidden terrain only writes its instance removals (step 10). Freezing
  // takes effect once a build exists, so the instances never reference
  // BLASes that were never built.
  const bool clusters = m_clusters;
  const bool frozen       = m_freezeTessellation && m_blasBuilt;
  const bool doBuild      = clusters && info.enabled && (!frozen || !m_freezeDoesSkip);
  m_buildSkippedLastFrame = !doBuild;

  // FOREST_TERRAIN_STAGES=N (diagnostic) records only the first N of the
  // seven GPU stages below (steps 4-10); later stages are skipped.
  static const int stageLimit = [] {
    const char* value = std::getenv("FOREST_TERRAIN_STAGES");
    if(value == nullptr || value[0] == '\0')
      return 99;
    const int limit = std::atoi(value);
    LOGW("FOREST_TERRAIN_STAGES=%d: later terrain stages are skipped\n", limit);
    return limit;
  }();
  const auto stage = [&](int index) { return doBuild && index <= stageLimit; };

  if(doBuild && m_pixelsPerSegmentManual >= 1.0f)
  {
    m_pixelsPerSegment          = m_pixelsPerSegmentManual;
    m_buildingShaderio.tessRate = info.viewport.y / std::max(1.0f, m_pixelsPerSegmentManual);
  }

  // -------- Step 2: Per-frame shaderio update --------
  updatePerFrameShaderio(info);

  const uint32_t instanceCount = m_buildingShaderio.numInstances;

  // -------- Step 3: Pre-pass buffer fills + heap bind + push --------
  prePassFillsAndBind(cmd, res, info, doBuild, instanceCount);

  // -------- Steps 4-9: LOD, cluster instantiation, CLAS, BLAS clusters insert, BLAS build --------
  if(stage(1))
    dispatchCoarseLodPass(cmd, profiler);
  if(stage(2))
    dispatchFineLodPass(cmd, profiler);
  if(stage(3))
    dispatchClusterInstantiation(cmd, profiler);
  if(stage(4))
    dispatchClasAndBlasSetup(cmd, profiler);
  if(stage(5))
    dispatchBlasClustersInsert(cmd, profiler);
  if(stage(6))
  {
    dispatchBlasBuild(cmd, profiler, instanceCount);
    m_blasBuilt = true;
  }

  // -------- Step 10: TLAS instance writes --------
  if(clusters && 7 <= stageLimit)
  {
    dispatchTlasInstanceWrites(cmd, profiler, instanceCount);
  }

  memoryBarrier(cmd);
}

// Step 1: per-frame tessellation rate controller. Uses the previous frame's readback to keep
// fine_lod's vertex usage near targetGeneratedVertices: once usage leaves 60-90%, steps of at most
// 1% bring it back to 70-80%; x1.3 above 95% usage or on a fine-tile / cluster / split-stack / CLAS
// pool overflow. An overflow that persists at the coarsest rate
// is ignored until it stops. Skipped, camera included, while tessellation is frozen (after
// the first build).
void TerrainVk::applyTessellationRateAdaptation(const InstanceUpdateInfo& info)
{
  if(m_freezeTessellation && m_blasBuilt)
    return;

  m_buildingShaderio.viewPos        = info.eyePosition;
  m_buildingShaderio.viewProjMatrix = info.viewProjMatrix;

  // A hidden or frozen terrain skips the build, so the readback that follows
  // holds no build counters: keep the rate for that frame.
  if(m_buildSkippedLastFrame)
  {
    const float pixelsPerSegment = m_pixelsPerSegmentManual >= 1.0f ? m_pixelsPerSegmentManual : m_pixelsPerSegment;
    m_buildingShaderio.tessRate  = info.viewport.y / std::max(1.0f, pixelsPerSegment);
    return;
  }

  render_shaderio::TerrainShaderOutput* rb = (render_shaderio::TerrainShaderOutput*)m_info.readbackHostBuffer.mapping;
  const float                           vertexUsage = float(rb->numGenVertices) / float(m_info.targetGeneratedVertices);
  // Fine tiles, clusters, split triangles and CLAS data past their pools are
  // dropped as holes in the terrain, so an overflow of any of them also
  // triggers the emergency step.
  const float fineTileUsage = float(rb->numFineTiles) / float(std::max(m_info.maxFineTiles, 1u));
  const float clusterUsage  = float(rb->numGenClusters) / float(std::max(m_info.maxGeneratedClusters, 1u));
  const float clasDataUsage = float(rb->numGenClasData) / (float(std::max(m_info.maxGeneratedClasMiB, 1u)) * 1048576.f);
  const float splitUsage =
      m_info.useTriangleSplitting ? float(rb->numSplitTriangles) / float(std::max(m_info.maxSplitTriangles, 1u)) : 0.f;
  const bool  poolOverflow  = std::max({fineTileUsage, clusterUsage, clasDataUsage, splitUsage}) > 1.0f;
  const bool  overflowStep  = poolOverflow && !m_poolOverflowAtInit && !m_poolOverflowAtCoarsest;
  if(!poolOverflow)
  {
    m_pixelsPerSegmentBeforeOverflow = 0.f;
    m_poolOverflowAtCoarsest         = false;
    m_coarsestOverflowFrames         = 0;
  }

  if(m_pixelsPerSegmentManual >= 1.0f)
  {
    m_pixelsPerSegment          = m_pixelsPerSegmentManual;
    m_buildingShaderio.tessRate = info.viewport.y / std::max(1.0f, m_pixelsPerSegmentManual);
  }
  else
  {
    // m_pixelsPerSegment sets how coarse the tessellation is (higher = coarser);
    // tessRate = viewport.y / m_pixelsPerSegment. Small additive steps keep fine_lod
    // vertex usage near the target without the geometry popping a large
    // multiplicative correction would cause.
    if(overflowStep && m_pixelsPerSegment >= 256.f)
    {
      // Still overflowing at the coarsest rate: restore the rate from before the
      // overflow and leave the remaining holes to the pool sizes. Two readbacks in
      // a row confirm it.
      if(++m_coarsestOverflowFrames >= 2)
      {
        LOGW("Terrain cluster pools overflow even at the coarsest tessellation; parts of the terrain have holes\n");
        m_poolOverflowAtCoarsest = true;
        if(m_pixelsPerSegmentBeforeOverflow > 0.f)
          m_pixelsPerSegment = m_pixelsPerSegmentBeforeOverflow;
      }
    }
    else if(vertexUsage > 0.95f || overflowStep)
    {
      if(overflowStep && m_pixelsPerSegmentBeforeOverflow == 0.f)
        m_pixelsPerSegmentBeforeOverflow = m_pixelsPerSegment;
      // Emergency reduction: proportional, but mild enough to avoid a one-frame
      // collapse of triangle density; capped like the additive step.
      m_pixelsPerSegment = std::min(m_pixelsPerSegment * 1.3f, 256.f);
    }
    else if(m_rateSettling || vertexUsage > 0.9f || vertexUsage < 0.6f)
    {
      // Every rate change re-tessellates the whole terrain, so the rate holds while usage
      // drifts within 60-90% and, once it leaves that band, settles back to 70-80% in a few
      // dozen frames: usage scales as 1 / pixelsPerSegment^2, at most 1% per frame.
      m_rateSettling = vertexUsage > 0.8f || vertexUsage < 0.7f;
      if(m_rateSettling)
        m_pixelsPerSegment = std::clamp(m_pixelsPerSegment * std::clamp(std::sqrt(vertexUsage / 0.75f), 0.99f, 1.01f), 1.f, 256.f);
    }

    m_buildingShaderio.tessRate = info.viewport.y / std::max(1.0f, m_pixelsPerSegment);
  }
}

// Step 2: copy every per-frame field of the InstanceUpdateInfo into the
// terrain shaderio struct that's about to be uploaded into the
// m_buildingBuffer. Touches no GPU state.
void TerrainVk::updatePerFrameShaderio(const InstanceUpdateInfo& info)
{
  m_buildingShaderio.tlasInstanceDescriptors      = info.tlasInstanceDescriptors;
  m_buildingShaderio.useRegularTlas               = info.useRegularTlas ? 1 : 0;
  m_buildingShaderio.timeMs                       = info.timeMs;
  m_buildingShaderio.windEmitters                 = info.windEmitters;
  m_buildingShaderio.windEmitterCount             = info.windEmitterCount;
  m_buildingShaderio.windVelocity                 = info.windVelocity;
  m_buildingShaderio.windResolution               = info.windResolution;
  m_buildingShaderio.windGridSize                 = info.windGridSize;
  m_buildingShaderio.minEdgeLength                = m_minEdgeLength;
  m_buildingShaderio.writeInstances               = info.instanceWrites;
  m_buildingShaderio.writeInstancesCounterAddress = info.instanceWriteCountAddress;
  m_buildingShaderio.baseInstanceIndex            = m_info.baseInstanceIndex;
  m_buildingShaderio.hitGroupIndex       = shader_hit_groups::eClosestHitTerrain - shader_hit_groups::eClosestHit;
  m_buildingShaderio.uniqueInstanceIndex = m_uniqueInstanceIndex;
  m_buildingShaderio.scene               = info.scene->sceneBuffer.address;
  m_buildingShaderio.enabled             = info.enabled ? 1 : 0;
  m_buildingShaderio.useGlobalPartition  = info.useGlobalPartition ? 1 : 0;
  m_buildingShaderio.stampMap            = info.stampMap;
  m_buildingShaderio.stampMapSize        = info.stampMapSize;
  m_buildingShaderio.maxStampHeight      = info.maxStampHeight;
  m_buildingShaderio.terrainHeightScale  = info.terrain->maxHeight;
}

// Step 3: upload the freshly-updated building shaderio, clear the split-
// triangle stack + the per-instance BLAS-build-info ranges (only when a
// build is actually going to run this frame), bind the resource heaps,
// and push the initial TerrainShaderIO with buildSetup == 0.  The
// general memoryBarrier afterwards lets the next phase's compute shader
// observe the buffer fills.
//
// All per-dispatch state flows through `m_pushIO`: six buffer addresses,
// heap slots for the three images and two samplers, plus the buildSetup
// selector. A single `cmdBindHeaps` at the top of the function
// makes the heap binding current for the terrain pipeline sequence.
void TerrainVk::prePassFillsAndBind(VkCommandBuffer cmd, Resources& res, const InstanceUpdateInfo& info, bool doBuild, uint32_t instanceCount)
{
  vkCmdUpdateBuffer(cmd, m_buildingBuffer.buffer, 0, sizeof(m_buildingShaderio), &m_buildingShaderio);
  if(doBuild)
  {
    if(m_info.useTriangleSplitting)
    {
      vkCmdFillBuffer(cmd, m_splitBuffer.buffer, 0, m_splitBuffer.bufferSize, ~0);
    }
    vkCmdFillBuffer(cmd, m_dataBuffer.buffer, m_buildingShaderio.blasBuildInfos - m_dataBuffer.address,
                    sizeof(terrain_shaderio::BlasBuildInfo) * instanceCount, 0);
  }
  memoryBarrier(cmd);

  // Build the heap push struct. The buffer addresses are stable for the
  // lifetime of TerrainVk so they could be cached at init() time; rebuilding
  // every frame is cheap and keeps the shared bindless texture slot address fresh
  // when the scene grows; the cost is one struct copy.
  m_pushIO                             = {};
  m_pushIO.frameInfoAddress            = m_info.frameInfoBuffer.address;
  m_pushIO.tessTableAddress            = m_tessTable.m_ubo.address;
  m_pushIO.readbackAddress             = m_info.readbackDeviceBuffer.address;
  m_pushIO.geometriesAddress           = m_geometryBuffer.address;
  m_pushIO.buildingAddress             = m_buildingBuffer.address;
  m_pushIO.bindlessTextureSlotsAddress = info.bindlessTextureSlotsAddress;
  m_pushIO.bindlessTextureCount        = info.bindlessTextureCount;
  m_pushIO.heightMapTexSlot            = m_heightMapHeapSlot;
  m_pushIO.heightMapSamplerSlot        = m_heightMapSamplerHeapSlot;
  m_pushIO.materialMapTexSlot          = m_materialMapHeapSlot;
  m_pushIO.materialMapSamplerSlot      = m_materialMapSamplerHeapSlot;
  m_pushIO.waterSurfaceTexSlot         = m_waterSurfaceHeapSlot;
  m_pushIO.buildSetup                  = 0;

  // Earlier passes may have changed command-buffer descriptor state.
  // Re-bind the heaps before pushing TerrainShaderIO.
  if(res.resourceHeap != nullptr && res.resourceHeap->isSupported())
  {
    res.resourceHeap->cmdBindHeaps(cmd);
  }

  pushTerrainShaderIO(cmd, m_pushIO);
}

// Step 4: coarse LOD per coarse-tile (terrain_coarse_lod.comp.glsl), then
// the BUILD_SETUP_FINE_LOD setup pass which writes the indirect dispatch
// the next step consumes.
void TerrainVk::dispatchCoarseLodPass(VkCommandBuffer cmd, nvvk::ProfilerGpuTimer& profiler)
{
  // FrameSection is a scope-guard RAII type that closes the GPU
  // profiler section in its destructor; the variable is intentionally
  // unused after construction.
  nvvk::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Coarse Lod");

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeCoarseLod);

  vkCmdDispatch(cmd, (m_geometryShaderio.coarseTileCount + terrain_shaderio::COARSE_BATCH_SIZE - 1) / terrain_shaderio::COARSE_BATCH_SIZE,
                1, 1);

  // Each kernel of the build also writes what earlier ones wrote (counters,
  // packed instantiation records), so the barriers between them cover writes.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeBuildSetup);

  m_pushIO.buildSetup = terrain_shaderio::BUILD_SETUP_FINE_LOD;
  pushTerrainShaderIO(cmd, m_pushIO);
  vkCmdDispatch(cmd, 1, 1, 1);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT
                             | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
}

// Step 5: fine LOD pass (indirect dispatch over the per-fine-tile
// workitems written by BUILD_SETUP_FINE_LOD), then the
// BUILD_SETUP_QUAD_INSTANTIATE setup pass that emits the next indirect
// dispatch.
void TerrainVk::dispatchFineLodPass(VkCommandBuffer cmd, nvvk::ProfilerGpuTimer& profiler)
{
  nvvk::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Fine Lod");

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeFineLod);

  vkCmdDispatchIndirect(cmd, m_buildingBuffer.buffer, offsetof(terrain_shaderio::TerrainBuilding, dispatchFineLod));

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeBuildSetup);

  m_pushIO.buildSetup = terrain_shaderio::BUILD_SETUP_QUAD_INSTANTIATE;
  pushTerrainShaderIO(cmd, m_pushIO);
  vkCmdDispatch(cmd, 1, 1, 1);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT
                             | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
}

// Step 6: cluster instantiation. Optionally runs the recursive triangle
// split first (terrain_triangle_split.comp.glsl), always runs quad
// instantiate (indirect, written by step 5). When splitting is enabled,
// also runs BUILD_SETUP_TRIANGLE_INSTANTIATE + the triangle-instantiate
// dispatch so the next phase sees both quad and tri clusters.
void TerrainVk::dispatchClusterInstantiation(VkCommandBuffer cmd, nvvk::ProfilerGpuTimer& profiler)
{
  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection =
        profiler.cmdFrameSection(cmd, m_info.useTriangleSplitting ? "Prep Quad Instantiate & Split" : "Prep Quad Instantiate");

    if(m_info.useTriangleSplitting)
    {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeTriangleSplit);

      vkCmdDispatch(cmd,
                    (std::max(m_persistentThreads, terrain_shaderio::TRIANGLE_SPLIT_WORKGROUP) + terrain_shaderio::TRIANGLE_SPLIT_WORKGROUP - 1)
                        / terrain_shaderio::TRIANGLE_SPLIT_WORKGROUP,
                    1, 1);
    }

    // No barrier after the split kernel: the split clusters take the indices from
    // quadClusterCount on, which quad instantiate does not touch.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeQuadInstantiate);

    vkCmdDispatchIndirect(cmd, m_buildingBuffer.buffer, offsetof(terrain_shaderio::TerrainBuilding, dispatchQuadInstantiate));

    // The cluster build reads its instantiation infos and count as indirect data.
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                           VK_ACCESS_2_SHADER_WRITE_BIT,
                           VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT
                               | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
  }

  if(m_info.useTriangleSplitting)
  {
    nvvk::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Prep Tri Instantiate");

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeBuildSetup);

    m_pushIO.buildSetup = terrain_shaderio::BUILD_SETUP_TRIANGLE_INSTANTIATE;
    pushTerrainShaderIO(cmd, m_pushIO);
    vkCmdDispatch(cmd, 1, 1, 1);

    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                           VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT
                               | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeTriangleInstantiate);
    vkCmdDispatchIndirect(cmd, m_buildingBuffer.buffer, offsetof(terrain_shaderio::TerrainBuilding, dispatchTriangleInstantiate));

    // The cluster build reads its instantiation infos and count as indirect data.
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                           VK_ACCESS_2_SHADER_WRITE_BIT,
                           VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT
                               | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
  }
}

// Step 7: kick CLAS instantiation through
// vkCmdBuildClusterAccelerationStructureIndirectNV (templates -> CLAS
// addresses), then run terrain_blas_setup_insertion.comp.glsl to allocate
// per-BLAS slots from those clusters.
void TerrainVk::dispatchClasAndBlasSetup(VkCommandBuffer cmd, nvvk::ProfilerGpuTimer& profiler)
{
  nvvk::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Clas Instantiate / Build");

  VkClusterAccelerationStructureCommandsInfoNV cmdInfo = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
  VkClusterAccelerationStructureInputInfoNV inputs = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};

  // setup instantiation inputs
  inputs.maxAccelerationStructureCount = m_info.maxGeneratedClusters;
  inputs.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV;
  inputs.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV;
  inputs.opInput.pTriangleClusters     = &m_clusterTriangleInput;
  inputs.flags                         = kTerrainInstantiateFlags;

  cmdInfo.dstAddressesArray.deviceAddress = m_buildingShaderio.tempClusterAddresses;
  cmdInfo.dstAddressesArray.size          = sizeof(uint64_t) * m_info.maxGeneratedClusters;
  cmdInfo.dstAddressesArray.stride        = sizeof(uint64_t);

  // Explicit-destination path still requires a valid address that must not
  // overlap scratchData.
  cmdInfo.dstImplicitData = m_implicitDataBuffer.address;

  cmdInfo.srcInfosArray.deviceAddress = m_buildingShaderio.tempInstantiations;
  cmdInfo.srcInfosArray.size = sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV) * m_info.maxGeneratedClusters;
  cmdInfo.srcInfosArray.stride = sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV);

  cmdInfo.srcInfosCount = m_buildingBuffer.address + offsetof(terrain_shaderio::TerrainBuilding, genClusterCounter);

  cmdInfo.scratchData = m_scratchBuffer.address;
  cmdInfo.input       = inputs;
  vkCmdBuildClusterAccelerationStructureIndirectNV(cmd, &cmdInfo);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeBlasSetup);

  vkCmdDispatch(cmd, uint32_t(m_buildingShaderio.numInstances + terrain_shaderio::BLAS_BUILD_SETUP_WORKGROUP - 1) / terrain_shaderio::BLAS_BUILD_SETUP_WORKGROUP,
                1, 1);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                         VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT
                             | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
}

// Step 8: pack the per-cluster CLAS pointers into per-BLAS slots
// (terrain_blas_clusters_insert.comp.glsl). On the no-split path we also
// emit the BUILD_SETUP_STATS pass here -- on the split path
// BUILD_SETUP_TRIANGLE_INSTANTIATE wrote the same statistics in step 6.
void TerrainVk::dispatchBlasClustersInsert(VkCommandBuffer cmd, nvvk::ProfilerGpuTimer& profiler)
{
  nvvk::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Insert");

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeBlasClustersInsert);
  vkCmdDispatchIndirect(cmd, m_buildingBuffer.buffer, offsetof(terrain_shaderio::TerrainBuilding, dispatchBlasTempInsert));

  if(!m_info.useTriangleSplitting)
  {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeBuildSetup);
    m_pushIO.buildSetup = terrain_shaderio::BUILD_SETUP_STATS;
    pushTerrainShaderIO(cmd, m_pushIO);
    vkCmdDispatch(cmd, 1, 1, 1);
  }

  // The BLAS build reads its build infos and count as indirect data, and
  // writes the scratch range the CLAS instantiation used.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
                             | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
}

// Step 9: implicit-mode BLAS build over the packed per-instance cluster
// arrays. Outputs the BLAS addresses, consumed by the TLAS instance writer in
// step 10, and their sizes.
void TerrainVk::dispatchBlasBuild(VkCommandBuffer cmd, nvvk::ProfilerGpuTimer& profiler, uint32_t instanceCount)
{
  nvvk::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Blas Build");

  VkClusterAccelerationStructureCommandsInfoNV cmdInfo = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
  VkClusterAccelerationStructureInputInfoNV inputs = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};

  // setup blas inputs
  inputs.maxAccelerationStructureCount = instanceCount;
  inputs.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
  inputs.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
  inputs.opInput.pClustersBottomLevel  = &m_clusterBlasInput;
  inputs.flags                         = 0;

  // we feed the generated blas addresses directly into the ray instances
  cmdInfo.dstAddressesArray.deviceAddress = m_buildingShaderio.blasBuildAddresses;
  cmdInfo.dstAddressesArray.size          = sizeof(uint64_t) * inputs.maxAccelerationStructureCount;
  cmdInfo.dstAddressesArray.stride        = sizeof(uint64_t);

  cmdInfo.dstSizesArray.deviceAddress = m_buildingShaderio.blasBuildSizes;
  cmdInfo.dstSizesArray.size          = sizeof(uint32_t) * inputs.maxAccelerationStructureCount;
  cmdInfo.dstSizesArray.stride        = sizeof(uint32_t);

  cmdInfo.srcInfosArray.deviceAddress = m_buildingShaderio.blasBuildInfos;
  cmdInfo.srcInfosArray.size = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV) * inputs.maxAccelerationStructureCount;
  cmdInfo.srcInfosArray.stride = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);

  // srcInfosCount is the number of BLAS build-info records in srcInfosArray.
  // It must match the number of VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV
  // entries, i.e. numInstances. `blasClusterCounter` tracks the total number of
  // cluster references allocated across all BLASes (for address offsets), not the
  // number of BLAS infos; using it here can drive out-of-bounds srcInfosArray reads.
  cmdInfo.srcInfosCount = m_buildingBuffer.address + offsetof(terrain_shaderio::TerrainBuilding, numInstances);

  // in implicit mode we provide one big chunk from which outputs are sub-allocated
  cmdInfo.dstImplicitData = m_blasDataBuffer.address;

  cmdInfo.scratchData = m_scratchBuffer.address;
  cmdInfo.input       = inputs;
  vkCmdBuildClusterAccelerationStructureIndirectNV(cmd, &cmdInfo);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
}

// Step 10: TLAS / PTLAS instance writer, one instance per terrain BLAS. Always
// runs even when build is frozen so the TLAS rebuild path can pick up updated
// per-frame state.
void TerrainVk::dispatchTlasInstanceWrites(VkCommandBuffer cmd, nvvk::ProfilerGpuTimer& profiler, uint32_t instanceCount)
{
  nvvk::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Instance writes");

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeWriteInstances);
  vkCmdDispatch(cmd, (instanceCount + terrain_shaderio::TERRAIN_INSTANCES_WORKGROUP - 1) / terrain_shaderio::TERRAIN_INSTANCES_WORKGROUP,
                1, 1);
}

void TerrainVk::onUIRender()
{
  if(ImGui::CollapsingHeader("Terrain"))
  {
    if(!m_clusters)
    {
      ImGui::TextUnformatted("Terrain clusters are unavailable (FOREST_NO_TERRAIN).");
      return;
    }
    render_shaderio::TerrainShaderOutput* rb = (render_shaderio::TerrainShaderOutput*)m_info.readbackHostBuffer.mapping;
    ImGui::Checkbox("Skip build on freeze", &m_freezeDoesSkip);
    ImGui::SetItemTooltip("With \"Freeze terrain LOD\" on, skip the terrain rebuild\n(off: rebuild every frame from the frozen camera, for timing)");
    ImGui::Text("Fine tiles %.1f%% - %u/%u", 100.f * float(rb->numFineTiles) / float(m_info.maxFineTiles),
                rb->numFineTiles, m_info.maxFineTiles);
    if(m_info.useTriangleSplitting)
    {
      ImGui::Text("Split triangles %.1f%% - %u/%u", 100.f * float(rb->numSplitTriangles) / float(m_info.maxSplitTriangles),
                  rb->numSplitTriangles, m_info.maxSplitTriangles);
    }
    ImGui::Text("Quad clusters %u", rb->numActualClusters - rb->numTriangleClusters);
    ImGui::Text("Triangle clusters %u", rb->numTriangleClusters);
    ImGui::Text("Generated vertices %.1f%% (target) %.1f%% (max) - %u/%u",
                100.f * float(rb->numGenVertices) / float(m_info.targetGeneratedVertices),
                100.f * float(rb->numGenVertices) / float(m_info.maxGeneratedVertices), rb->numGenVertices,
                m_info.maxGeneratedVertices);
    ImGui::Text("Generated clusters %.1f%% - %u/%u", 100.f * float(rb->numGenClusters) / float(m_info.maxGeneratedClusters),
                rb->numGenClusters, m_info.maxGeneratedClusters);
    ImGui::Text("CLAS data %.1f%% - %u / %u MiB",
                100.f * float(rb->numGenClasData) / (float(1024 * 1024) * float(m_info.maxGeneratedClasMiB)),
                uint32_t(rb->numGenClasData / (1024 * 1024)), m_info.maxGeneratedClasMiB);

    ImGui::Separator();

    ImGui::Text("Pixels per segment: %.2f (higher is coarser)", m_pixelsPerSegment);
    float minEdgeCm = m_minEdgeLength * 100.0f;
    if(ImGui::SliderFloat("Min edge (cm)", &minEdgeCm, 1.0f, 50.0f, "%.1f"))
      m_minEdgeLength = minEdgeCm * 0.01f;
    ImGui::SliderFloat("Pixels per segment override (< 1 = auto)", &m_pixelsPerSegmentManual, 0.0f, 64.0f, "%.1f");

    ImGui::SliderInt("Target vertices", (int32_t*)&m_info.targetGeneratedVertices, std::min(1u << 16, m_info.maxGeneratedVertices),
                     m_info.maxGeneratedVertices, "%d vertices", ImGuiSliderFlags_AlwaysClamp);

    if(m_info.useTriangleSplitting)
    {
      // Clamped so the split dispatch stays within the guaranteed 65535 workgroups.
      const int32_t maxThreads = int32_t(65535u * terrain_shaderio::TRIANGLE_SPLIT_WORKGROUP);
      int32_t       value      = int32_t(m_persistentThreads);
      if(ImGui::InputInt("Split persistent threads", &value, 256, 512, 0)
         && (ImGui::IsItemDeactivatedAfterEdit() || ImGui::IsItemClicked()))
      {
        m_persistentThreads = uint32_t(std::clamp(value, int32_t(terrain_shaderio::TRIANGLE_SPLIT_WORKGROUP), maxThreads));
      }
      ImGui::SetItemTooltip("Threads of the persistent triangle-split kernel");
    }
  }
}

bool TerrainVk::initPipelines(Resources& res)
{
  nvutils::ScopedTimer st("Compiling terrain pipelines\n");

  shaderc::CompileOptions options(res.glslCompiler->options());
  options.AddMacroDefinition("TESS_USE_TRIANGLE_SPLITTING", fmt::format("{}", m_info.useTriangleSplitting ? 1 : 0));
  options.AddMacroDefinition("TESS_QUANTIZED_BOX", fmt::format("{}", m_info.useQuantizedBox ? 1 : 0));
  options.AddMacroDefinition("MAX_SPLIT_TRIANGLES", fmt::format("{}", m_info.maxSplitTriangles));
  options.AddMacroDefinition("MAX_FINE_TILES", fmt::format("{}", m_info.maxFineTiles));
  options.AddMacroDefinition("MAX_GENERATED_CLUSTER_DATA", fmt::format("{}", m_info.maxGeneratedClasMiB * 1024 * 1024));
  options.AddMacroDefinition("MAX_GENERATED_CLUSTERS", fmt::format("{}", m_info.maxGeneratedClusters));
  options.AddMacroDefinition("MAX_GENERATED_VERTICES", fmt::format("{}", m_info.maxGeneratedVertices));

  // One row per terrain kernel: source file, compiled module, pipeline handle
  // and the name used in error messages. The two triangle kernels are only
  // built when splitting is enabled. The table drives both the parallel
  // compile and the pipeline creation below, in this order.
  struct PipelineEntry
  {
    const char*                    path;
    shaderc::SpvCompilationResult& module;
    VkPipeline&                    pipeline;
    const char*                    name;
    bool                           enabled;
  };
  const bool          split     = m_info.useTriangleSplitting;
  const PipelineEntry entries[] = {
      {"shaders/terrain/terrain_blas_clusters_insert.comp.glsl", m_shaders.computeBlasClustersInsert,
       m_pipelines.computeBlasClustersInsert, "blas clusters insert", true},
      {"shaders/terrain/terrain_blas_setup_insertion.comp.glsl", m_shaders.computeBlasSetup,
       m_pipelines.computeBlasSetup, "blas setup", true},
      {"shaders/terrain/terrain_build_setup.comp.glsl", m_shaders.computeBuildSetup, m_pipelines.computeBuildSetup, "build setup", true},
      {"shaders/terrain/terrain_fine_lod.comp.glsl", m_shaders.computeFineLod, m_pipelines.computeFineLod, "fine lod", true},
      {"shaders/terrain/terrain_coarse_lod.comp.glsl", m_shaders.computeCoarseLod, m_pipelines.computeCoarseLod, "coarse lod", true},
      {"shaders/terrain/terrain_quad_instantiate.comp.glsl", m_shaders.computeQuadInstantiate,
       m_pipelines.computeQuadInstantiate, "quad instantiate", true},
      {"shaders/terrain/terrain_triangle_instantiate.comp.glsl", m_shaders.computeTriangleInstantiate,
       m_pipelines.computeTriangleInstantiate, "triangle instantiate", split},
      {"shaders/terrain/terrain_triangle_split.comp.glsl", m_shaders.computeTriangleSplit,
       m_pipelines.computeTriangleSplit, "triangle split", split},
      {"shaders/terrain/terrain_write_instances.comp.glsl", m_shaders.computeWriteInstances,
       m_pipelines.computeWriteInstances, "write instances", true},
  };

  {
    std::vector<std::thread> compileThreads;
    scene::WorkerExceptions  errors;
    {
      scene::JoinThreadsOnExit joinGuard(compileThreads);
      for(const PipelineEntry& entry : entries)
      {
        if(!entry.enabled)
          continue;
        compileThreads.emplace_back([&res, &options, &entry, &errors] {
          errors.run([&]() { entry.module = res.compileShader(entry.path, shaderc_glsl_compute_shader, &options); });
        });
      }
    }
    errors.rethrowFirst();
  }

  if(!res.verifyShaders(m_shaders))
  {
    LOGE("Terrain shader compilation failed; see the compiler output above.\n");
    return false;
  }

  // Heap-only compute pipelines: no descriptor set layout and no push-constant
  // range; state arrives through the heap binding and vkCmdPushDataEXT.  Per
  // VK_EXT_descriptor_heap, heap pipelines MUST have VkPipelineLayout =
  // VK_NULL_HANDLE; mixing a real layout with
  // VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT is a validation error.
  VkPipelineCreateFlags2CreateInfo flagsInfo{};
  flagsInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO;
  flagsInfo.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;

  VkShaderModuleCreateInfo    shaderInfo;
  VkComputePipelineCreateInfo compInfo = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  compInfo.pNext                       = &flagsInfo;
  compInfo.stage                       = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  compInfo.stage.stage                 = VK_SHADER_STAGE_COMPUTE_BIT;
  compInfo.stage.pName                 = "main";
  compInfo.stage.pNext                 = &shaderInfo;
  compInfo.layout                      = VK_NULL_HANDLE;

  bool ok = true;
  for(const PipelineEntry& entry : entries)
  {
    if(!entry.enabled)
      continue;
    shaderInfo       = res.glslCompiler->makeShaderModuleCreateInfo(entry.module);
    const VkResult r = vkCreateComputePipelines(res.device, res.pipelineCache, 1, &compInfo, nullptr, &entry.pipeline);
    if(r != VK_SUCCESS)
    {
      LOGE("Terrain pipeline '%s' could not be created (VkResult %d)\n", entry.name, int32_t(r));
      if(res.shaderFailureIsFatal)
        res.exitOnFatalShaderFailure(std::string("Terrain pipeline ") + entry.name + " could not be created");
      entry.pipeline = VK_NULL_HANDLE;
      ok             = false;
    }
  }

  return ok;
}

void TerrainVk::deinitPipelines(Resources& res)
{
  // Heap-only: the pipelines have no VkPipelineLayout to destroy.
  res.destroyPipelines(m_pipelines);
}

bool TerrainVk::reinitPipelines(Resources& res)
{
  // Build the new set first: a shader edit that fails to compile keeps the
  // previous pipelines bound instead of leaving null handles for the next frame.
  Pipelines previous = m_pipelines;
  m_pipelines        = {};
  if(!initPipelines(res))
  {
    res.destroyPipelines(m_pipelines);
    m_pipelines = previous;
    return false;
  }
  // The previous set may still be executing.
  vkDeviceWaitIdle(res.device);
  res.destroyPipelines(previous);
  return true;
}

void TerrainVk::initGeneratedClas(Resources& res, const InitInfo& info)
{
  m_clusterTriangleInput = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV};
  m_clusterTriangleInput.maxClusterUniqueGeometryCount = 1;
  m_clusterTriangleInput.maxGeometryIndexValue         = 0;
  m_clusterTriangleInput.minPositionTruncateBitCount   = info.minPositionTruncateBitCount;
  m_clusterTriangleInput.vertexFormat                  = VK_FORMAT_R32G32B32_SFLOAT;
  m_clusterTriangleInput.maxClusterTriangleCount       = m_tessTable.m_maxTriangles;
  m_clusterTriangleInput.maxClusterVertexCount         = m_tessTable.m_maxVertices;
  m_clusterTriangleInput.maxTotalVertexCount           = info.maxGeneratedVertices;
  m_clusterTriangleInput.maxTotalTriangleCount = m_maxTotalClusters * m_clusterTriangleInput.maxClusterTriangleCount;

  // Templated instantiation: clusters built from the tessellation table templates,
  // sized large enough to fit any visible terrain cluster.
  {
    VkClusterAccelerationStructureInputInfoNV inputs = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
    inputs.maxAccelerationStructureCount             = info.maxGeneratedClusters;
    inputs.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV;
    // Same mode as dispatchClasAndBlasSetup(), which instantiates into explicit destinations.
    inputs.opMode                    = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV;
    inputs.opInput.pTriangleClusters = &m_clusterTriangleInput;
    inputs.flags                     = kTerrainInstantiateFlags;
    VkAccelerationStructureBuildSizesInfoKHR sizesInfo = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetClusterAccelerationStructureBuildSizesNV(res.device, &inputs, &sizesInfo);
    m_scratchSize = std::max(m_scratchSize, sizesInfo.buildScratchSize);
  }
}

void TerrainVk::initGeneratedBlas(Resources& res, const InitInfo& info)
{
  uint32_t numInstances = m_geometryShaderio.instanceCount.x * m_geometryShaderio.instanceCount.y;

  m_clusterBlasInput = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV};

  m_clusterBlasInput.maxClusterCountPerAccelerationStructure = m_info.maxGeneratedClusters;
  m_clusterBlasInput.maxTotalClusterCount                    = m_maxTotalClusters;

  VkClusterAccelerationStructureInputInfoNV inputs = {VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
  inputs.maxAccelerationStructureCount             = numInstances;
  inputs.opMode                                    = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
  inputs.opType                       = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
  inputs.opInput.pClustersBottomLevel = &m_clusterBlasInput;
  inputs.flags                        = 0;

  VkAccelerationStructureBuildSizesInfoKHR sizesInfo = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  vkGetClusterAccelerationStructureBuildSizesNV(res.device, &inputs, &sizesInfo);
  m_scratchSize = std::max(m_scratchSize, sizesInfo.buildScratchSize);

  m_blasDataSize = sizesInfo.accelerationStructureSize;
}

// Computes the static, per-terrain shader I/O header (`TerrainGeometry`):
// tile counts, world<->grid<->texture transforms, and the BLAS instance grid.
// Also reserves the TLAS slots for terrain instances on the scene side.
void TerrainVk::initGeometry(Resources& res, const InitInfo& info, SceneVk& scene)
{
  m_geometryShaderio = {};

  m_geometryShaderio.tileCount = terraingen::computeTerrainTileCount(*m_terrain, info.coarseTileStride);

  uint32_t coarseCount               = m_geometryShaderio.tileCount.x * m_geometryShaderio.tileCount.y;
  m_geometryShaderio.coarseTileCount = coarseCount;

  m_geometryShaderio.instanceStride = glm::uvec2(m_info.blasStride, m_info.blasStride);
  m_geometryShaderio.instanceCount = (m_geometryShaderio.tileCount + m_info.blasStride - 1u) / m_geometryShaderio.instanceStride;

  m_geometryShaderio.instanceOffset = glm::vec2(-m_terrain->size.x * 0.5f, -m_terrain->size.y * 0.5f);

  m_geometryShaderio.gridResolution = (m_geometryShaderio.tileCount * terraingen::TILE_SIZE);

  m_geometryShaderio.gridToPhysical =
      glm::vec2(float(double(m_terrain->size.x) / double(m_geometryShaderio.gridResolution.x)),
                float(double(m_terrain->size.y) / double(m_geometryShaderio.gridResolution.y)));

  m_geometryShaderio.gridToTexture = glm::vec2(float(double(1) / double(m_geometryShaderio.gridResolution.x)),
                                               float(double(1) / double(m_geometryShaderio.gridResolution.y)));

  m_geometryShaderio.physicalToTexture =
      glm::vec2(float(double(1) / double(m_terrain->size.x)), float(double(1) / double(m_terrain->size.y)));
  m_geometryShaderio.heightScale       = m_terrain->maxHeight;
  m_geometryShaderio.materialBaseIndex = m_materialBaseIndex;

  m_geometryShaderio.boxScale = glm::vec3(m_terrain->size.x, m_terrain->maxHeight, m_terrain->size.y) * 2.0f;
  m_geometryShaderio.invBoxScale = glm::vec3(0.5f) / glm::vec3(m_terrain->size.x, m_terrain->maxHeight, m_terrain->size.y);

  // Read through its device address: by the terrain compute pipelines from
  // their push constant (TerrainShaderIO::geometriesAddress) and by the RT
  // pipelines from SceneData::terrainGeometries.
  NVVK_CHECK(res.allocator->createBuffer(m_geometryBuffer, sizeof(terrain_shaderio::TerrainGeometry),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                             | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
  NVVK_DBG_NAME(m_geometryBuffer.buffer);

  res.memoryTracker.addResource("Terrain static", {MemoryTracker::eDeviceBuffer, m_geometryBuffer.bufferSize});

  res.simpleUploadBuffer(m_geometryBuffer, &m_geometryShaderio);

  m_uniqueInstanceIndex = 0;
  if(m_clusters)
  {
    uint32_t instanceCount = m_geometryShaderio.instanceCount.x * m_geometryShaderio.instanceCount.y;
    // add instances
    m_uniqueInstanceIndex = scene.reserveInstanceIds(instanceCount);
    for(uint32_t i = 0; i < instanceCount; i++)
    {
      scene.instances.push_back({0, m_materialBaseIndex});
    }
  }
}
