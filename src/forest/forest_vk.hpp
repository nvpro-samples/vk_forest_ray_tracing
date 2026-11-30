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

#pragma once

// forest_vk.hpp --- Vulkan-side forest renderer.  ForestVk owns:
//   - the per-element BLAS / CLAS / OMM micromap GPU resources (forest_vk_init.cpp,
//     forest_vk_accel.cpp, forest_vk_clusters.cpp);
//   - the compute pipelines that drive the per-frame multi-pass plant
//     instancing pipeline (forest_vk_pipelines.cpp), enumerated by PipelineType
//     in stage order (e1CleanupPartitions -> e6WriteInstances);
//   - the per-frame dispatcher that runs those passes (forest_vk_write_instances.cpp).
// Inputs come from a forestgen::Forest (CPU-side bake; see forest_generator.hpp).
// Pipeline ordering must match the forest_*.comp shader naming convention --- see
// forest_vk_write_instances.cpp for the canonical pass list.

#include <vulkan/vulkan_core.h>
#include <algorithm>
#include <array>
#include <string>
#include "nvutils/logger.hpp"
#include "forest_generator.hpp"
#include "resources.hpp"
#include "nvvk/descriptors.hpp"
#include "nvvk/acceleration_structures.hpp"
#include "shaders/forest/forest_shaderio.h"
#include "scene_vk.hpp"
#include "nvvk/profiler_vk.hpp"
#include "accel_tlas.hpp"
#include "accel_partitioned.hpp"  // FOREST_PTLAS_UPDATE_PATH
#include "terrain_texture_baker.hpp"
#include <ommlod_vk.h>

// True for element geometries that get their own vertex/index buffers and BLAS:
// not a cluster kind (forest_vk_clusters.cpp builds those) and not empty.  An
// empty eGeometryTemporary is the normal warm-cache state (its data lives in the
// bake-inputs side-car, see ForestBakeInputs); any other empty geometry is
// reported when `logUnexpectedEmpty` is set.
inline bool isElementGeometryUploadable(const forestgen::PlantElementGeometry& geometry, size_t geometryIndex, bool logUnexpectedEmpty)
{
  if(geometry.geometryKind == forestgen::eGeometryCluster || geometry.geometryKind == forestgen::eGeometryMergedCluster)
    return false;

  if(geometry.triangles.empty())
  {
    if(logUnexpectedEmpty && geometry.geometryKind != forestgen::eGeometryTemporary)
      LOGE("ForestVk::uploadElementGeometries: Geometry %d has no triangles, skipping upload.\n", int32_t(geometryIndex));
    return false;
  }
  return true;
}

// FOREST_NO_TRIFETCH=1 (diagnostic): the forest hit shaders read vertex
// positions from the geometry buffers instead of fetching them from the BLAS;
// terrain hits still fetch.
bool forestNoTrifetchEnv();

class ForestVk
{
public:
  struct InitInfo
  {
    forestgen::Forest* forest;
    uint32_t           baseInstanceIndex;
    uint32_t           maxInstanceBudget;
  };


  uint32_t init(Resources& res, const InitInfo& info, SceneVk& scene);

  void deinit(Resources& res, SceneVk& scene);

  void bakeHeightMaps(Resources& res, SceneVk& scene);

  enum WindMode
  {
    eRandomBreeze,
    eCustomWind
  };

  struct LodWriteInfo
  {
    bool     enabled;
    bool     globalPartition;
    uint32_t minimalScreenCoverage     = 2u;  // pixels
    uint32_t animMinimalScreenCoverage = 2u;  // pixels
  };

  struct MicromapWriteInfo
  {
    uint32_t subdivisionLevel;
    // material index for the first source material. Sparse data entries store an offset from this base index.
    uint32_t baseMaterialIndex;
    // omm group
    uint32_t group;

    // index of first sparse block for this OMM
    uint32_t sparseBlockIndex;

    // distance range of projected triangles to the OMM triangle
    glm::vec2 distanceRange;
  };

  struct InstanceWriteInfo
  {
    glm::vec3 eyePosition;
    uint64_t  instanceWriteCountAddress;
    uint64_t  instanceWrites;
#if FOREST_PTLAS_UPDATE_PATH
    uint64_t instanceUpdateCountAddress;
    uint64_t instanceUpdates;
#endif
    uint32_t frameIndex = 0;
    bool     enabled    = true;

    // Regular TLAS support
    uint64_t tlasInstanceDescriptors = 0;
    bool     useRegularTlas          = false;

    SceneVk* scene;

    WindMode   windMode;
    float      windStrength;
    glm::uvec2 windResolution;

    // Trail of recent player positions, rebuilt each frame by
    // PlayerWakeTracker. Copied straight into ShaderParameters::playerWake.
    player_wake_shaderio::PlayerWake playerWake;
    bool                             freezeLod;
    glm::mat4                        viewProjection;
    uint64_t                         touchedPartitionsWritten;
    uint64_t                         touchedPartitionsUpdated;
    uint32_t                         partitionCount;
    uint32_t                         useVisibilityBasedUpdate;

    uint32_t resetPtlas;
    float    timeMs;

    float animationStopDistance;

    LodWriteInfo lodWriteInfos[forest_shaderio::RENDER_LOD_COUNT];

    nvvk::ProfilerGpuTimer* profiler = nullptr;

    bool    useMinLodOverride = false;
    int32_t minLodOverride    = 0;
    bool    useMaxLodOverride = false;
    int32_t maxLodOverride    = forest_shaderio::RENDER_PLANT_LOD_COUNT - 1;
    float   lodSwitchDistanceFactor{1.f};
    float   outOfFrustumDistanceMultiplier{8.f};

    // Adaptive LOD budget: scales lodSwitchDistanceFactor down while the item
    // pool sized at load time is nearly full, and back up once it has room.
    // Occupancy above highOccupancy pulls the LOD distances in, below
    // lowOccupancy lets them recover; the band between holds.
    bool  adaptiveLodBudget{true};
    float adaptiveLodBudgetHighOccupancy{0.97f};
    float adaptiveLodBudgetLowOccupancy{0.95f};
    float adaptiveLodBudgetMinFactor{0.5f};

    // Wind-based LOD influence: push LOD towards finer detail when wind is strong
    float windLodInfluence{0.05f};    // LOD reduction per m/s of wind speed
    float windLodMaxReduction{2.0f};  // Maximum LOD levels to reduce due to wind

    uint32_t selectedPlantIndex{~0u};        // ~0: all plants use full instance mask (0xFF)
    uint32_t selectedNodeIndexInPlant{~0u};  // ~0: plant-level filter only; else specific node
    uint32_t pickQueryInstanceIndex{~0u};    // one-shot TLAS slot -> stable node index resolve
  };

  void writeInstances(VkCommandBuffer cmd, Resources& res, const InstanceWriteInfo& info);

private:
  // -------- writeInstances() per-pass helpers --------
  // Declared in stage order. The orchestrator in forest_vk_write_instances.cpp
  // owns pass selection, profiler sections and the between-pass barriers, except
  // after the two multi-dispatch helpers (dispatchPtlasPartitionPasses,
  // dispatchAllocateNearPlants), which end with their own; the helpers bind,
  // push, dispatch and add their intra-pass barriers.
  //
  // ResetReadbackCounters: zero the per-frame ForestShaderOutput counters
  //   that downstream passes will atomically increment. On a PTLAS reset frame
  //   it also zeroes the group-state and per-LOD census counters, which
  //   forest_2 / forest_3 then recount from scratch.
  void resetReadbackCounters(VkCommandBuffer cmd, const InstanceWriteInfo& info);
  // BuildShaderParameters: populate shaderParams from m_forest / member state
  // and the per-frame InstanceWriteInfo.
  void buildShaderParameters(const InstanceWriteInfo& info, forest_shaderio::ShaderParameters& shaderParams) const;
  // Adaptive LOD budget controller: updates m_lodBudgetThrottle from the last
  // readback's item occupancy and canceled allocations.
  void updateLodBudgetThrottle(const InstanceWriteInfo& info);
  // Pass 1: zero the per-zone instance counters; when frameIndex == 0 (a full
  // renderer reset, also a PTLAS reset; camera motion does not set it) also
  // reset the zone->partition table.
  void dispatchCleanupPartitions(VkCommandBuffer cmd, const InstanceWriteInfo& info, const forest_shaderio::ShaderIO& shaderIO);
  // Pass 2: advance each group's INDIVIDUAL/GEOMETRY/HEIGHTMAP state and emit
  // the group ops pass 3 consumes.
  void dispatchUpdateGroups(VkCommandBuffer cmd, const forest_shaderio::ShaderIO& shaderIO);
  // Pass 3: drive per-plant near/far transitions from group ops.
  void dispatchRegisterPlants(VkCommandBuffer cmd, const forest_shaderio::ShaderIO& shaderIO);
  // Pass 3.z1 / 3.z2 / 3.z3: PTLAS-only partition pipeline.
  // Mutates shaderIO.passId across mip levels.
  void dispatchPtlasPartitionPasses(VkCommandBuffer cmd, const InstanceWriteInfo& info, forest_shaderio::ShaderIO& shaderIO);
  // Pass 4: reclaim items flagged for deallocation back into the free ring.
  void dispatchCleanupItems(VkCommandBuffer cmd, const forest_shaderio::ShaderIO& shaderIO);
  // Pass 5: allocate near plants via per-bucket indirect dispatches.
  // Mutates shaderIO.passId across buckets.
  void dispatchAllocateNearPlants(VkCommandBuffer cmd, forest_shaderio::ShaderIO& shaderIO);
  // Pass 6: emit final TLAS / PTLAS instance descriptors.
  void dispatchWriteInstancesPass(VkCommandBuffer cmd, const forest_shaderio::ShaderIO& shaderIO);

public:
  bool               recompilePipelines(Resources& res);
  [[nodiscard]] bool initPipelines(Resources& res);
  void               deinitPipelines(Resources& res);

  void allocateElementScratch(Resources& res, const std::vector<uint32_t>& ommGeometryIndices, const std::vector<uint32_t>& regularGeometryIndices);
  void onUIRender();

  inline uint32_t getMaxInstancesInGlobalPartition() const { return 1 + (uint32_t)m_forest->groups.size(); }

  inline uint32_t getCurrentInstanceCount() const
  {
    if(m_readback)
    {
      return m_readback->instanceCountInPtlas;
    }
    else
    {
      return 0;
    }
  }

  // Bones the player wake deflected on the last frame -- the only measure of
  // whether the player is actually in contact with foliage. Trails rendering by
  // a frame, which is inaudible.
  inline uint32_t getPlayerWakePushedBones() const { return m_readback ? m_readback->playerWakePushedBones : 0u; }

  inline bool instanceBudgetExceeded() const
  {
    if(m_readback)
    {
      // A free count of zero means the final valid slot is in use, not that an
      // allocation failed. Counts allocation requests dropped by a full request
      // list (forest_2 / forest_3) and slot claims that failed in forest_5.
      return m_readback->canceledAllocations != 0;
    }

    return false;
  }

  // Share of the item pool in use as of the last readback, in [0, 1].
  inline float getItemOccupancy() const
  {
    if(m_readback == nullptr || m_itemCount == 0)
      return 0.f;
    const uint32_t freeItems = uint32_t(std::clamp(m_readback->freeItemsCount, 0, int32_t(m_itemCount)));
    return float(m_itemCount - freeItems) / float(m_itemCount);
  }

  // Multiplier the adaptive LOD budget applies to lodSwitchDistanceFactor.
  inline float getLodBudgetThrottle() const { return m_lodBudgetThrottle; }

  // Largest PTLAS instance count read back since init (writeInstances folds
  // in every frame's readback).
  inline uint32_t getMaxInstanceCountInPtlas() const { return m_maxInstanceCountInPtlas; }

  nvvk::Image*         m_terrainHeightMap = nullptr;
  terraingen::Terrain* m_terrain          = nullptr;

  // Descriptor-heap slots of the terrain height map, forwarded into every
  // forest_shaderio::ShaderIO push payload.  Owned by TerrainVk and copied here
  // when the renderer builds the scene, together with m_terrainHeightMap.
  uint32_t m_terrainHeightMapTexSlot     = 0u;
  uint32_t m_terrainHeightMapSamplerSlot = 0u;

  // Bindless material-texture slot table forwarded to the terrain texture
  // baker's ShaderIO push block: Renderer::m_rtBindlessTextureSlotsBuffer, the
  // same table the RT pipeline samples through.  Filled by the renderer right
  // before bakeHeightMaps() and forwarded through TextureBakerInfo; no baker
  // shader samples material textures (forest_shaderio.h's MAT_EVAL_TEXTURE
  // override clamps to slot 0 if either is null).  Left at {0, 0} when nothing
  // is baked.
  uint64_t m_bindlessTextureSlotsAddress = 0u;
  uint32_t m_bindlessTextureCount        = 0u;

private:
  uint32_t m_firstGeometryIndex{0u};

  // Cross-phase scratch state for ForestVk::init(); defined at file scope in
  // forest_vk_init.cpp and does not outlive the init call.
  struct ForestInitContext;

  // -------- ForestVk::init() phase helpers --------
  // Declared in call order. forest_vk_init.cpp documents what each one reads
  // and writes next to its definition.
  // Step 1: validate info, create pipelines and the uniform buffer, upload materials.
  bool initEarlySetupAndMaterialUpload(Resources& res, const InitInfo& info, SceneVk& scene, ForestInitContext& ctx);
  // Step 2: upload OMM descriptors and element geometry, build the reference BLASes.
  bool uploadGeometriesAndCreateReferenceBlases(Resources& res, SceneVk& scene, ForestInitContext& ctx);
  // Step 3: publish the element Geometry rows and upload the scene descriptors.
  void publishGeometryAddressesAndUploadScene(Resources& res, SceneVk& scene);
  // Step 4: load or bake the OMMs, then build the cluster and OMM-baked BLASes.
  bool runOpacityMicromapBaking(Resources& res, SceneVk& scene, ForestInitContext& ctx);
  // Step 5: compact every element BLAS.
  void finalizeBlasCompaction(Resources& res, ForestInitContext& ctx);
  // Step 6: choose the allocation bucket slot sizes from the LOD node counts.
  void computeAllocBuckets();
  // Step 7: build and upload the per-(uniquePlant, LOD) skeleton buffers.
  void buildAndUploadSkeletons(Resources& res);
  // Step 8: size the plant / group vectors and fill the GPU unique-plant records.
  void fillUniquePlantsState(ForestInitContext& ctx);
  // Step 9: fill the GPU plant records and plant states.
  void fillPlantsState(ForestInitContext& ctx);
  // Step 10: per-group AABB Y range and LOD distances, max stamp height, max group BLAS size.
  void computeGroupAabbs(ForestInitContext& ctx);
  // Step 11: pack plant positions, check the group order, drop empty groups, add the ungrouped group.
  void finalizeGroupsAndPlants(ForestInitContext& ctx);
  // Step 12: build the PlantNode array and the matching scene instances.
  void buildPlantNodesArray(SceneVk& scene, ForestInitContext& ctx);
  // Step 13: create and upload the runtime plant / group buffers.
  void uploadRuntimeBuffers(Resources& res, ForestInitContext& ctx);
  // Step 14: set up the readback buffer, PTLAS item lists and allocation requests.
  void initReadbackAndPtlasState(Resources& res, const InitInfo& info);
  // Step 15: init the heightmap-stamp texture baker.
  void initTextureBaker(Resources& res);

public:
  // Frees the geometry buffers only the heightmap bake reads. Must run after
  // bakeHeightMaps(), which calls it; a disabled forest (no plants or a failed
  // init) calls it directly.
  void freeBakingResiduals(Resources& res);

  std::vector<CompactableAccel> m_elementAccelerationStructures;

  std::vector<GeometryBuffers> m_elementGeometries;

  nvvk::Buffer m_elementScratchBuffer;

  forestgen::Forest* m_forest = nullptr;

  uint32_t m_numActiveGroups  = 0;
  uint64_t m_maxGroupBlasSize = 0;

  // Full-scale value of the stamp entry's 5-bit height field in meters, derived
  // in computeGroupAabbs from the tallest asset that can actually stamp.
  float m_maxStampHeight = 0.f;

  // Stage order of the per-frame compute pipeline.  Numeric prefixes (1, 2, 3, 3.z1, ...)
  // mirror the shader filenames (forest_1_cleanup_partitions.comp ...) so that adding a
  // stage requires touching this enum, getShaderFileName, and writeInstances together.
  enum PipelineType : uint32_t
  {
    e1CleanupPartitions,
    e2UpdateGroups,
    e3RegisterPlants,
    e3Z1PropagateZoneOccupancy,
    e3Z2AllocatePartitions,
    e3Z3FinalizePartitions,
    e4CleanupItems,
    e5AllocateNearPlants,
    e6WriteInstances,
    ePipelineCount
  };

  std::array<VkPipeline, ePipelineCount> m_pipelines{};

  // Every forest pipeline is heap-only and consumes forest_shaderio::ShaderIO via
  // vkCmdPushDataEXT after writeInstances() binds the resource heaps.  The OMM bake
  // pipeline receives its bake TLAS as ommlod_GpuOmmBakeConstants::tlasAddress;
  // m_ommBakePipeline owns only the VkPipeline handle.
  VkPipeline            m_ommBakePipeline{};
  ommlod_VkBakeContext* m_ommBakeCtx = nullptr;

  struct AccelerationStructureBuildData
  {
    std::vector<nvvk::AccelerationStructureBuildData>               blasBuildData;
    std::vector<VkAccelerationStructureTrianglesOpacityMicromapEXT> micromapInfos;

    VkDeviceSize maxScratchSize = {};
  };

  void fillAccelerationStructureBuildData(Resources&                      res,
                                          AccelerationStructureBuildData& blasBuildData,
                                          const std::vector<uint32_t>&    geometryIndices);
  void createElementAccelerationStructures(VkCommandBuffer cmd, Resources& res, const std::vector<uint32_t>& geometryIndices);
  void uploadElementGeometries(Resources& res, uint32_t baseMaterialIndex);

  void createOpacityMicromapBuffer(VkCommandBuffer cmd, Resources& res);
  // Returns false when a micromap's subdivision level exceeds 12 or the OMM data
  // exceeds the 32-bit VkMicromapTriangleEXT::dataOffset range.
  bool uploadOpacityMicromapDesc(Resources& res, uint32_t baseMaterialIndex);
  bool generateOpacityMicromapData(Resources& res, SceneVk& scene, uint32_t baseMaterialIndex, uint32_t pass);

private:
  // Cross-phase scratch state for generateOpacityMicromapData(); defined at
  // file scope in forest_vk_accel.cpp and lives for a single bake call.
  struct OmmBakeContext;

  // -------- generateOpacityMicromapData() phase helpers --------
  // Step 1: create the device-side allocator counter buffer + its host
  //         readback companion. Both live for the duration of the bake.
  void prepareOmmAllocatorBuffers(Resources& res, OmmBakeContext& ctx);
  void destroyOmmBakeDispatchBuffers(Resources& res, OmmBakeContext& ctx);
  void destroyOmmBakeContext(Resources& res, OmmBakeContext& ctx);

  // Step 2 (per-geometry): upload one micromap geometry's source buffers
  //         (groups, group offsets, per-source-tri material indices),
  //         compute its bake instances + model radius via ommlod, append
  //         them to the cross-geometry instance/target arrays, build the
  //         per-OMM descs, fill ommlod targets and sort them by group.
  //          Returns false if ommlod_computeBakeInstances or
  //          ommlod_fillOmmBakeTargets reports a count mismatch (degenerate
  //          AABBs etc.) so the caller can abort.
  bool appendMicromapGeometryBakeInputs(Resources& res, OmmBakeContext& ctx, uint32_t mi, uint32_t baseMaterialIndex);

  // Step 3: aggregate the cross-geometry instance / target / group-offset
  //         arrays into device buffers, flush their uploads, and build the
  //         bake TLAS into ctx on cmd.
  void buildOmmBakeTlas(Resources& res, OmmBakeContext& ctx, VkCommandBuffer cmd);

  // Step 4: reuse ommDescs to assemble the per-OMM bake parameter array,
  //         sort it by subdivision level, build the per-level histogram,
  //         and upload the resulting params to the device. Returns false if
  //         ommlod_fillOmmBakeParams reports a count mismatch.
  bool uploadOmmBakeParams(Resources& res, OmmBakeContext& ctx, uint32_t baseMaterialIndex);

  // Step 5: bind the bake TLAS and record one ommlod compute dispatch per
  //         subdivision level for which the histogram has a non-zero count.
  //         Returns false if ommlod_vk_recordBake rejects a dispatch.
  bool dispatchOmmBakePasses(Resources& res, SceneVk& scene, OmmBakeContext& ctx, uint32_t pass);

  // Step 6: destroy the transient bake buffers; on pass 0, read back the
  //         sparse-allocator size and size + create m_ommSparseDataBuffer.
  //         Returns false if the pass-0 readback observed zero blocks
  //         (treated as an allocator failure that aborts bring-up).
  bool finalizeOmmBakeAndReadback(Resources& res, OmmBakeContext& ctx, uint32_t pass);

public:
  void discardBakingGeometry(Resources& res);
  void trackGeometryMemory(Resources& res);

  // The buffers the `_omm_data_` cache stores, in file order; the record count
  // is shared with forestgen::hasForestOmmDataCache through the array size.
  std::array<std::pair<nvvk::Buffer*, std::string>, forestgen::kForestOmmDataCacheRecordCount> getOmmBuffers();

  /** OMM sparse buffer base addresses and counts for scene upload (zero when no OMMs). */
  uint64_t getOmmSparseBlocksAddress() const;
  uint64_t getOmmSparseDataAddress() const;
  uint32_t getOmmSparseBlockCount() const;
  uint32_t getOmmSparseDataCount() const;

  bool readOmmData(Resources& res);
  bool writeOmmData(Resources& res);

  nvvk::Buffer m_groups;
  nvvk::Buffer m_plants;
  nvvk::Buffer m_uniquePlants;
  nvvk::Buffer m_plantNodes;
  uint32_t     m_baseInstanceIndex = 0;

  nvvk::Buffer m_readbackBufferDevice;
  nvvk::Buffer m_readbackBufferHost;

  nvvk::Buffer m_ommSparseBlocks;
  nvvk::Buffer m_ommSparseDataBuffer;

  nvvk::Buffer m_ommData;
  nvvk::Buffer m_ommDescs;
  nvvk::Buffer m_ommBuffer;
  nvvk::Buffer m_ommScratchBuffer;

  // Persistent storage for all cluster BLAS built via a single batched build
  nvvk::Buffer m_clusterBlasData;

  VkMicromapEXT m_micromap = {};

  const forest_shaderio::ForestShaderOutput* m_readback = nullptr;

  uint32_t m_allocBucketCount                                              = 1;
  uint32_t m_allocBucketSlotSizes[forest_shaderio::MAX_ALLOC_BUCKET_COUNT] = {};

  // Entry capacity of each m_allocRequests[] buffer. Mirrored into
  // ShaderParameters::maxAllocRequestsPerBucket so the LOD passes can drop
  // requests instead of writing past the end.
  uint32_t m_maxAllocRequestsPerBucket = 0u;

  std::vector<VkMicromapTriangleEXT> m_opacityMicromapDescs;
  std::vector<VkMicromapUsageEXT>    m_opacityMicromapUsages;
  struct MicromapUsageRange
  {
    uint32_t start, count;
  };
  std::vector<MicromapUsageRange> m_geometryOpacityMicromapUsageRanges;

  std::vector<nvvk::Buffer> m_uniqueSkeletonTransforms;
  std::vector<nvvk::Buffer> m_uniqueSkeletonData;

  nvvk::Buffer m_uniformBuffer;

  uint32_t m_blasCount              = 0;  // element BLASes kept after the bake (bake-only ones excluded)
  uint64_t m_totalBlasSizeCompacted = 0;

  nvvk::Buffer m_groupOpsBuffer;
  nvvk::Buffer m_groupOpsDispatchBuffer;

  nvvk::Buffer m_freeItemsIndexList;
  nvvk::Buffer m_itemsList;

  std::array<nvvk::Buffer, forest_shaderio::MAX_ALLOC_BUCKET_COUNT> m_allocRequests;

  uint32_t m_itemCount               = 0u;
  uint32_t m_maxInstanceCountInPtlas = 0u;

  // Frames still to skip before the next allocation-overflow warning. An
  // overflow persists for as long as the camera or LOD settings keep asking for
  // too much, so an unthrottled log would be one line per frame.
  uint32_t m_allocOverflowLogCountdown = 0u;
  // Same throttle for the invalid-LOD warning, which repeats while the cause persists.
  uint32_t m_invalidLodLogCountdown = 0u;

  // Adaptive LOD budget state (see updateLodBudgetThrottle).
  float    m_lodBudgetThrottle             = 1.f;
  float    m_lodBudgetThrottleMin          = 1.f;  // lowest value since throttling started, for the log
  uint32_t m_lodBudgetStaleReadbackFrames  = 0u;   // readbacks still predating a PTLAS reset
  uint32_t m_lodBudgetFramesSinceEmergency = ~0u;
  uint32_t m_lodBudgetFramesSinceLog       = ~0u;
  bool     m_lodBudgetThrottling           = false;  // as last reported in the log

  nvvk::Buffer m_plantStates;
  nvvk::Buffer m_groupStates;

  forestgen::TextureBaker     m_textureBaker;
  forestgen::TextureBakerInfo m_textureBakerInfo;

  // Per-group GPU records (forest_shaderio::Group) built by computeGroupAabbs /
  // finalizeGroupsAndPlants, uploaded to m_groups and handed to the texture
  // baker as TextureBakerInfo::groupMetadata.
  std::vector<forest_shaderio::Group> m_groupMetadata;

  std::vector<MicromapWriteInfo> m_micromapInfo;

  // Triangle and instance counts if all plants were at LOD0 (UI purposes only)
  uint64_t m_virtualTriangleCount = 0;
  uint64_t m_virtualInstanceCount = 0;
};

// Builds triangle clusters (VkClusterAccelerationStructure) for every cluster geometry using meshoptimizer.
// - Splits each geometry into meshlets via meshopt_buildMeshletsSpatial
// - Uploads per-cluster compacted vertex/index buffers
// - Fills VkClusterAccelerationStructureTriangleClusterInputNV and per-cluster build infos
// - Queries per-cluster sizes, allocates storage, builds clusters
// - Records the host-assigned destination addresses of all clusters per geometry into outClusterAddresses
void buildGeometryTriangleClusters(Resources&                             res,
                                   ForestVk&                              forestVk,
                                   std::vector<scene_shaderio::Geometry>& outGeometryAddresses,
                                   std::vector<std::vector<uint64_t>>&    outClusterAddresses,
                                   uint32_t                               baseMaterialIndex);

// Builds a clusters BLAS (VkClusterAccelerationStructure - bottom level) for each geometry of kind eGeometryMergedCluster.
// - For every merged cluster geometry, gathers all referenced triangle cluster addresses from input 'clusterAddressesPerGeometry'
// - Builds one CBLAS per merged geometry, all in a single indirect BUILD_CLUSTERS_BOTTOM_LEVEL call
void buildGeometryClusterBlas(Resources& res, ForestVk& forestVk, const std::vector<std::vector<uint64_t>>& clusterAddressesPerGeometry);

nvvk::AccelerationStructureGeometryInfo primitiveToGeometry(const forestgen::PlantElementGeometry& prim,
                                                            VkDeviceAddress                        positionsAddress,
                                                            VkDeviceAddress                        indexAddress);

// Makes transfer writes to host-visible buffers available to host reads after
// the command buffer completes; pair it with an invalidate of the buffer.
inline void transferToHostBarrier(VkCommandBuffer cmd)
{
  VkMemoryBarrier barrier{.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

// Repacks an AoS vertex array into the SoA layouts the GPU consumes (forest_vk.cpp).
// The compute* flags select which output to fill: the transient BLAS-input
// positions or the persistent texcoord / normal stream, which is sized to
// numNonOMMVertices because OMM proxy vertices carry no shading data.
void convertGeometryAOStoSOA(const std::vector<scene::Vertex>&                  vertices,
                             std::vector<scene_shaderio::VertexPosition>&       positions,
                             std::vector<scene_shaderio::VertexTexcoordNormal>& texcoordNormals,
                             uint32_t                                           numNonOMMVertices,
                             bool                                               computePositions,
                             bool                                               computeTexcoordNormals);
