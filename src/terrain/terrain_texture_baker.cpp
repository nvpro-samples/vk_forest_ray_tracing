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

// Heightmap baker implementation. The class lives in src/terrain because its
// product (height delta + material id maps) is consumed by the terrain
// pipeline; the rays it shoots query the plant TLAS though, so the includes
// reach into forest_*. See terrain_texture_baker.hpp for the bake flow.
//
// The baker has no descriptor set:
//   * Pipelines are created with pipelineLayout = VK_NULL_HANDLE +
//     VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT (via
//     VkPipelineCreateFlags2CreateInfo).
//   * Per-dispatch state travels through vkCmdPushDataEXT against the
//     same forest_shaderio::ShaderIO push block the live forest
//     kernels use.  The TLAS and terrain heightmap are reached through
//     ShaderIO's tlasAddress / terrainHeightMapTexSlot+SamplerSlot fields
//     (the matching TLAS / TERRAIN_HEIGHT_MAP macros live in
//     shaders/forest/forest_shaderio.h's FOREST_IMPLEMENTATION block).
//     bindlessTextureSlotsAddress is forwarded too, but the bakers sample
//     no material texture.
//   * res.resourceHeap->cmdBindHeaps(cmd) is called once per
//     dispatch sequence to swap the command buffer onto the
//     descriptor-heap binding model.

#include "terrain_texture_baker.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include "app_common.hpp"
#include "scene_vk.hpp"
#include "resource_heap_manager.hpp"
#include "loading_screen.hpp"  // cold-cache notice on the splash
#include "terrain/stamp_utils.h"
#include "cache_stream.hpp"  // raw cache header (length + FNV-1a)

// Bump if the cached-buffer layout or bake semantics change, otherwise stale
// deltas may be silently re-uploaded even though their dependency order is no
// longer valid.
#define STAMP_CACHE_VERSION 16

namespace forestgen {

// Push the live ShaderIO push-data block to the heap-only baker
// pipelines.  The pipeline layout is VK_NULL_HANDLE, so
// vkCmdPushConstants would have nothing to validate against; the
// driver routes the payload to the shader's push_constant block by
// offset.
static void pushShaderIO(VkCommandBuffer cmd, const forest_shaderio::ShaderIO& shaderIO)
{
  VkPushDataInfoEXT pushInfo = {
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &shaderIO, .size = sizeof(shaderIO)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);
}

bool TextureBaker::init(Resources& res)
{
  assert(res.resourceHeap != nullptr && "TextureBaker requires ResourceHeapManager (heap-only pipelines).");

  res.rebuildHeapComputePipeline(generatePlantInstancesPipeline, "shaders/forest/generate_plant_instances.comp.glsl",
                                 nullptr, &generatePlantInstancesModule);
  res.rebuildHeapComputePipeline(bakeHeightmapDeltaPipeline, "shaders/terrain/bake_heightmap_delta.comp.glsl", nullptr,
                                 &bakeHeightmapDeltaModule);
  const bool ok = pipelinesValid();
  if(!ok)
    LOGE("TextureBaker: a stamp bake pipeline failed to build; plant stamps come from the cache or stay empty\n");

  VkPhysicalDeviceProperties properties{};
  vkGetPhysicalDeviceProperties(res.physicalDevice, &properties);
  timestampPeriodNs = properties.limits.timestampPeriod;

  const VkQueryPoolCreateInfo queryInfo{
      .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType  = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 4,
  };
  NVVK_CHECK(vkCreateQueryPool(res.device, &queryInfo, nullptr, &timingQueryPool));
  return ok;
}

std::vector<std::pair<nvvk::Buffer*, std::string>> TextureBaker::getCachedBuffers()
{
  return {{&groupStampDeltaBuffer, "Group material data"}};
}

std::string TextureBaker::getStampCacheFilename(Forest& forest, const TextureBakerInfo& info)
{
  std::string filename = forestgen::getForestAssetCacheFileName(forest.createInfo);

  std::string stampCacheIdString = "";

  for(size_t i = 0; i < info.groupMetadata->size(); ++i)
    stampCacheIdString += scene::toHexString((*info.groupMetadata)[i]);

  stampCacheIdString += scene::toHexString(info.textureSize);
  // Baked into every stored entry, so a cache written at one scale decodes to
  // the wrong displacement at another.
  stampCacheIdString += scene::toHexString(info.maxStampHeight);
  stampCacheIdString += forestgen::getLodSettingsHashString(forest.createInfo);

  stampCacheIdString = scene::computeHash(stampCacheIdString);

  stampCacheIdString += std::to_string(STAMP_CACHE_VERSION);

  filename = scene::appendFileSuffix(filename, std::string("_stamp_data_") + stampCacheIdString);
  return filename;
}

// forest_3_register_plants XORs each group's delta into the stamp map as the
// group switches to its stamp, in bake order. Replays that order and checks
// every composite is empty or names a forest OMM material: a corrupt word would
// otherwise index past the OMM metadata on the GPU. Returns nullptr if valid.
static const char* validateStampDeltas(std::span<const uint32_t>                        deltas,
                                       std::span<const forest_shaderio::GroupHeightMap> groupHeightMaps,
                                       std::span<const uint32_t>                        groupOrder,
                                       uint32_t                                         textureSize,
                                       uint32_t                                         stampMaterialCount)
{
  const uint64_t materialIdEnd = std::min<uint64_t>(uint64_t(STAMP_MATERIAL_ID_FIRST) + stampMaterialCount, 0x10000u);
  std::vector<uint32_t> composite(size_t(textureSize) * textureSize, 0u);
  for(uint32_t groupIndex : groupOrder)
  {
    if(groupIndex >= groupHeightMaps.size())
      return "the group order names a group without a rectangle";
    const forest_shaderio::GroupHeightMap& rect = groupHeightMaps[groupIndex];
    if(rect.count == 0)
      continue;
    const uint32_t width = rect.x1 - rect.x0;
    if(rect.x1 <= rect.x0 || rect.z1 <= rect.z0 || rect.x1 > textureSize || rect.z1 > textureSize
       || uint64_t(width) * (rect.z1 - rect.z0) != rect.count || uint64_t(rect.offset) + rect.count > deltas.size())
      return "a group rectangle does not fit the stamp map";

    for(uint32_t i = 0; i < rect.count; i++)
    {
      uint32_t& entry = composite[size_t(rect.z0 + i / width) * textureSize + rect.x0 + i % width];
      entry ^= deltas[rect.offset + i];
      const uint32_t materialId = stampEntryMaterialId(entry);
      if(entry != 0u && (materialId < STAMP_MATERIAL_ID_FIRST || materialId >= materialIdEnd))
        return "a stamp entry names a material the forest does not have";
    }
  }
  return nullptr;
}

bool TextureBaker::readCache(Resources&                                       res,
                             Forest&                                          forest,
                             const TextureBakerInfo&                          info,
                             std::span<const VkDeviceSize>                    expectedSizes,
                             std::span<const forest_shaderio::GroupHeightMap> groupHeightMaps,
                             std::span<const uint32_t>                        groupOrder)
{
  const std::string filename = getStampCacheFilename(forest, info);
  std::ifstream     file(scene::extendedLengthPath(filename), std::ios::binary);
  if(!file.is_open())
  {
    return false;
  }

  LOGI("Reading baked heightmap data from cache file %s\n", filename.c_str());

  std::vector<std::pair<nvvk::Buffer*, std::string>> targetBuffers = getCachedBuffers();
  assert(expectedSizes.size() == targetBuffers.size());

  // The name only hashes the bake inputs, so a truncated or corrupt file still
  // matches it. The raw cache header (length + FNV-1a) and the per-buffer sizes
  // are checked before anything reaches the GPU; any mismatch re-bakes.
  const char* headerError = "";
  if(!scene::verifyCacheHeader(file, scene::kRawCacheMagic, &headerError))
  {
    LOGW("Baked heightmap cache %s is unusable (%s), re-baking.\n", filename.c_str(), headerError);
    return false;
  }

  std::vector<std::vector<uint8_t>> payloads(targetBuffers.size());

  for(size_t i = 0; i < targetBuffers.size(); i++)
  {
    size_t byteCount = 0;
    file.read(reinterpret_cast<char*>(&byteCount), sizeof(size_t));
    if(file.fail())
    {
      LOGW("Baked heightmap cache %s: truncated header for '%s', re-baking.\n", filename.c_str(),
           targetBuffers[i].second.c_str());
      return false;
    }

    if(byteCount != size_t(expectedSizes[i]))
    {
      LOGW("Baked heightmap cache %s: '%s' is %zu bytes, expected %zu -- re-baking.\n", filename.c_str(),
           targetBuffers[i].second.c_str(), byteCount, size_t(expectedSizes[i]));
      return false;
    }

    payloads[i].resize(byteCount);
    file.read(reinterpret_cast<char*>(payloads[i].data()), byteCount);
    if(file.fail() || size_t(file.gcount()) != byteCount)
    {
      LOGW("Baked heightmap cache %s: '%s' payload is short, re-baking.\n", filename.c_str(), targetBuffers[i].second.c_str());
      return false;
    }
  }

  // getCachedBuffers() order: {groupStampDeltaBuffer}.
  const std::span<const uint32_t> deltas(reinterpret_cast<const uint32_t*>(payloads[0].data()),
                                         payloads[0].size() / sizeof(uint32_t));
  if(const char* stampError = validateStampDeltas(deltas, groupHeightMaps, groupOrder, info.textureSize, info.stampMaterialCount))
  {
    LOGW("Baked heightmap cache %s: %s, re-baking.\n", filename.c_str(), stampError);
    return false;
  }

  // Every payload is present, correctly sized and valid; commit them.
  for(size_t i = 0; i < targetBuffers.size(); i++)
  {
    if(targetBuffers[i].first->buffer == VK_NULL_HANDLE)
    {
      NVVK_CHECK(res.allocator->createBuffer(*targetBuffers[i].first, (VkDeviceSize)(payloads[i].size()),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                                 | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
      res.memoryTracker.addResource(targetBuffers[i].second, {MemoryTracker::eDeviceBuffer, payloads[i].size()});
    }

    NVVK_CHECK(res.uploader->appendBuffer(*targetBuffers[i].first, 0, std::span(payloads[i])));
  }

  res.finishUploads();

  return true;
}

bool TextureBaker::writeCache(Resources& res, Forest& forest, const TextureBakerInfo& info)
{
  std::vector<std::pair<nvvk::Buffer*, std::string>> sourceBuffers = getCachedBuffers();
  std::vector<nvvk::Buffer>                          hostBuffers(sourceBuffers.size());

  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    for(size_t i = 0; i < sourceBuffers.size(); i++)
    {
      // A failed allocation leaves the mapping null; the loop below then abandons the cache write.
      if(res.allocator->createBuffer(hostBuffers[i], sourceBuffers[i].first->bufferSize,
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                     VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT)
         != VK_SUCCESS)
        continue;
      VkBufferCopy cpy{};
      cpy.size = sourceBuffers[i].first->bufferSize;
      vkCmdCopyBuffer(cmd, sourceBuffers[i].first->buffer, hostBuffers[i].buffer, 1, &cpy);
    }
    // Make the copies available to host reads; the mappings are invalidated below.
    const VkMemoryBarrier toHost{.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                 .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                 .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toHost, 0, nullptr, 0, nullptr);
  }
  for(nvvk::Buffer& hostBuffer : hostBuffers)
  {
    if(hostBuffer.mapping != nullptr)
      NVVK_CHECK(res.allocator->autoInvalidateBuffer(hostBuffer));
  }

  const auto destroyHostBuffers = [&]() {
    for(nvvk::Buffer& hostBuffer : hostBuffers)
      res.allocator->destroyBuffer(hostBuffer);
  };

  // A readback buffer that failed to allocate or map (e.g. the device was
  // lost during the bake) has no mapping: skip the write before any file is
  // created.
  for(size_t i = 0; i < hostBuffers.size(); i++)
  {
    if(hostBuffers[i].mapping == nullptr)
    {
      LOGE("writeCache: host buffer '%s' has no mapping (device lost during bake?); skipping cache write\n",
           sourceBuffers[i].second.c_str());
      destroyHostBuffers();
      return false;
    }
  }

  const std::string filename = getStampCacheFilename(forest, info);
  LOGI("Writing baked heightmap data to cache file %s\n", filename.c_str());

  // Raw cache container: placeholder header, then per buffer a size_t byte
  // count and the bytes, all folded into the header's hash.
  const bool success = scene::writeCacheFile(filename, "baked heightmap cache", [&](std::ofstream& file) {
    scene::RawCacheWriter writer(file);
    for(const nvvk::Buffer& hostBuffer : hostBuffers)
    {
      const size_t byteCount = size_t(hostBuffer.bufferSize);
      writer.write(&byteCount, sizeof(byteCount));
      writer.write(hostBuffer.mapping, byteCount);
    }
    writer.finish();
  });

  destroyHostBuffers();
  return success;
}

// TextureBaker::BakeContext owns every cross-phase scratch value used by
// bake() but not retained on TextureBaker itself. Stack-allocated by the
// orchestrator and destroyed when bake() returns. Each helper documents
// which fields it reads / writes.
struct TextureBaker::BakeContext
{
  // Step 2 outputs.  groupHeightMaps is consumed by step 3 (upload)
  // and step 4 (per-group ray dispatch).  groupIndices drives the
  // step-4 loop order.  heightMapTextureSize / numTexelsTotal size
  // step-4 buffers.
  std::vector<forest_shaderio::GroupHeightMap> groupHeightMaps;
  std::vector<uint32_t>                        groupIndices;
  uint32_t                                     heightMapTextureSize = 0;
  uint32_t                                     numTexelsTotal       = 0;
  // Only so logStampCoverageStats can report the 5-bit height field in meters;
  // the field is stored as a fraction of this.
  float maxStampHeight = 0.f;
  // Set by step 4 on a cache hit: the per-texel accumulators stay empty on that
  // path, so the coverage statistics have nothing to report.
  bool stampDataFromCache = false;

  // Step 4 scratch reused across every group: the instance buffer, the TLAS and
  // its build scratch, each grown on demand to the largest group seen so far.
  // Freed in step 5.
  nvvk::Buffer                                 groupInstancesBuffer  = {};
  nvvk::TopLevelAccelerationStructure::Buffers groupTlasBuffers      = {};
  uint32_t                                     groupInstanceCapacity = 0;
  VkDeviceSize                                 groupTlasCapacity     = 0;
  VkDeviceSize                                 groupScratchCapacity  = 0;

  double   generateInstancesMs = 0.0;
  double   tlasBuildMs         = 0.0;
  double   rayBakeMs           = 0.0;
  uint32_t bakedGroupCount     = 0;
  uint32_t skippedGroupCount   = 0;
  uint32_t maxBakedGroupPlants = 0;
};

// A device loss inside a per-group submit aborts before that group's timing
// log, so a flushed line written before the submit is the only way to name it.
// One line and one fflush per group bury the log and slow the bake, hence opt-in
// (FOREST_BAKE_TRACE=1).
static bool bakeTraceEnabled()
{
  static const bool enabled = app_common::envFlagSet("FOREST_BAKE_TRACE");
  return enabled;
}

// Heightmap baking flow:
//
//   1. For each plant group sorted by its effective runtime stamp distance:
//        a. generate_plant_instances.comp.glsl writes a per-plant
//           VkAccelerationStructureInstanceKHR record into instancesBuffer.
//        b. tlas.build() -> a TLAS for this group only.
//        c. bake_heightmap_delta.comp.glsl traces top-down rays for each
//           texel inside the group's AABB and accumulates:
//             - the height of the plant hit above the terrain, which comes
//               from the heightmap, into accumulatedHeightMapBuffer
//             - the packed stamp entry into accumulatedStampMapBuffer
//             - per-group XOR deltas of the packed stamp entries into
//               groupStampDeltaBuffer (so runtime LOD switches can
//               toggle a group's contribution by XOR-ing it back in/out).
//   2. writeCache() persists groupStampDeltaBuffer to disk so future
//      runs skip the TLAS/RT roundtrip.
//   3. The accumulators are then zeroed; the runtime LOD switching code
//      re-fills them by replaying the per-group XOR data, and the terrain
//      tessellation shader reads the result through TerrainBuilding::stampMap.
//
// The body is a thin orchestrator over five phase helpers; cross-phase
// scratch (per-group rect layout, sort order, instance buffer and TLAS)
// lives on a stack-local BakeContext.
void TextureBaker::bake(Resources& res, SceneVk& scene, Forest& forest, const TextureBakerInfo& info)
{
  scenePtr = &scene;

  BakeContext ctx;

  // Without the bake pipelines only a cache hit can provide stamp data; the
  // layout and zeroed buffers below are still created so the runtime has valid addresses.
  if(pipelinesValid())
    setupBakeParameters(res, info);

  LOGI("Baking heightmaps...\n");

  computeGroupHeightMapLayout(res, forest, info, ctx);
  uploadGroupHeightMapMetadata(res, ctx);
  bakePerGroupHeightMaps(res, forest, info, ctx);
  resetAccumulatorsAndDestroyBakeResources(res, ctx);
}

// ----------------- TextureBaker::bake() phase helpers -----------------------

// Step 1: allocate the per-bake uniform buffer and fill the bake-wide
// ShaderParameters / ShaderIO fields. Reads info; writes this->shaderParams,
// this->shaderIO, this->uniformBuffer.
void TextureBaker::setupBakeParameters(Resources& res, const TextureBakerInfo& info)
{
  NVVK_CHECK(res.allocator->createBuffer(uniformBuffer, sizeof(forest_shaderio::ShaderParameters),
                                         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                             | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
  res.memoryTracker.addResource("Texture baker uniform buffer",
                                {MemoryTracker::eDeviceBuffer, sizeof(forest_shaderio::ShaderParameters)});
  NVVK_DBG_NAME(uniformBuffer.buffer);

  shaderParams.terrainPhysicalToTexture =
      glm::vec2(float(double(1) / double(info.terrain->size.x)), float(double(1) / double(info.terrain->size.y)));
  shaderParams.terrainHeightScale    = info.terrain->maxHeight;
  shaderParams.terrainInstanceOffset = glm::vec2(-info.terrain->size.x * 0.5f, -info.terrain->size.y * 0.5f);

  shaderParams.scene              = scenePtr->sceneBuffer.address;
  shaderParams.selectedPlantIndex = ~0u;

  shaderIO.params                      = uniformBuffer.address;
  shaderIO.tlasAddress                 = 0u;
  shaderIO.terrainHeightMapTexSlot     = info.terrainHeightMapTexSlot;
  shaderIO.terrainHeightMapSamplerSlot = info.terrainHeightMapSamplerSlot;
  shaderIO.bindlessTextureSlotsAddress = info.bindlessTextureSlotsAddress;
  shaderIO.bindlessTextureCount        = info.bindlessTextureCount;
}

// Step 2: slice the heightmap into per-group rectangles in texel space,
// allocate + zero the accumulators, and sort the groups by the distance at
// which the runtime switches them to their stamp, so step 4 bakes each group's
// XOR delta relative to exactly the groups that are already active when it
// appears. Reads forest, info; writes ctx.groupHeightMaps, ctx.groupIndices,
// ctx.heightMapTextureSize, ctx.numTexelsTotal,
// this->accumulatedHeightMapBuffer, this->accumulatedStampMapBuffer.
void TextureBaker::computeGroupHeightMapLayout(Resources& res, Forest& forest, const TextureBakerInfo& info, BakeContext& ctx)
{
  ctx.groupHeightMaps.assign(info.groupMetadata->size(), forest_shaderio::GroupHeightMap{});
  ctx.heightMapTextureSize = info.textureSize;
  ctx.maxStampHeight       = info.maxStampHeight;

  // The material map is sampled at runtime with the terrain's world-to-UV
  // transform. Deriving a second transform from only the populated group
  // bounds scales and shifts every stamp whenever an outer grid cell is
  // empty. Use the terrain transform here as well so bake and lookup agree.
  const glm::vec2 terrainMin          = -0.5f * info.terrain->size;
  const glm::vec2 terrainInvExtent    = 1.0f / info.terrain->size;
  const auto      worldToTextureTexel = [&](float world, float terrainOrigin, float inverseExtent) {
    const float uv = std::clamp((world - terrainOrigin) * inverseExtent, 0.0f, 1.0f);
    return uint32_t(std::floor(uv * float(ctx.heightMapTextureSize)));
  };

  // Allocate heightmap texel blocks for each group.

  ctx.numTexelsTotal = 0;
  uint32_t numGroups = 0;

  for(size_t i = 0; i < info.groupMetadata->size(); i++)
  {
    const forest_shaderio::Group& group = (*info.groupMetadata)[i];

    if(group.numPlants == 0 || (group.flags & forest_shaderio::GROUP_FLAG_DISABLE_HEIGHTMAP) != 0)
      continue;

    const uint32_t x0 = worldToTextureTexel(group.aabbMin.x, terrainMin.x, terrainInvExtent.x);
    const uint32_t z0 = worldToTextureTexel(group.aabbMin.z, terrainMin.y, terrainInvExtent.y);
    const uint32_t x1 = worldToTextureTexel(group.aabbMax.x, terrainMin.x, terrainInvExtent.x);
    const uint32_t z1 = worldToTextureTexel(group.aabbMax.z, terrainMin.y, terrainInvExtent.y);

    const uint64_t numTexels = uint64_t(x1 - x0) * uint64_t(z1 - z0);
    // Offsets are 32-bit; a group past that range gets no stamp instead of
    // writing outside the delta buffer.
    if(uint64_t(ctx.numTexelsTotal) + numTexels > UINT32_MAX)
    {
      LOGE("HeightMaps: group %zu overflows the 32-bit texel offsets; it gets no stamp\n", i);
      (*info.groupMetadata)[i].flags |= forest_shaderio::GROUP_FLAG_DISABLE_HEIGHTMAP;
      continue;
    }

    forest_shaderio::GroupHeightMap h;

    h.offset = ctx.numTexelsTotal;
    h.count  = uint32_t(numTexels);
    h.x0     = x0;
    h.z0     = z0;
    h.x1     = x1;
    h.z1     = z1;

    ctx.groupHeightMaps[i] = h;

    ctx.numTexelsTotal += uint32_t(numTexels);
    numGroups += 1;
  }

  LOGI("HeightMaps: numGroups               = %u\n", numGroups);
  LOGI("HeightMaps: numBlockTexelsTotal     = %u\n", ctx.numTexelsTotal);
  LOGI("HeightMaps: numHeightMapTexelsTotal = %u\n", ctx.heightMapTextureSize * ctx.heightMapTextureSize);
  LOGI("HeightMaps: heightMapTextureSize    = %u\n", ctx.heightMapTextureSize);

  NVVK_CHECK(res.allocator->createBuffer(accumulatedHeightMapBuffer,
                                         VkDeviceSize(ctx.heightMapTextureSize) * ctx.heightMapTextureSize * sizeof(uint32_t),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
  res.memoryTracker.addResource("Group accumulated heightmap data",
                                {MemoryTracker::eDeviceBuffer, accumulatedHeightMapBuffer.bufferSize});
  NVVK_DBG_NAME(accumulatedHeightMapBuffer.buffer);

  NVVK_CHECK(res.allocator->createBuffer(accumulatedStampMapBuffer,
                                         VkDeviceSize(ctx.heightMapTextureSize) * ctx.heightMapTextureSize * sizeof(uint32_t),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
  res.memoryTracker.addResource("Group accumulated material data",
                                {MemoryTracker::eDeviceBuffer, accumulatedStampMapBuffer.bufferSize});
  NVVK_DBG_NAME(accumulatedStampMapBuffer.buffer);

  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    vkCmdFillBuffer(cmd, accumulatedHeightMapBuffer.buffer, 0, VK_WHOLE_SIZE, 0);
    vkCmdFillBuffer(cmd, accumulatedStampMapBuffer.buffer, 0, VK_WHOLE_SIZE, 0);
    memoryBarrier(cmd);
  }

  // A group's cached XOR delta is relative to every overlapping group baked
  // before it, so bake order must match the order in which the runtime
  // activates stamps. Groups without merged geometry (nodeIndex == ~0u) switch
  // directly from individual plants to the stamp at min(startDistance,
  // endDistance), so that is their transition distance, not endDistance;
  // ordering them by endDistance would make their deltas depend on groups that
  // are not active yet and decode to invalid material IDs when their geometry
  // vanishes.
  ctx.groupIndices.assign(forest.groups.size(), 0);
  for(size_t i = 0; i < forest.groups.size(); ++i)
    ctx.groupIndices[i] = uint32_t(i);

  const std::vector<forest_shaderio::Group>& meta                    = *info.groupMetadata;
  const auto                                 stampTransitionDistance = [&meta](uint32_t groupIndex) {
    const forest_shaderio::Group& group = meta[groupIndex];
    return group.nodeIndex == ~0u ? std::min(group.startDistance, group.endDistance) : group.endDistance;
  };
  std::sort(ctx.groupIndices.begin(), ctx.groupIndices.end(), [&](uint32_t a, uint32_t b) {
    const float distanceA = stampTransitionDistance(a);
    const float distanceB = stampTransitionDistance(b);
    return distanceA != distanceB ? distanceA < distanceB : a < b;
  });

#ifdef VKFOREST_ENABLE_TERRAIN_HEIGHTMAP_GREEDY_MERGE
  {
    // Alternative layout: greedy spatial merge of groups within the same LOD
    // grid cell whose pixel-error delta falls below a fixed threshold. Merged
    // groups share one heightmap rectangle and carry
    // GROUP_FLAG_SHARED_HEIGHTMAP. Off by default because the per-group bake
    // amortizes well enough that the merge only pays for itself on extremely
    // fine grids; enabled by VKFOREST_ENABLE_TERRAIN_HEIGHTMAP_GREEDY_MERGE
    // (see docs/REFERENCE.md).
    uint32_t          numUnique = 0;
    std::vector<bool> merged(forest.groups.size(), false);
    for(size_t i = 0; i < forest.groups.size(); ++i)
    {
      if(merged[i])
        continue;

      merged[i] = true;

      const uint32_t kb = ctx.groupIndices[i];

      info.groupMetadata->operator[](kb).flags |= forest_shaderio::GROUP_FLAG_SHARED_HEIGHTMAP;

      const glm::uvec2 groupGridResolution = forest.createInfo.plantGroupsPerAxis;
      const float      baseEndDistance     = (*info.groupMetadata)[kb].endDistance;
      const int32_t    baseSizeIdx         = kb % forest.groupSizeLayerCount;
      const int32_t    baseGridIdxX        = (kb / forest.groupSizeLayerCount) % groupGridResolution.x;
      const int32_t    baseGridIdxY        = (kb / forest.groupSizeLayerCount) / groupGridResolution.x;

      ++numUnique;

      for(size_t j = i + 1; j < forest.groups.size(); ++j)
      {
        const uint32_t ks = ctx.groupIndices[j];
        const Group&   g  = forest.groups[ks];

        const int32_t subSizeIdx  = ks % forest.groupSizeLayerCount;
        const int32_t subGridIdxX = (ks / forest.groupSizeLayerCount) % groupGridResolution.x;
        const int32_t subGridIdxY = (ks / forest.groupSizeLayerCount) / groupGridResolution.x;

        if(subGridIdxX != baseGridIdxX || subGridIdxY != baseGridIdxY)
          continue;

        float subEndDistance = (*info.groupMetadata)[ks].endDistance;
        float pixelThreshold = 8.0f;

        if(2000.0f / baseEndDistance - 2000.0f / subEndDistance > pixelThreshold)
          break;

        ctx.groupHeightMaps[ks] = ctx.groupHeightMaps[kb];
        info.groupMetadata->operator[](ks).flags |= forest_shaderio::GROUP_FLAG_SHARED_HEIGHTMAP;

        merged[j] = true;
      }
    }
    LOGI("HeightMaps: numUniqueGroups = %u\n", numUnique);
  }
#endif  // VKFOREST_ENABLE_TERRAIN_HEIGHTMAP_GREEDY_MERGE
}

// Step 3: upload the per-group heightmap rectangle metadata produced in
// step 2 to a GPU buffer for the per-group ray dispatch. Reads
// ctx.groupHeightMaps; writes this->groupHeightMapBuffer.
void TextureBaker::uploadGroupHeightMapMetadata(Resources& res, BakeContext& ctx)
{
  NVVK_CHECK(res.allocator->createBuffer(groupHeightMapBuffer, ctx.groupHeightMaps.size() * sizeof(ctx.groupHeightMaps[0]),
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT));
  res.memoryTracker.addResource("Group heightmap metadata", {MemoryTracker::eDeviceBuffer, groupHeightMapBuffer.bufferSize});
  NVVK_CHECK(res.uploader->appendBuffer(groupHeightMapBuffer, 0, std::span(ctx.groupHeightMaps)));
  NVVK_DBG_NAME(groupHeightMapBuffer.buffer);
  res.finishUploads();
}

// Step 4: per-group heightmap bake -- short-circuits via readCache() on a hit;
// otherwise allocates groupStampDeltaBuffer, walks the sorted groups
// dispatching bakeOneGroup() for each, then persists the result to disk.
// Reads ctx.numTexelsTotal, ctx.groupIndices; writes
// this->groupStampDeltaBuffer plus all the per-texel accumulators
// indirectly via bakeOneGroup().
void TextureBaker::bakePerGroupHeightMaps(Resources& res, Forest& forest, const TextureBakerInfo& info, BakeContext& ctx)
{
  const VkDeviceSize materialDataSize =
      std::max<VkDeviceSize>(sizeof(uint32_t), VkDeviceSize(ctx.numTexelsTotal) * sizeof(uint32_t));

  // getCachedBuffers() order: {groupStampDeltaBuffer}.
  const VkDeviceSize expectedSizes[] = {materialDataSize};
  if(readCache(res, forest, info, expectedSizes, ctx.groupHeightMaps, ctx.groupIndices))
  {
    ctx.stampDataFromCache = true;
    return;
  }

  // Cache miss: every group gets re-baked below. Same notice as the forest
  // caches -- the user only needs to be told once per run.
  LoadingScreen::instance().noteCacheRebuild();

  NVVK_CHECK(res.allocator->createBuffer(groupStampDeltaBuffer, materialDataSize,
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
  res.memoryTracker.addResource("Group material data", {MemoryTracker::eDeviceBuffer, groupStampDeltaBuffer.bufferSize});
  NVVK_DBG_NAME(groupStampDeltaBuffer.buffer);

  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    vkCmdFillBuffer(cmd, groupStampDeltaBuffer.buffer, 0, VK_WHOLE_SIZE, 0);
    memoryBarrier(cmd);
  }

  if(!pipelinesValid())
  {
    LOGE("Heightmap bake skipped: the bake pipelines are unavailable; plant stamps stay empty\n");
    return;
  }

  // bakeOneGroup indexes forest.groups, *info.groupMetadata and
  // ctx.groupHeightMaps with the same group index; they are filled by
  // independent passes, so a length disagreement means some of those lookups
  // would read out of bounds and feed garbage into a buffer size or a dispatch
  // extent. Surface it here rather than letting it turn into a device-lost.
  if(info.groupMetadata == nullptr || info.groupMetadata->size() != forest.groups.size()
     || ctx.groupHeightMaps.size() != forest.groups.size())
  {
    LOGE("Heightmap bake aborted: per-group list sizes disagree: forest.groups=%zu groupMetadata=%zu groupHeightMaps=%zu texelsTotal=%u textureSize=%u\n",
         forest.groups.size(), info.groupMetadata != nullptr ? info.groupMetadata->size() : 0u,
         ctx.groupHeightMaps.size(), ctx.numTexelsTotal, info.textureSize);
    return;
  }

  const auto bakeLoopStart   = std::chrono::steady_clock::now();
  auto       lastProgressLog = bakeLoopStart;
  for(size_t k = 0; k < forest.groups.size(); ++k)
  {
    const uint32_t i = ctx.groupIndices[k];
    bakeOneGroup(res, forest, info, ctx, i);

    const auto now = std::chrono::steady_clock::now();
    if(now - lastProgressLog >= std::chrono::seconds(1))
    {
      const double elapsedMs = std::chrono::duration<double, std::milli>(now - bakeLoopStart).count();
      LOGI("Heightmap bake progress: %zu/%zu (%.1f%%), elapsed=%.1f ms, generate=%.1f ms, TLAS=%.1f ms, rays=%.1f ms\n",
           k + 1, forest.groups.size(), 100.0 * double(k + 1) / double(forest.groups.size()), elapsedMs,
           ctx.generateInstancesMs, ctx.tlasBuildMs, ctx.rayBakeMs);
      lastProgressLog = now;
    }

    // Yield briefly every 512 groups so the desktop compositor stays responsive
    // during a long one-shot bake; yielding more often adds up over large bakes.
    if((k & 511u) == 511u)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  LOGI("Heightmap bake timings: groups=%u skipped=%u maxPlants=%u generateInstances=%.2f ms TLAS=%.2f ms rayBake=%.2f ms\n",
       ctx.bakedGroupCount, ctx.skippedGroupCount, ctx.maxBakedGroupPlants, ctx.generateInstancesMs, ctx.tlasBuildMs, ctx.rayBakeMs);

  // A forest with an unreadable plant file is not cached (Forest::cacheable).
  if(forest.cacheable)
    writeCache(res, forest, info);
}

// Step 4 inner: for the plant group at `groupIndex`, build a TLAS
// over the plant instances, dispatch
// bake_heightmap_delta.comp.glsl across the group's heightmap rect, and
// read back the timings. Skips groups with no plants. Reads
// info, ctx.groupHeightMaps; mutates this->shaderParams,
// this->shaderIO, this->tlas, plus the per-texel accumulators via the
// dispatched compute shader.
void TextureBaker::bakeOneGroup(Resources& res, Forest& forest, const TextureBakerInfo& info, BakeContext& ctx, uint32_t groupIndex)
{
  const Group& g = forest.groups[groupIndex];
  if(info.groupMetadata == nullptr || groupIndex >= info.groupMetadata->size() || groupIndex >= ctx.groupHeightMaps.size())
  {
    LOGE("Heightmap bake: group %u out of range (groupMetadata=%zu groupHeightMaps=%zu); skipping.\n", groupIndex,
         info.groupMetadata != nullptr ? info.groupMetadata->size() : 0u, ctx.groupHeightMaps.size());
    ++ctx.skippedGroupCount;
    return;
  }

  // The plant count comes from the GPU-side group record, not from
  // forest.groups[i].plants.size(): generate_plant_instances.comp.glsl bounds
  // `plantIndexInGroup` against `groups[i].numPlants` (counted in
  // forest_vk_init.cpp from ctx.plants[i].groupId), which can exceed the CPU
  // list because the two are populated by independent passes. Sizing the
  // instance buffer from any other value lets threads past the CPU count write
  // past the buffer end and trip a device-lost fault.
  const forest_shaderio::Group& groupMetadata = (*info.groupMetadata)[groupIndex];
  const uint32_t                numPlants     = groupMetadata.numPlants;
  if(numPlants == 0 || (groupMetadata.flags & forest_shaderio::GROUP_FLAG_DISABLE_HEIGHTMAP) != 0)
  {
    ++ctx.skippedGroupCount;
    return;
  }

  // Validated before any allocation or submission: x0/x1/z0/z1 are unsigned, so
  // an inverted rect wraps the subtraction below to ~4e9 and yields a dispatch
  // far beyond maxComputeWorkGroupCount, which takes the device down.
  const forest_shaderio::GroupHeightMap& rect = ctx.groupHeightMaps[groupIndex];
  if(rect.x1 < rect.x0 || rect.z1 < rect.z0 || rect.x1 > info.textureSize || rect.z1 > info.textureSize)
  {
    LOGE("Heightmap bake: group %u has an invalid rect [%u %u]-[%u %u] (textureSize=%u); skipping.\n", groupIndex,
         rect.x0, rect.z0, rect.x1, rect.z1, info.textureSize);
    ++ctx.skippedGroupCount;
    return;
  }
  // bake_heightmap_delta.comp.glsl runs one thread per texel in
  // STAMP_BAKE_WORKGROUP_SIZE^2 workgroups (stamp_utils.h).
  const uint32_t workgroupCountX = (rect.x1 - rect.x0 + STAMP_BAKE_WORKGROUP_SIZE - 1) / STAMP_BAKE_WORKGROUP_SIZE;
  const uint32_t workgroupCountY = (rect.z1 - rect.z0 + STAMP_BAKE_WORKGROUP_SIZE - 1) / STAMP_BAKE_WORKGROUP_SIZE;

  ++ctx.bakedGroupCount;
  ctx.maxBakedGroupPlants = std::max(ctx.maxBakedGroupPlants, numPlants);

  // Build a TLAS containing only single instances of the plants in this group.
  //
  // The instance buffer, the TLAS and its build scratch live on ctx and grow on
  // demand to the largest group seen so far instead of being created and
  // destroyed per group. Each group submits and waits before the next one
  // records, so the reuse is safe.
  nvvk::Buffer&                                       instancesBuffer = ctx.groupInstancesBuffer;
  nvvk::TopLevelAccelerationStructure::BuildSizeQuery sizeQuery{};

  const uint32_t numInstances = numPlants;

  tlas.init(res.device);

  sizeQuery.buildFlags    = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
  sizeQuery.instanceCount = numInstances;
  tlas.setBuildFlags(sizeQuery.buildFlags);

  nvvk::TopLevelAccelerationStructure::BuildSizeInfo tlasSizeInfo = tlas.getBuildSizes(sizeQuery);

  if(ctx.groupInstanceCapacity < numInstances)
  {
    res.allocator->destroyBuffer(ctx.groupInstancesBuffer);
    NVVK_CHECK(res.allocator->createBuffer(
        ctx.groupInstancesBuffer, VkDeviceSize(numInstances) * sizeof(VkAccelerationStructureInstanceKHR),
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
    NVVK_DBG_NAME(ctx.groupInstancesBuffer.buffer);
    ctx.groupInstanceCapacity = numInstances;
  }

  nvvk::TopLevelAccelerationStructure::Buffers& buffers = ctx.groupTlasBuffers;
  if(ctx.groupTlasCapacity < tlasSizeInfo.accelerationStructureSize || ctx.groupScratchCapacity < tlasSizeInfo.buildScratchSize)
  {
    res.allocator->destroyAcceleration(buffers.accelerationStructure);
    res.allocator->destroyBuffer(buffers.buildScratch);

    VkAccelerationStructureCreateInfoKHR createInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    createInfo.size = tlasSizeInfo.accelerationStructureSize;

    NVVK_CHECK(res.allocator->createAcceleration(buffers.accelerationStructure, createInfo));
    NVVK_CHECK(res.allocator->createBuffer(buffers.buildScratch, tlasSizeInfo.buildScratchSize,
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                           VMA_MEMORY_USAGE_AUTO, VmaAllocationCreateFlags{}, 128, std::span<const uint32_t>{}));
    NVVK_DBG_NAME(buffers.accelerationStructure.accel);
    NVVK_DBG_NAME(buffers.buildScratch.buffer);
    ctx.groupTlasCapacity    = tlasSizeInfo.accelerationStructureSize;
    ctx.groupScratchCapacity = tlasSizeInfo.buildScratchSize;
  }

  shaderParams.writeInstances     = instancesBuffer.address;
  shaderParams.groups             = info.groups;
  shaderParams.plants             = info.plants;
  shaderParams.groupIndex         = groupIndex;
  shaderParams.plantNodes         = info.plantNodes;
  shaderParams.uniquePlants       = info.uniquePlants;
  shaderParams.offsetX            = 0;
  shaderParams.sceneSizeX         = info.terrainHeightMap->extent.width;
  shaderParams.sceneSizeZ         = info.terrainHeightMap->extent.height;
  shaderParams.selectedPlantIndex = ~0u;

  // Assemble the heap-only ShaderIO push block once for both
  // dispatches in this group.  Step A (generate_plant_instances)
  // doesn't ray-query so leaves tlasAddress at 0; Step B
  // (bake_heightmap_delta) needs the per-group TLAS BDA + the bindless
  // texture mapping, which are written into shaderIO right before the
  // bake dispatch below.
  shaderIO.params                      = uniformBuffer.address;
  shaderIO.tlasAddress                 = 0u;
  shaderIO.terrainHeightMapTexSlot     = info.terrainHeightMapTexSlot;
  shaderIO.terrainHeightMapSamplerSlot = info.terrainHeightMapSamplerSlot;
  shaderIO.bindlessTextureSlotsAddress = info.bindlessTextureSlotsAddress;
  shaderIO.bindlessTextureCount        = info.bindlessTextureCount;

  // Instance generation, TLAS build and ray bake are recorded into one
  // submission per group: thousands of tiny submissions cause severe driver and
  // desktop-compositor contention even when no individual stage is slow.
  const uint32_t instanceBatchSize  = 256u * 1024u;
  const uint32_t dispatchBatchCount = (numInstances + instanceBatchSize - 1) / instanceBatchSize;
  uint64_t       timestamps[4]      = {};

  if(bakeTraceEnabled())
  {
    LOGI("bake group %u: plantsGPU=%u plantsCPU=%zu instances=%u batches=%u rect=[%u %u]-[%u %u] wg=%ux%u flags=0x%08x\n",
         groupIndex, numPlants, g.plants.size(), numInstances, dispatchBatchCount, rect.x0, rect.z0, rect.x1, rect.z1,
         workgroupCountX, workgroupCountY, groupMetadata.flags);
    fflush(stdout);
  }

  const auto groupCpuStart = std::chrono::steady_clock::now();
  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);

    vkCmdResetQueryPool(cmd, timingQueryPool, 0, 4);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timingQueryPool, 0);

    res.resourceHeap->cmdBindHeaps(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, generatePlantInstancesPipeline);
    pushShaderIO(cmd, shaderIO);

    for(uint32_t instanceBase = 0; instanceBase < numInstances; instanceBase += instanceBatchSize)
    {
      const uint32_t batchSize = std::min(instanceBatchSize, numInstances - instanceBase);
      shaderParams.offsetX     = instanceBase;
      vkCmdUpdateBuffer(cmd, uniformBuffer.buffer, 0, sizeof(forest_shaderio::ShaderParameters), &shaderParams);
      memoryBarrier(cmd);

      const uint32_t groupCount = (batchSize + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize;
      vkCmdDispatch(cmd, groupCount, 1, 1);
      memoryBarrier(cmd);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timingQueryPool, 1);

    tlas.setBuffers(buffers);
    tlas.build(cmd, instancesBuffer.address, numInstances);
    memoryBarrier(cmd);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timingQueryPool, 2);

    shaderParams.groupHeightMaps     = groupHeightMapBuffer.address;
    shaderParams.groupIndex          = groupIndex;
    shaderParams.sceneSizeX          = info.textureSize;
    shaderParams.sceneSizeZ          = info.textureSize;
    shaderParams.textureSize         = info.textureSize;
    shaderParams.groupStampDeltas    = groupStampDeltaBuffer.address;
    shaderParams.heightMap           = accumulatedHeightMapBuffer.address;
    shaderParams.stampMap            = accumulatedStampMapBuffer.address;
    shaderParams.maxTreeHeight       = info.terrain->createInfo.maxTreeHeight;
    shaderParams.maxStampHeight      = info.maxStampHeight;

    // The bake_heightmap_delta shader reaches the TLAS through
    // shaderIO.tlasAddress (the TLAS macro in forest_shaderio.h's
    // FOREST_IMPLEMENTATION block): the device address of the per-group
    // TLAS built above.
    shaderIO.tlasAddress            = tlas.m_buffers.accelerationStructure.address;
    shaderParams.selectedPlantIndex = ~0u;

    res.resourceHeap->cmdBindHeaps(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bakeHeightmapDeltaPipeline);

    vkCmdUpdateBuffer(cmd, uniformBuffer.buffer, 0, sizeof(forest_shaderio::ShaderParameters), &shaderParams);
    memoryBarrier(cmd);

    pushShaderIO(cmd, shaderIO);
    vkCmdDispatch(cmd, workgroupCountX, workgroupCountY, 1);
    memoryBarrier(cmd);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timingQueryPool, 3);
  }

  const double groupCpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - groupCpuStart).count();
  const VkResult timingResult = vkGetQueryPoolResults(res.device, timingQueryPool, 0, 4, sizeof(timestamps), timestamps,
                                                      sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  const double tickToMs   = double(timestampPeriodNs) / 1.0e6;
  const double generateMs = timingResult == VK_SUCCESS ? double(timestamps[1] - timestamps[0]) * tickToMs : 0.0;
  const double tlasMs     = timingResult == VK_SUCCESS ? double(timestamps[2] - timestamps[1]) * tickToMs : 0.0;
  const double rayBakeMs  = timingResult == VK_SUCCESS ? double(timestamps[3] - timestamps[2]) * tickToMs : 0.0;
  ctx.generateInstancesMs += generateMs;
  ctx.tlasBuildMs += tlasMs;
  ctx.rayBakeMs += rayBakeMs;

  if(numPlants >= 65536u || groupCpuMs >= 100.0 || generateMs >= 100.0 || tlasMs >= 100.0 || rayBakeMs >= 100.0)
  {
    LOGW(
        "Heightmap bake group %u: plants=%u flags=0x%08x aabb=[%.2f %.2f %.2f]-[%.2f %.2f %.2f] batches=%u "
        "CPU=%.2f ms generate=%.2f ms TLAS=%.2f ms rays=%.2f ms\n",
        groupIndex, numPlants, groupMetadata.flags, groupMetadata.aabbMin.x, groupMetadata.aabbMin.y,
        groupMetadata.aabbMin.z, groupMetadata.aabbMax.x, groupMetadata.aabbMax.y, groupMetadata.aabbMax.z,
        dispatchBatchCount, groupCpuMs, generateMs, tlasMs, rayBakeMs);
  }

  // The instance buffer, TLAS and scratch are reused by the next group;
  // resetAccumulatorsAndDestroyBakeResources frees them at the end of the bake.
}

// Dumps the composited stamp map as raw 32-bit entries plus 8-bit PGMs
// (height, coverage, sky visibility) into the working directory, for offline
// comparison with the vegetation density maps. FOREST_STAMP_DUMP=1 enables it;
// FOREST_STAMP_DUMP_TAG suffixes the file names.
static bool stampDumpEnabled()
{
  return app_common::envFlagSet("FOREST_STAMP_DUMP");
}

static void dumpStampMaps(const uint32_t* packed, size_t texelCount, uint32_t textureSize, float maxStampHeight)
{
  const char*          suffix = std::getenv("FOREST_STAMP_DUMP_TAG");
  const std::string    tag    = (suffix != nullptr && suffix[0] != '\0') ? std::string("_") + suffix : std::string();
  std::vector<uint8_t> height(texelCount, 0);
  std::vector<uint8_t> coverage(texelCount, 0);
  std::vector<uint8_t> occlusion(texelCount, 0);

  for(size_t i = 0; i < texelCount; i++)
  {
    const uint32_t entry = packed[i];
    if(!isValidStampMaterialId(stampEntryMaterialId(entry)))
      continue;
    coverage[i]  = 255u;
    height[i]    = uint8_t(std::min(255u, stampEntryHeightRaw(entry) * 255u / STAMP_HEIGHT_MAX_VALUE));
    occlusion[i] = uint8_t(stampEntryOcclusionRaw(entry) * 255u / STAMP_OCCLUSION_MAX_VALUE);
  }

  auto writePgm = [&](const std::string& name, const std::vector<uint8_t>& data) {
    std::ofstream f(name, std::ios::binary);
    if(!f)
    {
      LOGW("Stamp dump: could not open %s\n", name.c_str());
      return;
    }
    f << "P5" << char(10) << textureSize << " " << textureSize << char(10) << "255" << char(10);
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    LOGI("Stamp dump: wrote %s (%ux%u)\n", name.c_str(), textureSize, textureSize);
  };

  // Raw 32-bit entries, so every field can be analyzed offline without adding
  // a channel here each time a new question comes up.
  {
    const std::string name = "stamp_raw" + tag + ".bin";
    std::ofstream     f(name, std::ios::binary);
    if(f)
    {
      f.write(reinterpret_cast<const char*>(packed), std::streamsize(texelCount * sizeof(uint32_t)));
      LOGI("Stamp dump: wrote %s (%zu texels)\n", name.c_str(), texelCount);
    }
  }

  writePgm("stamp_height" + tag + ".pgm", height);
  writePgm("stamp_coverage" + tag + ".pgm", coverage);
  writePgm("stamp_occlusion" + tag + ".pgm", occlusion);
  LOGI("Stamp dump: height PGM is 0..255 over 0..%.2f m\n", double(maxStampHeight));
}

// Summarizes what the bake produced, before the accumulator is wiped.
// Distinguishes the two ways a stamped area can render as bare ground -- texels
// that got no entry at all, versus texels that got one but at a coverage too
// low to promote -- which the rendered image cannot separate. One readback of
// the whole material-id map, shared with the FOREST_STAMP_DUMP file dump; the
// statistics themselves print only when `logStats` is set (FOREST_BAKE_TRACE on
// a bake that filled the accumulator).
static void logStampCoverageStats(Resources& res, const nvvk::Buffer& materialIdBuffer, uint32_t textureSize, float maxStampHeight, bool fromCache, bool logStats)
{
  // A stamp-cache hit never fills the accumulator, so there is nothing to dump.
  const bool dumpMaps = stampDumpEnabled() && !fromCache;
  if(stampDumpEnabled() && fromCache)
    LOGW("FOREST_STAMP_DUMP: the stamp maps came from the cache; delete the stamp cache to dump a bake\n");
  if(!dumpMaps && !logStats)
    return;

  const std::vector<uint8_t> raw = res.readBufferToHost(materialIdBuffer);

  const size_t texelCount = size_t(textureSize) * size_t(textureSize);
  if(raw.size() < texelCount * sizeof(uint32_t))
    return;

  const uint32_t* packed = reinterpret_cast<const uint32_t*>(raw.data());

  if(dumpMaps)
    dumpStampMaps(packed, texelCount, textureSize, maxStampHeight);
  if(!logStats)
    return;

  size_t valid      = 0;
  size_t heightOnly = 0;
  // One bucket per raw 3-bit occlusion code; the log line below lists all 8.
  static_assert(STAMP_OCCLUSION_MAX_VALUE + 1 == 8, "the sky-visibility histogram log line prints 8 buckets");
  uint64_t occlusionHistogram[STAMP_OCCLUSION_MAX_VALUE + 1] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint64_t zeroHeight                                        = 0;

  // Displacement amplitude alongside coverage: a finer map fires the same 16
  // rays per texel over less ground, so it catches tall geometry a coarser map
  // misses and shifts the distribution up (spikes rather than a canopy
  // envelope). The histogram makes that trade visible.
  // Buckets of 4 raw height units (heightRaw >> 2); the log line lists all 8.
  static_assert((STAMP_HEIGHT_MAX_VALUE >> 2) < 8, "the stamp height histogram has 8 buckets of 4 raw units");
  uint64_t heightHistogram[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint64_t heightRawSum       = 0;
  uint32_t heightRawMax       = 0;

  // Which OMM materials the stamp actually references. If the map leans on a
  // handful of ids, every stamped texel shades the same way regardless of what
  // was growing there, which reads as flat ground rather than vegetation.
  uint32_t              maxStampMaterialId = 0;
  std::vector<uint32_t> materialUse;

  for(size_t i = 0; i < texelCount; i++)
  {
    const uint32_t entry      = packed[i];
    const uint32_t materialId = stampEntryMaterialId(entry);
    if(isValidStampMaterialId(materialId))
    {
      valid++;
      occlusionHistogram[stampEntryOcclusionRaw(entry)]++;
      const uint32_t heightRaw = stampEntryHeightRaw(entry);
      if(heightRaw == 0u)
        zeroHeight++;
      heightHistogram[heightRaw >> 2]++;
      heightRawSum += heightRaw;
      heightRawMax       = std::max(heightRawMax, heightRaw);
      maxStampMaterialId = std::max(maxStampMaterialId, materialId);
      if(materialId >= materialUse.size())
        materialUse.resize(size_t(materialId) + 1, 0);
      materialUse[materialId]++;
    }
    else if(entry != 0u)
    {
      heightOnly++;
    }
  }

  size_t   distinctMaterials = 0;
  uint64_t topUse            = 0;
  uint32_t topId             = 0;
  for(size_t m = 0; m < materialUse.size(); m++)
  {
    if(materialUse[m] == 0)
      continue;
    distinctMaterials++;
    if(materialUse[m] > topUse)
    {
      topUse = materialUse[m];
      topId  = uint32_t(m);
    }
  }
  if(valid == 0)
    LOGI("Stamp materials: none (no texel stamped)\n");
  else
    LOGI("Stamp materials: %zu distinct, max stampMaterialId %u (ommIndex %u); most common id %u used by %llu texels\n",
         distinctMaterials, maxStampMaterialId, maxStampMaterialId - STAMP_MATERIAL_ID_FIRST, topId, (unsigned long long)topUse);
  LOGI("Stamp entries with zero height: %llu\n", (unsigned long long)zeroHeight);

  const double pct = texelCount ? 100.0 * double(valid) / double(texelCount) : 0.0;
  LOGI("Stamp coverage: %zu/%zu texels stamped (%.1f%%), %zu non-empty but unstamped\n", valid, texelCount, pct, heightOnly);
  double occSum = 0.0;
  for(uint32_t b = 0; b <= STAMP_OCCLUSION_MAX_VALUE; b++)
    occSum += double(occlusionHistogram[b]) * double(b) / double(STAMP_OCCLUSION_MAX_VALUE);
  LOGI("Stamp sky visibility: mean %.3f; histogram 0..7/7: %llu %llu %llu %llu %llu %llu %llu %llu\n",
       valid ? occSum / double(valid) : 0.0, (unsigned long long)occlusionHistogram[0], (unsigned long long)occlusionHistogram[1],
       (unsigned long long)occlusionHistogram[2], (unsigned long long)occlusionHistogram[3],
       (unsigned long long)occlusionHistogram[4], (unsigned long long)occlusionHistogram[5],
       (unsigned long long)occlusionHistogram[6], (unsigned long long)occlusionHistogram[7]);

  const double perUnit = double(maxStampHeight) / double(STAMP_HEIGHT_MAX_VALUE);
  const double meanRaw = valid ? double(heightRawSum) / double(valid) : 0.0;
  LOGI("Stamp height: mean %.2f m, max %.2f m (raw mean %.2f of %u, quantum %.3f m, maxStampHeight %.2f m)\n",
       meanRaw * perUnit, double(heightRawMax) * perUnit, meanRaw, STAMP_HEIGHT_MAX_VALUE, perUnit, double(maxStampHeight));
  // heightRaw >> 2 above: each bucket spans four raw height steps.
  LOGI("Stamp height histogram (8 buckets of %.2f m, 0..%.2f m): %llu %llu %llu %llu %llu %llu %llu %llu\n", 4.0 * perUnit,
       double(maxStampHeight), (unsigned long long)heightHistogram[0], (unsigned long long)heightHistogram[1],
       (unsigned long long)heightHistogram[2], (unsigned long long)heightHistogram[3],
       (unsigned long long)heightHistogram[4], (unsigned long long)heightHistogram[5],
       (unsigned long long)heightHistogram[6], (unsigned long long)heightHistogram[7]);
}

// Step 5: log the bake statistics, clear the per-texel accumulators that step 4
// filled (the runtime expects them to start empty and adds each visible group's
// stamp data on demand), and free the transient bake-side instance buffer, TLAS
// and scratch. The non-transient buffers (groupStampDeltaBuffer,
// groupHeightMapBuffer, accumulators, uniformBuffer) survive into deinit().
void TextureBaker::resetAccumulatorsAndDestroyBakeResources(Resources& res, BakeContext& ctx)
{
  logStampCoverageStats(res, accumulatedStampMapBuffer, ctx.heightMapTextureSize, ctx.maxStampHeight,
                        ctx.stampDataFromCache, bakeTraceEnabled() && !ctx.stampDataFromCache);

  {
    nvvk::ScopeCommandBuffer cmd(res.device, res.queue);
    vkCmdFillBuffer(cmd, accumulatedHeightMapBuffer.buffer, 0, VK_WHOLE_SIZE, 0);
    vkCmdFillBuffer(cmd, accumulatedStampMapBuffer.buffer, 0, VK_WHOLE_SIZE, 0);
    memoryBarrier(cmd);
  }

  res.allocator->destroyBuffer(ctx.groupInstancesBuffer);
  res.allocator->destroyBuffer(ctx.groupTlasBuffers.buildScratch);
  res.allocator->destroyAcceleration(ctx.groupTlasBuffers.accelerationStructure);
}

void TextureBaker::deinit(Resources& res)
{
  // Pipelines are heap-only (VK_NULL_HANDLE layout) and sample the terrain
  // heightmap through the heap slots forwarded in TextureBakerInfo. Those
  // slots are owned by TerrainVk, which releases them in its own deinit().
  res.allocator->destroyBuffer(groupStampDeltaBuffer);
  res.allocator->destroyBuffer(groupHeightMapBuffer);

  res.allocator->destroyBuffer(accumulatedHeightMapBuffer);
  res.allocator->destroyBuffer(accumulatedStampMapBuffer);

  res.allocator->destroyBuffer(uniformBuffer);

  vkDestroyPipeline(res.device, generatePlantInstancesPipeline, nullptr);
  vkDestroyPipeline(res.device, bakeHeightmapDeltaPipeline, nullptr);
  generatePlantInstancesPipeline = VK_NULL_HANDLE;
  bakeHeightmapDeltaPipeline     = VK_NULL_HANDLE;
  vkDestroyQueryPool(res.device, timingQueryPool, nullptr);
  timingQueryPool = VK_NULL_HANDLE;
}

}  // namespace forestgen
