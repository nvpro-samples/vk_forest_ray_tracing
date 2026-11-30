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

// `SceneVk` owns the GPU scene resources shared across the renderer
// subsystems (forest, terrain, lights, aircraft, scattered objects): the
// geometry / material / instance descriptor arrays read by every hit shader,
// the texture registry, the forest PTLAS zone tables, the unified light system
// with its per-frame spatial grid, and the BC / displacement compression
// pipelines used during load. The `// =====` banners below group the fields.

#pragma once

#include <algorithm>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "nvvk/resource_allocator.hpp"
#include "nvvk/acceleration_structures.hpp"
#include "resources.hpp"
#include "resource_heap_manager.hpp"  // ResourceHeapManager::kInvalidImageSlot
#include "nvvkhl/shaders/dh_scn_desc.h"

#include "shaders/scene/bc_compress_shaderio.h"
#include "shaders/terrain/normalize_displacement_shaderio.h"
#include "shaders/scene/scene_shaderio.h"
#include "shaders/terrain/terrain_shaderio.h"
#include "nvutils/file_operations.hpp"
#include "nvvk/debug_util.hpp"
#include "nvvk/default_structs.hpp"
#include "nvutils/timers.hpp"

#include "shaders/renderer/render_shaderio.h"
#include "shaders/scene/light_shaderio.h"

struct GeometryBuffers
{
  std::string  name;
  uint32_t     vertexCount       = {};
  uint32_t     triangleCount     = {};
  uint32_t     numNonOMMVertices = 0;
  nvvk::Buffer clusters;
  nvvk::Buffer triangles;
  nvvk::Buffer positions;
  nvvk::Buffer texcoordNormals;
  nvvk::Buffer perTriangleOmmIndex;
  nvvk::Buffer perTriangleMaterialIndex;
};


inline void trackGeometryBufferMemory(Resources&                      res,
                                      const GeometryBuffers&          gb,
                                      MemoryTracker::ResourceCategory geometryCategory = MemoryTracker::eCategoryNone)
{
  const std::string& prefix = gb.name;
  res.memoryTracker.addResource(prefix + " triangles", {MemoryTracker::eDeviceBuffer, gb.triangles.bufferSize, geometryCategory});
  res.memoryTracker.addResource(prefix + " vertex positions",
                                {MemoryTracker::eDeviceBuffer, gb.positions.bufferSize, geometryCategory});
  res.memoryTracker.addResource(prefix + " tex coord and normals",
                                {MemoryTracker::eDeviceBuffer, gb.texcoordNormals.bufferSize, geometryCategory});
  res.memoryTracker.addResource(prefix + " clusters", {MemoryTracker::eDeviceBuffer, gb.clusters.bufferSize, geometryCategory});
  res.memoryTracker.addResource(prefix + " per triangle OMM index",
                                {MemoryTracker::eDeviceBuffer, gb.perTriangleOmmIndex.bufferSize, MemoryTracker::eCategoryOmm});
  res.memoryTracker.addResource(prefix + " per triangle material index",
                                {MemoryTracker::eDeviceBuffer, gb.perTriangleMaterialIndex.bufferSize, geometryCategory});
}


struct SceneVk
{
  // ============================================================================
  // 1. Scene descriptor arrays (geometry, materials, instances, OMMs)
  // ============================================================================
  // CPU-side mirrors — the source of truth at scene-build time.  `upload()`
  // packs them into the matching `*Buffer` below; shaders thereafter index
  // those buffers via `sceneData`.
  std::vector<scene_shaderio::Geometry>          geometryAddresses;
  std::vector<nvvkhl_shaders::GltfShadeMaterial> materials;
  std::vector<uint32_t> materialMetadata;  // low 16 bits: flags; high 16 bits: fp16 average UV density
  std::vector<scene_shaderio::InstanceMetadata> instances;
  std::vector<scene_shaderio::OmmMetadata>      omms;

  // GPU mirrors of the arrays above, plus `perInstanceIndexMetadataBuffer`:
  // one PerInstanceIndexMetadata per reserved unique instance ID (previous
  // transform, write index / LOD, pixel counters), written by every instance
  // writer (forest passes, lights, aircraft, scattered objects). `upload()`
  // destroys and rebuilds them; it runs several times during load and never
  // per frame.
  nvvk::Buffer geometryBuffer;
  nvvk::Buffer materialBuffer;
  nvvk::Buffer materialMetadataBuffer;
  nvvk::Buffer instanceBuffer;
  nvvk::Buffer ommBuffer;
  nvvk::Buffer perInstanceIndexMetadataBuffer;

  // Monotonic instance ID allocator — handed out by `reserveInstanceIds`.
  uint32_t uniqueInstanceCount = 0;

  // ============================================================================
  // 2. Scene-wide & terrain buffers
  // ============================================================================
  // `sceneData`/`sceneBuffer` is the root scene buffer every shader reaches by
  // address (push data) to find the rest of this struct's GPU buffers.  The terrain buffers are
  // kept here (rather than in `TerrainVk`) because they're addressed via
  // `sceneData` and consumed by both terrain *and* forest shaders.
  scene_shaderio::Scene sceneData{};
  nvvk::Buffer          sceneBuffer;
  nvvk::Buffer          terrainMaterialLayoutBuffer;

  // ============================================================================
  // 3. Texture registry
  // ============================================================================
  // `textures` is the single bindless texture array consumed by every
  // shader.  `textureNameToIndex` deduplicates by source URI so repeated
  // `loadTexture` calls return the same index.
  std::vector<nvvk::Image>                  textures;
  std::unordered_map<std::string, uint32_t> textureNameToIndex;
  // Color space each cached path was actually uploaded with.  The cache above
  // is keyed on the path alone, so the first caller decides the format for
  // everyone; this lets loadTexture report a later caller that wanted the
  // other one instead of silently handing back a mis-decoded image.
  std::unordered_map<std::string, bool>     textureNameToSrgb;
  std::unordered_map<std::string, bool>     textureNameToAlphaWeightedColorMips;
  std::unordered_map<std::string, uint32_t> textureNameToMaxSize;

  // Source files of the textures loadTexture uploaded, by byte size: the same
  // file under another path (one model shared by biome/ and scatter/) is
  // compared byte for byte and uploads only once.
  struct UploadedTextureFile
  {
    std::filesystem::path path;
    uint32_t              textureIndex           = 0;
    bool                  srgb                   = false;
    bool                  alphaWeightedColorMips = false;
    uint32_t              maxSize                = 0;
  };
  std::unordered_map<uintmax_t, std::vector<UploadedTextureFile>> uploadedTextureFilesBySize;

  // Pixels decoded ahead of time by prefetchTextureFiles, keyed by resolved
  // path.  loadTexture moves the entry out and erases it, so nothing lingers
  // once a texture has been uploaded.
  struct PrefetchedTexture
  {
    std::vector<unsigned char> pixels;
    int32_t                    width      = 0;
    int32_t                    height     = 0;
    int32_t                    components = 0;
  };
  std::unordered_map<std::string, PrefetchedTexture> prefetchedTextures;

  // Per-texture heap slots, appended by registerLoadedTexture next to each
  // `textures` entry. Indices match `textures` 1:1, so a shader holding a
  // texture index can ferry it through to a heap lookup as
  // `sampler2D(heapTextures2D[textureImageHeapSlots[idx]],
  //            heapSamplers[textureSamplerHeapSlots[idx]])`.
  //
  // The RT shaders read these slot tables through the renderer's
  // `m_rtBindlessTextureSlotsBuffer`, which `populateRtBindings` refills when
  // bindings change (load, resize, settings); these vectors own the slots.
  //
  // One image slot and one sampler slot per entry of `textures`. Release
  // happens in `deinit`, before the texture VkImages are destroyed.
  std::vector<uint32_t> textureImageHeapSlots;
  std::vector<uint32_t> textureSamplerHeapSlots;

  // ============================================================================
  // 4. Forest PTLAS zone tables
  // ============================================================================
  // Zone tables of the forest PTLAS (see `scene_shaderio::ZONES_MAX_INSTANCES`):
  // `instanceZoneCounters` and `zonePartitionInfo` hold one entry per zone,
  // `zonePerPartition` one per partition (`getPartitionCount`). Created by
  // `upload()`; the forest passes reset and fill them each frame.
  nvvk::Buffer instanceZoneCounters;
  nvvk::Buffer zonePerPartition;
  nvvk::Buffer zonePartitionInfo;

  // ============================================================================
  // 5. Unified light system & spatial grid
  // ============================================================================
  // `lights` holds every light kind. The renderer lays it out as a static
  // prefix (generated lights, then hand-placed torches), re-uploaded in full by
  // `uploadLightRenderData` when its composition changes, followed by a dynamic
  // tail (spells, flashlight, searchlights) re-sent every frame through
  // `uploadLightRange`. Shaders read only `lightRenderBuffer` and never see the
  // split. `lightMetadata` is the animation state `lights_update.comp.glsl`
  // reads to derive every animated position each frame.
  std::vector<light_shaderio::LightRenderData> lights;         // packed render lights (32 bytes / light, GPU-mirrored)
  std::vector<light_shaderio::LightMetadata>   lightMetadata;  // anim/physics state (mirrored to lightMetadataBuffer)
  nvvk::Buffer                                 lightRenderBuffer;  // GPU mirror of `lights`; sampled by every shader
  nvvk::Buffer lightMetadataBuffer;         // read by `scene/lights_update.comp.glsl` for animation
  nvvk::Buffer lightRenderStagingBuffer;    // host-visible staging for full uploads of `lights`
  nvvk::Buffer lightMetadataStagingBuffer;  // host-visible staging for full uploads of `lightMetadata`

  // Buffers retired by `uploadLightRenderData`; destroyed after a
  // `vkDeviceWaitIdle` at its next call, so no in-flight frame still uses them.
  std::vector<nvvk::Buffer> bufferDestroyQueue;

  // Spatial light grid — rebuilt every frame by `updateLightGrid`
  // (compute dispatch in `scene/scene_update_light_grid.comp.glsl`).
  // Cell size: Renderer's kLightGridCellSize (renderer_scene.cpp).
  nvvk::Buffer                        lightGridCellOffsets;   // per-cell start offset into `lightGridIndices`
  nvvk::Buffer                        lightGridIndices;       // packed light indices, max 512 lights/cell
  nvvk::Buffer lightGridConfigBuffer;  // LightGridRenderData: grid update, RT shaders, froxel pass
  nvvk::Buffer                        lightGridCellCounters;  // atomic insertion counters, reused / cleared per frame
  light_shaderio::LightGridRenderData lightGridRenderData;
  glm::uvec2                          lightGridResolution{};
  // scene_update_light_grid is heap-only (layout = NULL).  The
  // LightGridRenderData buffer is reached by address in the push block.
  VkPipeline lightGridPipeline = VK_NULL_HANDLE;

  // ============================================================================
  // Scene lifecycle & terrain glue
  // ============================================================================

  void setTerrainMaterialLayout(Resources&                                                 res,
                                const terrain_shaderio::TerrainMaterialLayout&             layout,
                                const std::vector<terrain_shaderio::TerrainMaterialEntry>& materialEntries);

  // Light system management.  `updateLightGrid` rebuilds the spatial grid
  // every frame.  `uploadLightRenderData` copies the whole CPU `lights` /
  // `lightMetadata` vectors through staging, growing the device buffers to
  // hold at least `capacityLights` entries; `uploadLightRange` re-sends
  // `count` entries starting at `first` into the existing buffers, which
  // must already hold them (see `lightBufferCapacity`).  `deinitLightGrid`
  // tears down the grid only (so `initLightGrid` can resize it);
  // `deinitLightBuffers` releases the light render / metadata buffers and
  // is called from `deinit`.
  void initLightGrid(Resources& res, glm::vec2 terrainSize, float cellSize);
  void deinitLightGrid(Resources& res);
  void deinitLightBuffers(Resources& res);
  void updateLightGrid(VkCommandBuffer cmd, Resources& res);
  void uploadLightRenderData(VkCommandBuffer cmd, Resources& res, uint32_t capacityLights = 0);
  void uploadLightRange(VkCommandBuffer cmd, uint32_t first, uint32_t count);
  // Lights the current device buffers can hold; 0 before the first upload.
  uint32_t lightBufferCapacity() const;
  // Largest range uploadLightRange accepts: vkCmdUpdateBuffer carries at most
  // 64 KiB per call.
  static constexpr uint32_t kMaxLightRangeUpload =
      65536u / uint32_t(std::max(sizeof(light_shaderio::LightRenderData), sizeof(light_shaderio::LightMetadata)));

  // ============================================================================
  // 6a. GPU BC texture compression pipeline
  // ============================================================================
  // Shared GPU texture compression (BC1/BC3/BC4/BC5) used during scene
  // load.  One compute pipeline (`shaders/scene/bc_compress.comp.glsl`)
  // services all four formats by switching mode in push constants.
  // Heap-only pipeline (pipelineLayout = VK_NULL_HANDLE; no descriptor
  // set).  Per-dispatch state — source-image heap slot, sampler heap
  // slot, output-buffer address, mip parameters — rides in
  // `bc_compress_shaderio::BcCompressPush`, shared with the shader.
  VkPipeline bcCompressPipeline = VK_NULL_HANDLE;
  VkSampler  bcCompressSampler  = VK_NULL_HANDLE;
  uint32_t   bcCompressSamplerSlot{ResourceHeapManager::kInvalidImageSlot};  // Persistent heap sampler slot.

  // Set when the pipeline failed to build, so later textures skip the retry
  // and its warning.
  bool bcCompressPipelineFailed = false;

  bool initGpuCompression(Resources& res);
  void deinitGpuCompression(Resources& res);
  // Per-mip BC dispatch + buffer→image copy.  Shared by the BC1/BC3 color,
  // BC5 and BC4 displacement paths (only `mode` differs, routing to the
  // matching encoder branch in `bc_compress.comp.glsl`).  `srcImage` provides the sampled
  // mip-pyramid (the heap descriptor is written once with all mips for
  // the duration of the call); `dstImage` is the BC-format result
  // image (already transitioned to TRANSFER_DST_OPTIMAL by the
  // caller); `compBuffer` is a scratch buffer big enough for the
  // largest mip's BC blocks (must have VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT).
  // The heap slot the recorded dispatches read is appended to `slotsInUse`; the
  // caller releases it once `cmd` has completed (heap descriptors are host
  // writes, so reusing the slot earlier would change what the dispatch sees).
  // `w`, `h` and `mipLevels` describe `dstImage`, whose mip i is compressed
  // from source mip i + `srcMipOffset`.
  // Returns false, recording nothing, when the heap has no free image slot.
  [[nodiscard]] bool dispatchBcMipChain(VkCommandBuffer        cmd,
                                        Resources&             res,
                                        const nvvk::Image&     srcImage,
                                        VkImage                dstImage,
                                        nvvk::Buffer&          compBuffer,
                                        uint32_t               w,
                                        uint32_t               h,
                                        uint32_t               mipLevels,
                                        uint32_t               mode,
                                        bool                   encodeSrgbColor,
                                        std::vector<uint32_t>& slotsInUse,
                                        uint32_t               srcMipOffset = 0);
  // A texture larger than `maxSize` texels per side (0: no limit) drops its top mips.
  nvvk::Image gpuCompressBC1or3WithMipmaps(Resources&     res,
                                           const uint8_t* rgbaData,
                                           uint32_t       w,
                                           uint32_t       h,
                                           uint32_t       originalComp,
                                           bool           srgb,
                                           bool           alphaWeightedColorMips = false,
                                           uint32_t       maxSize                = 0);
  nvvk::Image gpuCompressBC5WithMipmaps(Resources& res, uint32_t w, uint32_t h, const std::vector<std::vector<uint8_t>>& rgbaMips);

  // ============================================================================
  // 6b. GPU displacement normalization pipeline
  // ============================================================================
  // GPU displacement-texture processing pipeline (the two passes are listed at
  // runDisplacementNormalizePasses), followed by blit-based mipmap generation
  // and a BC4 pass through `dispatchBcMipChain`.  Shares the
  // BC sampler (`bcCompressSampler`) and its heap slot, so
  // `initNormalizationPipeline` runs `initGpuCompression` first.
  //
  // Heap-only pipeline; its push block is
  // normalize_displacement_shaderio::NormalizeDispPush, shared with the shader.
  VkPipeline normalizeDispPipeline = VK_NULL_HANDLE;

  bool initNormalizationPipeline(Resources& res);
  void deinitNormalizationPipeline(Resources& res);
  // Two-pass GPU normalization:
  //   pass 0: reduction — sum every pixel into `sumBuffer` (zeroed by caller).
  //   pass 1: normalize — read sum, subtract offset, write to `normImage`
  //                       which lives in VK_IMAGE_LAYOUT_GENERAL.
  // Caller is responsible for the surrounding compute→transfer barrier on
  // `normImage` before mip generation.  `sumBuffer` must have
  // VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT.  The two heap slots the passes
  // read are appended to `slotsInUse` (see dispatchBcMipChain).  Returns false,
  // recording nothing, when the heap has no free image slots.
  [[nodiscard]] bool runDisplacementNormalizePasses(VkCommandBuffer        cmd,
                                                    Resources&             res,
                                                    const nvvk::Image&     srcImage,
                                                    const nvvk::Image&     normImage,
                                                    nvvk::Buffer&          sumBuffer,
                                                    uint32_t               w,
                                                    uint32_t               h,
                                                    std::vector<uint32_t>& slotsInUse);
  nvvk::Image gpuNormalizeDisplacementWithMipmaps(Resources& res, const uint16_t* rawData, uint32_t w, uint32_t h);

  // ============================================================================
  // CPU compression fallback + texture loading API + scene `upload` plumbing
  // ============================================================================
  // CPU fallback for BC compression, used when the GPU pipeline is
  // unavailable.  Picks BC1 (8 bytes/block) for RGB and BC3 (16
  // bytes/block) for RGBA.  Edge blocks past `w`/`h` are sample-clamped,
  // so dimensions need not be multiples of 4.  Worker pool sized to
  // `hardware_concurrency` (capped down for small textures).
  static std::vector<uint8_t> compressTexture(const uint8_t* data, uint32_t w, uint32_t h, uint32_t comp, VkFormat& outFormat, bool srgb = false);

  void deinit(Resources& res);

  // Plumbing data passed by the renderer into `upload()`: addresses for
  // the wind-sim buffers (owned by `WindVk`), the OMM sparse-data base
  // (owned by `ForestVk`) and the partition count for the zone tables.
  // `SceneVk` does not own any of these — it only forwards the pointers
  // into `sceneData` so shaders can reach them through the scene buffer.
  struct UploadInfo
  {
    uint64_t   airVelocityAddress;
    uint64_t   airDustDensityAddress;
    uint64_t   plantDeflectionAddress;
    uint64_t   windLodMagnitudeAddress;
    glm::uvec2 windResolution;
    glm::uvec2 sceneSize;
    uint32_t   partitionCount;
    uint64_t   ommSparseBlocksBase = 0;
    uint64_t   ommSparseDataBase   = 0;
    uint32_t   ommSparseBlockCount = 0;
    uint32_t   ommSparseDataCount  = 0;
  };

  void upload(Resources& res, const UploadInfo& info);

  // Loads an external texture file via stb_image and registers it in `textures`.
  // When `useCompression` is true and the source has 3+ channels, or is a gray
  // sRGB color texture (expanded to RGBA first), the GPU BC pipeline kicks in: padded to RGBA if needed, BC1/BC3 compression with
  // mipmaps via `gpuCompressBC1or3WithMipmaps`.  Otherwise we upload uncompressed
  // and generate mipmaps via vkCmdBlitImage.  Repeated calls with the same
  // file path return the cached texture index.  `alphaWeightedColorMips` is
  // intended for RGBA albedo/base-color textures: it changes only mip RGB;
  // mip alpha remains a normal average.  A BC-compressed texture larger than
  // `maxSize` texels per side (0: no limit) drops its top mips.
  inline static const std::vector<std::filesystem::path> kDefaultTextureSearchPaths = {".", "..", "../..", "../../.."};

  int32_t loadTexture(Resources&                                res,
                      const char*                               filename,
                      bool                                      useCompression         = true,
                      bool                                      srgb                   = false,
                      bool                                      alphaWeightedColorMips = false,
                      const std::vector<std::filesystem::path>& defaultSearchPaths     = kDefaultTextureSearchPaths,
                      uint32_t                                  maxSize                = 0);

  // Size limit of the plant, scatter and aircraft textures; the terrain keeps
  // its full resolution.
  static constexpr uint32_t kMaxAssetTextureSize = 2048;

  // Top mips a w x h texture drops to fit `maxSize` texels per side (0: no limit).
  static uint32_t mipsAboveSize(uint32_t w, uint32_t h, uint32_t maxSize)
  {
    uint32_t mips = 0;
    while(maxSize != 0 && std::max(w >> mips, h >> mips) > maxSize)
      ++mips;
    return mips;
  }

  // Decodes `paths` on worker threads and keeps the pixels so the matching
  // loadTexture() calls skip stb_image.  The GPU side of loadTexture has to stay
  // on one thread (shared uploader, heap slots and `textures`), but the
  // image decode in front of it dominates the load and is embarrassingly parallel.
  //
  // Decoded pixels are large (raw RGBA), so callers should feed this in chunks
  // and let each chunk drain through loadTexture before queueing the next.
  // Entries are consumed (and freed) by loadTexture; discardPrefetchedTextures
  // drops whatever is left.
  void prefetchTextureFiles(const std::vector<std::string>&           paths,
                            size_t                                    threadCount,
                            const std::vector<std::filesystem::path>& defaultSearchPaths = kDefaultTextureSearchPaths);
  void discardPrefetchedTextures();
  // Decoded-but-not-yet-uploaded count, so callers can keep the prefetch a
  // fixed distance ahead instead of decoding everything up front.
  size_t prefetchedTextureCount() const { return prefetchedTextures.size(); }

  // Loads a displacement texture and normalizes it so the mean is 0.5, on the
  // GPU only: upload raw R16 → normalize via compute → mipmap via blit → BC4.
  // Returns -1 when the file is missing or unreadable or the GPU path fails.
  int32_t loadDisplacementTextureNormalized(Resources&  res,
                                            const char* filename,
                                            const std::vector<std::filesystem::path>& defaultSearchPaths = kDefaultTextureSearchPaths);

  // Load texture from raw image data (for embedded GLTF images)
  int32_t loadTextureFromMemory(Resources&           res,
                                const std::string&   name,
                                const unsigned char* data,
                                int32_t              w,
                                int32_t              h,
                                int32_t              comp,
                                bool                 useCompression         = true,
                                bool                 srgb                   = false,
                                bool                 alphaWeightedColorMips = false,
                                uint32_t             maxSize                = 0);

  inline uint32_t reserveInstanceIds(uint32_t count)
  {
    uint32_t id = uniqueInstanceCount;
    uniqueInstanceCount += count;
    return id;
  }

  inline uint32_t getPartitionCount() const
  {
    // Quadtree partition allocator: target ZONES_MAX_INSTANCES instances per
    // partition, but a parent that splits with ZONES_MAX_INSTANCES+1 instances
    // produces children with only ZONES_MAX_INSTANCES/4.  We overallocate
    // 4x so the partition hash table stays sparse and probe sequences stay short.
    return 4u * uniqueInstanceCount / (scene_shaderio::ZONES_MAX_INSTANCES / 4);
  }

private:
  // ============================================================================
  // loadTexture helpers
  // ============================================================================
  // Cache lookup shared by `loadTexture` (keyed on the resolved path) and
  // `loadTextureFromMemory` (keyed on the name).  Warns when the cached
  // upload used a different color space / mip policy / size limit than the
  // one now requested, since the cache is keyed on `key` alone.  Returns the
  // cached texture index, or -1 when `key` has not been loaded yet.
  int32_t findCachedTexture(const std::string& key, const char* keyKind, bool srgb, bool alphaWeightedColorMips, uint32_t maxSize) const;

  // Index of a texture loadTexture uploaded from a file with the same bytes as
  // `filepath` and the same color space, mip policy and size limit, or -1.
  int32_t findTextureWithSameFile(const std::filesystem::path& filepath, bool srgb, bool alphaWeightedColorMips, uint32_t maxSize) const;

  // GPU half shared by `loadTexture` and `loadTextureFromMemory` once the
  // pixels are decoded: BC-compresses (3+ channels with `useCompression`,
  // dropping the top mips past `maxSize`) or uploads raw with a blit mip
  // chain, registers the texture and records the cache entry for `key`.
  // `data` must remain alive for the duration of the call.  Returns the new
  // texture index, or -1 when the image exceeds the device's 2D image limit.
  int32_t loadDecodedTexture(Resources&           res,
                             const std::string&   key,
                             const unsigned char* data,
                             int32_t              w,
                             int32_t              h,
                             int32_t              comp,
                             bool                 useCompression,
                             bool                 srgb,
                             bool                 alphaWeightedColorMips,
                             uint32_t             maxSize);

  // GPU BC1/BC3 path: pads RGB to RGBA, compresses RGBA with an opaque alpha as
  // BC1 (setting `comp` to 3), then runs the GPU compression pipeline.  `data`
  // must remain alive for the call (read synchronously into staging).
  nvvk::Image loadTextureGpuCompressedImpl(Resources&           res,
                                           const unsigned char* data,
                                           int32_t              w,
                                           int32_t              h,
                                           int32_t&             comp,
                                           bool                 srgb,
                                           bool                 alphaWeightedColorMips,
                                           uint32_t             maxSize);

  // Uncompressed path: creates the destination image, uploads `data`
  // through the uploader ahead of an internal ScopeCommandBuffer, which
  // blits the mip chain (if `generateMipmaps`).  Mutates `comp` to
  // reflect the on-GPU channel count when RGB→RGBA padding is applied.
  // `data` must remain alive for the duration of the call.
  nvvk::Image loadTextureUncompressedImpl(Resources&           res,
                                          const unsigned char* data,
                                          int32_t              w,
                                          int32_t              h,
                                          int32_t&             comp,
                                          bool                 srgb,
                                          bool                 generateMipmaps,
                                          bool                 alphaWeightedColorMips);

  static std::vector<std::vector<uint8_t>> generateAlphaWeightedColorMipChain(const uint8_t* rgbaData,
                                                                              uint32_t       w,
                                                                              uint32_t       h,
                                                                              uint32_t       mipLevels,
                                                                              bool           srgb);
  static void                              uploadRgbaMipChain(Resources&                               res,
                                                              nvvk::Image&                             image,
                                                              const std::vector<std::vector<uint8_t>>& rgbaMips,
                                                              uint32_t                                 w,
                                                              uint32_t                                 h,
                                                              uint32_t                                 mipLevels);

  // Sampler creation (LINEAR, anisotropic, mip-mapped material sampling when
  // `mipmapped`, past the atlas mip clamp when `fullMipChain`), registration
  // into `textures` + heap slots, and memory tracker bookkeeping (`memoryBytes`
  // is the caller's device-memory estimate).  Shared by `loadDecodedTexture`
  // and the displacement path.
  void registerLoadedTexture(Resources& res, nvvk::Image& image, bool mipmapped, size_t memoryBytes, bool fullMipChain);

  // Append heap-slot bookkeeping for the texture that was just pushed
  // into `textures`.  Acquires one image slot
  // (multi-mip sampled view) plus one sampler slot (deduped by the
  // shared sampler pool) and throws when either cannot be written, so
  // the vectors stay 1:1 with `textures`.  Must be called immediately
  // after the matching `textures.push_back(image)` / `emplace_back`
  // so vector indices stay aligned.
  void appendTextureHeapSlots(Resources& res, const nvvk::Image& image, const VkSamplerCreateInfo& samplerInfo);
};


// Big hammer barrier covering shader / transfer / acceleration-structure
// stages.  Used between passes where the precise dependency is intricate.
// Defined in scene_vk.cpp.
void memoryBarrier(VkCommandBuffer cmd);

// Generates mips 1..N-1 of a color image with vkCmdBlitImage2 (LINEAR) from a
// fully populated mip 0 in `srcLayoutOfMip0`.  On return every mip is in
// SHADER_READ_ONLY_OPTIMAL, a single mip included.
void cmdBlitGenerateMipChain(VkCommandBuffer cmd, VkImage image, uint32_t w, uint32_t h, uint32_t mipLevels, VkImageLayout srcLayoutOfMip0);


// Pair of original + compacted BLAS handles plus memory-tracker labels.
// After the compaction copy in
// `compactAccelerationStructures` (see scene/accel_compaction.hpp) the
// original is destroyed unless the caller asked otherwise.
struct CompactableAccel
{
  std::string                     memTrackerName;
  MemoryTracker::ResourceCategory resourceCategory{MemoryTracker::eCategoryLod1AndAbove};
  nvvk::AccelerationStructure     original;
  nvvk::AccelerationStructure     compacted;

  // The structure to reference: `compacted` once compaction ran, `original`
  // when it was skipped (size query failed or the copy could not be allocated).
  const nvvk::AccelerationStructure& current() const { return compacted.address ? compacted : original; }
};

// `compactAccelerationStructures` lives in scene/accel_compaction.hpp so the
// many consumers of scene_vk.hpp do not compile a body only one of them
// calls; include that header from the call site (forest_vk_init.cpp).
