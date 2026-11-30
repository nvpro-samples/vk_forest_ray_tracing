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

// Texture loading and registration methods of `SceneVk`:
//   - `compressTexture`                   — multi-threaded CPU BC1/BC3 fallback
//   - `loadTexture` / `prefetchTextureFiles` — stb_image-driven load (optionally decoded
//                                           ahead on worker threads) + GPU/CPU BC + mip pyramid
//   - `loadDisplacementTextureNormalized` — R16 → normalize → BC4 GPU pipeline
//   - `loadTextureFromMemory`             — same as loadTexture but for embedded GLTF images
//   - `findCachedTexture` / `loadDecodedTexture` — the cache lookup and the GPU half
//                                           shared by the two loaders above
//   - `findTextureWithSameFile`           — loadTexture's lookup of the same file under another path
//   - `registerLoadedTexture` / `appendTextureHeapSlots` — sampler, `textures` entry, heap slots
//
// The BC compression / displacement normalization compute pipelines themselves
// (`initGpuCompression`, `dispatchBcMipChain`, `gpuCompressBC1or3WithMipmaps`,
// `gpuCompressBC5WithMipmaps`, `gpuNormalizeDisplacementWithMipmaps`) live in
// `scene_vk.cpp` because terrain/forest code paths drive them directly.
//
// This TU is the single instantiation site for `stb_image` and `stb_dxt`;
// the corresponding `STB_*_IMPLEMENTATION` defines below MUST stay here.

#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <cstdio>
#include <thread>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STB_DXT_IMPLEMENTATION
#include <stb_image.h>
#include <stb_dxt.h>

#include "scene_vk.hpp"
#include "resources.hpp"
#include "resource_heap_manager.hpp"  // Per-texture heap slot bookkeeping.
#include "worker_threads.hpp"

#include "nvvk/check_error.hpp"
#include "nvvk/mipmaps.hpp"  // nvvk::mipLevels

#include <atomic>


// Worker for compressTexture's CPU thread pool: writes the BC1/BC3
// blocks for [startBlock, endBlock) into `compressed`. Each thread keeps
// its own 4x4 RGBA scratch (`blockData`), which MUST stay thread-local.
//
// Edge blocks past w/h are sample-clamped so non-multiple-of-4 textures
// still produce valid blocks.
static void compressBcBlockRange(uint32_t       startBlock,
                                 uint32_t       endBlock,
                                 const uint8_t* data,
                                 uint32_t       w,
                                 uint32_t       h,
                                 uint32_t       comp,
                                 uint32_t       blockSize,
                                 uint32_t       blocksX,
                                 size_t         bytesPerBlock,
                                 bool           hasAlpha,
                                 uint8_t*       compressed)
{
  std::vector<uint8_t> blockData(blockSize * blockSize * 4);  // thread-local 4x4 RGBA scratch

  for(uint32_t blockIdx = startBlock; blockIdx < endBlock; blockIdx++)
  {
    uint32_t bx = blockIdx % blocksX;
    uint32_t by = blockIdx / blocksX;

    for(uint32_t y = 0; y < blockSize; y++)
    {
      for(uint32_t x = 0; x < blockSize; x++)
      {
        uint32_t srcX   = std::min(bx * blockSize + x, w - 1);
        uint32_t srcY   = std::min(by * blockSize + y, h - 1);
        uint32_t dstIdx = (y * blockSize + x) * 4;
        uint32_t srcIdx = (srcY * w + srcX) * comp;

        blockData[dstIdx + 0] = data[srcIdx + 0];
        blockData[dstIdx + 1] = comp > 1 ? data[srcIdx + 1] : data[srcIdx + 0];
        blockData[dstIdx + 2] = comp > 2 ? data[srcIdx + 2] : data[srcIdx + 0];
        blockData[dstIdx + 3] = comp > 3 ? data[srcIdx + 3] : 255;
      }
    }

    size_t blockOffset = blockIdx * bytesPerBlock;
    stb_compress_dxt_block(&compressed[blockOffset], blockData.data(), hasAlpha ? 1 : 0, STB_DXT_NORMAL);
  }
}

// Anisotropic filtering for every material sampler.
//
// The material path samples through textureGrad with ray-cone gradients, and
// isotropic filtering picks the mip from the *longer* gradient axis.  Looking
// across a ground plane that axis is enormous while the perpendicular one is
// tiny, so a tiled detail texture collapses to a flat wash a few meters out
// even though it is pin-sharp underfoot -- detail present in the asset, gone
// in the render.  Anisotropy is what lets the two axes filter separately.
//
// nvvk::Context enables every core feature the device reports, so
// samplerAnisotropy is already on.  The limit is queried rather than assumed
// (maxSamplerAnisotropy is only guaranteed to reach 16) and cached, because
// this runs once per texture and a scene loads hundreds of them.
static void enableAnisotropy(VkSamplerCreateInfo& info, VkPhysicalDevice physicalDevice)
{
  if(physicalDevice == VK_NULL_HANDLE)
    return;

  static VkPhysicalDevice cachedDevice   = VK_NULL_HANDLE;
  static float            cachedMaxAniso = 1.0f;
  if(physicalDevice != cachedDevice)
  {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physicalDevice, &props);
    cachedMaxAniso = props.limits.maxSamplerAnisotropy;
    cachedDevice   = physicalDevice;
  }

  if(cachedMaxAniso <= 1.0f)
    return;

  info.anisotropyEnable = VK_TRUE;
  info.maxAnisotropy    = std::min(16.0f, cachedMaxAniso);
}

// Material textures are clamped to mip 5: the plant texture atlases pad
// their entries by 32 px, which survives five 2x reductions; coarser mips
// would bleed neighboring atlas entries together.
static constexpr float kMaterialAtlasMaxMipLod = 5.0f;

// Trilinear filtering up to the atlas guard-band clamp, or over the whole chain
// with `fullMipChain`.
static void enableMipmappedMaterialSampling(VkSamplerCreateInfo& info, const nvvk::Image& image, bool fullMipChain)
{
  const uint32_t mipLevels = image.mipLevels == 0 ? 1u : image.mipLevels;
  const float    lastMip   = static_cast<float>(mipLevels - 1u);

  info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  info.minLod     = 0.0f;
  info.maxLod     = fullMipChain ? lastMip : std::min(kMaterialAtlasMaxMipLod, lastMip);
}

std::vector<uint8_t> SceneVk::compressTexture(const uint8_t* data, uint32_t w, uint32_t h, uint32_t comp, VkFormat& outFormat, bool srgb)
{
  // BC compression works on 4x4 blocks
  const uint32_t blockSize   = 4;
  const uint32_t blocksX     = (w + blockSize - 1) / blockSize;
  const uint32_t blocksY     = (h + blockSize - 1) / blockSize;
  const uint32_t totalBlocks = blocksX * blocksY;

  bool         hasAlpha       = (comp == 4);
  const size_t bytesPerBlock  = hasAlpha ? 16 : 8;  // BC3/DXT5 = 16 bytes, BC1/DXT1 = 8 bytes
  const size_t compressedSize = totalBlocks * bytesPerBlock;

  std::vector<uint8_t> compressed(compressedSize);
  outFormat = hasAlpha ? (srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK) :
                         (srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK);

  uint32_t numThreads = std::max(1u, std::thread::hardware_concurrency());
  if(totalBlocks < numThreads * 4)
  {
    numThreads = std::max(1u, totalBlocks / 4);
  }

  std::vector<std::thread> threads;
  threads.reserve(numThreads);
  scene::WorkerExceptions errors;

  uint32_t blocksPerThread = totalBlocks / numThreads;
  uint32_t remainingBlocks = totalBlocks % numThreads;

  {
    scene::JoinThreadsOnExit joinGuard(threads);
    uint32_t                 startBlock = 0;
    for(uint32_t i = 0; i < numThreads; i++)
    {
      uint32_t blocksForThisThread = blocksPerThread + (i < remainingBlocks ? 1 : 0);
      uint32_t endBlock            = startBlock + blocksForThisThread;

      if(blocksForThisThread > 0)
      {
        threads.emplace_back([&errors, startBlock, endBlock, data, w, h, comp, blockSize, blocksX, bytesPerBlock,
                              hasAlpha, out = compressed.data()]() {
          errors.run([&]() {
            compressBcBlockRange(startBlock, endBlock, data, w, h, comp, blockSize, blocksX, bytesPerBlock, hasAlpha, out);
          });
        });
      }

      startBlock = endBlock;
    }
  }
  errors.rethrowFirst();

  return compressed;
}


namespace {

// Pad a tightly-packed 3-channel RGB buffer into a 4-channel RGBA buffer
// so the result can be uploaded as VK_FORMAT_R8G8B8A8_*.  Alpha is filled
// with 0xFF.  `outRgba` is resized to 4*w*h bytes.
void expandRgbToRgba(const unsigned char* rgb, int32_t w, int32_t h, std::vector<uint8_t>& outRgba)
{
  outRgba.assign(size_t(4) * w * h, 255);
  for(int32_t y = 0; y < h; ++y)
  {
    for(int32_t x = 0; x < w; ++x)
    {
      const size_t texel   = size_t(x) + size_t(y) * size_t(w);
      const size_t srcIdx  = texel * 3;
      const size_t dstIdx  = texel * 4;
      outRgba[dstIdx + 0]  = rgb[srcIdx + 0];
      outRgba[dstIdx + 1]  = rgb[srcIdx + 1];
      outRgba[dstIdx + 2]  = rgb[srcIdx + 2];
    }
  }
}

// RGB sources are padded to RGBA before this is consulted, so three
// channels resolve to the four-channel format.
VkFormat selectUncompressedTextureFormat(int32_t comp, bool srgb)
{
  switch(comp)
  {
    case 1:
      return VK_FORMAT_R8_UNORM;
    case 2:
      return VK_FORMAT_R8G8_UNORM;
    default:
      return srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
  }
}

// Memory-tracker estimate for a freshly-loaded texture.  BC-compressed
// 3+-channel textures are sized from their 4x4 block payload, everything
// else from raw w*h*comp.  The 4/3 factor approximates the mip chain
// (geometric series sum 1 + 1/4 + 1/16 + ... -> 4/3).
size_t computeLoadedTextureMemoryBytes(uint32_t w, uint32_t h, uint32_t comp, bool useCompression, bool generateMipmaps)
{
  size_t memorySize = size_t(w) * h * comp;
  if(useCompression && comp >= 3)
  {
    const bool     hasAlpha      = (comp == 4);
    const uint32_t bytesPerBlock = hasAlpha ? 16 : 8;
    const uint32_t bx            = (w + 3) / 4;
    const uint32_t by            = (h + 3) / 4;
    memorySize                   = size_t(bx) * by * bytesPerBlock * 4 / 3;
  }
  else if(generateMipmaps)
  {
    memorySize = memorySize * 4 / 3;
  }
  return memorySize;
}

// True when every texel of the RGBA8 image has an alpha of 255.
bool isAlphaOpaque(const unsigned char* rgba, int32_t w, int32_t h)
{
  const size_t texelCount = size_t(w) * size_t(h);
  for(size_t i = 0; i < texelCount; ++i)
  {
    if(rgba[i * 4 + 3] != 255)
      return false;
  }
  return true;
}

// True when two files of the same size hold the same bytes. Reads both in
// chunks, so neither file is held in memory whole.
bool filesHaveSameBytes(const std::filesystem::path& a, const std::filesystem::path& b)
{
  std::ifstream fileA(a, std::ios::binary);
  std::ifstream fileB(b, std::ios::binary);
  if(!fileA || !fileB)
    return false;
  std::vector<char> chunkA(size_t(1) << 20);
  std::vector<char> chunkB(chunkA.size());
  for(;;)
  {
    fileA.read(chunkA.data(), std::streamsize(chunkA.size()));
    fileB.read(chunkB.data(), std::streamsize(chunkB.size()));
    const std::streamsize readA = fileA.gcount();
    if(readA != fileB.gcount() || std::memcmp(chunkA.data(), chunkB.data(), size_t(readA)) != 0)
      return false;
    if(readA < std::streamsize(chunkA.size()))
      return true;
  }
}

}  // namespace


nvvk::Image SceneVk::loadTextureGpuCompressedImpl(Resources&           res,
                                                  const unsigned char* data,
                                                  int32_t              w,
                                                  int32_t              h,
                                                  int32_t&             comp,
                                                  bool                 srgb,
                                                  bool                 alphaWeightedColorMips,
                                                  uint32_t             maxSize)
{
  // BC1 decodes alpha as 1, at half the size of BC3.
  if(comp == 4 && isAlphaOpaque(data, w, h))
  {
    comp = 3;
    return gpuCompressBC1or3WithMipmaps(res, data, w, h, 3, srgb, alphaWeightedColorMips, maxSize);
  }

  std::vector<uint8_t> data_rgba;
  if(comp == 3)
  {
    expandRgbToRgba(data, w, h, data_rgba);
  }

  const uint8_t* rgbaPtr = (comp == 3) ? data_rgba.data() : reinterpret_cast<const uint8_t*>(data);
  return gpuCompressBC1or3WithMipmaps(res, rgbaPtr, w, h, comp, srgb, alphaWeightedColorMips, maxSize);
}


nvvk::Image SceneVk::loadTextureUncompressedImpl(Resources&           res,
                                                 const unsigned char* data,
                                                 int32_t              w,
                                                 int32_t              h,
                                                 int32_t&             comp,
                                                 bool                 srgb,
                                                 bool                 generateMipmaps,
                                                 bool                 alphaWeightedColorMips)
{
  nvvk::ScopeCommandBuffer cmd(res.device, res.queue);

  std::vector<uint8_t> data_rgba;
  nvvk::Image          image{};
  VkImageCreateInfo    image_create_info    = DEFAULT_VkImageCreateInfo;
  bool                 uploadedFullMipChain = false;
  image_create_info.extent                  = VkExtent3D{uint32_t(w), uint32_t(h), 1};
  image_create_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  if(generateMipmaps)
  {
    image_create_info.mipLevels = nvvk::mipLevels(VkExtent2D{image_create_info.extent.width, image_create_info.extent.height});
  }

  if(comp == 3)
  {
    image_create_info.format = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    expandRgbToRgba(data, w, h, data_rgba);

    NVVK_CHECK(res.allocator->createImage(image, image_create_info, DEFAULT_VkImageViewCreateInfo));
    NVVK_CHECK(res.uploader->appendImage(image, std::span(data_rgba), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    NVVK_DBG_NAME(image.image);

    comp = 4;  // RGB padded to RGBA -- caller's `comp` now reflects the on-GPU channel count.
  }
  else
  {
    image_create_info.format = selectUncompressedTextureFormat(comp, srgb);

    NVVK_CHECK(res.allocator->createImage(image, image_create_info, DEFAULT_VkImageViewCreateInfo));
    const bool useAlphaWeighted = generateMipmaps && alphaWeightedColorMips && srgb && comp == 4;
    if(useAlphaWeighted)
    {
      std::vector<std::vector<uint8_t>> rgbaMips =
          generateAlphaWeightedColorMipChain(reinterpret_cast<const uint8_t*>(data), uint32_t(w), uint32_t(h),
                                             image_create_info.mipLevels, srgb);
      uploadRgbaMipChain(res, image, rgbaMips, uint32_t(w), uint32_t(h), image_create_info.mipLevels);
      uploadedFullMipChain = true;
    }
    else
    {
      NVVK_CHECK(res.uploader->appendImage(image, std::span(data, comp * w * h), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    }
    NVVK_DBG_NAME(image.image);
  }

  if(!uploadedFullMipChain)
    res.flushUploads();

  if(generateMipmaps && !uploadedFullMipChain)
  {
    cmdBlitGenerateMipChain(cmd, image.image, image_create_info.extent.width, image_create_info.extent.height,
                            image_create_info.mipLevels, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  }

  return image;
}


void SceneVk::registerLoadedTexture(Resources& res, nvvk::Image& image, bool mipmapped, size_t memoryBytes, bool fullMipChain)
{
  VkSamplerCreateInfo samplerCreateInfo{};
  samplerCreateInfo.sType     = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  samplerCreateInfo.magFilter = VK_FILTER_LINEAR;
  samplerCreateInfo.minFilter = VK_FILTER_LINEAR;
  if(mipmapped)
  {
    enableMipmappedMaterialSampling(samplerCreateInfo, image, fullMipChain);
  }

  enableAnisotropy(samplerCreateInfo, res.physicalDevice);

  res.samplerPool->acquireSampler(image.descriptor.sampler, samplerCreateInfo);

  textures.push_back(image);
  appendTextureHeapSlots(res, image, samplerCreateInfo);

  res.memoryTracker.addResource("Textures", {MemoryTracker::eDeviceImage, memoryBytes});
}

int32_t SceneVk::findCachedTexture(const std::string& key, const char* keyKind, bool srgb, bool alphaWeightedColorMips, uint32_t maxSize) const
{
  const auto it = textureNameToIndex.find(key);
  if(it == textureNameToIndex.end())
    return -1;

  // Dedup is by `key` only, so whoever loaded this file first fixed its
  // format for everyone. A file pulled in as both a color map and a data
  // map (normal / ORM / mask) therefore samples wrong for one of the two:
  // an sRGB albedo handed back as UNORM comes out roughly 3.5x too bright
  // and washed out. Nothing here can repair it after the upload, so report
  // it rather than let it show up as a mystery in the render.
  const auto srgbIt = textureNameToSrgb.find(key);
  if(srgbIt != textureNameToSrgb.end() && srgbIt->second != srgb)
  {
    LOGW(
        "Texture '%s' was uploaded as %s but is now requested as %s; the cache is keyed on %s "
        "alone, so both users get the %s image and one of them samples wrong.\n",
        key.c_str(), srgbIt->second ? "sRGB" : "UNORM", srgb ? "sRGB" : "UNORM", keyKind, srgbIt->second ? "sRGB" : "UNORM");
  }
  const auto alphaMipIt = textureNameToAlphaWeightedColorMips.find(key);
  if(alphaMipIt != textureNameToAlphaWeightedColorMips.end() && alphaMipIt->second != alphaWeightedColorMips)
  {
    LOGW(
        "Texture '%s' was uploaded with alpha-weighted color mips %s but is now requested with them %s; "
        "the cache is keyed on %s alone, so both users get the first mip policy.\n",
        key.c_str(), alphaMipIt->second ? "enabled" : "disabled", alphaWeightedColorMips ? "enabled" : "disabled", keyKind);
  }
  const auto maxSizeIt = textureNameToMaxSize.find(key);
  if(maxSizeIt != textureNameToMaxSize.end() && maxSizeIt->second != maxSize)
  {
    LOGW(
        "Texture '%s' was uploaded with a size limit of %u but is now requested with %u (0: none); the cache is keyed "
        "on %s alone, so both users get the first size.\n",
        key.c_str(), maxSizeIt->second, maxSize, keyKind);
  }
  return int32_t(it->second);
}

int32_t SceneVk::findTextureWithSameFile(const std::filesystem::path& filepath, bool srgb, bool alphaWeightedColorMips, uint32_t maxSize) const
{
  std::error_code ec;
  const uintmax_t size = std::filesystem::file_size(filepath, ec);
  const auto      it   = ec ? uploadedTextureFilesBySize.end() : uploadedTextureFilesBySize.find(size);
  if(it == uploadedTextureFilesBySize.end())
    return -1;
  for(const UploadedTextureFile& file : it->second)
  {
    if(file.srgb == srgb && file.alphaWeightedColorMips == alphaWeightedColorMips && file.maxSize == maxSize
       && filesHaveSameBytes(file.path, filepath))
      return int32_t(file.textureIndex);
  }
  return -1;
}

// Largest width / height a 2D image can have on this device.
static uint32_t maxImageDimension2D(const Resources& res)
{
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(res.physicalDevice, &props);
  return props.limits.maxImageDimension2D;
}

int32_t SceneVk::loadDecodedTexture(Resources&           res,
                                    const std::string&   key,
                                    const unsigned char* data,
                                    int32_t              w,
                                    int32_t              h,
                                    int32_t              comp,
                                    bool                 useCompression,
                                    bool                 srgb,
                                    bool                 alphaWeightedColorMips,
                                    uint32_t             maxSize)
{
  const bool generateMipmaps = true;

  // Past the device limit the image creation would be fatal; the material
  // renders with its factors instead.
  const uint32_t maxDim = maxImageDimension2D(res);
  if(uint32_t(w) > maxDim || uint32_t(h) > maxDim)
  {
    LOGW("Texture '%s' is %dx%d, larger than the %u texel texture limit; skipped\n", key.c_str(), w, h, maxDim);
    return -1;
  }

  // A gray or gray+alpha color texture would upload as R8 / R8G8 UNORM: it
  // would sample as (g, 0, 0) and skip the sRGB decode. Expand it to RGBA.
  std::vector<uint8_t> grayExpanded;
  if(srgb && comp < 3)
  {
    const size_t texelCount = size_t(w) * size_t(h);
    grayExpanded.resize(texelCount * 4);
    for(size_t i = 0; i < texelCount; ++i)
    {
      const uint8_t gray      = data[i * comp];
      grayExpanded[i * 4 + 0] = gray;
      grayExpanded[i * 4 + 1] = gray;
      grayExpanded[i * 4 + 2] = gray;
      grayExpanded[i * 4 + 3] = comp == 2 ? data[i * comp + 1] : uint8_t(255);
    }
    data = grayExpanded.data();
    comp = 4;
  }

  // Both helpers copy `data` (and any RGB->RGBA scratch they allocate) into
  // staging and finish their uploads before returning.
  nvvk::Image image{};
  uint32_t    droppedMips = 0;
  if(useCompression && comp >= 3)
  {
    image       = loadTextureGpuCompressedImpl(res, data, w, h, comp, srgb, alphaWeightedColorMips, maxSize);
    droppedMips = mipsAboveSize(uint32_t(w), uint32_t(h), maxSize);
  }
  else
  {
    image = loadTextureUncompressedImpl(res, data, w, h, comp, srgb, generateMipmaps, alphaWeightedColorMips);
  }

  res.uploader->releaseCompletedAllocations();

  registerLoadedTexture(res, image, generateMipmaps,
                        computeLoadedTextureMemoryBytes(std::max(1u, uint32_t(w) >> droppedMips),
                                                        std::max(1u, uint32_t(h) >> droppedMips), uint32_t(comp),
                                                        useCompression, generateMipmaps),
                        false);

  const uint32_t textureIndex              = uint32_t(textures.size() - 1);
  textureNameToIndex[key]                  = textureIndex;
  textureNameToSrgb[key]                   = srgb;
  textureNameToAlphaWeightedColorMips[key] = alphaWeightedColorMips;
  textureNameToMaxSize[key]                = maxSize;
  return int32_t(textureIndex);
}

void SceneVk::appendTextureHeapSlots(Resources& res, const nvvk::Image& image, const VkSamplerCreateInfo& samplerInfo)
{
  if(res.resourceHeap == nullptr || !res.resourceHeap->isSupported())
    throw std::runtime_error("Scene texture registration requires descriptor-heap support");

  // Reserved first, so the push_backs below cannot throw once the slots are acquired.
  textureImageHeapSlots.reserve(textures.capacity());
  textureSamplerHeapSlots.reserve(textures.capacity());

  const uint32_t imageSlot = res.resourceHeap->acquireImageSlot();
  if(imageSlot == ResourceHeapManager::kInvalidImageSlot)
    throw std::runtime_error("No image descriptor slot is available for a scene texture");

  // Material sampling needs every mip and layer, with a 2D image view.
  const uint32_t levels = image.mipLevels == 0 ? 1u : image.mipLevels;
  const uint32_t layers = image.arrayLayers == 0 ? 1u : image.arrayLayers;
  if(NVVK_FAIL_REPORT(res.resourceHeap->writeSampledImageWithMips(imageSlot, image.image, image.format, image.descriptor.imageLayout,
                                                                  levels, layers, VK_IMAGE_VIEW_TYPE_2D))
     != VK_SUCCESS)
  {
    res.resourceHeap->releaseImageSlot(imageSlot);
    throw std::runtime_error("Could not write the image descriptor for a scene texture");
  }

  const uint32_t samplerSlot = res.resourceHeap->acquireSamplerSlot(samplerInfo);
  if(samplerSlot == ResourceHeapManager::kInvalidImageSlot)
  {
    res.resourceHeap->releaseImageSlot(imageSlot);
    throw std::runtime_error("Could not allocate the sampler descriptor for a scene texture");
  }

  textureImageHeapSlots.push_back(imageSlot);
  textureSamplerHeapSlots.push_back(samplerSlot);
}


// Loads an external texture file via stb_image and registers it in `textures`.
// When `useCompression` is true and the source has 3+ channels, or is a gray
// sRGB color texture (expanded to RGBA first), the GPU BC pipeline kicks in: padded to RGBA if needed, BC1/BC3 compression with
// mipmaps via `gpuCompressBC1or3WithMipmaps`.  Otherwise we upload uncompressed
// and generate mipmaps via vkCmdBlitImage.  Repeated calls with the same
// file path return the cached texture index.
int32_t SceneVk::loadTexture(Resources&                                res,
                             const char*                               filename,
                             bool                                      useCompression,
                             bool                                      srgb,
                             bool                                      alphaWeightedColorMips,
                             const std::vector<std::filesystem::path>& defaultSearchPaths,
                             uint32_t                                  maxSize)
{
  const std::filesystem::path filepath = nvutils::findFile(filename, defaultSearchPaths, false);
  if(filepath.empty())
  {
    LOGW("Texture NOT FOUND: '%s'\n", filename);
    return -1;
  }

  const std::string key = filepath.string();
  {
    const int32_t cached = findCachedTexture(key, "path", srgb, alphaWeightedColorMips, maxSize);
    if(cached >= 0)
      return cached;
  }

  // The same file under another path uploads once; this path maps to it.
  const int32_t sameFile = findTextureWithSameFile(filepath, srgb, alphaWeightedColorMips, maxSize);
  if(sameFile >= 0)
  {
    prefetchedTextures.erase(key);
    textureNameToIndex[key]                  = uint32_t(sameFile);
    textureNameToSrgb[key]                   = srgb;
    textureNameToAlphaWeightedColorMips[key] = alphaWeightedColorMips;
    textureNameToMaxSize[key]                = maxSize;
    return sameFile;
  }

  int32_t w    = 0;
  int32_t h    = 0;
  int32_t comp = 0;

  // Pixels may already be decoded by prefetchTextureFiles; take ownership of
  // them and drop the cache entry so the (large) raw buffer is not held twice.
  std::vector<unsigned char> prefetched;
  {
    auto it = prefetchedTextures.find(key);
    if(it != prefetchedTextures.end())
    {
      prefetched = std::move(it->second.pixels);
      w          = it->second.width;
      h          = it->second.height;
      comp       = it->second.components;
      prefetchedTextures.erase(it);
    }
  }

  std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> decoded(nullptr, &stbi_image_free);
  stbi_uc*                                             data = prefetched.empty() ? nullptr : prefetched.data();
  if(data == nullptr)
  {
    decoded.reset(stbi_load(key.c_str(), &w, &h, &comp, 0));
    data = decoded.get();
  }
  if(!data)
  {
    LOGW("Texture LOAD FAILED: '%s'\n", key.c_str());
    return -1;
  }
  assert(comp >= 1 && comp <= 4);

  const int32_t textureIndex =
      loadDecodedTexture(res, key, data, w, h, comp, useCompression, srgb, alphaWeightedColorMips, maxSize);
  std::error_code ec;
  const uintmax_t fileSize = std::filesystem::file_size(filepath, ec);
  if(textureIndex >= 0 && !ec)
    uploadedTextureFilesBySize[fileSize].push_back({filepath, uint32_t(textureIndex), srgb, alphaWeightedColorMips, maxSize});
  return textureIndex;
}

// Decodes `paths` across worker threads into `prefetchedTextures`.  Only the
// stb_image call is parallel; the GPU-side upload/compress stays in
// loadTexture, which must run on one thread.
void SceneVk::prefetchTextureFiles(const std::vector<std::string>&           paths,
                                   size_t                                    threadCount,
                                   const std::vector<std::filesystem::path>& defaultSearchPaths)
{
  if(paths.empty())
    return;

  // Resolve and filter first: paths already uploaded (or already prefetched)
  // are skipped, and duplicates within `paths` collapse to one decode.
  std::vector<std::string> pending;
  pending.reserve(paths.size());
  for(const std::string& path : paths)
  {
    const std::filesystem::path resolved = nvutils::findFile(path, defaultSearchPaths, false);
    if(resolved.empty())
      continue;
    const std::string key = resolved.string();
    if(textureNameToIndex.count(key) || prefetchedTextures.count(key))
      continue;
    if(std::find(pending.begin(), pending.end(), key) == pending.end())
      pending.push_back(key);
  }
  if(pending.empty())
    return;

  std::vector<PrefetchedTexture> decoded(pending.size());

  const size_t            workerCount = std::max<size_t>(1, std::min(pending.size(), threadCount));
  std::atomic<size_t>     nextIndex{0};
  scene::WorkerExceptions errors;
  auto                    decodeLoop = [&]() {
    errors.run([&]() {
      while(!errors.failed())
      {
        const size_t i = nextIndex.fetch_add(1, std::memory_order_relaxed);
        if(i >= pending.size())
          break;

        int32_t  w = 0, h = 0, comp = 0;
        stbi_uc* data = stbi_load(pending[i].c_str(), &w, &h, &comp, 0);
        if(!data)
          continue;  // loadTexture will report the failure when it gets here

        decoded[i].width      = w;
        decoded[i].height     = h;
        decoded[i].components = comp;
        decoded[i].pixels.assign(data, data + size_t(w) * size_t(h) * size_t(comp));
        stbi_image_free(data);
      }
    });
  };

  std::vector<std::thread> workers;
  workers.reserve(workerCount - 1);
  {
    scene::JoinThreadsOnExit joinGuard(workers);
    for(size_t t = 1; t < workerCount; ++t)
      workers.emplace_back(decodeLoop);
    decodeLoop();
  }
  errors.rethrowFirst();

  for(size_t i = 0; i < pending.size(); ++i)
  {
    if(!decoded[i].pixels.empty())
      prefetchedTextures.emplace(pending[i], std::move(decoded[i]));
  }
}

void SceneVk::discardPrefetchedTextures()
{
  prefetchedTextures.clear();
}

// Loads a displacement texture and normalizes it so the mean is 0.5, on the
// GPU only: upload raw R16 → normalize via compute → mipmap via blit → BC4.
// Returns -1 when the file is missing or unreadable or the GPU path fails.
int32_t SceneVk::loadDisplacementTextureNormalized(Resources& res, const char* filename, const std::vector<std::filesystem::path>& defaultSearchPaths)
{
  if(filename == nullptr || filename[0] == '\0')
    return -1;

  const std::filesystem::path filepath = nvutils::findFile(filename, defaultSearchPaths, false);
  if(filepath.empty())
  {
    LOGW("Texture NOT FOUND: '%s'\n", filename);
    return -1;
  }

  // Own key space: the same file loaded as a color texture is a different
  // (BC1/BC3, unnormalized) image and must not be handed back here, or vice versa.
  const std::string key = "displacement:" + filepath.string();
  auto              it  = textureNameToIndex.find(key);
  if(it != textureNameToIndex.end())
    return it->second;

  int32_t w        = 0;
  int32_t h        = 0;
  int32_t comp     = 0;
  int32_t req_comp = 1;

  // Load as 16-bit regardless of source depth (stb promotes 8-bit to 16-bit).
  // All per-pixel work (sum + normalize) happens on GPU.
  uint16_t* data16 = stbi_load_16(filepath.string().c_str(), &w, &h, &comp, req_comp);
  if(!data16)
  {
    LOGW("Texture LOAD FAILED: '%s'\n", filename);
    return -1;
  }
  const uint32_t maxDim = maxImageDimension2D(res);
  if(uint32_t(w) > maxDim || uint32_t(h) > maxDim)
  {
    LOGW("Displacement texture '%s' is %dx%d, larger than the %u texel texture limit; skipped\n", filename, w, h, maxDim);
    stbi_image_free(data16);
    return -1;
  }

  nvvk::Image image = gpuNormalizeDisplacementWithMipmaps(res, data16, uint32_t(w), uint32_t(h));
  stbi_image_free(data16);

  if(image.image == VK_NULL_HANDLE)
  {
    LOGW("GPU displacement processing failed for '%s'\n", filename);
    return -1;
  }

  uint32_t bx      = (w + 3) / 4;
  uint32_t by      = (h + 3) / 4;
  size_t   memSize = size_t(bx) * by * 8 * 4 / 3;  // BC4: 8 bytes/block, ~4/3 for mip chain
  // Not an atlas: the tessellator coarsens displacement past mip 5 with distance.
  registerLoadedTexture(res, image, true, memSize, true);

  textureNameToIndex[key] = uint32_t(textures.size() - 1);
  return uint32_t(textures.size() - 1);
}

// Load texture from raw image data (for embedded GLTF images)
int32_t SceneVk::loadTextureFromMemory(Resources&           res,
                                       const std::string&   name,
                                       const unsigned char* data,
                                       int32_t              w,
                                       int32_t              h,
                                       int32_t              comp,
                                       bool                 useCompression,
                                       bool                 srgb,
                                       bool                 alphaWeightedColorMips,
                                       uint32_t             maxSize)
{
  if(!data || w <= 0 || h <= 0 || comp <= 0 || comp > 4)
  {
    LOGW("Invalid texture data for '%s'\n", name.c_str());
    return -1;
  }

  // Check cache
  const int32_t cached = findCachedTexture(name, "name", srgb, alphaWeightedColorMips, maxSize);
  if(cached >= 0)
    return cached;

  return loadDecodedTexture(res, name, data, w, h, comp, useCompression, srgb, alphaWeightedColorMips, maxSize);
}
