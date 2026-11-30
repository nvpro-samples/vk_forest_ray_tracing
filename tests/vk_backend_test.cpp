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

// Backend smoke test: device bring-up with the validation layers, descriptor
// heap and sampler deduplication, buffers (fill / inline update / copy /
// readback), staged buffer and image uploads, mip generation, blit, a GPU timer
// section, a runtime-compiled compute shader writing through a buffer device
// address, a descriptor-heap access micro-benchmark, a cluster build when the
// device supports it, and a BLAS / TLAS / vkCmdTraceRaysKHR round trip. Prints
// PASS/FAIL per check and returns the number of failures.

// The VMA implementation lives in the application's renderer.cpp; the test
// carries its own copy.
#define VMA_IMPLEMENTATION

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <volk.h>

#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>
#include <nvutils/profiler.hpp>
#include <nvvk/acceleration_structures.hpp>
#include <nvvk/async_uploader.hpp>
#include <nvvk/barriers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/commands.hpp>
#include <nvvk/context.hpp>
#include <nvvk/default_structs.hpp>
#include <nvvk/frame_uploader.hpp>
#include <nvvk/mipmaps.hpp>
#include <nvvk/profiler_vk.hpp>
#include <nvvk/resource_allocator.hpp>
#include <nvvk/sbt_generator.hpp>
#include <nvvk/validation_settings.hpp>
#include <nvvkglsl/glsl.hpp>

#include "resource_heap_manager.hpp"

// Byte sizes of the structs shared with the shaders. GLSL has no sizeof, so the
// pins live here; the DX12 sample pins the same sizes in its HLSL header test,
// keep both equal.
#include "nvvkhl/shaders/dh_scn_desc.h"
#include "nvvkhl/shaders/dh_sky.h"
#include "renderer/froxel_shaderio.h"
#include "renderer/render_shaderio.h"
#include "renderer/sky_env_map.h"
#include "scene/light_shaderio.h"
#include "scene/player_wake_shaderio.h"
#include "scene/scene_shaderio.h"

static_assert(sizeof(render_shaderio::FrameInfo) == 496, "FrameInfo");
static_assert(sizeof(render_shaderio::RtBindings) == 152, "RtBindings");
static_assert(sizeof(render_shaderio::BindlessTextureSlot) == 8, "BindlessTextureSlot");
static_assert(sizeof(render_shaderio::PushConstant) == 232, "PushConstant");
static_assert(sizeof(render_shaderio::TerrainShaderOutput) == 10152, "TerrainShaderOutput");
static_assert(sizeof(render_shaderio::CompositingShaderIO) == 120, "CompositingShaderIO");
static_assert(sizeof(render_shaderio::FogComputePushConstant) == 120, "FogComputePushConstant");
static_assert(sizeof(render_shaderio::FroxelComputePushConstant) == 48, "FroxelComputePushConstant");
static_assert(sizeof(render_shaderio::PlayerProbeShaderIO) == 40, "PlayerProbeShaderIO");
static_assert(sizeof(render_shaderio::AircraftProbeShaderIO) == 40, "AircraftProbeShaderIO");
static_assert(sizeof(render_shaderio::P010EncodeShaderIO) == 32, "P010EncodeShaderIO");
static_assert(sizeof(render_shaderio::DlssGuideCleanupShaderIO) == 64, "DlssGuideCleanupShaderIO");
static_assert(sizeof(scene_shaderio::Scene) == 176, "Scene");
static_assert(sizeof(scene_shaderio::Geometry) == 48, "Geometry");
static_assert(sizeof(scene_shaderio::PerInstanceIndexMetadata) == 64, "PerInstanceIndexMetadata");
static_assert(sizeof(scene_shaderio::ZonePartitionInfo) == 8, "ZonePartitionInfo");
static_assert(sizeof(nvvkhl_shaders::GltfShadeMaterial) == 124, "GltfShadeMaterial");
static_assert(sizeof(nvvkhl_shaders::PhysicalSkyParameters) == 88, "PhysicalSkyParameters");
static_assert(sizeof(light_shaderio::LightRenderData) == 32, "LightRenderData");
static_assert(sizeof(light_shaderio::LightMetadata) == 32, "LightMetadata");
static_assert(sizeof(light_shaderio::LightGridRenderData) == 64, "LightGridRenderData");
static_assert(sizeof(light_shaderio::LightsShaderIO) == 128, "LightsShaderIO");
static_assert(sizeof(light_shaderio::LightGridPush) == 32, "LightGridPush");
static_assert(sizeof(light_shaderio::LightsPush) == 16, "LightsPush");
static_assert(sizeof(froxel_shaderio::FroxelConfig) == 328, "FroxelConfig");
static_assert(sizeof(player_wake_shaderio::PlayerWakePoint) == 40, "PlayerWakePoint");
static_assert(sizeof(player_wake_shaderio::PlayerWake) == 1012, "PlayerWake");
static_assert(sizeof(shaderio::SkyEnvMapPush) == 32, "SkyEnvMapPush");

namespace {

int              g_failures = 0;
std::atomic<int> g_loggedErrors{0};

void check(bool ok, const char* name)
{
  printf("%s: %s\n", ok ? "PASS" : "FAIL", name);
  if(!ok)
  {
    g_failures++;
  }
}

std::filesystem::path exeDirectory()
{
  return nvutils::getExecutablePath().parent_path();
}

std::optional<VkLayerProperties> findInstanceLayer(const char* layerName)
{
  if(volkInitialize() != VK_SUCCESS)
    return std::nullopt;
  uint32_t count = 0;
  if(vkEnumerateInstanceLayerProperties(&count, nullptr) != VK_SUCCESS || count == 0)
    return std::nullopt;
  std::vector<VkLayerProperties> layers(count);
  if(vkEnumerateInstanceLayerProperties(&count, layers.data()) != VK_SUCCESS)
    return std::nullopt;
  for(const VkLayerProperties& layer : layers)
  {
    if(std::strcmp(layer.layerName, layerName) == 0)
      return layer;
  }
  return std::nullopt;
}

// Single-time command buffer; the destructor submits and waits.
class ScopeCommandBuffer
{
public:
  ScopeCommandBuffer(VkDevice device, const nvvk::QueueInfo& queue)
      : m_device(device)
      , m_queue(queue)
  {
    m_pool = nvvk::createTransientCommandPool(device, queue.familyIndex);
    NVVK_CHECK(nvvk::beginSingleTimeCommands(m_cmd, device, m_pool));
  }
  ~ScopeCommandBuffer()
  {
    NVVK_CHECK(nvvk::endSingleTimeCommands(m_cmd, m_device, m_pool, m_queue.queue));
    vkDestroyCommandPool(m_device, m_pool, nullptr);
  }
  operator VkCommandBuffer() const { return m_cmd; }

private:
  VkDevice        m_device{};
  nvvk::QueueInfo m_queue{};
  VkCommandPool   m_pool{};
  VkCommandBuffer m_cmd{};
};

void memoryBarrier(VkCommandBuffer cmd)
{
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
}

// Heap-only compute pipeline: no layout, push data through vkCmdPushDataEXT.
VkPipeline createHeapComputePipeline(VkDevice device, const shaderc::SpvCompilationResult& spirv)
{
  VkPipelineCreateFlags2CreateInfo flags2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
  flags2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;

  VkShaderModuleCreateInfo shaderInfo = nvvkglsl::GlslCompiler::makeShaderModuleCreateInfo(spirv);

  VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  info.pNext       = &flags2;
  info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  info.stage.pNext = &shaderInfo;
  info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  info.stage.pName = "main";
  info.layout      = VK_NULL_HANDLE;

  VkPipeline pipeline = VK_NULL_HANDLE;
  if(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) != VK_SUCCESS)
    return VK_NULL_HANDLE;
  return pipeline;
}

void cmdPushData(VkCommandBuffer cmd, const void* data, size_t size)
{
  VkPushDataInfoEXT pushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
  pushInfo.offset = 0;
  pushInfo.data   = {data, size};
  vkCmdPushDataEXT(cmd, &pushInfo);
}

void cmdCopyBuffer(VkCommandBuffer cmd, const nvvk::Buffer& src, const nvvk::Buffer& dst, VkDeviceSize size)
{
  VkBufferCopy region{0, 0, size};
  vkCmdCopyBuffer(cmd, src.buffer, dst.buffer, 1, &region);
}

// Tightly packed copy of one mip level into `buffer` at `offset`.
void cmdCopyImageToBuffer(VkCommandBuffer cmd, const nvvk::Image& image, const nvvk::Buffer& buffer, VkDeviceSize offset, uint32_t mip)
{
  VkBufferImageCopy region{};
  region.bufferOffset     = offset;
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1};
  region.imageExtent      = {std::max(image.extent.width >> mip, 1u), std::max(image.extent.height >> mip, 1u), 1};
  vkCmdCopyImageToBuffer(cmd, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer.buffer, 1, &region);
}

// Reads one RGBA8 texel out of a tightly packed readback region.
void readTexel(const uint8_t* mapping, VkDeviceSize offset, uint32_t rowTexels, uint32_t x, uint32_t y, uint8_t out[4])
{
  memcpy(out, mapping + offset + (uint64_t(y) * rowTexels + x) * 4, 4);
}

bool texelNear(const uint8_t texel[4], int r, int g, int b, int a, int tolerance)
{
  return std::abs(int(texel[0]) - r) <= tolerance && std::abs(int(texel[1]) - g) <= tolerance
         && std::abs(int(texel[2]) - b) <= tolerance && std::abs(int(texel[3]) - a) <= tolerance;
}

// The application's upload path: an AsyncUploader on the graphics queue whose
// batches are bracketed by full barriers (Resources' orderUploadBatch), images
// uploaded one mip level at a time, staging reclaimed once a batch completed.
void testAsyncUploader(nvvk::ResourceAllocator& alloc, VkDevice device, const nvvk::QueueInfo& queue)
{
  uint32_t   batchBegins = 0;
  uint32_t   batchEnds   = 0;
  const auto orderBatch  = [&](VkCommandBuffer cmd, uint32_t, nvvk::SemaphoreState&, bool begin, void*) -> void* {
    if(begin)
    {
      ++batchBegins;
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                              VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    else
    {
      ++batchEnds;
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                              VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }
    return nullptr;
  };
  nvvk::AsyncUploader uploader;
  const VkResult      initResult = uploader.init({.allocator        = &alloc,
                                                  .transferQueue    = queue,
                                                  .targetQueue      = queue,
                                                  .flushSize        = ~0u,
                                                  .keepBlockCount   = 0,
                                                  .debugName        = "backend test async uploads",
                                                  .onSubmitCallback = orderBatch});
  check(initResult == VK_SUCCESS, "AsyncUploader::init");
  if(initResult != VK_SUCCESS)
    return;

  constexpr uint32_t     kSize        = 64;
  constexpr VkDeviceSize kBufferBytes = 4096;
  constexpr VkDeviceSize kMip0Offset  = kBufferBytes;
  constexpr VkDeviceSize kMip1Offset  = kMip0Offset + kSize * kSize * 4;
  nvvk::Buffer           buffer, readback;
  nvvk::Image            image;
  check(alloc.createBuffer(buffer, kBufferBytes, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
                           VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE)
            == VK_SUCCESS,
        "createBuffer async upload target");
  check(alloc.createBuffer(readback, kMip1Offset + (kSize / 2) * (kSize / 2) * 4, 0, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                           VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT)
            == VK_SUCCESS,
        "createBuffer async upload readback");
  {
    VkImageCreateInfo ci = DEFAULT_VkImageCreateInfo;
    ci.format            = VK_FORMAT_R8G8B8A8_UNORM;
    ci.extent            = {kSize, kSize, 1};
    ci.mipLevels         = 2;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    check(alloc.createImage(image, ci) == VK_SUCCESS, "createImage async upload target (2 mips)");
  }

  std::vector<uint32_t> words(kBufferBytes / 4);
  for(uint32_t i = 0; i < uint32_t(words.size()); i++)
    words[i] = 0xA000u + i;
  check(uploader.appendBuffer(buffer, 0, std::span<const uint32_t>(words)) == VK_SUCCESS, "AsyncUploader::appendBuffer");

  // One tracked layout per image: each level starts from UNDEFINED, as in the app.
  bool imageAppended = true;
  for(uint32_t mip = 0; mip < 2; mip++)
  {
    const uint32_t       size = kSize >> mip;
    std::vector<uint8_t> pixels(size_t(size) * size * 4);
    for(uint32_t y = 0; y < size; y++)
    {
      for(uint32_t x = 0; x < size; x++)
      {
        uint8_t* p = &pixels[(size_t(y) * size + x) * 4];
        p[0]       = uint8_t(x);
        p[1]       = uint8_t(y);
        p[2]       = uint8_t(100 + mip);
        p[3]       = 255;
      }
    }
    image.descriptor.imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    const VkResult result = uploader.appendImageSub(image, {0, 0, 0}, {size, size, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1},
                                                    pixels.size(), pixels.data(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    imageAppended = imageAppended && result == VK_SUCCESS;
  }
  check(imageAppended, "AsyncUploader::appendImageSub per mip level");

  check(uploader.flushPending() == VK_SUCCESS && uploader.waitForCompletion() == VK_SUCCESS, "AsyncUploader flush and wait");
  check(batchBegins >= 1 && batchBegins == batchEnds, "AsyncUploader submit callback brackets every batch");
  check(image.descriptor.imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, "AsyncUploader image layout tracking");

  {
    ScopeCommandBuffer cmd(device, queue);
    cmdCopyBuffer(cmd, buffer, readback, kBufferBytes);
    nvvk::cmdImageMemoryBarrier(cmd, image, {.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});
    cmdCopyImageToBuffer(cmd, image, readback, kMip0Offset, 0);
    cmdCopyImageToBuffer(cmd, image, readback, kMip1Offset, 1);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT);
  }
  alloc.autoInvalidateBuffer(readback);
  check(memcmp(readback.mapping, words.data(), kBufferBytes) == 0, "AsyncUploader buffer contents");
  uint8_t texel[4];
  readTexel(readback.mapping, kMip0Offset, kSize, 37, 21, texel);
  bool texelsOk = texelNear(texel, 37, 21, 100, 255, 0);
  readTexel(readback.mapping, kMip1Offset, kSize / 2, 30, 5, texel);
  texelsOk = texelsOk && texelNear(texel, 30, 5, 101, 255, 0);
  check(texelsOk, "AsyncUploader mip 0 and mip 1 texels");

  uploader.releaseCompletedAllocations();
  check(uploader.getAllocationCount() == 0, "AsyncUploader staging reclaimed after completion");

  uploader.deinit();
  alloc.destroyBuffer(buffer);
  alloc.destroyBuffer(readback);
  alloc.destroyImage(image);
}

bool compileValid(const shaderc::SpvCompilationResult& result)
{
  if(result.GetCompilationStatus() != shaderc_compilation_status_success)
  {
    printf("%s\n", result.GetErrorMessage().c_str());
    return false;
  }
  return true;
}

struct TestShaderArgs
{
  uint64_t outAddress;
  uint32_t count;
  uint32_t pad;
};

const char* kTestShader = R"glsl(
#version 460
#extension GL_GOOGLE_include_directive : enable
#include "shaderio_core.h"
layout(push_constant, scalar) uniform TestShaderArgs_
{
  uint64_t outAddress;
  uint     count;
  uint     pad;
} args;
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
void main()
{
  if(gl_GlobalInvocationID.x < args.count)
  {
    SHIO_ARRAY_ELEM(U32Buffer, args.outAddress, d, gl_GlobalInvocationID.x) = gl_GlobalInvocationID.x * 3u + 1u;
  }
}
)glsl";

const char* kBenchShader = R"glsl(
#version 460
#extension GL_GOOGLE_include_directive : enable
#include "shaderio_core.h"
#include "heap_resources.h"
layout(push_constant, scalar) uniform BenchArgs_
{
  uint     texSlot;
  uint     samSlot;
  uint     outSlot;
  uint     taps;
  uint64_t bufAddress;
} a;
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer Vec4Buffer
{
  vec4 d[];
};
#ifdef NONUNIFORM
#define IDX(x) nonuniformEXT(x)
#else
#define IDX(x) (x)
#endif
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
void main()
{
  uvec2 id  = gl_GlobalInvocationID.xy;
  vec2  uv  = (vec2(id) + 0.5) / vec2(1920.0, 1080.0);
  vec4  acc = vec4(0, 0, 0, 0);
#ifdef BUFFER_LOADS
  for(uint i = 0; i < a.taps; i++)
    acc += Vec4Buffer(a.bufAddress).d[(id.y * 1920u + id.x + i * 4096u) & 0xFFFFu];
#elif defined(ATOMIC32)
  uint prev = atomicAdd(U32Buffer(a.bufAddress).d[(id.y * 1920u + id.x) & 0x3FFFFu], 1u);
  acc.x = float(prev);
#elif defined(ATOMIC64_CAS)
  uint64_t prev = atomicCompSwap(U64Buffer(a.bufAddress).d[(id.y * 1920u + id.x) & 0x1FFFFu], 0ul, uint64_t(id.x + 1u));
  acc.x = float(uint(prev));
#else
  for(uint i = 0; i < a.taps; i++)
    acc += textureLod(sampler2D(heapTextures2D[IDX(a.texSlot)], heapSamplers[IDX(a.samSlot)]), uv + vec2(i, i) * 0.001, 0);
#endif
  imageStore(heapStorageImages2D_rgba16f[IDX(a.outSlot)], ivec2(id), acc);
}
)glsl";

}  // namespace

int main()
{
  nvutils::Logger::getInstance().breakOnError(false);
  nvutils::Logger::getInstance().setLogCallback([](nvutils::Logger::LogLevel level, const std::string&) {
    if(level == nvutils::Logger::LogLevel::eERROR)
    {
      g_loggedErrors++;
    }
  });

  // ---- Context -------------------------------------------------------------
  // The ray-tracing, descriptor-heap, cluster and opacity-micromap features the
  // tested paths need. The feature structs outlive ctx.init().
  VkPhysicalDeviceAccelerationStructureFeaturesKHR accelFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtPipelineFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
  VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDeviceDescriptorHeapFeaturesEXT heapFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
  VkPhysicalDeviceShaderUntypedPointersFeaturesKHR untypedPointersFeatures{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR};
  VkPhysicalDeviceClusterAccelerationStructureFeaturesNV clusterFeatures{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV};
  VkPhysicalDeviceOpacityMicromapFeaturesEXT ommFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};

  nvvk::ContextInitInfo info{};
  info.applicationName    = "vk_backend_test";
  info.apiVersion         = VK_API_VERSION_1_4;
  info.verbose            = false;
  info.instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
  info.deviceExtensions   = {
      {VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME},
      {VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME},
      {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, &accelFeatures},
      {VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, &rtPipelineFeatures},
      {VK_KHR_RAY_QUERY_EXTENSION_NAME, &rayQueryFeatures},
      {VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME, &heapFeatures},
      {VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME, &untypedPointersFeatures},
      {VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME, &clusterFeatures, false, 2},
      {VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME, &ommFeatures, false},
  };

  // The validation layer must know VK_EXT_descriptor_heap (SDK 1.4.350+).
  nvvk::ValidationSettings               validation{};
  const std::optional<VkLayerProperties> validationLayer = findInstanceLayer("VK_LAYER_KHRONOS_validation");
  const bool validationUsable = validationLayer.has_value() && validationLayer->specVersion >= VK_MAKE_API_VERSION(0, 1, 4, 350);
  if(validationUsable)
  {
    validation.setPreset(nvvk::ValidationSettings::LayerPresets::eStandard);
    validation.printf_to_stdout = VK_TRUE;
    // The same spurious layer-settings warning main.cpp filters.
    validation.message_id_filter.push_back("VALIDATION-SETTINGS");
    validation.message_id_filter.push_back("0x7f1922d7");
    validation.unique_handles   = VK_FALSE;
    info.enableValidationLayers = true;
    info.instanceCreateInfoExt  = validation.buildPNextChain();
  }
  else
  {
    info.enableValidationLayers = false;
    printf("  VK_LAYER_KHRONOS_validation 1.4.350+ not found; running without validation\n");
  }

  nvvk::Context ctx;
  if(ctx.init(info) != VK_SUCCESS)
  {
    check(false, "Context::init");
    return 1;
  }
  check(true, "Context::init");

  const VkDevice         device         = ctx.getDevice();
  const VkPhysicalDevice physicalDevice = ctx.getPhysicalDevice();
  const nvvk::QueueInfo  queue          = ctx.getQueueInfo(0);
  const bool             hasClusters    = ctx.hasExtensionEnabled(VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME);
  const bool             hasOmm         = ctx.hasExtensionEnabled(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);

  VkPhysicalDeviceClusterAccelerationStructurePropertiesNV clusterProps{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV};
  VkPhysicalDeviceAccelerationStructurePropertiesKHR accelProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR,
                                                                hasClusters ? &clusterProps : nullptr};
  VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR,
                                                          &accelProps};
  VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &rtProps};
  vkGetPhysicalDeviceProperties2(physicalDevice, &props2);
  {
    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &familyCount, families.data());
    printf("  %s, Vulkan %u.%u\n", props2.properties.deviceName, VK_API_VERSION_MAJOR(props2.properties.apiVersion),
           VK_API_VERSION_MINOR(props2.properties.apiVersion));
    check(ctx.getPhysicalDeviceFeatures13().synchronization2 == VK_TRUE, "synchronization2 supported");
    check(props2.properties.apiVersion >= VK_API_VERSION_1_4, "device API version >= 1.4");
    check(props2.properties.limits.timestampPeriod > 0.0f && families[queue.familyIndex].timestampValidBits > 0, "timestamp frequency");
    check(rtPipelineFeatures.rayTracingPipeline && accelFeatures.accelerationStructure && rayQueryFeatures.rayQuery,
          "ray tracing features enabled");
  }

  nvvk::ResourceAllocator alloc;
  {
    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.flags            = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    allocatorInfo.physicalDevice   = physicalDevice;
    allocatorInfo.device           = device;
    allocatorInfo.instance         = ctx.getInstance();
    allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_4;
    check(alloc.init(allocatorInfo) == VK_SUCCESS, "ResourceAllocator::init");
  }
  // The uploads are recorded into the smoke command buffer below.
  nvvk::FrameUploader uploader;
  check(uploader.init({.allocator = &alloc, .debugName = "backend test uploads"}) == VK_SUCCESS, "FrameUploader::init");

  ResourceHeapManager heap;
  check(heap.init(physicalDevice, device, &alloc), "ResourceHeapManager::init");

  VkSamplerCreateInfo pointClampSampler = DEFAULT_VkSamplerCreateInfo;
  pointClampSampler.magFilter           = VK_FILTER_NEAREST;
  pointClampSampler.minFilter           = VK_FILTER_NEAREST;
  pointClampSampler.addressModeU        = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  pointClampSampler.addressModeV        = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  pointClampSampler.addressModeW        = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  const uint32_t samplerA               = heap.acquireSamplerSlot(DEFAULT_VkSamplerCreateInfo);
  const uint32_t samplerB               = heap.acquireSamplerSlot(DEFAULT_VkSamplerCreateInfo);
  const uint32_t samplerC               = heap.acquireSamplerSlot(pointClampSampler);
  check(samplerA != ResourceHeapManager::kInvalidImageSlot && samplerA == samplerB && samplerA != samplerC, "sampler deduplication");
  heap.releaseSamplerSlot(samplerB);
  heap.releaseSamplerSlot(samplerC);

  nvutils::ProfilerManager              profilerManager;
  nvutils::ProfilerTimeline::CreateInfo timelineInfo{};
  timelineInfo.name                   = "test";
  nvutils::ProfilerTimeline* timeline = profilerManager.createTimeline(timelineInfo);
  nvvk::ProfilerGpuTimer     gpuTimer;
  gpuTimer.init(timeline, device, physicalDevice, int(queue.familyIndex), true);

  // ---- Resources -----------------------------------------------------------
  constexpr VkDeviceSize kBufferBytes = 1u << 20;
  constexpr VkBufferUsageFlags2KHR kDeviceUsage = VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT;
  constexpr VmaAllocationCreateFlags kReadbackFlags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
  constexpr VmaAllocationCreateFlags kUploadFlags =
      VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
  nvvk::Buffer deviceBuffer, readbackBuffer, stagedBuffer, stagedReadback, shaderOut, shaderReadback;
  check(alloc.createBuffer(deviceBuffer, kBufferBytes, kDeviceUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE) == VK_SUCCESS,
        "createBuffer device");
  check(deviceBuffer.address != 0, "buffer device address");
  check(alloc.createBuffer(readbackBuffer, kBufferBytes, 0, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kReadbackFlags) == VK_SUCCESS
            && readbackBuffer.mapping != nullptr,
        "createBuffer readback (mapped)");
  check(alloc.createBuffer(stagedReadback, 4096, 0, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kReadbackFlags) == VK_SUCCESS,
        "createBuffer staged readback");
  check(alloc.createBuffer(shaderReadback, 4096, 0, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kReadbackFlags) == VK_SUCCESS,
        "createBuffer shader readback");
  check(alloc.createBuffer(stagedBuffer, 4096, kDeviceUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE) == VK_SUCCESS, "createBuffer staged");
  check(alloc.createBuffer(shaderOut, 4096, kDeviceUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE) == VK_SUCCESS, "createBuffer shader out");

  nvvk::Buffer uploadBuffer;
  check(alloc.createBuffer(uploadBuffer, 4096, VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kUploadFlags) == VK_SUCCESS
            && uploadBuffer.mapping,
        "createBuffer upload (mapped)");

  std::vector<uint32_t> stagedData(1024);
  for(uint32_t i = 0; i < 1024; i++)
  {
    stagedData[i] = 0x1000 + i;
  }
  check(uploader.appendBuffer(stagedBuffer, 0, std::span<const uint32_t>(stagedData)) == VK_SUCCESS, "FrameUploader::appendBuffer");

  constexpr uint32_t kSrcSize = 256, kDstSize = 128;
  nvvk::Image        srcImage, dstImage;
  {
    VkImageCreateInfo ci = DEFAULT_VkImageCreateInfo;
    ci.format            = VK_FORMAT_R8G8B8A8_UNORM;
    ci.extent            = {kSrcSize, kSrcSize, 1};
    ci.mipLevels         = nvvk::mipLevels(VkExtent2D{kSrcSize, kSrcSize});
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    check(alloc.createImage(srcImage, ci) == VK_SUCCESS && srcImage.mipLevels == 9, "createImage 256x256 with mips");
    ci.extent    = {kDstSize, kDstSize, 1};
    ci.mipLevels = 1;
    check(alloc.createImage(dstImage, ci) == VK_SUCCESS, "createImage 128x128");
  }
  std::vector<uint8_t> pixels(kSrcSize * kSrcSize * 4);
  for(uint32_t y = 0; y < kSrcSize; y++)
  {
    for(uint32_t x = 0; x < kSrcSize; x++)
    {
      uint8_t* p = &pixels[(y * kSrcSize + x) * 4];
      p[0]       = uint8_t(x);
      p[1]       = uint8_t(y);
      p[2]       = 128;
      p[3]       = 255;
    }
  }
  check(uploader.appendImage(srcImage, pixels.size(), pixels.data(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) == VK_SUCCESS,
        "FrameUploader::appendImage");

  // Tightly packed readback regions: mip 0, mip 1 and the blit target.
  constexpr VkDeviceSize kMip0Offset = 0, kMip1Offset = 512 * 1024, kDstOffset = 768 * 1024;
  nvvk::Buffer           imageReadback;
  check(alloc.createBuffer(imageReadback, 1u << 20, 0, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kReadbackFlags) == VK_SUCCESS,
        "createBuffer image readback");

  // ---- Runtime-compiled compute shader ---------------------------------------------
  nvvkglsl::GlslCompiler compiler;
  compiler.addSearchPaths({std::filesystem::path(VKFOREST_SHADER_DIR), std::filesystem::path(VKFOREST_TEST_SHADER_DIR),
                           exeDirectory() / "shaders"});
  compiler.defaultTarget();
  compiler.defaultOptions();
  compiler.options().AddMacroDefinition("SMOKE_CLUSTER_ID", hasClusters ? "1" : "0");
  VkPipeline testPipeline = VK_NULL_HANDLE;
  {
    shaderc::SpvCompilationResult spirv =
        compiler.CompileGlslToSpv(kTestShader, shaderc_glsl_compute_shader, "vk_backend_test.comp.glsl", compiler.options());
    check(compileValid(spirv), "CompileGlslToSpv test shader");
    if(compileValid(spirv))
    {
      testPipeline = createHeapComputePipeline(device, spirv);
      check(testPipeline != VK_NULL_HANDLE, "vkCreateComputePipelines test shader");
    }
  }

  // ---- Recording -----------------------------------------------------------------
  const uint32_t header[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
  {
    ScopeCommandBuffer cmd(device, queue);
    auto               section = gpuTimer.cmdAsyncSection(cmd, "smoke");

    uploader.cmdUploadAppended(cmd);
    memoryBarrier(cmd);

    vkCmdFillBuffer(cmd, deviceBuffer.buffer, 0, VK_WHOLE_SIZE, 0xDEADBEEFu);
    memoryBarrier(cmd);
    vkCmdUpdateBuffer(cmd, deviceBuffer.buffer, 0, sizeof(header), header);
    memoryBarrier(cmd);
    cmdCopyBuffer(cmd, deviceBuffer, readbackBuffer, kBufferBytes);
    cmdCopyBuffer(cmd, stagedBuffer, stagedReadback, 4096);

    nvvk::cmdGenerateMipmaps(cmd, srcImage.image, {kSrcSize, kSrcSize}, srcImage.mipLevels, 1, srcImage.descriptor.imageLayout);
    nvvk::cmdImageMemoryBarrier(cmd, srcImage, {.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});
    nvvk::cmdImageMemoryBarrier(cmd, dstImage, {.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL});
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1]  = {int32_t(kSrcSize), int32_t(kSrcSize), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1]  = {int32_t(kDstSize), int32_t(kDstSize), 1};
    vkCmdBlitImage(cmd, srcImage.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dstImage.image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    nvvk::cmdImageMemoryBarrier(cmd, dstImage, {.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});
    cmdCopyImageToBuffer(cmd, srcImage, imageReadback, kMip0Offset, 0);
    cmdCopyImageToBuffer(cmd, srcImage, imageReadback, kMip1Offset, 1);
    cmdCopyImageToBuffer(cmd, dstImage, imageReadback, kDstOffset, 0);

    if(testPipeline)
    {
      heap.cmdBindHeaps(cmd);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, testPipeline);
      TestShaderArgs args{shaderOut.address, 1024, 0};
      cmdPushData(cmd, &args, sizeof(args));
      vkCmdDispatch(cmd, 1024 / 64, 1, 1);
      memoryBarrier(cmd);
      cmdCopyBuffer(cmd, shaderOut, shaderReadback, 4096);
    }
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT);
  }
  // The scope waited for its command buffer; allocations without a frame state go at once.
  uploader.releaseCompletedAllocations();

  // ---- Verification --------------------------------------------------------------
  {
    alloc.autoInvalidateBuffer(readbackBuffer);
    alloc.autoInvalidateBuffer(stagedReadback);
    const uint32_t* words    = reinterpret_cast<const uint32_t*>(readbackBuffer.mapping);
    bool            headerOk = memcmp(words, header, sizeof(header)) == 0;
    bool            fillOk   = true;
    for(uint64_t i = 4; i < kBufferBytes / 4 && fillOk; i++)
    {
      fillOk = words[i] == 0xDEADBEEFu;
    }
    check(headerOk, "vkCmdUpdateBuffer header");
    check(fillOk, "vkCmdFillBuffer 0xDEADBEEF");
    check(memcmp(stagedReadback.mapping, stagedData.data(), 4096) == 0, "staged buffer upload");
  }
  {
    alloc.autoInvalidateBuffer(imageReadback);
    uint8_t texel[4];
    readTexel(imageReadback.mapping, kMip0Offset, kSrcSize, 37, 201, texel);
    check(texelNear(texel, 37, 201, 128, 255, 0), "image upload mip 0 texel");
    readTexel(imageReadback.mapping, kMip1Offset, kSrcSize / 2, 10, 20, texel);
    check(texelNear(texel, 21, 41, 128, 255, 1), "cmdGenerateMipmaps mip 1 texel (2x2 box)");
    readTexel(imageReadback.mapping, kMip1Offset, kSrcSize / 2, 127, 0, texel);
    check(texelNear(texel, 254, 1, 128, 255, 1), "cmdGenerateMipmaps mip 1 corner texel");
    readTexel(imageReadback.mapping, kDstOffset, kDstSize, 10, 20, texel);
    check(texelNear(texel, 21, 41, 128, 255, 1), "vkCmdBlitImage linear texel");
    check(srcImage.descriptor.imageLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
              && dstImage.descriptor.imageLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          "image layout tracking");
  }
  if(testPipeline)
  {
    alloc.autoInvalidateBuffer(shaderReadback);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(shaderReadback.mapping);
    bool            ok    = true;
    for(uint32_t i = 0; i < 1024 && ok; i++)
    {
      ok = words[i] == i * 3u + 1u;
    }
    check(ok, "compute shader store through buffer device address");
  }
  {
    nvutils::ProfilerTimeline::TimerInfo timerInfo;
    std::string                          apiName;
    bool                                 found = timeline->getAsyncTimerInfo("smoke", timerInfo, apiName);
    printf("  GPU section 'smoke': %.1f us (%s)\n", found ? timerInfo.gpu.last : 0.0, apiName.c_str());
    check(found && timerInfo.numAveraged > 0 && timerInfo.gpu.last > 0.0 && apiName == "VK", "ProfilerGpuTimer async section");
  }

  // ---- AsyncUploader: the application's upload path -------------------------------
  testAsyncUploader(alloc, device, queue);

  // ---- Micro-benchmark: heap access patterns ------------------------------------
  // 1920x1080 threads, 8 taps each; prints GPU time per dispatch for
  // non-uniform vs uniform descriptor indexing, sampled vs buffer-address
  // reads, and the cost of re-binding the heaps between dispatches.
  {
    struct Variant
    {
      const char*              name;
      std::vector<std::string> defines;
      bool                     rebind;
    };
    const Variant variants[] = {
        {"sample, nonuniformEXT", {"NONUNIFORM"}, false},
        {"sample, uniform index", {}, false},
        {"sample, uniform, rebind heaps", {}, true},
        {"buffer address loads, nonuniformEXT", {"NONUNIFORM", "BUFFER_LOADS"}, false},
        {"buffer address loads, uniform index", {"BUFFER_LOADS"}, false},
        {"32-bit atomicAdd, distinct addresses", {"ATOMIC32"}, false},
        {"64-bit atomicCompSwap, distinct addresses", {"ATOMIC64_CAS"}, false},
    };

    nvvk::Image       benchOut;
    VkImageCreateInfo oi = DEFAULT_VkImageCreateInfo;
    oi.format            = VK_FORMAT_R16G16B16A16_SFLOAT;
    oi.extent            = {1920, 1080, 1};
    oi.usage             = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    check(alloc.createImage(benchOut, oi) == VK_SUCCESS, "createImage bench output");
    const uint32_t benchOutSlot = heap.acquireImageSlot();
    check(heap.writeStorageImage(benchOutSlot, benchOut.image, benchOut.format, VK_IMAGE_LAYOUT_GENERAL) == VK_SUCCESS,
          "write storage-image descriptor");
    const uint32_t benchTexSlot = heap.acquireImageSlot();
    check(heap.writeSampledImage(benchTexSlot, srcImage.image, srcImage.format, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) == VK_SUCCESS,
          "write sampled-image descriptor");
    check(heap.writeSampledImage(benchTexSlot + 1, srcImage.image, srcImage.format, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
              == VK_ERROR_VALIDATION_FAILED_EXT,
          "reject unallocated image descriptor slot");
    check(heap.writeSampledImage(ResourceHeapManager::kInvalidImageSlot, srcImage.image, srcImage.format, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
              == VK_ERROR_VALIDATION_FAILED_EXT,
          "reject invalid image descriptor slot");
    check(heap.writeStorageImage(benchOutSlot, VK_NULL_HANDLE, benchOut.format, VK_IMAGE_LAYOUT_GENERAL) == VK_ERROR_VALIDATION_FAILED_EXT,
          "reject null descriptor image");
    check(heap.writeSampledImageWithMips(benchTexSlot, srcImage.image, srcImage.format, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0)
              == VK_ERROR_VALIDATION_FAILED_EXT,
          "reject empty descriptor mip range");
    nvvk::Buffer benchBuf;
    check(alloc.createBuffer(benchBuf, 1u << 20, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE) == VK_SUCCESS,
          "createBuffer bench");

    struct BenchArgs
    {
      uint32_t texSlot, samSlot, outSlot, taps;
      uint64_t bufAddress;
    };
    constexpr uint32_t kDispatches = 20;
    for(const Variant& v : variants)
    {
      shaderc::CompileOptions options(compiler.options());
      for(const std::string& define : v.defines)
      {
        options.AddMacroDefinition(define, "1");
      }
      shaderc::SpvCompilationResult spirv =
          compiler.CompileGlslToSpv(kBenchShader, shaderc_glsl_compute_shader, "bench.comp.glsl", options);
      if(!compileValid(spirv))
      {
        check(false, "compile bench shader");
        continue;
      }
      VkPipeline pipeline = createHeapComputePipeline(device, spirv);
      if(pipeline == VK_NULL_HANDLE)
      {
        check(false, "create bench pipeline");
        continue;
      }
      {
        ScopeCommandBuffer cmd(device, queue);
        nvvk::cmdImageMemoryBarrier(cmd, benchOut, {.newLayout = VK_IMAGE_LAYOUT_GENERAL});
        nvvk::cmdImageMemoryBarrier(cmd, srcImage, {.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        heap.cmdBindHeaps(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        BenchArgs args{benchTexSlot, samplerA, benchOutSlot, 8, benchBuf.address};
        cmdPushData(cmd, &args, sizeof(args));
        auto section = gpuTimer.cmdAsyncSection(cmd, v.name);
        for(uint32_t i = 0; i < kDispatches; i++)
        {
          if(v.rebind)
          {
            heap.cmdBindHeaps(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            cmdPushData(cmd, &args, sizeof(args));
          }
          vkCmdDispatch(cmd, 1920 / 16, (1080 + 15) / 16, 1);
          memoryBarrier(cmd);
        }
      }
      vkDestroyPipeline(device, pipeline, nullptr);
      timeline->frameAdvance();
      nvutils::ProfilerTimeline::TimerInfo timerInfo{};
      std::string                          api;
      if(timeline->getAsyncTimerInfo(v.name, timerInfo, api))
        printf("  bench %-44s %8.1f us / dispatch\n", v.name, timerInfo.gpu.last / double(kDispatches));
      else
        printf("  bench %-44s (no timer)\n", v.name);
    }
    heap.releaseImageSlot(benchOutSlot);
    heap.releaseImageSlot(benchTexSlot);
    alloc.destroyImage(benchOut);
    alloc.destroyBuffer(benchBuf);
  }

  // ---- Cluster acceleration structures from triangles ------------------------------
  // Four two-triangle clusters: COMPUTE_SIZES must return a size for every
  // record and the explicit-destination build must complete without a device
  // loss.
  if(hasClusters)
  {
    constexpr uint32_t               kClusters = 4;
    constexpr VkBufferUsageFlags2KHR kInputUsage =
        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    constexpr VkBufferUsageFlags2KHR kAccelUsage =
        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    nvvk::Buffer clasVertices, clasIndices, clasArgs, clasCount, clasSizes, clasAddresses, clasDeviceAddresses,
        clasScratch, clasImplicit, clasStorage;
    check(alloc.createBuffer(clasVertices, kClusters * 4 * 3 * sizeof(float), kInputUsage, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kUploadFlags)
              == VK_SUCCESS,
          "createBuffer clas vertices");
    check(alloc.createBuffer(clasIndices, kClusters * 6, kInputUsage, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kUploadFlags) == VK_SUCCESS,
          "createBuffer clas indices");
    check(alloc.createBuffer(clasArgs, kClusters * sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV),
                             kInputUsage, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kUploadFlags)
              == VK_SUCCESS,
          "createBuffer clas args");
    check(alloc.createBuffer(clasAddresses, kClusters * sizeof(uint64_t), VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
                             VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kUploadFlags)
              == VK_SUCCESS,
          "createBuffer clas addresses");

    float*   v = reinterpret_cast<float*>(clasVertices.mapping);
    uint8_t* i = clasIndices.mapping;
    for(uint32_t c = 0; c < kClusters; c++)
    {
      const float quad[12] = {0, 0, float(c), 1, 0, float(c), 1, 1, float(c), 0, 1, float(c)};
      memcpy(v + c * 12, quad, sizeof(quad));
      const uint8_t idx[6] = {0, 1, 2, 0, 2, 3};
      memcpy(i + c * 6, idx, sizeof(idx));
    }
    auto* args = reinterpret_cast<VkClusterAccelerationStructureBuildTriangleClusterInfoNV*>(clasArgs.mapping);
    for(uint32_t c = 0; c < kClusters; c++)
    {
      args[c]                                                 = {};
      args[c].clusterID                                       = c;
      args[c].clusterFlags                                    = 0;
      args[c].triangleCount                                   = 2;
      args[c].vertexCount                                     = 4;
      args[c].indexType                                       = VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV;
      args[c].baseGeometryIndexAndGeometryFlags.geometryIndex = 0;
      args[c].baseGeometryIndexAndGeometryFlags.geometryFlags = VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV;
      args[c].indexBufferStride  = 1;
      args[c].vertexBufferStride = 12;
      args[c].indexBuffer        = clasIndices.address + c * 6;
      args[c].vertexBuffer       = clasVertices.address + c * 12 * sizeof(float);
    }

    VkClusterAccelerationStructureTriangleClusterInputNV triangleInput{
        VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV};
    triangleInput.vertexFormat                  = VK_FORMAT_R32G32B32_SFLOAT;
    triangleInput.maxGeometryIndexValue         = 0;
    triangleInput.maxClusterUniqueGeometryCount = 1;
    triangleInput.maxClusterTriangleCount       = 2;
    triangleInput.maxClusterVertexCount         = 4;
    triangleInput.maxTotalTriangleCount         = 2 * kClusters;
    triangleInput.maxTotalVertexCount           = 4 * kClusters;
    VkClusterAccelerationStructureInputInfoNV inputs{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV};
    inputs.maxAccelerationStructureCount = kClusters;
    inputs.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    inputs.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV;
    inputs.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV;
    inputs.opInput.pTriangleClusters     = &triangleInput;
    VkClusterAccelerationStructureInputInfoNV sizesInputs = inputs;
    sizesInputs.opMode                                    = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_COMPUTE_SIZES_NV;

    VkAccelerationStructureBuildSizesInfoKHR buildSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    VkAccelerationStructureBuildSizesInfoKHR querySizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetClusterAccelerationStructureBuildSizesNV(device, &inputs, &buildSizes);
    vkGetClusterAccelerationStructureBuildSizesNV(device, &sizesInputs, &querySizes);
    const VkDeviceSize scratch = std::max({buildSizes.buildScratchSize, querySizes.buildScratchSize, VkDeviceSize(4096)});
    check(alloc.createBuffer(clasScratch, scratch, kAccelUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE) == VK_SUCCESS,
          "createBuffer clas scratch");
    check(alloc.createBuffer(clasImplicit, std::max(buildSizes.accelerationStructureSize, VkDeviceSize(4096)),
                             kAccelUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE)
              == VK_SUCCESS,
          "createBuffer clas implicit data");
    check(alloc.createBuffer(clasSizes, kClusters * sizeof(uint32_t), VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
                             VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kReadbackFlags)
              == VK_SUCCESS,
          "createBuffer clas sizes (mapped)");

    // Argument count in a host-visible buffer, as the application provides it.
    check(alloc.createBuffer(clasCount, sizeof(uint32_t), kInputUsage, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kUploadFlags) == VK_SUCCESS,
          "createBuffer clas count");
    *reinterpret_cast<uint32_t*>(clasCount.mapping) = kClusters;
    alloc.autoFlushBuffer(clasCount);
    alloc.autoFlushBuffer(clasVertices);
    alloc.autoFlushBuffer(clasIndices);
    alloc.autoFlushBuffer(clasArgs);
    VkClusterAccelerationStructureCommandsInfoNV batch{VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV};
    batch.input           = sizesInputs;
    batch.dstImplicitData = clasImplicit.address;
    batch.scratchData     = clasScratch.address;
    batch.dstSizesArray   = {clasSizes.address, sizeof(uint32_t), clasSizes.bufferSize};
    batch.srcInfosArray = {clasArgs.address, sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV), clasArgs.bufferSize};
    batch.srcInfosCount = clasCount.address;
    {
      ScopeCommandBuffer cmd(device, queue);
      vkCmdBuildClusterAccelerationStructureIndirectNV(cmd, &batch);
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT);
    }
    alloc.autoInvalidateBuffer(clasSizes);
    const uint32_t* sizes    = reinterpret_cast<const uint32_t*>(clasSizes.mapping);
    bool            allSized = true;
    VkDeviceSize    total    = 0;
    const uint64_t  align    = std::max<uint64_t>(clusterProps.clusterByteAlignment, 1);
    for(uint32_t c = 0; c < kClusters; c++)
    {
      printf("  CLAS %u size %u\n", c, sizes[c]);
      allSized = allSized && sizes[c] != 0;
      total += (uint64_t(sizes[c]) + align - 1) & ~(align - 1);
    }
    check(allSized, "CLAS COMPUTE_SIZES wrote a size for every cluster");

    if(allSized)
    {
      check(alloc.createBuffer(clasStorage, total, kAccelUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE) == VK_SUCCESS,
            "createBuffer clas storage");
      check(alloc.createBuffer(clasDeviceAddresses, kClusters * sizeof(uint64_t), kAccelUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE)
                == VK_SUCCESS,
            "createBuffer clas device addresses");
      uint64_t* addresses = reinterpret_cast<uint64_t*>(clasAddresses.mapping);
      uint64_t  offset    = 0;
      for(uint32_t c = 0; c < kClusters; c++)
      {
        addresses[c] = clasStorage.address + offset;
        offset += (uint64_t(sizes[c]) + align - 1) & ~(align - 1);
      }
      alloc.autoFlushBuffer(clasAddresses);
      VkClusterAccelerationStructureCommandsInfoNV buildBatch = batch;
      buildBatch.input                                        = inputs;
      buildBatch.dstSizesArray                                = {};
      buildBatch.dstAddressesArray = {clasDeviceAddresses.address, sizeof(uint64_t), clasDeviceAddresses.bufferSize};
      {
        ScopeCommandBuffer cmd(device, queue);
        cmdCopyBuffer(cmd, clasAddresses, clasDeviceAddresses, kClusters * sizeof(uint64_t));
        memoryBarrier(cmd);
        vkCmdBuildClusterAccelerationStructureIndirectNV(cmd, &buildBatch);
      }
      // A device loss in the build already ends the test with a non-zero exit
      // code through NVVK_CHECK in the scope's submit.
      check(vkDeviceWaitIdle(device) == VK_SUCCESS, "CLAS explicit build");
    }

    alloc.destroyBuffer(clasVertices);
    alloc.destroyBuffer(clasIndices);
    alloc.destroyBuffer(clasArgs);
    alloc.destroyBuffer(clasCount);
    alloc.destroyBuffer(clasSizes);
    alloc.destroyBuffer(clasAddresses);
    alloc.destroyBuffer(clasDeviceAddresses);
    alloc.destroyBuffer(clasScratch);
    alloc.destroyBuffer(clasImplicit);
    alloc.destroyBuffer(clasStorage);
  }

  // ---- Ray tracing: BLAS + TLAS + vkCmdTraceRaysKHR ----------------------------------
  // One triangle at z = 1 covering the unit square; 4x4 rays from z = 0 along
  // +z must all hit it with t = 1 (the smoke closest hit adds tMin to gl_HitTEXT).
  if(rtPipelineFeatures.rayTracingPipeline)
  {
    const std::filesystem::path shaderDir = VKFOREST_TEST_SHADER_DIR;
    shaderc::SpvCompilationResult rgen = compiler.compileFile(shaderDir / "compat_smoke.rgen.glsl", shaderc_glsl_raygen_shader);
    shaderc::SpvCompilationResult rmiss = compiler.compileFile(shaderDir / "compat_smoke.rmiss.glsl", shaderc_glsl_miss_shader);
    shaderc::SpvCompilationResult rchit =
        compiler.compileFile(shaderDir / "compat_smoke.rchit.glsl", shaderc_glsl_closesthit_shader);
    const bool shadersOk = compileValid(rgen) && compileValid(rmiss) && compileValid(rchit);
    check(shadersOk, "compileFile compat_smoke rgen / rmiss / rchit");

    VkPipeline         rtPipeline = VK_NULL_HANDLE;
    nvvk::SBTGenerator sbt;
    nvvk::Buffer       sbtBuffer;
    sbt.init(device, rtProps);
    if(shadersOk)
    {
      enum Stage
      {
        eRaygen,
        eMiss,
        eClosestHit,
        eStageCount
      };
      std::array<VkShaderModuleCreateInfo, eStageCount>             modules{};
      std::array<VkPipelineShaderStageCreateInfo, eStageCount>      stages{};
      std::array<VkRayTracingShaderGroupCreateInfoKHR, eStageCount> groups{};
      modules[eRaygen]     = nvvkglsl::GlslCompiler::makeShaderModuleCreateInfo(rgen);
      modules[eMiss]       = nvvkglsl::GlslCompiler::makeShaderModuleCreateInfo(rmiss);
      modules[eClosestHit] = nvvkglsl::GlslCompiler::makeShaderModuleCreateInfo(rchit);
      const VkShaderStageFlagBits stageBits[eStageCount] = {VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR,
                                                            VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR};
      for(uint32_t s = 0; s < eStageCount; s++)
      {
        stages[s] = {
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &modules[s], 0, stageBits[s], VK_NULL_HANDLE, "main"};
        groups[s] = {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
                     nullptr,
                     s == eClosestHit ? VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR : VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
                     s == eClosestHit ? VK_SHADER_UNUSED_KHR : s,
                     s == eClosestHit ? s : VK_SHADER_UNUSED_KHR,
                     VK_SHADER_UNUSED_KHR,
                     VK_SHADER_UNUSED_KHR};
      }

      // Heap-only pipeline with the application's cluster and OMM flags.
      VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV clusterInfo{
          VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV, nullptr, VK_TRUE};
      VkPipelineCreateFlags2CreateInfo flags2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
                                              hasClusters ? &clusterInfo : nullptr};
      flags2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT
                     | (hasOmm ? VK_PIPELINE_CREATE_2_RAY_TRACING_OPACITY_MICROMAP_BIT_EXT : VkPipelineCreateFlags2(0));
      VkRayTracingPipelineCreateInfoKHR pipelineInfo{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, &flags2};
      pipelineInfo.stageCount                   = eStageCount;
      pipelineInfo.pStages                      = stages.data();
      pipelineInfo.groupCount                   = eStageCount;
      pipelineInfo.pGroups                      = groups.data();
      pipelineInfo.maxPipelineRayRecursionDepth = 1;
      pipelineInfo.layout                       = VK_NULL_HANDLE;
      check(vkCreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &rtPipeline) == VK_SUCCESS,
            "vkCreateRayTracingPipelinesKHR smoke");
      if(rtPipeline)
      {
        const size_t sbtSize = sbt.calculateSBTBufferSize(rtPipeline, pipelineInfo);
        check(alloc.createBuffer(sbtBuffer, sbtSize, VK_BUFFER_USAGE_2_SHADER_BINDING_TABLE_BIT_KHR,
                                 VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, kReadbackFlags, sbt.getBufferAlignment())
                      == VK_SUCCESS
                  && sbt.populateSBTBuffer(sbtBuffer.address, sbtSize, sbtBuffer.mapping) == VK_SUCCESS,
              "SBTGenerator::populateSBTBuffer smoke");
        alloc.autoFlushBuffer(sbtBuffer);
      }
    }

    if(rtPipeline && sbtBuffer.buffer)
    {
      // Geometry and instances in host-visible memory (the builds take
      // device addresses).
      constexpr VkBufferUsageFlags2KHR kBuildInput = VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
      nvvk::Buffer vertexBuffer, indexBuffer, instanceBuffer, rtOut, rtReadback, blasScratch, tlasScratch;
      check(alloc.createBuffer(vertexBuffer, 3 * 3 * sizeof(float), kBuildInput, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kUploadFlags) == VK_SUCCESS,
            "createBuffer rt vertices");
      check(alloc.createBuffer(indexBuffer, 3 * sizeof(uint32_t), kBuildInput, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kUploadFlags) == VK_SUCCESS,
            "createBuffer rt indices");
      // Sparse instance array like the forest TLAS: one live instance deep
      // inside a large array of inactive (null BLAS) entries.
      constexpr uint32_t kInstanceCount = 1u << 20;
      constexpr uint32_t kLiveInstance  = 100000;
      check(alloc.createBuffer(instanceBuffer, VkDeviceSize(kInstanceCount) * sizeof(VkAccelerationStructureInstanceKHR),
                               kBuildInput, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kUploadFlags)
                == VK_SUCCESS,
            "createBuffer rt instance");
      const float    vertices[9] = {-1.0f, -1.0f, 1.0f, 4.0f, -1.0f, 1.0f, -1.0f, 4.0f, 1.0f};
      const uint32_t indices[3]  = {0, 1, 2};
      memcpy(vertexBuffer.mapping, vertices, sizeof(vertices));
      memcpy(indexBuffer.mapping, indices, sizeof(indices));
      alloc.autoFlushBuffer(vertexBuffer);
      alloc.autoFlushBuffer(indexBuffer);

      nvvk::AccelerationStructureBuildData blasData;
      blasData.asType = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
      {
        nvvk::AccelerationStructureGeometryInfo geometry{};
        geometry.geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geometry.geometry.flags        = VK_GEOMETRY_OPAQUE_BIT_KHR;
        geometry.geometry.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        geometry.geometry.geometry.triangles.vertexFormat             = VK_FORMAT_R32G32B32_SFLOAT;
        geometry.geometry.geometry.triangles.vertexData.deviceAddress = vertexBuffer.address;
        geometry.geometry.geometry.triangles.vertexStride             = 3 * sizeof(float);
        geometry.geometry.geometry.triangles.maxVertex                = 2;
        geometry.geometry.geometry.triangles.indexType                = VK_INDEX_TYPE_UINT32;
        geometry.geometry.geometry.triangles.indexData.deviceAddress  = indexBuffer.address;
        geometry.rangeInfo.primitiveCount                             = 1;
        blasData.addGeometry(geometry);
      }
      blasData.finalizeGeometry(device, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
      nvvk::AccelerationStructure blas, tlas;
      check(alloc.createAcceleration(blas, blasData.makeCreateInfo()) == VK_SUCCESS, "createAcceleration BLAS");
      check(alloc.createBuffer(blasScratch, blasData.sizeInfo.buildScratchSize, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
                               VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, {}, accelProps.minAccelerationStructureScratchOffsetAlignment)
                == VK_SUCCESS,
            "createBuffer BLAS scratch");

      VkAccelerationStructureInstanceKHR instance{};
      instance.transform.matrix[0][0] = instance.transform.matrix[1][1] = instance.transform.matrix[2][2] = 1.0f;
      instance.instanceCustomIndex                                                                        = 7;
      instance.mask                                                                                       = 0xFF;
      instance.instanceShaderBindingTableRecordOffset                                                     = 0;
      instance.flags                          = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
      instance.accelerationStructureReference = blas.address;
      memset(instanceBuffer.mapping, 0, size_t(instanceBuffer.bufferSize));
      memcpy(instanceBuffer.mapping + size_t(kLiveInstance) * sizeof(instance), &instance, sizeof(instance));
      alloc.autoFlushBuffer(instanceBuffer);

      nvvk::AccelerationStructureBuildData tlasData;
      tlasData.asType = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
      tlasData.addGeometry(tlasData.makeInstanceGeometry(kInstanceCount, instanceBuffer.address));
      tlasData.finalizeGeometry(device, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
      check(alloc.createAcceleration(tlas, tlasData.makeCreateInfo()) == VK_SUCCESS, "createAcceleration TLAS");
      check(alloc.createBuffer(tlasScratch, tlasData.sizeInfo.buildScratchSize, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
                               VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, {}, accelProps.minAccelerationStructureScratchOffsetAlignment)
                == VK_SUCCESS,
            "createBuffer TLAS scratch");

      constexpr uint32_t     kRtWidth = 4, kRtHeight = 4;
      constexpr VkDeviceSize kRtBytes = kRtWidth * kRtHeight * 16;
      check(alloc.createBuffer(rtOut, kRtBytes, kDeviceUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE) == VK_SUCCESS,
            "createBuffer rt output");
      check(alloc.createBuffer(rtReadback, kRtBytes, 0, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, kReadbackFlags) == VK_SUCCESS,
            "createBuffer rt readback");

      nvvk::Image       rtImage;
      VkImageCreateInfo imgInfo = DEFAULT_VkImageCreateInfo;
      imgInfo.format            = VK_FORMAT_R32G32B32A32_SFLOAT;
      imgInfo.extent            = {kRtWidth, kRtHeight, 1};
      imgInfo.usage             = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      check(alloc.createImage(rtImage, imgInfo) == VK_SUCCESS, "createImage rt image");
      const uint32_t rtImageSlot = heap.acquireImageSlot();
      heap.writeStorageImage(rtImageSlot, rtImage.image, rtImage.format, VK_IMAGE_LAYOUT_GENERAL);

      // Mirrors SmokeRtPushData in tests/shaders/compat_smoke_payload.h.
      struct SmokeRtPushData
      {
        uint64_t tlas;
        uint64_t outAddress;
        uint32_t width;
        uint32_t imageSlot;
      };

      {
        ScopeCommandBuffer cmd(device, queue);
        blasData.cmdBuildAccelerationStructure(cmd, blas.accel, blasScratch.address);
        nvvk::accelerationStructureBarrier(cmd, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                                           VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        tlasData.cmdBuildAccelerationStructure(cmd, tlas.accel, tlasScratch.address);
        nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                               VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR);
        nvvk::cmdImageMemoryBarrier(cmd, rtImage, {.newLayout = VK_IMAGE_LAYOUT_GENERAL});

        heap.cmdBindHeaps(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtPipeline);
        SmokeRtPushData push{tlas.address, rtOut.address, kRtWidth, rtImageSlot};
        cmdPushData(cmd, &push, sizeof(push));
        const nvvk::SBTGenerator::Regions regions = sbt.getSBTRegions();
        vkCmdTraceRaysKHR(cmd, &regions.raygen, &regions.miss, &regions.hit, &regions.callable, kRtWidth, kRtHeight, 1);
        memoryBarrier(cmd);
        cmdCopyBuffer(cmd, rtOut, rtReadback, kRtBytes);
        nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                               VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT);
      }

      alloc.autoInvalidateBuffer(rtReadback);
      const float* result   = reinterpret_cast<const float*>(rtReadback.mapping);
      uint32_t     hitCount = 0;
      for(uint32_t p = 0; p < kRtWidth * kRtHeight; p++)
      {
        const float hitT = result[p * 4 + 3];
        if(std::fabs(hitT - 1.001f) < 1e-3f)
          hitCount++;
      }
      if(hitCount != kRtWidth * kRtHeight)
      {
        printf("vkCmdTraceRaysKHR: %u/%u rays hit; ray 0 = (%g %g %g | t=%g)\n", hitCount, kRtWidth * kRtHeight,
               result[0], result[1], result[2], result[3]);
      }
      check(hitCount == kRtWidth * kRtHeight, "vkCmdTraceRaysKHR hits the BLAS through the TLAS");

      heap.releaseImageSlot(rtImageSlot);
      // Released slots are recycled before a fresh one is handed out.
      const uint32_t recycled = heap.acquireImageSlot();
      check(recycled == rtImageSlot, "image slot recycled after release");
      heap.releaseImageSlot(recycled);
      alloc.destroyImage(rtImage);
      alloc.destroyBuffer(vertexBuffer);
      alloc.destroyBuffer(indexBuffer);
      alloc.destroyBuffer(instanceBuffer);
      alloc.destroyBuffer(rtOut);
      alloc.destroyBuffer(rtReadback);
      alloc.destroyBuffer(blasScratch);
      alloc.destroyBuffer(tlasScratch);
      alloc.destroyAcceleration(blas);
      alloc.destroyAcceleration(tlas);
    }
    alloc.destroyBuffer(sbtBuffer);
    sbt.deinit();
    vkDestroyPipeline(device, rtPipeline, nullptr);
  }

  // ---- Teardown -------------------------------------------------------------------
  vkDestroyPipeline(device, testPipeline, nullptr);
  gpuTimer.deinit();
  profilerManager.destroyTimeline(timeline);
  uploader.deinit();
  alloc.destroyBuffer(deviceBuffer);
  alloc.destroyBuffer(readbackBuffer);
  alloc.destroyBuffer(stagedBuffer);
  alloc.destroyBuffer(stagedReadback);
  alloc.destroyBuffer(shaderOut);
  alloc.destroyBuffer(shaderReadback);
  alloc.destroyBuffer(uploadBuffer);
  alloc.destroyBuffer(imageReadback);
  alloc.destroyImage(srcImage);
  alloc.destroyImage(dstImage);
  heap.releaseSamplerSlot(samplerA);
  heap.deinit();
  vkDeviceWaitIdle(device);
  {
    VmaTotalStatistics stats{};
    vmaCalculateStatistics(alloc, &stats);
    check(stats.total.statistics.allocationCount == 0 && stats.total.statistics.allocationBytes == 0,
          "allocator allocation counters back to zero");
  }
  alloc.deinit();
  ctx.deinit();

  check(g_loggedErrors == 0, "no errors logged (validation layers and backend)");
  printf("%d failure(s)\n", g_failures);
  return g_failures;
}
