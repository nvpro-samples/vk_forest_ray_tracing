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

#pragma once

// Shared "everything every subsystem needs" struct + a few helpers that
// don't have a better home:
//   - vkFormatBytesPerPixel : bytes per pixel of the uncompressed formats the
//                       renderer allocates (memory accounting, image readback).
//   - MemoryTracker   : per-resource VRAM accounting for the UI panel,
//                       grouped by category (PTLAS, Instance, LOD0, LOD1+, OMM).
//   - nvvk::ScopeCommandBuffer : RAII single-time command buffer used
//                       across the renderer setup paths (application code,
//                       despite the nvvk namespace).
//   - orderUploadBatch : submit hook ordering an uploader's batches on the
//                       graphics queue.
//   - Resources       : non-owning pointer bag passed into every init/deinit
//                       (allocator, uploader, sampler pool, GLSL compiler,
//                       scene-level managers, pipeline cache, memory tracker).
//   - BufferRanges    : sub-allocator helper for packing several aligned
//                       sub-ranges into a single nvvk::Buffer.

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <glm/glm.hpp>

#include "nvvk/resource_allocator.hpp"
#include "imgui.h"

#include "../loading_screen.hpp"  // main-thread Vulkan handoff during staged loading
#include "nvvk/barriers.hpp"
#include "nvvk/commands.hpp"
#include "nvvk/descriptors.hpp"
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/alignment.hpp"
#include "nvvk/shaders.hpp"
#include "nvvk/async_uploader.hpp"
#include "nvvk/sampler_pool.hpp"
#include "nvutils/spirv.hpp"
#include "nvvkglsl/glsl.hpp"

// Nsight Aftermath integration switch.  When defined, main.cpp starts the
// crash tracker and adds its device extension, Renderer::initShaderCompiler
// registers every compiled SPIR-V binary with it, and dumpSpirvForAftermath()
// writes each binary next to the executable as <shader>.<hash>.spv so Nsight
// can map the shader hashes in a crash dump back to source.  The tracker
// itself needs the Aftermath SDK (AFTERMATH_AVAILABLE, set by nvpro_core2
// when the SDK is found); without it the switch only produces the dumps.
// Off by default so release builds do not litter the executable directory.
// #define USE_NSIGHT_AFTERMATH 1

// Debug dump of a compiled shader for Nsight Aftermath (see above).  No-op
// unless USE_NSIGHT_AFTERMATH is defined.
inline void dumpSpirvForAftermath(const std::filesystem::path& sourceFile, const uint32_t* spirvData, size_t spirvSize)
{
#if defined(USE_NSIGHT_AFTERMATH)
  nvutils::dumpSpirvWithHashedName(sourceFile, spirvData, spirvSize);
#else
  (void)sourceFile;
  (void)spirvData;
  (void)spirvSize;
#endif
}

// FOREST_DUMP_PIPELINES: directory receiving the statistics and internal
// representations (SASS) of every pipeline, plus the RT SPIR-V and stack sizes
// (docs/REFERENCE.md). nullptr when unset or empty.
inline const char* pipelineDumpDir()
{
  const char* dir = std::getenv("FOREST_DUMP_PIPELINES");
  return dir != nullptr && dir[0] != '\0' ? dir : nullptr;
}

// Bytes per pixel of the uncompressed color formats the renderer allocates or
// reads back (g-buffer attachments, sky env map, froxel volumes, readImageToHost).
// Returns 0 for any other format so callers can reject it explicitly.
inline uint32_t vkFormatBytesPerPixel(VkFormat format)
{
  switch(format)
  {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8_SINT:
      return 1;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16_SFLOAT:
      return 2;
    case VK_FORMAT_R8G8B8_UNORM:
    case VK_FORMAT_R8G8B8_SNORM:
    case VK_FORMAT_R8G8B8_UINT:
    case VK_FORMAT_R8G8B8_SINT:
      return 3;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32_SFLOAT:
      return 4;
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32_SFLOAT:
      return 8;
    case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      return 16;
    default:
      return 0;
  }
}

// Tracks every named GPU/host allocation the demo makes so the UI panel can
// show a sortable table and per-category totals. The category tags are the
// primary point of this class: they let us answer "how much VRAM is the
// PTLAS/instance pool/per-LOD geometry/OMM data costing right now?" which is
// the dominant memory question for forest-scale RT.
struct MemoryTracker
{
  enum ResourceType
  {
    eDeviceBuffer,
    eDeviceImage,
    eHostBuffer
  };

  enum ResourceCategory
  {
    eCategoryNone = 0,
    eCategoryPtlasData,
    eCategoryInstanceData,
    eCategoryLod0,
    eCategoryLod1AndAbove,
    eCategoryOmm,
    eResourceCategoryCount
  };

  struct Resource
  {
    ResourceType     type{eDeviceBuffer};
    VkDeviceSize     size{0ull};
    ResourceCategory resourceCategory{eCategoryNone};
  };

  std::map<std::string, Resource> resources;

  // Sum of every resource that is tagged with a non-eCategoryNone category.
  // Drives the headline "total RT memory" UI line.
  size_t rayTracingAccumulatedSize                     = 0ull;
  size_t resourceCategorySizes[eResourceCategoryCount] = {};

  bool sortBySize = true;

  inline void reset()
  {
    resources.clear();
    rayTracingAccumulatedSize = 0ull;
    for(int32_t i = 0; i < eResourceCategoryCount; i++)
      resourceCategorySizes[i] = 0ull;
  }

  inline void addResource(std::string name, Resource r)
  {
    if(name == "")
      return;
    auto [it, inserted] = resources.try_emplace(std::move(name), r);
    if(!inserted)
    {
      assert(it->second.type == r.type);
      it->second.size += r.size;
    }
    const ResourceCategory cat = it->second.resourceCategory;
    if(cat != eCategoryNone)
    {
      rayTracingAccumulatedSize += r.size;
      resourceCategorySizes[cat] += r.size;
    }
  }

  inline void removeResource(std::string name, size_t freed = ~(0ull))
  {
    auto existing = resources.find(name);
    if(existing == resources.end())
      return;
    size_t subtract = std::min(existing->second.size, freed);
    if(existing->second.resourceCategory != eCategoryNone)
    {
      rayTracingAccumulatedSize -= subtract;
      resourceCategorySizes[existing->second.resourceCategory] -= subtract;
    }
    if(existing->second.size > freed)
    {
      existing->second.size -= freed;
    }
    else
    {
      resources.erase(existing);
    }
  }

  struct ResourceWithName
  {
    Resource    r;
    std::string n;
  };
  // Comparator for sorting resources by size in descending order
  static inline bool compareBySize(const ResourceWithName& a, const ResourceWithName& b) { return a.r.size > b.r.size; }

  inline void onUIRender()
  {
    size_t deviceTotal = 0;
    size_t hostTotal   = 0;

    if(ImGui::CollapsingHeader("Memory tracker"))
    {
      ImGui::Text("Ray-tracing data total: %d MB", static_cast<int32_t>(rayTracingAccumulatedSize / (1024ull * 1024ull)));
      ImGui::Text("Per category: PTLAS %d MB | Instance %d MB | LOD 0 %d MB | LOD 1+ %d MB | OMM %d MB",
                  static_cast<int32_t>(resourceCategorySizes[eCategoryPtlasData] / (1024ull * 1024ull)),
                  static_cast<int32_t>(resourceCategorySizes[eCategoryInstanceData] / (1024ull * 1024ull)),
                  static_cast<int32_t>(resourceCategorySizes[eCategoryLod0] / (1024ull * 1024ull)),
                  static_cast<int32_t>(resourceCategorySizes[eCategoryLod1AndAbove] / (1024ull * 1024ull)),
                  static_cast<int32_t>(resourceCategorySizes[eCategoryOmm] / (1024ull * 1024ull)));
      ImGui::SameLine();
      ImGui::TextDisabled("(?)");
      if(ImGui::IsItemHovered())
      {
        ImGui::SetTooltip("Table columns: P = PTLAS data, I = instance data, 0 = LOD 0, 1+ = LOD 1+, O = OMM");
      }

      if(ImGui::Button("Export CSV"))
      {
        std::ofstream out("memory.csv");
        if(!out.is_open())
        {
          LOGE("Cannot write memory.csv in the working directory\n");
        }
        else
        {
          for(auto& r : resources)
            out << "\"" << r.first << "\"," << r.second.size << std::endl;
        }
      }

      ImGui::Checkbox("Sort by size", &sortBySize);

      if(ImGui::BeginTable("MemoryTable", 8, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg))
      {
        ImGui::TableSetupColumn("Resource\nname", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Size (MB)", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("P", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("I", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("0", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("1+", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("O", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableHeadersRow();

        std::vector<ResourceWithName> resourcesTable;
        resourcesTable.reserve(resources.size());
        for(const auto& pair : resources)
        {
          resourcesTable.push_back({pair.second, pair.first});
        }
        if(sortBySize)
        {
          std::sort(resourcesTable.begin(), resourcesTable.end(), compareBySize);
        }
        for(auto& r : resourcesTable)
        {
          std::string type;
          switch(r.r.type)
          {
            case eDeviceBuffer:
              type = "(D) Buffer";
              deviceTotal += r.r.size;
              break;
            case eDeviceImage:
              type = "(D) Image";
              deviceTotal += r.r.size;
              break;
            case eHostBuffer:
              type = "(H) Buffer";
              hostTotal += r.r.size;
              break;
          }

          if(r.r.size > 0)
          {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(r.n.c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::TextUnformatted(type.c_str());
            ImGui::TableSetColumnIndex(2);
            if(r.r.size >= 1024ull * 1024ull)
            {
              ImGui::Text("%d MB", static_cast<int32_t>(r.r.size / (1024ull * 1024ull)));
            }
            else
            {
              ImGui::Text("< 1 MB");
            }
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%s", (r.r.resourceCategory == eCategoryPtlasData) ? "X" : "");
            ImGui::TableSetColumnIndex(4);
            ImGui::Text("%s", (r.r.resourceCategory == eCategoryInstanceData) ? "X" : "");
            ImGui::TableSetColumnIndex(5);
            ImGui::Text("%s", (r.r.resourceCategory == eCategoryLod0) ? "X" : "");
            ImGui::TableSetColumnIndex(6);
            ImGui::Text("%s", (r.r.resourceCategory == eCategoryLod1AndAbove) ? "X" : "");
            ImGui::TableSetColumnIndex(7);
            ImGui::Text("%s", (r.r.resourceCategory == eCategoryOmm) ? "X" : "");
          }
        }

        ImGui::EndTable();
      }

      ImGui::Separator();
      ImGui::Text("Device total: %d MB", static_cast<int32_t>(deviceTotal / (1024ull * 1024ull)));
      ImGui::Text("Host total: %d MB", static_cast<int32_t>(hostTotal / (1024ull * 1024ull)));
    }
  }

  template <typename T>
  size_t getVectorSize(const T& v)
  {
    return v.size() * sizeof(v[0]);
  }
};

namespace nvvk {
class ScopeCommandBuffer
{
public:
  ScopeCommandBuffer(VkDevice device, const nvvk::QueueInfo& queueInfo)
      : device(device)
  {
    queue   = queueInfo.queue;
    cmdPool = nvvk::createTransientCommandPool(device, queueInfo.familyIndex);
    NVVK_CHECK(nvvk::beginSingleTimeCommands(cmdBuff, device, cmdPool));
  }

  ~ScopeCommandBuffer()
  {
    assert(cmdBuff != VK_NULL_HANDLE);
    // A destructor must not throw; the dispatch rethrows what the main thread hit.
    try
    {
      LoadingScreen::instance().dispatchToMainThreadAndWait(
          [this] { NVVK_CHECK(nvvk::endSingleTimeCommands(cmdBuff, device, cmdPool, queue)); });
    }
    catch(const std::exception& e)
    {
      LOGE("Submitting a one-time command buffer failed: %s\n", e.what());
    }
    catch(...)
    {
      LOGE("Submitting a one-time command buffer failed with a non-standard exception\n");
    }
    vkDestroyCommandPool(device, cmdPool, nullptr);
    cmdBuff = VK_NULL_HANDLE;
  }

  operator VkCommandBuffer() const { return cmdBuff; };

  VkDevice        device{};
  VkCommandBuffer cmdBuff{};
  VkCommandPool   cmdPool{};
  VkQueue         queue{};
};
}  // namespace nvvk

// nvvk::AsyncUploader::InitInfo::onSubmitCallback for an uploader on the graphics
// queue. Separate submissions to one queue are not ordered, so each batch's copies
// wait for the work submitted before them and are visible to the work submitted after.
void* orderUploadBatch(VkCommandBuffer cmd, uint32_t submitCount, nvvk::SemaphoreState& semaphoreState, bool begin, void* payload);

// Makes cluster-operation results (COMPUTE_SIZES output in host-mapped buffers)
// available to host reads once the submission has completed.
inline void cmdClusterSizesToHostBarrier(VkCommandBuffer cmd)
{
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_2_HOST_BIT,
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_ACCESS_2_HOST_READ_BIT);
}

// Forward declarations for scene-level managers. Resources holds non-owning
// pointers to them: ownership lives in the top-level Renderer, but every
// subsystem that receives a Resources& can reach the managers without a
// dedicated parameter on each call. The Renderer must clear these pointers
// in deinit() before the manager objects are destroyed, otherwise dangling
// pointers will outlive the owning instances.
struct SceneVk;
class ForestVk;
class TerrainVk;
class LightsVk;
class WindVk;
class AircraftVk;
class ScatteredObjectsVk;
class NoiseTexture;
class ResourceHeapManager;

struct Resources
{
  nvvk::ResourceAllocator* allocator{};
  nvvk::AsyncUploader*     uploader{};  // on the graphics queue, flushed by flushUploads()
  nvvk::SamplerPool*       samplerPool{};
  nvvkglsl::GlslCompiler*  glslCompiler{};

  VkPhysicalDevice physicalDevice{VK_NULL_HANDLE};
  VkDevice         device{};
  nvvk::QueueInfo  queue{};
  VkPipelineCache  pipelineCache{VK_NULL_HANDLE};

  MemoryTracker memoryTracker;

  // Headless runs set this: a shader that fails to compile or to become a
  // pipeline logs the diagnostics and exits the process with code 3 instead
  // of leaving a pass on its previous pipeline.
  bool shaderFailureIsFatal{false};
  // Logs `message` and ends the process with exit code 3 (shaderFailureIsFatal).
  [[noreturn]] void exitOnFatalShaderFailure(const std::string& message) const;

  // Scene-level manager views (non-owning; wired by the Renderer at init
  // time, cleared again in Renderer::deinit() before owners are destroyed).
  SceneVk*            sceneVk{nullptr};
  ForestVk*           forestVk{nullptr};
  TerrainVk*          terrainVk{nullptr};
  LightsVk*           lightsVk{nullptr};
  WindVk*             windVk{nullptr};
  AircraftVk*         aircraftVk{nullptr};
  ScatteredObjectsVk* scatteredVk{nullptr};
  NoiseTexture*       noiseTexture{nullptr};

  // Descriptor-heap (VK_EXT_descriptor_heap) view, wired by Renderer at
  // init.  Every heap-aware subsystem reaches the heap through this pointer.
  // It is set once Renderer::runInitStage(kAlloc) has initialized the heap,
  // so anything earlier sees nullptr.
  ResourceHeapManager* resourceHeap{nullptr};

  // Pipeline-cache I/O (defined in resources.cpp):
  //   - initPipelineCache: load the cache file under `cacheDir` if present and
  //     create the VkPipelineCache (seeded if data was loaded).
  //   - savePipelineCache: write the current cache contents back to disk;
  //     called from deinitPipelineCache and safe to call multiple times.
  //   - deinitPipelineCache: save + destroy.
  void initPipelineCache(const std::filesystem::path& cacheDir);
  void savePipelineCache();
  void deinitPipelineCache();

  // Creates a heap-only compute pipeline (VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT,
  // no pipeline layout) around the "main" entry point of `spirv`.  The push-data
  // layout is inferred from the shader's push_constant block.  Returns
  // VK_NULL_HANDLE (and logs) on failure, or exits when shaderFailureIsFatal
  // is set.
  VkPipeline createHeapComputePipeline(const shaderc::SpvCompilationResult& spirv) const;

  // Compiles the compute shader at `shaderPath` and, on success, replaces
  // `pipeline` with a heap-only pipeline built from it, idling the device
  // before the previous one is destroyed. On a compile or creation failure the
  // previous pipeline stays in place and false is returned, so a hot reload
  // never leaves a pass without a pipeline. `options` overrides the shared
  // compile options; `outCompiled` receives the SPIR-V result for callers that
  // keep it around.
  bool rebuildHeapComputePipeline(VkPipeline&                    pipeline,
                                  const std::filesystem::path&   shaderPath,
                                  shaderc::CompileOptions*       options     = nullptr,
                                  shaderc::SpvCompilationResult* outCompiled = nullptr);

  // Copy of the shared compile options plus the G-buffer format macros:
  // OUTPUT_IMAGE_TYPE, and OUTPUT_IMAGE_RGBA32F for DLSS-off accumulation.
  // Per-compile copies keep them out of later compiles (shaderc cannot undefine).
  shaderc::CompileOptions outputImageCompileOptions(bool dlssOffAccumulation) const;

  // Compiles one shader; logs the diagnostics, and exits on failure when
  // shaderFailureIsFatal is set.
  shaderc::SpvCompilationResult compileShader(const std::filesystem::path& filePath,
                                              shaderc_shader_kind          shaderKind,
                                              shaderc::CompileOptions*     options = nullptr)
  {
    shaderc::SpvCompilationResult compiled = glslCompiler->compileFile(filePath, shaderKind, options);
    if(compiled.GetCompilationStatus() == shaderc_compilation_status_success)
    {
      std::filesystem::path spirvFilePath = filePath;
      spirvFilePath.replace_extension(".glsl.spv");

      dumpSpirvForAftermath(spirvFilePath, glslCompiler->getSpirvData(compiled).data(), glslCompiler->getSpirvSize(compiled));
      return compiled;
    }
    else
    {
      std::string errorMessage = compiled.GetErrorMessage();
      if(!errorMessage.empty())
        nvutils::Logger::getInstance().log(nvutils::Logger::LogLevel::eWARNING, "%s", errorMessage.c_str());
      if(shaderFailureIsFatal)
        exitOnFatalShaderFailure("Shader " + nvutils::utf8FromPath(filePath) + " failed to compile");
      return compiled;
    }
  }

  // Returns true only if every shader either compiled successfully or holds a
  // null result object (i.e. wasn't built this pass). A single hard failure
  // poisons the whole batch; the caller should treat that as "do not bind any
  // of these pipelines this frame".
  static bool verifyShaders(size_t numShaders, shaderc::SpvCompilationResult* shaders)
  {
    for(size_t i = 0; i < numShaders; i++)
    {
      if(shaders[i].GetCompilationStatus() != shaderc_compilation_status_null_result_object
         && shaders[i].GetCompilationStatus() != shaderc_compilation_status_success)
        return false;
    }

    return true;
  }
  template <typename T>
  static bool verifyShaders(T& container)
  {
    return verifyShaders(sizeof(T) / sizeof(shaderc::SpvCompilationResult), (shaderc::SpvCompilationResult*)&container);
  }

  void destroyPipelines(size_t numPipelines, VkPipeline* pipelines)
  {
    for(size_t i = 0; i < numPipelines; i++)
    {
      vkDestroyPipeline(device, pipelines[i], nullptr);
      pipelines[i] = nullptr;
    }
  }
  template <typename T>
  void destroyPipelines(T& container)
  {
    destroyPipelines(sizeof(T) / sizeof(VkPipeline), (VkPipeline*)&container);
  }

  // Submits the uploads appended so far on the graphics queue, from the render
  // thread (LoadingScreen::dispatchToMainThreadAndWait): every command buffer
  // submitted afterwards, the one being recorded included, reads the uploaded data.
  void flushUploads() const;
  // flushUploads, then blocks until the copies completed.
  void finishUploads() const;

  // Uploads `data` over the whole of `buffer`, blocking until the copy has completed.
  void simpleUploadBuffer(const nvvk::Buffer& buffer, const void* data)
  {
    NVVK_CHECK(uploader->appendBuffer(buffer, 0, buffer.bufferSize, data));
    finishUploads();
    uploader->releaseCompletedAllocations();
  }

  // Copies mip 0 of `image` into host memory as tightly packed pixels on a
  // blocking one-shot command buffer; the image returns to the layout its
  // descriptor records. Empty (and logged) for a format this helper does not size.
  std::vector<uint8_t> readImageToHost(const nvvk::Image& image);
  // Copies the whole of `buffer` into host memory on a blocking one-shot command
  // buffer. Empty for a null or zero-size buffer, or when the readback cannot be allocated.
  std::vector<uint8_t> readBufferToHost(const nvvk::Buffer& buffer);

private:
  std::filesystem::path m_pipelineCachePath;
};

// Sub-range packer for a single nvvk::Buffer: append() returns aligned
// offsets and grows tempOffset, which is the buffer size once every range
// has been appended.
struct BufferRanges
{
  VkDeviceSize tempOffset = 0;

  VkDeviceSize append(VkDeviceSize size, VkDeviceSize alignment)
  {
    tempOffset = nvutils::align_up(tempOffset, alignment);

    VkDeviceSize offset = tempOffset;
    tempOffset += size;

    return offset;
  }

  VkDeviceSize getSize(VkDeviceSize alignment = 4) { return nvutils::align_up(tempOffset, alignment); }
};
