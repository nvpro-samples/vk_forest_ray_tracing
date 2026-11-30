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

// RayTracingPipeline implementation.
//
// Per Kind we compile five shaders and pack them into one SBT (see the
// header for the per-group layout). The shader filename derivation lives in
// getShaderFile() so it stays close to the StageIndices enum:
//
//   raytrace_minimal       (eMinimal)
//   raytrace_aux           (eAuxBuffers)
//   raytrace_beauty_gi     (eBeautyGlobalIllumination)
//
// Each is compiled in five flavors: rgen, rmiss, rchit (forest), rchit_terrain,
// rchit_lights. The hit group index baked into PTLAS instance descriptors
// must match the order in StageIndices (forest=0, terrain=1, lights=2). The
// minimal pass only reports barycentrics, so its three hit groups share one
// closest-hit source file.
//
// The pipelines trace against cluster-AS-backed BLASes, so every create info
// chains a VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV with
// allowClusterAccelerationStructure set (see recompile()).

#include "ray_tracing_pipeline.hpp"
#include "terrain_vk.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <shaderc/shaderc.hpp>
#if VKFOREST_RT_SHADER_INLINING
#include <spirv-tools/optimizer.hpp>
#endif

#include "nvvk/debug_util.hpp"
#include "nvvk/check_error.hpp"
#include "nvvk/pipeline.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/spirv.hpp"
#include "nvutils/timers.hpp"
#include "nvvkglsl/glsl.hpp"

#include "resources.hpp"

// Max recursion depth for the RT pipelines. Every trace is issued from a raygen
// (hit and miss shaders do not trace), so 1 suffices and is the limit every
// ray-tracing device supports.
static constexpr uint32_t kRtMaxRecursionDepth = 1;

// RT stages compile at shaderc level zero (full spirv-opt -O is slow to run and
// measured slower on the GPU). Merging early returns and inlining every call
// lets the driver build the raygen without the warp-collective mask tracking it
// emits around inlined functions that return early: about 40% fewer instructions.
// Builds whose compiler cannot link the SDK's SPIRV-Tools-opt skip it (CMakeLists.txt).
#if VKFOREST_RT_SHADER_INLINING
static bool inlineRtShader(std::vector<uint32_t>& spirv)
{
  spvtools::Optimizer optimizer(SPV_ENV_VULKAN_1_4);
  optimizer.SetMessageConsumer([](spv_message_level_t level, const char*, const spv_position_t&, const char* message) {
    if(level <= SPV_MSG_ERROR)
      LOGW("spirv-opt: %s\n", message);
  });
  optimizer.RegisterPass(spvtools::CreateMergeReturnPass()).RegisterPass(spvtools::CreateInlineExhaustivePass());
  spvtools::OptimizerOptions options;
  options.set_run_validator(false);  // The shaders use scalar block layout, which the default validator rejects.
  std::vector<uint32_t>     optimized;
  nvutils::PerformanceTimer timer;
  if(!optimizer.Run(spirv.data(), spirv.size(), &optimized, options))
    return false;
  LOGI("RT shader inlining: %zu -> %zu words in %.0f ms\n", spirv.size(), optimized.size(), timer.getMilliseconds());
  spirv = std::move(optimized);
  return true;
}
#endif

static std::string getShaderFile(RayTracingPipeline::Kind kind, RayTracingPipeline::StageIndices index)
{
  std::string filename = "shaders/renderer/";
  switch(kind)
  {
    case RayTracingPipeline::eMinimal:
      filename += "raytrace_minimal";
      break;
    case RayTracingPipeline::eAuxBuffers:
      filename += "raytrace_aux";
      break;
    case RayTracingPipeline::eBeautyGlobalIllumination:
      filename += "raytrace_beauty_gi";
      break;
    default:
      break;
  }

  const bool sharedMinimalHit = kind == RayTracingPipeline::eMinimal;

  switch(index)
  {
    case RayTracingPipeline::eRaygen:
      filename += ".rgen.glsl";
      break;
    case RayTracingPipeline::eMiss:
      filename += ".rmiss.glsl";
      break;
    case RayTracingPipeline::eClosestHit:
      filename += ".rchit.glsl";
      break;
    case RayTracingPipeline::eClosestHitTerrain:
      filename += sharedMinimalHit ? ".rchit.glsl" : "_terrain.rchit.glsl";
      break;
    case RayTracingPipeline::eClosestHitLights:
      filename += sharedMinimalHit ? ".rchit.glsl" : "_lights.rchit.glsl";
      break;
    default:
      break;
  }
  return filename;
}

static inline shaderc_shader_kind getShaderKind(RayTracingPipeline::StageIndices kind)
{
  switch(kind)
  {
    case RayTracingPipeline::eRaygen:
      return shaderc_glsl_raygen_shader;
    case RayTracingPipeline::eMiss:
      return shaderc_glsl_miss_shader;
    case RayTracingPipeline::eClosestHit:
    case RayTracingPipeline::eClosestHitTerrain:
    case RayTracingPipeline::eClosestHitLights:
      return shaderc_glsl_closesthit_shader;
    default:
      return shaderc_glsl_infer_from_source;
  }
}

static inline VkShaderStageFlagBits getShaderStageFlag(RayTracingPipeline::StageIndices kind)
{
  switch(kind)
  {
    case RayTracingPipeline::eRaygen:
      return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    case RayTracingPipeline::eMiss:
      return VK_SHADER_STAGE_MISS_BIT_KHR;
    case RayTracingPipeline::eClosestHit:
    case RayTracingPipeline::eClosestHitTerrain:
    case RayTracingPipeline::eClosestHitLights:
      return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
    default:
      return VkShaderStageFlagBits(0);
  }
}

static inline VkRayTracingShaderGroupTypeKHR getShaderGroupType(RayTracingPipeline::StageIndices kind)
{
  switch(kind)
  {
    case RayTracingPipeline::eRaygen:
    case RayTracingPipeline::eMiss:
      return VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    case RayTracingPipeline::eClosestHit:
    case RayTracingPipeline::eClosestHitTerrain:
    case RayTracingPipeline::eClosestHitLights:
      return VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
    default:
      return VkRayTracingShaderGroupTypeKHR(0);
  }
}

static inline void setShader(VkRayTracingShaderGroupCreateInfoKHR& info, RayTracingPipeline::StageIndices stage)
{
  static const VkRayTracingShaderGroupCreateInfoKHR defaultGroup{.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
                                                                 .generalShader      = VK_SHADER_UNUSED_KHR,
                                                                 .closestHitShader   = VK_SHADER_UNUSED_KHR,
                                                                 .anyHitShader       = VK_SHADER_UNUSED_KHR,
                                                                 .intersectionShader = VK_SHADER_UNUSED_KHR};

  info      = defaultGroup;
  info.type = getShaderGroupType(stage);

  switch(stage)
  {
    case RayTracingPipeline::eRaygen:
    case RayTracingPipeline::eMiss:
      info.generalShader = stage;
      break;

    case RayTracingPipeline::eClosestHit:
    case RayTracingPipeline::eClosestHitTerrain:
    case RayTracingPipeline::eClosestHitLights:
      info.closestHitShader = stage;
      break;
    default:
      break;
  }
}


void RayTracingPipeline::initSbtGenerators(VkDevice device, const VkPhysicalDeviceRayTracingPipelinePropertiesKHR& rtProps)
{
  for(uint32_t i = 0; i < eKindCount; i++)
  {
    sbt[i].init(device, rtProps);
  }
}


bool RayTracingPipeline::recompile(Kind kind, Resources& res, bool dlssOffAccumulation)
{
  res.glslCompiler->defaultOptions();
  // raytrace_common.h's HEAP_RT_GBUFFER_RW picks the heap image array from the
  // output-image macros; they must match the G-buffer format, or imageStore()
  // hits the wrong format-qualified heap array and faults on the GPU.
  shaderc::CompileOptions options = res.outputImageCompileOptions(dlssOffAccumulation);
  // Terrain hit shaders must reconstruct displaced positions with the same
  // quantized-box convention the tessellation shaders were built with.
  options.AddMacroDefinition("TESS_QUANTIZED_BOX", kTerrainQuantizedBox ? "1" : "0");

  VkPipeline result = VK_NULL_HANDLE;

  // Directory of the FOREST_DUMP_PIPELINES diagnostic dump, nullptr when off.
  const char* dumpDir = pipelineDumpDir();

  std::array<VkPipelineShaderStageCreateInfo, eShaderGroupCount>      stages{};
  std::array<VkRayTracingShaderGroupCreateInfoKHR, eShaderGroupCount> shaderGroups{};
  std::array<VkShaderModuleCreateInfo, eShaderGroupCount>             shaderModuleCreateInfos{};
  std::array<std::vector<uint32_t>, eShaderGroupCount>                spirvCode{};

  for(uint32_t i = 0; i < shaderGroups.size(); i++)
  {
    const StageIndices stage = StageIndices(i);

    // compileShader logs the compiler diagnostics and registers the binary
    // with Nsight Aftermath when that switch is on.
    const shaderc::SpvCompilationResult compiled = res.compileShader(getShaderFile(kind, stage), getShaderKind(stage), &options);
    if(!res.glslCompiler->isValid(compiled))
    {
      return false;
    }
    const VkShaderModuleCreateInfo compiledInfo = res.glslCompiler->makeShaderModuleCreateInfo(compiled);
    std::vector<uint32_t>&         spirv        = spirvCode[stage];
    spirv.assign(compiledInfo.pCode, compiledInfo.pCode + compiledInfo.codeSize / sizeof(uint32_t));
#if VKFOREST_RT_SHADER_INLINING
    if(!inlineRtShader(spirv))
      LOGW("RT shader %s: inlining failed, using the shaderc output\n", getShaderFile(kind, stage).c_str());
#endif
    shaderModuleCreateInfos[stage]          = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shaderModuleCreateInfos[stage].codeSize = spirv.size() * sizeof(uint32_t);
    shaderModuleCreateInfos[stage].pCode    = spirv.data();
    if(dumpDir)
    {
      const std::string name = std::string(dumpDir) + "/rt" + std::to_string(int(kind)) + "_stage" + std::to_string(i) + ".spv";
      if(FILE* f = fopen(name.c_str(), "wb"))
      {
        fwrite(spirv.data(), sizeof(uint32_t), spirv.size(), f);
        fclose(f);
      }
    }

    stages[stage].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[stage].pNext = &shaderModuleCreateInfos[stage];
    stages[stage].pName = "main";
    stages[stage].stage = getShaderStageFlag(stage);
    setShader(shaderGroups[stage], stage);
  }

  // Heap-only RT pipeline.  The
  // VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT bit lives in
  // VkPipelineCreateFlagBits2 (64-bit) and is delivered through
  // VkPipelineCreateFlags2CreateInfo on the pNext chain.  Layout is
  // VK_NULL_HANDLE; bindings ride through the heap + push data
  // populated by Renderer::traceRays.
  //
  // Rebuilt on every recompile() so the pNext chain never points at a
  // struct left over from a previous invocation.
  VkPipelineCreateFlags2CreateInfo flags2Info{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
      .pNext = nullptr,
      .flags = VkPipelineCreateFlagBits2(VK_PIPELINE_CREATE_2_RAY_TRACING_OPACITY_MICROMAP_BIT_EXT)
               | VkPipelineCreateFlagBits2(VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT),
  };

  const VkRayTracingPipelineCreateInfoKHR rayPipelineInfo = {
      .sType                        = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .pNext                        = &flags2Info,
      .flags                        = 0,
      .stageCount                   = static_cast<uint32_t>(stages.size()),
      .pStages                      = stages.data(),
      .groupCount                   = static_cast<uint32_t>(shaderGroups.size()),
      .pGroups                      = shaderGroups.data(),
      .maxPipelineRayRecursionDepth = kRtMaxRecursionDepth,
      .layout                       = VK_NULL_HANDLE,
  };

  // The pipeline traces against cluster-AS-backed BLASes (plant clusters and
  // terrain), which VK_NV_cluster_acceleration_structure requires to be
  // declared at pipeline creation.
  VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV clusterInfo{
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV,
      .pNext = nullptr,
      .allowClusterAccelerationStructure = VK_TRUE,
  };
  flags2Info.pNext = &clusterInfo;

  if(dumpDir)
  {
    flags2Info.flags |= VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    // One pipeline library per stage, so each stage's statistics and SASS are dumped on their own.
    for(uint32_t i = 0; i < eShaderGroupCount; i++)
    {
      VkRayTracingPipelineInterfaceCreateInfoKHR iface{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR};
      iface.maxPipelineRayPayloadSize           = 256;
      iface.maxPipelineRayHitAttributeSize      = 8;
      VkPipelineCreateFlags2CreateInfo libFlags = flags2Info;
      libFlags.flags |= VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR;
      VkRayTracingPipelineCreateInfoKHR libInfo = rayPipelineInfo;
      libInfo.pNext                             = &libFlags;
      libInfo.stageCount                        = 1;
      libInfo.pStages                           = &stages[i];
      VkRayTracingShaderGroupCreateInfoKHR g    = shaderGroups[i];
      if(g.generalShader != VK_SHADER_UNUSED_KHR)
        g.generalShader = 0;
      if(g.closestHitShader != VK_SHADER_UNUSED_KHR)
        g.closestHitShader = 0;
      libInfo.groupCount        = 1;
      libInfo.pGroups           = &g;
      libInfo.pLibraryInterface = &iface;
      VkPipeline lib            = VK_NULL_HANDLE;
      VkResult   r = vkCreateRayTracingPipelinesKHR(res.device, {}, VK_NULL_HANDLE, 1, &libInfo, nullptr, &lib);
      if(r != VK_SUCCESS)
      {
        LOGW("Pipeline dump: RT library kind %d stage %u failed (VkResult %d)\n", int(kind), i, int(r));
      }
      else
      {
        const std::string base = std::string(dumpDir) + "/lib" + std::to_string(int(kind)) + "_" + std::to_string(i);
        nvvk::dumpPipelineStats(res.device, lib, base + "_stats.txt");
        nvvk::dumpPipelineInternals(res.device, lib, base);
        vkDestroyPipeline(res.device, lib, nullptr);
      }
    }
  }

  const VkResult createResult =
      vkCreateRayTracingPipelinesKHR(res.device, {}, res.pipelineCache, 1, &rayPipelineInfo, nullptr, &result);

  if(createResult == VK_SUCCESS && result != VK_NULL_HANDLE)
  {
    // The new pipeline is valid; only now retire the previous pipeline and its
    // SBT. Wait for in-flight frames to stop referencing them first — recompile
    // is a developer hot-reload, so a one-off device idle is acceptable. On
    // failure (below) the old pipeline + SBT are left intact and the renderer
    // keeps using the last good pipeline.
    vkDeviceWaitIdle(res.device);
    // FOREST_DUMP_RT_STACK writes the stack sizes alone, without the capture flags and per-stage libraries.
    const char* stackDir = dumpDir ? dumpDir : std::getenv("FOREST_DUMP_RT_STACK");
    if(stackDir != nullptr && stackDir[0] != '\0')
    {
      const std::string base = std::string(stackDir) + "/rt" + std::to_string(int(kind));
      if(dumpDir)
      {
        nvvk::dumpPipelineStats(res.device, result, base + "_stats.txt");
        nvvk::dumpPipelineInternals(res.device, result, base);
      }
      if(FILE* f = fopen((base + "_stack.txt").c_str(), "w"))
      {
        for(uint32_t g = 0; g < eShaderGroupCount; g++)
        {
          VkDeviceSize gen = vkGetRayTracingShaderGroupStackSizeKHR(res.device, result, g, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
          VkDeviceSize chit = vkGetRayTracingShaderGroupStackSizeKHR(res.device, result, g, VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR);
          fprintf(f, "group %u general %llu closesthit %llu\n", g, (unsigned long long)gen, (unsigned long long)chit);
        }
        fclose(f);
      }
    }

    vkDestroyPipeline(res.device, pipelines[kind], nullptr);
    pipelines[kind] = result;
    NVVK_DBG_NAME(pipelines[kind]);

    sbt[kind].reset();
    res.memoryTracker.removeResource("Shader binding tables", sbtBuffers[kind].bufferSize);
    res.allocator->destroyBuffer(sbtBuffers[kind]);

    // Creating the SBT
    const size_t bufferSize = sbt[kind].calculateSBTBufferSize(pipelines[kind], rayPipelineInfo);

    VkResult sbtResult = res.allocator->createBuffer(
        sbtBuffers[kind], bufferSize, VK_BUFFER_USAGE_2_SHADER_BINDING_TABLE_BIT_KHR, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, sbt[kind].getBufferAlignment());
    if(sbtResult == VK_SUCCESS)
    {
      memset(sbtBuffers[kind].mapping, 0, bufferSize);
      sbtResult = sbt[kind].populateSBTBuffer(sbtBuffers[kind].address, bufferSize, sbtBuffers[kind].mapping);
      if(sbtResult == VK_SUCCESS)
        sbtResult = res.allocator->flushBuffer(sbtBuffers[kind]);
    }
    if(sbtResult != VK_SUCCESS)
    {
      // No SBT for the new pipeline: leave no pipeline behind for the render
      // loop to bind.
      LOGE("Shader binding table creation failed (VkResult %d)\n", int32_t(sbtResult));
      res.allocator->destroyBuffer(sbtBuffers[kind]);
      sbt[kind].reset();
      vkDestroyPipeline(res.device, pipelines[kind], nullptr);
      pipelines[kind] = VK_NULL_HANDLE;
      if(res.shaderFailureIsFatal)
        res.exitOnFatalShaderFailure("A ray-tracing shader binding table could not be built");
      invalidShaderNotified = false;
      return false;
    }
    NVVK_DBG_NAME(sbtBuffers[kind].buffer);
    res.memoryTracker.addResource("Shader binding tables", {MemoryTracker::eDeviceBuffer, sbtBuffers[kind].bufferSize});

    return true;
  }

  // Pipeline creation failed (driver bailed even though every shader
  // module compiled). Clear the "already-logged" flag so the next
  // render-loop early-out re-logs it for the user.
  if(res.shaderFailureIsFatal)
    res.exitOnFatalShaderFailure("Ray tracing pipeline for " + getShaderFile(kind, eRaygen) + " could not be created");
  invalidShaderNotified = false;
  return false;
}


bool RayTracingPipeline::recompileAll(Resources& res, bool dlssOffAccumulation)
{
  nvutils::ScopedTimer st("Compiling raytracing pipelines");
  bool                 allOk = true;
  for(uint32_t i = 0; i < eKindCount; i++)
  {
    if(!recompile(Kind(i), res, dlssOffAccumulation))
    {
      allOk = false;
    }
  }
  // A clean rebuild clears the "shaders are broken" notice raised by an earlier failure.
  if(allOk)
    invalidShaderNotified = false;
  return allOk;
}


void RayTracingPipeline::deinit(Resources& res)
{
  for(uint32_t i = 0; i < eKindCount; i++)
  {
    vkDestroyPipeline(res.device, pipelines[i], nullptr);
    pipelines[i] = VK_NULL_HANDLE;
    sbt[i].deinit();
  }

  for(auto& buf : sbtBuffers)
  {
    res.allocator->destroyBuffer(buf);
  }
}
