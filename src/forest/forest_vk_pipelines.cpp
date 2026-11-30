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

// ForestVk pipeline management -- compile, link, and tear down the compute
// pipelines that drive ForestVk::writeInstances (one per PipelineType stage:
// cleanup partitions, update groups, register plants,
// propagate zone occupancy, allocate / finalize partitions, cleanup items,
// allocate near plants, write instances) plus the OMM bake pipeline.
//
// State for this TU:
//   - All forest compute pipelines and the OMM bake pipeline are created with
//     VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT and consume push data.
//   - Per-dispatch state is pushed by vkCmdPushDataEXT: ShaderIO blocks at
//     the dispatch sites in forest_vk_write_instances.cpp, the
//     ommlod_GpuOmmBakeConstants in forest_vk_accel.cpp (OMM bake).
//   - Texture access (terrain heightmap + scene-wide textures) goes
//     through the global descriptor heap; ShaderIO carries heap slot
//     indices and the shader synthesizes samplers at the point of use.
//   - The forest kernels trace nothing; the OMM bake TLAS travels in
//     ommlod_GpuOmmBakeConstants::tlasAddress, the stamp bake's in
//     ShaderIO::tlasAddress.
//
//   * getShaderFileName(PipelineType)  : enum -> .comp.glsl filename
//                                        (TU-local).
//   * ForestVk::recompilePipelines     : compiles every forest shader and
//                                        creates the heap-only VkPipelines.
//   * ForestVk::initPipelines          : first-time pipeline creation
//                                        (forest compute + ommlod bake
//                                        context).
//   * ForestVk::deinitPipelines        : symmetric teardown.

#include "nvslang/slang.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/spirv.hpp"
#include "nvutils/timers.hpp"

#include "forest_vk.hpp"

static std::string getShaderFileName(ForestVk::PipelineType type)
{
  switch(type)
  {
    case ForestVk::e1CleanupPartitions:
      return "forest_1_cleanup_partitions.comp.glsl";
    case ForestVk::e2UpdateGroups:
      return "forest_2_update_groups.comp.glsl";
    case ForestVk::e3RegisterPlants:
      return "forest_3_register_plants.comp.glsl";
    case ForestVk::e3Z1PropagateZoneOccupancy:
      return "forest_3_z1_propagate_zone_occupancy.comp.glsl";
    case ForestVk::e3Z2AllocatePartitions:
      return "forest_3_z2_allocate_partitions.comp.glsl";
    case ForestVk::e3Z3FinalizePartitions:
      return "forest_3_z3_finalize_partitions.comp.glsl";
    case ForestVk::e4CleanupItems:
      return "forest_4_cleanup_items.comp.glsl";
    case ForestVk::e5AllocateNearPlants:
      return "forest_5_allocate_plants.comp.glsl";
    case ForestVk::e6WriteInstances:
      return "forest_6_write_instances.comp.glsl";
    default:
      LOGE("Unknown pipeline type %d\n", int32_t(type));
      return "";
  }
}

bool ForestVk::recompilePipelines(Resources& res)
{
  nvutils::ScopedTimer timer("Compiling forest pipelines");

  // The forest shaders and the host must agree on the compile-time switches
  // that shape the PTLAS record streams: forest_6_write_instances keys its
  // UPDATE_INSTANCE branch off FOREST_PTLAS_UPDATE_PATH (accel_partitioned.hpp).
  // A copy of the shared options keeps the macro local to these compiles.
  shaderc::CompileOptions options(res.glslCompiler->options());
  options.AddMacroDefinition("FOREST_PTLAS_UPDATE_PATH", FOREST_PTLAS_UPDATE_PATH ? "1" : "0");

  // Every stage is compiled and created before any is replaced: a failure
  // keeps the previous set whole, so the passes never mix shader versions.
  std::array<shaderc::SpvCompilationResult, ePipelineCount> modules;
  for(uint32_t i = 0; i < ePipelineCount; i++)
  {
    PipelineType type           = PipelineType(i);
    std::string  shaderFileName = "shaders/forest/" + getShaderFileName(type);
    modules[type]               = res.glslCompiler->compileFile(shaderFileName, shaderc_glsl_compute_shader, &options);

    if(!res.glslCompiler->isValid(modules[type]))
    {
      LOGW("%s\n", modules[type].GetErrorMessage().c_str());
      if(res.shaderFailureIsFatal)
        res.exitOnFatalShaderFailure("Shader " + shaderFileName + " failed to compile");
      return false;
    }

    dumpSpirvForAftermath("spvdump/" + getShaderFileName(type) + ".spv", res.glslCompiler->getSpirvData(modules[type]).data(),
                          res.glslCompiler->getSpirvSize(modules[type]));
  }

  // Every forest pipeline is heap-only: Resources::createHeapComputePipeline
  // sets VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT with the null layout the
  // descriptor-heap spec requires, and the push payload layout is inferred from
  // each shader's SPIR-V push_constant block (forest_shaderio::ShaderIO).
  std::array<VkPipeline, ePipelineCount> pipelines{};
  for(uint32_t i = 0; i < ePipelineCount; i++)
  {
    pipelines[i] = res.createHeapComputePipeline(modules[i]);
    if(pipelines[i] == VK_NULL_HANDLE)
    {
      for(VkPipeline pipeline : pipelines)
        vkDestroyPipeline(res.device, pipeline, nullptr);
      return false;
    }
  }

  // The previous set may still be executing.
  if(m_pipelines[0] != VK_NULL_HANDLE)
    vkDeviceWaitIdle(res.device);
  for(uint32_t i = 0; i < ePipelineCount; i++)
    vkDestroyPipeline(res.device, m_pipelines[i], nullptr);
  m_pipelines = pipelines;
  return true;
}

bool ForestVk::initPipelines(Resources& res)
{
  // Forest pipelines are created in recompilePipelines(); the OMM bake
  // pipeline below is heap-only too and receives its bake TLAS as
  // ommlod_GpuOmmBakeConstants::tlasAddress.

  if(!recompilePipelines(res))
  {
    return false;
  }

  // Build the dedicated pipeline that ommlod_vk_recordBake dispatches: the library ships its bake kernel
  // as Slang source so the consumer compiles it against its own shader toolchain.  Both srcDir AND incDir
  // must be on the search path --- the Slang module #includes from libs/ommlod/include and breaks if the
  // header dir is missing.
  {
    nvslang::SlangCompiler       slangCompiler;
    static constexpr char        kOmmBakeProfile[]      = "spirv_1_6";
    static constexpr const char* kOmmBakeCapabilities[] = {
        "spvGroupNonUniformBallot",
        "spvGroupNonUniform",
        "spvRayQueryKHR",
    };
    if(!slangCompiler.setProfile(kOmmBakeProfile))
    {
      LOGE("Failed to set Slang profile for ommlod_omm_bake.slang: %s\n", kOmmBakeProfile);
      return false;
    }
    slangCompiler.defaultTarget();
    slangCompiler.defaultOptions();
    for(const char* capabilityName : kOmmBakeCapabilities)
    {
      if(!slangCompiler.addCapability(capabilityName))
      {
        LOGE("Failed to add Slang capability for ommlod_omm_bake.slang: %s\n", capabilityName);
        return false;
      }
    }

    // Two supported layouts, tried in order:
    //   * packaged   -- <exe>/libs/ommlod/{shaders,include}, what package.py emits
    //   * source tree -- <exe>/../../libs/ommlod/{shaders,include}
    const std::filesystem::path exepath = nvutils::getExecutablePath().parent_path();
    const std::filesystem::path roots[] = {exepath, exepath / std::filesystem::path(TARGET_EXE_TO_SOURCE_DIRECTORY)};

    std::filesystem::path srcDir;
    std::filesystem::path incDir;
    for(const std::filesystem::path& root : roots)
    {
      std::filesystem::path candidate = root / "libs/ommlod/shaders";
      std::error_code       ec;
      if(std::filesystem::exists(candidate / "ommlod_omm_bake.slang", ec))
      {
        srcDir = candidate;
        incDir = root / "libs/ommlod/include";
        break;
      }
    }

    if(srcDir.empty())
    {
      LOGE(
          "ommlod_omm_bake.slang not found. Searched under:\n"
          "  %s\n"
          "  %s\n"
          "A packaged build needs libs/ommlod/shaders and libs/ommlod/include next to the "
          "executable (package.py copies them).\n",
          (roots[0] / "libs/ommlod/shaders").string().c_str(), (roots[1] / "libs/ommlod/shaders").string().c_str());
      return false;
    }

    slangCompiler.addSearchPaths({srcDir, incDir});

    if(!slangCompiler.compileFile(srcDir / "ommlod_omm_bake.slang"))
    {
      LOGE("Failed to compile ommlod_omm_bake.slang:\n%s", slangCompiler.getLastDiagnosticMessage().c_str());
      if(res.shaderFailureIsFatal)
        res.exitOnFatalShaderFailure("Shader ommlod_omm_bake.slang failed to compile");
      return false;
    }

    VkShaderModuleCreateInfo moduleCI = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleCI.codeSize                 = slangCompiler.getSpirvSize();
    moduleCI.pCode                    = slangCompiler.getSpirv();
    VkShaderModule shaderModule       = VK_NULL_HANDLE;
    NVVK_CHECK(vkCreateShaderModule(res.device, &moduleCI, nullptr, &shaderModule));

    // The OMM bake pipeline is heap-only. The bake TLAS address rides in
    // ommlod_GpuOmmBakeConstants::tlasAddress inside the Slang shader.
    // The pipeline carries VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT,
    // uses VK_NULL_HANDLE layout, and constants travel through
    // vkCmdPushDataEXT inside ommlod_vk_recordBake.
    VkPipelineCreateFlags2CreateInfo flags2{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT,
    };

    VkComputePipelineCreateInfo pipelineCI = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipelineCI.pNext                       = &flags2;
    pipelineCI.layout                      = VK_NULL_HANDLE;
    pipelineCI.stage.sType                 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineCI.stage.stage                 = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineCI.stage.module                = shaderModule;
    pipelineCI.stage.pName                 = "main";
    NVVK_CHECK(vkCreateComputePipelines(res.device, VK_NULL_HANDLE, 1, &pipelineCI, nullptr, &m_ommBakePipeline));

    vkDestroyShaderModule(res.device, shaderModule, nullptr);
  }

  // Heap-only mode: pass VK_NULL_HANDLE as the layout; ommlod_vk_recordBake
  // detects this and routes through vkCmdPushDataEXT instead of
  // vkCmdPushConstants (the bake TLAS travels via constants.tlasAddress).
  m_ommBakeCtx = ommlod_vk_createBakeContext(m_ommBakePipeline, VK_NULL_HANDLE);
  if(m_ommBakeCtx == nullptr)
  {
    LOGE("Failed to create the ommlod Vulkan bake context\n");
    return false;
  }

  return true;
}

void ForestVk::deinitPipelines(Resources& res)
{
  if(m_ommBakeCtx)
  {
    ommlod_vk_destroyBakeContext(m_ommBakeCtx);
    m_ommBakeCtx = nullptr;
  }
  if(m_ommBakePipeline)
  {
    vkDestroyPipeline(res.device, m_ommBakePipeline, nullptr);
    m_ommBakePipeline = VK_NULL_HANDLE;
  }

  for(size_t i = 0; i < ePipelineCount; i++)
  {
    vkDestroyPipeline(res.device, m_pipelines[i], nullptr);
    m_pipelines[i] = VK_NULL_HANDLE;
  }
}
