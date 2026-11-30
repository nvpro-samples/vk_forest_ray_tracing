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

#include "light_vk.hpp"
#include "accel_buildinfo.hpp"  // buildTriangleBlas.
#include "nvutils/primitives.hpp"
#include "resource_heap_manager.hpp"  // Heap-only light pipelines.
#include "terrain_vk.hpp"             // For TerrainVk::getHeightMapHeapSlot.
#include "nvvk/acceleration_structures.hpp"
#include "nvvk/check_error.hpp"
#include "shaders/scene/light_shaderio.h"  // light_shaderio::LightsPush.

#include <filesystem>
#include <iterator>

// Allocates the shader I/O UBO, builds the shared sphere BLAS through
// `initSphereGeometry`, and compiles the two compute pipelines used
// every frame in `writeInstances`.  The light data itself lives in
// `SceneVk::lightRenderBuffer` / `lightMetadataBuffer`, reached by device
// address; only the update pass writes to it (positions).
void LightsVk::init(Resources& res, const InitInfo& info, SceneVk& scene)
{
  m_info                = info;
  m_baseInstanceIndex   = info.baseInstanceIndex;
  m_uniqueInstanceIndex = info.uniqueInstanceStart;

  initSphereGeometry(res, scene);

  VkDeviceSize shaderIOSize = sizeof(light_shaderio::LightsShaderIO);
  NVVK_CHECK(res.allocator->createBuffer(m_shaderIOBuffer, shaderIOSize,
                                         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
  res.memoryTracker.addResource("Lights ShaderIO", {MemoryTracker::eDeviceBuffer, shaderIOSize});

  if(!initPipelines(res))
  {
    LOGE("LightsVk::initPipelines failed\n");
  }
}

void LightsVk::deinit(Resources& res)
{
  vkDeviceWaitIdle(res.device);

  deinitPipelines(res);

  res.allocator->destroyBuffer(m_shaderIOBuffer);
  res.allocator->destroyBuffer(m_sphereVertexBuffer);
  res.allocator->destroyBuffer(m_sphereIndexBuffer);
  res.allocator->destroyAcceleration(m_sphereBlas);
}

// Builds the shared light-sphere primitive (positions + indices), one
// BLAS, four emissive materials (one per light type), and the
// matching `scene.geometryAddresses` / `scene.instances` entries.  The
// light hit shaders find this geometry via the contiguous material
// range starting at `m_materialIndex`.
void LightsVk::initSphereGeometry(Resources& res, SceneVk& scene)
{
  nvutils::PrimitiveMesh spherePrim = nvutils::createSphereUv(m_info.sphereRadius, 16, 8);

  std::vector<glm::vec3> positions;
  std::vector<uint32_t>  indices;
  positions.reserve(spherePrim.vertices.size());
  for(const auto& v : spherePrim.vertices)
  {
    positions.push_back(v.pos);
  }
  for(const auto& tri : spherePrim.triangles)
  {
    indices.push_back(tri.indices.x);
    indices.push_back(tri.indices.y);
    indices.push_back(tri.indices.z);
  }

  VkDeviceSize vertexSize = positions.size() * sizeof(glm::vec3);
  NVVK_CHECK(res.allocator->createBuffer(m_sphereVertexBuffer, vertexSize,
                                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                             | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
  res.memoryTracker.addResource("Light Sphere Vertices", {MemoryTracker::eDeviceBuffer, vertexSize});

  VkDeviceSize indexSize = indices.size() * sizeof(uint32_t);
  NVVK_CHECK(res.allocator->createBuffer(m_sphereIndexBuffer, indexSize,
                                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                             | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
  res.memoryTracker.addResource("Light Sphere Indices", {MemoryTracker::eDeviceBuffer, indexSize});

  {
    NVVK_CHECK(res.uploader->appendBuffer(m_sphereVertexBuffer, 0, std::span(positions)));
    NVVK_CHECK(res.uploader->appendBuffer(m_sphereIndexBuffer, 0, std::span(indices)));
    res.finishUploads();
  }
  res.uploader->releaseCompletedAllocations();

  // Register the sphere with `SceneVk` so the closest-hit shaders can
  // find it through `geometryAddresses[geometryIndex]`.  The sphere has no
  // texcoord / normal or per-triangle material buffers (null addresses).
  const uint32_t vertexCount   = uint32_t(positions.size());
  const uint32_t triangleCount = uint32_t(indices.size()) / 3;

  scene_shaderio::Geometry addresses = {};
  addresses.triangleCount            = triangleCount;
  addresses.triangles                = m_sphereIndexBuffer.address;
  addresses.vertexCount              = vertexCount;
  addresses.positions                = m_sphereVertexBuffer.address;

  m_geometryIndex = uint32_t(scene.geometryAddresses.size());
  scene.geometryAddresses.push_back(addresses);

  // One material per light type, reached through lightBaseMaterialIndex (the
  // aux views show it). getHitMaterial takes the emission from
  // `LightRenderData`; these factors only serve a hit whose light index is out
  // of range.
  const glm::vec3 lightTypeEmissiveColors[] = {
      {1.0f, 0.6f, 0.2f},  // TERRAIN_LIGHT_TORCH       — warm orange
      {0.3f, 0.5f, 1.0f},  // TERRAIN_LIGHT_MAGIC_STONE — cool blue
      {0.8f, 1.0f, 0.3f},  // TERRAIN_LIGHT_FIREFLY     — yellow-green
      {0.7f, 0.8f, 1.0f},  // TERRAIN_LIGHT_PROJECTILE  — white-blue (spells)
  };
  static_assert(std::size(lightTypeEmissiveColors) == TERRAIN_LIGHT_TYPE_COUNT, "one fallback emissive color per TERRAIN_LIGHT_* type");

  m_materialIndex = uint32_t(scene.materials.size());

  for(uint32_t i = 0; i < TERRAIN_LIGHT_TYPE_COUNT; i++)
  {
    nvvkhl_shaders::GltfShadeMaterial mat = nvvkhl_shaders::defaultGltfMaterial();
    mat.emissiveFactor                    = lightTypeEmissiveColors[i];
    mat.pbrBaseColorFactor                = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
#ifndef USE_SIMPLE_GLTF_MATERIAL
    mat.unlit = 1;
#endif
    scene.materials.push_back(mat);
    scene.materialMetadata.push_back(scene_shaderio::MATERIAL_FLAG_NONE);
    scene.instances.push_back({m_geometryIndex, m_materialIndex + i});
  }

  // Single BLAS, instanced once per light by the write_instances shader.
  m_sphereBlas = buildTriangleBlas(res, m_sphereVertexBuffer.address, vertexCount, m_sphereIndexBuffer.address, triangleCount);
  res.memoryTracker.addResource("Light Sphere BLAS", {MemoryTracker::eDeviceBuffer, m_sphereBlas.buffer.bufferSize});
}

bool LightsVk::initPipelines(Resources& res)
{
  const shaderc::SpvCompilationResult lightUpdate =
      res.compileShader("shaders/scene/lights_update.comp.glsl", shaderc_compute_shader);
  if(lightUpdate.GetCompilationStatus() != shaderc_compilation_status_success)
  {
    LOGE("Failed to compile lights_update.comp.glsl: %s\n", lightUpdate.GetErrorMessage().c_str());
    return false;
  }

  const shaderc::SpvCompilationResult writeInstances =
      res.compileShader("shaders/scene/light_geometry_write_instances.comp.glsl", shaderc_compute_shader);
  if(writeInstances.GetCompilationStatus() != shaderc_compilation_status_success)
  {
    LOGE("Failed to compile light_geometry_write_instances.comp.glsl: %s\n", writeInstances.GetErrorMessage().c_str());
    return false;
  }

  // Both pipelines are heap-only (layout = NULL); the push-data layout is
  // inferred from each shader's SPIR-V push_constant block (declared as
  // light_shaderio::LightsPush in shaders/scene/light_shaderio.h, shared by
  // both compute shaders), so the host pushes 16 bytes per dispatch via
  // vkCmdPushDataEXT.  The terrain heightmap reaches the shader through a
  // heap slot owned by TerrainVk; the LightsShaderIO UBO is reached by address.
  m_pipelines.computeWriteInstances = res.createHeapComputePipeline(writeInstances);
  if(m_pipelines.computeWriteInstances == VK_NULL_HANDLE)
  {
    LOGE("Failed to create write instances pipeline for lights\n");
    return false;
  }
  NVVK_DBG_NAME(m_pipelines.computeWriteInstances);

  m_pipelines.computeLightUpdate = res.createHeapComputePipeline(lightUpdate);
  if(m_pipelines.computeLightUpdate == VK_NULL_HANDLE)
  {
    LOGE("Failed to create light update pipeline for lights\n");
    return false;
  }
  NVVK_DBG_NAME(m_pipelines.computeLightUpdate);

  return true;
}

bool LightsVk::deinitPipelines(Resources& res)
{
  if(m_pipelines.computeWriteInstances)
  {
    vkDestroyPipeline(res.device, m_pipelines.computeWriteInstances, nullptr);
    m_pipelines.computeWriteInstances = VK_NULL_HANDLE;
  }

  if(m_pipelines.computeLightUpdate)
  {
    vkDestroyPipeline(res.device, m_pipelines.computeLightUpdate, nullptr);
    m_pipelines.computeLightUpdate = VK_NULL_HANDLE;
  }

  return true;
}

// Per-frame entry point.  Two compute dispatches: first
// `lights_update.comp.glsl` ticks animated lights in place (firefly
// motion, torch bobbing), then `light_geometry_write_instances.comp.glsl`
// emits one (P)TLAS instance per light.  `maxLightCount` covers both
// the current frame and the previous one, so removed lights also get
// their (now-stale) instances overwritten in this pass.
void LightsVk::writeInstances(VkCommandBuffer cmd, Resources& res, const InstanceUpdateInfo& info)
{
  if(!m_pipelines.computeWriteInstances || !m_pipelines.computeLightUpdate)
    return;

  uint32_t currentLightCount =
      info.lightsEnabled ? std::min<uint32_t>(uint32_t(info.scene->lights.size()), m_info.maxLightCount) : 0;
  uint32_t maxLightCount = std::max(currentLightCount, m_previousLightCount);

  if(maxLightCount == 0)
  {
    m_previousLightCount = currentLightCount;
    return;
  }

  light_shaderio::LightsShaderIO shaderIO{};
  shaderIO.currentTime                  = info.currentTime;  // For GPU animation
  shaderIO.previousTime                 = info.previousTime;
  shaderIO.writeInstances               = info.instanceWrites;
  shaderIO.writeInstancesCounterAddress = info.instanceWriteCountAddress;
  shaderIO.baseInstanceIndex            = m_baseInstanceIndex;
  shaderIO.hitGroupIndex                = m_hitGroupIndex;  // single source of truth (set via setHitGroupIndex)
  shaderIO.uniqueInstanceIndex          = m_uniqueInstanceIndex;
  shaderIO.blasAddress                  = m_sphereBlas.address;
  shaderIO.lights                       = info.scene->lightRenderBuffer.address;
  shaderIO.lightMetadata                = info.scene->lightMetadataBuffer.address;
  shaderIO.lightCount                   = currentLightCount;
  shaderIO.previousLightCount           = m_previousLightCount;
  shaderIO.perInstanceIndexMetadata     = info.scene->sceneData.perInstanceIndexMetadata;
  shaderIO.maxLightCount                = maxLightCount;
  shaderIO.geometryEnabled              = info.geometryEnabled ? 1u : 0u;
  shaderIO.tlasInstanceDescriptors      = info.tlasInstanceDescriptors;
  shaderIO.useRegularTlas               = info.useRegularTlas ? 1u : 0u;

  shaderIO.terrainSize         = glm::vec2(info.terrain->size.x, info.terrain->size.y);
  shaderIO.terrainHeightScale  = info.terrain->maxHeight;
  shaderIO.terrainHeightOffset = 20.0f;  // firefly height above terrain, m, before the shader's per-firefly modulation

  shaderIO.torchBobbingEnabled   = info.torchBobbingEnabled ? 1u : 0u;
  shaderIO.torchBobbingAmplitude = info.torchBobbingAmplitude;
  shaderIO.torchBobbingSpeed     = info.torchBobbingSpeed;

  vkCmdUpdateBuffer(cmd, m_shaderIOBuffer.buffer, 0, sizeof(shaderIO), &shaderIO);

  VkMemoryBarrier memBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  memBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  memBarrier.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &memBarrier, 0,
                       nullptr, 0, nullptr);

  // Both light dispatches are heap-only.  Bind the heaps once; they
  // stay bound across both vkCmdBindPipeline calls below (pipeline
  // barriers don't invalidate heap state; vkCmdBindDescriptorSets does).
  // Any subsequent descriptor-set bind in the same
  // command buffer invalidates the heap automatically per the
  // VK_EXT_descriptor_heap exclusivity rule, so no explicit tear-down
  // is needed.
  assert(res.resourceHeap != nullptr && "LightsVk requires ResourceHeapManager (heap-only pipelines).");
  res.resourceHeap->cmdBindHeaps(cmd);

  // Build the push block once and reuse it for both dispatches; the
  // write_instances pipeline ignores the heightmap slot fields, the
  // update pipeline reads them.  The slot-0 fallback only keeps a missing
  // TerrainVk from indexing the heap with garbage.
  light_shaderio::LightsPush push{};
  push.ioAddress            = m_shaderIOBuffer.address;
  push.heightMapTexSlot     = (res.terrainVk != nullptr) ? res.terrainVk->getHeightMapHeapSlot() : 0u;
  push.heightMapSamplerSlot = (res.terrainVk != nullptr) ? res.terrainVk->getHeightMapSamplerHeapSlot() : 0u;

  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &push, .size = sizeof(push)},
  };

  // Step 1: animation tick.  Writes each light's animated position (firefly
  // wander, torch bobbing) into `lightRenderBuffer`, derived from the anchor
  // in `lightMetadataBuffer` and the current time rather than from the
  // previous position, so no CPU reset is needed between frames.
  if(currentLightCount > 0)
  {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeLightUpdate);
    vkCmdPushDataEXT(cmd, &pushInfo);

    uint32_t lightWorkgroups = (currentLightCount + light_shaderio::LIGHTS_WORKGROUP_SIZE - 1) / light_shaderio::LIGHTS_WORKGROUP_SIZE;
    vkCmdDispatch(cmd, lightWorkgroups, 1, 1);

    VkMemoryBarrier lightBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    lightBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    lightBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &lightBarrier, 0, nullptr, 0, nullptr);
  }

  // Step 2: write (P)TLAS instances.  Dispatched over `maxLightCount`
  // (this frame ∪ previous frame, non-zero after the early return above) so
  // removed lights also clear their stale entries — without that the BLAS
  // instance for a despawned spell would linger for one frame.
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeWriteInstances);
  vkCmdPushDataEXT(cmd, &pushInfo);

  uint32_t workgroups = (maxLightCount + light_shaderio::LIGHTS_WORKGROUP_SIZE - 1) / light_shaderio::LIGHTS_WORKGROUP_SIZE;
  vkCmdDispatch(cmd, workgroups, 1, 1);

  m_previousLightCount = currentLightCount;
}
