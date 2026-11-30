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

#include "aircraft_vk.hpp"
#include "accel_buildinfo.hpp"  // buildTriangleBlas.
#include "nvutils/logger.hpp"
#include "nvutils/primitives.hpp"
#include "nvvk/check_error.hpp"
#include "nvvk/commands.hpp"
#include "resource_heap_manager.hpp"  // cmdBindHeaps for the heap-style dispatch.
#include "shaders/scene/scene_shaderio.h"

#include <algorithm>
#include <filesystem>

void AircraftVk::init(Resources& res, const InitInfo& info)
{
  m_info = info;
  setInstanceCapacity(m_instanceCapacity);

  if(!initPipelines(res))
  {
    LOGE("AircraftVk::initPipelines failed\n");
  }

  m_initialized = true;
}

void AircraftVk::deinit(Resources& res)
{
  unloadModel(res);
  deinitPipelines(res);
  m_initialized = false;
  m_previousTransforms.clear();
  m_hasPreviousTransforms.clear();
  m_instanceCapacity = 1;
}

// Resizes the per-aircraft motion-vector history buffers.  Must be
// called before any `writeInstance` for the new capacity to take
// effect; safe to call again to grow.
void AircraftVk::setInstanceCapacity(uint32_t capacity)
{
  m_instanceCapacity = std::max(1u, capacity);
  m_previousTransforms.assign(m_instanceCapacity, glm::mat4(1.0f));
  m_hasPreviousTransforms.assign(m_instanceCapacity, false);
}

bool AircraftVk::initPipelines(Resources& res)
{
  const shaderc::SpvCompilationResult shader =
      res.compileShader("shaders/scene/aircraft_write_instance.comp.glsl", shaderc_compute_shader);
  if(shader.GetCompilationStatus() != shaderc_compilation_status_success)
  {
    LOGE("AircraftVk: Failed to compile shader: %s\n", shader.GetErrorMessage().c_str());
    return false;
  }

  // Heap-style pipeline: VK_NULL_HANDLE layout, push payload via
  // vkCmdPushDataEXT. The shader uses buffer addresses only (no heap-array
  // reads), but the heap bit is required by the descriptor-heap spec when
  // the pipeline layout is null.
  m_pipeline = res.createHeapComputePipeline(shader);
  return m_pipeline != VK_NULL_HANDLE;
}

void AircraftVk::deinitPipelines(Resources& res)
{
  if(m_pipeline)
  {
    vkDestroyPipeline(res.device, m_pipeline, nullptr);
    m_pipeline = VK_NULL_HANDLE;
  }
}

void AircraftVk::unloadModel(Resources& res)
{
  if(!m_modelLoaded)
    return;

  m_loader.unload(res, m_loadResult);

  m_modelLoaded   = false;
  m_modelPath     = "";
  m_instanceCount = 0;
}

bool AircraftVk::loadModel(Resources& res, SceneVk& scene, const std::string& gltfPath)
{
  if(!m_initialized)
  {
    LOGE("AircraftVk: Not initialized\n");
    return false;
  }

  if(gltfPath.empty())
  {
    LOGW("AircraftVk: Empty model path\n");
    return false;
  }

  unloadModel(res);
  m_hasPreviousTransforms.assign(m_instanceCapacity, false);

  GltfLoader::LoadOptions options;
  options.loadMaterials     = true;
  options.loadTextures      = true;
  options.compressTextures  = true;
  options.maxTextureSize    = SceneVk::kMaxAssetTextureSize;
  options.createBlas        = true;
  options.registerWithScene = true;

  if(!m_loader.load(res, scene, gltfPath, m_loadResult, options))
  {
    LOGE("AircraftVk: Failed to load model: %s\n", m_loadResult.errorMessage.c_str());
    return false;
  }

  m_modelPath   = gltfPath;
  m_modelLoaded = true;
  // GLTF mesh parts are merged into a single BLAS, so only one (P)TLAS
  // instance per aircraft is needed regardless of part count.
  m_instanceCount = 1;

  return true;
}

// Fallback path used when the GLTF asset cannot be found / loaded.
// Builds a glossy metallic sphere directly into a synthetic
// `LoadResult` so the rest of the pipeline (BLAS, instances, hit
// shaders) sees the same shape it would for a real aircraft.
bool AircraftVk::createProceduralSphere(Resources& res, SceneVk& scene, float radius)
{
  if(!m_initialized)
  {
    LOGE("AircraftVk: Not initialized\n");
    return false;
  }

  unloadModel(res);
  m_hasPreviousTransforms.assign(m_instanceCapacity, false);
  m_loadResult = {};

  LOGI("AircraftVk: Creating procedural sphere (radius=%.1fm) as fallback\n", radius);

  nvutils::PrimitiveMesh spherePrim = nvutils::createSphereUv(radius, 32, 16);

  std::vector<glm::vec3> positions;
  std::vector<glm::vec3> normals;
  std::vector<glm::vec2> texCoords;
  std::vector<uint32_t>  indices;

  positions.reserve(spherePrim.vertices.size());
  normals.reserve(spherePrim.vertices.size());
  texCoords.reserve(spherePrim.vertices.size());

  for(const auto& v : spherePrim.vertices)
  {
    positions.push_back(v.pos);
    normals.push_back(v.nrm);
    texCoords.push_back(v.tex);
  }
  for(const auto& tri : spherePrim.triangles)
  {
    indices.push_back(tri.indices.x);
    indices.push_back(tri.indices.y);
    indices.push_back(tri.indices.z);
  }

  uint32_t vertexCount   = uint32_t(positions.size());
  uint32_t triangleCount = uint32_t(indices.size()) / 3;

  // Create vertex buffer
  VkDeviceSize vertexSize = positions.size() * sizeof(glm::vec3);
  NVVK_CHECK(res.allocator->createBuffer(m_loadResult.vertexBuffer, vertexSize,
                                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                             | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
  res.memoryTracker.addResource("Aircraft vertex positions", {MemoryTracker::eDeviceBuffer, vertexSize});

  // Create index buffer
  VkDeviceSize indexSize = indices.size() * sizeof(uint32_t);
  NVVK_CHECK(res.allocator->createBuffer(m_loadResult.indexBuffer, indexSize,
                                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                             | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                             | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
  res.memoryTracker.addResource("Aircraft triangles", {MemoryTracker::eDeviceBuffer, indexSize});

  // Create texcoord/normal buffer (packed format matching scene_shaderio::VertexTexcoordNormal)
  std::vector<scene_shaderio::VertexTexcoordNormal> texcoordNormals(vertexCount);
  for(uint32_t i = 0; i < vertexCount; i++)
  {
    texcoordNormals[i].octantNormal = scene_shaderio::compress_unit_vec(normals[i]);
    texcoordNormals[i].texCoords    = glm::packHalf2x16(texCoords[i]);
  }

  VkDeviceSize texcoordNormalSize = texcoordNormals.size() * sizeof(scene_shaderio::VertexTexcoordNormal);
  NVVK_CHECK(res.allocator->createBuffer(m_loadResult.texcoordNormalsBuffer, texcoordNormalSize,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
  res.memoryTracker.addResource("Aircraft tex coord and normals", {MemoryTracker::eDeviceBuffer, texcoordNormalSize});

  // Create a glossy metallic material for the sphere; its index feeds the per-triangle material buffer below
  nvvkhl_shaders::GltfShadeMaterial sphereMaterial = nvvkhl_shaders::defaultGltfMaterial();
  sphereMaterial.pbrBaseColorFactor                = glm::vec4(0.8f, 0.8f, 0.85f, 1.0f);  // Light silver
  sphereMaterial.pbrMetallicFactor                 = 1.0f;                                // Fully metallic
  sphereMaterial.pbrRoughnessFactor                = 0.15f;                               // Very smooth/glossy

  m_loadResult.materialStartIndex = uint32_t(scene.materials.size());
  scene.materials.push_back(sphereMaterial);
  scene.materialMetadata.push_back(scene_shaderio::MATERIAL_FLAG_NONE);

  // Create per-triangle material buffer with ABSOLUTE material index
  std::vector<uint32_t> perTriangleMaterial(triangleCount, m_loadResult.materialStartIndex);
  VkDeviceSize          materialSize = perTriangleMaterial.size() * sizeof(uint32_t);
  NVVK_CHECK(res.allocator->createBuffer(m_loadResult.perTriangleMaterialBuffer, materialSize,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE));
  res.memoryTracker.addResource("Aircraft per triangle material", {MemoryTracker::eDeviceBuffer, materialSize});

  // Upload data to GPU
  {
    NVVK_CHECK(res.uploader->appendBuffer(m_loadResult.vertexBuffer, 0, std::span(positions)));
    NVVK_CHECK(res.uploader->appendBuffer(m_loadResult.indexBuffer, 0, std::span(indices)));
    NVVK_CHECK(res.uploader->appendBuffer(m_loadResult.texcoordNormalsBuffer, 0, std::span(texcoordNormals)));
    NVVK_CHECK(res.uploader->appendBuffer(m_loadResult.perTriangleMaterialBuffer, 0, std::span(perTriangleMaterial)));
    res.finishUploads();
  }
  res.uploader->releaseCompletedAllocations();

  // Register geometry with scene
  scene_shaderio::Geometry geomAddresses{};
  geomAddresses.triangleCount            = triangleCount;
  geomAddresses.vertexCount              = vertexCount;
  geomAddresses.numNonOMMVertices        = vertexCount;
  geomAddresses.positions                = m_loadResult.vertexBuffer.address;
  geomAddresses.triangles                = m_loadResult.indexBuffer.address;
  geomAddresses.texcoordNormals          = m_loadResult.texcoordNormalsBuffer.address;
  geomAddresses.perTriangleMaterialIndex = m_loadResult.perTriangleMaterialBuffer.address;

  m_loadResult.geometryIndex = uint32_t(scene.geometryAddresses.size());
  scene.geometryAddresses.push_back(geomAddresses);

  // Register instance
  m_loadResult.instanceIndex = uint32_t(scene.instances.size());
  scene.instances.push_back({m_loadResult.geometryIndex, m_loadResult.materialStartIndex});

  m_loadResult.uniqueInstanceIndex = scene.reserveInstanceIds(1);

  // Create BLAS
  m_loadResult.blas =
      buildTriangleBlas(res, m_loadResult.vertexBuffer.address, vertexCount, m_loadResult.indexBuffer.address, triangleCount);
  m_loadResult.blasAddress = m_loadResult.blas.address;
  res.memoryTracker.addResource("Aircraft BLAS", {MemoryTracker::eDeviceBuffer, m_loadResult.blas.buffer.bufferSize});

  // Set bounding box
  m_loadResult.aabbMin = glm::vec3(-radius);
  m_loadResult.aabbMax = glm::vec3(radius);

  // Update statistics
  m_loadResult.totalVertexCount   = vertexCount;
  m_loadResult.totalTriangleCount = triangleCount;
  m_loadResult.totalMeshCount     = 1;
  m_loadResult.success            = true;

  m_modelPath     = "(procedural sphere)";
  m_modelLoaded   = true;
  m_instanceCount = 1;

  return true;
}

// Per-frame instance writer.  One dispatch of
// `aircraft_write_instance.comp.glsl` per aircraft slot; the shader
// emits the (P)TLAS instance descriptor using the row-major 3x4
// transform passed via vkCmdPushDataEXT.  Caller must call
// `setInstanceCapacity` before this so the motion-vector cache covers
// `info.instanceId`.
//
// The heap binding is re-asserted at the top of every call because
// earlier passes in the frame (forest / terrain / scattered / light
// writers, sky update, ImGui, DLSS) can have invalidated it via
// descriptor-set binds.
void AircraftVk::writeInstance(VkCommandBuffer cmd, Resources& res, const InstanceWriteInfo& info)
{
  if(!m_modelLoaded || !info.aircraft || m_loadResult.blasAddress == 0 || !m_pipeline)
    return;
  if(info.instanceId >= m_instanceCapacity)
    return;

  if(res.resourceHeap != nullptr)
    res.resourceHeap->cmdBindHeaps(cmd);

  glm::dmat4 transform  = info.aircraft->getModelMatrix();
  glm::mat4  transform4 = glm::mat4(transform);

  // First-frame fallback: use the current transform as previous, so
  // motion vectors come out as zero rather than garbage.
  glm::mat4 prevTransform4 = m_hasPreviousTransforms[info.instanceId] ? m_previousTransforms[info.instanceId] : transform4;

  aircraft_shaderio::AircraftShaderIO shaderIO{};

  // Pack 4x4 → row-major 3x4 (the bottom row is implicit (0,0,0,1)).
  shaderIO.transform0 = glm::vec4(transform4[0][0], transform4[1][0], transform4[2][0], transform4[3][0]);
  shaderIO.transform1 = glm::vec4(transform4[0][1], transform4[1][1], transform4[2][1], transform4[3][1]);
  shaderIO.transform2 = glm::vec4(transform4[0][2], transform4[1][2], transform4[2][2], transform4[3][2]);

  shaderIO.prevTransform0 = glm::vec4(prevTransform4[0][0], prevTransform4[1][0], prevTransform4[2][0], prevTransform4[3][0]);
  shaderIO.prevTransform1 = glm::vec4(prevTransform4[0][1], prevTransform4[1][1], prevTransform4[2][1], prevTransform4[3][1]);
  shaderIO.prevTransform2 = glm::vec4(prevTransform4[0][2], prevTransform4[1][2], prevTransform4[2][2], prevTransform4[3][2]);

  shaderIO.writeInstances               = info.instanceWrites;
  shaderIO.writeInstancesCounterAddress = info.instanceWriteCountAddress;
  shaderIO.perInstanceIndexMetadata     = info.perInstanceIndexMetadata;
  shaderIO.blasAddress                  = m_loadResult.blasAddress;

  shaderIO.tlasInstanceDescriptors = info.tlasInstanceDescriptors;
  shaderIO.useRegularTlas          = info.useRegularTlas ? 1u : 0u;

  // `baseInstanceIndex` selects the geometry / material via
  // `gl_InstanceCustomIndexEXT`; `instanceIndex` is the unique slot
  // for per-instance metadata (motion / animation state).  The
  // distinction matters because multiple aircraft share the same
  // geometry+material but have different per-instance state.
  shaderIO.baseInstanceIndex = m_loadResult.instanceIndex;
  shaderIO.instanceIndex     = m_loadResult.uniqueInstanceIndex + info.instanceId;
  shaderIO.hitGroupIndex     = m_info.hitGroupIndex;
  shaderIO.enabled           = info.enabled ? 1u : 0u;

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);

  VkPushDataInfoEXT pushInfo{
      .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = 0,
      .data   = {.address = &shaderIO, .size = sizeof(aircraft_shaderio::AircraftShaderIO)},
  };
  vkCmdPushDataEXT(cmd, &pushInfo);

  vkCmdDispatch(cmd, 1, 1, 1);

  m_previousTransforms[info.instanceId]    = transform4;
  m_hasPreviousTransforms[info.instanceId] = true;
}
