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

// Renderer shim for pipeline lifecycle. Most of the work lives elsewhere:
//
//   recompileRayTracingPipelines()
//       Forwards to RayTracingPipeline (renderer/ray_tracing_pipeline.hpp);
//       also the first-time build (init stage kRtxPipe).
//
//   populateRtBindings()
//       Writes the per-scene RT binding payload (buffer addresses, heap slot
//       indices, TLAS address) into host-mapped buffers referenced by
//       RT shaders through PushConstant::rtBindings.
//
//   recompileAuxPipelines()
//       Forwards to the heap-only compute pipelines outside the RT pass:
//       fog (FogRayMarch: march + apply), comp (Compositing), guide
//       (GuideCleanup), p010 (P010Encode for HDR video capture) and the
//       player / aircraft probes.

#include "renderer.hpp"

#include <stdexcept>
#include "nvutils/logger.hpp"
#include "nvutils/spirv.hpp"


bool Renderer::recompileRayTracingPipelines()
{
  // Heap-only path: no descriptor set / pipeline layout — both are owned
  // by the heap manager / push-data extension.  recompileAll() does the
  // actual SPIR-V compile + vkCreateRayTracingPipelinesKHR.
  return m_render.rtPipeline.recompileAll(m_res, outputIsRgba32f());
}


// Fill the host-mapped RtBindings buffer.  Called from places that change
// the underlying resource set:
//
//   * end of loading (the deferred initial ForestElement::onResize ->
//     reallocateGBuffers) -> every slot and address.
//   * GBuffer resize / format toggle (accumulation on/off) -> G-buffer
//     storage-image slots.
//   * Sky env-map resize and light regeneration -> their slots and buffers.
//
// The froxel volumes are not part of RtBindings: their slots travel in the
// fog / compositing push data.
//
// tlasAddress is the one field that can change between frames (rebuild()
// reallocates on a TLAS mode or fast-trace change, and the opt-in PTLAS
// ping-pong alternates buffers); refreshPerFrameRtBindings() rewrites just
// that one on the hot path. Writes go through mapped memory.
void Renderer::populateRtBindings()
{
  if(m_rtBindingsBuffer.mapping == nullptr)
    return;  // createGpuBuffers() hasn't allocated the buffers yet.

  auto* rtb = reinterpret_cast<render_shaderio::RtBindings*>(m_rtBindingsBuffer.mapping);

  // ---- Buffer addresses ---------------------------------------------------
  rtb->tlasAddress              = m_render.accel.tlasAddress();
  rtb->frameInfoAddress         = m_bFrameInfo.address;
  rtb->skyParamAddress          = m_render.sky.paramsBuffer().address;
  rtb->skyImportanceTreeAddress = m_render.sky.importanceTreeBuffer().address;
  rtb->lightGridConfigAddress   = m_scene.lightGridConfigBuffer.address;

  // Refresh the mapping allocated before the terrain texture bake.
  // Preserve the current address if no replacement buffer is available;
  // shader texture-presence checks reject a missing table.
  if(m_rtBindlessTextureSlotsBuffer.address != 0)
  {
    rtb->bindlessTextureSlots = m_rtBindlessTextureSlotsBuffer.address;
  }
  else if(rtb->bindlessTextureSlots == 0)
  {
    static bool s_warned = false;
    if(!s_warned)
    {
      LOGW(
          "populateRtBindings(): bindless texture slot buffer not allocated yet; "
          "RtBindings::bindlessTextureSlots stays 0 until createScene().\n");
      s_warned = true;
    }
  }
  rtb->bindlessTextureCount = uint32_t(m_scene.textureImageHeapSlots.size());
  fillBindlessTextureSlots();

  // ---- G-buffer storage-image slots --------------------------------------
  rtb->outImageSlot             = m_render.gBuffer.outImageHeapSlot;
  rtb->aoImageSlot              = m_render.gBuffer.aoImageHeapSlot;
  rtb->depthImageSlot           = m_render.gBuffer.depthImageHeapSlot;
  rtb->diffuseAlbedoSlot        = m_render.gBuffer.diffuseAlbedoHeapSlot;
  rtb->specularAlbedoSlot       = m_render.gBuffer.specularAlbedoHeapSlot;
  rtb->normalRoughnessSlot      = m_render.gBuffer.normalRoughnessHeapSlot;
  rtb->motionVectorSlot         = m_render.gBuffer.motionVectorHeapSlot;
  rtb->specularMotionVectorSlot = m_render.gBuffer.specularMotionVectorHeapSlot;

  // ---- Sky env-map -------------------------------------------------------
  rtb->skyEnvMapTexSlot     = m_render.sky.imageHeapSlot();
  rtb->skyEnvMapSamplerSlot = m_render.sky.samplerHeapSlot();

  // ---- Noise volume (sampler3D, used by cloud / fog code reachable from RT)
  rtb->noiseTexture3DTexSlot     = m_noiseTexture.getImageHeapSlot();
  rtb->noiseTexture3DSamplerSlot = m_noiseTexture.getSamplerHeapSlot();
  rtb->presummedNoiseTexSlot     = m_noiseTexture.getPresummedImageHeapSlot();
  rtb->presummedNoiseSamplerSlot = m_noiseTexture.getPresummedSamplerHeapSlot();

  // ---- Terrain -----------------------------------------------------------
  rtb->terrainHeightMapTexSlot       = m_terrainVk.getHeightMapHeapSlot();
  rtb->terrainHeightMapSamplerSlot   = m_terrainVk.getHeightMapSamplerHeapSlot();
  rtb->terrainMaterialMapTexSlot     = m_terrainVk.getMaterialMapHeapSlot();
  rtb->terrainMaterialMapSamplerSlot = m_terrainVk.getMaterialMapSamplerHeapSlot();

  // Normal + albedo maps are optional; fall back to the heightmap +
  // heightmap sampler when the texture wasn't loaded so the heap
  // descriptors stay valid (shader-side reads are gated by
  // pc.terrainHasAlbedoMap / pc.terrainHasNormalMap).
  const uint32_t kInvalid      = ResourceHeapManager::kInvalidImageSlot;
  rtb->terrainNormalMapTexSlot = (m_terrainVk.getNormalMapHeapSlot() != kInvalid) ? m_terrainVk.getNormalMapHeapSlot() :
                                                                                    m_terrainVk.getHeightMapHeapSlot();
  rtb->terrainNormalMapSamplerSlot = (m_terrainVk.getNormalMapSamplerHeapSlot() != kInvalid) ?
                                         m_terrainVk.getNormalMapSamplerHeapSlot() :
                                         m_terrainVk.getHeightMapSamplerHeapSlot();
  rtb->terrainAlbedoMapTexSlot = (m_terrainVk.getAlbedoMapHeapSlot() != kInvalid) ? m_terrainVk.getAlbedoMapHeapSlot() :
                                                                                    m_terrainVk.getHeightMapHeapSlot();
  rtb->terrainAlbedoMapSamplerSlot = (m_terrainVk.getAlbedoMapSamplerHeapSlot() != kInvalid) ?
                                         m_terrainVk.getAlbedoMapSamplerHeapSlot() :
                                         m_terrainVk.getHeightMapSamplerHeapSlot();
  rtb->waterSurfaceTexSlot = (m_terrainVk.getWaterSurfaceHeapSlot() != kInvalid) ? m_terrainVk.getWaterSurfaceHeapSlot() :
                                                                                   m_terrainVk.getHeightMapHeapSlot();
  // Water surface uses the heightmap's linear+CLAMP sampler.
  rtb->waterSurfaceSamplerSlot = m_terrainVk.getHeightMapSamplerHeapSlot();

  // Publish the bindings address on the push constant. Stable across frames;
  // re-set it here in case populateRtBindings() runs before the first
  // traceRays of a fresh init.
  NVVK_CHECK(m_alloc.flushBuffer(m_rtBindingsBuffer));
  m_pushConst.rtBindings = m_rtBindingsBuffer.address;
}


// Populate the shared RT, forest and terrain texture table with valid descriptor pairs.
void Renderer::fillBindlessTextureSlots()
{
  if(m_rtBindlessTextureSlotsBuffer.mapping == nullptr)
    return;

  if(m_scene.textureImageHeapSlots.size() != m_scene.textureSamplerHeapSlots.size())
    throw std::runtime_error("Scene texture descriptor arrays have different sizes");

  auto* slots = reinterpret_cast<render_shaderio::BindlessTextureSlot*>(m_rtBindlessTextureSlotsBuffer.mapping);
  for(size_t i = 0; i < m_scene.textureImageHeapSlots.size(); ++i)
  {
    const uint32_t imageSlot   = m_scene.textureImageHeapSlots[i];
    const uint32_t samplerSlot = m_scene.textureSamplerHeapSlots[i];
    if(imageSlot == ResourceHeapManager::kInvalidImageSlot || samplerSlot == ResourceHeapManager::kInvalidImageSlot)
      throw std::runtime_error("Scene texture has an invalid descriptor pair");
    slots[i] = {imageSlot, samplerSlot};
  }
  NVVK_CHECK(m_alloc.flushBuffer(m_rtBindlessTextureSlotsBuffer));
}


// Refresh the active TLAS address and publish the bindings address.
// Other fields change only with resources; see populateRtBindings().
void Renderer::refreshPerFrameRtBindings()
{
  if(m_rtBindingsBuffer.mapping == nullptr)
    return;  // createGpuBuffers() hasn't allocated the buffers yet.

  auto* rtb        = reinterpret_cast<render_shaderio::RtBindings*>(m_rtBindingsBuffer.mapping);
  rtb->tlasAddress = m_render.accel.tlasAddress();
  NVVK_CHECK(m_alloc.flushBuffer(m_rtBindingsBuffer, offsetof(render_shaderio::RtBindings, tlasAddress), sizeof(uint64_t)));

  m_pushConst.rtBindings = m_rtBindingsBuffer.address;
}


bool Renderer::recompileAuxPipelines()
{
  const bool fogOk = m_render.postprocess.fog.recompile(m_res, outputIsRgba32f());

  // Compositing owns a small params UBO + a shared guide sampler
  // slot.  init() is idempotent, so calling it here (every aux
  // recompile) just no-ops past the first call.
  if(!m_render.postprocess.comp.init(m_res))
  {
    LOGE("Compositing::init failed; the compositing pipeline cannot be used.\n");
  }
  const bool compOk = m_render.postprocess.comp.recompile(m_res, outputIsRgba32f(), m_render.rtPipeline.invalidShaderNotified);

  m_render.postprocess.guide.recompile(m_res);

  const bool p010Ok = m_render.postprocess.p010.recompile(m_res, outputIsRgba32f());

  m_render.playerProbe.recompile(m_res);
  m_render.aircraftProbe.recompile(m_res);
  return fogOk && compOk && p010Ok;
}
