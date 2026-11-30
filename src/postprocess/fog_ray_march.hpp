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

#include <vulkan/vulkan_core.h>

#include <glm/glm.hpp>

#include "nvvk/resource_allocator.hpp"
#include "nvvk/resources.hpp"

#include "resource_heap_manager.hpp"  // ResourceHeapManager::kInvalidImageSlot
#include "shaders/renderer/render_shaderio.h"

struct Resources;

// FogRayMarch — pre-DLSS volumetric fog.  Runs after the beauty/GI ray tracing
// and before DLSS Ray Reconstruction, so the color buffer RR upscales and
// denoises already contains the fog (a post-RR composite would paste an
// undenoised veil onto a denoised beauty).  A separate compute pass rather
// than part of raygen, to reduce raygen I-cache pressure.
//
// TWO dispatches, because the march and the composite want different
// resolutions:
//
//   1. MARCH  (shaders/postprocess/fog_raymarch.comp.glsl) at VEIL resolution
//      = render resolution / veilDivisor per axis.  One ray march per veil
//      texel into `veil` as (rgb = mean scattered radiance J, a = mean
//      extinction per meter of fog column mass).  This is where all the cost
//      is: at divisor 2 it
//      does a quarter of the marches.
//
//   2. APPLY  (shaders/postprocess/fog_apply.comp.glsl) at RENDER resolution.
//      Upsamples the veil, EVALUATES it at this pixel's own primary-hit
//      distance (T = exp(-sigma * column mass), I = J*(1-T)), composites into the color
//      buffer, and fogs the DLSS-RR albedo guides by that same transmittance.
//
// The veil deliberately stores the MEDIUM and not an integral to some endpoint.
// A subsampled veil cannot carry a depth discontinuity: storing (inscatter,
// transmittance) would make each pixel's fog depend on which sub-pixel the
// lattice marched and flicker at foliage silhouettes. Mean extinction and mean
// scattered radiance are continuous there, so stage 2 applies the discontinuity
// per render pixel. See the publish comment at the bottom of fog_raymarch.comp.glsl's main().
//
// All bindings ride in the `FogComputePushConstant` block defined in
// render_shaderio.h as buffer addresses or heap slot indices, pushed through
// vkCmdPushDataEXT.
class FogRayMarch
{
public:
  // Render pixels per veil texel, per axis, on the normal (DLSS) path.
  //
  // 2 and not 4: at divisor 4 one veil texel spans a 4x4 render block, which at
  // a foliage silhouette covers the entire depth range, and under DLSS
  // Performance that block is 8x8 display pixels — the flashlight cone edge and
  // the magic-stone halos have structure below that.
  static constexpr uint32_t kVeilDivisor = 2;

  // Compile both fog compute shaders and (re)build both pipelines.
  // `dlssOffAccumulation` drives the `OUTPUT_IMAGE_RGBA32F` define so the
  // shaders pick the right format-qualified storage-image heap array for the
  // beauty buffer (rgba32f when progressive accumulation is on, rgba16f
  // otherwise). The veil itself is always rgba16f and is addressed through an
  // explicit heap array, so it does not follow that fork.
  // On compile failure the previous pipeline is kept and false is returned;
  // callers should still check pipeline != VK_NULL_HANDLE before dispatching.
  bool recompile(Resources& res, bool dlssOffAccumulation);

  // (Re)allocate the veil at ceil(renderSize / divisor) and register its heap
  // slot.  Call from the same place the render-resolution GBuffer is resized.
  //
  // `divisor` is a parameter rather than a constant because the
  // Dlss::eOffAccumulation reference path passes 1: that path converges a
  // still image over hundreds of frames, so a subsampled veil would be a
  // permanent, systematic resolution loss in the reference rather than noise
  // that averages out.  At divisor 1 the veil is render-resolution and
  // fog_apply reads it 1:1 with no filtering.
  void resizeVeil(Resources& res, const nvvk::QueueInfo& queue, VkExtent2D renderSize, uint32_t divisor);

  // Bind pipeline, push fog parameters, dispatch the MARCH at veil resolution.
  // Caller is responsible for populating FogComputePushConstant with the
  // addresses of frameInfo / skyParam / froxelConfig and the heap-slot indices
  // for the sampled and storage images this pass touches. cmdBindHeaps is
  // called internally because descriptor-set binds between heap consumers
  // invalidate the heap binding.
  void dispatch(VkCommandBuffer cmd, Resources& res, glm::uvec3 blockCount, const render_shaderio::FogComputePushConstant& pc);

  // Same, for the APPLY pass at render resolution.  The caller must place a
  // memory barrier between the two: the march writes the veil, this reads it.
  void dispatchApply(VkCommandBuffer cmd, Resources& res, glm::uvec3 blockCount, const render_shaderio::FogComputePushConstant& pc);

  // Destroy pipelines + the veil images (no layout to release — heap-only
  // pipelines).
  void deinit(Resources& res);

  // The veil the march WRITES this frame and the apply pass reads.
  [[nodiscard]] uint32_t veilHeapSlot() const { return m_veilSlot[m_veilCur]; }
  // Last frame's veil (the temporal history the march blends toward). Only
  // meaningful when historyValid().
  [[nodiscard]] uint32_t veilHistoryHeapSlot() const { return m_veilSlot[m_veilCur ^ 1u]; }
  // True when the other veil holds the previous frame's march at the current
  // size. Cleared by a resize and by any frame the march did not run.
  [[nodiscard]] bool historyValid() const { return m_historyValid; }
  void               invalidateHistory() { m_historyValid = false; }
  // Call once after the march ran: this frame's veil becomes next frame's history.
  void advanceHistory()
  {
    m_veilCur      = m_veilCur ^ 1u;
    m_historyValid = true;
  }
  [[nodiscard]] VkExtent2D veilExtent() const { return m_veilExtent; }
  [[nodiscard]] uint32_t   veilDivisor() const { return m_veilDivisor; }
  // False until resizeVeil has run (startup, or a failed allocation): the
  // caller must not dispatch a fog that would read an unbound heap slot.
  [[nodiscard]] bool veilReady() const
  {
    return m_veilSlot[0] != ResourceHeapManager::kInvalidImageSlot && m_veilSlot[1] != ResourceHeapManager::kInvalidImageSlot;
  }

  VkPipeline pipeline      = VK_NULL_HANDLE;  // March, veil resolution.
  VkPipeline applyPipeline = VK_NULL_HANDLE;  // Composite + guides, render resolution.

private:
  void releaseVeil(Resources& res);

  // (rgb = mean scattered radiance, a = mean extinction per meter of fog
  // column mass). Always
  // VK_FORMAT_R16G16B16A16_SFLOAT: both are pre-tonemap quantities that fp16
  // stores with enough range and precision, like the beauty buffer. Keeping it
  // off the rgba16f/rgba32f accumulation fork lets both shaders address it
  // through heapStorageImages2D_rgba16f unconditionally.
  // Two of them, ping-ponged: the march reads last frame's (temporal history)
  // while writing this frame's.
  nvvk::Image m_veil[2]{};
  uint32_t    m_veilSlot[2]  = {ResourceHeapManager::kInvalidImageSlot, ResourceHeapManager::kInvalidImageSlot};
  uint32_t    m_veilCur      = 0;
  bool        m_historyValid = false;
  VkExtent2D  m_veilExtent   = {0, 0};
  uint32_t    m_veilDivisor  = kVeilDivisor;
};
