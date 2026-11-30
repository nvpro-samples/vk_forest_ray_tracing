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

#include <cstdint>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "nvapp/imgui_texture.hpp"
#include "nvvk/render_target.hpp"

#include "resource_heap_manager.hpp"  // ResourceHeapManager::kInvalidImageSlot

struct Resources;

// GBuffer — owns the two nvvk::RenderTarget instances used by the forest
// ray-tracing renderer.
//
//   main     : render-resolution multi-target g-buffer. Eight attachments
//              indexed by the Semantic enum below: ray-traced color, AO,
//              depth (hardware z / w, or linear view depth with "Use HW
//              depth" off), diffuse and specular albedos (split for DLSS-RR),
//              packed normal+roughness, motion vectors and specular motion
//              vectors. Re-allocated via resizeMain() when the viewport or
//              DLSS mode changes.
//
//   dlssOut  : display-resolution single-attachment g-buffer that DLSS
//              writes and the compositing pass reads and writes when DLSS
//              upscales. Sized lazily via updateDlssOut() from a recording
//              command buffer.
//
// The attachments are storage images resting in VK_IMAGE_LAYOUT_GENERAL: the
// RT and compute passes write them through heap slots, compositing and DLSS
// read them, and ImGui samples their alpha-one UI views. Nothing rasterizes
// into them.
//
// Non-owning access to Resources is passed through every entry point; the
// class deliberately does not cache device handles so it stays safe to
// destroy a RenderSubsystems before its parent tears down its own Vulkan
// context.
class GBuffer
{
public:
  // Attachment slots in `main`: the index passed to nvvk::RenderTarget::getColorImage()
  // and the layout of the `formats` vector handed to resizeMain(). Shaders
  // receive the attachments as explicit heap slots (RtBindings::outImageSlot,
  // aoImageSlot, ...), so only the host side depends on this order.
  enum Semantic : uint32_t
  {
    eOutImage = 0,
    eAOImage,
    eDepth,
    eDiffuseAlbedo,
    eSpecularAlbedo,
    eNormalRoughness,
    eMotionVector,
    eSpecularMotionVector,
    eCount
  };

  // Initialize the display-resolution `dlssOut` g-buffer.  Its size is set
  // later via updateDlssOut() because it follows display resolution, which
  // is only known after the window has been sized.
  void initDlssOut(Resources& res);

  // Release both g-buffers, their ImGui textures and the "GBuffer images"
  // memory-tracker entry.  Safe to call on a default-constructed GBuffer.
  void deinit(Resources& res);

  // (Re)allocate `main` with the given per-attachment `formats` at `size`.
  // Existing contents of `main` are discarded and the new images cleared to
  // zero on a scoped command buffer on `queue`.  Updates the "GBuffer images"
  // memory-tracker entry in `res`.  Main thread only (ImGui textures).
  //
  // `formats.size()` must equal `eCount`; the per-slot meaning is defined
  // by the Semantic enum above.
  void resizeMain(Resources& res, VkExtent2D size, const std::vector<VkFormat>& formats, const nvvk::QueueInfo& queue);

  // Release the eight main-attachment heap slots (ao/out/depth/diffuseAlbedo/
  // specularAlbedo/normalRoughness/motionVector/specularMotionVector).
  // Shared by resizeMain() (which reacquires them for the new `main`) and
  // deinit(); dlssOutImageHeapSlot is handled separately by deinit().
  void releaseMainHeapSlots(Resources& res);

  // Resize `dlssOut` to `size`.  Must be called with a recording command
  // buffer (nvvk::RenderTarget::update records layout transitions, and a
  // recreated image is cleared to zero).  When res.resourceHeap is available,
  // also (re)writes the dlssOutImageHeapSlot descriptor so it follows the
  // VkImage nvvk::RenderTarget::update may have recreated.  Safe to call
  // repeatedly with the same size: the update early-outs and the descriptor
  // rewrite is cheap and idempotent.  Main thread only (ImGui texture).
  void updateDlssOut(Resources& res, VkCommandBuffer cmd, VkExtent2D size);

  // True once updateDlssOut has created the DLSS output image.
  bool hasDlssOut() const { return dlssOut.getSize().width != 0; }

  // Public access on purpose: GBuffer is a composition boundary, not an
  // encapsulation boundary. Callers interact directly with the underlying
  // nvvk::RenderTarget API (getColorImage / getColorAttachmentView / getSize / ...).
  nvvk::RenderTarget main;
  nvvk::RenderTarget dlssOut;

  // ImGui textures over the UI views (alpha forced to one) of the images the
  // viewport displays; refreshed whenever resizeMain / updateDlssOut recreate them.
  nvapp::ImTexture mainOutTexture;  // main[eOutImage]
  nvapp::ImTexture mainAoTexture;   // main[eAOImage], the tone-mapped image when accumulating
  nvapp::ImTexture dlssOutTexture;

  // Heap slots for the storage-image views on `main`.  Refreshed by
  // resizeMain (writes a new descriptor through
  // ResourceHeapManager::writeStorageImage); released by deinit.  The
  // slots are stable across the lifetime of one `main` allocation;
  // call sites (RT pipeline, FogRayMarch::dispatch, froxel volumetrics
  // dispatch, …) cache them per dispatch.
  //
  // Format expectation per slot (must match heap_resources.h):
  //   aoImage / outImage          : OUTPUT_IMAGE_TYPE-formatted (rgba16f or rgba32f).
  //   depthImage                  : r32f.
  //   diffuseAlbedoImage          : rgb10_a2 (RGB DLSS guide, A sky mask:
  //                                 0 = miss/sky, 1 = primary geometry hit).
  //   specularAlbedoImage         : rgba16f (RGB DLSS guide, A cloud transmittance).
  //   normalRoughnessImage        : rgba16f.
  //   motionVectorImage           : rg16f.
  //   specularMotionVectorImage   : rg16f.
  uint32_t aoImageHeapSlot{ResourceHeapManager::kInvalidImageSlot};
  uint32_t outImageHeapSlot{ResourceHeapManager::kInvalidImageSlot};
  uint32_t depthImageHeapSlot{ResourceHeapManager::kInvalidImageSlot};
  uint32_t diffuseAlbedoHeapSlot{ResourceHeapManager::kInvalidImageSlot};
  uint32_t specularAlbedoHeapSlot{ResourceHeapManager::kInvalidImageSlot};
  uint32_t normalRoughnessHeapSlot{ResourceHeapManager::kInvalidImageSlot};
  uint32_t motionVectorHeapSlot{ResourceHeapManager::kInvalidImageSlot};
  uint32_t specularMotionVectorHeapSlot{ResourceHeapManager::kInvalidImageSlot};

  // Heap slot for the single storage-image view on `dlssOut`.  Acquired
  // lazily on the first updateDlssOut() and rewritten on every resize so
  // the descriptor follows the recreated VkImage; released by deinit.
  // Format is always rgba16f (see initDlssOut: dlssOut is created with
  // VK_FORMAT_R16G16B16A16_SFLOAT regardless of the main g-buffer's
  // accumulation mode).  Consumed by P010Encode and Compositing — both
  // pick this slot when DLSS is on and the main g-buffer's outImage
  // slot when DLSS is off.
  uint32_t dlssOutImageHeapSlot{ResourceHeapManager::kInvalidImageSlot};
};
