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

#include <vulkan/vulkan_core.h>

#include "nvvk/resource_allocator.hpp"
#include "nvshaders/sky_io.h.slang"

#include "resource_heap_manager.hpp"  // ResourceHeapManager::kInvalidImageSlot.

struct Resources;

// Owns the pre-computed lat/long sky environment map and everything the
// renderer needs to keep it current:
//   - m_image         : 2D RGBA32F lat/long sky env map, baked by a compute
//                       pipeline that consumes m_paramsBuffer.
//   - m_pipeline      : compute pipeline that reads SkyPhysicalParameters
//                       and writes one texel of the env map per invocation.
//                       Runs purely off the heap (no descriptor set):
//                       the output image is reached through a heap slot,
//                       the param UBO through its address, both ferried in via
//                       a single SkyEnvMapPush block (see
//                       shaders/renderer/sky_env_map.h).
//   - m_paramsBuffer  : uniform buffer of SkyPhysicalParameters; consumed
//                       both by the bake pipeline above and by every
//                       downstream pass that needs sun direction / luminance
//                       (the RT shaders' sky helpers, the fog march).
//   - m_importancePipeline / m_importanceTreeBuffer :
//                       one-workgroup pass run after each bake that builds
//                       the equal-solid-angle luminance sum tree + alias
//                       table used for env-map importance sampling.
//   - m_outImageSlot  : index in ResourceHeapManager's image region where
//                       m_image's descriptor is written. Stable across
//                       update() calls; rewritten when m_image is
//                       reallocated (init/deinit cycles).
//
// Update flow: callers mutate params() directly and call markDirty() (or
// resize()), then update(cmd) re-uploads m_paramsBuffer and re-runs the
// compute passes. The bake is skipped when neither the parameters nor the
// extent changed since the last one.
class SkyEnvMap
{
public:
  [[nodiscard]] bool init(Resources& res);
  void               deinit(Resources& res);

  [[nodiscard]] bool initPipeline(Resources& res);
  void               deinitPipeline(Resources& res);

  // Re-bakes the env map if the parameters or extent changed since the
  // last call. Must be called with a recording command buffer; uploads
  // the current parameters to paramsBuffer as well.
  void update(VkCommandBuffer cmd);

  // Force the next update() to re-bake even if the parameter values look
  // unchanged (used after extent changes, scene resets, etc.).
  void markDirty() { m_paramsDirty = true; }

  shaderio::SkyPhysicalParameters&       params() { return m_params; }
  const shaderio::SkyPhysicalParameters& params() const { return m_params; }

  const nvvk::Image&  image() const { return m_image; }
  const nvvk::Buffer& paramsBuffer() const { return m_paramsBuffer; }
  const nvvk::Buffer& importanceTreeBuffer() const { return m_importanceTreeBuffer; }

  // Heap slots exposed for downstream consumers (fog, compositing, RT).
  // The image slot is the same one the bake pipeline stores into; under the
  // typeless-slot contract (resource_heap_manager.hpp) it is also readable
  // through `texture2D`.  The sampler slot mirrors the env-map sampler
  // (REPEAT U / CLAMP V) for lat-long sampling.
  uint32_t imageHeapSlot() const { return m_outImageSlot; }
  uint32_t samplerHeapSlot() const { return m_samplerHeapSlot; }

  VkExtent2D size() const { return m_size; }

  // Reallocate after in-flight users finish. Callers must refresh downstream
  // bindings after a resize because the image and heap slots can change.
  [[nodiscard]] bool resize(Resources& res, VkExtent2D newSize);

private:
  // Records the extent only; resize() reallocates the image to match.
  void setSize(VkExtent2D size)
  {
    m_size        = size;
    m_paramsDirty = true;
  }

  nvvk::Image m_image{};
  VkExtent2D  m_size{2048, 1024};
  VkPipeline  m_pipeline{VK_NULL_HANDLE};
  VkPipeline  m_importancePipeline{VK_NULL_HANDLE};

  // m_lastParams is the snapshot of the params we last baked with; update()
  // skips the GPU work when memcmp(m_params, m_lastParams) shows the values
  // are unchanged (and m_paramsDirty isn't forced).
  shaderio::SkyPhysicalParameters m_params{};
  shaderio::SkyPhysicalParameters m_lastParams{};
  bool                            m_paramsDirty{true};

  // Uniform buffer mirroring m_params on the GPU. The bake pipeline reads
  // it through pc.sky.skyParamAddress; downstream RT passes read the same
  // VkBuffer through RtBindings::skyParamAddress (see
  // shaders/renderer/raytrace_common.h).
  nvvk::Buffer m_paramsBuffer{};
  nvvk::Buffer m_importanceTreeBuffer{};

  // Heap slot for m_image's descriptor.  Stays at kInvalidImageSlot when the
  // descriptor heap is unavailable; there is no non-heap fallback, init()
  // fails in that case.
  uint32_t m_outImageSlot{ResourceHeapManager::kInvalidImageSlot};

  // Companion sampler-heap slot — same VkSamplerCreateInfo as
  // m_image.descriptor.sampler (REPEAT U / CLAMP V).  Acquired alongside
  // m_outImageSlot in init(); released in deinit().
  uint32_t m_samplerHeapSlot{ResourceHeapManager::kInvalidImageSlot};

  // Cached for descriptor rewriting on resize (heap stays alive, the
  // image is recreated).
  ResourceHeapManager* m_resourceHeap{nullptr};

  VkDevice m_device{VK_NULL_HANDLE};
};
