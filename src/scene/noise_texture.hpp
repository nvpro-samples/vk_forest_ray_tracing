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

#include "resources.hpp"
#include "resource_heap_manager.hpp"  // ResourceHeapManager::kInvalidImageSlot
#include "nvvk/resources.hpp"

// Procedural 3D noise volume baked once on init via
// `shaders/scene/bake_noise_texture.comp.glsl`.  Sampled by the cloud / fog
// shaders and the dust ray-marcher; read-only after the bake.
class NoiseTexture
{
public:
  NoiseTexture()  = default;
  ~NoiseTexture() = default;

  [[nodiscard]] bool init(Resources& res, uint32_t textureSize = 128, uint32_t seed = 0);
  void               deinit(Resources& res);

  // Heap slots consumed by the heap-only fog / froxel / RT pipelines.
  // Sentinel == ResourceHeapManager::kInvalidImageSlot when the heap
  // manager wasn't wired or VK_EXT_descriptor_heap is unavailable.
  // Sampler uses REPEAT addressing and is therefore distinct from the
  // CLAMP samplers shared by the terrain heightmap / water surface.
  uint32_t getImageHeapSlot() const { return m_imageHeapSlot; }
  uint32_t getSamplerHeapSlot() const { return m_samplerHeapSlot; }

  // Pre-summed octave volume read by the cloud FBM: 2 * textureSize per axis,
  // level 0 = n(x) + 0.65 n(2x), level 1 = n(x), the noise volume itself.
  uint32_t getPresummedImageHeapSlot() const { return m_presummedImageHeapSlot; }
  uint32_t getPresummedSamplerHeapSlot() const { return m_presummedSamplerHeapSlot; }

private:
  nvvk::Image m_noiseTexture = {};
  // Heap-only bake pipeline.  pipelineLayout = VK_NULL_HANDLE; the bake
  // shader resolves its destination (3D R16F storage) via the same
  // `m_imageHeapSlot` already used for sampled reads (descriptors are
  // typeless under VK_EXT_descriptor_heap) and seed/size flow through
  // `noise_texture_shaderio::BakeNoisePush`.
  VkPipeline m_bakePipeline    = VK_NULL_HANDLE;
  uint32_t   m_textureSize     = 0;
  uint32_t   m_imageHeapSlot   = ResourceHeapManager::kInvalidImageSlot;
  uint32_t   m_samplerHeapSlot = ResourceHeapManager::kInvalidImageSlot;

  nvvk::Image m_presummedNoise           = {};
  VkPipeline  m_presummedBakePipeline    = VK_NULL_HANDLE;
  uint32_t    m_presummedImageHeapSlot   = ResourceHeapManager::kInvalidImageSlot;
  uint32_t    m_presummedSamplerHeapSlot = ResourceHeapManager::kInvalidImageSlot;

  [[nodiscard]] bool createPipeline(Resources& res);
  void               bakeNoiseTexture(VkCommandBuffer cmd, Resources& res, uint32_t seed);
  [[nodiscard]] bool createPresummedNoise(Resources& res);
  void               bakePresummedNoise(VkCommandBuffer cmd, Resources& res, uint32_t storageSlot);
};
