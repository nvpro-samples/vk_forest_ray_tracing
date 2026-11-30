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

#pragma once

// Owns the required descriptor heap shared through Resources::resourceHeap.
// Image slots have stable indices; sampler slots are deduplicated by nvvk.
// Callers must finish GPU reads before rewriting or releasing descriptors.

#include <vector>
#include <cstdint>

#include <vulkan/vulkan_core.h>

#include "nvvk/descriptor_heap.hpp"
#include "nvvk/resources.hpp"
#include "nvvk/resource_allocator.hpp"

class ResourceHeapManager
{
public:
  ResourceHeapManager()                                      = default;
  ResourceHeapManager(const ResourceHeapManager&)            = delete;
  ResourceHeapManager& operator=(const ResourceHeapManager&) = delete;
  ResourceHeapManager(ResourceHeapManager&&)                 = delete;
  ResourceHeapManager& operator=(ResourceHeapManager&&)      = delete;
  ~ResourceHeapManager()                                     = default;

  // Initializes the heap once. The allocator must outlive this manager.
  // Returns false and logs an error when support is missing or setup fails.
  bool init(VkPhysicalDevice physicalDevice, VkDevice device, nvvk::ResourceAllocator* allocator);

  // Releases the heap buffers (through the same allocator passed to
  // init()) and the underlying nvvk::DescriptorHeap.  Idempotent.
  void deinit();

  // True when the heap is allocated and ready to accept descriptor writes:
  // false before a successful init() and after deinit(). The renderer
  // requires the heap and stops loading when init() fails, so subsystems can
  // assume it once they run.
  bool isSupported() const { return m_supported; }

  // ----- Slot acquisition -----
  //
  // Hand out a slot in the resource heap's image region.  Caller is
  // expected to call writeStorageImage()/writeSampledImage() afterwards
  // to populate the descriptor; the slot is returned unwritten (acquire
  // is just bookkeeping).  Slot indices are stable until releaseImageSlot
  // is called, so subsystems can stash a slot in their state and rewrite
  // the descriptor when the underlying VkImage is recreated (e.g. on
  // resize).
  //
  // The sentinel kInvalidImageSlot is returned when the heap is not
  // initialized or out of slots; callers must check.
  static constexpr uint32_t kInvalidImageSlot = 0xFFFFFFFFu;

  uint32_t acquireImageSlot();
  void     releaseImageSlot(uint32_t slot);

  // ----- Descriptor writes -----
  //
  // Typeless-slot contract: BOTH writers emit a SAMPLED_IMAGE-typed heap
  // descriptor, reachable through heapTextures2D[] and heapStorageImages2D_*[]
  // alike, so dual-use slots (sky env map, DLSS guides, dlssOut) work. Every
  // heap-bound image therefore needs VK_IMAGE_USAGE_SAMPLED_BIT, even when only
  // stored to (VUID-VkResourceDescriptorInfoEXT-type-11458). Format and layout
  // must match the image; 3D images pass VK_IMAGE_VIEW_TYPE_3D.
  VkResult writeStorageImage(uint32_t slot, VkImage image, VkFormat format, VkImageLayout layout, VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D);
  VkResult writeSampledImage(uint32_t slot, VkImage image, VkFormat format, VkImageLayout layout, VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D);

  // Multi-mip / multi-layer sampled image.  nvvk's writeImageDescriptor
  // hard-codes levelCount=1, layerCount=1, which suits single-mip attachments
  // but not the scene's bindless textures, which use textureGrad / textureLod
  // across the full mip pyramid.  This variant builds the VkImageViewCreateInfo
  // with the caller-supplied subresource range and patches the heap buffer in
  // place.
  //
  // Pass `mipLevels = VK_REMAINING_MIP_LEVELS` (or the image's create-info
  // value) to expose every mip; `arrayLayers` works analogously.  `viewType`
  // must match the image's dimension.
  VkResult writeSampledImageWithMips(uint32_t        slot,
                                     VkImage         image,
                                     VkFormat        format,
                                     VkImageLayout   layout,
                                     uint32_t        mipLevels,
                                     uint32_t        arrayLayers = 1,
                                     VkImageViewType viewType    = VK_IMAGE_VIEW_TYPE_2D);

  // ----- Sampler acquire -----
  //
  // Wraps nvvk::DescriptorHeap::acquireSamplerDescriptor (ref-counted
  // dedup).  Pipelines that use separate sampler + texture slots
  // consume sampler slots via this path.  Returns kInvalidImageSlot on
  // failure or when the heap is not initialized.
  uint32_t acquireSamplerSlot(const VkSamplerCreateInfo& info);
  void     releaseSamplerSlot(uint32_t slot);

  // ----- Per-frame heap bind -----
  //
  // Issues vkCmdBindResourceHeap / BindSamplerHeap with the addresses of
  // the two backing buffers.  Must be called between dispatches: per the
  // VK_EXT_descriptor_heap spec, binding the heaps invalidates any
  // currently-bound descriptor sets, and conversely any
  // subsequent vkCmdBindDescriptorSets invalidates the heap binding.
  // No-op when the heap is not initialized.
  void cmdBindHeaps(VkCommandBuffer cmd) const;


private:
  bool                     m_supported{false};
  nvvk::ResourceAllocator* m_allocator{nullptr};
  VkDevice                 m_device{VK_NULL_HANDLE};

  nvvk::DescriptorHeap m_heap{};
  nvvk::Buffer         m_samplerHeapBuffer{};
  nvvk::Buffer         m_resourceHeapBuffer{};

  // Free-list of image slots that have been released (popped first by
  // acquireImageSlot for locality).  `m_nextImageSlot` hands out indices
  // sequentially when the free list is empty.  Sampled and storage images
  // share one slot pool (see the typeless-slot contract above).
  std::vector<uint32_t> m_freeImageSlots;
  uint32_t              m_nextImageSlot{0};
  uint32_t              m_maxImageSlots{0};
};
