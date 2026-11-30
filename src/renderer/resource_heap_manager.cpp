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

#include "resource_heap_manager.hpp"

#include <cassert>

#include <volk.h>

#include "nvvk/check_error.hpp"
#include "nvvk/debug_util.hpp"
#include "nvutils/logger.hpp"

namespace {
// Heap-bound images are color-only; a depth/stencil attachment registering
// in the heap would need its own aspect mask.
constexpr VkImageAspectFlags kColorAspect = VK_IMAGE_ASPECT_COLOR_BIT;

// Sized to comfortably cover the application's image bindings: bindless
// scene textures (~few k), every G-buffer / sky / heightmap / terrain /
// postprocess image (~hundreds), with headroom for re-slots on resize.
// 1024 sampler slots is large versus what the app actually needs — every
// real sampler reaches the heap via dedup'd acquireSamplerDescriptor, so
// distinct logical samplers stay an order of magnitude below 1024.
constexpr uint32_t kMaxSamplerSlots = 1024;
constexpr uint32_t kMaxImageSlots   = 16384;
constexpr uint32_t kMaxBufferSlots  = 0;  // Buffer descriptors are not allocated from the heap.
}  // namespace

bool ResourceHeapManager::init(VkPhysicalDevice physicalDevice, VkDevice device, nvvk::ResourceAllocator* allocator)
{
  assert(!m_supported && "ResourceHeapManager::init() called twice");
  assert(allocator != nullptr);

#if defined(NVVK_DESCRIPTOR_HEAP_COMPAT_MISSING_SDK)
  LOGE(
      "VK_EXT_descriptor_heap is required, but the Vulkan SDK used to build this application does not expose it. "
      "Rebuild with a Vulkan SDK that supports VK_EXT_descriptor_heap and use a compatible driver.\n");
  m_supported = false;
  return false;
#else
  if(!nvvk::DescriptorHeap::isSupported(physicalDevice))
  {
    LOGE("VK_EXT_descriptor_heap is required but unavailable on this adapter.\n");
    m_supported = false;
    return false;
  }

  m_allocator = allocator;
  m_device    = device;

  const VkResult heapInitResult = m_heap.init(physicalDevice, device);
  if(heapInitResult != VK_SUCCESS)
  {
    LOGE("Required descriptor heap initialization failed with VkResult=%d.\n", static_cast<int>(heapInitResult));
    m_supported = false;
    return false;
  }

  const VkDeviceSize samplerHeapSize  = m_heap.setupSamplerHeap(kMaxSamplerSlots);
  const VkDeviceSize resourceHeapSize = m_heap.setupResourceHeap(kMaxImageSlots, kMaxBufferSlots);

  const VkBufferUsageFlags2KHR heapUsage = VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT_KHR | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT_KHR
                                           | VK_BUFFER_USAGE_2_DESCRIPTOR_HEAP_BIT_EXT;

  // Descriptor writes update persistently mapped memory. Each write flushes
  // its range when the allocation is not host-coherent.
  const VmaAllocationCreateFlags hostAccessFlags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

  NVVK_CHECK(m_allocator->createBuffer(m_samplerHeapBuffer, samplerHeapSize, heapUsage, VMA_MEMORY_USAGE_AUTO,
                                       hostAccessFlags, m_heap.getSamplerHeapAlignment()));
  NVVK_DBG_NAME(m_samplerHeapBuffer.buffer);

  NVVK_CHECK(m_allocator->createBuffer(m_resourceHeapBuffer, resourceHeapSize, heapUsage, VMA_MEMORY_USAGE_AUTO,
                                       hostAccessFlags, m_heap.getResourceHeapAlignment()));
  NVVK_DBG_NAME(m_resourceHeapBuffer.buffer);

  m_maxImageSlots = kMaxImageSlots;
  m_nextImageSlot = 0;
  m_freeImageSlots.clear();

  m_supported = true;
  return true;
#endif
}

void ResourceHeapManager::deinit()
{
  if(m_allocator != nullptr)
  {
    if(m_samplerHeapBuffer.buffer != VK_NULL_HANDLE)
      m_allocator->destroyBuffer(m_samplerHeapBuffer);
    if(m_resourceHeapBuffer.buffer != VK_NULL_HANDLE)
      m_allocator->destroyBuffer(m_resourceHeapBuffer);
  }
  if(m_heap.isInitialized())
  {
    m_heap.deinit();
  }
  m_supported = false;
  m_allocator = nullptr;
  m_device    = VK_NULL_HANDLE;
  m_freeImageSlots.clear();
  m_nextImageSlot = 0;
  m_maxImageSlots = 0;
}

uint32_t ResourceHeapManager::acquireImageSlot()
{
  if(!m_supported)
    return kInvalidImageSlot;

  if(!m_freeImageSlots.empty())
  {
    const uint32_t slot = m_freeImageSlots.back();
    m_freeImageSlots.pop_back();
    return slot;
  }

  if(m_nextImageSlot >= m_maxImageSlots)
  {
    LOGE("ResourceHeapManager::acquireImageSlot: out of image slots (max=%u).  Grow kMaxImageSlots in resource_heap_manager.cpp.\n",
         m_maxImageSlots);
    return kInvalidImageSlot;
  }

  return m_nextImageSlot++;
}

void ResourceHeapManager::releaseImageSlot(uint32_t slot)
{
  if(!m_supported || slot == kInvalidImageSlot)
    return;
  assert(slot < m_nextImageSlot && "ResourceHeapManager::releaseImageSlot: slot was never acquired");
  m_freeImageSlots.push_back(slot);
}

VkResult ResourceHeapManager::writeStorageImage(uint32_t slot, VkImage image, VkFormat format, VkImageLayout layout, VkImageViewType viewType)
{
  // Both access paths share the sampled-image descriptor encoding.
  return writeSampledImage(slot, image, format, layout, viewType);
}

VkResult ResourceHeapManager::writeSampledImage(uint32_t slot, VkImage image, VkFormat format, VkImageLayout layout, VkImageViewType viewType)
{
  return writeSampledImageWithMips(slot, image, format, layout, 1, 1, viewType);
}

VkResult ResourceHeapManager::writeSampledImageWithMips(uint32_t        slot,
                                                        VkImage         image,
                                                        VkFormat        format,
                                                        VkImageLayout   layout,
                                                        uint32_t        mipLevels,
                                                        uint32_t        arrayLayers,
                                                        VkImageViewType viewType)
{
  if(!m_supported)
    return VK_ERROR_FEATURE_NOT_PRESENT;
  if(slot >= m_nextImageSlot || image == VK_NULL_HANDLE || mipLevels == 0 || arrayLayers == 0)
    return VK_ERROR_VALIDATION_FAILED_EXT;

  // Destination computed here rather than through
  // nvvk::DescriptorHeap::writeImageDescriptor (which hard-codes
  // levelCount=1, layerCount=1); imageRegionByteOffset() + slot *
  // imageDescriptorSize() is the same math nvvk uses internally.
  const auto&        info    = m_heap.info();
  const VkDeviceSize imgSize = info.imageDescriptorSize();
  const VkDeviceSize offset  = m_heap.imageRegionByteOffset() + VkDeviceSize(slot) * imgSize;
  void*              dst     = static_cast<uint8_t*>(m_resourceHeapBuffer.mapping) + offset;

  const VkImageSubresourceRange subresourceRange{
      .aspectMask     = kColorAspect,
      .baseMipLevel   = 0,
      .levelCount     = mipLevels,
      .baseArrayLayer = 0,
      .layerCount     = arrayLayers,
  };

  const VkImageViewCreateInfo viewInfo{
      .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image            = image,
      .viewType         = viewType,
      .format           = format,
      .subresourceRange = subresourceRange,
  };

  const VkImageDescriptorInfoEXT imageDescInfo{
      .sType  = VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT,
      .pView  = &viewInfo,
      .layout = layout,
  };

  const VkResourceDescriptorInfoEXT resInfo{
      .sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
      .type  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .data  = {.pImage = &imageDescInfo},
  };

  const VkHostAddressRangeEXT hostDst{
      .address = dst,
      .size    = imgSize,
  };

  NVVK_FAIL_RETURN(vkWriteResourceDescriptorsEXT(m_device, 1, &resInfo, &hostDst));
  return m_allocator->flushBuffer(m_resourceHeapBuffer, offset, imgSize);
}

uint32_t ResourceHeapManager::acquireSamplerSlot(const VkSamplerCreateInfo& info)
{
  if(!m_supported)
    return kInvalidImageSlot;
  const uint32_t slot = m_heap.acquireSamplerDescriptor(info, m_samplerHeapBuffer.mapping);
  if(slot == kInvalidImageSlot)
    return slot;
  const VkDeviceSize descriptorSize = m_heap.samplerDescriptorSize();
  if(NVVK_FAIL_REPORT(m_allocator->flushBuffer(m_samplerHeapBuffer, VkDeviceSize(slot) * descriptorSize, descriptorSize)) != VK_SUCCESS)
  {
    m_heap.releaseSamplerDescriptor(slot);
    return kInvalidImageSlot;
  }
  return slot;
}

void ResourceHeapManager::releaseSamplerSlot(uint32_t slot)
{
  if(!m_supported || slot == kInvalidImageSlot)
    return;
  m_heap.releaseSamplerDescriptor(slot);
}

void ResourceHeapManager::cmdBindHeaps(VkCommandBuffer cmd) const
{
  if(!m_supported)
    return;

  // Spec: binding the heaps invalidates currently-bound descriptor-set
  // state, so subsystems bind heaps at the top of their dispatch sequences.
  m_heap.cmdBindHeaps(cmd, m_samplerHeapBuffer.address, m_resourceHeapBuffer.address);
}
