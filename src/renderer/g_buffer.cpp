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

// GBuffer — implementation. Image allocation, layouts and UI views live in
// nvvk::RenderTarget; this wrapper owns the two instances used by the renderer
// and routes the reallocate-on-DLSS-mode-change sequence (deinit / init /
// update / clear / heap-slot refresh) through resizeMain(). The memory-tracker
// entry is an approximation: width * height * bytes-per-pixel per attachment,
// ignoring driver alignment and tiling overhead.

#include "g_buffer.hpp"

#include <cassert>

#include "nvvk/barriers.hpp"
#include "nvvk/check_error.hpp"

#include "resources.hpp"
#include "resource_heap_manager.hpp"

namespace {

// Storage targets resting in GENERAL; the default usage adds STORAGE for every
// format that supports it.
nvvk::RenderTarget::CreateInfo attachmentInfo(Resources& res, std::vector<VkFormat> formats, const char* name)
{
  return {.alloc = res.allocator, .colorFormats = std::move(formats), .debugName = name};
}

// Zeroes freshly created images and makes the clear visible to every later command.
void cmdClearRecreated(VkCommandBuffer cmd, nvvk::RenderTarget& target)
{
  target.cmdClear(cmd);
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

}  // namespace


void GBuffer::initDlssOut(Resources& res)
{
  NVVK_CHECK(dlssOut.init(attachmentInfo(res, {VK_FORMAT_R16G16B16A16_SFLOAT}, "GBuffer DLSS output")));
}

void GBuffer::releaseMainHeapSlots(Resources& res)
{
  if(res.resourceHeap == nullptr)
    return;

  auto release = [&](uint32_t& slot) {
    if(slot != ResourceHeapManager::kInvalidImageSlot)
    {
      res.resourceHeap->releaseImageSlot(slot);
      slot = ResourceHeapManager::kInvalidImageSlot;
    }
  };
  release(aoImageHeapSlot);
  release(outImageHeapSlot);
  release(depthImageHeapSlot);
  release(diffuseAlbedoHeapSlot);
  release(specularAlbedoHeapSlot);
  release(normalRoughnessHeapSlot);
  release(motionVectorHeapSlot);
  release(specularMotionVectorHeapSlot);
}

void GBuffer::deinit(Resources& res)
{
  // Release heap slots BEFORE main.deinit() destroys the image views the
  // descriptors point at.
  releaseMainHeapSlots(res);
  if(res.resourceHeap != nullptr && dlssOutImageHeapSlot != ResourceHeapManager::kInvalidImageSlot)
  {
    res.resourceHeap->releaseImageSlot(dlssOutImageHeapSlot);
    dlssOutImageHeapSlot = ResourceHeapManager::kInvalidImageSlot;
  }
  res.memoryTracker.removeResource("GBuffer images");
  mainOutTexture.deinit();
  mainAoTexture.deinit();
  dlssOutTexture.deinit();
  main.deinit();
  dlssOut.deinit();
}

void GBuffer::resizeMain(Resources& res, VkExtent2D size, const std::vector<VkFormat>& formats, const nvvk::QueueInfo& queue)
{
  assert(formats.size() == static_cast<size_t>(eCount) && "GBuffer::resizeMain: formats.size() must equal Semantic::eCount");

  // Heap slots from the previous `main` instance point at image views
  // that the upcoming main.deinit() will destroy.  Release before reinit
  // so the heap doesn't hold a dangling descriptor; new slots are
  // acquired + written below once `main` has been re-initialized.
  releaseMainHeapSlots(res);

  res.memoryTracker.removeResource("GBuffer images");
  mainOutTexture.deinit();
  mainAoTexture.deinit();
  main.deinit();

  NVVK_CHECK(main.init(attachmentInfo(res, formats, "GBuffer main")));
  {
    nvvk::ScopeCommandBuffer cmd(res.device, queue);
    NVVK_CHECK(main.update(cmd, size));
    cmdClearRecreated(cmd, main);
  }
  mainOutTexture.init(main.getUiImageView(eOutImage));
  mainAoTexture.init(main.getUiImageView(eAOImage));

  // Acquire + write fresh heap slots for every attachment consumed as a
  // storage image (RT pipeline, fog, froxels, compositing).  The descriptor
  // carries the VkFormat the renderer picked for the attachment so the
  // shader's format-qualified `image2D` declaration matches.  Layout is
  // VK_IMAGE_LAYOUT_GENERAL, where nvvk::RenderTarget::update leaves them.
  // One format per Semantic slot (checked on entry); see the declaration.

  if(res.resourceHeap != nullptr && res.resourceHeap->isSupported())
  {
    auto registerSlot = [&](Semantic semantic, uint32_t& slot) {
      slot = res.resourceHeap->acquireImageSlot();
      if(slot != ResourceHeapManager::kInvalidImageSlot)
      {
        NVVK_CHECK(res.resourceHeap->writeStorageImage(slot, main.getColorImage(semantic), formats[semantic], VK_IMAGE_LAYOUT_GENERAL));
      }
    };
    registerSlot(eAOImage, aoImageHeapSlot);
    registerSlot(eOutImage, outImageHeapSlot);
    // Depth (R32_SFLOAT; clip z / w, or a view distance without "Use HW depth")
    // is written by the RT pipeline, read as a storage image by the froxel pass
    // and guide cleanup (heapStorageImages2D_r32f[]), and sampled by DLSS-RR and
    // the compositing depth view.
    registerSlot(eDepth, depthImageHeapSlot);
    // RT pipeline's DLSS-RR guide attachments.
    // Format must match the qualifier in the corresponding shader
    // array (heap_resources.h): rgb10_a2 for diffuse, rgba16f for
    // specular + normalRoughness, rg16f for motion vector.
    registerSlot(eDiffuseAlbedo, diffuseAlbedoHeapSlot);
    registerSlot(eSpecularAlbedo, specularAlbedoHeapSlot);
    registerSlot(eNormalRoughness, normalRoughnessHeapSlot);
    registerSlot(eMotionVector, motionVectorHeapSlot);
    // rg16f: where a pixel's reflection was last frame, in pixels.
    registerSlot(eSpecularMotionVector, specularMotionVectorHeapSlot);
  }

  // Re-publish the approximate memory footprint to the UI tracker:
  // width * height * bpp per attachment. A format vkFormatBytesPerPixel does
  // not know is counted as 4 bytes/pixel; add it there rather than relying on
  // the fallback.
  VkDeviceSize total = 0;
  for(VkFormat fmt : formats)
  {
    uint32_t bpp = vkFormatBytesPerPixel(fmt);
    if(bpp == 0)
      bpp = 4;
    total += VkDeviceSize(size.width) * size.height * bpp;
  }
  res.memoryTracker.addResource("GBuffer images", {MemoryTracker::eDeviceImage, size_t(total)});
}

void GBuffer::updateDlssOut(Resources& res, VkCommandBuffer cmd, VkExtent2D size)
{
  const VkExtent2D current = dlssOut.getSize();
  if(current.width != size.width || current.height != size.height)
  {
    NVVK_CHECK(dlssOut.update(cmd, size));
    cmdClearRecreated(cmd, dlssOut);
    dlssOutTexture.update(dlssOut.getUiImageView());
  }

  // Publish the dlssOut storage-image view through the resource heap so
  // heap-only post-process pipelines (P010Encode, Compositing) can pick
  // this slot when DLSS routes their output to dlssOut.  Slot is
  // acquired lazily on the first call; rewriting on every call keeps
  // the descriptor in sync after nvvk::RenderTarget
  // internally destroys + recreates its VkImage on resize.
  if(res.resourceHeap != nullptr && res.resourceHeap->isSupported())
  {
    if(dlssOutImageHeapSlot == ResourceHeapManager::kInvalidImageSlot)
    {
      dlssOutImageHeapSlot = res.resourceHeap->acquireImageSlot();
    }
    if(dlssOutImageHeapSlot != ResourceHeapManager::kInvalidImageSlot)
    {
      NVVK_CHECK(res.resourceHeap->writeStorageImage(dlssOutImageHeapSlot, dlssOut.getColorImage(0),
                                                     dlssOut.getColorFormat(0), VK_IMAGE_LAYOUT_GENERAL));
    }
  }
}
