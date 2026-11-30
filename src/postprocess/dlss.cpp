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

// Dlss — implementation. See dlss.hpp for responsibilities.

#include "dlss.hpp"

#include <volk.h>

#include "nvvk/check_error.hpp"


void Dlss::deinit(nvvk::ResourceAllocator& alloc)
{
  // Order matters: Streamline's interposer wraps NGX, so NGX feature handles
  // must be released before streamline.deinit() calls slShutdown. Otherwise
  // NVSDK_NGX_VULKAN_ReleaseFeature reports "invalid handle" at exit. The
  // interposer DLL stays loaded (see StreamlineIntegration::deinit).
  // Belt and braces: the orderly shutdown path already drains the device in
  // Renderer::deinit before reaching here, but releasing an NGX feature
  // destroys images and buffers the GPU may still be reading, and a caller
  // that arrives here without having waited would corrupt memory rather than
  // fail loudly.
  // No device means the allocator was never initialized and nothing is in flight.
  if(alloc.getDevice() != VK_NULL_HANDLE)
    NVVK_CHECK(vkDeviceWaitIdle(alloc.getDevice()));

  rayReconstruction.deinit();
  streamline.deinit();

  if(fgHudlessBuffer.image != VK_NULL_HANDLE)
  {
    alloc.destroyImage(fgHudlessBuffer);
    fgHudlessBuffer = {};
    fgHudlessExtent = {};
  }
}
