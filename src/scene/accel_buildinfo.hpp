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

// accel_buildinfo.hpp
// One-shot triangle BLAS build shared by the small single-geometry meshes
// (light sphere, aircraft fallback sphere, glTF models).

#include <nvvk/acceleration_structures.hpp>

#include "resources.hpp"

// Device alignment of acceleration-structure and micromap build scratch
// (minAccelerationStructureScratchOffsetAlignment); pass it as createBuffer's
// minAlignment, since a buffer sharing a memory block can start at any offset.
VkDeviceSize accelScratchAlignment(const Resources& res);

// Builds one opaque PREFER_FAST_TRACE + ALLOW_DATA_ACCESS bottom-level acceleration structure
// over `triangleCount` uint32-indexed triangles whose vec3 positions live at
// `vertexAddress` (tightly packed) and whose indices live at `indexAddress`.
// Synchronous: records and submits its own command buffer and frees the
// scratch buffer before returning.  The returned structure carries its
// device address in `.address`; release it with
// `res.allocator->destroyAcceleration`.  On failure `.accel` is
// VK_NULL_HANDLE.
nvvk::AccelerationStructure buildTriangleBlas(Resources&      res,
                                              VkDeviceAddress vertexAddress,
                                              uint32_t        vertexCount,
                                              VkDeviceAddress indexAddress,
                                              uint32_t        triangleCount);
