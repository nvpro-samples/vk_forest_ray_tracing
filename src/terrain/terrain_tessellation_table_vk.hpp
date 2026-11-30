/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// TessellationTableVk - bakes the static tessellation templates that the
// terrain pipeline instantiates per-frame. Two parallel sets are built:
//   - m_quads: one template per (xEdges, yEdges) in [1..TESSTABLE_QUAD_SIZE]^2,
//     used by terrain_quad_instantiate.
//   - m_tris:  the triangle templates indexed by the three edge subdivision
//     counts, used after a triangle is recursively split by terrain_triangle_split.
// Each template is a CLAS template (built via
// VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV)
// that the GPU instantiates against per-frame heightmap-displaced positions.
// The CPU side here only owns the static GPU-readonly tables; the terrain
// compute pipelines reach them through the BDA in TerrainShaderIO::tessTableAddress.

#pragma once

#include <string>
#include "resources.hpp"

struct TemplateGrids;

// Instantiation flags of the terrain CLAS: the hit shader reads the vertex
// positions (gl_HitTriangleVertexPositionsEXT). Size queries and builds must agree.
inline constexpr VkBuildAccelerationStructureFlagsKHR kTerrainInstantiateFlags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR;

class TessellationTableVk
{
public:
  // One ConfigEntry per (subdivision pattern) describes where its mesh lives
  // in the shared vertices/indices buffers, so the GPU can fetch its triangle
  // list with a single (firstTriangle, numTriangles) range.
  struct ConfigEntry
  {
    uint16_t firstTriangle = 0;
    uint16_t firstVertex   = 0;
    uint16_t numTriangles  = 0;
    uint16_t numVertices   = 0;
  };

  // Per-shape (quad / triangle) bundle of GPU buffers. The first three are
  // the raw mesh data (shared across all subdivision codes). The last three
  // are the CLAS template metadata: `templateAddresses` is the table the
  // instantiate dispatch indexes into, `templateInstantiationSizes` holds
  // the worst-case CLAS instantiation size per template, and `templateData` is the
  // app-allocated buffer the driver builds the templates into.
  struct Buffers
  {
    nvvk::Buffer vertices;
    nvvk::Buffer indices;
    nvvk::Buffer configs;
    nvvk::Buffer templateAddresses;
    nvvk::Buffer templateInstantiationSizes;
    nvvk::Buffer templateData;
  };

  Buffers      m_quads;
  Buffers      m_tris;
  nvvk::Buffer m_ubo;

  uint32_t m_maxVertices  = 0;
  uint32_t m_maxTriangles = 0;
  // Worst-case CLAS instantiation sizes (in bytes), logged at init.
  uint32_t m_maxQuadClusterSize     = 0;
  uint32_t m_maxTriangleClusterSize = 0;

  void init(Resources& res, bool withTriangles, bool withTemplates, uint32_t templatePositionTruncateBitCount = 0, const glm::vec3* bbox = nullptr);
  void initQuadTemplates(Resources& res, uint32_t positionTruncateBitCount, const TemplateGrids& grids, const glm::vec3* bbox);
  void initTriTemplates(Resources& res, uint32_t positionTruncateBitCount, const glm::vec3* bbox);
  void deinit(Resources& res);
};