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

// Terrain material helpers shared by the tessellation compute shaders
// (terrain_tessellation.h), the terrain closest-hit code
// (raytrace_terrain_utils.h) and the plant shaders that shade against the
// terrain (forest/raytrace_forest_utils.h).  Everything here depends only on
// terrain_shaderio.h and the scene buffers; texture access happens in the
// includers, except the helpers compiled only where the includer defines the
// map they read: terrainDecodeNormalMap() (TERRAIN_NORMAL_MAP, the ray-tracing
// pipelines), terrainHeightmapNormal() (TERRAIN_HEIGHT_MAP, every includer) and
// terrainMaterialQuadTypes() (TERRAIN_MATERIAL_MAP).
#ifndef TERRAIN_MATERIAL_UTILS_H
#define TERRAIN_MATERIAL_UTILS_H

#include "terrain/terrain_shaderio.h"

layout(buffer_reference, scalar) buffer TerrainMaterialLayoutBuffer
{
  TerrainMaterialLayout l;
};

layout(buffer_reference, scalar) buffer TerrainMaterialEntryBuffer
{
  TerrainMaterialEntry e[];
};

// Material type (TERRAIN_TYPE_*) packed in the low bits of a material-map texel.
uint32_t terrainDecodeType(uint32_t raw)
{
  return raw & TERRAIN_MATERIAL_TYPE_MASK;
}

// Material selection from flat material entries.  `materialRaw` is the flat
// material ID read from the material map texture (already resolved at bake
// time on the CPU).
uint32_t terrainSelectMaterialIndex(Scene scene, uint32_t materialRaw, uint32_t baseMaterialIndex)
{
  uint32_t materialType = terrainDecodeType(materialRaw);
  materialType          = min(materialType, uint32_t(TERRAIN_TYPE_COUNT - 1));
  if(scene.terrainMaterialLayout == 0)
    return safeSceneMaterialIndex(scene, baseMaterialIndex + materialType);

  TerrainMaterialLayout matLayout = SHIO_FIELD(TerrainMaterialLayoutBuffer, scene.terrainMaterialLayout, l);
  if(matLayout.materialCount == 0)
    return safeSceneMaterialIndex(scene, baseMaterialIndex + materialType);

  TerrainMaterialEntry entry = SHIO_ARRAY_ELEM(TerrainMaterialEntryBuffer, matLayout.materialEntries, e, materialRaw);
  return safeSceneMaterialIndex(scene, entry.materialIndex);
}

// Triplanar blend weights from a surface normal (sharpened with a power of 4).
vec3 terrainTriplanarWeights(vec3 normal)
{
  vec3 w = abs(normal);
  w      = max(w, vec3(0.0001));
  w      = pow(w, vec3(4.0));
  return w / (w.x + w.y + w.z);
}

vec2 terrainApplyUvTransform(vec2 uv, GltfTextureInfo tinfo)
{
#ifndef USE_SIMPLE_GLTF_MATERIAL
  return vec2(vec3(uv, 1.0) * tinfo.uvTransform);
#else
  return uv;
#endif
}

#ifdef TERRAIN_NORMAL_MAP
// Two-channel (XZ) terrain normal map -> unit normal, Y reconstructed.
vec3 terrainDecodeNormalMap(vec2 uv)
{
  vec2  nxz = texture(TERRAIN_NORMAL_MAP, uv).rg * 2.0 - 1.0;
  float ny  = sqrt(max(1.0 - nxz.x * nxz.x - nxz.y * nxz.y, 0.0));
  return normalize(vec3(nxz.x, ny, nxz.y));
}
#endif  // TERRAIN_NORMAL_MAP

// Unit normal from the slopes dh/dx and dh/dz of a Y-up height field.  The
// un-normalized vector has y = 1, so the result always points up.
vec3 terrainNormalFromHeightGradient(float dHdX, float dHdZ)
{
  return normalize(vec3(-dHdX, 1.0, -dHdZ));
}

#ifdef TERRAIN_HEIGHT_MAP
// Unit normal of the base heightmap at texture coordinate `uv`, by central
// differences one texel apart on each axis.  The step is fixed on purpose: the
// tessellator displaces along this normal (terrainNormalFromHeightAtWorldPos)
// and the RT hit shaders rebuild that surface from the same heightmap
// (terrainNormalFromDisplacedHeightWorldMulti); a different step on either
// side and the reconstructed shape stops matching the geometry being shaded.
// `physicalToTexture` maps world XZ meters to uv, so texel / physicalToTexture
// is the step in meters.
vec3 terrainHeightmapNormal(vec2 uv, vec2 physicalToTexture, float heightScale)
{
  vec2 texel = vec2(1.0) / vec2(textureSize(TERRAIN_HEIGHT_MAP, 0));
  vec2 uvDx  = vec2(texel.x, 0.0);
  vec2 uvDy  = vec2(0.0, texel.y);

  float hL = heightScale * texture(TERRAIN_HEIGHT_MAP, uv - uvDx).r;
  float hR = heightScale * texture(TERRAIN_HEIGHT_MAP, uv + uvDx).r;
  float hD = heightScale * texture(TERRAIN_HEIGHT_MAP, uv - uvDy).r;
  float hU = heightScale * texture(TERRAIN_HEIGHT_MAP, uv + uvDy).r;

  float worldStepX = texel.x / max(physicalToTexture.x, 1e-6);
  float worldStepZ = texel.y / max(physicalToTexture.y, 1e-6);

  float dHdX = (hR - hL) / max(2.0 * worldStepX, 1e-6);
  float dHdZ = (hU - hD) / max(2.0 * worldStepZ, 1e-6);
  return terrainNormalFromHeightGradient(dHdX, dHdZ);
}
#endif  // TERRAIN_HEIGHT_MAP

#ifdef TERRAIN_MATERIAL_MAP
// Terrain types of the four material-map texels the displacement blends
// between at `uv` (base, +X, +Y, diagonal; clamped to the map), with the
// bilinear fraction across them.
uvec4 terrainMaterialQuadTypes(vec2 uv, out vec2 fracUV)
{
  ivec2 texSize   = textureSize(TERRAIN_MATERIAL_MAP, 0);
  vec2  uvTex     = uv * vec2(texSize);
  ivec2 baseCoord = clamp(ivec2(floor(uvTex)), ivec2(0), texSize - ivec2(1));
  ivec2 coordPosX = clamp(baseCoord + ivec2(1, 0), ivec2(0), texSize - ivec2(1));
  ivec2 coordPosY = clamp(baseCoord + ivec2(0, 1), ivec2(0), texSize - ivec2(1));
  ivec2 coordDiag = clamp(baseCoord + ivec2(1, 1), ivec2(0), texSize - ivec2(1));
  fracUV          = fract(uvTex);

  uvec4 types = uvec4(terrainDecodeType(texelFetch(TERRAIN_MATERIAL_MAP, baseCoord, 0).r),
                      terrainDecodeType(texelFetch(TERRAIN_MATERIAL_MAP, coordPosX, 0).r),
                      terrainDecodeType(texelFetch(TERRAIN_MATERIAL_MAP, coordPosY, 0).r),
                      terrainDecodeType(texelFetch(TERRAIN_MATERIAL_MAP, coordDiag, 0).r));
  return min(types, uvec4(TERRAIN_TYPE_COUNT - 1));
}
#endif  // TERRAIN_MATERIAL_MAP

#endif  // TERRAIN_MATERIAL_UTILS_H
