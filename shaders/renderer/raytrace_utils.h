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

// Small helpers for the RT shaders: a debug-color hash, the pixel footprint,
// the per-launch bookkeeping the beauty and aux raygens share (visibility pixel
// counters, the partition-statistics readback and the mouse-pick pixel test) and
// the partition-heatmap lookup of the aux closest hits. Requires
// raytrace_common.h (pc, FRAME_INFO, the scene buffer types) to be included
// first; wangHash comes from misc_utils.h.
#ifndef RAYTRACE_UTILS_H
#define RAYTRACE_UTILS_H

#include "misc_utils.h"

#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38F
#endif

vec3 uintToColor(uint32_t cellId)
{
  cellId     = wangHash(cellId);
  uint32_t r = cellId & 0xFF;
  uint32_t g = (cellId >> 8) & 0xFF;
  uint32_t b = (cellId >> 16) & 0xFF;
  return vec3(float(r) / 255.0, float(g) / 255.0, float(b) / 255.0);
}

// Angle one render pixel subtends at the view center, 2 tan(fov/2) / height.
// abs(): the projection flips Y, so projInv[1][1] is negative.
float rtPixelAngle()
{
  return 2.0 * abs(FRAME_INFO.projInv[1][1]) / max(FRAME_INFO.viewportf.y, 1.0);
}

// World-space pixel footprint at hit distance `hitT`, for texture LOD.
// Bounce rays (no previous position needed) shift the mip by ~4 for cheaper
// sampling.
float textureWorldFootprintAtHit(float hitT, bool needPreviousPosition)
{
  float pixelAngle = rtPixelAngle();
  if(!needPreviousPosition)
    pixelAngle *= 16.0;
  return hitT * pixelAngle;
}

// Visibility-driven partition update: on a quarter-rate pixel grid, bump the
// per-instance pixel counter of the primary hit (and of the first bounce hit in
// the beauty raygen) so the CPU can tell which
// instances are on screen (LIGHTING_FLAG_PIXEL_COUNTERS). Saturates at
// PIXEL_COUNTER_SAFE_MAX.
void updatePixelCounter(uint32_t instanceID)
{
  Scene scene = SHIO_FIELD(SceneBuffer, pc.scene, s);
  if((pc.lightingFlags & LIGHTING_FLAG_PIXEL_COUNTERS) != 0u && gl_LaunchIDEXT.x % 2 == 0 && gl_LaunchIDEXT.y % 2 == 0)
  {
    uint32_t packed = SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, i, instanceID).packedPixelCounters;
    if(getPixelCounterCurrent(packed) < PIXEL_COUNTER_SAFE_MAX)
    {
      atomicAdd(SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, i, instanceID).packedPixelCounters, 4);
    }
  }
}

// One launch per frame (pixel 0,0) copies this frame's touched-partition
// counts into the readback so the UI can display them.
void publishTouchedPartitionCounts()
{
  if(gl_LaunchIDEXT.xy == ivec2(0))
  {
    SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).touchedPartitionsWritten =
        SHIO_ARRAY_ELEM(U32Buffer, pc.touchedPartitionsWritten, d, pc.partitionCount + 1);
    SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).touchedPartitionsUpdated =
        SHIO_ARRAY_ELEM(U32Buffer, pc.touchedPartitionsUpdated, d, pc.partitionCount + 1);
  }
}

// MODE_PARTITION_HEATMAP payload of the aux closest hits: the instance count of
// the zone the partition under `pos` maps to, or ~0u when there is none. An
// unassigned zone has no partition, and a stale partition may point past the
// zone table.
uint32_t partitionHeatmapInstanceCount(Scene scene, vec3 pos)
{
  uint32_t leafZoneIndex = getLeafZoneIndex(scene.sceneSize, pos);
  uint32_t partitionIndex = SHIO_ARRAY_ELEM(ZonePartitionInfoBuffer, scene.zonePartitionInfo, o, leafZoneIndex).partitionIndex;
  if(partitionIndex == ~0u)
    return ~0u;
  uint32_t zoneIndex = SHIO_ARRAY_ELEM(U32Buffer, scene.zonePerPartition, d, partitionIndex);
  if(zoneIndex >= getTotalZoneCount())
    return ~0u;
  return SHIO_ARRAY_ELEM(U32Buffer, scene.instanceZoneCounters, d, zoneIndex);
}

// True for the launch under the mouse cursor, which owns the pick readback
// (TerrainShaderOutput::hitPosition / hasHit).
bool isMousePixel()
{
  return (int32_t(gl_LaunchIDEXT.x) - int32_t(pc.mouseX)) == 0 && (int32_t(gl_LaunchIDEXT.y) - int32_t(pc.mouseY)) == 0;
}

// Alt+click readback of the primary hit under the cursor: position, instance,
// forest plant (~0u for any other instance kind) and the terrain material
// authored there. Called by the beauty and aux raygens, on hits and misses.
void writeMousePick(HitState hit)
{
  if(!isMousePixel())
    return;
  if(hit.instanceId == MISS_INSTANCE_ID)
  {
    SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).hasHit                 = 0;
    SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).pickInstanceId         = ~0u;
    SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).pickForestPlantIndex   = ~0u;
    SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).pickTerrainMaterialRaw = ~0u;
    return;
  }

  Scene scene                                                          = SHIO_FIELD(SceneBuffer, pc.scene, s);
  SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).hitPosition    = hit.pos;
  SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).hasHit         = 1;
  SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).pickInstanceId = hit.instanceId;
  // Bit 31 is the update flag; the remaining 0x7FFFFFFF is the "not a plant" value.
  const uint32_t plant =
      SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, i, hit.instanceId).instanceForestPlantIndex_updated
      & 0x7FFFFFFFu;
  SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).pickForestPlantIndex = plant == 0x7FFFFFFFu ? ~0u : plant;

  // Point-sampled, not the stochastic lookup the shading uses: this answers
  // "which material is authored here", not "which one this pixel drew".
  uint32_t pickedMat = ~0u;
  if((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u)
  {
    vec2 muv  = (hit.pos.xz - pc.terrainInstanceOffset) * pc.terrainPhysicalToTexture;
    muv       = clamp(muv, vec2(0.0), vec2(1.0));
    ivec2 mts = textureSize(TERRAIN_MATERIAL_MAP, 0);
    ivec2 mc  = clamp(ivec2(muv * vec2(mts)), ivec2(0), mts - ivec2(1));
    pickedMat = texelFetch(TERRAIN_MATERIAL_MAP, mc, 0).r;
  }
  SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).pickTerrainMaterialRaw = pickedMat;
}


#endif
