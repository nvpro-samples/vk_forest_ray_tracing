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

// RT pass:    auxiliary debug visualization (RayTracingPipeline::eAuxBuffers
//             in src/renderer/ray_tracing_pipeline.cpp).
// Payload:    HitPayload with FOREST_AUX_SHADER defined → adds
//             color / primary / primaryHitId fields (see payload.h).
//             rchit/rmiss in this pass MUST also be compiled with
//             FOREST_AUX_SHADER, otherwise the payload struct mismatches
//             and SPIR-V validation fails at pipeline create.
// SBT routing: this shader is StageIndices::eRaygen of the eAuxBuffers SBT.
//             Hit-group selection on the TLAS instance:
//               0 = generic geometry  -> raytrace_aux.rchit.glsl
//               1 = terrain           -> raytrace_aux_terrain.rchit.glsl
//               2 = light spheres     -> raytrace_aux_lights.rchit.glsl
//             Misses go to raytrace_aux.rmiss.glsl (missIndex = 0).
//
// Drives FrameInfo.modeFlags-based debug views (wireframe, instance / BLAS /
// partition IDs, partition occupancy, cost heatmap, LODs, animated and updated
// instances). The
// path-traced render is raytrace_beauty_gi.rgen.glsl; the cheap barycentric
// probe is raytrace_minimal.rgen.glsl.
#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
#define FOREST_AUX_SHADER
#include "renderer/raytrace_common.h"

layout(location = 0) rayPayloadEXT HitPayload payload;
#include "renderer/raytrace_utils.h"

#include "misc_utils.h"

// ID -> hue for the instance / geometry ID views; this raygen writes the final
// color.
vec3 instanceOrGeometryColor(uint32_t id)
{
  return HsbToRgb(vec3((wangHash(id) & 31u) / 32.0, 1.0, 1.0));
}

void shadePrimaryAuxData()
{
  Scene scene = SHIO_FIELD(SceneBuffer, pc.scene, s);

  if(FRAME_INFO.modeFlags == MODE_WIREFRAME)
  {
    return;
  }

  HitState hit        = payload.hitState;
  uint32_t instanceID = hit.instanceId;
  payload.color.xyz   = vec3(hit.nrm.y * 0.5 + 0.5);

  PerInstanceIndexMetadata instanceIndexInfo =
      SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, i, instanceID);

  bool showTouchedPartitions = (pc.showUpdates != 0) || (FRAME_INFO.modeFlags == MODE_ANIMATED_INSTANCE);
  if(showTouchedPartitions && pc.touchedPartitionsWritten != 0 && pc.touchedPartitionsUpdated != 0)
  {
    uint32_t partitionIndex =
        instanceMetadataPartitionIndex(instanceIndexInfo.partitionIndex_flags, instanceIndexInfo.instanceWriteIndex_lod);
    payload.color.xyz       = vec3(hit.nrm.y * 0.5 + 0.5);
    payload.primary.xyz     = vec3(1);
    payload.primaryHitId    = instanceID;
    payload.hitState.ao     = float16_t(1.0f);

    uint32_t instancePlantIndex_updated = instanceIndexInfo.instanceForestPlantIndex_updated;
    bool     plantIsAnimated            = (instancePlantIndex_updated & 0x80000000) != 0;

    if(plantIsAnimated)
    {
      payload.color.xyz *= vec3(1, 0.1, 0.1);
    }
    // Light spheres store a light index in this field; the bound keeps their
    // lookups inside the partitionCount + 2 touched-partition buffers.
    else if(partitionIndex != INSTANCE_PARTITION_GLOBAL && partitionIndex < pc.partitionCount + 2u)
    {
      uint32_t timestampWritten = SHIO_ARRAY_ELEM(U32Buffer, pc.touchedPartitionsWritten, d, partitionIndex);
      uint32_t timestampUpdated = SHIO_ARRAY_ELEM(U32Buffer, pc.touchedPartitionsUpdated, d, partitionIndex);
      if(timestampWritten == pc.frameIndex)
      {
        payload.color.xyz *= vec3(1, 1, 0.1);
      }
      if(timestampUpdated == pc.frameIndex)
      {
        payload.color.xyz *= vec3(1, 1, 0.1);
      }
    }
    return;
  }

  if(FRAME_INFO.modeFlags == MODE_LODS)
  {
    uint32_t lod         = instanceIndexInfo.instanceWriteIndex_lod >> 24;
    payload.color.xyz    = vec3(hit.nrm.y * 0.5 + 0.5);
    payload.primary.xyz  = vec3(1);
    payload.primaryHitId = instanceID;
    payload.hitState.ao  = float16_t(1.0f);

    switch(uint32_t(lod))
    {
      case 0:
        payload.color.xyz *= vec3(1, 0.1, 0.1);
        break;
      case 1:
        payload.color.xyz *= vec3(0.1, 1, 0.1);
        break;
      case 2:
        payload.color.xyz *= vec3(0.1, 0.1, 1);
        break;
      case 3:
        payload.color.xyz *= vec3(1, 0.55, 0.1);
        break;
      case 4:
        payload.color.xyz *= vec3(1, 0.1, 1);
        break;
      case 5:
        payload.color.xyz *= vec3(0.1, 1, 1);
        break;
      case 6:
        payload.color.xyz *= vec3(1, 1, 0.1);
        break;
      case INSTANCE_LOD_TERRAIN_OR_LIGHT:
        payload.color.xyz = vec3(0.1f);
        break;
      default:
        payload.color.xyz *= uintToColor(lod);
        break;
    }
    return;
  }

  if(FRAME_INFO.modeFlags == MODE_GEOMETRY_ID)
  {
    // In that mode materialIndex carries the geometry ID (see raytrace_aux.rchit.glsl)
    payload.primaryHitId = payload.hitState.materialIndex;
    return;
  }


  // Basic primary hit shading

  payload.primary.xyz  = vec3(1);
  payload.primaryHitId = instanceID;
  payload.hitState.ao  = float16_t(1.f);

  if(FRAME_INFO.modeFlags == MODE_PARTITION_ID)
  {
    uint32_t partitionIndex =
        instanceMetadataPartitionIndex(instanceIndexInfo.partitionIndex_flags, instanceIndexInfo.instanceWriteIndex_lod);

    // Color the terrain using the zone partition index so the result is easier to read.
    if(hit.surfaceFlags == HIT_FLAG_TERRAIN)
    {
      uint32_t leafZoneIndex = getLeafZoneIndex(scene.sceneSize, hit.pos);
      partitionIndex = SHIO_ARRAY_ELEM(ZonePartitionInfoBuffer, scene.zonePartitionInfo, o, leafZoneIndex).partitionIndex;
    }

    // Light spheres keep a light index in the partition field; they live in
    // the global partition.
    if((hit.surfaceFlags & HIT_FLAG_EMISSIVE_LIGHT) != 0u)
      partitionIndex = INSTANCE_PARTITION_GLOBAL;

    vec3 partitionColor = uintToColor(partitionIndex);
    payload.color.xyz *= partitionColor;
  }
  if(FRAME_INFO.modeFlags == MODE_PARTITION_HEATMAP)
  {
    // A light hit's materialIndex is its light material, not a zone count.
    uint32_t instanceCount = (hit.surfaceFlags & HIT_FLAG_EMISSIVE_LIGHT) != 0u ? ~0u : payload.hitState.materialIndex;
    float    occupancy     = float(instanceCount) / float(ZONES_MAX_INSTANCES);

    vec3 partitionHeat = HsbToRgb(vec3(mix(0.65, 0.02, smoothstep(0.0, 1.0, float(occupancy * 0.5f))), 1.0, 1.));
    // ~0u: no partition (unassigned zone or a hit without zone data), drawn dark.
    payload.color.xyz = instanceCount == ~0u ? vec3(0.1) : partitionHeat;
  }
}


void tracePath(vec3  rayOrigin,     // ray origin
               float tMin,          // ray min range
               vec3  rayDirection,  // ray direction
               float tMax           // ray max range
)
{


  uint32_t rayFlags = 0;

  traceRayEXT(accelerationStructureEXT(RTB.tlasAddress),  // acceleration structure
              rayFlags,                                   // rayFlags
              rtCullMaskPrimary(),                        // cullMask
              0,                                          // sbtRecordOffset
              0,                                          // sbtRecordStride
              0,                                          // missIndex
              rayOrigin,                                  // ray origin
              tMin,                                       // ray min range
              rayDirection,                               // ray direction
              tMax,                                       // ray max range
              0                                           // payload (location = 0)
  );


  HitState hit = payload.hitState;
  writeMousePick(hit);

  if(hit.instanceId == MISS_INSTANCE_ID)
  {
    return;
  }

  updatePixelCounter(hit.instanceId);

  shadePrimaryAuxData();
}


void main()
{
  vec3     result       = vec3(0.f);
  vec3     aoResult     = vec3(0.f);
  uint32_t primaryHitId = ~0u;

  // Display color for INSTANCE_ID / GEOMETRY_ID / HEATMAP_1, averaged over the pc.spp samples
  vec3  displayResult   = vec3(0.f);
  float aoAccum         = 0.f;  // AO accumulated over sub-samples for alpha channel
  bool  useDisplayAccum = (FRAME_INFO.modeFlags == MODE_INSTANCE_ID || FRAME_INFO.modeFlags == MODE_GEOMETRY_ID
                           || FRAME_INFO.modeFlags == MODE_HEATMAP_1);

  publishTouchedPartitionCounts();

  // Sub-pixel samples per axis.
  const uint32_t samplesPerAxis = max(pc.spp, 1u);

  for(uint32_t y = 0; y < samplesPerAxis; y++)
  {
    for(uint32_t x = 0; x < samplesPerAxis; x++)
    {
      payload    = initPayload();
      vec2 delta = vec2(float(x + 1) / float(samplesPerAxis + 1), float(y + 1) / float(samplesPerAxis + 1));

      const vec2 inUV = (vec2(gl_LaunchIDEXT.xy) + delta) / vec2(gl_LaunchSizeEXT.xy);

      const vec2      d   = inUV * 2.0 - 1.0;
      const CameraRay ray = makeCameraRay(d);

      vec3 rayOrigin    = ray.origin;
      vec3 rayDirection = ray.direction;

      const float tMin = ray.tMin;
      float       tMax = ray.tMax;

      uint64_t clockStart = 0, clockEnd = 0;
      if(FRAME_INFO.modeFlags == MODE_HEATMAP_1)
        clockStart = clockARB();

      tracePath(rayOrigin, tMin, rayDirection, tMax);

      if(FRAME_INFO.modeFlags == MODE_HEATMAP_1)
        clockEnd = clockARB();

      uint64_t clockDuration = clockEnd - clockStart;

      result += payload.color.xyz;
      aoResult += payload.primary.xyz;
      aoAccum += float(payload.hitState.ao);
      primaryHitId = payload.primaryHitId;

      if(useDisplayAccum)
      {
        vec3 displayColor;
        if(FRAME_INFO.modeFlags == MODE_INSTANCE_ID)
        {
          displayColor = payload.color.xyz * instanceOrGeometryColor(payload.primaryHitId);
        }
        else if(FRAME_INFO.modeFlags == MODE_GEOMETRY_ID)
        {
          displayColor = payload.color.xyz * instanceOrGeometryColor(payload.hitState.materialIndex);
        }
        else  // MODE_HEATMAP_1
        {
          float clockNorm    = float(clockDuration) / float(1 << 20);
          float scaled       = clockNorm * pc.heatMapScaling;
          vec3  heatmapColor = HsbToRgb(vec3(mix(0.65, 0.02, smoothstep(0.0, 1.0, scaled)), 1.0, 1.0));
          displayColor       = mix(payload.color.xyz, heatmapColor, 0.5);
        }
        displayResult += displayColor;
      }
    }
  }
  float numSamples = float(samplesPerAxis * samplesPerAxis);
  result /= numSamples;
  aoResult /= numSamples;
  aoAccum /= numSamples;
  if(useDisplayAccum)
    displayResult /= numSamples;

  vec3  outColor = useDisplayAccum ? displayResult : result;
  float outAo    = aoAccum;

  // Temporal accumulation (same scheme as fog_apply.comp.glsl). Every frame
  // traces the pixel center, so it only averages frame-to-frame noise such as
  // the heat-map clock; it does not anti-alias.
  if(pc.useAccumulation != 0u && pc.progressiveRenderIndex > 0u)
  {
    vec3 previousColor = imageLoad(RT_IMAGE_AO, ivec2(gl_LaunchIDEXT.xy)).xyz;
    outColor = (previousColor * float(pc.progressiveRenderIndex - 1u) + outColor) / float(pc.progressiveRenderIndex);
  }

  // Always write accumulated/current result to image for compositing
  imageStore(RT_IMAGE, ivec2(gl_LaunchIDEXT.xy), vec4(outColor, outAo));

  if(pc.useAccumulation == 0u)
  {
    float hitId = (primaryHitId & 0xFF) / 255.f;
    imageStore(RT_IMAGE_AO, ivec2(gl_LaunchIDEXT.xy), vec4(aoResult, hitId));
  }
  else
  {
    // Store the accumulated result in imageAO for the next frame's blend.
    imageStore(RT_IMAGE_AO, ivec2(gl_LaunchIDEXT.xy), vec4(outColor, outAo));
  }
}
