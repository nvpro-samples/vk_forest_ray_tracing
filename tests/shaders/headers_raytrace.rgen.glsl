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

// Compile-only check of the ray-tracing prelude and the headers that need its
// globals (RTB, FRAME_INFO, SKY_INFO, LIGHT_GRID_CONFIG, pc): one symbol per
// header touched from a raygen. The light closest hit and the miss stage live
// in headers_raytrace_lights.rchit.glsl / headers_raytrace.rmiss.glsl.
//   glslangValidator --target-env vulkan1.3 -Ishaders -Invpro_core2 tests/shaders/headers_raytrace.rgen.glsl
#version 460
#extension GL_GOOGLE_include_directive : enable

#include "renderer/raytrace_common.h"
#include "renderer/raytrace_utils.h"
#include "renderer/sky_env_map.h"
#include "renderer/cloud_density.h"
#include "renderer/shadow_terminator.h"

// light_sampling.h expects the raygen's shadow-ray helper in scope.
bool shadowRayVisibleSurface(vec3 P, vec3 N, uint32_t surfaceFlags, vec3 dir, float dist)
{
  return true;
}
#include "scene/light_sampling.h"

layout(location = 0) rayPayloadEXT HitPayload payload;
layout(location = 1) rayPayloadEXT MinimalHitPayload minimal;

void main()
{
  uvec2     launchId = gl_LaunchIDEXT.xy;
  vec2      ndc      = (vec2(launchId) + 0.5) / vec2(gl_LaunchSizeEXT.xy) * 2.0 - 1.0;
  CameraRay cam      = makeCameraRay(ndc);

  payload = initPayload();
  traceRayEXT(accelerationStructureEXT(RTB.tlasAddress), gl_RayFlagsNoneEXT, rtCullMaskPrimary(), 0, 0, 0, cam.origin,
              cam.tMin, cam.direction, cam.tMax, 0);
  updatePixelCounter(payload.hitState.instanceId);
  publishTouchedPartitionCounts();

  // Material + BSDF through the bindless slot table.
  Scene             scene = SHIO_FIELD(SceneBuffer, pc.scene, s);
  GltfShadeMaterial gltf =
      SHIO_ARRAY_ELEM(MaterialBuffer, scene.materials, m, safeSceneMaterialIndex(scene, payload.hitState.materialIndex));
  MeshState mesh;
  mesh.N     = payload.hitState.nrm;
  mesh.T     = payload.hitState.tan;
  mesh.B     = f16vec3(cross(vec3(mesh.N), vec3(mesh.T)));
  mesh.Ng    = payload.hitState.geonrm;
  mesh.tc[0] = payload.hitState.texCoord;
  PbrMaterial mat = evaluateMaterial(gltf, mesh, vec4(0, 0, 0, 0));
  float pdf;
  vec3  bsdf = evaluateBsdf(-cam.direction, SKY_INFO.sunDirection, mat, pdf);

  uint32_t seed  = xxhash32(uvec3(launchId, pc.frameIndex));
  vec3     local = vec3(0, 0, 0);
  sampleGridLightsWithBudget(payload.hitState.pos, vec3(mesh.Ng), payload.hitState.surfaceFlags, -cam.direction, mat, seed, local,
                             pc.shadowRayBudget, true, vec3(1, 1, 1), 0.5);

  // Sky, clouds, haze.
  vec3  sky   = rtSampleSkyEnv(cam.direction) + texture(SKY_ENV_MAP, directionToLatLong(cam.direction)).rgb;
  float resT  = -1.0;
  vec4  cloud = renderVolumetricClouds(cam.origin, cam.direction, cam.tMin, cam.tMax, resT, sky);
  float cloudT;
  vec4  cloudOcclusion = approxCloudOcclusion(cam.origin, cam.direction, payload.hitState.hitT, cloudT);
  vec3  shaded = applyAtmosphericScatteringBehindCloud(bsdf + local, cam.origin, cam.direction, payload.hitState.hitT,
                                                       SKY_INFO.sunDirection, sky, cloudOcclusion);
  shaded *= cloudAtmosphericAttenuationFast(payload.hitState.pos, SKY_INFO.sunDirection, 10000.0);
  shaded += uintToColor(payload.hitState.instanceId) * float(isMousePixel());

  // Terrain / sky slot pairs through the heap-synthesized samplers.
  vec2 uv = payload.hitState.pos.xz * pc.terrainPhysicalToTexture;
  shaded += texture(TERRAIN_HEIGHT_MAP, uv).xxx * pc.terrainHeightScale;
  shaded += textureGather(TERRAIN_HEIGHT_MAP, uv).xyz + textureLod(TERRAIN_ALBEDO_MAP, uv, 0.0).rgb
            + texture(TERRAIN_NORMAL_MAP, uv).rgb + texture(WATER_SURFACE_HEIGHT_MAP, uv).rgb;
  ivec2 matSize = textureSize(TERRAIN_MATERIAL_MAP, 0);
  uint  matRaw  = texelFetch(TERRAIN_MATERIAL_MAP, ivec2(uv * vec2(matSize)), 0).r;
  shaded += float(matRaw + textureQueryLevels(TERRAIN_ALBEDO_MAP) + textureSize(TERRAIN_HEIGHT_MAP, 0).x);
  shaded += safeOffsetRay(payload.hitState.pos, vec3(payload.hitState.geonrm)) * float(skyImportanceCellIndex(cam.direction));

  // G-buffer writes through the RT image slots.
  imageStore(RT_IMAGE, ivec2(launchId), vec4(shaded + cloud.rgb, encodeAtmosphereDistance(resT)));
  imageStore(RT_IMAGE_AO, ivec2(launchId), vec4(shaded, 1.0));
  imageStore(RT_IMAGE_DEPTH, ivec2(launchId), vec4(payload.hitState.hitT));
  imageStore(RT_IMAGE_NORMAL_ROUGHNESS, ivec2(launchId), vec4(vec3(mat.N), float(mat.roughness.x)));
  imageStore(RT_IMAGE_MOTION_VECTOR, ivec2(launchId), vec4(payload.hitState.worldspaceMotion.xy, 0, 0));

  minimal.barycentrics = vec2(0, 0);
  traceRayEXT(accelerationStructureEXT(RTB.tlasAddress), gl_RayFlagsTerminateOnFirstHitEXT, rtCullMaskShadow(), 0, 0, 0,
              cam.origin, cam.tMin, cam.direction, cam.tMax, 1);
  SHIO_FIELD(TerrainShaderOutputBuffer, pc.readback, s).debugF = minimal.barycentrics.x;
}
