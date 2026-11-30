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

// Compile-only check of the shared shader headers a compute shader can
// include: misc_utils.h, the nvvkhl/ shading helpers, the scene and renderer
// shader I/O headers and the fog / froxel helpers. One symbol per header is
// touched.
//   glslangValidator --target-env vulkan1.3 -Ishaders -Invpro_core2 tests/shaders/headers_shared.comp.glsl
//
// GLSL has no sizeof, so the struct byte sizes the HLSL twin pins with
// _Static_assert are checked on the C++ side in tests/vk_backend_test.cpp.
#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_nonuniform_qualifier : enable

#include "misc_utils.h"
#include "shaderio_core.h"
#include "heap_resources.h"
#include "nvvkhl/shaders/constants.h"
#include "nvvkhl/shaders/random.h"
#include "nvvkhl/shaders/func.h"
#include "nvvkhl/shaders/ggx.h"
#include "nvvkhl/shaders/bsdf_structs.h"
#include "nvvkhl/shaders/pbr_mat_struct.h"
#include "nvvkhl/shaders/dh_scn_desc.h"
#include "nvvkhl/shaders/bsdf_functions.h"
#include "nvvkhl/shaders/dh_sky.h"
#include "nvvkhl/shaders/dh_tonemap.h"
#include "scene/scene_shaderio.h"
#include "scene/light_shaderio.h"
#include "scene/wind_grid.h"
#include "scene/player_wake_shaderio.h"
#include "renderer/render_shaderio.h"
#include "renderer/froxel_shaderio.h"
#include "renderer/payload.h"
#include "renderer/sky_env_map.h"
#include "renderer/haze_guide.h"
#include "renderer/shadow_terminator.h"

struct HeadersPushData
{
  uint64_t froxelConfig;  // FroxelConfig
  uint64_t skyParams;     // PhysicalSkyParameters
  uint64_t scene;         // Scene
  uint64_t outAddress;    // vec4 array
  uint32_t texSlot;
  uint32_t samSlot;
  uint32_t noiseTexSlot;
  uint32_t noiseSamSlot;
};

layout(push_constant, scalar) uniform HeadersPushData_
{
  HeadersPushData pc;
};

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer Vec4Buffer
{
  vec4 d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer FroxelConfigBuf
{
  FroxelConfig froxelConfig;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer SkyInfoBuf
{
  PhysicalSkyParameters skyInfo;
};

// The fog integrator's context, as the fog march provides it.
#define FROXEL_CONFIG SHIO_FIELD(FroxelConfigBuf, pc.froxelConfig, froxelConfig)
#define SKY_INFO SHIO_FIELD(SkyInfoBuf, pc.skyParams, skyInfo)
#define HEADERS_TEST_SAMPLER_2D sampler2D(heapTextures2D[nonuniformEXT(pc.texSlot)], heapSamplers[nonuniformEXT(pc.samSlot)])
#define HEADERS_TEST_SAMPLER_3D sampler3D(heapTextures3D[nonuniformEXT(pc.noiseTexSlot)], heapSamplers[nonuniformEXT(pc.noiseSamSlot)])
#define TEXTURE_NOISE_SAMPLE(_uvw) texture(HEADERS_TEST_SAMPLER_3D, _uvw)
#define FROXEL_SAMPLE_HEIGHTMAP_FOR_DUST(_uv) HEAP_TEX_SAMPLE_2D(pc.texSlot, pc.samSlot, _uv)
bool shadowRayVisibleVolume(vec3 pos, vec3 dir, float tMax)
{
  return true;
}
#define FROXEL_LOCAL_LIGHT_VISIBLE(_pos, _dir, _tmax) shadowRayVisibleVolume(_pos, _dir, _tmax)
#include "renderer/texture_noise.h"
#include "renderer/froxel_sampling.h"
#include "renderer/fog_common.h"
#include "renderer/fog_march_segment.h"
// Material evaluation reaches textures through the pushed (image, sampler) pair.
#define MAT_EVAL_TEXTURE(idx) HEADERS_TEST_SAMPLER_2D
#define STOCHASTIC_HASH_USE_NOISE_TEXTURE 0
#include "nvvkhl/shaders/pbr_mat_eval.h"

void main()
{
  uint  idx  = gl_GlobalInvocationID.x;
  uint  seed = xxhash32(uvec3(idx, 1u, 2u));
  float acc  = rand(seed);

  // nvvkhl/: material evaluation, BSDF sampling, sky, tone mapping.
  GltfShadeMaterial gltf = defaultGltfMaterial();
  MeshState         mesh;
  mesh.N     = f16vec3(0, 0, 1);
  mesh.T     = f16vec3(1, 0, 0);
  mesh.B     = f16vec3(0, 1, 0);
  mesh.Ng    = mesh.N;
  mesh.tc[0] = vec2(0.5, 0.5);
  PbrMaterial mat = evaluateMaterial(gltf, mesh, vec4(0, 0, 0, 0));
  BsdfSampleData sd;
  sd.k1 = vec3(0, 0, 1);
  sd.xi = vec3(rand(seed), rand(seed), rand(seed));
  bsdfSample(sd, mat);
  BsdfEvaluateData ed;
  ed.k1 = sd.k1;
  ed.k2 = sd.k2;
  ed.xi = sd.xi;
  bsdfEvaluate(ed, mat);
  vec3  tint              = mat.baseColor;
  float lobes[LOBE_COUNT] = computeLobeWeights(mat, 0.5, tint);
  acc += lobes[LOBE_DIFFUSE_REFLECTION] + luminance(ed.bsdf_diffuse) + thin_film_factor(0.5, 1.3, 1.5, 1.0, 0.7).x;

  SkySamplingResult skySample = samplePhysicalSky(SKY_INFO, vec2(0.3, 0.6), vec3(0, 1, 0));
  // glslang rejects a synthesized sampler as a function argument, so the
  // sampler-taking helpers (sampleSkyEnvironmentMap, sampleBlur) are
  // expanded at the texture call like the RT prelude does.
  vec3 sky = evalPhysicalSky(SKY_INFO, skySample.direction)
             + texture(HEADERS_TEST_SAMPLER_2D, directionToLatLong(vec3(0, 1, 0))).rgb;
  sky += applyTonemap(defaultTonemapper(), sky, vec2(0.5, 0.5)) + tonemapAgX(sky)
         + textureLod(HEADERS_TEST_SAMPLER_2D, vec2(0.5, 0.5), 1.0).rgb;

  // scene: packing helpers, zones, buffer references.
  Scene         scene   = SHIO_FIELD(SceneBuffer, pc.scene, s);
  Geometry      geom    = SHIO_ARRAY_ELEM(GeometryBuffer, scene.geometries, g, 0u);
  uint32_t      packedN = compress_unit_vec(decompress_unit_vec(geom.triangleCount));
  OmmSparseData sparse  = encodeOmmSparseData(vec2(0.5, 0.5), vec3(0, 0, 1), 1.0, 2u);
  vec2          uv;
  vec3          nrm;
  float         ao;
  uint          matOffset;
  decodeOmmSparseData(sparse, uv, nrm, ao, matOffset);
  PerInstanceIndexMetadata removal = makeRemovalMetadata(INSTANCE_LOD_REMOVED << 24);
  uint zone = getParentZoneIndex(getChildZoneIndices(getLeafZoneIndex(scene.sceneSize, vec3(acc, 0, acc))).x);
  acc += float(packedN + matOffset + zone + removal.packedPixelCounters + safeSceneMaterialIndex(scene, 3u));

  LightRenderData light;
  light.v0 = vec4(0, 1, 0, uintBitsToFloat(packHalf2x16(vec2(10.0, 0.2))));
  light.v1 = uvec4(0x00FFFFFFu, floatBitsToUint(2.0), compress_unit_vec(vec3(0, -1, 0)), TERRAIN_LIGHT_TORCH);
  uvec2 cell = getLightGridCell(vec2(acc, acc), vec2(1000, 1000), uvec2(10, 10));
  acc += lightEffectiveRange(light) * lightSpotConeFalloff(light, vec3(0, 1, 0))
         + float(cell.x + windGridCellIndex(ivec2(cell), uvec2(16, 16)));

  PlayerWakePoint wp;
  wp.position   = vec3(0, 1, 0);
  wp.radius     = 0.5;
  wp.motion     = vec3(1, 0, 0);
  wp.speed      = 2.0;
  wp.age        = 0.1;
  wp.halfHeight = 1.0;
  PlayerWakeAccumulator wake = playerWakeAccumulate(playerWakeBegin(), wp, vec3(0, 0, 0), vec3(0, 2, 0), 0.8, 2.2, 0.5);
  acc += playerWakeResolve(wake).x;

  // renderer: jitter, probes, froxels, fog, haze, sky importance, offsets.
  acc += sampleDelta(idx, jitterSequenceFromFlags(LIGHTING_FLAG_HALTON_JITTER)).x
         + cloudNoiseRatioFromFlags(cloudNoiseRatioToFlags(0.5)) + float(PLAYER_PROBE_CELLS + AIRCRAFT_PROBE_RAYS);
  HitPayload payload            = initPayload();
  payload.hitState.surfaceFlags = uint16_t(HIT_FLAG_TERRAIN);
  acc += float(payload.hitState.surfaceFlags) + getSliceDepthBounds(3u, 0.1, 1000.0, 64u).y + henyeyGreenstein(0.5, 0.3);

  vec3  rayDir  = normalize(vec3(acc, 0.2, 1.0));
  vec2  segment = fogMarchSegment(vec3(0, 10, 0), rayDir, 5000.0, false);
  float traversed;
  vec4  fog = fogIntegrate(vec3(0, 10, 0), rayDir, segment.x, segment.y, segment.y - segment.x, 32, sky, sky, false,
                           ivec2(idx, 0), idx, seed, traversed);
  acc += fog.a + fogColumnMass(vec3(0, 10, 0), rayDir, segment.x, segment.y) + traversed;
  float dustFrac;
  acc += fogMediumDensity(vec3(0, 10, 0), 0.0, vec2(0, 0), dustFrac) + adaptiveFBM(vec3(acc, acc, acc), 4, 0.01).x;
  float cachedVisibility = 1.0;
  acc += sampleDirectLightContribution(vec3(0, 10, 0), rayDir, FROXEL_CONFIG, cachedVisibility, true, vec2(0, 1)).x;

  float guide = hazeGuideFromDistance(vec3(0, 10, 0), rayDir, 2000.0, hazeCoverageRamp(0.5, 1.0));
  sky = rayleighHazeComposite(sky, rayDir, hazeDistanceFromGuide(vec3(0, 10, 0), rayDir, guide, 1.0), vec3(0, 1, 0), sky,
                              hazeTransmittanceFromGuide(guide), 0.3, 1.0);
  acc += float(skyImportanceCellIndex(skyImportanceCellDirection(idx % SKY_IMPORTANCE_LEAF_COUNT, vec2(0.5, 0.5))));
  vec3 offsetPos = safeOffsetRay(
      pointOffset(vec3(acc, 0, 0), vec3(0, 0, 0), vec3(1, 0, 0), vec3(0, 1, 0), nrm, nrm, nrm, vec3(0.3, 0.3, 0.4)), nrm);

  // misc_utils: hashes, FMA transforms, heap pair accessors.
  mat3x4 bone = multiplyAs4x4(rotationMatrix3x4(vec3(0, 1, 0), 0.5), rotationMatrix3x4(vec3(1, 0, 0), 0.25));
  vec3   q    = matrixMultiplyFma(bone, vec4(offsetPos, 1.0)) + HsbToRgb(vec3(0.1, 0.5, 0.9)) + suppressFireflies(sky, 10.0);
  acc += float(wangHash(idx)) + roundEven(q.x) + luminance709(q);
  acc += HEAP_TEX_SAMPLE_2D(pc.texSlot, pc.samSlot, uv).x + HEAP_TEX_SAMPLE_LOD_2D(pc.texSlot, pc.samSlot, uv, 1.0).y
         + float(HEAP_UTEX_SAMPLE_2D(pc.texSlot, pc.samSlot, uv).x + HEAP_UTEX_SIZE_2D(pc.texSlot, pc.samSlot).x);

  Vec4Buffer(pc.outAddress).d[idx] = vec4(sky + q, acc);
}
