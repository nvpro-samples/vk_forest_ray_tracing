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

// Shared GLSL prelude for every ray-tracing shader (rgen, rchit, rmiss).
//
// RT resource binding contract: UBO-style structures are reached from
// the pushed RtBindings address, while sampled images, storage images,
// and samplers are heap slot indices.  render_shaderio.h owns the
// `RtBindings` layout; the macros below keep shader call sites terse.
//
// Author notes for new RT shaders:
//   * Reach UBO/SSBO/image/sampler resources through the macros below;
//     do not add per-shader resource declarations.
//   * The TLAS is `accelerationStructureEXT(RTB.tlasAddress)`.
//   * Sampler-taking helper functions (e.g.
//     `sampleSkyEnvironmentMap(sampler, …)`) don't work with heap
//     bindings because glslang refuses to pass a synthesized
//     `sampler2D(...)` constructor as a function argument; use the
//     inline wrappers (`rtSampleSkyEnv` etc.) below instead.
//   * `MAT_EVAL_TEXTURE(idx)` resolves to a heap-synthesized `sampler2D`
//     using the per-texture (image, sampler) pair stored in the bindless
//     slot buffer reached through `pc.bindlessTextureSlots`.
#ifndef RAYTRACE_COMMON_H
#define RAYTRACE_COMMON_H


#ifndef __cplusplus

#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_nonuniform_qualifier : enable

#include "renderer/render_shaderio.h"
#include "scene/light_shaderio.h"
#include "renderer/payload.h"
#include "nvvkhl/shaders/random.h"
#include "nvvkhl/shaders/constants.h"
#include "shaderio_core.h"
#include "scene/scene_shaderio.h"
#include "renderer/froxel_shaderio.h"
#include "heap_resources.h"
#include "renderer/sky_env_map.h"
// dh_sky.h is included up-front because the RtSkyInfoBuf buffer_reference
// declaration below needs the PhysicalSkyParameters struct in scope.  Its
// sampler-taking sampleSkyEnvironmentMap() is unused in the RT path; RT call
// sites go through rtSampleSkyEnv() instead.
#include "nvvkhl/shaders/dh_sky.h"

// 1 = two triplanar normal scales instead of three (a third, stretched copy
// adds tilt rather than canceling it).
#define TERRAIN_TRIPLANAR_TWO_SCALE 1
// 1 = derive the terrain geometric normal from the fully displaced height field
// (material displacement shows in the lighting; heavier to compile), 0 = from
// the terrain normal map / heightmap gradients only.
#define TERRAIN_RT_DISP_NORMALS 1
// Use faster stochastic triplanar sampling (1 tap/cell).
// NOTE: 1 = nearest simplex vertex only (seams at cell edges).
//       0 = blend of the three simplex vertices (smooth, 3x the texture taps).
#define TERRAIN_TRIPLANAR_FAST_STOCHASTIC 0
// Faster displaced-normal sampling: the four corner materials are looked up once and
// their bilinear weights, taken at the center, serve all four taps.
#define TERRAIN_RT_FAST_DISP_NORMALS 1
// Snap triplanar anchor in world space (meters) on displaced vertices.
#define TERRAIN_TRIPLANAR_SNAP_SCALE 0.0001
// Pixel-footprint range (world-space meters per pixel) of the terrain LOD
// signal, which ramps 0→1 via smoothstep between NEAR and FAR. In
// forest/raytrace_forest_utils.h it drives only smooth far-field blends (the
// macro-albedo strength and the vegetation-green reduction), never a switch.
#define TERRAIN_LOD_FOOTPRINT_NEAR 0.02
#define TERRAIN_LOD_FOOTPRINT_FAR 0.15


// ---------------------------------------------------------------------------
// Push constant block.
// ---------------------------------------------------------------------------
// Heap-only pipeline path: the shader receives PushConstant via
// vkCmdPushDataEXT.  A shader that declares its own push block defines
// RAYTRACE_COMMON_OVERRIDE_PUSH_CONSTANT ahead of this include; its struct must
// still carry `rtBindings` and `scene`.
#ifndef RAYTRACE_COMMON_OVERRIDE_PUSH_CONSTANT
layout(push_constant, scalar) uniform RtxPushConstant_
{
  PushConstant pc;
};
#endif


// ---------------------------------------------------------------------------
// Addressed UBO accessors.  See render_shaderio.h::RtBindings for the
// field semantics — every field on rtb either points at a UBO buffer or
// indexes into one of the heap arrays declared in heap_resources.h.
// ---------------------------------------------------------------------------
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer RtBindingsBuf
{
  RtBindings rtb_;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer RtFrameInfoBuf
{
  FrameInfo frameInfo_;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer RtSkyInfoBuf
{
  PhysicalSkyParameters skyInfo_;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer RtLightGridConfigBuf
{
  LightGridRenderData lightGridConfig_;
};

// Bindless texture slot array.  Each entry is a BindlessTextureSlot
// (imageSlot, samplerSlot) into the heap arrays, read as one 64-bit word so a
// lookup is a single load; reconstruct a sampler2D at the point of use
// through the MAT_EVAL_TEXTURE macro below.
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer RtBindlessTextureSlotsBuf
{
  uint64_t slots_[];
};

// `RTB.` ferries every RT binding through one address dereference.
// Defined as a macro so each use loads only the fields it reads.
#define RTB SHIO_FIELD(RtBindingsBuf, pc.rtBindings, rtb_)

// UBO-style globals reached through pushed addresses. Names and fields match
// the host C++ structs (scalar layout) so shader code can use e.g.
// `FRAME_INFO.field`.
#define FRAME_INFO SHIO_FIELD(RtFrameInfoBuf, RTB.frameInfoAddress, frameInfo_)
#define SKY_INFO SHIO_FIELD(RtSkyInfoBuf, RTB.skyParamAddress, skyInfo_)
#define LIGHT_GRID_CONFIG SHIO_FIELD(RtLightGridConfigBuf, RTB.lightGridConfigAddress, lightGridConfig_)


// ---------------------------------------------------------------------------
// Primary camera ray construction, shared by every raygen so the clip planes
// are honored identically in all of them.
//
// `ndc` is the pixel in [-1,1]. Both clip planes are unprojected rather than
// just the far one, because tMin/tMax are measured between the two world-space
// crossings: nearPlane and farPlane are view-space Z, and a ray toward a
// frustum corner travels 1/cos(angle) further than that before it crosses the
// plane.
// ---------------------------------------------------------------------------
struct CameraRay
{
  vec3  origin;
  vec3  direction;
  float tMin;
  float tMax;
};

CameraRay makeCameraRay(vec2 ndc)
{
  const vec4 nearH    = FRAME_INFO.projInv * vec4(ndc, 0.0f, 1.0f);
  const vec4 farH     = FRAME_INFO.projInv * vec4(ndc, 1.0f, 1.0f);
  const vec3 nearView = nearH.xyz / nearH.w;
  const vec3 farView  = farH.xyz / farH.w;

  CameraRay ray;
  ray.direction = normalize(vec3(FRAME_INFO.viewInv * vec4(farView - nearView, 0.0f)));
  ray.origin    = FRAME_INFO.viewPos;
  // Lengths in view space: world-space positions round away a tiny near/far
  // gap, and a trace needs tMin <= tMax.
  ray.tMin = length(nearView);
  ray.tMax = max(length(farView), ray.tMin);
  return ray;
}


// ---------------------------------------------------------------------------
// Heap-synthesized sampler accessors.  Each macro expands to a sampler
// constructor used directly at the point of use, e.g.
// `texture(TERRAIN_HEIGHT_MAP, uv)` or `textureSize(TERRAIN_HEIGHT_MAP, 0)`.
// glslang accepts sampler constructors anywhere a `texture*` /
// `textureSize` / `textureQueryLevels` builtin consumes them, but
// rejects them as arguments to user-defined functions — so shader helpers
// take heap slot indices instead of `sampler2D` parameters, or are inlined.
// ---------------------------------------------------------------------------
#define TERRAIN_HEIGHT_MAP                                                                                             \
  sampler2D(heapTextures2D[nonuniformEXT(RTB.terrainHeightMapTexSlot)], heapSamplers[nonuniformEXT(RTB.terrainHeightMapSamplerSlot)])

#define TERRAIN_MATERIAL_MAP                                                                                           \
  usampler2D(heapUTextures2D[nonuniformEXT(RTB.terrainMaterialMapTexSlot)],                                            \
             heapSamplers[nonuniformEXT(RTB.terrainMaterialMapSamplerSlot)])

#define TERRAIN_NORMAL_MAP                                                                                             \
  sampler2D(heapTextures2D[nonuniformEXT(RTB.terrainNormalMapTexSlot)], heapSamplers[nonuniformEXT(RTB.terrainNormalMapSamplerSlot)])

#define WATER_SURFACE_HEIGHT_MAP                                                                                       \
  sampler2D(heapTextures2D[nonuniformEXT(RTB.waterSurfaceTexSlot)], heapSamplers[nonuniformEXT(RTB.waterSurfaceSamplerSlot)])

#define TERRAIN_ALBEDO_MAP                                                                                             \
  sampler2D(heapTextures2D[nonuniformEXT(RTB.terrainAlbedoMapTexSlot)], heapSamplers[nonuniformEXT(RTB.terrainAlbedoMapSamplerSlot)])

// 3D noise volume (pbr_mat_eval.h with STOCHASTIC_HASH_USE_NOISE_TEXTURE). The
// clouds read it and its pre-summed octave pairs through slots resolved once
// per march (cloud_density.h: cloudLoadNoiseSlots).
#define NOISE_TEXTURE_3D                                                                                               \
  sampler3D(heapTextures3D[nonuniformEXT(RTB.noiseTexture3DTexSlot)], heapSamplers[nonuniformEXT(RTB.noiseTexture3DSamplerSlot)])

// Lat-long sky environment map.  Use `texture(SKY_ENV_MAP, uv)` directly, or
// rtSampleSkyEnv() below when a direction is at hand.
#define SKY_ENV_MAP                                                                                                    \
  sampler2D(heapTextures2D[nonuniformEXT(RTB.skyEnvMapTexSlot)], heapSamplers[nonuniformEXT(RTB.skyEnvMapSamplerSlot)])


// ---------------------------------------------------------------------------
// Storage image accessors for the RT G-buffer outputs.  The host defines
// OUTPUT_IMAGE_RGBA32F for DLSS-off accumulation (rgba32f images, rgba16f
// otherwise), so the array selection below matches the images actually
// allocated in g_buffer.cpp.
// ---------------------------------------------------------------------------

#if defined(OUTPUT_IMAGE_RGBA32F)
#define HEAP_RT_GBUFFER_RW heapStorageImages2D_rgba32f
#else
#define HEAP_RT_GBUFFER_RW heapStorageImages2D_rgba16f
#endif

// RT image aliases read and write through heap slots.  Keep the macro
// names uppercase so they never collide with local shader variables.
#define RT_IMAGE HEAP_RT_GBUFFER_RW[nonuniformEXT(RTB.outImageSlot)]
#define RT_IMAGE_AO HEAP_RT_GBUFFER_RW[nonuniformEXT(RTB.aoImageSlot)]
#define RT_IMAGE_DEPTH heapStorageImages2D_r32f[nonuniformEXT(RTB.depthImageSlot)]
#define RT_IMAGE_DIFFUSE_ALBEDO heapStorageImages2D_rgb10_a2[nonuniformEXT(RTB.diffuseAlbedoSlot)]
#define RT_IMAGE_SPECULAR_ALBEDO heapStorageImages2D_rgba16f[nonuniformEXT(RTB.specularAlbedoSlot)]
#define RT_IMAGE_NORMAL_ROUGHNESS heapStorageImages2D_rgba16f[nonuniformEXT(RTB.normalRoughnessSlot)]
#define RT_IMAGE_MOTION_VECTOR heapStorageImages2D_rg16f[nonuniformEXT(RTB.motionVectorSlot)]
#define RT_IMAGE_SPECULAR_MOTION_VECTOR heapStorageImages2D_rg16f[nonuniformEXT(RTB.specularMotionVectorSlot)]


// ---------------------------------------------------------------------------
// Bindless material textures.  pbr_mat_eval.h reaches textures through
// MAT_EVAL_TEXTURE(idx), defined here to synthesize a heap sampler2D from the
// BindlessTextureSlot of that texture index.
//
// pbr_mat_eval.h also falls back to a `MAT_EVAL_TEXTURE_ARRAY` global-array
// indirection when nothing defines it first.  It is defined to a dummy symbol
// here so any accidental global-texture reference fails to compile loudly
// rather than silently linking to a non-existent global.
// ---------------------------------------------------------------------------
#define MAT_EVAL_TEXTURE_ARRAY RT_NO_BINDLESS_TEXTURES_ARRAY_USE_MACRO_INSTEAD
// Defense around the bindless texture lookup:
//
//   1. Index clamp via MAT_EVAL_SAFE_IDX: a caller that skips the
//      isTexturePresent(tinfo) guard would otherwise issue a stray load off
//      pc.bindlessTextureSlots[] and trap the SM.  idx is coerced to
//      [0, bindlessTextureCount-1] via uint min(); slot 0 is always populated.
//      This also tolerates the -1 of defaultGltfTextureInfo, which
//      signed-to-unsigned coercion would otherwise turn into a huge index.
//
//   2. Base-address NULL guard inside _matEvalTextureSlot: until the host has
//      allocated m_rtBindlessTextureSlotsBuffer, pc.bindlessTextureSlots is 0 and an
//      unguarded load would trap.  The dereference sits inside an if() so the
//      compiler emits a real control-flow branch (not a speculative
//      load+select) and falls back to heap slot 0, which init populates (with
//      the 3D noise volume: the fallback keeps the load safe, not the sample).
//
// Slot lookup is split off into uint-returning helpers so the heap
// descriptor index path stays a plain `heapTextures2D[nonuniformEXT(...)]`
// — no need to return an opaque sampler2D from a function.
// ---------------------------------------------------------------------------
#define MAT_EVAL_SAFE_IDX(_i) min(uint(_i), max(pc.bindlessTextureCount, 1u) - 1u)

const uint RT_INVALID_HEAP_SLOT = 0xffffffffu;

uvec2 _matEvalLoadSlotPair(uint idx)
{
  return unpackUint2x32(SHIO_ARRAY_ELEM(RtBindlessTextureSlotsBuf, pc.bindlessTextureSlots, slots_, idx));
}

bool _matEvalTexturePresent(int textureIndex)
{
  if(textureIndex < 0 || pc.bindlessTextureSlots == uint64_t(0) || pc.bindlessTextureCount == 0u)
  {
    return false;
  }

  const uint idx = uint(textureIndex);
  if(idx >= pc.bindlessTextureCount)
  {
    return false;
  }

  const uvec2 slot = _matEvalLoadSlotPair(idx);
  return slot.x != RT_INVALID_HEAP_SLOT && slot.y != RT_INVALID_HEAP_SLOT;
}

// (imageSlot, samplerSlot), or (0, 0) for a missing table or an invalid entry.
uvec2 _matEvalTextureSlot(uint idx)
{
  if(pc.bindlessTextureSlots == uint64_t(0) || pc.bindlessTextureCount == 0u)
  {
    return uvec2(0u);
  }

  const uvec2 candidate = _matEvalLoadSlotPair(MAT_EVAL_SAFE_IDX(idx));
  if(candidate.x == RT_INVALID_HEAP_SLOT || candidate.y == RT_INVALID_HEAP_SLOT)
  {
    return uvec2(0u);
  }

  return candidate;
}

#define MAT_EVAL_TEXTURE_PRESENT(_tinfo) _matEvalTexturePresent((_tinfo).index)

uint _matEvalImageSlot(uint idx)
{
  return _matEvalTextureSlot(idx).x;
}

uint _matEvalSamplerSlot(uint idx)
{
  return _matEvalTextureSlot(idx).y;
}

#define MAT_EVAL_TEXTURE(idx)                                                                                          \
  sampler2D(heapTextures2D[nonuniformEXT(_matEvalImageSlot(uint(idx)))],                                               \
            heapSamplers[nonuniformEXT(_matEvalSamplerSlot(uint(idx)))])
// Same sampler from a slot pair resolved once with _matEvalTextureSlot, for
// callers that fetch one texture several times.
#define MAT_EVAL_TEXTURE_FROM_SLOTS(_slots)                                                                            \
  sampler2D(heapTextures2D[nonuniformEXT((_slots).x)], heapSamplers[nonuniformEXT((_slots).y)])
#define STOCHASTIC_HASH_USE_NOISE_TEXTURE 0
#include "nvvkhl/shaders/pbr_mat_struct.h"
#include "nvvkhl/shaders/dh_scn_desc.h"
#include "nvvkhl/shaders/pbr_mat_eval.h"
#include "nvvkhl/shaders/bsdf_structs.h"
#include "nvvkhl/shaders/bsdf_functions.h"

// ---------------------------------------------------------------------------
// Sky sampling.  dh_sky.h's `sampleSkyEnvironmentMap(sampler2D, vec3)` cannot
// be called with a heap-synthesized sampler, so this thin wrapper builds the
// sampler inline at the texture call.
//
// The map is baked without the sun disc and glow (sky_envmap.comp.glsl), so
// filtering cannot smear the disc past the cone the sun sampler covers. The
// glow radius around the sun is evaluated analytically instead.
// ---------------------------------------------------------------------------
vec3 rtSampleSkyEnv(vec3 direction)
{
  if(dot(direction, SKY_INFO.sunDirection) > skyEnvGlowCosine(SKY_INFO.sunDiskScale))
    return evalPhysicalSky(SKY_INFO, direction);
  vec2 uv = directionToLatLong(direction);
  return texture(SKY_ENV_MAP, uv).rgb;
}

#include "renderer/raytrace_cull_mask.h"

layout(buffer_reference, scalar) buffer TerrainShaderOutputBuffer
{
  TerrainShaderOutput s;
};

// Evaluates the whole lobe mixture for a fixed direction pair and returns its
// sampling density in `pdf`. bsdfEvaluate() instead picks one lobe with the
// mixture weights as probabilities: unbiased, but every NEE sample carries the
// variance of that pick, and on the metallic leaf model it alternates between
// the glossy and the diffuse lobe, so foliage grains even under a fixed light.
// The lobes come back multiplied by N.L (the MDL/nvpro "bsdf = BRDF*cos"
// convention), so NEE consumers must not multiply by N.L again.
vec3 evaluateBsdf(vec3 V, vec3 L, PbrMaterial mat, out float pdf)
{
#ifndef USE_SIMPLE_GLTF_MATERIAL
#error "evaluateBsdf sums the lobes of the simple glTF material model"
#endif
  vec3  tint               = mat.baseColor;
  float weight[LOBE_COUNT] = computeLobeWeights(mat, dot(V, mat.N), tint);

  BsdfEvaluateData lobe;
  lobe.k1 = V;
  lobe.k2 = L;
  lobe.xi = vec3(0.0f);

  vec3 bsdf = vec3(0.0f);
  pdf       = 0.0f;
  if(weight[LOBE_DIFFUSE_REFLECTION] > 0.0f)
  {
    lobe.bsdf_diffuse = vec3(0.0f);
    lobe.pdf          = 0.0f;
    brdf_diffuse_eval(lobe, mat, tint);
    bsdf += weight[LOBE_DIFFUSE_REFLECTION] * lobe.bsdf_diffuse;
    pdf += weight[LOBE_DIFFUSE_REFLECTION] * lobe.pdf;
  }
  // The two GGX lobes share the normal and roughness, so they share a density;
  // the dielectric one reflects white, the metal one the base color.
  float glossyWeight = weight[LOBE_SPECULAR_REFLECTION] + weight[LOBE_METAL_REFLECTION];
  if(glossyWeight > 0.0f)
  {
    lobe.bsdf_glossy = vec3(0.0f);
    lobe.pdf         = 0.0f;
    brdf_ggx_smith_eval(lobe, mat, LOBE_SPECULAR_REFLECTION, vec3(1.0f));
    bsdf += (weight[LOBE_SPECULAR_REFLECTION] + weight[LOBE_METAL_REFLECTION] * mat.baseColor) * lobe.bsdf_glossy;
    pdf += glossyWeight * lobe.pdf;
  }
  return bsdf * float(mat.occlusion);
}

#endif

#endif
