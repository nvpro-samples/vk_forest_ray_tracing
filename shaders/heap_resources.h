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

// Heap-resources declarations.
//
// Lives at shaders/ root for the same reason as shaderio_core.h: shaders
// in every module pull it in by bare name, and it owns no per-module
// data.  Host (C++) code never includes this header; the heap is
// populated by ResourceHeapManager (src/renderer/resource_heap_manager
// .{hpp,cpp}) which already knows the slot encoding.
//
// What's declared here:
//   - layout(descriptor_heap) arrays — one per (image type, access mode)
//     combination consumed by the shaders.  Indices come from
//     ResourceHeapManager::acquireImageSlot()/acquireSamplerSlot() and
//     are ferried to the shader via push data or a small UBO.
//   - HEAP_TEX_SAMPLE_* / HEAP_IMG_LOAD_RW / HEAP_IMG_STORE_* wrapper
//     macros so call sites read symmetric to the SHIO_ARRAY_ELEM family in
//     shaderio_core.h.  Storage-image loads / stores and plain 2D samples go
//     through them.  Sampled reads that need textureGrad / textureLod /
//     texelFetch, and some G-buffer reads, index the arrays at the use site,
//     usually through a shader-local #define (raytrace_common.h,
//     compositing.comp.glsl): GLSL wants the sampler constructor inside the
//     texture call.
//
// Discipline / additions:
//   - When a new pipeline needs a new (type, format, access) combination
//     not declared here, ADD IT here rather than redeclaring it in the
//     consuming shader.  One canonical decl per slot meaning lets us
//     validate that the host-written descriptor matches the array type
//     the shader reads through.
//   - Each declaration here pulls in OpUntypedAccessChainKHR at SPIR-V
//     level, which is why VK_KHR_shader_untyped_pointers must be
//     enabled alongside VK_EXT_descriptor_heap (see src/main.cpp).

#ifndef HEAP_RESOURCES_H
#define HEAP_RESOURCES_H

#ifndef __cplusplus

#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_EXT_descriptor_heap : enable

// ---------------------------------------------------------------------------
// Storage images, write-without-format.
// ---------------------------------------------------------------------------
// The descriptor written from the host carries the real VkFormat; the
// shader just sees an `image2D` and writes `vec4` (the driver reformats).
// Used for the sky env map (RGBA32F) and any other target where one
// formatless array decl needs to back descriptors of different VkFormats.
// Requires `shaderStorageImageWriteWithoutFormat` (auto-enabled by
// nvvk::Context's `enableAllFeatures = true`).
//
// Storage-image READ paths must use a format-qualified array (the
// write-without-format relaxation only covers writeonly access).
layout(descriptor_heap) writeonly uniform image2D heapStorageImages2D_wo[];

// Local-exposure images have a fixed R16F format. Keep their stores
// format-qualified so the compiler emits the exact SPIR-V image format instead
// of relying on write-without-format conversion in a descriptor-heap path.
layout(descriptor_heap, r16f) writeonly uniform image2D heapStorageImages2D_r16f_wo[];

// Read+write storage-image arrays for the G-buffer attachments consumed
// by the fog / froxel / RT pipelines.  The shader picks the matching
// array based on the render-target format selected at compile time
// (rgba16f = LDR/HDR primary path, rgba32f = progressive-accumulation
// path with DLSS disabled).  Two arrays — not a single formatless one —
// because GLSL needs an explicit format qualifier to allow both
// imageLoad and imageStore on the same `image2D` without
// `GL_EXT_shader_image_load_formatted`.
//
// Heap descriptors are largely typeless (see ResourceHeapManager::writeSampledImageWithMips), so
// the SAME slot can be read through either array — but in practice
// each G-buffer image is created with one VkFormat and stays in that
// shape for its lifetime, so the shader always picks the matching
// array via a shader-local #define selected by OUTPUT_IMAGE_RGBA32F.
layout(descriptor_heap, rgba16f) uniform image2D heapStorageImages2D_rgba16f[];
layout(descriptor_heap, rgba32f) uniform image2D heapStorageImages2D_rgba32f[];

// Diffuse-albedo storage image (10:10:10:2 packed unorm).  Used by the
// RT pipeline's G-buffer attachment for DLSS-RR's albedo guide; we
// keep VkFormat A2B10G10R10_UNORM_PACK32 paired with GLSL `rgb10_a2`
// so the descriptor's Format operand stays in sync with
// the underlying image.
layout(descriptor_heap, rgb10_a2) uniform image2D heapStorageImages2D_rgb10_a2[];

// Motion-vector storage image (2-channel 16-bit float).  Used by the
// RT pipeline's G-buffer eMotionVector attachment for DLSS-RR's
// motion guide.
layout(descriptor_heap, rg16f) uniform image2D heapStorageImages2D_rg16f[];

// ---------------------------------------------------------------------------
// 3D sampled images (e.g. procedurally-baked noise volume used by fog +
// cloud shaders, and the previous-frame froxel volumetrics texture
// sampled for temporal blending).  Same convention as
// heapTextures2D — pair with a sampler slot from heapSamplers[].
// ---------------------------------------------------------------------------
layout(descriptor_heap) uniform texture3D heapTextures3D[];

// ---------------------------------------------------------------------------
// 3D read+write storage images (rgba16f).
// ---------------------------------------------------------------------------
// Used by froxel_volumetrics: the in-frame "current" froxel grid is
// stored here (the extinction pass writes sigmaT in alpha, RGB = 0; the
// integration pass loads it back and writes the camera-to-froxel
// transmittance).  The previous-frame copy is exposed through
// heapTextures3D[] above so temporal blending samples it trilinearly with a
// heap sampler.
//
// Format is fixed at rgba16f because the host allocates the underlying
// images with VK_FORMAT_R16G16B16A16_SFLOAT (see initFroxelVolumetrics);
// matching the qualifier keeps the SPIR-V Format operand consistent
// with the descriptor.
layout(descriptor_heap, rgba16f) uniform image3D heapStorageImages3D_rgba16f[];

// Formatless writeonly 3D storage-image array — paired with the noise-volume
// baker (R16F single-channel) and any other one-shot 3D bake that writes
// vec4 into a single-channel underlying format.  Same trade-off as
// heapStorageImages2D_wo[]: the driver reformats from the shader's vec4
// store to the underlying VkFormat at write time (requires
// `shaderStorageImageWriteWithoutFormat`, which the device features
// enable globally).  Read-side declarations for the same slot must be
// format-qualified (or, more commonly, the slot is also exposed
// through heapTextures3D[] for sampled reads — the descriptor is
// typeless under VK_EXT_descriptor_heap, see
// ResourceHeapManager::writeSampledImageWithMips).
layout(descriptor_heap) writeonly uniform image3D heapStorageImages3D_wo[];

// ---------------------------------------------------------------------------
// 2D storage images (r32f).
// ---------------------------------------------------------------------------
// The pre-DLSS depth guide: the beauty rgen writes it, dlss_guide_cleanup
// edits it in place, and the froxel volumetrics shader reads it as a storage
// image (rather than a sampled texture) to get exact per-pixel depth without
// filtering.  Format-qualified read paths require an
// explicit qualifier — formatless reads would need
// `shaderStorageImageReadWithoutFormat`, which the shaders do not rely on.
layout(descriptor_heap, r32f) uniform image2D heapStorageImages2D_r32f[];

// ---------------------------------------------------------------------------
// Sampled images + samplers (no combined image samplers).
// ---------------------------------------------------------------------------
// Sampled-image reads are split into two parallel heap arrays — one for the
// image view, one for the sampler — combined at the call site through
// sampler2D(tex, samp).  This matches the canonical descriptor_heap pattern
// (vk_mini_samples image_viewer) and lets the resource heap stay
// CIS-free: every image gets one heap slot regardless of how many samplers
// it pairs with, and samplers are deduped through
// nvvk::DescriptorHeap::acquireSamplerDescriptor.
//
// The host writes every slot as a SAMPLED_IMAGE VkResourceDescriptorInfoEXT
// (ResourceHeapManager::writeSampledImageWithMips; writeStorageImage uses the
// same encoding). Images kept in VK_IMAGE_LAYOUT_GENERAL (G-buffer
// attachments, froxel volumes) stay valid for sampled reads.
layout(descriptor_heap) uniform texture2D heapTextures2D[];
layout(descriptor_heap) uniform utexture2D heapUTextures2D[];
layout(descriptor_heap) uniform sampler heapSamplers[];

// ---------------------------------------------------------------------------
// Macros — the call-site seam.
// ---------------------------------------------------------------------------
// nonuniformEXT() is always applied around the index so that a slot read
// from push data / a UBO field is treated as non-uniform.  Uniform indices
// are a strict subset of non-uniform ones in spec terms; tagging them as
// non-uniform unconditionally costs nothing on hardware and avoids
// per-call-site bookkeeping.

#define HEAP_IMG_STORE_WO(_slot, _coord, _val) imageStore(heapStorageImages2D_wo[nonuniformEXT(_slot)], _coord, _val)

#define HEAP_IMG_SIZE_WO(_slot) imageSize(heapStorageImages2D_wo[nonuniformEXT(_slot)])

// 3D writeonly variant — same shape as the 2D one, used by the noise-volume
// baker (R16F) and any other one-shot 3D bake.
#define HEAP_IMG_STORE_WO_3D(_slot, _coord, _val) imageStore(heapStorageImages3D_wo[nonuniformEXT(_slot)], _coord, _val)

// Sample a 2D texture from heap slot `_texSlot` with sampler from heap slot
// `_samSlot` at uv `_uv`.  Wraps `texture(sampler2D(...), uv)` so call
// sites stay symmetric to the SHIO_ARRAY_ELEM / HEAP_IMG_STORE_WO family and
// the expansion can be changed in one place.
#define HEAP_TEX_SAMPLE_2D(_texSlot, _samSlot, _uv)                                                                    \
  texture(sampler2D(heapTextures2D[nonuniformEXT(_texSlot)], heapSamplers[nonuniformEXT(_samSlot)]), _uv)

// textureLod variant for explicit-LOD reads; compute and RT stages have no
// implicit derivatives, so HEAP_TEX_SAMPLE_2D reads mip 0 there.
#define HEAP_TEX_SAMPLE_LOD_2D(_texSlot, _samSlot, _uv, _lod)                                                          \
  textureLod(sampler2D(heapTextures2D[nonuniformEXT(_texSlot)], heapSamplers[nonuniformEXT(_samSlot)]), _uv, _lod)

// Unsigned-integer (usampler2D) variants — used by single-channel R*_UINT
// textures (e.g. terrain material-id map sampled by
// scattered_objects_write_instances).  Returns uvec4.
#define HEAP_UTEX_SAMPLE_2D(_texSlot, _samSlot, _uv)                                                                   \
  texture(usampler2D(heapUTextures2D[nonuniformEXT(_texSlot)], heapSamplers[nonuniformEXT(_samSlot)]), _uv)

// Dimensions in texels of a 2D uint heap texture, for call sites that must step
// in texels: a neighborhood phrased in meters can fall inside one texel.
#define HEAP_UTEX_SIZE_2D(_texSlot, _samSlot)                                                                          \
  textureSize(usampler2D(heapUTextures2D[nonuniformEXT(_texSlot)], heapSamplers[nonuniformEXT(_samSlot)]), 0)

// Read+write storage-image macros — generic over array type/dimension.
// The caller chooses which heap array to bind to via a shader-local
// #define:
//
//   #if defined(OUTPUT_IMAGE_RGBA32F)
//   #  define HEAP_RW_IMAGES heapStorageImages2D_rgba32f
//   #else
//   #  define HEAP_RW_IMAGES heapStorageImages2D_rgba16f
//   #endif
//   vec4 v = HEAP_IMG_LOAD_RW(HEAP_RW_IMAGES, slot, pixel);
//
// Same form also works for the 3D froxel grid (pass
// heapStorageImages3D_rgba16f and an ivec3 coordinate) and for the
// r32f depth guide (pass heapStorageImages2D_r32f).
// Kept as parameterized macros so a single shader can mix formats /
// dimensions if needed.
#define HEAP_IMG_LOAD_RW(_array, _slot, _coord) imageLoad(_array[nonuniformEXT(_slot)], _coord)
#define HEAP_IMG_STORE_RW(_array, _slot, _coord, _val) imageStore(_array[nonuniformEXT(_slot)], _coord, _val)
#define HEAP_IMG_SIZE_RW(_array, _slot) imageSize(_array[nonuniformEXT(_slot)])

#endif  // !__cplusplus

#endif  // HEAP_RESOURCES_H
