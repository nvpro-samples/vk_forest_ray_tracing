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

// shaders/ root utility header.
//
// Lives at shaders/ root (not in a module subfolder) because every per-module
// shader I/O header pulls it in to declare buffer-reference types that have to
// match bit-for-bit between C++ and GLSL. It belongs to no single module.
//
// Include semantics: the build adds `-I${shaders}` to both glslang and the
// runtime nvvkglsl/shaderc compilers, so any module shader (or host C++ unit)
// can pull this in by bare name:
//     #include "shaderio_core.h"
// Subfolder-prefixed includes are reserved for module headers.
//
// Contents:
//   - SHIO_BUFFER_REF / SHIO_BUFFER_REF_DECLARE[_ARRAY|_SIZE]: the C++/GLSL
//     bridging macros used by every shaderio header. The C++ branch lowers a
//     buffer reference to a uint64 device address and emits static_asserts on
//     the alignment/size; the GLSL branch emits a real
//     `layout(buffer_reference, ...) buffer { ... }` block.
//   - Common buffer-reference array typedefs (uint32s_in, uint64s_inout,
//     vec3s_inout, ...) plus DispatchIndirectCommand.
//   - BUFFER_REF_DECL plus U8Buffer / U32Buffer / U64Buffer / F32Buffer, and
//     the SHIO_* access wrappers every shader uses to dereference buffer
//     references.
#ifndef SHADERIO_CORE_H
#define SHADERIO_CORE_H

#ifndef SUBGROUP_SIZE
#define SUBGROUP_SIZE 32
#endif


#ifdef __cplusplus
using namespace glm;
#define SHIO_BUFFER_REF(refname) uint64_t

#define SHIO_BUFFER_REF_DECLARE(refname, typ, keywords, alignment)                                                     \
  static_assert(alignof(typ) == alignment || (alignment > alignof(typ) && ((alignment % alignof(typ)) == 0)),          \
                "Alignment incompatible: " #refname)

#define SHIO_BUFFER_REF_DECLARE_ARRAY(refname, typ, keywords, alignment)                                               \
  static_assert(alignof(typ) == alignment || (alignment > alignof(typ) && ((alignment % alignof(typ)) == 0)),          \
                "Alignment incompatible: " #refname)

#define SHIO_BUFFER_REF_DECLARE_SIZE(sizename, typ, size)                                                              \
  static_assert(sizeof(typ) == size_t(size), "GLSL vs C++ size mismatch: " #typ)

#else  // GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : enable
#extension GL_EXT_buffer_reference : enable
#extension GL_EXT_buffer_reference2 : enable
#extension GL_EXT_scalar_block_layout : enable
#extension GL_EXT_shader_atomic_int64 : enable


#define SHIO_BUFFER_REF(refname) refname

#define SHIO_BUFFER_REF_DECLARE(refname, typ, keywords, alignment)                                                     \
  layout(buffer_reference, buffer_reference_align = alignment, scalar) keywords buffer refname                         \
  {                                                                                                                    \
    typ d;                                                                                                             \
  };

#define SHIO_BUFFER_REF_DECLARE_ARRAY(refname, typ, keywords, alignment)                                               \
  layout(buffer_reference, buffer_reference_align = alignment, scalar) keywords buffer refname                         \
  {                                                                                                                    \
    typ d[];                                                                                                           \
  };

#define SHIO_BUFFER_REF_DECLARE_SIZE(sizename, typ, size) const uint32_t sizename = size

#endif

SHIO_BUFFER_REF_DECLARE_ARRAY(uint32s_in, uint32_t, readonly, 4);
SHIO_BUFFER_REF_DECLARE_ARRAY(uint32s_inout, uint32_t, , 4);
SHIO_BUFFER_REF_DECLARE_ARRAY(uint64s_in, uint64_t, readonly, 8);
SHIO_BUFFER_REF_DECLARE_ARRAY(uint64s_inout, uint64_t, , 8);
SHIO_BUFFER_REF_DECLARE_ARRAY(vec3s_inout, vec3, , 4);

struct DispatchIndirectCommand
{
  uint32_t gridX;
  uint32_t gridY;
  uint32_t gridZ;
};

// Buffer-reference helpers consumed by virtually every shader I/O header.

#define BUFFER_REF_DECL(_type)                                                                                         \
  layout(buffer_reference, scalar) buffer _type##Buffer                                                                \
  {                                                                                                                    \
    _type o[];                                                                                                         \
  };

#ifndef __cplusplus

BUFFER_REF_DECL(uint32_t);

layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8Buffer
{
  uint8_t d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32Buffer
{
  uint32_t d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64Buffer
{
  uint64_t d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32Buffer
{
  float d[];
};

// -----------------------------------------------------------------------------
// Buffer access wrappers.
//
// Keep shader call sites on these macro forms instead of spelling raw
// buffer-reference constructors or array dereferences, so the expansion can be
// changed in one place. The wrappers are deliberately thin and expand directly
// to the buffer-reference access.
//
// SHIO_ARRAY_ELEM is the single wrapper for buffer-reference array indexing.
// Pass the generated buffer reference type and its array field explicitly:
//   BUFFER_REF_DECL(T) -> SHIO_ARRAY_ELEM(TBuffer, ref, o, idx)
//   SHIO_BUFFER_REF_DECLARE_ARRAY(refname, T, ...) -> SHIO_ARRAY_ELEM(refname, ref, d, idx)
//
// SHIO_BUFFER_REF fields inside structs are already typed references and use:
//   SHIO_REF_ELEM(typed_ref, idx)
//
// Address helpers keep byte-offset math in one place for code that must pass
// subranges to APIs or other shader records.
// -----------------------------------------------------------------------------

#define SHIO_REF(_refname, _ref) _refname(_ref)
#define SHIO_FIELD(_refname, _ref, _field) SHIO_REF(_refname, _ref)._field
#define SHIO_ARRAY_ELEM(_refname, _ref, _field, _idx) SHIO_FIELD(_refname, _ref, _field)[_idx]
#define SHIO_REF_FIELD(_typed_ref, _field) _typed_ref._field
#define SHIO_REF_ELEM(_typed_ref, _idx) SHIO_REF_FIELD(_typed_ref, d)[_idx]
#define SHIO_ADDR(_addr) (_addr)
#define SHIO_REF_ADDR(_typed_ref) uint64_t(_typed_ref)
#define SHIO_ADDR_OFFSET(_addr, _byte_offset) (SHIO_ADDR(_addr) + uint64_t(_byte_offset))
#define SHIO_REF_ADDR_OFFSET(_typed_ref, _byte_offset) SHIO_ADDR_OFFSET(SHIO_REF_ADDR(_typed_ref), _byte_offset)
#define SHIO_ADDR_BYTE_OFFSET(_addr, _base_ref) (SHIO_ADDR(_addr) - SHIO_REF_ADDR(_base_ref))

#endif  // !__cplusplus

#endif  // SHADERIO_CORE_H
