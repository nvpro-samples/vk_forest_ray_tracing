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

// forest_5: allocate plants from free list
// ========================================
//
// For each (plant, node) entry in the bucket-keyed alloc
// request list produced by forest_2 / forest_3, claim a free item slot
// from the ring buffer and bind the (plantIndex, nodeIndex) pair to
// it. The bucket index for the dispatch is passed in shaderIO.passId
// (host runs one dispatch per bucket, with allocKernelGroupCount
// grown by forest_2 / forest_3 in requestPlantAllocation).
//
// Dispatch shape: 1D, workgroupSize = 96. Total threads per bucket =
// allocBucketInfo[bucket].currentAllocRequestCount * slotSize, where
// slotSize is the bucket's allocated nodes-per-plant capacity.
//
// Reads:  allocBucketInfo[bucket].allocRequests, plantStates, plants,
//         uniquePlants (to get nodeCount), itemsList[i].instanceIndex
//         (the PTLAS/TLAS instance index the slot owns, fixed at init).
// Writes: itemsList[i] (plantIndex, nodeIndexInPlant, flags=ACTIVE),
//         freeItemsBegin (the freeItemIndexList consumer index), freeItemsCount,
//         canceledAllocations and the plant's allocation-incomplete bit on
//         overflow, perInstanceIndexMetadata
//         (packedPixelCounters reset to PIXEL_COUNTER_REMOVAL,
//         instanceForestPlantIndex_updated tagged with the high "updated"
//         bit so downstream renderers know to reset history).
// Consumed by: forest_6_write_instances and the renderer's per-instance
// metadata readers.
//
// Pipeline order: see forest_1_cleanup_partitions.comp.glsl.

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable

#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"

void main()
{
  // One thread per (request, node slot) pair.
  uint32_t requestThreadIndex = gl_GlobalInvocationID.x;

  uint32_t bucketIndex = shaderIO.passId;
  uint32_t slotSize    = GET_PARAMS().allocBucketSlotSizes[bucketIndex];

  // The request count keeps rising past the list capacity when forest_2/forest_3
  // cancel requests, so clamp before turning it into a read range.
  uint32_t requestCount =
      min(SHADER_OUTPUT(allocBucketInfo[bucketIndex].currentAllocRequestCount), GET_PARAMS().maxAllocRequestsPerBucket);

  if(uint64_t(requestThreadIndex) >= uint64_t(requestCount) * uint64_t(slotSize))
  {
    return;
  }

  uint32_t nodeIndexInPlant = requestThreadIndex % slotSize;
  uint32_t plantIndexInList = requestThreadIndex / slotSize;
  uint32_t plantIndex       = SHIO_ARRAY_ELEM(U32Buffer, SHADER_OUTPUT(allocBucketInfo[bucketIndex].allocRequests), d, plantIndexInList);

  uint32_t plantState = SHIO_ARRAY_ELEM(U32Buffer, GET_PARAMS().plantStates, d, plantIndex);
  uint32_t lod        = getPlantCurrentRenderLod(plantState);

  if(lod != RENDER_LOD_GROUP && lod >= RENDER_PLANT_LOD_COUNT)
  {
    // No item is allocated yet; pass 5 reports its request-thread index instead.
    recordInvalidPlantLod(5, requestThreadIndex, plantIndex, PTLAS_ITEM_FLAG_NONE, plantState, lod);
    return;
  }

  uint32_t nodeCount = 1;
  if(lod != RENDER_LOD_GROUP)
  {
    // Only this LOD's node count, read in place rather than through a copy of
    // the whole UniquePlant indexed with a runtime LOD.
    Plant plant = SHIO_ARRAY_ELEM(PlantBuffer, GET_PARAMS().plants, t, plantIndex);
    nodeCount   = SHIO_ARRAY_ELEM(UniquePlantBuffer, GET_PARAMS().uniquePlants, ut, getPlantUniqueIndex(plant)).lods[lod].nodeCount;
  }

  if(nodeIndexInPlant >= nodeCount)
  {
    return;
  }

  int32_t remainingFreeItems = atomicAdd(SHADER_OUTPUT(freeItemsCount), -1);

  // If we overflowed our budget, put the counter back and bail out. The plant
  // may now hold only some of its nodes, so flag it for a full re-request.
  if(remainingFreeItems <= 0)
  {
    atomicAdd(SHADER_OUTPUT(freeItemsCount), 1);
    atomicAdd(SHADER_OUTPUT(canceledAllocations), 1);
    atomicOr(SHIO_ARRAY_ELEM(U32Buffer, GET_PARAMS().plantStates, d, plantIndex), PLANT_STATE_ALLOCATION_INCOMPLETE_BIT);
    return;
  }

  // Otherwise take an entry from the free list and put the instance info
  uint32_t freeIndexSlot = atomicAdd(SHADER_OUTPUT(freeItemsBegin), 1) % GET_PARAMS().itemsListsCount;
  uint32_t itemIndex     = SHIO_ARRAY_ELEM(U32Buffer, SHADER_OUTPUT(freeItemIndexList), d, freeIndexSlot);

  SHIO_ARRAY_ELEM(PtlasItemBuffer, SHADER_OUTPUT(itemsList), i, itemIndex).plantIndex = plantIndex;


  SHIO_ARRAY_ELEM(PtlasItemBuffer, SHADER_OUTPUT(itemsList), i, itemIndex).nodeIndexInPlant = nodeIndexInPlant;


  SHIO_ARRAY_ELEM(PtlasItemBuffer, SHADER_OUTPUT(itemsList), i, itemIndex).flags = PTLAS_ITEM_FLAG_ACTIVE;


  uint32_t itemInstanceIndex = SHIO_ARRAY_ELEM(PtlasItemBuffer, SHADER_OUTPUT(itemsList), i, itemIndex).instanceIndex;

  PerInstanceIndexMetadata allocMeta =
      SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer,
                      SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).perInstanceIndexMetadata, i, itemInstanceIndex);
  allocMeta.packedPixelCounters              = PIXEL_COUNTER_REMOVAL;
  allocMeta.instanceForestPlantIndex_updated = plantIndex | 0x80000000;
  SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer, SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).perInstanceIndexMetadata,
                  i, itemInstanceIndex)      = allocMeta;
}
