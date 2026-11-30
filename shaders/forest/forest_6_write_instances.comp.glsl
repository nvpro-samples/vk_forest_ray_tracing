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

// forest_6: write PTLAS / TLAS instances
// ======================================
//
// Final pass of the forest update pipeline. For every slot in the items
// pool, classify the work into one of seven mutually exclusive paths and
// emit the right output:
//
//   1. inactive          -> no-op
//   2. removal           -> emit PTLAS write with mask=0 (or zero out
//                           the AccelerationStructureInstanceKHR for
//                           regular TLAS), reset metadata and the item
//                           (forest_4 already put the slot on the free ring)
//   3. invalid plant     -> just pingpong the pixel counter
//   4..6 skip-vis/anim/  -> only update pixel counters and clear the
//        bounds             "updated" tag in instanceForestPlantIndex
//   7. full process      -> compute animated bone transform, possibly
//                           sanitize an ill-conditioned matrix, decide
//                           between PTLAS write vs PTLAS update (only
//                           with FOREST_PTLAS_UPDATE_PATH) vs regular
//                           TLAS write, allocate the output
//                           slot via subgroup-cooperative atomicAdd
//                           (one atomicAdd per active subgroup, with
//                           ballot/exclusive-count for per-thread
//                           offsets), and tag the partition as
//                           "written" or "updated".
//
// hasUpdatedPartition() promotes "skip" paths to "full process" when
// the leaf zone's partition got a new index in forest_3_z2/z3 — the
// PTLAS rebuild needs an entry there even if the plant didn't move.
//
// Dispatch shape: 1D, workgroupSize = 96, one thread per item slot.
//
// Reads:  itemsList, plantStates, plants, uniquePlants, plantNodes,
//         groups, lodSpecs, bone data, wind grid, player wake, terrain
//         height map (animation context), scene.zonePartitionInfo (resolved
//         by forest_3_z3), scene.perInstanceIndexMetadata.
// Writes: writeInstances + writeInstancesCounterAddress, updateInstances +
//         updateInstancesCounterAddress (FOREST_PTLAS_UPDATE_PATH only),
//         tlasInstanceDescriptors (regular TLAS path),
//         perInstanceIndexMetadata, itemsList flags / plantIndex,
//         plants.singleInstanceIndex (read by forest_3's visibility test),
//         plantStates (renderModeUpdated cleared), touchedPartitions* via
//         markPartitionWritten/Updated, readback counters
//         (writeInstanceCount, updateInstanceCount, pickResultNodeIndex).
// Consumed by: vkCmdBuildPartitionedAccelerationStructuresNV (PTLAS) /
// vkCmdBuildAccelerationStructuresKHR (TLAS) downstream of this pass, and
// the renderer (instance metadata).
//
// Pipeline order: see forest_1_cleanup_partitions.comp.glsl.

#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable

#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"
// Cull-mask bit allocation. Defines only -- no FrameInfo in this shader.
#define RT_CULL_MASK_DEFINES_ONLY 1
#include "renderer/raytrace_cull_mask.h"
#include "scene/instance_records.h"

// PTLAS update path: UPDATE_INSTANCE records for resident plants that only
// switched LOD, instead of rewriting them. Compiled out by default; the host
// forwards the C++ switch of the same name (src/renderer/accel_partitioned.hpp)
// through ForestVk::recompilePipelines so both sides agree. The default below
// only serves stand-alone validation of this file.
#ifndef FOREST_PTLAS_UPDATE_PATH
#define FOREST_PTLAS_UPDATE_PATH 0
#endif


bool isFiniteFloat(float value)
{
  return !(isnan(value) || isinf(value));
}

bool isFiniteVec3(vec3 value)
{
  return isFiniteFloat(value.x) && isFiniteFloat(value.y) && isFiniteFloat(value.z);
}

bool isFiniteMat3(mat3 value)
{
  return isFiniteVec3(value[0]) && isFiniteVec3(value[1]) && isFiniteVec3(value[2]);
}

bool isIllConditionedTransform(mat3x4 transform)
{
  // mat3x4 holds the rows of the 3x4 matrix; .w is the translation.
  mat3 basis = mat3(transform);
  if(!isFiniteMat3(basis) || !isFiniteVec3(vec3(transform[0].w, transform[1].w, transform[2].w)))
    return true;

  float row0Len = length(basis[0]);
  float row1Len = length(basis[1]);
  float row2Len = length(basis[2]);

  if(!isFiniteFloat(row0Len) || !isFiniteFloat(row1Len) || !isFiniteFloat(row2Len))
    return true;

  float minAxis = min(row0Len, min(row1Len, row2Len));
  float maxAxis = max(row0Len, max(row1Len, row2Len));
  if(minAxis < 1.0e-6 || maxAxis / minAxis > 1.0e6)
    return true;

  float det = determinant(basis);
  if(!isFiniteFloat(det) || abs(det) < 1.0e-8)
    return true;

  return false;
}

mat3x4 sanitizeTransform(mat3x4 transform)
{
  return isIllConditionedTransform(transform) ? mat3x4(1.0) : transform;
}

mat3x4 computeNodeBoneTransform3x4(uint32_t  plantIndex,
                                   Plant     plant,
                                   PlantNode node,
                                   uint32_t  plantType,
                                   uint32_t  lod,
                                   float     coeffLodBlend,
                                   uint64_t  nextLodBoneDataAddress)
{
  AnimationProperties props = getAnimationProperties(plantType);

  // Only this LOD's entry, read in place rather than through a copy of the
  // whole UniquePlant indexed with a runtime LOD.
  const PlantLod plantLod = SHIO_ARRAY_ELEM(UniquePlantBuffer, GET_PARAMS().uniquePlants, ut, getPlantUniqueIndex(plant)).lods[lod];

  // Built once per node, not per bone: the wind lookup samples the terrain
  // under the plant, and the player-wake test only lets the plants the player
  // is standing in pay for their transform.
  PlantAnimationContext animCtx = makePlantAnimationContext(plant, plantIndex);

  mat3x4 averageBoneTransform = mat3x4(0.0f);
  float  weightSum            = 0.f;
  for(uint32_t i = 0; i < MAX_BONES_PER_PLANT_NODE; i++)
  {
    BoneWeight boneWeight = node.boneWeights[i];

    const uint32_t boneIndex = boneWeight.boneIndexAndWeight & 0x00FFFFFFu;
    const float    weight    = float(boneWeight.boneIndexAndWeight >> 24) / 255.0;

    if(weight == 0.f || boneIndex == 0x00FFFFFFu)
    {
      continue;
    }

    BoneTransform bindBoneTransform = SHIO_ARRAY_ELEM(BoneTransformBuffer, plantLod.boneTransforms, o, boneIndex);
    BoneData      bindBoneData      = SHIO_ARRAY_ELEM(BoneDataBuffer, plantLod.boneData, o, boneIndex);

    mat3x4 boneTransform = computeLocalBoneTransform3x4(plantIndex, boneIndex, plantLod.boneTransforms, plantLod.boneData,
                                                        props, coeffLodBlend, nextLodBoneDataAddress, animCtx);

    mat3x4 bindPoseTransform = bindBoneTransform.transform;

    // Bounds the walk up the parent chain should the bone data hold a cycle.
    const uint32_t kMaxBoneChainLength = 100u;
    uint32_t       parentBoneIndex     = uint32_t(bindBoneData.parentIndex);
    uint32_t       chainLength         = 0;
    while(parentBoneIndex != uint32_t(BONE_DATA_INDEX_INVALID) && chainLength < kMaxBoneChainLength)
    {
      BoneTransform parentBindBoneTransform = SHIO_ARRAY_ELEM(BoneTransformBuffer, plantLod.boneTransforms, o, parentBoneIndex);
      BoneData      parentBindBoneData      = SHIO_ARRAY_ELEM(BoneDataBuffer, plantLod.boneData, o, parentBoneIndex);

      boneTransform = multiplyAs4x4(computeLocalBoneTransform3x4(plantIndex, parentBoneIndex, plantLod.boneTransforms, plantLod.boneData,
                                                                 props, coeffLodBlend, nextLodBoneDataAddress, animCtx),
                                    boneTransform);
      bindPoseTransform = multiplyAs4x4(parentBindBoneTransform.transform, bindPoseTransform);

      parentBoneIndex = uint32_t(parentBindBoneData.parentIndex);
      chainLength++;
    }

    mat3x4 inverseBindPoseTransform = mat3x4(inverse(mat4(bindPoseTransform)));
    mat3x4 finalBoneTransform       = multiplyAs4x4(boneTransform, inverseBindPoseTransform);
    averageBoneTransform += finalBoneTransform * weight;
    weightSum += weight;
  }

  averageBoneTransform += mat3x4(1.f) * (1.f - weightSum);

  return averageBoneTransform;
}

// Partition bookkeeping of the leaf zone under a world XZ position, as
// resolved by forest_3_z2 / z3 this frame.
ZonePartitionInfo leafZoneInfoAtXZ(vec2 positionOnPlane)
{
  uint32_t zoneIndex = getLeafZoneIndex(SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).sceneSize,
                                        vec3(positionOnPlane.x, 0.f, positionOnPlane.y));

  return SHIO_ARRAY_ELEM(ZonePartitionInfoBuffer, SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).zonePartitionInfo, o, zoneIndex);
}

bool hasUpdatedPartition(Plant plant, uint32_t plantIndex)
{
  return leafZoneInfoAtXZ(getWorldspacePlantPosition(plant, plantIndex).xz).isUpdated != uint16_t(0);
}

uint32_t computePartitionID(Plant plant, uint32_t plantIndex)
{
  return leafZoneInfoAtXZ(getWorldspacePlantPosition(plant, plantIndex).xz).partitionIndex;
}

bool hasUpdatedPartition(mat3x4 trn)
{
  return leafZoneInfoAtXZ(vec2(trn[0].w, trn[2].w)).isUpdated != uint16_t(0);
}

uint32_t computePartitionID(mat3x4 trn)
{
  return leafZoneInfoAtXZ(vec2(trn[0].w, trn[2].w)).partitionIndex;
}

// Reserves one output record per active invocation with a single atomicAdd
// per subgroup on the counter at `counterAddress` (each invocation
// lands at base + its exclusive ballot count) and counts the batch in the
// readback: updateInstanceCount for PTLAS updates (FOREST_PTLAS_UPDATE_PATH),
// writeInstanceCount otherwise.
uint32_t subgroupReserve(uint64_t counterAddress, bool countAsUpdate)
{
  uvec4    mask     = subgroupBallot(true);
  uint32_t count    = subgroupBallotBitCount(mask);
  uint32_t myOffset = subgroupBallotExclusiveBitCount(mask);

  uint32_t baseIndex = 0;
  if(subgroupElect())
  {
    baseIndex = atomicAdd(SHIO_ARRAY_ELEM(U32Buffer, counterAddress, d, 0), count);
    if(countAsUpdate)
      atomicAdd(SHADER_OUTPUT(updateInstanceCount), count);
    else
      atomicAdd(SHADER_OUTPUT(writeInstanceCount), count);
  }
  baseIndex = subgroupBroadcastFirst(baseIndex);
  return baseIndex + myOffset;
}

void main()
{
  uint32_t itemIndex = gl_GlobalInvocationID.x;
  if(itemIndex >= GET_PARAMS().itemsListsCount)
  {
    return;
  }

  PartitionedAccelerationStructureInstanceFlagsNV defaultFlags =
      VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_FORCE_OPAQUE_BIT_NV
      | VK_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_NV;

  PtlasItem item = SHIO_ARRAY_ELEM(PtlasItemBuffer, SHADER_OUTPUT(itemsList), i, itemIndex);

  // Evaluate all path predicates up-front so the path classification
  // section below is straight-line; this minimizes warp divergence in
  // the common "skip" cases.
  bool isInactive = (item.flags & PTLAS_ITEM_FLAG_ACTIVE) == 0 && GET_PARAMS().resetPtlas == 0;

  if(isInactive)
  {
    return;
  }

  if(GET_PARAMS().pickQueryInstanceIndex != ~0u && item.instanceIndex == GET_PARAMS().pickQueryInstanceIndex)
    SHADER_OUTPUT(pickResultNodeIndex) = item.nodeIndexInPlant;

  bool shouldRemove         = (item.flags & PTLAS_ITEM_FLAG_REMOVE_FROM_PTLAS) != 0 || GET_PARAMS().resetPtlas == 1;
  bool hasInvalidPlantIndex = (item.plantIndex == ~0u);

  // Early reads for pixel counter updates (needed by most paths)
  uint32_t existingPackedPC = 0u;
  if(!hasInvalidPlantIndex)
  {
    existingPackedPC = SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer,
                                       SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).perInstanceIndexMetadata, i, item.instanceIndex)
                           .packedPixelCounters;
  }

  if(GET_PARAMS().freezeLod != 0)
  {
    uint32_t previousPC = getPixelCounterPrevious(existingPackedPC);
    existingPackedPC    = packPixelCounters(previousPC, previousPC);
  }

  // Conditional plant data reads (only when needed)
  bool     shouldSkipVisibility = false;
  bool     nodeIndexOutOfBounds = false;
  bool     shouldSkipAnimation  = false;
  uint32_t plantState           = uint32_t(0);

  // The plant record and its unique-plant index are loaded once here; every
  // later path that reads them (skip-vis / skip-anim / full process) is only
  // reachable when this block ran. The one write to the record, in the
  // render-mode update at the end of main, goes through the buffer element.
  Plant    plant;
  uint32_t uniquePlantIndex = 0u;
  if(!hasInvalidPlantIndex && !shouldRemove)
  {
    plant            = SHIO_ARRAY_ELEM(PlantBuffer, GET_PARAMS().plants, t, item.plantIndex);
    uniquePlantIndex = getPlantUniqueIndex(plant);
#define UNIQUE_PLANT SHIO_ARRAY_ELEM(UniquePlantBuffer, GET_PARAMS().uniquePlants, ut, uniquePlantIndex)
    plantState = SHIO_ARRAY_ELEM(U32Buffer, GET_PARAMS().plantStates, d, item.plantIndex);

    uint32_t currentLod  = getPlantCurrentRenderLod(plantState);
    uint32_t previousLod = getPlantPreviousRenderLod(plantState);

    // RENDER_LOD_NONE (127) and every other non-group value outside the
    // physical LOD array must never index UNIQUE_PLANT.lods[]. Route a stale
    // item through the removal path and preserve the first failure in the
    // readback buffer for diagnosis.
    if(currentLod != RENDER_LOD_GROUP && currentLod >= RENDER_PLANT_LOD_COUNT)
    {
      recordInvalidPlantLod(6, itemIndex, item.plantIndex, item.flags, plantState, currentLod);
      shouldRemove = true;
    }

    if(!shouldRemove && currentLod == RENDER_LOD_GROUP)
    {
      shouldSkipVisibility = (currentLod == previousLod);

      // A group proxy is a single node.
      if(!shouldSkipVisibility)
        nodeIndexOutOfBounds = (item.nodeIndexInPlant >= 1);
    }
    else if(!shouldRemove)
    {
      // Visibility check
      if((item.flags & PTLAS_ITEM_FLAG_IS_IN_PTLAS) != 0)
      {
        shouldSkipVisibility =
            (GET_PARAMS().useVisibilityBasedUpdate != 0 && GET_PARAMS().resetPtlas == 0 && currentLod == previousLod
             && getPixelCounterCurrent(existingPackedPC) < GET_PARAMS().lodSpecs[currentLod].animMinimalScreenCoverage);
      }

      // Element bounds check
      if(!shouldSkipVisibility)
      {
        nodeIndexOutOfBounds = (item.nodeIndexInPlant >= UNIQUE_PLANT.lods[currentLod].nodeCount);
      }

      // Animation check
      if(!nodeIndexOutOfBounds && !shouldSkipVisibility)
      {
        // animation is disabled when fade out is enabled with blend factor of 1.0
        bool animating = !(getFadeAnimation(plantState) && getPlantLodBlendFactor(plantState) == 255);
        shouldSkipAnimation =
            (currentLod == previousLod) && (GET_PARAMS().resetPtlas == 0) && GET_PARAMS().frameIndex != 0 && !animating;
      }
    }
  }


  // Classify each thread into exactly one of the 7 paths described in
  // the file header; predicates above were precomputed to keep this part
  // straight-line.
  bool pathInactive     = isInactive;
  bool pathRemoval      = !pathInactive && shouldRemove;
  bool pathInvalidPlant = !pathInactive && !pathRemoval && hasInvalidPlantIndex;
  bool pathSkipBounds   = !pathInactive && !pathRemoval && !pathInvalidPlant && nodeIndexOutOfBounds;
  bool pathSkipVis      = !pathInactive && !pathRemoval && !pathInvalidPlant && !pathSkipBounds && shouldSkipVisibility;
  bool pathSkipAnim = !pathInactive && !pathRemoval && !pathInvalidPlant && !pathSkipBounds && !pathSkipVis && shouldSkipAnimation;

  if(pathSkipVis || pathSkipAnim)
  {
    bool wasPartitionUpdated = false;
    if(getPlantCurrentRenderLod(plantState) == RENDER_LOD_GROUP)
    {
      uint32_t groupNodeIndex = SHIO_ARRAY_ELEM(GroupBuffer, GET_PARAMS().groups, g, getGroupIndex(plant.groupId)).nodeIndex;
      PlantNode groupNode = SHIO_ARRAY_ELEM(PlantNodeBuffer, GET_PARAMS().plantNodes, tn, groupNodeIndex);

      wasPartitionUpdated = hasUpdatedPartition(groupNode.transform);
    }
    else
    {
      wasPartitionUpdated = hasUpdatedPartition(plant, item.plantIndex);
    }
    pathSkipVis  = pathSkipVis && !wasPartitionUpdated;
    pathSkipAnim = pathSkipAnim && !wasPartitionUpdated;
  }

  bool pathFullProcess = !pathInactive && !pathRemoval && !pathInvalidPlant && !pathSkipBounds && !pathSkipVis && !pathSkipAnim;

  // PATH 1: inactive items - no-op.

  // PATH 2: removal — emit zeroed instance descriptor (or PTLAS write
  // with mask 0) and reset the item; forest_4 already pushed the slot onto
  // the free ring.
  if(pathRemoval)
  {
    if(GET_PARAMS().useRegularTlas != 0)
    {
      AccelerationStructureInstanceKHR instanceDesc = makeTlasInstanceDesc(zeroTransform3x4(), 0u, 0u, 0u, 0u, 0ul);
      SHIO_ARRAY_ELEM(AccelerationStructureInstanceKHRBuffer, GET_PARAMS().tlasInstanceDescriptors, inst, item.instanceIndex) =
          instanceDesc;
    }
    else
    {
      // PTLAS removal: one atomicAdd on the write counter per active subgroup
      // (see subgroupReserve).
      uint32_t instanceWriteIndex = subgroupReserve(GET_PARAMS().writeInstancesCounterAddress, false);

      // Every removal goes to partition 0 with mask 0.
      PartitionedAccelerationStructureWriteInstanceDataNV instanceData =
          makePtlasWriteInstance(mat3x4(0), 0u, 0x0u, 0u, defaultFlags, item.instanceIndex, 0u, 0ul);

      SHIO_ARRAY_ELEM(PartitionedAccelerationStructureWriteInstanceDataNVBuffer, GET_PARAMS().writeInstances, wi,
                      instanceWriteIndex) = instanceData;
    }

    SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer, SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).perInstanceIndexMetadata,
                    i, item.instanceIndex) = makeRemovalMetadata(0 | (RENDER_LOD_NONE << 24));

    SHIO_ARRAY_ELEM(PtlasItemBuffer, SHADER_OUTPUT(itemsList), i, itemIndex).flags      = PTLAS_ITEM_FLAG_NONE;
    SHIO_ARRAY_ELEM(PtlasItemBuffer, SHADER_OUTPUT(itemsList), i, itemIndex).plantIndex = ~0u;
  }

  // PATH 3: plant index slot is sentinel (~0u) — defensive only. Just
  // pingpong the pixel counter so the renderer's history doesn't go stale.
  if(pathInvalidPlant)
  {
    PerInstanceIndexMetadata invalidMetadata =
        SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer,
                        SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).perInstanceIndexMetadata, i, item.instanceIndex);
    invalidMetadata.packedPixelCounters              = pixelCounterPingpong(existingPackedPC);
    invalidMetadata.instanceForestPlantIndex_updated = 0x7FFFFFFF;
    SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer, SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).perInstanceIndexMetadata,
                    i, item.instanceIndex)           = invalidMetadata;
  }

  // PATHS 4 / 5 / 6: skip-visibility / skip-bounds / skip-animation —
  // the existing PTLAS entry is still valid; just refresh the pixel
  // counter and clear the high "updated" bit in the per-instance plant
  // index (the renderer uses that bit to invalidate temporal history).
  if(pathSkipVis || pathSkipBounds || pathSkipAnim)
  {
    PerInstanceIndexMetadata skipMetadata =
        SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer,
                        SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).perInstanceIndexMetadata, i, item.instanceIndex);
    skipMetadata.packedPixelCounters = pixelCounterPingpong(existingPackedPC);
    skipMetadata.instanceForestPlantIndex_updated &= 0x7FFFFFFF;
    SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer, SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).perInstanceIndexMetadata,
                    i, item.instanceIndex) = skipMetadata;

    // Update render mode flags if needed
    if(getPlantRenderModeUpdated(plantState))
    {
      setPlantRenderModeUpdated(SHIO_ARRAY_ELEM(U32Buffer, GET_PARAMS().plantStates, d, item.plantIndex), false);
    }
  }

  // PATH 7: full PTLAS write — animate the plant node, build a
  // sanitized world-space transform, allocate an output slot through
  // a subgroup-cooperative atomicAdd, and tag the partition.
  if(pathFullProcess)
  {
    uint32_t currentLod  = getPlantCurrentRenderLod(plantState);
    uint32_t previousLod = getPlantPreviousRenderLod(plantState);
    uint32_t plantType   = getPlantType(plantState);

    // Update pixel counters first
    PerInstanceIndexMetadata metadata =
        SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer,
                        SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).perInstanceIndexMetadata, i, item.instanceIndex);
    metadata.packedPixelCounters = pixelCounterPingpong(existingPackedPC);

    // The LOD branches below fill in the transform, instance ID and BLAS.
    uint32_t instanceIndex = item.instanceIndex;
    PartitionedAccelerationStructureWriteInstanceDataNV instanceData = makePtlasWriteInstance(
        mat3x4(0), 0u, 0u, 0u, 0u, instanceIndex, VK_PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV, 0ul);

    uint32_t instMask = 0xFF;
    if(GET_PARAMS().selectedPlantIndex != ~0u)
    {
      bool isSelected = (item.plantIndex == GET_PARAMS().selectedPlantIndex);
      if(GET_PARAMS().selectedNodeIndexInPlant != ~0u)
        isSelected = isSelected && (item.nodeIndexInPlant == GET_PARAMS().selectedNodeIndexInPlant);
      instMask = isSelected ? 0xFFu : 0x7Fu;
    }
    // Plants are foliage to the PLAYER: clear the solid bit so the player probe
    // traces through them rather than treating a leaf card as a ledge. The
    // BULKY bit stays set, because a tree is exactly the case where the two
    // questions disagree -- you walk through the branches, an aircraft does not
    // fly through the canopy. Shading rays cull on 0xFF / 0xFE and match on
    // bits 3..6, so nothing they see changes.
    // See renderer/raytrace_cull_mask.h.
    instanceData.instanceMask  = instMask & ~RT_INSTANCE_VISIBILITY_SOLID_BIT;
    instanceData.instanceFlags = defaultFlags;

    if(currentLod == RENDER_LOD_GROUP)
    {
      uint32_t groupNodeIndex = SHIO_ARRAY_ELEM(GroupBuffer, GET_PARAMS().groups, g, getGroupIndex(plant.groupId)).nodeIndex;
      PlantNode groupNode = SHIO_ARRAY_ELEM(PlantNodeBuffer, GET_PARAMS().plantNodes, tn, groupNodeIndex);

      instanceData.transform             = sanitizeTransform(groupNode.transform);
      instanceData.instanceID            = groupNode.uniqueInstanceIndex;
      instanceData.accelerationStructure = groupNode.accelerationStructure;
      if(GET_PARAMS().useRegularTlas == 0)
        instanceData.partitionIndex = computePartitionID(instanceData.transform);
    }
    else
    {
      uint32_t  nodeIndex      = UNIQUE_PLANT.lods[currentLod].rootNodeIndex + item.nodeIndexInPlant;
      PlantNode node           = SHIO_ARRAY_ELEM(PlantNodeBuffer, GET_PARAMS().plantNodes, tn, nodeIndex);
      float     lodBlendFactor = float(getPlantLodBlendFactor(plantState)) / 255.0;
      uint32_t  nextLod        = min(currentLod + 1, RENDER_PLANT_LOD_COUNT - 1);
      uint64_t  nextBoneData   = (nextLod != currentLod) ? UNIQUE_PLANT.lods[nextLod].boneData : 0ul;
      if(getFadeAnimation(plantState))
      {
        nextBoneData = 0ul;
      }
      // Fading: a null next-LOD bone data address mixes the amplitudes toward
      // zero; otherwise they mix toward the merge-target bone of the next LOD
      // (zero for a bone without one).
      float coeffBlend = (getFadeAnimation(plantState) || nextLod != currentLod) ? lodBlendFactor : 0.0;

      mat3x4 transform3x4 = computeNodeBoneTransform3x4(item.plantIndex, plant, node, plantType, currentLod, coeffBlend, nextBoneData);

      transform3x4 = multiplyAs4x4(transform3x4, node.transform);

      instanceData.transform = sanitizeTransform(multiplyAs4x4(getPlantTransform(plant, item.plantIndex), transform3x4));
      instanceData.instanceID            = node.uniqueInstanceIndex;
      instanceData.accelerationStructure = node.accelerationStructure;

      if(GET_PARAMS().useRegularTlas == 0 && (GET_PARAMS().lodSpecs[currentLod].flags & LOD_FLAG_GLOBAL_PARTITION) == 0)
      {
        instanceData.partitionIndex = computePartitionID(plant, item.plantIndex);
      }
    }


    uint32_t flags = 0;
    if(plantType == PLANT_TYPE_LARGE || plantType == PLANT_TYPE_MEDIUM)
    {
      flags |= INSTANCE_FLAG_USE_ALBEDO_FIX;
    }

#if FOREST_PTLAS_UPDATE_PATH
    // Refresh a resident instance in place instead of rewriting it. An
    // UPDATE_INSTANCE record re-points the BLAS and hit-group offset but keeps
    // the partition and the transform the instance was written with, so it is
    // only valid for a plant that is already in the PTLAS, is not being reset,
    // stays in its partition and did not move. With the current item scheme a
    // LOD switch frees every item of the plant (forest_4) and forest_5
    // allocates fresh ones, so useUpdate never holds and this branch emits
    // nothing; the path needs items kept across LOD switches first.
    bool useUpdate = (item.flags & PTLAS_ITEM_FLAG_IS_IN_PTLAS) != 0 && GET_PARAMS().resetPtlas == 0
                     && previousLod != currentLod && previousLod != RENDER_LOD_NONE
                     && (metadata.partitionIndex_flags & 0x00FFFFFFu) == (instanceData.partitionIndex & 0x00FFFFFFu)
                     && instanceData.transform == metadata.previousTransform;
#else
    // Update path compiled out: every PTLAS instance takes the write branch.
    const bool useUpdate = false;
#endif

    if(GET_PARAMS().useRegularTlas != 0)
    {
      AccelerationStructureInstanceKHR instanceDesc =
          makeTlasInstanceDesc(instanceData.transform, instanceData.instanceID, instanceData.instanceMask & 0xFFu,
                               instanceData.instanceContributionToHitGroupIndex, instanceData.instanceFlags & 0xFFu,
                               instanceData.accelerationStructure);

      SHIO_ARRAY_ELEM(AccelerationStructureInstanceKHRBuffer, GET_PARAMS().tlasInstanceDescriptors, inst,
                      instanceData.instanceIndex) = instanceDesc;
    }
#if FOREST_PTLAS_UPDATE_PATH
    else if(useUpdate)
    {
      markPartitionUpdated(instanceData.partitionIndex);

      uint32_t instanceUpdateIndex = subgroupReserve(GET_PARAMS().updateInstancesCounterAddress, true);

      PartitionedAccelerationStructureUpdateInstanceDataNV update;
      update.instanceIndex                       = instanceData.instanceIndex;
      update.instanceContributionToHitGroupIndex = instanceData.instanceContributionToHitGroupIndex;
      update.accelerationStructure               = instanceData.accelerationStructure;
      SHIO_ARRAY_ELEM(PartitionedAccelerationStructureUpdateInstanceDataNVBuffer, GET_PARAMS().updateInstances, ui,
                      instanceUpdateIndex)       = update;
    }
#endif
    else
    {
      markPartitionWritten(instanceData.partitionIndex);

      uint32_t instanceWriteIndex = subgroupReserve(GET_PARAMS().writeInstancesCounterAddress, false);

      metadata.instanceWriteIndex_lod     = instanceWriteIndex | (metadata.instanceWriteIndex_lod & 0xFF000000);
      SHIO_ARRAY_ELEM(PartitionedAccelerationStructureWriteInstanceDataNVBuffer, GET_PARAMS().writeInstances, wi,
                      instanceWriteIndex) = instanceData;
    }

    // Transform-changed test shared by the regular-TLAS and PTLAS-write paths;
    // a PTLAS update (FOREST_PTLAS_UPDATE_PATH) keeps the transform it was
    // written with, so it is left out. A LOD switch always counts as a change
    // and re-seeds the cached transform, otherwise the new transform is
    // compared against it.
    if(GET_PARAMS().useRegularTlas != 0 || !useUpdate)
    {
      mat3x4 currentTransform = metadata.previousTransform;

      if(previousLod != currentLod)
      {
        metadata.previousTransform = instanceData.transform;
        flags |= INSTANCE_FLAG_TRANSFORM_CHANGED;
      }
      else
      {
        if(instanceData.transform != currentTransform)
          flags |= INSTANCE_FLAG_TRANSFORM_CHANGED;
      }
    }

    metadata.partitionIndex_flags             = (instanceData.partitionIndex & 0x00FFFFFFu) | (flags << 24);
    metadata.instanceWriteIndex_lod           = (metadata.instanceWriteIndex_lod & 0x00FFFFFFu) | (currentLod << 24);
    metadata.instanceForestPlantIndex_updated = item.plantIndex | 0x80000000;

    SHIO_ARRAY_ELEM(PerInstanceIndexMetadataBuffer,
                    SHIO_FIELD(SceneBuffer, GET_PARAMS().scene, s).perInstanceIndexMetadata, i, instanceIndex) = metadata;
    SHIO_ARRAY_ELEM(PtlasItemBuffer, SHADER_OUTPUT(itemsList), i, itemIndex).flags |= PTLAS_ITEM_FLAG_IS_IN_PTLAS | PTLAS_ITEM_FLAG_ACTIVE;

    // Handle render mode updates
    if(getPlantRenderModeUpdated(plantState))
    {
      if(currentLod != RENDER_LOD_GROUP && UNIQUE_PLANT.lods[currentLod].nodeCount == 1)
      {
        setPlantSingleInstanceIndex(SHIO_ARRAY_ELEM(PlantBuffer, GET_PARAMS().plants, t, item.plantIndex), item.instanceIndex);
      }
      setPlantRenderModeUpdated(SHIO_ARRAY_ELEM(U32Buffer, GET_PARAMS().plantStates, d, item.plantIndex), false);
    }
  }
}
