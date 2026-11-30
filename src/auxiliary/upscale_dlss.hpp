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
#pragma once

// DLSS Ray Reconstruction (DLSS-RR / DLSS_D) integration via raw NGX.
//
// This file owns NGX directly — see upscale_streamline.{hpp,cpp} for the
// separate Streamline (DLSS-G) path. Both can be live in the same process,
// in which case Streamline's interposer wraps the NGX entry points. The
// shutdown ordering between the two is load-bearing: release NGX features
// before slShutdown(), and treat NGX FAIL_NotInitialized in our own
// deinit() as soft success because SL has already torn NGX down for us.
//
// `NgxContext`            — per-app NGX init / parameter object.
// `DlssRayReconstruction` — the DLSS-RR feature, or DLSS Super Resolution when
//                           m_useRR is false (the `useRR` setting). The two share the same
//                           `cmdInit`/`cmdDenoise` plumbing; the bool flips
//                           which evaluate path runs and which input subset
//                           is required (RR needs normals/roughness/albedo;
//                           SR doesn't).

#include <vulkan/vulkan_core.h>

#include "nvvk/resource_allocator.hpp"
#include "project_identity.hpp"

#include "nvsdk_ngx_vk.h"
#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_defs_dlssd.h>

#include <glm/glm.hpp>

#include <array>
#include <filesystem>
#include <vector>
#include <string>


class NgxContext
{
public:
  struct ApplicationInfo
  {
    std::string           engineVersion = project_identity::kEngineVersion;
    std::string           projectId     = project_identity::kProjectId;
    std::filesystem::path applicationPath;
    NVSDK_NGX_EngineType  engineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
  };

  struct InitInfo
  {
    VkInstance              instance       = VK_NULL_HANDLE;
    VkPhysicalDevice        physicalDevice = VK_NULL_HANDLE;
    VkDevice                device         = VK_NULL_HANDLE;
    NVSDK_NGX_Logging_Level loggingLevel   = NVSDK_NGX_LOGGING_LEVEL_OFF;
    ApplicationInfo         appInfo        = {};
  };


  [[nodiscard]] NVSDK_NGX_Result init(const InitInfo& info);

  NVSDK_NGX_Result deinit();


  const NVSDK_NGX_Parameter* getNgxParams() const { return m_ngxParams; }
  NVSDK_NGX_Parameter*       getNgxParams() { return m_ngxParams; }

  const std::filesystem::path& getApplicationPath() const { return m_initInfo.appInfo.applicationPath; }
  const ApplicationInfo&       getApplicationInfo() const { return m_initInfo.appInfo; }

  VkDevice getDevice() const { return m_initInfo.device; }

  VkInstance       getInstance() const { return m_initInfo.instance; }
  VkPhysicalDevice getPhysicalDevice() const { return m_initInfo.physicalDevice; }

private:
  InitInfo             m_initInfo  = {};
  NVSDK_NGX_Parameter* m_ngxParams = nullptr;
};


class DlssRayReconstruction
{
public:
  static NVSDK_NGX_Result getRequiredInstanceExtensions(const NgxContext::ApplicationInfo&  appInfo,
                                                        std::vector<VkExtensionProperties>& extensions);
  static NVSDK_NGX_Result getRequiredDeviceExtensions(const NgxContext& context, std::vector<VkExtensionProperties>& extensions);


  enum ResourceType
  {
    eColorIn,
    eColorOut,
    eDiffuseAlbedo,
    eSpecularAlbedo,
    eSpecularMotionVector,
    eNormalRoughness,
    eRoughness,
    eMotionVector,
    eDepth,
    eResourceTypeCount
  };


  struct SupportedSizes
  {
    VkExtent2D minSize;
    VkExtent2D maxSize;
    VkExtent2D optimalSize;
  };


  static bool querySupport(const NgxContext& context);

  struct SupportedSizeInfo
  {
    VkExtent2D                  outputSize;
    NVSDK_NGX_PerfQuality_Value perfQualityValue = NVSDK_NGX_PerfQuality_Value_MaxQuality;
  };

  NVSDK_NGX_Result querySupportedInputSizes(NgxContext& context, const SupportedSizeInfo& info, SupportedSizes* sizes);

  struct InitInfo
  {
    bool       packedNormalRoughness = true;
    bool       hardwareDepth         = true;
    VkExtent2D inputSize{};
    VkExtent2D outputSize{};
    // GPU node mask, change only if using a system with multiple GPUs
    uint32_t creationNodeMask   = 0x1;
    uint32_t visibilityNodeMask = 0x1;
  };

  NVSDK_NGX_Result cmdInit(VkCommandBuffer cmd, NgxContext& context, const InitInfo& info);
  NVSDK_NGX_Result deinit();

  // True when a feature exists that was created for the other depth type: NGX
  // reads InitInfo::hardwareDepth only at creation.
  bool featureDepthTypeDiffers(bool hardwareDepth) const
  {
    return (m_handleRR != nullptr || m_handleSR != nullptr) && m_initInfo.hardwareDepth != hardwareDepth;
  }


  struct Resource
  {
    ResourceType            type;
    VkImage                 image;
    VkImageView             imageView;
    VkFormat                format;
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  };


  void setResource(const Resource& resource);


  struct DenoiseInfo
  {
    glm::vec2 jitter;
    glm::mat4 modelView;
    glm::mat4 projection;
    bool      reset = false;
  };

  NVSDK_NGX_Result cmdDenoise(VkCommandBuffer cmd, NgxContext& context, const DenoiseInfo& info);

  bool m_useRR = true;
  // Default RR preset used when the config/CLI does not override it. Preset F
  // is the RR2 default model in the bundled NGX SDK.
  NVSDK_NGX_RayReconstruction_Hint_Render_Preset m_preset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F;

private:
  InitInfo                                              m_initInfo  = {};
  NVSDK_NGX_Handle*                                     m_handleRR  = {};
  NVSDK_NGX_Handle*                                     m_handleSR  = {};
  std::array<NVSDK_NGX_Resource_VK, eResourceTypeCount> m_resources = {};
};
