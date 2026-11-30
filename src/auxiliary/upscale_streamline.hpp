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

#pragma once

// Streamline (DLSS-G / Frame Generation + Reflex + PCL) integration.
//
// Strict separation from `upscale_dlss.{cpp,hpp}`:
//   - This file owns Streamline (sl.interposer.dll, sl.dlss_g.dll, etc.)
//     and uses the SL API for DLSS-G, Reflex, and PCL markers.
//   - upscale_dlss.{cpp,hpp} owns DLSS-RR via raw NGX.
// Both can be live in the same process. When SL is loaded its interposer
// wraps the NGX entry points, which forces a strict shutdown order:
// release NGX features first, then slShutdown(), only then the app's own
// NgxContext::deinit. Skipping or reordering steps leaves dangling NGX
// handles or strands the interposer with hooked thunks still in flight.
//
// Build configurations: `USE_STREAMLINE_FG` selects between the real
// integration and a no-op stub (below) so builds without FG can include
// this header verbatim without dragging in sl_*.h.
//
// Public surface highlights:
//   - init / deinit and queryDlssgVulkanRequirements (queue + extension
//     requirements that the app must satisfy at device creation time).
//   - setConstants(...) once per frame BEFORE evaluateFrameGeneration.
//   - evaluateFrameGeneration sets the sl::ResourceTag set for DLSS-G; the
//     actual frame interpolation runs on SL's intercepted Present path.
//   - markReflex* are PCL latency markers; SL uses them to compute the
//     reflex cadence and to align FG with present timing.

#include <cstdint>
#include <string>
#include <vector>
#include <vulkan/vulkan_core.h>
#include <glm/glm.hpp>
#include "project_identity.hpp"

#ifdef USE_STREAMLINE_FG

#include <sl.h>
#include <sl_consts.h>
#include <sl_core_types.h>
#include <sl_helpers_vk.h>
#include <sl_dlss_g.h>
#include <sl_reflex.h>

class StreamlineIntegration
{
public:
  struct InitInfo
  {
    VkInstance       instance            = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice      = VK_NULL_HANDLE;
    VkDevice         device              = VK_NULL_HANDLE;
    uint32_t         applicationId       = 0;
    uint32_t         graphicsQueueFamily = 0;
    uint32_t         graphicsQueueIndex  = 0;
    uint32_t         computeQueueFamily  = 0;
    uint32_t         computeQueueIndex   = 0;
    const char*      projectId           = project_identity::kProjectId;
    const char*      engineVersion       = project_identity::kEngineVersion;
  };

  struct VulkanRequirements
  {
    bool                     valid                          = false;
    uint32_t                 vkNumGraphicsQueuesRequired    = 0;
    uint32_t                 vkNumComputeQueuesRequired     = 0;
    uint32_t                 vkNumOpticalFlowQueuesRequired = 0;
    std::vector<std::string> instanceExtensions;
    std::vector<std::string> deviceExtensions;
    std::vector<std::string> features12;
    std::vector<std::string> features13;
  };

  struct ConstantsInfo
  {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 prevView;
    glm::mat4 prevProj;
    glm::vec2 jitter{};
    bool      reset                      = false;
    float     nearPlane                  = 0.1f;
    float     farPlane                   = 10000.0f;
    float     fovYRadians                = 1.0f;
    float     aspectRatio                = 1.0f;
    bool      depthInverted              = false;
    bool      motionVectorsIncludeCamera = true;
    bool      motionVectorsJittered      = false;
    // MV-buffer dimensions in pixels. Used to compute sl::Constants::mvecScale
    // when MVs are stored in render-resolution pixel units (the convention
    // used by this app's RT shaders). 0 = leave mvecScale = (1,1).
    uint32_t motionVectorsWidth  = 0;
    uint32_t motionVectorsHeight = 0;
  };

  struct EvaluateInfo
  {
    VkCommandBuffer cmd        = VK_NULL_HANDLE;
    uint32_t        frameIndex = 0;

    // Pre-UI, final scene color that FG should interpolate.
    VkImage       hudlessColorImage  = VK_NULL_HANDLE;
    VkImageView   hudlessColorView   = VK_NULL_HANDLE;
    VkFormat      hudlessColorFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D    hudlessColorExtent{};
    VkImageLayout hudlessColorLayout = VK_IMAGE_LAYOUT_GENERAL;

    // Optional but recommended inputs.
    VkImage       depthImage  = VK_NULL_HANDLE;
    VkImageView   depthView   = VK_NULL_HANDLE;
    VkFormat      depthFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D    depthExtent{};
    VkImageLayout depthLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkImage       motionVectorsImage  = VK_NULL_HANDLE;
    VkImageView   motionVectorsView   = VK_NULL_HANDLE;
    VkFormat      motionVectorsFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D    motionVectorsExtent{};
    VkImageLayout motionVectorsLayout = VK_IMAGE_LAYOUT_GENERAL;

    // Swapchain image being presented.
    VkImage       backbufferImage  = VK_NULL_HANDLE;
    VkImageView   backbufferView   = VK_NULL_HANDLE;
    VkFormat      backbufferFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D    backbufferExtent{};
    VkImageLayout backbufferLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    // Backbuffer subrect (swapchain pixels) for DLSS-G "Final Color
    // Subrect" mode. SL runs FG inside this rect; outside, it copies the
    // backbuffer verbatim onto each generated frame so ImGui panels can
    // never warp. extent==0 -> no subrect, SL runs FG over the whole
    // backbuffer. The marshaling into sl::Extent must respect its
    // { top, left, width, height } field order (not VkRect2D's
    // { offset.x, offset.y, ... }).
    VkRect2D sceneRect{};
  };

  struct FrameGenerationState
  {
    bool     valid                      = false;
    uint32_t statusMask                 = 0;
    uint32_t numFramesActuallyPresented = 1;
    uint32_t numFramesToGenerateMax     = 1;
    uint64_t estimatedVRAMUsageInBytes  = 0;
    bool     vsyncSupportAvailable      = false;
  };

  struct SupportDiagnostics
  {
    bool     valid                = false;
    int32_t  fgSupportResult      = 0;
    bool     requirementsValid    = false;
    uint32_t requirementFlags     = 0;
    uint32_t osDetectedMajor      = 0;
    uint32_t osDetectedMinor      = 0;
    uint32_t osDetectedBuild      = 0;
    uint32_t osRequiredMajor      = 0;
    uint32_t osRequiredMinor      = 0;
    uint32_t osRequiredBuild      = 0;
    uint32_t driverDetectedMajor  = 0;
    uint32_t driverDetectedMinor  = 0;
    uint32_t driverDetectedBuild  = 0;
    uint32_t driverRequiredMajor  = 0;
    uint32_t driverRequiredMinor  = 0;
    uint32_t driverRequiredBuild  = 0;
    bool     hybridGraphicsLikely = false;
  };

  [[nodiscard]] bool init(const InitInfo& info);
  void               deinit();
  static bool        queryDlssgVulkanRequirements(VulkanRequirements& outRequirements,
                                                  const char*         projectId     = project_identity::kProjectId,
                                                  const char*         engineVersion = project_identity::kEngineVersion);

  bool     isInitialized() const { return m_initialized; }
  bool     isFrameGenerationSupported() const { return m_fgSupported; }
  bool     isFrameGenerationEnabled() const { return m_fgEnabled; }
  void     setFrameGenerationEnabled(bool enabled);
  uint32_t getNumFramesToGenerate() const { return m_dlssgOptions.numFramesToGenerate; }
  void     setNumFramesToGenerate(uint32_t numFramesToGenerate);

  sl::DLSSGQueueParallelismMode getQueueParallelismMode() const { return m_dlssgOptions.queueParallelismMode; }
  void                          setQueueParallelismMode(sl::DLSSGQueueParallelismMode mode);

  bool     getFlagRetainResourcesWhenOff() const;
  void     setFlagRetainResourcesWhenOff(bool enabled);
  bool     getFlagRequestVRAMEstimate() const;
  void     setFlagRequestVRAMEstimate(bool enabled);
  bool     getFlagShowOnlyInterpolatedFrame() const;
  void     setFlagShowOnlyInterpolatedFrame(bool enabled);
  bool     getFlagFullscreenMenuDetection() const;
  void     setFlagFullscreenMenuDetection(bool enabled);
  bool     getFlagDynamicResolutionEnabled() const;
  void     setFlagDynamicResolutionEnabled(bool enabled);
  uint32_t getDynamicResolutionWidth() const { return m_dlssgOptions.dynamicResWidth; }
  uint32_t getDynamicResolutionHeight() const { return m_dlssgOptions.dynamicResHeight; }
  void     setDynamicResolutionSize(uint32_t width, uint32_t height);

  bool                        isReflexAvailable() const { return m_reflexAvailable; }
  sl::ReflexMode              getReflexMode() const { return m_reflexOptions.mode; }
  void                        setReflexMode(sl::ReflexMode mode);
  uint32_t                    getReflexFrameLimitUs() const { return m_reflexOptions.frameLimitUs; }
  void                        setReflexFrameLimitUs(uint32_t frameLimitUs);
  const FrameGenerationState& getFrameGenerationState() const { return m_fgState; }
  const SupportDiagnostics&   getSupportDiagnostics() const { return m_supportDiagnostics; }
  bool                        isHardwareSchedulingKnown() const { return m_hagsKnown; }
  bool                        isHardwareSchedulingEnabled() const { return m_hagsEnabled; }
  bool                        isHybridGraphicsLikely() const { return m_supportDiagnostics.hybridGraphicsLikely; }
  void                        refreshFrameGenerationState();
  void                        refreshSupportDiagnostics();
  void                        markReflexRenderSubmitStart(uint32_t frameIndex);
  void                        markReflexRenderSubmitEnd(uint32_t frameIndex);
  void                        markReflexPresentStart(uint32_t frameIndex);
  void                        markReflexPresentEnd(uint32_t frameIndex);
  // Aggressive queue mode (eBlockNoClientQueues) only: Streamline requires the
  // app to wait until DLSS-G has consumed the tagged inputs of the presented
  // frame before it rewrites them. The capture runs on the present thread after
  // each present; the wait runs before the next frame's submit.
  void captureFrameGenerationInputsFence();
  void waitForFrameGenerationInputs();

  void setConstants(const ConstantsInfo& info, uint32_t frameIndex);
  void evaluateFrameGeneration(const EvaluateInfo& info);

private:
  void                applyDlssgOptions();
  void                setPclMarker(sl::PCLMarker marker, uint32_t frameIndex);
  void                ensureProxyHooksBound();
  sl::FrameToken*     getOrCreateFrameToken(uint32_t frameIndex);
  static bool         hasFlag(sl::DLSSGFlags flags, sl::DLSSGFlags flag);
  static void         setFlag(sl::DLSSGFlags& flags, sl::DLSSGFlags flag, bool enabled);
  static sl::float4x4 toSlMatrix(const glm::mat4& m);
  static sl::Resource makeVkResource(VkImage image, VkImageView view, VkFormat format, VkExtent2D extent, VkImageLayout layout);

  // -- init() phase helpers --------------------------------------------------
  // One helper per phase of the SL bring-up sequence. The order in init() is
  // load-bearing: phase 1 populates the entry-point pointers phase 4 consumes,
  // phase 4 hooks up the device before phase 6 probes feature support, etc.
  bool loadSlInterposerAndCoreEntryPoints();
  void buildSlPreferences(const InitInfo& info, sl::Preferences& pref) const;
  void logVulkanAndPlatformDiagnostics(const InitInfo& info);
  bool initSlVulkanHookup(const InitInfo& info, const sl::Preferences& pref);
  void loadVulkanProxyHooks(const InitInfo& info);
  void probeSlFeatureSupport(const InitInfo& info);
  void resolvePerFeatureFunctionsAndApplyDefaults();

  bool m_initialized     = false;
  bool m_fgSupported     = false;
  // DLSSGState::inputsProcessingCompletionFence (a timeline semaphore) and the
  // value of the last present; null when there is nothing to wait for.
  VkDevice    m_device              = VK_NULL_HANDLE;
  VkSemaphore m_fgInputsFence       = VK_NULL_HANDLE;
  uint64_t    m_fgInputsFenceValue  = 0;
  bool        m_fgInputsWaitFailing = false;
  bool m_fgEnabled       = false;
  bool m_reflexAvailable = false;

  sl::ViewportHandle   m_viewport{0};
  sl::DLSSGOptions     m_dlssgOptions{};
  sl::ReflexOptions    m_reflexOptions{};
  FrameGenerationState m_fgState{};
  SupportDiagnostics   m_supportDiagnostics{};
  bool                 m_hagsKnown                      = false;
  bool                 m_hagsEnabled                    = false;
  bool                 m_loggedRequirementsOnce         = false;
  bool                 m_hasCachedFrameToken            = false;
  uint32_t             m_cachedFrameTokenIndex          = 0;
  sl::FrameToken*      m_cachedFrameToken               = nullptr;
  uint32_t             m_fgDiagCounter                  = 0;  // refreshFrameGenerationState() calls, for log throttling
  static constexpr uint32_t kVramEstimateInterval = 60;  // state queries per VRAM estimate (see refreshFrameGenerationState)
  uint32_t             m_vramEstimateCountdown          = 0;
  uint64_t             m_lastVramEstimateBytes          = 0;
  uint32_t             m_diagWindowSetConstants         = 0;
  uint32_t             m_diagWindowSetTag               = 0;
  uint32_t             m_diagWindowRenderSubmitStart    = 0;
  uint32_t             m_diagWindowRenderSubmitEnd      = 0;
  uint32_t             m_diagWindowPresentStart         = 0;
  uint32_t             m_diagWindowPresentEnd           = 0;
  uint32_t             m_diagWindowTokenRequests        = 0;
  uint32_t             m_diagWindowTokenReused          = 0;
  uint32_t             m_diagWindowTokenNew             = 0;
  uint32_t             m_diagWindowTokenFailed          = 0;
  // Per-frame failures logged once until the call succeeds again.
  bool                 m_setConstantsFailing            = false;
  bool                 m_clearTagsFailing               = false;
  bool                 m_setTagFailing                  = false;
  uint64_t             m_diagWindowPresentedRawTotal    = 0;
  uint32_t             m_diagWindowStateCalls           = 0;
  uint32_t             m_diagWindowHookChecks           = 0;
  uint32_t             m_diagWindowHookPresentOk        = 0;
  uint32_t             m_diagWindowHookAcquireOk        = 0;
  uint32_t             m_diagWindowHookSwapchainOk      = 0;
  uint32_t             m_diagWindowHookRepairs          = 0;
  uint32_t             m_fgPassThroughWindows           = 0;
  bool                 m_loggedFgPassThroughWarning     = false;

  void*                          m_slModule                 = nullptr;
  PFun_slInit*                   m_slInit                   = nullptr;
  PFun_slShutdown*               m_slShutdown               = nullptr;
  PFun_slIsFeatureSupported*     m_slIsFeatureSupported     = nullptr;
  PFun_slSetVulkanInfo*          m_slSetVulkanInfo          = nullptr;
  PFun_slSetConstants*           m_slSetConstants           = nullptr;
  PFun_slSetTagForFrame*         m_slSetTagForFrame         = nullptr;
  PFun_slGetNewFrameToken*       m_slGetNewFrameToken       = nullptr;
  PFun_slGetFeatureRequirements* m_slGetFeatureRequirements = nullptr;
  PFun_slGetFeatureFunction*     m_slGetFeatureFunction     = nullptr;
  PFun_slDLSSGSetOptions*        m_slDLSSGSetOptions        = nullptr;
  PFun_slDLSSGGetState*          m_slDLSSGGetState          = nullptr;
  PFun_slReflexSetOptions*       m_slReflexSetOptions       = nullptr;
  PFun_slPCLSetMarker*           m_slPCLSetMarker           = nullptr;
  PFN_vkGetDeviceProcAddr        m_vkGetDeviceProcAddrProxy = nullptr;
  VkDevice                       m_proxyHookDevice          = VK_NULL_HANDLE;
};

#else

// Builds without USE_STREAMLINE_FG: a no-op stub with the same shape as the
// real class so call sites compile unchanged. init() and
// queryDlssgVulkanRequirements() return false and every other method is a
// no-op, so toggling FG in the UI is harmless.
//
// The sl:: enums exposed on the API surface are reproduced here with the
// values of `sl_dlss_g.h` / `sl_reflex.h`; if upstream reorders them this
// header has to follow.
namespace sl {
enum class DLSSGQueueParallelismMode : uint32_t
{
  eBlockPresentingClientQueue = 0,
  eBlockNoClientQueues        = 1,
};
enum class ReflexMode : uint32_t
{
  eOff                 = 0,
  eLowLatency          = 1,
  eLowLatencyWithBoost = 2,
};
}  // namespace sl

class StreamlineIntegration
{
public:
  struct InitInfo
  {
    VkInstance       instance            = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice      = VK_NULL_HANDLE;
    VkDevice         device              = VK_NULL_HANDLE;
    uint32_t         applicationId       = 0;
    uint32_t         graphicsQueueFamily = 0;
    uint32_t         graphicsQueueIndex  = 0;
    uint32_t         computeQueueFamily  = 0;
    uint32_t         computeQueueIndex   = 0;
    const char*      projectId           = project_identity::kProjectId;
    const char*      engineVersion       = project_identity::kEngineVersion;
  };
  struct VulkanRequirements
  {
    bool                     valid                          = false;
    uint32_t                 vkNumGraphicsQueuesRequired    = 0;
    uint32_t                 vkNumComputeQueuesRequired     = 0;
    uint32_t                 vkNumOpticalFlowQueuesRequired = 0;
    std::vector<std::string> instanceExtensions;
    std::vector<std::string> deviceExtensions;
    std::vector<std::string> features12;
    std::vector<std::string> features13;
  };
  struct ConstantsInfo
  {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 prevView;
    glm::mat4 prevProj;
    glm::vec2 jitter{};
    bool      reset                      = false;
    float     nearPlane                  = 0.1f;
    float     farPlane                   = 10000.0f;
    float     fovYRadians                = 1.0f;
    float     aspectRatio                = 1.0f;
    bool      depthInverted              = false;
    bool      motionVectorsIncludeCamera = true;
    bool      motionVectorsJittered      = false;
    uint32_t  motionVectorsWidth         = 0;
    uint32_t  motionVectorsHeight        = 0;
  };
  struct EvaluateInfo
  {
    VkCommandBuffer cmd                = VK_NULL_HANDLE;
    uint32_t        frameIndex         = 0;
    VkImage         hudlessColorImage  = VK_NULL_HANDLE;
    VkImageView     hudlessColorView   = VK_NULL_HANDLE;
    VkFormat        hudlessColorFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D      hudlessColorExtent{};
    VkImageLayout   hudlessColorLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkImage         depthImage         = VK_NULL_HANDLE;
    VkImageView     depthView          = VK_NULL_HANDLE;
    VkFormat        depthFormat        = VK_FORMAT_UNDEFINED;
    VkExtent2D      depthExtent{};
    VkImageLayout   depthLayout         = VK_IMAGE_LAYOUT_GENERAL;
    VkImage         motionVectorsImage  = VK_NULL_HANDLE;
    VkImageView     motionVectorsView   = VK_NULL_HANDLE;
    VkFormat        motionVectorsFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D      motionVectorsExtent{};
    VkImageLayout   motionVectorsLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkImage         backbufferImage     = VK_NULL_HANDLE;
    VkImageView     backbufferView      = VK_NULL_HANDLE;
    VkFormat        backbufferFormat    = VK_FORMAT_UNDEFINED;
    VkExtent2D      backbufferExtent{};
    VkImageLayout   backbufferLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkRect2D        sceneRect{};
  };
  struct FrameGenerationState
  {
    bool     valid                      = false;
    uint32_t statusMask                 = 0;
    uint32_t numFramesActuallyPresented = 1;
    uint32_t numFramesToGenerateMax     = 1;
    uint64_t estimatedVRAMUsageInBytes  = 0;
    bool     vsyncSupportAvailable      = false;
  };
  struct SupportDiagnostics
  {
    bool     valid                = false;
    int32_t  fgSupportResult      = 0;
    bool     requirementsValid    = false;
    uint32_t requirementFlags     = 0;
    uint32_t osDetectedMajor      = 0;
    uint32_t osDetectedMinor      = 0;
    uint32_t osDetectedBuild      = 0;
    uint32_t osRequiredMajor      = 0;
    uint32_t osRequiredMinor      = 0;
    uint32_t osRequiredBuild      = 0;
    uint32_t driverDetectedMajor  = 0;
    uint32_t driverDetectedMinor  = 0;
    uint32_t driverDetectedBuild  = 0;
    uint32_t driverRequiredMajor  = 0;
    uint32_t driverRequiredMinor  = 0;
    uint32_t driverRequiredBuild  = 0;
    bool     hybridGraphicsLikely = false;
  };

  [[nodiscard]] bool init(const InitInfo&) { return false; }
  void               deinit() {}
  static bool        queryDlssgVulkanRequirements(VulkanRequirements&,
                                                  const char* = project_identity::kProjectId,
                                                  const char* = project_identity::kEngineVersion)
  {
    return false;
  }
  bool                          isInitialized() const { return false; }
  bool                          isFrameGenerationSupported() const { return false; }
  bool                          isFrameGenerationEnabled() const { return false; }
  void                          setFrameGenerationEnabled(bool) {}
  uint32_t                      getNumFramesToGenerate() const { return 1; }
  void                          setNumFramesToGenerate(uint32_t) {}
  sl::DLSSGQueueParallelismMode getQueueParallelismMode() const
  {
    return sl::DLSSGQueueParallelismMode::eBlockPresentingClientQueue;
  }
  void                        setQueueParallelismMode(sl::DLSSGQueueParallelismMode) {}
  bool                        getFlagRetainResourcesWhenOff() const { return false; }
  void                        setFlagRetainResourcesWhenOff(bool) {}
  bool                        getFlagRequestVRAMEstimate() const { return false; }
  void                        setFlagRequestVRAMEstimate(bool) {}
  bool                        getFlagShowOnlyInterpolatedFrame() const { return false; }
  void                        setFlagShowOnlyInterpolatedFrame(bool) {}
  bool                        getFlagFullscreenMenuDetection() const { return false; }
  void                        setFlagFullscreenMenuDetection(bool) {}
  bool                        getFlagDynamicResolutionEnabled() const { return false; }
  void                        setFlagDynamicResolutionEnabled(bool) {}
  uint32_t                    getDynamicResolutionWidth() const { return 0; }
  uint32_t                    getDynamicResolutionHeight() const { return 0; }
  void                        setDynamicResolutionSize(uint32_t, uint32_t) {}
  bool                        isReflexAvailable() const { return false; }
  sl::ReflexMode              getReflexMode() const { return sl::ReflexMode::eOff; }
  void                        setReflexMode(sl::ReflexMode) {}
  uint32_t                    getReflexFrameLimitUs() const { return 0; }
  void                        setReflexFrameLimitUs(uint32_t) {}
  const FrameGenerationState& getFrameGenerationState() const { return m_fgState; }
  const SupportDiagnostics&   getSupportDiagnostics() const { return m_supportDiagnostics; }
  bool                        isHardwareSchedulingKnown() const { return false; }
  bool                        isHardwareSchedulingEnabled() const { return false; }
  bool                        isHybridGraphicsLikely() const { return false; }
  void                        refreshFrameGenerationState() {}
  void                        refreshSupportDiagnostics() {}
  void                        markReflexRenderSubmitStart(uint32_t) {}
  void                        markReflexRenderSubmitEnd(uint32_t) {}
  void                        markReflexPresentStart(uint32_t) {}
  void                        markReflexPresentEnd(uint32_t) {}
  void                        captureFrameGenerationInputsFence() {}
  void                        waitForFrameGenerationInputs() {}
  void                        setConstants(const ConstantsInfo&, uint32_t) {}
  void                        evaluateFrameGeneration(const EvaluateInfo&) {}

private:
  FrameGenerationState m_fgState{};
  SupportDiagnostics   m_supportDiagnostics{};
};

#endif
