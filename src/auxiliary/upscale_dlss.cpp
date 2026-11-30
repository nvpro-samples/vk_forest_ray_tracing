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

// DLSS Ray Reconstruction (DLSS-RR) implementation. See upscale_dlss.hpp
// for the relationship to the Streamline (DLSS-G) path; the two are
// orthogonal and can both be live but require careful shutdown ordering
// (NGX features must be released before slShutdown()).

#pragma warning(disable : 4996)  // some NGX helpers use deprecated VK calls

#include "upscale_dlss.hpp"

#include "app_common.hpp"


#include <nvsdk_ngx_helpers_vk.h>

#include <nvsdk_ngx_helpers_dlssd_vk.h>
#include <nvsdk_ngx_defs_dlssd.h>
// NGX_DLSSD_GET_OPTIMAL_SETTINGS is declared in the "d3d" DLSSD helper header
// even though it is API-agnostic; the api-neutral nvsdk_ngx_helpers_dlssd.h is
// deprecated in the bundled SDK and only forwards to the d3d header.
#include <nvsdk_ngx_helpers_dlssd_d3d.h>

#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_helpers.h>


#include <cstdlib>
#include <cwchar>
#include <sstream>
#include "nvutils/logger.hpp"
#include "volk.h"
#include <glm/gtc/type_ptr.hpp>


// NGX result descriptions contain ASCII text.
static std::string wstringToString(const std::wstring& wstr)
{
  std::mbstate_t state{};
  const wchar_t* src = wstr.c_str();
  std::size_t    len = std::wcsrtombs(nullptr, &src, 0, &state);
  if(len == static_cast<std::size_t>(-1))
  {
    return {};
  }

  std::string str(len, '\0');
  std::wcsrtombs(&str[0], &src, len, &state);
  return str;
}

// Last line of defense before NGX: an unsupported preset (see
// app_common::isSupportedRrPreset) is replaced by Default.
static NVSDK_NGX_RayReconstruction_Hint_Render_Preset resolveRuntimeRrPreset(NVSDK_NGX_RayReconstruction_Hint_Render_Preset requestedPreset)
{
  if(app_common::isSupportedRrPreset(requestedPreset))
    return requestedPreset;
  static bool s_loggedUnsupportedPreset = false;
  if(!s_loggedUnsupportedPreset)
  {
    LOGW("DLSS-RR preset %d is not supported; using Default\n", int32_t(requestedPreset));
    s_loggedUnsupportedPreset = true;
  }
  return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default;
}

static void setRrPresetHints(NVSDK_NGX_Parameter* params, NVSDK_NGX_RayReconstruction_Hint_Render_Preset requestedPreset)
{
  const NVSDK_NGX_RayReconstruction_Hint_Render_Preset runtimePreset = resolveRuntimeRrPreset(requestedPreset);
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA, runtimePreset);
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality, runtimePreset);
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced, runtimePreset);
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance, runtimePreset);
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance, runtimePreset);
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality, runtimePreset);
}

// NGX takes a wide path; keep its Unicode encoding independent of the C locale.
static bool getNgxApplicationPath(const std::filesystem::path& path, std::wstring& result)
{
#ifdef _WIN32
  result = path.native();
#else
  static_assert(sizeof(wchar_t) == sizeof(char32_t));
  try
  {
    const std::u32string codepoints = path.u32string();
    result.assign(codepoints.begin(), codepoints.end());
  }
  catch(const std::filesystem::filesystem_error& error)
  {
    LOGE("Could not convert the NGX application path to Unicode: %s\n", error.what());
    return false;
  }
#endif
  return true;
}


static NVSDK_NGX_Result checkNgxResult(NVSDK_NGX_Result result, const char* func, int32_t line)
{
  if(NVSDK_NGX_FAILED(result))
  {
    std::ostringstream str;
    str << "NGX Error: " << wstringToString(GetNGXResultAsString(result)) << " at " << func << ":" << line;

    // No assert: callers fall back to running without DLSS on these failures.
    LOGE("%s\n", str.str().c_str());
  }

  return result;
}

#define CALL_NGX(x)                                                                                                    \
  {                                                                                                                    \
    NVSDK_NGX_Result r = checkNgxResult((x), __func__, __LINE__);                                                      \
    if(NVSDK_NGX_FAILED(r))                                                                                            \
      return r;                                                                                                        \
  }

static void NVSDK_CONV NGX_AppLogCallback(const char* message, NVSDK_NGX_Logging_Level loggingLevel, NVSDK_NGX_Feature sourceComponent)
{
  LOGI("%s", message);
}

NVSDK_NGX_Result NgxContext::init(const NgxContext::InitInfo& initInfo)
{
  std::wstring exeString;
  if(!getNgxApplicationPath(initInfo.appInfo.applicationPath, exeString))
    return NVSDK_NGX_Result_FAIL_InvalidParameter;
  const wchar_t* exeWString = exeString.c_str();

  m_initInfo = initInfo;

  NVSDK_NGX_FeatureCommonInfo info     = {};
  info.LoggingInfo.LoggingCallback     = &NGX_AppLogCallback;
  info.LoggingInfo.MinimumLoggingLevel = initInfo.loggingLevel;
  info.PathListInfo.Path               = &exeWString;
  info.PathListInfo.Length             = 1;

  CALL_NGX(NVSDK_NGX_VULKAN_Init_with_ProjectID(initInfo.appInfo.projectId.c_str(), initInfo.appInfo.engineType,
                                                initInfo.appInfo.engineVersion.c_str(), exeString.c_str(),
                                                initInfo.instance, initInfo.physicalDevice, initInfo.device,
                                                vkGetInstanceProcAddr, vkGetDeviceProcAddr, &info));

  const NVSDK_NGX_Result result = checkNgxResult(NVSDK_NGX_VULKAN_GetCapabilityParameters(&m_ngxParams), __func__, __LINE__);
  if(NVSDK_NGX_FAILED(result))
  {
    // A failed init is not handed to the application for later shutdown.
    checkNgxResult(NVSDK_NGX_VULKAN_Shutdown1(initInfo.device), __func__, __LINE__);
    m_ngxParams = nullptr;
    return result;
  }


  return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result NgxContext::deinit()
{
  // When SL is loaded, slShutdown() already tears NGX down: sl.dlss /
  // sl.dlss_g drive NVSDK_NGX_VULKAN_Init/Shutdown internally, so by the
  // time this runs NGX is already gone and our explicit calls return
  // FAIL_NotInitialized. That's the expected state, not an error — fold
  // it into Success so we don't spam a misleading "NGX Error:" line on
  // exit. Don't suppress globally in CALL_NGX; this soft-success only
  // applies during shutdown.
  const auto soft = [](NVSDK_NGX_Result r) {
    return (r == NVSDK_NGX_Result_FAIL_NotInitialized) ? NVSDK_NGX_Result_Success : r;
  };

  if(m_ngxParams != nullptr)
  {
    NVSDK_NGX_Result r = soft(NVSDK_NGX_VULKAN_DestroyParameters(m_ngxParams));
    if(NVSDK_NGX_FAILED(r))
    {
      LOGE("NGX Error: %s at %s:%d\n", wstringToString(GetNGXResultAsString(r)).c_str(), __func__, __LINE__);
      return r;
    }
    m_ngxParams = nullptr;
  }

  NVSDK_NGX_Result r = soft(NVSDK_NGX_VULKAN_Shutdown1(m_initInfo.device));
  if(NVSDK_NGX_FAILED(r))
  {
    LOGE("NGX Error: %s at %s:%d\n", wstringToString(GetNGXResultAsString(r)).c_str(), __func__, __LINE__);
    return r;
  }

  return NVSDK_NGX_Result_Success;
}

// DLSS_D in NGX = DLSS Ray Reconstruction (the unified denoiser+upscaler);
// the SuperSamplingDenoising_* parameter family is shared by all DLSS_D
// variants. Returns true iff the driver is recent enough AND the feature
// is enabled for this combination of hardware and project ID (denial here
// usually means we're missing an entitlement on the NGX side).
bool DlssRayReconstruction::querySupport(const NgxContext& context)
{
  int32_t  supported             = 0;
  int32_t  needsUpdatedDriver    = 1;
  uint32_t minDriverVersionMajor = ~0u;
  uint32_t minDriverVersionMinor = ~0u;

  NVSDK_NGX_Result resUpdatedDriver =
      context.getNgxParams()->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &needsUpdatedDriver);
  NVSDK_NGX_Result resVersionMajor =
      context.getNgxParams()->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_MinDriverVersionMajor, &minDriverVersionMajor);
  NVSDK_NGX_Result resVersionMinor =
      context.getNgxParams()->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_MinDriverVersionMinor, &minDriverVersionMinor);

  if(NVSDK_NGX_SUCCEED(resUpdatedDriver) && needsUpdatedDriver)
  {
    if(NVSDK_NGX_SUCCEED(resVersionMajor) && NVSDK_NGX_SUCCEED(resVersionMinor))
      LOGW("DLSS_RR: Minimum driver version required: %u.%u\n", minDriverVersionMajor, minDriverVersionMinor);
    else
      LOGW("DLSS_RR: A newer driver is required\n");
    return false;
  }

  NVSDK_NGX_Result resDlssSupported = context.getNgxParams()->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &supported);
  if(NVSDK_NGX_FAILED(resDlssSupported) || !supported)
  {
    LOGW("DLSS_RR: not available on this hardware/platform\n");
    return false;
  }
  resDlssSupported = context.getNgxParams()->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult, &supported);
  // FeatureInitResult is an NVSDK_NGX_Result code, not a 0/1 flag (every valid
  // result is nonzero), so it has to be interpreted with the NGX macro.
  if(NVSDK_NGX_FAILED(resDlssSupported) || NVSDK_NGX_FAILED(supported))
  {
    LOGW("DLSS_RR: denied for this application\n");
    return false;
  }

  return true;
}


// Feature-discovery descriptor shared by the instance- and device-extension
// queries below, identified with the same project ID / engine as
// NgxContext::init. `appInfo`, `appPath` and `commonInfo` must outlive the
// returned struct.
static NVSDK_NGX_FeatureDiscoveryInfo makeRayReconstructionDiscoveryInfo(const NgxContext::ApplicationInfo& appInfo,
                                                                         const std::wstring&                appPath,
                                                                         NVSDK_NGX_FeatureCommonInfo&       commonInfo)
{
  NVSDK_NGX_FeatureDiscoveryInfo info         = {};
  info.SDKVersion                             = NVSDK_NGX_Version_API;
  info.FeatureID                              = NVSDK_NGX_Feature_RayReconstruction;
  info.Identifier.IdentifierType              = NVSDK_NGX_Application_Identifier_Type_Project_Id;
  info.Identifier.v.ProjectDesc.ProjectId     = appInfo.projectId.c_str();
  info.Identifier.v.ProjectDesc.EngineType    = appInfo.engineType;
  info.Identifier.v.ProjectDesc.EngineVersion = appInfo.engineVersion.c_str();
  info.ApplicationDataPath                    = appPath.c_str();
  info.FeatureInfo                            = &commonInfo;
  return info;
}

NVSDK_NGX_Result DlssRayReconstruction::getRequiredInstanceExtensions(const NgxContext::ApplicationInfo&  appInfo,
                                                                      std::vector<VkExtensionProperties>& extensions)
{
  extensions.clear();
  std::wstring appPath;
  if(!getNgxApplicationPath(appInfo.applicationPath, appPath))
    return NVSDK_NGX_Result_FAIL_InvalidParameter;
  NVSDK_NGX_FeatureCommonInfo    commonInfo = {};
  NVSDK_NGX_FeatureDiscoveryInfo info       = makeRayReconstructionDiscoveryInfo(appInfo, appPath, commonInfo);

  uint32_t               numExtensions = 0;
  VkExtensionProperties* props{};

  CALL_NGX(NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&info, &numExtensions, &props));

  extensions = std::vector<VkExtensionProperties>(props, props + numExtensions);
  return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result DlssRayReconstruction::getRequiredDeviceExtensions(const NgxContext&                   context,
                                                                    std::vector<VkExtensionProperties>& extensions)
{
  extensions.clear();
  std::wstring appPath;
  if(!getNgxApplicationPath(context.getApplicationPath(), appPath))
    return NVSDK_NGX_Result_FAIL_InvalidParameter;
  NVSDK_NGX_FeatureCommonInfo commonInfo = {};
  NVSDK_NGX_FeatureDiscoveryInfo info = makeRayReconstructionDiscoveryInfo(context.getApplicationInfo(), appPath, commonInfo);

  uint32_t               numExtensions = 0;
  VkExtensionProperties* props{};

  CALL_NGX(NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(context.getInstance(), context.getPhysicalDevice(),
                                                                  &info, &numExtensions, &props));

  extensions = std::vector<VkExtensionProperties>(props, props + numExtensions);

  return NVSDK_NGX_Result_Success;
}


NVSDK_NGX_Result DlssRayReconstruction::cmdInit(VkCommandBuffer cmd, NgxContext& context, const InitInfo& info)
{
  m_initInfo = info;

  // Create only the feature the current mode evaluates (cmdDenoise branches on
  // the same m_useRR). Toggling RR at runtime goes through deinit() + cmdInit(),
  // so the other feature is created on demand; this saves one NGX model load
  // and its VRAM. deinit() null-checks both handles.
  if(m_useRR)
  {
    NVSDK_NGX_DLSSD_Create_Params dlssdParams = {};

    dlssdParams.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;


    // Packed = roughness lives in normalRoughness.w (matches our G-buffer).
    // Unpacked = caller must also supply a separate roughness texture.
    if(info.packedNormalRoughness)
    {
      dlssdParams.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
    }
    else
    {
      dlssdParams.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Unpacked;
    }

    // HW = raster depth (1/Z, ready to use). Linear = caller has already
    // linearized; DLSS-RR then skips its own NDC->view conversion.
    if(info.hardwareDepth)
    {
      dlssdParams.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_HW;
    }
    else
    {
      dlssdParams.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_Linear;
    }


    dlssdParams.InWidth        = info.inputSize.width;
    dlssdParams.InHeight       = info.inputSize.height;
    dlssdParams.InTargetWidth  = info.outputSize.width;
    dlssdParams.InTargetHeight = info.outputSize.height;

    // The input is scene-linear HDR and we do not provide an exposure texture.
    // Let NGX derive the exposure it needs for its internal temporal resolve;
    // otherwise a fixed exposure of 1.0 makes small HDR reconstruction errors
    // visible after our nonlinear display tone curve. Motion vectors are at
    // render resolution, hence MVLowRes.
    dlssdParams.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes
                                       | NVSDK_NGX_DLSS_Feature_Flags_AutoExposure | NVSDK_NGX_DLSS_Feature_Flags_AlphaUpscaling;


    // Pin all perf qualities to the selected preset so user toggles between
    // Quality/Balanced/Performance don't silently downgrade the model.
    setRrPresetHints(context.getNgxParams(), m_preset);

    CALL_NGX(NGX_VULKAN_CREATE_DLSSD_EXT1(context.getDevice(), cmd, info.creationNodeMask, info.visibilityNodeMask,
                                          &m_handleRR, context.getNgxParams(), &dlssdParams));
  }
  else
  {
    NVSDK_NGX_DLSS_Create_Params dlssParams = {};

    dlssParams.Feature.InWidth        = info.inputSize.width;
    dlssParams.Feature.InHeight       = info.inputSize.height;
    dlssParams.Feature.InTargetWidth  = info.outputSize.width;
    dlssParams.Feature.InTargetHeight = info.outputSize.height;

    // Keep the SR fallback on the same HDR/exposure contract as RR.
    dlssParams.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes
                                      | NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;

    NVSDK_NGX_DLSS_Hint_Render_Preset dlssModel = NVSDK_NGX_DLSS_Hint_Render_Preset_L;
    context.getNgxParams()->Set(NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality, dlssModel);
    context.getNgxParams()->Set(NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced, dlssModel);
    context.getNgxParams()->Set(NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance, dlssModel);
    context.getNgxParams()->Set(NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance, dlssModel);

    CALL_NGX(NGX_VULKAN_CREATE_DLSS_EXT1(context.getDevice(), cmd, info.creationNodeMask, info.visibilityNodeMask,
                                         &m_handleSR, context.getNgxParams(), &dlssParams));
  }


  return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result DlssRayReconstruction::deinit()
{
  // Streamline-vs-NGX shutdown order: release these BEFORE slShutdown().
  // The handles were minted through the SL interposer and the real NGX
  // module won't recognize them once SL is gone. Null them out afterwards
  // so a redundant deinit (e.g. resize racing with app shutdown) becomes
  // a safe no-op instead of an "invalid handle" log.
  if(m_handleRR)
  {
    CALL_NGX(NVSDK_NGX_VULKAN_ReleaseFeature(m_handleRR));
    m_handleRR = nullptr;
  }
  if(m_handleSR)
  {
    CALL_NGX(NVSDK_NGX_VULKAN_ReleaseFeature(m_handleSR));
    m_handleSR = nullptr;
  }
  return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result DlssRayReconstruction::querySupportedInputSizes(NgxContext& context, const SupportedSizeInfo& info, SupportedSizes* sizes)
{

  if(!sizes)
  {
    return NVSDK_NGX_Result_FAIL_InvalidParameter;
  }
  // The optimal-settings helper writes a sharpness suggestion via this
  // out-param; we don't surface it through the API and the caller never
  // applies sharpening, so it's intentionally discarded.
  float sharpness = 0.0f;

  if(m_useRR)
  {
    CALL_NGX(NGX_DLSSD_GET_OPTIMAL_SETTINGS(context.getNgxParams(), info.outputSize.width, info.outputSize.height, info.perfQualityValue,
                                            &sizes->optimalSize.width, &sizes->optimalSize.height, &sizes->maxSize.width,
                                            &sizes->maxSize.height, &sizes->minSize.width, &sizes->minSize.height, &sharpness));
  }
  else
  {
    CALL_NGX(NGX_DLSS_GET_OPTIMAL_SETTINGS(context.getNgxParams(), info.outputSize.width, info.outputSize.height, info.perfQualityValue,
                                           &sizes->optimalSize.width, &sizes->optimalSize.height, &sizes->maxSize.width,
                                           &sizes->maxSize.height, &sizes->minSize.width, &sizes->minSize.height, &sharpness));
  }

  return NVSDK_NGX_Result_Success;
}

void DlssRayReconstruction::setResource(const Resource& resource)
{
  const bool outputResource = resource.type == eColorOut;
  VkExtent2D size           = outputResource ? m_initInfo.outputSize : m_initInfo.inputSize;

  bool isReadWrite = outputResource;

  NVSDK_NGX_Resource_VK r = NVSDK_NGX_Create_ImageView_Resource_VK(resource.imageView, resource.image, resource.range,
                                                                   resource.format, size.width, size.height, isReadWrite);

  m_resources[resource.type] = r;
}

NVSDK_NGX_Result DlssRayReconstruction::cmdDenoise(VkCommandBuffer cmd, NgxContext& context, const DenoiseInfo& info)
{
  // Render-preset hints are consumed at feature creation (cmdInit) and a
  // preset change re-creates the feature, so nothing is re-applied per frame.

  if(m_useRR)
  {

    NVSDK_NGX_VK_DLSSD_Eval_Params evalParams = {};
    evalParams.pInDiffuseAlbedo               = &m_resources[eDiffuseAlbedo];
    evalParams.pInDiffuseHitDistance          = nullptr;
    evalParams.pInSpecularAlbedo              = &m_resources[eSpecularAlbedo];
    evalParams.pInMotionVectorsReflections =
        m_resources[eSpecularMotionVector].Resource.ImageViewInfo.ImageView ? &m_resources[eSpecularMotionVector] : nullptr;

    evalParams.pInNormals = &m_resources[eNormalRoughness];
    // Even in Packed mode NGX expects pInRoughness to be set; it just
    // points at the same texture as pInNormals. Leaving it null with
    // Packed produces "missing input" failures at evaluate time.
    if(m_initInfo.packedNormalRoughness)
    {
      evalParams.pInRoughness = &m_resources[eNormalRoughness];
    }
    else
    {
      evalParams.pInRoughness = &m_resources[eRoughness];
    }
    evalParams.pInColor         = &m_resources[eColorIn];
    evalParams.pInOutput        = &m_resources[eColorOut];
    evalParams.pInDepth         = &m_resources[eDepth];
    evalParams.pInMotionVectors = &m_resources[eMotionVector];

    // Same convention as sl::Constants::jitterOffset, which Streamline forwards
    // to NGX unchanged (upscale_streamline.cpp passes the same values).
    evalParams.InJitterOffsetX = -info.jitter.x;
    evalParams.InJitterOffsetY = -info.jitter.y;
    evalParams.InMVScaleX      = 1.0f;
    evalParams.InMVScaleY      = 1.0f;

    evalParams.InRenderSubrectDimensions.Width  = m_initInfo.inputSize.width;
    evalParams.InRenderSubrectDimensions.Height = m_initInfo.inputSize.height;


    // NGX reads these as row-major matrices for row vectors (v * M, the
    // translation in the last row).  glm stores column-vector matrices
    // column-major, which is the same sixteen floats, so no transpose.
    evalParams.pInWorldToViewMatrix = const_cast<float*>(glm::value_ptr(info.modelView));
    evalParams.pInViewToClipMatrix  = const_cast<float*>(glm::value_ptr(info.projection));

    evalParams.InReset = info.reset;

    CALL_NGX(NGX_VULKAN_EVALUATE_DLSSD_EXT(cmd, m_handleRR, context.getNgxParams(), &evalParams));
  }
  else
  {

    NVSDK_NGX_VK_DLSS_Eval_Params evalParams = {};

    evalParams.Feature.pInColor  = &m_resources[eColorIn];
    evalParams.Feature.pInOutput = &m_resources[eColorOut];
    evalParams.pInDepth          = &m_resources[eDepth];
    evalParams.pInMotionVectors  = &m_resources[eMotionVector];

    // Same sign convention as the DLSS-RR path above.
    evalParams.InJitterOffsetX = -info.jitter.x;
    evalParams.InJitterOffsetY = -info.jitter.y;
    evalParams.InMVScaleX      = 1.0f;
    evalParams.InMVScaleY      = 1.0f;

    evalParams.InRenderSubrectDimensions.Width  = m_initInfo.inputSize.width;
    evalParams.InRenderSubrectDimensions.Height = m_initInfo.inputSize.height;

    evalParams.InReset = info.reset;

    CALL_NGX(NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, m_handleSR, context.getNgxParams(), &evalParams));
  }

  return NVSDK_NGX_Result_Success;
}
