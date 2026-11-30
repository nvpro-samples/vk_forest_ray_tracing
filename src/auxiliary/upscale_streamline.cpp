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

// Streamline (DLSS-G) implementation. See upscale_streamline.hpp for the
// relationship to the DLSS-RR / NGX path in upscale_dlss.{cpp,hpp}.
//
// Streamline ships as a set of dynamically-loaded plugins (sl.dlss_g.dll,
// sl.dlss.dll, sl.reflex.dll, sl.pcl.dll) hosted by sl.interposer.dll. We
// resolve every entry point through GetProcAddress on the interposer rather
// than linking statically so the app still launches when SL is not
// available; the integration is gated by USE_STREAMLINE_FG at compile time
// and by the runtime support probes during init().
//
// Manual-hooking mode patches global Vulkan function pointers
// (vkCreateSwapchainKHR / vkAcquireNextImageKHR / vkQueuePresentKHR /
// vkDeviceWaitIdle / ...) with proxy thunks resolved through the
// interposer, which is how SL splices its frame-generation work into
// present + acquire. Those globals MUST stay live for the rest of
// destroyResources(); FreeLibrary(sl.interposer.dll) here would unmap
// the proxy thunks and crash the next vkDeviceWaitIdle. See deinit().
//
// Diagnostics are deliberately verbose: SL support depends on driver
// version, OS build, hybrid-graphics layout, HAGS, etc., and bug reports
// tend to lack those data points. The init log captures
// everything we'd otherwise have to ask for.

#include "upscale_streamline.hpp"

#include "app_common.hpp"

#ifdef USE_STREAMLINE_FG

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"
#include "volk.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <winreg.h>
#include <dxgi.h>
#include <cstdio>
#include <io.h>
#include <fcntl.h>
#endif

// SL_DISABLE_SIGNATURE_NOISE_FILTER: compile-time off switch for the stdout
// filter below, which drops the "File '...' is signed by NVIDIA and the
// signature was verified." lines sl_security.h prints via raw printf(). With
// the macro defined (/D on the compiler command line) SL prints everything
// verbatim and ScopedSlSignatureNoiseFilter becomes an empty struct.

namespace {

// Routes SL's own log stream into the app log. SL otherwise writes to its own
// console window / file, neither of which is captured when the app is launched
// with stdout redirected.
static void slLogMessageCallback(sl::LogType type, const char* msg)
{
  if(msg == nullptr)
    return;
  if(type == sl::LogType::eError)
    LOGE("SL: %s", msg);
  else if(type == sl::LogType::eWarn)
    LOGW("SL: %s", msg);
  else
    LOGI("SL: %s", msg);
}

// SL_LOG_LEVEL selects sl::Preferences::logLevel: unset / empty / "0" -> eOff,
// "2" -> eVerbose, any other value -> eDefault. Off by default because SL's
// eInfo/eHint stream is mostly per-plugin signature chatter, but it is the only
// place SL explains why an interposed call failed, so it has to be reachable
// without a rebuild.
static sl::LogLevel slLogLevelFromEnv()
{
  const char* env = std::getenv("SL_LOG_LEVEL");
  if(env == nullptr || env[0] == 0)
    return sl::LogLevel::eOff;
  if(env[0] == '2')
    return sl::LogLevel::eVerbose;
  if(env[0] == '0')
    return sl::LogLevel::eOff;
  return sl::LogLevel::eDefault;
}

#if defined(_WIN32) && !defined(SL_DISABLE_SIGNATURE_NOISE_FILTER)
// RAII guard that redirects the C `stdout` stream (fd 1) into a temp file for
// the duration of its scope, then re-emits the captured output line by line,
// dropping the lines that contain `dropSubstring`.
//
// sl_security.h::verifyEmbeddedSignature prints one success line per plugin /
// NGX model DLL via raw printf(), not gated by sl::Preferences::logLevel; its
// error-path lines do not contain the substring and are re-emitted, as is any
// other printf from the wrapped window. std::cerr (LOGE) and
// OutputDebugStringW are untouched. Wrapped SL calls are synchronous on the
// caller thread, so nvutils LOGs (also std::cout) never race the redirect; if
// the redirect cannot be set up the guard degrades to unfiltered stdout.
class ScopedStdoutFilter
{
public:
  explicit ScopedStdoutFilter(const char* dropSubstring)
      : m_dropSubstring(dropSubstring)
  {
    std::fflush(stdout);
    m_savedStdoutFd = _dup(_fileno(stdout));
    if(m_savedStdoutFd < 0)
    {
      return;
    }

    char tmpDir[MAX_PATH]  = {};
    char tmpPath[MAX_PATH] = {};
    if(GetTempPathA(MAX_PATH, tmpDir) == 0 || GetTempFileNameA(tmpDir, "slf", 0, tmpPath) == 0)
    {
      _close(m_savedStdoutFd);
      m_savedStdoutFd = -1;
      return;
    }
    m_tmpPath = tmpPath;

    m_tmpFd = _open(tmpPath, _O_RDWR | _O_BINARY | _O_CREAT | _O_TRUNC, _S_IREAD | _S_IWRITE);
    if(m_tmpFd < 0 || _dup2(m_tmpFd, _fileno(stdout)) != 0)
    {
      if(m_tmpFd >= 0)
      {
        _close(m_tmpFd);
        m_tmpFd = -1;
      }
      _close(m_savedStdoutFd);
      m_savedStdoutFd = -1;
      DeleteFileA(m_tmpPath.c_str());
      m_tmpPath.clear();
    }
  }

  ~ScopedStdoutFilter()
  {
    if(m_savedStdoutFd < 0)
    {
      return;
    }

    std::fflush(stdout);
    // Restore the real stdout fd before re-emitting, so re-emitted lines
    // land on the original console rather than in the temp file.
    _dup2(m_savedStdoutFd, _fileno(stdout));
    _close(m_savedStdoutFd);
    m_savedStdoutFd = -1;

    // Rewind and read the captured output line by line.
    if(m_tmpFd >= 0)
    {
      _lseeki64(m_tmpFd, 0, SEEK_SET);
      FILE* f = _fdopen(m_tmpFd, "rb");
      if(f != nullptr)
      {
        char buf[4096];
        while(std::fgets(buf, sizeof(buf), f) != nullptr)
        {
          const bool drop = (m_dropSubstring != nullptr) && (std::strstr(buf, m_dropSubstring) != nullptr);
          if(!drop)
          {
            std::fputs(buf, stdout);
          }
        }
        std::fclose(f);  // also closes m_tmpFd
        m_tmpFd = -1;
      }
      else
      {
        _close(m_tmpFd);
        m_tmpFd = -1;
      }
    }

    if(!m_tmpPath.empty())
    {
      DeleteFileA(m_tmpPath.c_str());
    }
  }

  ScopedStdoutFilter(const ScopedStdoutFilter&)            = delete;
  ScopedStdoutFilter& operator=(const ScopedStdoutFilter&) = delete;

private:
  int32_t     m_savedStdoutFd = -1;
  int32_t     m_tmpFd         = -1;
  std::string m_tmpPath;
  const char* m_dropSubstring = nullptr;
};

// Identifies sl_security.h's success-case line; its error-path lines do not
// contain this substring.
constexpr const char* kSlSignatureOkSubstring = "signature was verified";

// Drops the sl_security.h success line while keeping everything else on stdout.
struct ScopedSlSignatureNoiseFilter : ScopedStdoutFilter
{
  ScopedSlSignatureNoiseFilter()
      : ScopedStdoutFilter(kSlSignatureOkSubstring)
  {
  }
};
#else
// No-op stand-in:
//   * on non-Windows builds (the temp-file fd dance is Windows-specific), or
//   * when SL_DISABLE_SIGNATURE_NOISE_FILTER is defined to opt out at compile
//     time and let SL print everything verbatim.
// Call sites stay unconditional and collapse to zero runtime cost.
struct ScopedSlSignatureNoiseFilter
{
};
#endif

// Features SL is allowed to load on init. We list DLSS / DLSS_RR even
// though this app drives DLSS-RR through raw NGX (upscale_dlss.cpp): SL's
// interposer still needs them in its featuresToLoad list so the relevant
// plugins are mapped and the NGX entry-point wrappers stay consistent.
constexpr sl::Feature kStreamlineFeatures[] = {
    sl::kFeatureReflex, sl::kFeaturePCL, sl::kFeatureDLSS, sl::kFeatureDLSS_RR, sl::kFeatureDLSS_G,
};

// Same list without frame generation. On hybrid NVIDIA+Intel laptops the
// DLSS-G swapchain interposer cannot create a swapchain at all: every
// vkCreateSwapchainKHR call returns VK_ERROR_INITIALIZATION_FAILED, including
// the format / present-mode / usage / image-count fallbacks, so the app dies
// before its first frame. Frame generation is not usable on those systems
// regardless, so the plugin is dropped rather than allowed to break
// presentation for everything else (SL_FORCE_ENABLE_DLSS_G=1 overrides).
constexpr sl::Feature kStreamlineFeaturesNoFrameGen[] = {
    sl::kFeatureReflex,
    sl::kFeaturePCL,
    sl::kFeatureDLSS,
    sl::kFeatureDLSS_RR,
};

// Duplicates the adapter scan in logVulkanAndPlatformDiagnostics because the
// feature list has to be chosen in step 2, before those diagnostics run in
// step 3 and populate m_supportDiagnostics.hybridGraphicsLikely.
bool detectHybridNvidiaIntel(VkInstance instance)
{
  uint32_t gpuCount = 0;
  if(vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr) != VK_SUCCESS || gpuCount == 0)
    return false;

  std::vector<VkPhysicalDevice> gpus(gpuCount);
  if(vkEnumeratePhysicalDevices(instance, &gpuCount, gpus.data()) != VK_SUCCESS)
    return false;

  bool hasNvidia = false;
  bool hasIntel  = false;
  for(VkPhysicalDevice pd : gpus)
  {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    hasNvidia = hasNvidia || (props.vendorID == 0x10DEu);
    hasIntel  = hasIntel || (props.vendorID == 0x8086u);
  }
  return hasNvidia && hasIntel;
}

inline sl::Boolean toSlBool(bool value)
{
  return value ? sl::Boolean::eTrue : sl::Boolean::eFalse;
}

void dlssgApiErrorCallback(const sl::APIError& e)
{
#ifdef _WIN32
  // SL surfaces every present-time vkResult here, including routine
  // VK_ERROR_OUT_OF_DATE_KHR (-1000001004) and VK_SUBOPTIMAL_KHR (1000001003)
  // that fire on every alt-tab / window resize while DLSS-G is active. Those
  // are part of the normal swapchain-recreation flow and do not indicate a
  // problem, so they're emitted at LOGD (hidden by default in release).
  // Genuine errors stay at LOGW.
  const bool isRoutineSwapchain = (e.vkRes == VK_ERROR_OUT_OF_DATE_KHR) || (e.vkRes == VK_SUBOPTIMAL_KHR);
  if(isRoutineSwapchain)
  {
    LOGD("DLSS-G API callback: vkResult=%d (routine swapchain)\n", e.vkRes);
  }
  else
  {
    LOGW("DLSS-G API callback: vkResult=%d\n", e.vkRes);
  }
#else
  (void)e;
#endif
}

const char* slResultToString(sl::Result r)
{
  switch(r)
  {
    case sl::Result::eOk:
      return "eOk";
    case sl::Result::eErrorMissingOrInvalidAPI:
      return "eErrorMissingOrInvalidAPI";
    case sl::Result::eErrorMissingConstants:
      return "eErrorMissingConstants";
    case sl::Result::eErrorCommonConstantsMissing:
      return "eErrorCommonConstantsMissing";
    case sl::Result::eErrorInvalidState:
      return "eErrorInvalidState";
    case sl::Result::eErrorInvalidParameter:
      return "eErrorInvalidParameter";
    default:
      return "eOther";
  }
}

#ifdef _WIN32
bool tryReadDwordRegistryValue(const char* subKey, const char* valueName, DWORD& outValue)
{
  DWORD value     = 0;
  DWORD valueSize = sizeof(value);
  const LONG status = RegGetValueA(HKEY_LOCAL_MACHINE, subKey, valueName, RRF_RT_REG_DWORD, nullptr, &value, &valueSize);
  if(status != ERROR_SUCCESS)
  {
    return false;
  }
  outValue = value;
  return true;
}

bool getFixedFileVersion(const char* filePath, VS_FIXEDFILEINFO& outInfo)
{
  if(filePath == nullptr || filePath[0] == '\0')
  {
    return false;
  }

  DWORD handle = 0;
  DWORD size   = GetFileVersionInfoSizeA(filePath, &handle);
  if(size == 0)
  {
    return false;
  }

  std::vector<char> buffer(size);
  if(GetFileVersionInfoA(filePath, 0, size, buffer.data()) == FALSE)
  {
    return false;
  }

  void* verPtr = nullptr;
  UINT  verLen = 0;
  if(VerQueryValueA(buffer.data(), "\\", &verPtr, &verLen) == FALSE || verPtr == nullptr || verLen < sizeof(VS_FIXEDFILEINFO))
  {
    return false;
  }

  outInfo = *reinterpret_cast<const VS_FIXEDFILEINFO*>(verPtr);
  return true;
}

void logFileVersion(const char* label, const char* filePath)
{
  VS_FIXEDFILEINFO versionInfo{};
  if(!getFixedFileVersion(filePath, versionInfo))
  {
    LOGW("SL diagnostics: file version unavailable for %s at '%s'\n", label ? label : "unknown", filePath ? filePath : "null");
    return;
  }

  const uint32_t major = HIWORD(versionInfo.dwFileVersionMS);
  const uint32_t minor = LOWORD(versionInfo.dwFileVersionMS);
  const uint32_t build = HIWORD(versionInfo.dwFileVersionLS);
  const uint32_t rev   = LOWORD(versionInfo.dwFileVersionLS);
  LOGD("SL diagnostics: %s version %u.%u.%u.%u (%s)\n", label ? label : "unknown", major, minor, build, rev, filePath);
}

bool copyModulePath(HMODULE module, char* outPath, DWORD outPathSize)
{
  if(module == nullptr || outPath == nullptr || outPathSize == 0)
  {
    return false;
  }
  const DWORD n = GetModuleFileNameA(module, outPath, outPathSize);
  return (n > 0 && n < outPathSize);
}

bool buildSiblingPath(const char* basePath, const char* fileName, char* outPath, size_t outPathSize)
{
  if(basePath == nullptr || fileName == nullptr || outPath == nullptr || outPathSize == 0)
  {
    return false;
  }
  std::string  path(basePath);
  const size_t slashPos = path.find_last_of("\\/");
  if(slashPos == std::string::npos)
  {
    return false;
  }
  path.resize(slashPos + 1);
  path += fileName;
  if(path.size() + 1 > outPathSize)
  {
    return false;
  }
  std::memcpy(outPath, path.c_str(), path.size() + 1);
  return true;
}

bool containsInsensitive(const char* haystack, const char* needle)
{
  if(haystack == nullptr || needle == nullptr)
  {
    return false;
  }
  std::string h(haystack);
  std::string n(needle);
  std::transform(h.begin(), h.end(), h.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return h.find(n) != std::string::npos;
}
#endif

}  // namespace

template <typename T>
static T* loadSlProc(void* module, const char* name)
{
#ifdef _WIN32
  return module ? reinterpret_cast<T*>(GetProcAddress(static_cast<HMODULE>(module), name)) : nullptr;
#else
  (void)module;
  (void)name;
  return nullptr;
#endif
}

bool StreamlineIntegration::hasFlag(sl::DLSSGFlags flags, sl::DLSSGFlags flag)
{
  return (static_cast<uint32_t>(flags) & static_cast<uint32_t>(flag)) != 0;
}

void StreamlineIntegration::setFlag(sl::DLSSGFlags& flags, sl::DLSSGFlags flag, bool enabled)
{
  const uint32_t flagBits = static_cast<uint32_t>(flag);
  uint32_t       bits     = static_cast<uint32_t>(flags);
  if(enabled)
  {
    bits |= flagBits;
  }
  else
  {
    bits &= ~flagBits;
  }
  flags = static_cast<sl::DLSSGFlags>(bits);
}

// Streamline matrices are row-major for row vectors (v * M, the translation in
// row 3; see sl_matrix_helpers.h). glm stores column-vector matrices
// column-major, which is the same sixteen floats: column i of `m` is row i.
sl::float4x4 StreamlineIntegration::toSlMatrix(const glm::mat4& m)
{
  sl::float4x4 out{};
  for(int i = 0; i < 4; ++i)
    out.row[i] = sl::float4(m[i][0], m[i][1], m[i][2], m[i][3]);
  return out;
}

sl::Resource StreamlineIntegration::makeVkResource(VkImage image, VkImageView view, VkFormat format, VkExtent2D extent, VkImageLayout layout)
{
  sl::Resource res(sl::ResourceType::eTex2d, image, nullptr, view, static_cast<uint32_t>(layout));
  res.width        = extent.width;
  res.height       = extent.height;
  res.nativeFormat = static_cast<uint32_t>(format);
  res.mipLevels    = 1;
  res.arrayLayers  = 1;
  return res;
}

// outRequirements is replaced only by a successful query, so a failure keeps
// the caller's built-in set.
bool StreamlineIntegration::queryDlssgVulkanRequirements(VulkanRequirements& outRequirements, const char* projectId, const char* engineVersion)
{
#ifdef _WIN32
  HMODULE slModule = LoadLibraryA("sl.interposer.dll");
  if(slModule == nullptr)
  {
    LOGW("SL requirements query: failed to load sl.interposer.dll from runtime path\n");
    return false;
  }

  auto* slInit                   = loadSlProc<PFun_slInit>(slModule, "slInit");
  auto* slShutdown               = loadSlProc<PFun_slShutdown>(slModule, "slShutdown");
  auto* slGetFeatureRequirements = loadSlProc<PFun_slGetFeatureRequirements>(slModule, "slGetFeatureRequirements");
  if(slInit == nullptr || slShutdown == nullptr || slGetFeatureRequirements == nullptr)
  {
    LOGW("SL requirements query: required entry points missing (slInit/slShutdown/slGetFeatureRequirements)\n");
    FreeLibrary(slModule);
    return false;
  }

  sl::Preferences pref{};
  pref.showConsole = false;
  // eOff (the default) silences SL's eInfo/eHint stream; SL emits eWarn /
  // eError regardless of this setting, so real problems still surface.
  pref.logLevel = slLogLevelFromEnv();
  if(pref.logLevel != sl::LogLevel::eOff)
    pref.logMessageCallback = &slLogMessageCallback;
  pref.flags = sl::PreferenceFlags::eAllowOTA | sl::PreferenceFlags::eLoadDownloadedPlugins
               | sl::PreferenceFlags::eDisableCLStateTracking | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
  const bool useManualHooking = (std::getenv("SL_DISABLE_MANUAL_HOOKING") == nullptr);
  if(useManualHooking)
  {
    pref.flags |= sl::PreferenceFlags::eUseManualHooking;
  }
  pref.featuresToLoad    = kStreamlineFeatures;
  pref.numFeaturesToLoad = static_cast<uint32_t>(std::size(kStreamlineFeatures));
  pref.engine            = sl::EngineType::eCustom;
  pref.engineVersion     = engineVersion;
  pref.projectId         = projectId;
  pref.renderAPI         = sl::RenderAPI::eVulkan;

  // slInit loads every SL plugin DLL and prints one signature-verification
  // line per DLL; see ScopedSlSignatureNoiseFilter.
  sl::Result initResult;
  {
    [[maybe_unused]] ScopedSlSignatureNoiseFilter silencer;
    initResult = slInit(pref, sl::kSDKVersion);
  }
  if(initResult != sl::Result::eOk)
  {
    LOGW("SL requirements query: slInit failed: %d\n", static_cast<int32_t>(initResult));
    FreeLibrary(slModule);
    return false;
  }

  sl::FeatureRequirements req{};
  const sl::Result        reqResult = slGetFeatureRequirements(sl::kFeatureDLSS_G, req);
  {
    [[maybe_unused]] ScopedSlSignatureNoiseFilter silencer;
    (void)slShutdown();
  }
  FreeLibrary(slModule);
  if(reqResult != sl::Result::eOk)
  {
    LOGW("SL requirements query: slGetFeatureRequirements(DLSS_G) failed: %d\n", static_cast<int32_t>(reqResult));
    return false;
  }

  outRequirements                                = {};
  outRequirements.valid                          = true;
  outRequirements.vkNumGraphicsQueuesRequired    = req.vkNumGraphicsQueuesRequired;
  outRequirements.vkNumComputeQueuesRequired     = req.vkNumComputeQueuesRequired;
  outRequirements.vkNumOpticalFlowQueuesRequired = req.vkNumOpticalFlowQueuesRequired;
  outRequirements.instanceExtensions.reserve(req.vkNumInstanceExtensions);
  outRequirements.deviceExtensions.reserve(req.vkNumDeviceExtensions);
  outRequirements.features12.reserve(req.vkNumFeatures12);
  outRequirements.features13.reserve(req.vkNumFeatures13);

  for(uint32_t i = 0; i < req.vkNumInstanceExtensions; ++i)
  {
    if(req.vkInstanceExtensions != nullptr && req.vkInstanceExtensions[i] != nullptr)
      outRequirements.instanceExtensions.emplace_back(req.vkInstanceExtensions[i]);
  }
  for(uint32_t i = 0; i < req.vkNumDeviceExtensions; ++i)
  {
    if(req.vkDeviceExtensions != nullptr && req.vkDeviceExtensions[i] != nullptr)
      outRequirements.deviceExtensions.emplace_back(req.vkDeviceExtensions[i]);
  }
  for(uint32_t i = 0; i < req.vkNumFeatures12; ++i)
  {
    if(req.vkFeatures12 != nullptr && req.vkFeatures12[i] != nullptr)
      outRequirements.features12.emplace_back(req.vkFeatures12[i]);
  }
  for(uint32_t i = 0; i < req.vkNumFeatures13; ++i)
  {
    if(req.vkFeatures13 != nullptr && req.vkFeatures13[i] != nullptr)
      outRequirements.features13.emplace_back(req.vkFeatures13[i]);
  }

  return true;
#else
  (void)projectId;
  (void)engineVersion;
  return false;
#endif
}

bool StreamlineIntegration::init(const InitInfo& info)
{
  // This function runs before the main window exists (SL's manual hooking has
  // to patch the Vulkan entry points before nvapp builds the swapchain), so it
  // is dead time the user spends looking at an empty desktop. Each step is timed: it takes several
  // seconds on a cold start and the breakdown is not obvious from outside.
  //
  // nvutils::ScopedTimer is spelled out rather than SCOPED_TIMER because that
  // macro names its local literally "scopedTimer__LINE__" (the ## never
  // expands), so several uses in one function collide.
  // -------- Step 1: Load the SL interposer DLL + resolve core entry points --------
  {
    nvutils::ScopedTimer t("SL: load interposer + entry points");
    if(!loadSlInterposerAndCoreEntryPoints())
      return false;
  }

  // -------- Step 2: Build sl::Preferences (engine identity, manual hooking, feature list) --------
  sl::Preferences pref{};
  buildSlPreferences(info, pref);

  // -------- Step 3: Vulkan GPU + Windows display / HAGS diagnostics --------
  {
    nvutils::ScopedTimer t("SL: platform diagnostics");
    logVulkanAndPlatformDiagnostics(info);
  }

  // -------- Step 4: SL init + Vulkan device hookup --------
  m_device = info.device;
  {
    nvutils::ScopedTimer t("SL: slInit + slSetVulkanInfo");
    if(!initSlVulkanHookup(info, pref))
      return false;
  }

  // -------- Step 5: Manual-hooking proxy load (Vulkan entry-point thunks) --------
  {
    nvutils::ScopedTimer t("SL: manual-hooking proxy load");
    loadVulkanProxyHooks(info);
  }

  // -------- Step 6: Probe SL feature support + diagnostics on failure --------
  {
    nvutils::ScopedTimer t("SL: feature support probe");
    probeSlFeatureSupport(info);
  }

  // -------- Step 7: Resolve per-feature function pointers + apply default options --------
  {
    nvutils::ScopedTimer t("SL: per-feature functions + defaults");
    resolvePerFeatureFunctionsAndApplyDefaults();
  }

  return true;
}

// Step 1: load sl.interposer.dll, resolve every SL core entry point we
// rely on, and abort (via deinit()) if any are missing. Non-Windows builds
// fail outright -- SL has no Linux Vulkan distribution this app can use.
bool StreamlineIntegration::loadSlInterposerAndCoreEntryPoints()
{
#ifdef _WIN32
  m_slModule = LoadLibraryA("sl.interposer.dll");
  if(m_slModule == nullptr)
  {
    LOGW("Streamline interposer DLL not found in runtime path\n");
    return false;
  }
  char loadedPath[MAX_PATH] = {};
  if(copyModulePath(static_cast<HMODULE>(m_slModule), loadedPath, MAX_PATH))
  {
    LOGD("SL diagnostics: loaded interposer from '%s'\n", loadedPath);
    logFileVersion("sl.interposer.dll", loadedPath);
  }
#else
  return false;
#endif

  m_slInit                   = loadSlProc<PFun_slInit>(m_slModule, "slInit");
  m_slShutdown               = loadSlProc<PFun_slShutdown>(m_slModule, "slShutdown");
  m_slIsFeatureSupported     = loadSlProc<PFun_slIsFeatureSupported>(m_slModule, "slIsFeatureSupported");
  m_slSetVulkanInfo          = loadSlProc<PFun_slSetVulkanInfo>(m_slModule, "slSetVulkanInfo");
  m_slSetConstants           = loadSlProc<PFun_slSetConstants>(m_slModule, "slSetConstants");
  m_slSetTagForFrame         = loadSlProc<PFun_slSetTagForFrame>(m_slModule, "slSetTagForFrame");
  m_slGetNewFrameToken       = loadSlProc<PFun_slGetNewFrameToken>(m_slModule, "slGetNewFrameToken");
  m_slGetFeatureRequirements = loadSlProc<PFun_slGetFeatureRequirements>(m_slModule, "slGetFeatureRequirements");
  m_slGetFeatureFunction     = loadSlProc<PFun_slGetFeatureFunction>(m_slModule, "slGetFeatureFunction");
  if(m_slGetFeatureRequirements == nullptr)
  {
    LOGW("SL diagnostics: symbol slGetFeatureRequirements MISSING from interposer\n");
  }
  if(m_slInit == nullptr || m_slShutdown == nullptr || m_slIsFeatureSupported == nullptr || m_slSetVulkanInfo == nullptr
     || m_slSetConstants == nullptr || m_slSetTagForFrame == nullptr || m_slGetNewFrameToken == nullptr
     || m_slGetFeatureRequirements == nullptr || m_slGetFeatureFunction == nullptr)
  {
    LOGW("Streamline core entry points are missing\n");
    deinit();
    return false;
  }
  return true;
}

// Step 2: assemble the sl::Preferences blob that drives SL's plugin
// loading + identity-tagging path. SL_DISABLE_MANUAL_HOOKING clears
// eUseManualHooking (slSetVulkanInfo and loadVulkanProxyHooks still run), to
// isolate frame-generation hooking issues.
void StreamlineIntegration::buildSlPreferences(const InitInfo& info, sl::Preferences& pref) const
{
  pref.showConsole = false;
  // eOff (the default) silences SL's eInfo/eHint stream; SL emits eWarn /
  // eError regardless of this setting, so real problems still surface.
  pref.logLevel = slLogLevelFromEnv();
  if(pref.logLevel != sl::LogLevel::eOff)
    pref.logMessageCallback = &slLogMessageCallback;
  pref.flags = sl::PreferenceFlags::eDisableCLStateTracking | sl::PreferenceFlags::eUseFrameBasedResourceTagging;

  // OTA lets SL pull plugin DLLs newer than the ones we ship and load them in
  // preference to the local set. It runs inside slInit, which is by far the
  // most expensive step before the main window exists -- time the user
  // spends looking at an empty desktop.
  // Set SL_DISABLE_OTA=1 to skip it and run strictly against the shipped
  // sl.*.dll: useful for reproducible runs, and for measuring how
  // much of startup the probe accounts for.
  const char* disableOtaEnv = std::getenv("SL_DISABLE_OTA");
  const bool  disableOta    = (disableOtaEnv != nullptr && disableOtaEnv[0] != '\0' && disableOtaEnv[0] != '0');
  if(disableOta)
  {
    LOGD("SL startup: OTA disabled via SL_DISABLE_OTA; using the shipped plugins only.\n");
  }
  else
  {
    pref.flags |= sl::PreferenceFlags::eAllowOTA | sl::PreferenceFlags::eLoadDownloadedPlugins;
  }

  const bool useManualHooking = (std::getenv("SL_DISABLE_MANUAL_HOOKING") == nullptr);
  if(useManualHooking)
  {
    pref.flags |= sl::PreferenceFlags::eUseManualHooking;
  }
  const bool forceDlssG = (std::getenv("SL_FORCE_ENABLE_DLSS_G") != nullptr);
  if(!forceDlssG && detectHybridNvidiaIntel(info.instance))
  {
    LOGW("SL startup: hybrid NVIDIA+Intel adapter set detected; skipping DLSS-G plugin load by default to avoid swapchain init failures.\n");
    LOGW("SL startup: set SL_FORCE_ENABLE_DLSS_G=1 to re-enable DLSS-G plugin loading.\n");
    pref.featuresToLoad    = kStreamlineFeaturesNoFrameGen;
    pref.numFeaturesToLoad = static_cast<uint32_t>(std::size(kStreamlineFeaturesNoFrameGen));
  }
  else
  {
    pref.featuresToLoad    = kStreamlineFeatures;
    pref.numFeaturesToLoad = static_cast<uint32_t>(std::size(kStreamlineFeatures));
  }
  pref.applicationId = info.applicationId;
  pref.engine        = sl::EngineType::eCustom;
  pref.engineVersion = info.engineVersion;
  pref.projectId     = info.projectId;
  pref.renderAPI     = sl::RenderAPI::eVulkan;
}

// Step 3: emit a wide net of host-side diagnostics. Bug reports
// often arrive without driver / OS / display / HAGS context, so we capture
// every relevant probe up-front. Mutates only m_supportDiagnostics
// .hybridGraphicsLikely + the HAGS detection fields; everything else is
// log-only.
void StreamlineIntegration::logVulkanAndPlatformDiagnostics(const InitInfo& info)
{
  VkPhysicalDeviceProperties gpuProps{};
  vkGetPhysicalDeviceProperties(info.physicalDevice, &gpuProps);
  LOGD("SL diagnostics: Vulkan GPU '%s' vendor=0x%04X device=0x%04X type=%u\n", gpuProps.deviceName, gpuProps.vendorID,
       gpuProps.deviceID, static_cast<uint32_t>(gpuProps.deviceType));
  {
    uint32_t gpuCount = 0;
    if(vkEnumeratePhysicalDevices(info.instance, &gpuCount, nullptr) == VK_SUCCESS && gpuCount > 0)
    {
      std::vector<VkPhysicalDevice> gpus(gpuCount);
      if(vkEnumeratePhysicalDevices(info.instance, &gpuCount, gpus.data()) == VK_SUCCESS)
      {
        bool hasNvidia = false;
        bool hasIntel  = false;
        for(size_t gpuIndex = 0; gpuIndex < gpus.size(); ++gpuIndex)
        {
          VkPhysicalDevice           pd = gpus[gpuIndex];
          VkPhysicalDeviceProperties props{};
          vkGetPhysicalDeviceProperties(pd, &props);
          hasNvidia             = hasNvidia || (props.vendorID == 0x10DEu);
          hasIntel              = hasIntel || (props.vendorID == 0x8086u);
          const bool isSelected = (pd == info.physicalDevice);
          LOGD("SL diagnostics: adapter[%zu]%s '%s' vendor=0x%04X device=0x%04X type=%u\n", gpuIndex,
               isSelected ? " [selected]" : "", props.deviceName, props.vendorID, props.deviceID,
               static_cast<uint32_t>(props.deviceType));
        }
        m_supportDiagnostics.hybridGraphicsLikely = (hasNvidia && hasIntel);
        if(m_supportDiagnostics.hybridGraphicsLikely)
        {
          LOGW("SL diagnostics: hybrid graphics likely (NVIDIA + Intel Vulkan adapters detected)\n");
        }
      }
    }
  }
#ifdef _WIN32
  const bool isRemoteSession = (GetSystemMetrics(SM_REMOTESESSION) != 0);
  LOGD("SL diagnostics: remote session = %s\n", isRemoteSession ? "yes" : "no");
  // Re-resolved here (a cheap GetModuleFileNameA call) so the diagnostic block
  // stays self-contained instead of carrying state over from phase 1.
  char interposerPath[MAX_PATH] = {};
  copyModulePath(static_cast<HMODULE>(m_slModule), interposerPath, MAX_PATH);
  {
    char    dlssGPath[MAX_PATH] = {};
    HMODULE dlssGModule         = GetModuleHandleA("sl.dlss_g.dll");
    bool    haveDlssGPath       = false;
    if(dlssGModule != nullptr)
    {
      haveDlssGPath = copyModulePath(dlssGModule, dlssGPath, MAX_PATH);
    }
    if(!haveDlssGPath)
    {
      haveDlssGPath = buildSiblingPath(interposerPath, "sl.dlss_g.dll", dlssGPath, MAX_PATH);
    }
    if(haveDlssGPath)
    {
      logFileVersion("sl.dlss_g.dll", dlssGPath);
    }
  }
  {
    bool primaryDisplayLooksIntel = false;
    for(DWORD adapterIndex = 0;; ++adapterIndex)
    {
      DISPLAY_DEVICEA adapter{};
      adapter.cb = sizeof(adapter);
      if(!EnumDisplayDevicesA(nullptr, adapterIndex, &adapter, 0))
      {
        break;
      }
      if((adapter.StateFlags & DISPLAY_DEVICE_ATTACHED_TO_DESKTOP) == 0)
      {
        continue;
      }

      const bool isPrimary = (adapter.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE) != 0;
      LOGD("SL diagnostics: display adapter[%llu]%s '%s' (%s: %s) flags=0x%08llX\n",
           static_cast<uint64_t>(adapterIndex), isPrimary ? " [primary]" : "", adapter.DeviceString, adapter.DeviceName,
           (adapter.DeviceID[0] != '\0') ? adapter.DeviceID : "no-device-id", static_cast<uint64_t>(adapter.StateFlags));

      if(isPrimary && (containsInsensitive(adapter.DeviceString, "intel") || containsInsensitive(adapter.DeviceName, "intel")))
      {
        primaryDisplayLooksIntel = true;
      }

      for(DWORD monitorIndex = 0;; ++monitorIndex)
      {
        DISPLAY_DEVICEA monitor{};
        monitor.cb = sizeof(monitor);
        if(!EnumDisplayDevicesA(adapter.DeviceName, monitorIndex, &monitor, 0))
        {
          break;
        }
        if((monitor.StateFlags & DISPLAY_DEVICE_ACTIVE) == 0)
        {
          continue;
        }
        LOGD("SL diagnostics:   monitor[%llu] '%s' (%s) flags=0x%08llX\n", static_cast<uint64_t>(monitorIndex),
             monitor.DeviceString, monitor.DeviceName, static_cast<uint64_t>(monitor.StateFlags));
      }
    }
    if(primaryDisplayLooksIntel)
    {
      LOGW("SL diagnostics: primary desktop display appears attached to Intel adapter; this can block DLSS-G presentation support.\n");
    }
  }
  // LUID-match check: if the Vulkan render device is not the GPU driving
  // the primary desktop display (common on hybrid laptops where Windows
  // defaults to the iGPU), DLSS-G usually reports unsupported. Compared
  // against DXGI's primary adapter so we can hint at the
  // "High performance GPU" Windows Graphics Setting in the log.
  {
    VkPhysicalDeviceIDProperties idProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2  pdProps2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    pdProps2.pNext = &idProps;
    vkGetPhysicalDeviceProperties2(info.physicalDevice, &pdProps2);
    const bool vkLuidValid = (idProps.deviceLUIDValid != VK_FALSE);
    LOGD("SL diagnostics: Vulkan device LUID valid=%s LUID=%.2X%.2X%.2X%.2X%.2X%.2X%.2X%.2X\n", vkLuidValid ? "yes" : "no",
         idProps.deviceLUID[0], idProps.deviceLUID[1], idProps.deviceLUID[2], idProps.deviceLUID[3],
         idProps.deviceLUID[4], idProps.deviceLUID[5], idProps.deviceLUID[6], idProps.deviceLUID[7]);
#ifdef _WIN32
    if(vkLuidValid)
    {
      IDXGIFactory1* factory = nullptr;
      HRESULT        hr      = CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory));
      if(SUCCEEDED(hr) && factory != nullptr)
      {
        IDXGIAdapter1* dxgiAdapter = nullptr;
        hr                         = factory->EnumAdapters1(0, &dxgiAdapter);
        if(SUCCEEDED(hr) && dxgiAdapter != nullptr)
        {
          DXGI_ADAPTER_DESC1 desc = {};
          hr                      = dxgiAdapter->GetDesc1(&desc);
          if(SUCCEEDED(hr))
          {
            const LUID& primaryLuid = desc.AdapterLuid;
            const bool  luidMatch   = (std::memcmp(idProps.deviceLUID, &primaryLuid, VK_LUID_SIZE) == 0);
            if(luidMatch)
            {
              LOGD("SL diagnostics: primary DXGI adapter[0] '%ls' LUID=%.8llX:%.8llX -> Vulkan device matches primary display adapter.\n",
                   desc.Description, static_cast<uint64_t>(primaryLuid.HighPart), static_cast<uint64_t>(primaryLuid.LowPart));
            }
            else
            {
              LOGW("SL diagnostics: primary DXGI adapter[0] '%ls' LUID=%.8llX:%.8llX -> Vulkan device does NOT match primary display adapter.\n",
                   desc.Description, static_cast<uint64_t>(primaryLuid.HighPart), static_cast<uint64_t>(primaryLuid.LowPart));
              LOGW("SL diagnostics: Vulkan render GPU is not the primary display adapter; this can cause DLSS-G to report unsupported. Consider setting this app to use the primary GPU (e.g. Windows Graphics Settings -> High performance).\n");
            }
          }
          dxgiAdapter->Release();
        }
        factory->Release();
      }
    }
#endif
  }
  DWORD hagsMode = 0;
  if(tryReadDwordRegistryValue("SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers", "HwSchMode", hagsMode))
  {
    m_hagsKnown           = true;
    m_hagsEnabled         = (hagsMode == 2);
    const char* hagsState = (hagsMode == 2) ? "enabled" : (hagsMode == 1) ? "disabled" : "system/default";
    LOGD("SL diagnostics: HAGS registry HwSchMode=%llu (%s)\n", static_cast<uint64_t>(hagsMode), hagsState);
  }
  else
  {
    m_hagsKnown   = false;
    m_hagsEnabled = false;
    LOGD("SL diagnostics: HAGS registry HwSchMode not present (system/default)\n");
  }
#endif
}

// Step 4: drive slInit and the Vulkan-side hookup. Failure on the second
// step requires us to call slShutdown so the core SL state machine doesn't
// keep dangling references to our (now soon-to-be-destroyed) instance.
bool StreamlineIntegration::initSlVulkanHookup(const InitInfo& info, const sl::Preferences& pref)
{
  // slInit / slSetVulkanInfo load every SL plugin DLL (sl.common.dll,
  // sl.dlss_g.dll, sl.reflex.dll, sl.pcl.dll, ...) and print one
  // signature-verification line per DLL; see ScopedSlSignatureNoiseFilter.
  sl::Result res;
  {
    nvutils::ScopedTimer                          t("SL: slInit (plugin load + signature verify + OTA probe)");
    [[maybe_unused]] ScopedSlSignatureNoiseFilter silencer;
    res = m_slInit(pref, sl::kSDKVersion);
  }
  if(res != sl::Result::eOk)
  {
    LOGW("Streamline init failed: %d\n", static_cast<int32_t>(res));
    return false;
  }

  sl::VulkanInfo vkInfo{};
  vkInfo.device              = info.device;
  vkInfo.instance            = info.instance;
  vkInfo.physicalDevice      = info.physicalDevice;
  vkInfo.graphicsQueueFamily = info.graphicsQueueFamily;
  vkInfo.graphicsQueueIndex  = info.graphicsQueueIndex;
  vkInfo.computeQueueFamily  = info.computeQueueFamily;
  vkInfo.computeQueueIndex   = info.computeQueueIndex;

  {
    nvutils::ScopedTimer                          t("SL: slSetVulkanInfo");
    [[maybe_unused]] ScopedSlSignatureNoiseFilter silencer;
    res = m_slSetVulkanInfo(vkInfo);
  }
  if(res != sl::Result::eOk)
  {
    LOGW("Streamline Vulkan hookup failed: %d\n", static_cast<int32_t>(res));
    [[maybe_unused]] ScopedSlSignatureNoiseFilter silencer;
    m_slShutdown();
    return false;
  }
  return true;
}

// Step 5: manual-hooking mode patches the global Vulkan entry-point
// pointers (vkCreateSwapchainKHR, vkAcquireNextImageKHR, etc.) so SL can
// splice frame generation into the present + acquire path. Skipped on
// non-Windows builds.
void StreamlineIntegration::loadVulkanProxyHooks(const InitInfo& info)
{
#ifdef _WIN32
  auto* vkGetInstanceProcAddrProxy =
      reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(static_cast<HMODULE>(m_slModule), "vkGetInstanceProcAddr"));
  auto* vkGetDeviceProcAddrProxy =
      reinterpret_cast<PFN_vkGetDeviceProcAddr>(GetProcAddress(static_cast<HMODULE>(m_slModule), "vkGetDeviceProcAddr"));
  if(vkGetInstanceProcAddrProxy != nullptr && vkGetDeviceProcAddrProxy != nullptr)
  {
    m_vkGetDeviceProcAddrProxy = vkGetDeviceProcAddrProxy;
    m_proxyHookDevice          = info.device;
    auto loadInst              = [&](const char* name) { return vkGetInstanceProcAddrProxy(info.instance, name); };
    auto loadDev               = [&](const char* name) { return vkGetDeviceProcAddrProxy(info.device, name); };

    if(auto p = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(loadInst("vkCreateWin32SurfaceKHR")))
      vkCreateWin32SurfaceKHR = p;
    if(auto p = reinterpret_cast<PFN_vkDestroySurfaceKHR>(loadInst("vkDestroySurfaceKHR")))
      vkDestroySurfaceKHR = p;

    if(auto p = reinterpret_cast<PFN_vkCreateSwapchainKHR>(loadDev("vkCreateSwapchainKHR")))
      vkCreateSwapchainKHR = p;
    if(auto p = reinterpret_cast<PFN_vkDestroySwapchainKHR>(loadDev("vkDestroySwapchainKHR")))
      vkDestroySwapchainKHR = p;
    if(auto p = reinterpret_cast<PFN_vkGetSwapchainImagesKHR>(loadDev("vkGetSwapchainImagesKHR")))
      vkGetSwapchainImagesKHR = p;
    if(auto p = reinterpret_cast<PFN_vkAcquireNextImageKHR>(loadDev("vkAcquireNextImageKHR")))
      vkAcquireNextImageKHR = p;
    if(auto p = reinterpret_cast<PFN_vkQueuePresentKHR>(loadDev("vkQueuePresentKHR")))
      vkQueuePresentKHR = p;
    if(auto p = reinterpret_cast<PFN_vkDeviceWaitIdle>(loadDev("vkDeviceWaitIdle")))
      vkDeviceWaitIdle = p;

    const void* proxyCreateSwapchain  = reinterpret_cast<void*>(loadDev("vkCreateSwapchainKHR"));
    const void* proxyAcquireNextImage = reinterpret_cast<void*>(loadDev("vkAcquireNextImageKHR"));
    const void* proxyQueuePresent     = reinterpret_cast<void*>(loadDev("vkQueuePresentKHR"));
    const bool  swapchainHooked =
        (proxyCreateSwapchain != nullptr && reinterpret_cast<void*>(vkCreateSwapchainKHR) == proxyCreateSwapchain);
    const bool acquireHooked =
        (proxyAcquireNextImage != nullptr && reinterpret_cast<void*>(vkAcquireNextImageKHR) == proxyAcquireNextImage);
    const bool presentHooked = (proxyQueuePresent != nullptr && reinterpret_cast<void*>(vkQueuePresentKHR) == proxyQueuePresent);
    // In the healthy case all three hooks installed; emit as LOGD so the
    // one-time boot log stays quiet by default.  Any NOT_HOOKED outcome
    // breaks DLSS-G and is worth an escalated LOGW.
    const auto hookLog = [](bool ok, const char* name, const void* proxy, const void* current) {
      if(ok)
      {
        LOGD("SL diagnostics: proxy %s=%p current=%p HOOKED\n", name, proxy, current);
      }
      else
      {
        LOGW("SL diagnostics: proxy %s=%p current=%p NOT_HOOKED\n", name, proxy, current);
      }
    };
    hookLog(swapchainHooked, "vkCreateSwapchainKHR", proxyCreateSwapchain, reinterpret_cast<void*>(vkCreateSwapchainKHR));
    hookLog(acquireHooked, "vkAcquireNextImageKHR", proxyAcquireNextImage, reinterpret_cast<void*>(vkAcquireNextImageKHR));
    hookLog(presentHooked, "vkQueuePresentKHR", proxyQueuePresent, reinterpret_cast<void*>(vkQueuePresentKHR));
  }
  else
  {
    LOGW("SL diagnostics: Vulkan proxy proc loaders not found on interposer module\n");
  }
#else
  (void)info;
#endif
}

// Step 6: ask SL whether each feature (DLSS-RR, DLSS, DLSS-G, Reflex) is
// supported on the active adapter, log the verdict for support tickets,
// and refresh the requirements diagnostics so a follow-up "why didn't FG
// turn on?" question can be answered from the log.
void StreamlineIntegration::probeSlFeatureSupport(const InitInfo& info)
{
  sl::AdapterInfo adapter{};
  adapter.vkPhysicalDevice = info.physicalDevice;

  // Each slIsFeatureSupported triggers the NGX model loader, which prints one
  // signature-verification line per model DLL; see ScopedSlSignatureNoiseFilter.
  sl::Result rrSupport;
  sl::Result ssSupport;
  sl::Result fgSupport;
  sl::Result reflexSupport;
  {
    [[maybe_unused]] ScopedSlSignatureNoiseFilter silencer;
    rrSupport     = m_slIsFeatureSupported(sl::kFeatureDLSS_RR, adapter);
    ssSupport     = m_slIsFeatureSupported(sl::kFeatureDLSS, adapter);
    fgSupport     = m_slIsFeatureSupported(sl::kFeatureDLSS_G, adapter);
    reflexSupport = m_slIsFeatureSupported(sl::kFeatureReflex, adapter);
  }
  LOGD("SL feature support results: DLSS=%d (%s), DLSS_RR=%d (%s), DLSS_G=%d (%s), Reflex=%d (%s)\n",
       static_cast<int32_t>(ssSupport), slResultToString(ssSupport), static_cast<int32_t>(rrSupport),
       slResultToString(rrSupport), static_cast<int32_t>(fgSupport), slResultToString(fgSupport),
       static_cast<int32_t>(reflexSupport), slResultToString(reflexSupport));
  m_supportDiagnostics.fgSupportResult = static_cast<int32_t>(fgSupport);
  m_fgSupported                        = (fgSupport == sl::Result::eOk);
  if(!m_fgSupported)
  {
    const char* reason = "unknown";
    switch(fgSupport)
    {
      case sl::Result::eOk:
        reason = "ok";
        break;
      case sl::Result::eErrorFeatureNotSupported:
        reason = "feature not supported (adapter/platform/runtime)";
        break;
      case sl::Result::eErrorDriverOutOfDate:
        reason = "driver out of date";
        break;
      case sl::Result::eErrorOSOutOfDate:
        reason = "OS out of date";
        break;
      case sl::Result::eErrorInvalidParameter:
        reason = "invalid parameter";
        break;
      case sl::Result::eErrorNotInitialized:
        reason = "SL not initialized";
        break;
      default:
        break;
    }
    LOGW("DLSS Frame Generation unsupported: %d (%s)\n", static_cast<int32_t>(fgSupport), reason);
  }
  m_initialized = true;
  refreshSupportDiagnostics();
  if(!m_fgSupported && m_supportDiagnostics.requirementsValid)
  {
    LOGW("DLSS-G requirements flags: 0x%08X\n", m_supportDiagnostics.requirementFlags);
    LOGW("DLSS-G requirement bits: D3D11=%s D3D12=%s Vulkan=%s VSyncOffRequired=%s HAGSRequired=%s\n",
         (m_supportDiagnostics.requirementFlags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eD3D11Supported)) ? "yes" : "no",
         (m_supportDiagnostics.requirementFlags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eD3D12Supported)) ? "yes" : "no",
         (m_supportDiagnostics.requirementFlags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eVulkanSupported)) ? "yes" : "no",
         (m_supportDiagnostics.requirementFlags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eVSyncOffRequired)) ? "yes" : "no",
         (m_supportDiagnostics.requirementFlags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eHardwareSchedulingRequired)) ?
             "yes" :
             "no");
    LOGW("DLSS-G OS detected/required: %u.%u.%u / %u.%u.%u\n", m_supportDiagnostics.osDetectedMajor,
         m_supportDiagnostics.osDetectedMinor, m_supportDiagnostics.osDetectedBuild, m_supportDiagnostics.osRequiredMajor,
         m_supportDiagnostics.osRequiredMinor, m_supportDiagnostics.osRequiredBuild);
    LOGW("DLSS-G driver detected/required: %u.%u.%u / %u.%u.%u\n", m_supportDiagnostics.driverDetectedMajor,
         m_supportDiagnostics.driverDetectedMinor, m_supportDiagnostics.driverDetectedBuild, m_supportDiagnostics.driverRequiredMajor,
         m_supportDiagnostics.driverRequiredMinor, m_supportDiagnostics.driverRequiredBuild);
    const bool requiresHags =
        (m_supportDiagnostics.requirementFlags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eHardwareSchedulingRequired)) != 0;
    if(requiresHags && (!m_hagsKnown || !m_hagsEnabled))
    {
      LOGW("DLSS-G warning: Hardware-accelerated GPU scheduling is required but not confirmed enabled.\n");
    }
  }

  m_reflexAvailable = (reflexSupport == sl::Result::eOk);
}

// Step 7: resolve the per-feature SL function pointers (DLSS-G options /
// state, Reflex options, PCL marker) and apply the default DLSS-G
// + Reflex configurations so a UI toggle on frame 0 doesn't see a half-
// initialized state.
void StreamlineIntegration::resolvePerFeatureFunctionsAndApplyDefaults()
{
  if(m_slGetFeatureFunction != nullptr)
  {
    void* f = nullptr;
    if(m_slGetFeatureFunction(sl::kFeatureDLSS_G, "slDLSSGSetOptions", f) == sl::Result::eOk)
    {
      m_slDLSSGSetOptions = reinterpret_cast<PFun_slDLSSGSetOptions*>(f);
    }
    f = nullptr;
    if(m_slGetFeatureFunction(sl::kFeatureDLSS_G, "slDLSSGGetState", f) == sl::Result::eOk)
    {
      m_slDLSSGGetState = reinterpret_cast<PFun_slDLSSGGetState*>(f);
    }
    f = nullptr;
    if(m_slGetFeatureFunction(sl::kFeatureReflex, "slReflexSetOptions", f) == sl::Result::eOk)
    {
      m_slReflexSetOptions = reinterpret_cast<PFun_slReflexSetOptions*>(f);
    }
    f = nullptr;
    if(m_slGetFeatureFunction(sl::kFeaturePCL, "slPCLSetMarker", f) == sl::Result::eOk)
    {
      m_slPCLSetMarker = reinterpret_cast<PFun_slPCLSetMarker*>(f);
    }
  }

  if(m_reflexAvailable)
  {
    m_reflexOptions.mode = sl::ReflexMode::eLowLatency;
    if(m_slReflexSetOptions != nullptr)
    {
      (void)m_slReflexSetOptions(m_reflexOptions);
    }
  }

  m_dlssgOptions.mode                = sl::DLSSGMode::eOff;
  m_dlssgOptions.numFramesToGenerate = 1;
  m_dlssgOptions.flags               = sl::DLSSGFlags::eRetainResourcesWhenOff;
  m_dlssgOptions.onErrorCallback     = dlssgApiErrorCallback;
  applyDlssgOptions();
}

void StreamlineIntegration::deinit()
{
  if(m_initialized && m_slShutdown != nullptr)
  {
    [[maybe_unused]] ScopedSlSignatureNoiseFilter silencer;
    (void)m_slShutdown();
  }

  // Never FreeLibrary(sl.interposer.dll) here. Unloading the interposer
  // invalidates the proxy thunks that init() patched into our global
  // Vulkan pointers — and those pointers are still used by the rest of
  // destroyResources() (LightsVk::deinit, GBuffer::deinit, ... all call
  // vkDeviceWaitIdle). The next call would jump into unmapped memory and
  // crash ("Access violation executing location ..."). slShutdown() is
  // enough; the OS unmaps the module at process exit. We deliberately
  // keep m_slModule set so a follow-up init() re-uses the same module.
  //
  // We DO clear every cached SL entry-point pointer below; nothing should
  // call them between deinit() and the next init().

  m_slInit                   = nullptr;
  m_slShutdown               = nullptr;
  m_slIsFeatureSupported     = nullptr;
  m_slSetVulkanInfo          = nullptr;
  m_slSetConstants           = nullptr;
  m_slSetTagForFrame         = nullptr;
  m_slGetNewFrameToken       = nullptr;
  m_slGetFeatureRequirements = nullptr;
  m_slGetFeatureFunction     = nullptr;
  m_slDLSSGSetOptions        = nullptr;
  m_slDLSSGGetState          = nullptr;
  m_slReflexSetOptions       = nullptr;
  m_slPCLSetMarker           = nullptr;
  m_vkGetDeviceProcAddrProxy = nullptr;
  m_proxyHookDevice          = VK_NULL_HANDLE;
  m_device                   = VK_NULL_HANDLE;
  m_fgInputsFence            = VK_NULL_HANDLE;
  m_fgInputsWaitFailing      = false;

  m_initialized                    = false;
  m_fgSupported                    = false;
  m_fgEnabled                      = false;
  m_reflexAvailable                = false;
  m_fgState                        = {};
  m_supportDiagnostics             = {};
  m_hagsKnown                      = false;
  m_hagsEnabled                    = false;
  m_loggedRequirementsOnce         = false;
  m_hasCachedFrameToken            = false;
  m_cachedFrameTokenIndex          = 0;
  m_cachedFrameToken               = nullptr;
  m_fgDiagCounter                  = 0;
  m_diagWindowSetConstants         = 0;
  m_diagWindowSetTag               = 0;
  m_diagWindowRenderSubmitStart    = 0;
  m_diagWindowRenderSubmitEnd      = 0;
  m_diagWindowPresentStart         = 0;
  m_diagWindowPresentEnd           = 0;
  m_diagWindowTokenRequests        = 0;
  m_diagWindowTokenReused          = 0;
  m_diagWindowTokenNew             = 0;
  m_diagWindowTokenFailed          = 0;
  m_diagWindowPresentedRawTotal    = 0;
  m_diagWindowStateCalls           = 0;
  m_diagWindowHookChecks           = 0;
  m_diagWindowHookPresentOk        = 0;
  m_diagWindowHookAcquireOk        = 0;
  m_diagWindowHookSwapchainOk      = 0;
  m_diagWindowHookRepairs          = 0;
  m_fgPassThroughWindows           = 0;
  m_loggedFgPassThroughWarning     = false;
}

void StreamlineIntegration::setFrameGenerationEnabled(bool enabled)
{
  if(!m_initialized || !m_fgSupported)
  {
    m_fgEnabled = false;
    return;
  }

  m_fgEnabled         = enabled;
  m_dlssgOptions.mode = enabled ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff;
  if(m_dlssgOptions.numFramesToGenerate == 0)
  {
    m_dlssgOptions.numFramesToGenerate = 1;
  }

  applyDlssgOptions();
  // DLSS-G needs Reflex on (DLSSGStatus::eFailReflexNotDetectedAtRuntime);
  // a chosen On + Boost stays.
  if(enabled && m_reflexAvailable && m_reflexOptions.mode == sl::ReflexMode::eOff)
  {
    m_reflexOptions.mode = sl::ReflexMode::eLowLatency;
    if(m_slReflexSetOptions != nullptr)
    {
      (void)m_slReflexSetOptions(m_reflexOptions);
    }
  }

  refreshFrameGenerationState();
  // Internal-state snapshot for support tickets; LOGD so it's silent in
  // release.
  LOGD("DLSS-G toggle snapshot: enabled=%d mode=%u numFrames=%u presented=x%u max=%u status=0x%08X\n",
       m_fgEnabled ? 1 : 0, static_cast<uint32_t>(m_dlssgOptions.mode), m_dlssgOptions.numFramesToGenerate,
       m_fgState.numFramesActuallyPresented, m_fgState.numFramesToGenerateMax, m_fgState.statusMask);
}

void StreamlineIntegration::setNumFramesToGenerate(uint32_t numFramesToGenerate)
{
  if(!m_initialized || !m_fgSupported)
  {
    return;
  }
  // DLSSGState::numFramesToGenerateMax is the runtime's limit (up to 5 on 6x devices).
  refreshFrameGenerationState();
  const uint32_t maxFrames           = m_fgState.valid ? std::max(1u, m_fgState.numFramesToGenerateMax) : 1u;
  m_dlssgOptions.numFramesToGenerate = std::clamp(numFramesToGenerate, 1u, maxFrames);
  applyDlssgOptions();
  refreshFrameGenerationState();
  // Internal-state snapshot for support tickets; LOGD so it's silent in
  // release.
  LOGD("DLSS-G multiplier snapshot: enabled=%d mode=%u numFrames=%u presented=x%u max=%u status=0x%08X\n",
       m_fgEnabled ? 1 : 0, static_cast<uint32_t>(m_dlssgOptions.mode), m_dlssgOptions.numFramesToGenerate,
       m_fgState.numFramesActuallyPresented, m_fgState.numFramesToGenerateMax, m_fgState.statusMask);
}

void StreamlineIntegration::setQueueParallelismMode(sl::DLSSGQueueParallelismMode mode)
{
  if(!m_initialized || !m_fgSupported)
  {
    return;
  }
  m_dlssgOptions.queueParallelismMode = mode;
  applyDlssgOptions();
}

bool StreamlineIntegration::getFlagRetainResourcesWhenOff() const
{
  return hasFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eRetainResourcesWhenOff);
}
void StreamlineIntegration::setFlagRetainResourcesWhenOff(bool enabled)
{
  setFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eRetainResourcesWhenOff, enabled);
  applyDlssgOptions();
}

bool StreamlineIntegration::getFlagRequestVRAMEstimate() const
{
  return hasFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eRequestVRAMEstimate);
}
void StreamlineIntegration::setFlagRequestVRAMEstimate(bool enabled)
{
  setFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eRequestVRAMEstimate, enabled);
  applyDlssgOptions();
  // The next state query asks for a fresh estimate.
  m_vramEstimateCountdown = 0;
  m_lastVramEstimateBytes = 0;
}

bool StreamlineIntegration::getFlagShowOnlyInterpolatedFrame() const
{
  return hasFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eShowOnlyInterpolatedFrame);
}
void StreamlineIntegration::setFlagShowOnlyInterpolatedFrame(bool enabled)
{
  setFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eShowOnlyInterpolatedFrame, enabled);
  applyDlssgOptions();
}

bool StreamlineIntegration::getFlagFullscreenMenuDetection() const
{
  return hasFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eEnableFullscreenMenuDetection);
}
void StreamlineIntegration::setFlagFullscreenMenuDetection(bool enabled)
{
  setFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eEnableFullscreenMenuDetection, enabled);
  applyDlssgOptions();
}

bool StreamlineIntegration::getFlagDynamicResolutionEnabled() const
{
  return hasFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eDynamicResolutionEnabled);
}
void StreamlineIntegration::setFlagDynamicResolutionEnabled(bool enabled)
{
  setFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eDynamicResolutionEnabled, enabled);
  applyDlssgOptions();
}

void StreamlineIntegration::setDynamicResolutionSize(uint32_t width, uint32_t height)
{
  m_dlssgOptions.dynamicResWidth  = std::max(1u, width);
  m_dlssgOptions.dynamicResHeight = std::max(1u, height);
  applyDlssgOptions();
}

void StreamlineIntegration::setReflexMode(sl::ReflexMode mode)
{
  if(!m_initialized || !m_reflexAvailable)
  {
    return;
  }
  if(mode == sl::ReflexMode::eOff && m_fgEnabled)
  {
    LOGW("Reflex stays on while Frame Generation is enabled\n");
    mode = sl::ReflexMode::eLowLatency;
  }
  m_reflexOptions.mode = mode;
  if(m_slReflexSetOptions != nullptr)
  {
    (void)m_slReflexSetOptions(m_reflexOptions);
  }
}

void StreamlineIntegration::setReflexFrameLimitUs(uint32_t frameLimitUs)
{
  if(!m_initialized || !m_reflexAvailable)
  {
    return;
  }
  m_reflexOptions.frameLimitUs = std::min(frameLimitUs, app_common::kReflexFrameLimitMaxUs);
  if(m_slReflexSetOptions != nullptr)
  {
    (void)m_slReflexSetOptions(m_reflexOptions);
  }
}

void StreamlineIntegration::refreshFrameGenerationState()
{
  m_fgState = {};
  if(!m_initialized || !m_fgSupported)
  {
    return;
  }

  sl::DLSSGState state{};
  if(m_slDLSSGGetState == nullptr)
  {
    return;
  }
  // The VRAM estimate is computed only when the options carrying the request
  // flag are passed. The DLSS-G guide calls it too expensive per frame, so this
  // per-frame query passes them every kVramEstimateInterval calls (about once
  // a second) and reports the last estimate in between.
  const bool vramRequested = hasFlag(m_dlssgOptions.flags, sl::DLSSGFlags::eRequestVRAMEstimate);
  const bool wantsVram     = vramRequested && m_vramEstimateCountdown == 0;
  m_vramEstimateCountdown =
      wantsVram ? kVramEstimateInterval - 1 : (m_vramEstimateCountdown > 0 ? m_vramEstimateCountdown - 1 : 0);
  const sl::Result r = m_slDLSSGGetState(m_viewport, state, wantsVram ? &m_dlssgOptions : nullptr);
  if(r != sl::Result::eOk)
  {
    return;
  }
  if(wantsVram)
    m_lastVramEstimateBytes = state.estimatedVRAMUsageInBytes;

  m_fgState.valid                      = true;
  m_fgState.statusMask                 = static_cast<uint32_t>(state.status);
  m_fgState.numFramesActuallyPresented = state.numFramesActuallyPresented;
  m_fgState.numFramesToGenerateMax     = state.numFramesToGenerateMax;
  m_fgState.estimatedVRAMUsageInBytes  = vramRequested ? m_lastVramEstimateBytes : 0;
  m_fgState.vsyncSupportAvailable      = (state.bIsVsyncSupportAvailable == sl::Boolean::eTrue);
  m_diagWindowPresentedRawTotal += state.numFramesActuallyPresented;
  ++m_diagWindowStateCalls;

  // Throttled telemetry: every 30 calls (about one per frame, see ForestElement::onAttach)
  // log SL's FG state next to the integration's lifecycle counters and detect
  // "healthy lifecycle but no interpolation" (presentedAvg ~1), which usually
  // points at runtime / entitlement gating rather than this integration.
  // Only while FG is enabled: with it off SL never runs and presentedAvg is
  // always ~1. Counters reset every window so a re-enable starts clean.
  // (ImGui::GetIO().Framerate is render-loop FPS, not presented FPS.)
  if((++m_fgDiagCounter % 30u) == 0u)
  {
    if(m_fgEnabled)
    {
      const double presentedAvg =
          (m_diagWindowStateCalls > 0) ? (double(m_diagWindowPresentedRawTotal) / double(m_diagWindowStateCalls)) : 0.0;
      // LOGD so the line is available in support logs but silent in release;
      // the pass-through warning below stays LOGW because it is a real fault.
      LOGD("DLSS-G runtime: enabled=%d mode=%u numFrames=%u presentedRaw=%u presentedAvg=%.2f max=%u status=0x%08X lifecycle[c=%u t=%u rs=%u re=%u ps=%u pe=%u tok(req=%u reuse=%u new=%u fail=%u) hook(chk=%u sw=%u acq=%u pres=%u repair=%u)]\n",
           m_fgEnabled ? 1 : 0, static_cast<uint32_t>(m_dlssgOptions.mode), m_dlssgOptions.numFramesToGenerate,
           m_fgState.numFramesActuallyPresented, presentedAvg, m_fgState.numFramesToGenerateMax, m_fgState.statusMask,
           m_diagWindowSetConstants, m_diagWindowSetTag, m_diagWindowRenderSubmitStart, m_diagWindowRenderSubmitEnd,
           m_diagWindowPresentStart, m_diagWindowPresentEnd, m_diagWindowTokenRequests, m_diagWindowTokenReused,
           m_diagWindowTokenNew, m_diagWindowTokenFailed, m_diagWindowHookChecks, m_diagWindowHookSwapchainOk,
           m_diagWindowHookAcquireOk, m_diagWindowHookPresentOk, m_diagWindowHookRepairs);

      const bool lifecycleHealthy = (m_diagWindowSetTag > 0) && (m_diagWindowSetConstants > 0) && (m_diagWindowTokenFailed == 0);
      const bool hooksHealthy = (m_diagWindowHookChecks > 0) && (m_diagWindowHookSwapchainOk == m_diagWindowHookChecks)
                                && (m_diagWindowHookAcquireOk == m_diagWindowHookChecks)
                                && (m_diagWindowHookPresentOk == m_diagWindowHookChecks) && (m_diagWindowHookRepairs == 0);
      const bool fgEnabledAndOk          = (m_dlssgOptions.mode != sl::DLSSGMode::eOff) && (m_fgState.statusMask == 0);
      const bool noInterpolationObserved = (presentedAvg <= 1.01);
      if(fgEnabledAndOk && lifecycleHealthy && hooksHealthy && noInterpolationObserved)
      {
        ++m_fgPassThroughWindows;
      }
      else
      {
        m_fgPassThroughWindows       = 0;
        m_loggedFgPassThroughWarning = false;
      }

      if(m_fgPassThroughWindows >= 3 && !m_loggedFgPassThroughWarning)
      {
        LOGW("DLSS-G warning: runtime remains in pass-through (presentedAvg=%.2f) despite healthy lifecycle+hooks. This commonly indicates external runtime policy gating (entitlement/profile) rather than API integration failure.\n",
             presentedAvg);
        m_loggedFgPassThroughWarning = true;
      }
    }

    m_diagWindowSetConstants         = 0;
    m_diagWindowSetTag               = 0;
    m_diagWindowRenderSubmitStart    = 0;
    m_diagWindowRenderSubmitEnd      = 0;
    m_diagWindowPresentStart         = 0;
    m_diagWindowPresentEnd           = 0;
    m_diagWindowTokenRequests        = 0;
    m_diagWindowTokenReused          = 0;
    m_diagWindowTokenNew             = 0;
    m_diagWindowTokenFailed          = 0;
    m_diagWindowPresentedRawTotal    = 0;
    m_diagWindowStateCalls           = 0;
    m_diagWindowHookChecks           = 0;
    m_diagWindowHookPresentOk        = 0;
    m_diagWindowHookAcquireOk        = 0;
    m_diagWindowHookSwapchainOk      = 0;
    m_diagWindowHookRepairs          = 0;
  }
}

void StreamlineIntegration::refreshSupportDiagnostics()
{
  m_supportDiagnostics.valid = m_initialized;
  if(!m_initialized || m_slGetFeatureRequirements == nullptr)
  {
    m_supportDiagnostics.requirementsValid = false;
    return;
  }

  sl::FeatureRequirements req{};
  const sl::Result        requirementsResult = m_slGetFeatureRequirements(sl::kFeatureDLSS_G, req);
  if(!m_loggedRequirementsOnce)
  {
    LOGD("DLSS-G slGetFeatureRequirements result: %d\n", static_cast<int32_t>(requirementsResult));
  }
  if(requirementsResult != sl::Result::eOk)
  {
    m_supportDiagnostics.requirementsValid = false;
    return;
  }

  m_supportDiagnostics.requirementsValid   = true;
  m_supportDiagnostics.requirementFlags    = static_cast<uint32_t>(req.flags);
  m_supportDiagnostics.osDetectedMajor     = req.osVersionDetected.major;
  m_supportDiagnostics.osDetectedMinor     = req.osVersionDetected.minor;
  m_supportDiagnostics.osDetectedBuild     = req.osVersionDetected.build;
  m_supportDiagnostics.osRequiredMajor     = req.osVersionRequired.major;
  m_supportDiagnostics.osRequiredMinor     = req.osVersionRequired.minor;
  m_supportDiagnostics.osRequiredBuild     = req.osVersionRequired.build;
  m_supportDiagnostics.driverDetectedMajor = req.driverVersionDetected.major;
  m_supportDiagnostics.driverDetectedMinor = req.driverVersionDetected.minor;
  m_supportDiagnostics.driverDetectedBuild = req.driverVersionDetected.build;
  m_supportDiagnostics.driverRequiredMajor = req.driverVersionRequired.major;
  m_supportDiagnostics.driverRequiredMinor = req.driverVersionRequired.minor;
  m_supportDiagnostics.driverRequiredBuild = req.driverVersionRequired.build;

  if(!m_loggedRequirementsOnce)
  {
    LOGD("DLSS-G Vulkan requirements: graphicsQueues=%u computeQueues=%u opticalFlowQueues=%u\n",
         req.vkNumGraphicsQueuesRequired, req.vkNumComputeQueuesRequired, req.vkNumOpticalFlowQueuesRequired);

    LOGD("DLSS-G required Vulkan instance extensions (%u):\n", req.vkNumInstanceExtensions);
    for(uint32_t i = 0; i < req.vkNumInstanceExtensions; ++i)
    {
      LOGD("  [%u] %s\n", i, req.vkInstanceExtensions[i] ? req.vkInstanceExtensions[i] : "<null>");
    }

    LOGD("DLSS-G required Vulkan device extensions (%u):\n", req.vkNumDeviceExtensions);
    for(uint32_t i = 0; i < req.vkNumDeviceExtensions; ++i)
    {
      LOGD("  [%u] %s\n", i, req.vkDeviceExtensions[i] ? req.vkDeviceExtensions[i] : "<null>");
    }

    LOGD("DLSS-G required Vulkan 1.2 features (%u):\n", req.vkNumFeatures12);
    for(uint32_t i = 0; i < req.vkNumFeatures12; ++i)
    {
      LOGD("  [1.2:%u] %s\n", i, req.vkFeatures12[i] ? req.vkFeatures12[i] : "<null>");
    }

    LOGD("DLSS-G required Vulkan 1.3 features (%u):\n", req.vkNumFeatures13);
    for(uint32_t i = 0; i < req.vkNumFeatures13; ++i)
    {
      LOGD("  [1.3:%u] %s\n", i, req.vkFeatures13[i] ? req.vkFeatures13[i] : "<null>");
    }
    m_loggedRequirementsOnce = true;
  }
}

void StreamlineIntegration::setPclMarker(sl::PCLMarker marker, uint32_t frameIndex)
{
  if(!m_initialized || !m_reflexAvailable || m_slPCLSetMarker == nullptr)
  {
    return;
  }

  sl::FrameToken* token = getOrCreateFrameToken(frameIndex);
  if(token == nullptr)
  {
    return;
  }
  (void)m_slPCLSetMarker(marker, *token);
  switch(marker)
  {
    case sl::PCLMarker::eRenderSubmitStart:
      ++m_diagWindowRenderSubmitStart;
      break;
    case sl::PCLMarker::eRenderSubmitEnd:
      ++m_diagWindowRenderSubmitEnd;
      break;
    case sl::PCLMarker::ePresentStart:
      ++m_diagWindowPresentStart;
      break;
    case sl::PCLMarker::ePresentEnd:
      ++m_diagWindowPresentEnd;
      break;
    default:
      break;
  }
}

void StreamlineIntegration::markReflexRenderSubmitStart(uint32_t frameIndex)
{
  setPclMarker(sl::PCLMarker::eRenderSubmitStart, frameIndex);
}

void StreamlineIntegration::markReflexRenderSubmitEnd(uint32_t frameIndex)
{
  setPclMarker(sl::PCLMarker::eRenderSubmitEnd, frameIndex);
}

void StreamlineIntegration::markReflexPresentStart(uint32_t frameIndex)
{
  setPclMarker(sl::PCLMarker::ePresentStart, frameIndex);
}

void StreamlineIntegration::markReflexPresentEnd(uint32_t frameIndex)
{
  setPclMarker(sl::PCLMarker::ePresentEnd, frameIndex);
}

void StreamlineIntegration::captureFrameGenerationInputsFence()
{
  m_fgInputsFence = VK_NULL_HANDLE;
  if(!m_initialized || !m_fgEnabled || m_slDLSSGGetState == nullptr
     || m_dlssgOptions.queueParallelismMode != sl::DLSSGQueueParallelismMode::eBlockNoClientQueues)
  {
    return;
  }
  sl::DLSSGState state{};
  if(m_slDLSSGGetState(m_viewport, state, nullptr) != sl::Result::eOk || state.inputsProcessingCompletionFence == nullptr)
  {
    return;
  }
  m_fgInputsFence      = static_cast<VkSemaphore>(state.inputsProcessingCompletionFence);
  m_fgInputsFenceValue = state.lastPresentInputsProcessingCompletionFenceValue;
}

void StreamlineIntegration::waitForFrameGenerationInputs()
{
  if(m_fgInputsFence == VK_NULL_HANDLE || m_device == VK_NULL_HANDLE)
  {
    return;
  }
  VkSemaphoreWaitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  waitInfo.semaphoreCount = 1;
  waitInfo.pSemaphores    = &m_fgInputsFence;
  waitInfo.pValues        = &m_fgInputsFenceValue;
  // Bounded, so a fence Streamline stops signaling (FG switched off mid-frame)
  // costs one second instead of a hang.
  const VkResult result = vkWaitSemaphores(m_device, &waitInfo, 1000000000ull);
  if(result != VK_SUCCESS && !m_fgInputsWaitFailing)
  {
    LOGW("DLSS-G: waiting for the frame-generation inputs fence returned %d\n", int32_t(result));
  }
  m_fgInputsWaitFailing = (result != VK_SUCCESS);
  m_fgInputsFence       = VK_NULL_HANDLE;
}

void StreamlineIntegration::setConstants(const ConstantsInfo& info, uint32_t frameIndex)
{
  if(!m_initialized)
  {
    return;
  }

  sl::FrameToken* token = getOrCreateFrameToken(frameIndex);
  if(token == nullptr)
  {
    return;
  }

  const glm::mat4 clipToPrevClip = info.prevProj * info.prevView * glm::inverse(info.view) * glm::inverse(info.proj);

  sl::Constants constants{};
  constants.cameraViewToClip = toSlMatrix(info.proj);
  constants.clipToCameraView = toSlMatrix(glm::inverse(info.proj));
  constants.clipToLensClip   = toSlMatrix(glm::mat4(1.0f));
  constants.clipToPrevClip   = toSlMatrix(clipToPrevClip);
  constants.prevClipToClip   = toSlMatrix(glm::inverse(clipToPrevClip));
  // Same sign as the NGX path (upscale_dlss.cpp): Streamline forwards
  // jitterOffset to NGX unchanged.
  constants.jitterOffset = sl::float2(-info.jitter.x, -info.jitter.y);
  // mvecScale converts the stored MV value into the form Streamline / NGX
  // expect internally. The clearest reference is the sl.dlss plugin
  // (dlssEntry.cpp), which forwards
  //     NVSDK_NGX_Parameter_MV_Scale_X = mvecScale.x * renderWidth
  //     NVSDK_NGX_Parameter_MV_Scale_Y = mvecScale.y * renderHeight
  // to NGX, which expects the scale to turn the stored value into a
  // pixel-space backward MV at render resolution -- exactly what the RT
  // shader writes:
  //     stored = (prevNDC - curNDC) * launchSize * 0.5   // backward, pixels
  // Hence mvecScale * renderWidth == 1, i.e. mvecScale = 1 / size.
  // Do NOT negate: the shader and NGX share the backward-pixel convention, and
  // flipping the sign makes objects visibly move in the wrong direction. SL's
  // synthesis kernel `mvec.hlsl` uses a different convention (UV-space forward
  // MV with explicit negation), but it only runs when
  // cameraMotionIncluded=false, which is not the case here.
  if(info.motionVectorsWidth > 0u && info.motionVectorsHeight > 0u)
  {
    constants.mvecScale =
        sl::float2(1.0f / static_cast<float>(info.motionVectorsWidth), 1.0f / static_cast<float>(info.motionVectorsHeight));
  }
  else
  {
    constants.mvecScale = sl::float2(1.0f, 1.0f);
  }
  constants.cameraNear            = info.nearPlane;
  constants.cameraFar             = info.farPlane;
  constants.cameraFOV             = info.fovYRadians;
  constants.cameraAspectRatio     = info.aspectRatio;
  constants.depthInverted         = toSlBool(info.depthInverted);
  constants.cameraMotionIncluded  = toSlBool(info.motionVectorsIncludeCamera);
  constants.motionVectors3D       = sl::Boolean::eFalse;
  constants.motionVectorsJittered = toSlBool(info.motionVectorsJittered);
  constants.reset                 = toSlBool(info.reset);

  // World-space camera basis, required by sl::Constants (DLSS-G reprojects with
  // it). glm is column-major, so the rotation columns of the inverse view are
  // the camera axes in world space; view looks down -Z, hence forward = -col2.
  // The same viewInv yields cameraPos below.
  const glm::mat4 viewInv  = glm::inverse(info.view);
  const glm::vec3 camRight = glm::normalize(glm::vec3(viewInv[0]));
  const glm::vec3 camUp    = glm::normalize(glm::vec3(viewInv[1]));
  const glm::vec3 camFwd   = glm::normalize(-glm::vec3(viewInv[2]));
  constants.cameraRight    = sl::float3(camRight.x, camRight.y, camRight.z);
  constants.cameraUp       = sl::float3(camUp.x, camUp.y, camUp.z);
  constants.cameraFwd      = sl::float3(camFwd.x, camFwd.y, camFwd.z);
  // Centered pinhole: jitter is delivered separately via jitterOffset.
  constants.cameraPinholeOffset = sl::float2(0.0f, 0.0f);

  const glm::vec3 camPos = glm::vec3(viewInv[3]);
  constants.cameraPos    = sl::float3(camPos.x, camPos.y, camPos.z);

  const sl::Result constantsRes = m_slSetConstants(constants, *token, m_viewport);
  ++m_diagWindowSetConstants;
  if(constantsRes != sl::Result::eOk && !m_setConstantsFailing)
  {
    LOGW("DLSS Frame Generation setConstants failed: %d\n", static_cast<int32_t>(constantsRes));
  }
  m_setConstantsFailing = constantsRes != sl::Result::eOk;
}

void StreamlineIntegration::evaluateFrameGeneration(const EvaluateInfo& info)
{
  if(!m_initialized || !m_fgSupported || !m_fgEnabled || info.cmd == VK_NULL_HANDLE)
  {
    return;
  }

  ensureProxyHooksBound();

  sl::FrameToken* token = getOrCreateFrameToken(info.frameIndex);
  if(token == nullptr)
  {
    return;
  }

  auto clearFgTags = [&]() {
    const sl::Extent               backbufferExtent{0u, 0u, info.backbufferExtent.width, info.backbufferExtent.height};
    std::array<sl::ResourceTag, 4> nullTags{
        sl::ResourceTag(nullptr, sl::kBufferTypeBackbuffer, sl::ResourceLifecycle::eValidUntilPresent, &backbufferExtent),
        sl::ResourceTag(nullptr, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent),
        sl::ResourceTag(nullptr, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent),
        sl::ResourceTag(nullptr, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent),
    };
    const sl::Result clearRes =
        m_slSetTagForFrame(*token, m_viewport, nullTags.data(), static_cast<uint32_t>(nullTags.size()), info.cmd);
    ++m_diagWindowSetTag;
    if(clearRes != sl::Result::eOk && !m_clearTagsFailing)
    {
      LOGW("DLSS Frame Generation clear tags failed: %d\n", static_cast<int32_t>(clearRes));
    }
    m_clearTagsFailing = clearRes != sl::Result::eOk;
  };

  const bool hasHudless    = (info.hudlessColorImage != VK_NULL_HANDLE && info.hudlessColorView != VK_NULL_HANDLE);
  const bool hasDepth      = (info.depthImage != VK_NULL_HANDLE && info.depthView != VK_NULL_HANDLE);
  const bool hasMotion     = (info.motionVectorsImage != VK_NULL_HANDLE && info.motionVectorsView != VK_NULL_HANDLE);
  const bool hasBackbuffer = (info.backbufferImage != VK_NULL_HANDLE && info.backbufferView != VK_NULL_HANDLE);

  if(!hasHudless || !hasDepth || !hasMotion || !hasBackbuffer)
  {
    clearFgTags();
    return;
  }

  sl::Resource hudlessColor = makeVkResource(info.hudlessColorImage, info.hudlessColorView, info.hudlessColorFormat,
                                             info.hudlessColorExtent, info.hudlessColorLayout);

  const uint32_t newColorWidth        = info.backbufferExtent.width;
  const uint32_t newColorHeight       = info.backbufferExtent.height;
  const uint32_t newColorBufferFormat = static_cast<uint32_t>(info.backbufferFormat);
  // 0 = let Streamline infer from the hooked swapchain. Setting an explicit
  // count here would override the swapchain's image count and risk a
  // mismatch with the present hooks.
  const uint32_t newNumBackBuffers    = 0;
  const uint32_t newMvecDepthWidth    = info.motionVectorsExtent.width;
  const uint32_t newMvecDepthHeight   = info.motionVectorsExtent.height;
  const uint32_t newMvecBufferFormat  = static_cast<uint32_t>(info.motionVectorsFormat);
  const uint32_t newDepthBufferFormat = static_cast<uint32_t>(info.depthFormat);
  const uint32_t newHudlessFormat     = static_cast<uint32_t>(info.hudlessColorFormat);

  const bool optionsChanged =
      (m_dlssgOptions.colorWidth != newColorWidth) || (m_dlssgOptions.colorHeight != newColorHeight)
      || (m_dlssgOptions.colorBufferFormat != newColorBufferFormat) || (m_dlssgOptions.numBackBuffers != newNumBackBuffers)
      || (m_dlssgOptions.mvecDepthWidth != newMvecDepthWidth) || (m_dlssgOptions.mvecDepthHeight != newMvecDepthHeight)
      || (m_dlssgOptions.mvecBufferFormat != newMvecBufferFormat) || (m_dlssgOptions.depthBufferFormat != newDepthBufferFormat)
      || (m_dlssgOptions.hudLessBufferFormat != newHudlessFormat) || (m_dlssgOptions.uiBufferFormat != 0u);

  m_dlssgOptions.colorWidth          = newColorWidth;
  m_dlssgOptions.colorHeight         = newColorHeight;
  m_dlssgOptions.colorBufferFormat   = newColorBufferFormat;
  m_dlssgOptions.numBackBuffers      = newNumBackBuffers;
  m_dlssgOptions.mvecDepthWidth      = newMvecDepthWidth;
  m_dlssgOptions.mvecDepthHeight     = newMvecDepthHeight;
  m_dlssgOptions.mvecBufferFormat    = newMvecBufferFormat;
  m_dlssgOptions.depthBufferFormat   = newDepthBufferFormat;
  m_dlssgOptions.hudLessBufferFormat = newHudlessFormat;
  // We deliberately don't use kBufferTypeUIColorAndAlpha (see the tag block
  // below). Force uiBufferFormat=0 so SL doesn't reserve a UI plane and
  // start expecting one to arrive every frame.
  m_dlssgOptions.uiBufferFormat = 0u;
  if(optionsChanged)
  {
    applyDlssgOptions();
  }

  // 4-slot tag set: HUDLessColor + Backbuffer (with optional scene-rect
  // subrect) + Depth + MotionVectors. Final-Color-Subrect path: the
  // scene-viewport rect goes through the backbuffer's sl::Extent; SL runs FG
  // inside the rect and copies pixels outside it verbatim onto each generated
  // frame. HUD-less must be spatially aligned with the backbuffer in subrect
  // mode, which is why the renderer blits into fgHudlessBuffer at the
  // on-screen rect rather than stretching to fullscreen. The
  // kBufferTypeUIColorAndAlpha overlay path is not used: the subrect is
  // sufficient because the panels live entirely outside the FG rect.
  std::array<sl::ResourceTag, 4> tags{};
  uint32_t                       tagCount = 0;
  tags[tagCount++] = sl::ResourceTag(&hudlessColor, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent);

  sl::Resource backbuffer = makeVkResource(info.backbufferImage, info.backbufferView, info.backbufferFormat,
                                           info.backbufferExtent, info.backbufferLayout);
  // sl::Extent field order is { top, left, width, height } — NOT
  // { left, top, width, height } despite the doc example "{128, 128, 512,
  // 512}" looking like (x, y, w, h). A zero sceneRect falls back to a
  // full-backbuffer extent; ForestElement never sends one (such a frame has
  // no HUD-less input and gets null tags), so the fallback is defensive.
  const bool     nonNegativeOffset = (info.sceneRect.offset.x >= 0 && info.sceneRect.offset.y >= 0);
  const uint32_t rectLeft          = nonNegativeOffset ? static_cast<uint32_t>(info.sceneRect.offset.x) : 0u;
  const uint32_t rectTop           = nonNegativeOffset ? static_cast<uint32_t>(info.sceneRect.offset.y) : 0u;
  const bool     useSubrect = (info.sceneRect.extent.width > 0 && info.sceneRect.extent.height > 0 && nonNegativeOffset
                               && rectLeft < info.backbufferExtent.width && rectTop < info.backbufferExtent.height
                               && info.sceneRect.extent.width <= (info.backbufferExtent.width - rectLeft)
                               && info.sceneRect.extent.height <= (info.backbufferExtent.height - rectTop));
  const sl::Extent backbufferExtent =
      useSubrect ? sl::Extent{rectTop, rectLeft, info.sceneRect.extent.width, info.sceneRect.extent.height} :
                   sl::Extent{0u, 0u, info.backbufferExtent.width, info.backbufferExtent.height};
  tags[tagCount++] =
      sl::ResourceTag(&backbuffer, sl::kBufferTypeBackbuffer, sl::ResourceLifecycle::eValidUntilPresent, &backbufferExtent);

  sl::Resource depth = makeVkResource(info.depthImage, info.depthView, info.depthFormat, info.depthExtent, info.depthLayout);
  tags[tagCount++] = sl::ResourceTag(&depth, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent);

  sl::Resource motion = makeVkResource(info.motionVectorsImage, info.motionVectorsView, info.motionVectorsFormat,
                                       info.motionVectorsExtent, info.motionVectorsLayout);
  tags[tagCount++] = sl::ResourceTag(&motion, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent);

  const sl::Result tagRes = m_slSetTagForFrame(*token, m_viewport, tags.data(), tagCount, info.cmd);
  ++m_diagWindowSetTag;
  if(tagRes != sl::Result::eOk && !m_setTagFailing)
  {
    LOGW("DLSS Frame Generation setTagForFrame failed: %d\n", static_cast<int32_t>(tagRes));
  }
  m_setTagFailing = tagRes != sl::Result::eOk;

  // No explicit slEvaluate call: DLSS-G runs on SL's intercepted Present /
  // Acquire path. All the app needs to do is provide options + per-frame
  // constants (setConstants) + per-frame tags (above) and SL does the rest
  // when the swapchain hooks fire.
}

void StreamlineIntegration::applyDlssgOptions()
{
  if(!m_initialized || !m_fgSupported)
  {
    return;
  }
  if(m_slDLSSGSetOptions != nullptr)
  {
    const sl::Result r = m_slDLSSGSetOptions(m_viewport, m_dlssgOptions);
    if(r != sl::Result::eOk)
    {
      LOGW("DLSS-G setOptions failed: %d (%s) mode=%u numFrames=%u color=%ux%u mvec=%ux%u backBuffers=%u\n",
           static_cast<int32_t>(r), slResultToString(r), static_cast<uint32_t>(m_dlssgOptions.mode),
           m_dlssgOptions.numFramesToGenerate, m_dlssgOptions.colorWidth, m_dlssgOptions.colorHeight,
           m_dlssgOptions.mvecDepthWidth, m_dlssgOptions.mvecDepthHeight, m_dlssgOptions.numBackBuffers);
    }
  }
}

sl::FrameToken* StreamlineIntegration::getOrCreateFrameToken(uint32_t frameIndex)
{
  ++m_diagWindowTokenRequests;
  if(m_hasCachedFrameToken && m_cachedFrameTokenIndex == frameIndex)
  {
    ++m_diagWindowTokenReused;
    return m_cachedFrameToken;
  }

  sl::FrameToken*  tokenPtr     = nullptr;
  uint32_t         requestIndex = frameIndex;
  const sl::Result r            = m_slGetNewFrameToken(tokenPtr, &requestIndex);
  if(r != sl::Result::eOk || tokenPtr == nullptr)
  {
    ++m_diagWindowTokenFailed;
    return nullptr;
  }

  m_cachedFrameToken      = tokenPtr;
  m_cachedFrameTokenIndex = frameIndex;
  m_hasCachedFrameToken   = true;
  ++m_diagWindowTokenNew;
  return m_cachedFrameToken;
}

// Re-checks that our global vk* pointers still point at SL's interposer
// thunks (some loaders / layers can rewrite them after init). If anything
// has drifted we rebind it with a warning and bump the "repaired" counter,
// which shows up in the telemetry log and is a strong hint that another
// component is also hooking the same entry points.
void StreamlineIntegration::ensureProxyHooksBound()
{
#ifdef _WIN32
  if(m_vkGetDeviceProcAddrProxy == nullptr || m_proxyHookDevice == VK_NULL_HANDLE)
  {
    return;
  }

  auto loadDev  = [&](const char* name) { return m_vkGetDeviceProcAddrProxy(m_proxyHookDevice, name); };
  bool repaired = false;
  ++m_diagWindowHookChecks;

  auto* expectedSwapchain = reinterpret_cast<PFN_vkCreateSwapchainKHR>(loadDev("vkCreateSwapchainKHR"));
  auto* expectedAcquire   = reinterpret_cast<PFN_vkAcquireNextImageKHR>(loadDev("vkAcquireNextImageKHR"));
  auto* expectedPresent   = reinterpret_cast<PFN_vkQueuePresentKHR>(loadDev("vkQueuePresentKHR"));

  if(expectedSwapchain != nullptr && vkCreateSwapchainKHR == expectedSwapchain)
  {
    ++m_diagWindowHookSwapchainOk;
  }
  if(expectedAcquire != nullptr && vkAcquireNextImageKHR == expectedAcquire)
  {
    ++m_diagWindowHookAcquireOk;
  }
  if(expectedPresent != nullptr && vkQueuePresentKHR == expectedPresent)
  {
    ++m_diagWindowHookPresentOk;
  }

  if(auto p = expectedSwapchain)
  {
    if(vkCreateSwapchainKHR != p)
    {
      vkCreateSwapchainKHR = p;
      repaired             = true;
    }
  }
  if(auto p = expectedAcquire)
  {
    if(vkAcquireNextImageKHR != p)
    {
      vkAcquireNextImageKHR = p;
      repaired              = true;
    }
  }
  if(auto p = expectedPresent)
  {
    if(vkQueuePresentKHR != p)
    {
      vkQueuePresentKHR = p;
      repaired          = true;
    }
  }

  if(repaired)
  {
    ++m_diagWindowHookRepairs;
    LOGW("SL diagnostics: repaired Vulkan proxy hook bindings for swapchain/present path\n");
  }
#endif
}

#endif
