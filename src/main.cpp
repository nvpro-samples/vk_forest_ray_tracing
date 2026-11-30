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

// Application entry point. runApplication() calls seven steps in order, one
// helper each (see the "Step N" comments below):
//   1. parseCommandLineAndLoadConfig: CLI / JSON config (appconfig::Config).
//   2. prepareVulkanInitInfo: the Vulkan extension/feature set required by
//      the ray-tracing pipeline, NGX (DLSS-RR) and Streamline (DLSS-G).
//   3. initVulkanContext: nvvk::Context.
//   4. initApplicationStreamlineAndNgx: Streamline (before nvapp::Application,
//      so manual-hooked Vulkan proxies are installed before the swapchain is
//      created), then nvapp::Application, then NGX.
//   5. configureRendererFromConfig: CLI / JSON state into Renderer fields.
//   6. registerElementsAndRun: IAppElements (default menu, FG-aware title,
//      profiler, ForestElement) and the main loop; ForestElement initializes
//      the Renderer on its loader thread.
//   7. teardownApp: application.deinit() drives ForestElement::onDetach ->
//      Renderer::deinit (which releases DLSS-RR through the still-loaded SL
//      interposer), then ngxContext.deinit(), then vkContext.deinit(). NGX
//      features must be released while the SL interposer is loaded, and
//      sl.interposer.dll is never unloaded because later Vulkan calls still
//      route through its hooked thunks.
//
// main() is a thin shim over runApplication(). Shared mutable state is held
// in the local RunApp stack object, so lifetimes stay scoped to the run.

// Also defined on the command line by CMake; guard so the two agree
// instead of colliding (C4005).
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <vulkan/vulkan_core.h>
#include <GLFW/glfw3.h>
#include "nvgui/file_dialog.hpp"
#include <nvvk/validation_settings.hpp>
#include "nvapp/application.hpp"
#include "nvapp/elem_default_menu.hpp"
#include "nvapp/elem_logger.hpp"
#include "nvapp/elem_profiler.hpp"
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/parameter_parser.hpp"
#include "nvutils/parameter_registry.hpp"
#include "nvutils/timers.hpp"
#include "nvvk/check_error.hpp"
#include "nvvk/context.hpp"

#include "app_common.hpp"
#include "app_config.hpp"
#include "app_resources.hpp"
#include "bench_mode.hpp"
#include "fatal_error_log.hpp"
#include "camera_path.hpp"
#include "capture_recording.hpp"
#include "forest_generator.hpp"
#include "renderer.hpp"
#include "scene.hpp"
#include "forest_element.hpp"
#include "input_mouse_keyboard.hpp"
#include "nvutils/camera_manipulator.hpp"
#include "loading_screen.hpp"
#include "elem_fg_title.hpp"
#include "project_identity.hpp"
#include "terrain_generator.hpp"
#include "upscale_dlss.hpp"
#include "upscale_streamline.hpp"
#if defined(USE_NSIGHT_AFTERMATH)
#include "nvaftermath/aftermath.hpp"
#endif

extern std::shared_ptr<nvutils::CameraManipulator> g_cameraManip;
extern nvutils::ProfilerManager                    g_profilerManager;

namespace {

// Hide menus and their shortcuts during loading and when fullscreen hides the UI.
// Closing the window remains available to cancel loading.
class UiGatedDefaultMenu : public nvapp::ElementDefaultMenu
{
public:
  using HideUiFn = std::function<bool()>;
  explicit UiGatedDefaultMenu(HideUiFn hideUi)
      : m_hideUi(std::move(hideUi))
  {
  }
  void onAttach(nvapp::Application* app) override
  {
    m_window = app->getWindowHandle();
    nvapp::ElementDefaultMenu::onAttach(app);
  }
  void onUIMenu() override
  {
    if(m_hideUi && m_hideUi())
      return;
    // Where Q is a movement key (AZERTY's strafe left), Ctrl+Q would quit while
    // descending and strafing: the lock hides Q from the menu's shortcut this
    // frame; File > Exit stays.
    if(isMovementLetter(m_window, ImGuiKey_Q))
      ImGui::SetKeyOwner(ImGuiKey_Q, ImGui::GetID("##movementQ"), ImGuiInputFlags_LockThisFrame);
    nvapp::ElementDefaultMenu::onUIMenu();
  }

private:
  HideUiFn    m_hideUi;
  GLFWwindow* m_window = nullptr;
};

// Apply the same visibility gate to profiler menus and windows.
class UiGatedProfiler : public nvapp::ElementProfiler
{
public:
  using HideUiFn = std::function<bool()>;
  UiGatedProfiler(nvutils::ProfilerManager* profiler, std::shared_ptr<nvapp::ElementProfiler::ViewSettings> defaultViewSettings, HideUiFn hideUi)
      : nvapp::ElementProfiler(profiler, std::move(defaultViewSettings))
      , m_hideUi(std::move(hideUi))
  {
  }
  void onUIMenu() override
  {
    if(m_hideUi && m_hideUi())
      return;
    nvapp::ElementProfiler::onUIMenu();
  }
  void onUIRender() override
  {
    if(m_hideUi && m_hideUi())
      return;
    nvapp::ElementProfiler::onUIRender();
  }

private:
  HideUiFn m_hideUi;
};

// Queue worker logs for the UI thread and apply the shared menu/window visibility gate.
class UiGatedLogger : public nvapp::ElementLogger
{
public:
  using HideUiFn = std::function<bool()>;

  UiGatedLogger(bool show, HideUiFn hideUi)
      : nvapp::ElementLogger(show)
      , m_hideUi(std::move(hideUi))
  {
  }

  void enqueue(nvutils::Logger::LogLevel level, const std::string& message)
  {
    std::lock_guard<std::mutex> lock(m_pendingMutex);
    m_pending.push_back({level, message});
  }

  void onUIRender() override
  {
    // Update the ImGui log buffer only on the UI thread. Drain pending messages
    // even while hidden so the queue does not accumulate during loading.
    std::vector<PendingMessage> pending;
    {
      std::lock_guard<std::mutex> lock(m_pendingMutex);
      pending.swap(m_pending);
    }
    for(const PendingMessage& entry : pending)
    {
      addLog(uint32_t(entry.level), "%s", entry.text.c_str());
    }

    if(m_hideUi && m_hideUi())
      return;
    nvapp::ElementLogger::onUIRender();
  }

  void onUIMenu() override
  {
    if(m_hideUi && m_hideUi())
      return;
    nvapp::ElementLogger::onUIMenu();
  }

private:
  struct PendingMessage
  {
    nvutils::Logger::LogLevel level;
    std::string               text;
  };

  HideUiFn                    m_hideUi;
  std::mutex                  m_pendingMutex;
  std::vector<PendingMessage> m_pending;
};

std::thread::id s_mainThreadId;

// Set while Application::run() drives frames.
ForestElement* s_runningElement = nullptr;

// NVVK_CHECK callback, run after the error is logged. A worker-thread failure
// (the loader) exits with code 3. On the main thread the running video capture
// is finalized first (the element teardown never runs, and the frames encoded
// so far stay a playable file), then the process ends with _Exit(1): exit()
// would run static destructors (logger, loading screen, camera) while the
// loader thread may still use them.
void onVulkanCheckFailure(VkResult /*result*/)
{
  if(std::this_thread::get_id() != s_mainThreadId)
    fatalerrorlog::fatal("Vulkan call failed on a worker thread");
  if(s_runningElement != nullptr)
    s_runningElement->m_videoCaptureSystem.capture.stop();
  std::fflush(nullptr);
  std::_Exit(EXIT_FAILURE);
}

bool hasEnabledInstanceExtension(const nvvk::ContextInitInfo& initInfo, const char* requiredExt)
{
  for(const char* enabled : initInfo.instanceExtensions)
  {
    if(enabled != nullptr && std::strcmp(enabled, requiredExt) == 0)
    {
      return true;
    }
  }
  return false;
}

bool hasEnabledDeviceExtension(const nvvk::ContextInitInfo& initInfo, const char* requiredExt)
{
  for(const auto& enabled : initInfo.deviceExtensions)
  {
    if(enabled.extensionName != nullptr && std::strcmp(enabled.extensionName, requiredExt) == 0)
    {
      return true;
    }
  }
  return false;
}

std::optional<VkLayerProperties> findInstanceLayer(const char* layerName)
{
  static bool s_volkInitializedForLayerQuery = false;
  if(!s_volkInitializedForLayerQuery)
  {
    if(volkInitialize() != VK_SUCCESS)
      return std::nullopt;
    s_volkInitializedForLayerQuery = true;
  }

  uint32_t layerCount = 0;
  if(vkEnumerateInstanceLayerProperties(&layerCount, nullptr) != VK_SUCCESS || layerCount == 0)
    return std::nullopt;

  std::vector<VkLayerProperties> layers(layerCount);
  if(vkEnumerateInstanceLayerProperties(&layerCount, layers.data()) != VK_SUCCESS)
    return std::nullopt;

  for(const VkLayerProperties& layer : layers)
  {
    if(std::strcmp(layer.layerName, layerName) == 0)
      return layer;
  }
  return std::nullopt;
}

VkQueueFlags getOpticalFlowQueueFlag()
{
#ifdef VK_QUEUE_OPTICAL_FLOW_BIT_NV
  return static_cast<VkQueueFlags>(VK_QUEUE_OPTICAL_FLOW_BIT_NV);
#else
  // Vulkan NV optical flow queue bit value from extension spec.
  return static_cast<VkQueueFlags>(0x00000100u);
#endif
}

// String->bit dispatch for the (small) subset of Vulkan 1.2/1.3 feature
// flags that Streamline names in its requirements blob; a new SL release
// that names a new feature is a one-line addition here.
//
// Anything not enumerated below is reported as MISSING; that is a
// deliberate fail-loud default, so unrecognized SL requirements show up
// in the compat report instead of silently passing.
bool isVulkan12FeatureEnabled(const VkPhysicalDeviceVulkan12Features& f12, const std::string& featureName)
{
  if(featureName == "timelineSemaphore")
    return f12.timelineSemaphore == VK_TRUE;
  if(featureName == "descriptorIndexing")
    return f12.descriptorIndexing == VK_TRUE;
  if(featureName == "bufferDeviceAddress")
    return f12.bufferDeviceAddress == VK_TRUE;
  return false;
}

bool isVulkan13FeatureEnabled(const VkPhysicalDeviceVulkan13Features& f13, const std::string& featureName)
{
  if(featureName == "synchronization2")
    return f13.synchronization2 == VK_TRUE;
  return false;
}

void logStreamlineVulkanCompatibilityReport(const nvvk::Context&                             vkContext,
                                            const nvvk::ContextInitInfo&                     vkSetup,
                                            const StreamlineIntegration::VulkanRequirements& req)
{
  if(!req.valid)
  {
    LOGW("SL Vulkan compatibility report: requirements unavailable.\n");
    return;
  }

  LOGW("SL Vulkan compatibility report begin\n");

  uint32_t missingInstanceExt = 0;
  for(const std::string& ext : req.instanceExtensions)
  {
    const bool present = hasEnabledInstanceExtension(vkSetup, ext.c_str());
    LOGW("SL requirement instance extension: %-48s : %s\n", ext.c_str(), present ? "ENABLED" : "MISSING");
    missingInstanceExt += present ? 0u : 1u;
  }

  uint32_t missingDeviceExt = 0;
  for(const std::string& ext : req.deviceExtensions)
  {
    const bool present = hasEnabledDeviceExtension(vkSetup, ext.c_str());
    LOGW("SL requirement device extension  : %-48s : %s\n", ext.c_str(), present ? "ENABLED" : "MISSING");
    missingDeviceExt += present ? 0u : 1u;
  }

  const VkPhysicalDeviceVulkan12Features& f12 = vkContext.getPhysicalDeviceFeatures12();
  const VkPhysicalDeviceVulkan13Features& f13 = vkContext.getPhysicalDeviceFeatures13();

  uint32_t missingFeatures12 = 0;
  for(const std::string& feature : req.features12)
  {
    const bool present = isVulkan12FeatureEnabled(f12, feature);
    LOGW("SL requirement Vulkan 1.2 feature: %-39s : %s\n", feature.c_str(), present ? "ENABLED" : "MISSING");
    missingFeatures12 += present ? 0u : 1u;
  }

  uint32_t missingFeatures13 = 0;
  for(const std::string& feature : req.features13)
  {
    const bool present = isVulkan13FeatureEnabled(f13, feature);
    LOGW("SL requirement Vulkan 1.3 feature: %-39s : %s\n", feature.c_str(), present ? "ENABLED" : "MISSING");
    missingFeatures13 += present ? 0u : 1u;
  }

  uint32_t queueFamilyCount = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(vkContext.getPhysicalDevice(), &queueFamilyCount, nullptr);
  std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
  if(queueFamilyCount > 0)
  {
    vkGetPhysicalDeviceQueueFamilyProperties(vkContext.getPhysicalDevice(), &queueFamilyCount, queueFamilies.data());
  }

  uint32_t           enabledGraphicsQueues = 0;
  uint32_t           enabledComputeQueues  = 0;
  uint32_t           enabledOpticalQueues  = 0;
  const VkQueueFlags opticalFlowQueueFlag  = getOpticalFlowQueueFlag();
  for(const auto& q : vkContext.getQueueInfos())
  {
    if(q.familyIndex >= queueFamilies.size())
      continue;
    const VkQueueFlags flags = queueFamilies[q.familyIndex].queueFlags;
    if((flags & VK_QUEUE_GRAPHICS_BIT) != 0)
      ++enabledGraphicsQueues;
    if((flags & VK_QUEUE_COMPUTE_BIT) != 0)
      ++enabledComputeQueues;
    if((flags & opticalFlowQueueFlag) != 0)
      ++enabledOpticalQueues;
  }

  const bool graphicsQueueOk = enabledGraphicsQueues >= req.vkNumGraphicsQueuesRequired;
  const bool computeQueueOk  = enabledComputeQueues >= req.vkNumComputeQueuesRequired;
  const bool opticalQueueOk  = enabledOpticalQueues >= req.vkNumOpticalFlowQueuesRequired;
  LOGW("SL requirement queues: graphics required=%u enabled=%u : %s\n", req.vkNumGraphicsQueuesRequired,
       enabledGraphicsQueues, graphicsQueueOk ? "OK" : "MISSING");
  LOGW("SL requirement queues: compute  required=%u enabled=%u : %s\n", req.vkNumComputeQueuesRequired,
       enabledComputeQueues, computeQueueOk ? "OK" : "MISSING");
  LOGW("SL requirement queues: optical  required=%u enabled=%u : %s\n", req.vkNumOpticalFlowQueuesRequired,
       enabledOpticalQueues, opticalQueueOk ? "OK" : "MISSING");

  LOGW("SL Vulkan compatibility summary: missing instance extensions=%u, missing device extensions=%u, missing features12=%u, missing features13=%u\n",
       missingInstanceExt, missingDeviceExt, missingFeatures12, missingFeatures13);
  LOGW("SL Vulkan compatibility report end\n");
}

// The forest configuration that ships with the executable: the first
// .nvforest found in <exe dir>/assets, which is the layout package.py
// produces.  Loaded when the command line names none, so an installed build
// starts straight into its own scene instead of asking; absent, the caller
// falls back to the file dialog.
//
// "First" is by sorted filename rather than directory order, so a package
// that happens to hold several configs picks the same one on every machine
// instead of whatever the filesystem enumerates first.
std::optional<std::filesystem::path> findBundledForestConfigPath()
{
  std::error_code             ec;
  const std::filesystem::path exeDir = nvutils::getExecutablePath().parent_path();
  if(exeDir.empty())
    return std::nullopt;

  const std::filesystem::path assetsDir = exeDir / "assets";
  if(!std::filesystem::is_directory(assetsDir, ec))
    return std::nullopt;

  std::optional<std::filesystem::path> best;
  for(const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(assetsDir, ec))
  {
    if(!entry.is_regular_file(ec) || !appconfig::hasForestConfigExtension(entry.path()))
      continue;
    if(!best.has_value() || entry.path().filename() < best->filename())
      best = entry.path();
  }

  if(!best.has_value())
    return std::nullopt;

  LOGI("Using the forest configuration bundled with the executable: %s\n", nvutils::utf8FromPath(*best).c_str());
  return best;
}

// Open the config dialog after the first splash frame, with the application as owner.
std::optional<std::filesystem::path> promptForForestConfig(GLFWwindow* owner)
{
  // Exclude user browsing time without discarding device and Streamline startup time.
  const std::chrono::steady_clock::time_point dialogOpened = std::chrono::steady_clock::now();
  const std::filesystem::path                 selected =
      nvgui::windowOpenFileDialog(owner, "Choose a forest configuration", appconfig::kForestConfigOpenFilter);
  LoadingScreen::excludeFromStartup(std::chrono::duration<double>(std::chrono::steady_clock::now() - dialogOpened).count());

  if(selected.empty())
    return std::nullopt;
  return selected;
}

std::string uppercaseAscii(std::string s)
{
  for(char& c : s)
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

// Accepts a preset name or its NGX enum value; nullopt for anything
// app_common::isSupportedRrPreset rejects.
std::optional<NVSDK_NGX_RayReconstruction_Hint_Render_Preset> parseRrPresetArgument(const std::string& value)
{
  if(value.empty())
    return std::nullopt;

  std::optional<NVSDK_NGX_RayReconstruction_Hint_Render_Preset> preset;
  const std::string                                             upper = uppercaseAscii(value);
  if(upper == "DEFAULT")
    preset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default;
  else if(upper.size() == 1 && upper[0] >= 'A' && upper[0] <= 'O')
    preset = static_cast<NVSDK_NGX_RayReconstruction_Hint_Render_Preset>(1 + (upper[0] - 'A'));
  else
  {
    try
    {
      size_t parsedChars = 0;
      int    rawValue    = std::stoi(value, &parsedChars, 0);
      if(parsedChars == value.size() && rawValue >= 0)
        preset = static_cast<NVSDK_NGX_RayReconstruction_Hint_Render_Preset>(rawValue);
    }
    catch(...)
    {
    }
  }

  if(preset.has_value() && !app_common::isSupportedRrPreset(*preset))
    return std::nullopt;
  return preset;
}

// Vulkan device-feature pNext structs.  Held as members on RunApp so
// they outlive the prepareVulkanInitInfo() step: vkSetup.deviceExtensions
// stores raw pointers into these (one per chained feature), and the
// pointers must remain valid through vkContext.init() in step 3.  Same
// lifetime requirement applies to ValidationSettings (its
// buildPNextChain return value points into its own storage and ends up
// in vkSetup.instanceCreateInfoExt).
struct VulkanFeatureSet
{
  // clang-format off
  VkPhysicalDeviceAccelerationStructureFeaturesKHR        accel{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR     computeDerivatives{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
  VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR    barycentric{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
  VkPhysicalDeviceNestedCommandBufferFeaturesEXT          nestedCmd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT};
  VkPhysicalDeviceRayQueryFeaturesKHR                     rayquery{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDeviceRayTracingPipelineFeaturesKHR           rtPipeline{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
  VkPhysicalDeviceShaderObjectFeaturesEXT                 shaderObject{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT};
  VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV   reorder{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV};
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT            atomic{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  VkPhysicalDeviceShaderClockFeaturesKHR                  clock{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
  VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV ptlas{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_FEATURES_NV};
  VkPhysicalDeviceOpacityMicromapFeaturesEXT              ommOpacity{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
  VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR      positionFetch{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR};
  VkPhysicalDeviceClusterAccelerationStructureFeaturesNV  clusters{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV};
  VkPhysicalDeviceRayTracingValidationFeaturesNV          rtValidation{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_VALIDATION_FEATURES_NV};
  VkPhysicalDeviceInternallySynchronizedQueuesFeaturesKHR internallySynchronizedQueues{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INTERNALLY_SYNCHRONIZED_QUEUES_FEATURES_KHR};
  // VK_EXT_descriptor_heap + VK_KHR_shader_untyped_pointers underpin the
  // bindless image/sampler path used by compute and RT pipelines; nvvk::Context
  // fills both through its default `enableAllFeatures = true` flow.
  VkPhysicalDeviceDescriptorHeapFeaturesEXT               descriptorHeap{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
  VkPhysicalDeviceShaderUntypedPointersFeaturesKHR        untypedPointers{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR};
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR execProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
  // clang-format on
};

// Stack-resident state shared between the runApplication() phase helpers.
// Lifetimes are scoped to a single application run; nothing here is
// global. teardownApp releases the members explicitly in the required order.
struct RunApp
{
  // ---- Vulkan / app skeleton ----
  nvvk::Context                vkContext;
  nvvk::ContextInitInfo        vkSetup;
  nvapp::ApplicationCreateInfo appInfo;
  nvapp::Application           application;
  // Owned by RunApp because vkSetup.deviceExtensions / .instanceCreateInfoExt
  // store pointers into these structs.  See the comment on VulkanFeatureSet.
  VulkanFeatureSet         features;
  nvvk::ValidationSettings validation;
  // Owned by RunApp for the same reason: NGX returns instance extensions as
  // VkExtensionProperties (each holding a `char[VK_MAX_EXTENSION_NAME_SIZE]`),
  // and prepareVulkanInitInfo() pushes pointers into those inline arrays into
  // vkSetup.instanceExtensions.  If this vector were local to that function,
  // the pointers would dangle by the time vkContext.init() runs, producing a
  // spurious VK_ERROR_EXTENSION_NOT_PRESENT at vkCreateInstance.
  std::vector<VkExtensionProperties> ngxInstanceExtensions;

  // ---- Configuration ----
  nvutils::ParameterRegistry         parameterRegistry;
  std::filesystem::path              forestConfigPath;
  std::shared_ptr<appconfig::Config> appConfig            = std::make_shared<appconfig::Config>();
  bool                               raytracingValidation = false;
  // VK_LAYER_KHRONOS_validation. Debug builds opt in, everything else opts
  // out: the layer shadows every Vulkan object and every queue submission,
  // which is the wrong trade for a Release run and outright expensive for a
  // long soak. --validation 0/1 overrides either way.
#ifdef NDEBUG
  bool vulkanValidation = false;
#else
  bool vulkanValidation = true;
#endif
  int32_t forcedResolution  = -1;
  int32_t dumpPngFrequency  = 0;
  int32_t dumpPngStartFrame = 0;
  int32_t dumpPngEndFrame   = std::numeric_limits<int32_t>::max();
  // Set only by --nocamerabounds. Stays false when the switch is absent, which
  // is what lets the override be applied after the JSON config without
  // clobbering a `player.restrictToTerrainBounds` the config asked for.
  bool                  disableCameraTerrainBounds = false;
  std::filesystem::path videoCapturePath;
  std::string           rrPresetArg;
  bool                  playbackMode = false;
  // --bench spec and its optional output override; `bench` is the parsed spec.
  std::filesystem::path      benchSpecPath;
  std::filesystem::path      benchOutputPath;
  std::shared_ptr<BenchMode> bench;
  // Validated forms of --rrpreset / --forcedresolution, checked with the
  // other switches before the device exists, so a bad value has nothing to
  // tear down; configureRendererFromConfig applies them.
  std::optional<NVSDK_NGX_RayReconstruction_Hint_Render_Preset> rrPreset;
  std::optional<VkExtent2D>                                     forcedFinalResolution;
  bool helpRequested = false;  // --help / -h: print the switches and exit with 0

  // Set when the run was launched with no arguments, so the config is picked
  // from a dialog raised on the first painted frame instead of before any
  // window exists.
  bool deferredConfigDialog = false;
  bool parametersRegistered = false;

  // ---- Streamline ----
  StreamlineIntegration::VulkanRequirements slRequirements{};
  uint32_t                                  slGraphicsQueueSlot = 0;
  uint32_t                                  slComputeQueueSlot  = 0;
  bool                                      slApplyVkReq        = false;
  bool                                      streamlineEnabled   = false;

  // ---- NGX / DLSS ----
  NgxContext ngxContext;
  bool       dlssSupported  = true;
  bool       ngxInitialized = false;  // gates ngxContext.deinit() independently of dlssSupported

  // ---- Application elements registered with `application` ----
  std::shared_ptr<ForestElement> appElement;
  std::shared_ptr<UiGatedLogger> loggerElement;
};

// Step 1: parse CLI, load the selected or bundled config, then reapply CLI overrides.
// configPathCandidate is supplied by the deferred chooser; startup passes nullopt.
// With no arguments or bundled config, selection waits for the first painted frame.
// The deferred chooser cannot change HDR or Streamline/NGX identity after initialization.
int32_t parseCommandLineAndLoadConfig(int32_t argc, char** argv, RunApp& app, const std::optional<std::filesystem::path>& configPathCandidate)
{
  // Help is available even when the selected or bundled configuration is invalid.
  for(int32_t i = 1; i < argc; ++i)
  {
    if(argv[i] != nullptr && (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0))
    {
      app.helpRequested = true;
      break;
    }
  }

  appconfig::ConfigValues&    configValuesMutable = app.appConfig->valuesMutable();
  appconfig::Paths&           configPaths         = configValuesMutable.paths;
  appconfig::TerrainSettings& terrainSettings     = configValuesMutable.terrain;
  appconfig::ScatterSettings& scatterSettings     = configValuesMutable.scatter;
  app.appInfo.vSync                               = configValuesMutable.vSync;

  // Register once: loading resets Config values in place, preserving destination addresses.
  if(!app.parametersRegistered)
  {
    app.parametersRegistered = true;

    app.parameterRegistry.add({.name = "vsync", .help = "Enable or disable V-Sync"}, &app.appInfo.vSync);
    // Accept a bare .nvforest path as well as --forest/-f.
    app.parameterRegistry.add({.name = "forest",
                               .help = "Path to a forest configuration file (.nvforest; JSON payload); may also be given as a bare path with no switch",
                               .shortName = "f"},
                              {appconfig::kForestConfigExtension}, &app.forestConfigPath);
    app.parameterRegistry.add({.name = "play", .help = "Play a camera path previously recorded with --record"},
                              &configPaths.play);
    app.parameterRegistry.add({.name = "record", .help = "Record a camera path to this file"}, &configPaths.record);
    app.parameterRegistry.add({.name = "biome", .help = "Path to a folder containing SpeedTree XML files"}, &configPaths.biome);
    app.parameterRegistry.add({.name = "terrain", .help = "Path to a folder containing LAZ terrain files, or \"procedural\" for a flat debug terrain"},
                              &terrainSettings.sourceTerrainFolder);
    app.parameterRegistry.add({.name = "terrainsizex", .help = "Terrain width in meters; required with --terrain procedural or no terrain source"},
                              &terrainSettings.sizeOverride.x);
    app.parameterRegistry.add({.name = "terrainsizey", .help = "Terrain length in meters; required with --terrain procedural or no terrain source"},
                              &terrainSettings.sizeOverride.y);
    app.parameterRegistry.add({.name = "aircraft", .help = "Path to a glTF / GLB file for the aircraft model"},
                              &configPaths.aircraft);
    app.parameterRegistry.add({.name = "scatter", .help = "GLTF/GLB file, or folder of models (terrain-type subfolders)"},
                              &configPaths.scatter);
    app.parameterRegistry.add({.name = "scatterradius", .help = "Scatter radius in meters"}, &scatterSettings.radius);
    app.parameterRegistry.add({.name = "scattercellsize", .help = "Scatter grid cell size in meters"}, &scatterSettings.cellSize);
    app.parameterRegistry.add({.name = "scatterdensity", .help = "Spawn probability per cell (0-1)"}, &scatterSettings.density);
    app.parameterRegistry.add({.name = "scatterminpixels", .help = "Minimum on-screen size in pixels for visibility"},
                              &scatterSettings.minPixelSize);
    app.parameterRegistry.add({.name = "scatterscalevariance", .help = "Random scale variation (0-1)"}, &scatterSettings.scaleVariance);
    app.parameterRegistry.add({.name = "scatterseed", .help = "Scatter random seed"}, &scatterSettings.seed);
    app.parameterRegistry.add({.name = "scatterfrustumoverscan", .help = "Frustum overscan multiplier"},
                              &scatterSettings.frustumOverscan);
    app.parameterRegistry.add({.name = "pngdumpfreq", .help = "Dump PNG images of the playback frames that are multiples of N (playback only)"},
                              &app.dumpPngFrequency);
    app.parameterRegistry.add({.name = "pngdumpstart", .help = "Playback frames before it are not dumped; dumps stay on multiples of --pngdumpfreq (default 0)"},
                              &app.dumpPngStartFrame);
    app.parameterRegistry.add({.name = "pngdumpend", .help = "Playback frames after it are not dumped (default unbounded)"},
                              &app.dumpPngEndFrame);
    app.parameterRegistry.add({.name = "videocapture", .help = "Record rendered output to an MP4 video file", .shortName = "vc"},
                              &app.videoCapturePath);
    app.parameterRegistry.add({.name = "bench", .help = "Run the A/B benchmark described by this JSON file, then exit"},
                              &app.benchSpecPath);
    app.parameterRegistry.add({.name = "benchout", .help = "Per-frame CSV path for --bench (overrides the spec's output)"},
                              &app.benchOutputPath);
    app.parameterRegistry.add({.name = "rrpreset", .help = "DLSS Ray Reconstruction preset: Default, D, E, F, or the matching NGX enum value"},
                              &app.rrPresetArg);
    app.parameterRegistry.add({.name = "headless", .help = "Enable or disable headless mode (playback or benchmark mode only)"},
                              &app.appInfo.headless);
    app.parameterRegistry.add({.name = "forcedresolution",
                               .help = "Force the final render resolution by height: 720, 1080, 1440, 1620 or 2160 (-1 to disable)"},
                              &app.forcedResolution);
    app.parameterRegistry.add({.name = "rtvalidation", .help = "Enable or disable the ray tracing validation extension (needs NV_ALLOW_RAYTRACING_VALIDATION)"},
                              &app.raytracingValidation);
    app.parameterRegistry.add({.name = "validation", .help = "Enable or disable VK_LAYER_KHRONOS_validation (default: on in Debug builds only)"},
                              &app.vulkanValidation);
    // Flag form (no value): the trigger-value overload forces true when the
    // switch is present and leaves the field alone otherwise.
    app.parameterRegistry.add({.name = "nocamerabounds",
                               .help = "Let the Fly/Walk camera leave the terrain footprint instead of being clamped to it"},
                              &app.disableCameraTerrainBounds, true);
  }

  nvutils::ParameterParser cli(nvutils::utf8FromPath(nvutils::getExecutablePath().stem()));
  cli.add(app.parameterRegistry);
  if(app.helpRequested)
  {
    cli.printHelp();
    return 0;
  }

  // Use the registered parser for selection so repeated options, bare paths, and
  // --configfile all follow the same precedence and argument boundaries.
  cli.parse(argc, argv);
  std::optional<std::filesystem::path> selectedConfig = configPathCandidate;
  if(cli.wasParsed("forest"))
    selectedConfig = app.forestConfigPath;
  else if(!selectedConfig.has_value())
    selectedConfig = findBundledForestConfigPath();

  app.deferredConfigDialog = (argc <= 1) && !selectedConfig.has_value();
  const bool preDialogPass = app.deferredConfigDialog;
  if(selectedConfig.has_value())
  {
    app.forestConfigPath                     = selectedConfig.value();
    std::filesystem::path resolvedConfigPath = app.forestConfigPath;
    if(resolvedConfigPath.is_relative())
      resolvedConfigPath = std::filesystem::current_path() / resolvedConfigPath;
    if(!app.appConfig->loadFromFile(resolvedConfigPath))
      return 1;

    app.appInfo.vSync = configValuesMutable.vSync;
    cli.parse(argc, argv);
    // --terrain replaces the config's terrain source, terrain maps included. The
    // maps' physical size goes with them unless --terrainsizex/y set one.
    if(terrainSettings.useMapSpec && cli.wasParsed("terrain"))
    {
      LOGI("--terrain replaces the terrain maps of the configuration\n");
      terrainSettings.useMapSpec = false;
      if(!cli.wasParsed("terrainsizex") && !cli.wasParsed("terrainsizey"))
        terrainSettings.sizeOverride = {-1.f, -1.f};
    }
  }

  app.playbackMode = !configPaths.play.empty();

  if(!app.benchSpecPath.empty() && !preDialogPass)
  {
    if(app.playbackMode || !configPaths.record.empty() || !app.videoCapturePath.empty() || app.dumpPngFrequency >= 1)
    {
      LOGE("--bench cannot be combined with --play, --record, --videocapture or --pngdumpfreq (or a config 'play' key).\n");
      return 1;
    }
    app.bench = BenchMode::load(app.benchSpecPath, app.benchOutputPath);
    if(!app.bench)
      return 1;
  }

  // Must precede anything that computes a cache key: asset paths hash relative to
  // the config file, so a content pack keeps its cache when it moves.
  scene::setAssetPathHashBase(app.appConfig->basePath());

  if(!configPaths.cachePath.empty())
  {
    forestgen::setForestAssetCachePath(configPaths.cachePath);
    terraingen::setTerrainAssetCachePath(configPaths.cachePath);
  }

  if(app.appInfo.headless)
  {
    if(!app.playbackMode && !app.bench)
    {
      LOGE("Running in headless mode is only supported in playback or benchmark mode.\n");
      return 1;
    }
    app.appInfo.headlessFrameCount = INT_MAX;
  }

  if(!app.rrPresetArg.empty())
  {
    app.rrPreset = parseRrPresetArgument(app.rrPresetArg);
    if(!app.rrPreset.has_value())
    {
      LOGE("Unsupported DLSS-RR preset '%s'. Use Default, D, E or F (or the matching NGX enum value).\n",
           app.rrPresetArg.c_str());
      return 1;
    }
  }

  // --forcedresolution names a preset by its height; -1 (the default) leaves
  // the renderer's own choice alone.  Any other value that matches no preset
  // -- 0 included -- is an error, like every other unsupported height.
  if(app.forcedResolution != -1)
  {
    const auto& presets = Renderer::kSupportedForcedResolutions;
    const std::optional<size_t> preset = app_common::findResolutionPresetByHeight(presets, uint32_t(app.forcedResolution));
    if(!preset.has_value())
    {
      LOGE("Unsupported forced resolution %d (720, 1080, 1440, 1620 or 2160)\n", app.forcedResolution);
      return 1;
    }
    app.forcedFinalResolution = presets[*preset];
  }

  // -1 keeps the source extent; explicit dimensions must be finite and positive.
  const bool sizeXProvided = terrainSettings.sizeOverride.x != -1.f;
  const bool sizeYProvided = terrainSettings.sizeOverride.y != -1.f;
  if((sizeXProvided && (!std::isfinite(terrainSettings.sizeOverride.x) || terrainSettings.sizeOverride.x <= 0.f))
     || (sizeYProvided && (!std::isfinite(terrainSettings.sizeOverride.y) || terrainSettings.sizeOverride.y <= 0.f)))
  {
    LOGE(
        "Terrain size (--terrainsizex / --terrainsizey or terrain.geometry.terrainsizex / terrainsizey) must be finite "
        "and positive, got %g x %g\n",
        terrainSettings.sizeOverride.x, terrainSettings.sizeOverride.y);
    return 1;
  }

  if(!std::isfinite(scatterSettings.radius) || !std::isfinite(scatterSettings.cellSize)
     || !std::isfinite(scatterSettings.density) || !std::isfinite(scatterSettings.minPixelSize)
     || !std::isfinite(scatterSettings.scaleVariance) || !std::isfinite(scatterSettings.frustumOverscan))
  {
    LOGE("Scatter radius, cell size, density, minimum pixel size, scale variance and frustum overscan must be finite\n");
    return 1;
  }

  // Only meaningful once a terrain source is actually known. On the
  // pre-dialog pass of the deferred path there is no config yet, so
  // sourceTerrainFolder is still empty and this would reject the run for
  // "no terrain size" before the user has even been asked which forest to
  // open. The pass that carries the chosen config runs the check for real.
  if(!preDialogPass && !terrainSettings.useMapSpec
     && (terrainSettings.sourceTerrainFolder.empty() || terrainSettings.sourceTerrainFolder == "procedural"))
  {
    if(terrainSettings.sizeOverride.x <= 0.f || terrainSettings.sizeOverride.y <= 0.f)
    {
      if(cli.wasParsed("terrain"))
        LOGE(
            "--terrain needs --terrainsizex and --terrainsizey (meters) for the flat debug terrain: it replaces the "
            "configuration's terrain, size included\n");
      else if(app.appConfig && app.appConfig->isLoaded())
        LOGE(
            "'%s' names no terrain: add terrain.geometry (laz or maps), or terrain.geometry.terrainsizex / "
            "terrainsizey for the flat debug terrain\n",
            nvutils::utf8FromPath(app.appConfig->filePath()).c_str());
      else
        LOGE(
            "No terrain source: pass a .nvforest file (--forest), or --terrainsizex and --terrainsizey with positive "
            "values for the flat debug terrain\n");
      return 1;
    }
  }

  return 0;
}

// NGX identity of this run: the executable folder and the same per-title
// project ID as Streamline (see initApplicationStreamlineAndNgx), so the
// extension queries and NgxContext::init name the same application.
NgxContext::ApplicationInfo makeNgxApplicationInfo(const RunApp& app)
{
  NgxContext::ApplicationInfo appInfo{};
  appInfo.applicationPath = nvutils::getExecutablePath().parent_path();
  if(app.appConfig && app.appConfig->isLoaded() && !app.appConfig->streamline().projectId.empty())
    appInfo.projectId = app.appConfig->streamline().projectId;
  return appInfo;
}

// Step 2: build the Vulkan ContextInitInfo (queues, instance/device
// extensions, feature pNext chain, validation layers).  After this
// returns, vkContext.init(vkSetup) is ready to be called.
//
// Queues are reserved before extensions are appended: Streamline's
// graphics / compute / optical-flow queue requirements follow the app's own
// graphics queue.  The feature structs and validation settings live on
// RunApp because vkSetup keeps raw pointers into them until vkContext.init()
// has run (see VulkanFeatureSet).
// Returns false when a requested option cannot be honored; the reason is already logged.
[[nodiscard]] bool prepareVulkanInitInfo(RunApp& app)
{
  app.vkSetup.verbose    = app_common::envFlagSet("FOREST_VERBOSE");
  app.vkSetup.apiVersion = VK_API_VERSION_1_4;
  app.vkSetup.queues     = {VK_QUEUE_GRAPHICS_BIT};  // First queue is reserved for the app.
  // Worker threads hand their submits to the main thread, except the uploader's
  // flush of a batch past its 4 GiB flush size, which submits from the loader
  // thread; VK_KHR_internally_synchronized_queues (required below) makes the
  // driver serialize that, so no queue mutex is needed.  nvvk notes it disables the
  // OBS Vulkan graphics hook (an OBS bug); OBS then captures the window instead.
  app.vkSetup.internallySynchronizedQueues = true;

  const bool slStrictVkReq      = app_common::envFlagSet("SL_STRICT_VK_REQUIREMENTS");
  const bool slDisableAutoVkReq = app_common::envFlagSet("SL_DISABLE_AUTO_VK_REQUIREMENTS");
  // Default to a known-good requirement set for Streamline DLSS-G rather than
  // querying it: the requirement query (slInit in query mode) can terminate the
  // process early in environments where module signature / policy checks fail.
  app.slRequirements.valid                          = true;
  app.slRequirements.vkNumGraphicsQueuesRequired    = 1;
  app.slRequirements.vkNumComputeQueuesRequired     = 2;
  app.slRequirements.vkNumOpticalFlowQueuesRequired = 1;
  app.slRequirements.instanceExtensions             = {VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME,
                                                       VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
                                                       VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME};
  app.slRequirements.deviceExtensions               = {VK_NV_OPTICAL_FLOW_EXTENSION_NAME,
                                                       VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
                                                       VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME,
                                                       VK_KHR_MAINTENANCE_4_EXTENSION_NAME,
                                                       VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
                                                       VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
                                                       VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
  app.slRequirements.features12 = {"timelineSemaphore", "descriptorIndexing", "bufferDeviceAddress"};
  app.slRequirements.features13 = {"synchronization2"};

  const bool slQueryRuntimeReq = app_common::envFlagSet("SL_QUERY_RUNTIME_VK_REQUIREMENTS");
  // The same project ID as Streamline init and NGX (the config's, when set).
  if(slQueryRuntimeReq
     && !StreamlineIntegration::queryDlssgVulkanRequirements(app.slRequirements, makeNgxApplicationInfo(app).projectId.c_str()))
  {
    LOGW("Streamline runtime requirements query failed; using built-in DLSS-G requirement defaults.\n");
  }
  else if(slQueryRuntimeReq)
  {
    LOGD("Streamline requirements query succeeded: instanceExt=%u deviceExt=%u features12=%u features13=%u queues(g=%u c=%u of=%u)\n",
         static_cast<uint32_t>(app.slRequirements.instanceExtensions.size()),
         static_cast<uint32_t>(app.slRequirements.deviceExtensions.size()),
         static_cast<uint32_t>(app.slRequirements.features12.size()),
         static_cast<uint32_t>(app.slRequirements.features13.size()), app.slRequirements.vkNumGraphicsQueuesRequired,
         app.slRequirements.vkNumComputeQueuesRequired, app.slRequirements.vkNumOpticalFlowQueuesRequired);
  }
  else
  {
    LOGD("Using built-in Streamline DLSS-G Vulkan requirements (set SL_QUERY_RUNTIME_VK_REQUIREMENTS=1 to query at runtime).\n");
  }

  // Apply the Streamline requirements (built-in or queried) automatically by default.
  // Set SL_DISABLE_AUTO_VK_REQUIREMENTS=1 to disable during troubleshooting.
  app.slApplyVkReq = (app.slRequirements.valid && !slDisableAutoVkReq) || slStrictVkReq;
  if(app.slRequirements.valid && !slDisableAutoVkReq)
  {
    LOGD("Applying Streamline Vulkan requirements to context creation.\n");
  }
  else if(app.slRequirements.valid && slDisableAutoVkReq)
  {
    LOGW("Streamline Vulkan requirements not applied (SL_DISABLE_AUTO_VK_REQUIREMENTS is set).\n");
  }
  if(app.slApplyVkReq)
  {
    if(app.slRequirements.vkNumGraphicsQueuesRequired > 0)
    {
      app.slGraphicsQueueSlot = static_cast<uint32_t>(app.vkSetup.queues.size());
      for(uint32_t i = 0; i < app.slRequirements.vkNumGraphicsQueuesRequired; ++i)
      {
        app.vkSetup.queues.push_back(VK_QUEUE_GRAPHICS_BIT);
      }
    }

    if(app.slRequirements.vkNumComputeQueuesRequired > 0)
    {
      app.slComputeQueueSlot = static_cast<uint32_t>(app.vkSetup.queues.size());
      for(uint32_t i = 0; i < app.slRequirements.vkNumComputeQueuesRequired; ++i)
      {
        app.vkSetup.queues.push_back(VK_QUEUE_COMPUTE_BIT);
      }
    }

    const VkQueueFlags opticalFlowQueueFlag = getOpticalFlowQueueFlag();
    for(uint32_t i = 0; i < app.slRequirements.vkNumOpticalFlowQueuesRequired; ++i)
    {
      app.vkSetup.queues.push_back(opticalFlowQueueFlag);
    }
  }
  const NgxContext::ApplicationInfo ngxAppInfo = makeNgxApplicationInfo(app);

  // app.ngxInstanceExtensions (RunApp member) backs the const char* pointers
  // we are about to emplace into app.vkSetup.instanceExtensions; see the
  // comment on the field for the lifetime requirement.
  NVSDK_NGX_Result ngxResult = DlssRayReconstruction::getRequiredInstanceExtensions(ngxAppInfo, app.ngxInstanceExtensions);
  LOGD("SL startup: after NGX query result=%d extCount=%u\n", static_cast<int32_t>(ngxResult),
       static_cast<uint32_t>(app.ngxInstanceExtensions.size()));
  if(ngxResult != NVSDK_NGX_Result_Success)
  {
    LOGW("Cannot query instance extensions for DLSS-RR: %d - DLSS unsupported\n", ngxResult);
    app.dlssSupported = false;
  }

  app.vkSetup.instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
  for(size_t i = 0; i < app.ngxInstanceExtensions.size(); i++)
  {
    app.vkSetup.instanceExtensions.emplace_back(app.ngxInstanceExtensions[i].extensionName);
  }
  app.vkSetup.deviceExtensions = {{VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME, &app.features.positionFetch},
                                  {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME},
                                  {VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME},
                                  {VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME},
                                  {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, &app.features.accel},
                                  {VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, &app.features.rtPipeline},
                                  {VK_KHR_RAY_QUERY_EXTENSION_NAME, &app.features.rayquery},
                                  {VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME, &app.features.computeDerivatives},
                                  {VK_EXT_SHADER_OBJECT_EXTENSION_NAME, &app.features.shaderObject},
                                  {VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME, &app.features.barycentric},
                                  {VK_EXT_NESTED_COMMAND_BUFFER_EXTENSION_NAME, &app.features.nestedCmd},
                                  {VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME, &app.features.clusters, true, 2},
                                  {VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME, &app.features.reorder, false},
                                  {VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME, &app.features.atomic},
                                  {VK_KHR_SHADER_CLOCK_EXTENSION_NAME, &app.features.clock},
                                  {VK_NV_PARTITIONED_ACCELERATION_STRUCTURE_EXTENSION_NAME, &app.features.ptlas, true,
                                   VK_NV_PARTITIONED_ACCELERATION_STRUCTURE_SPEC_VERSION},
                                  {VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME, &app.features.ommOpacity},
                                  {VK_NVX_BINARY_IMPORT_EXTENSION_NAME},      // DLSS
                                  {VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME},  // DLSS
                                  {VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME},
                                  {VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME},
                                  {VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME, &app.features.internallySynchronizedQueues}
#if !defined(NVVK_DESCRIPTOR_HEAP_COMPAT_MISSING_SDK)
                                  ,
                                  // Compute and RT shaders require both descriptor heaps and untyped access chains.
                                  {VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME, &app.features.descriptorHeap},
                                  {VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME, &app.features.untypedPointers}
#endif
  };

  // Pipeline executable properties for the statistics / SASS dump; pipeline libraries for its per-stage RT dumps.
  if(pipelineDumpDir())
  {
    app.vkSetup.deviceExtensions.push_back({VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME, &app.features.execProps});
    app.vkSetup.deviceExtensions.push_back({VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME});
  }

  if(app.slApplyVkReq)
  {
    for(const std::string& ext : app.slRequirements.instanceExtensions)
    {
      if(!hasEnabledInstanceExtension(app.vkSetup, ext.c_str()))
      {
        app.vkSetup.instanceExtensions.emplace_back(ext.c_str());
      }
    }

    for(const std::string& ext : app.slRequirements.deviceExtensions)
    {
      if(!hasEnabledDeviceExtension(app.vkSetup, ext.c_str()))
      {
        app.vkSetup.deviceExtensions.push_back({ext.c_str(), nullptr, false});
      }
    }
  }

  if(app.raytracingValidation)
  {
    const char* s = std::getenv("NV_ALLOW_RAYTRACING_VALIDATION");
    if(s && *s)
    {
      char* end = NULL;
      errno     = 0;
      long v    = strtol(s, &end, 10);

      if(!(end == s || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) && v != 0)
      {
        LOGW("--- Performance warning: ray tracing validation enabled ---\n");
        app.vkSetup.deviceExtensions.push_back({VK_NV_RAY_TRACING_VALIDATION_EXTENSION_NAME, &app.features.rtValidation});
      }
      else
      {
        LOGW("--rtvalidation ignored: NV_ALLOW_RAYTRACING_VALIDATION is '%s'; set it to 1 to enable it.\n", s);
      }
    }
    else
    {
      LOGE("Raytracing validation can only be enabled if the environment variable NV_ALLOW_RAYTRACING_VALIDATION=1 is set.\n");
      return false;
    }
  }

  if(!app.appInfo.headless)
  {
    nvvk::addSurfaceExtensions(app.vkSetup.instanceExtensions);
    app.vkSetup.deviceExtensions.emplace_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
  }

#if defined(USE_NSIGHT_AFTERMATH)
  auto& aftermath = AftermathCrashTracker::getInstance();
  aftermath.initialize();
  aftermath.addExtensions(app.vkSetup.deviceExtensions);
  // Called when an NVVK_CHECK fails; waits so Aftermath can write the GPU crash dump, then applies the worker-thread
  // exit policy.
  nvvk::CheckError::getInstance().setCallbackFunction([&](VkResult result) {
    aftermath.errorCallback(result);
    onVulkanCheckFailure(result);
  });
#endif

  const std::optional<VkLayerProperties> validationLayer = findInstanceLayer("VK_LAYER_KHRONOS_validation");
  const uint32_t                         minDescriptorHeapValidationVersion = VK_MAKE_API_VERSION(0, 1, 4, 350);
  const bool usesDescriptorHeap = hasEnabledDeviceExtension(app.vkSetup, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME);
  const bool validationLayerCompatible =
      validationLayer.has_value() && (!usesDescriptorHeap || validationLayer->specVersion >= minDescriptorHeapValidationVersion);

  // app.vulkanValidation is the request (Debug default / --validation);
  // validationLayerCompatible is whether we can honor it.
  if(app.vulkanValidation && validationLayerCompatible)
  {
    app.vkSetup.enableValidationLayers = true;
    app.validation                     = nvvk::ValidationSettings{};
    // The standard preset; LayerPresets::eSynchronization additionally catches
    // synchronization issues at a much higher validation cost.
    app.validation.setPreset(nvvk::ValidationSettings::LayerPresets::eStandard);
    app.validation.printf_to_stdout = VK_TRUE;
    // Spurious "VALIDATION-SETTINGS" warning: validation-layer DLLs that do not
    // know the gpuav_vertex_attribute_fetch_oob setting key, which
    // nvpro_core2/nvvk/validation_settings.hpp passes through
    // VkLayerSettingsCreateInfoEXT, warn on every vkCreateInstance although the
    // setting is harmless. Filter both the human-readable label and the hex
    // hash, since validation-layer releases vary on which form they accept.
    app.validation.message_id_filter.push_back("VALIDATION-SETTINGS");
    app.validation.message_id_filter.push_back("0x7f1922d7");
#ifdef USE_STREAMLINE_FG
    // Streamline interposer noise. All three VUIDs name SL-internal Vulkan
    // objects (SL_present_semaphore, m_pDLFGSignalFence, m_pDLFGOutputs_*) that
    // the application never creates or transitions, so they cannot be fixed
    // from our side:
    //   * 00067 / 03238 fire every frame the interposer hooks vkQueueSubmit
    //     (signals SL_present_semaphore, waits on its timeline fence chained to
    //     our renderFinishedSemaphore).
    //   * 09600 fires on the SL-owned dlssg.pacer_command_buffer reading
    //     m_pDLFGOutputs_* in UNDEFINED layout right after FG enable / mode
    //     change, before SL's first internal layout transition lands.
    // Trade-off: filtering 09600 also masks an application-side draw that binds
    // an image in the wrong layout, which is why the filter is gated by
    // USE_STREAMLINE_FG and non-FG builds keep all three VUIDs active. Re-check
    // whether they still fire after a Streamline SDK update.
    app.validation.message_id_filter.push_back("VUID-vkQueueSubmit-pSignalSemaphores-00067");
    app.validation.message_id_filter.push_back("VUID-vkQueueSubmit-pWaitSemaphores-03238");
    app.validation.message_id_filter.push_back("VUID-vkCmdDraw-None-09600");
#endif
    app.validation.unique_handles     = VK_FALSE;
    app.vkSetup.instanceCreateInfoExt = app.validation.buildPNextChain();
  }
  else
  {
    app.vkSetup.enableValidationLayers = false;
    app.vkSetup.instanceCreateInfoExt  = nullptr;
    if(!app.vulkanValidation)
    {
      // Nothing was asked for, so nothing is missing: staying quiet keeps the
      // default Release startup log free of a warning about a deliberate
      // choice. LOGI so a run's log still records which way this went.
      LOGI("Vulkan validation layers are off (pass --validation 1 to enable them).\n");
    }
    else if(validationLayer.has_value())
    {
      LOGW(
          "Disabling VK_LAYER_KHRONOS_validation %u.%u.%u for descriptor-heap startup; "
          "VK_EXT_descriptor_heap validation requires SDK/layer 1.4.350 or newer.\n",
          VK_API_VERSION_MAJOR(validationLayer->specVersion), VK_API_VERSION_MINOR(validationLayer->specVersion),
          VK_API_VERSION_PATCH(validationLayer->specVersion));
    }
    else
    {
      LOGW("VK_LAYER_KHRONOS_validation was not found; continuing without Vulkan validation layers.\n");
    }
  }
  return true;
}

// Step 3: vkContext.init(vkSetup), with optional Streamline-compatibility
// dump (SL_DUMP_VK_REQUIREMENTS_REPORT=1).  Returns 0 on success or 1 on
// Vulkan context creation failure.
int32_t initVulkanContext(RunApp& app)
{
  // NVIDIA drivers older than the documented minimum (616.92) can crash this app
  // a few seconds in, or lack a required extension. Warn right after device
  // selection, before device creation can fail on that extension.
  app.vkSetup.postSelectPhysicalDeviceCallback = [](VkInstance, VkPhysicalDevice physicalDevice, nvvk::ContextInitInfo&) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physicalDevice, &properties);
    const uint32_t major = properties.driverVersion >> 22U;
    const uint32_t minor = (properties.driverVersion >> 14U) & 0xff;
    if(properties.vendorID == 4318U  // NVIDIA
       && (major < 616U || (major == 616U && minor < 92U)))
    {
      LOGW(
          "NVIDIA driver 616.92 or newer is required (detected: %u.%u). "
          "Download a current driver at https://www.nvidia.com/en-us/drivers/\n",
          major, minor);
    }
    return true;
  };

  if(app.vkContext.init(app.vkSetup) != VK_SUCCESS)
  {
    LOGE("Error in Vulkan context creation\n");
    app.vkContext.deinit();  // releases the instance a partial init leaves behind
    return 1;
  }

  if(app_common::envFlagSet("SL_DUMP_VK_REQUIREMENTS_REPORT"))
  {
    logStreamlineVulkanCompatibilityReport(app.vkContext, app.vkSetup, app.slRequirements);
  }

  return 0;
}

// The default ImGui dock layout: Advanced and Quick controls share a
// right-hand column (Quick controls in front), the Profiler sits below them,
// and the Viewport owns the central node without a tab bar.
void setupDockLayout(nvapp::ApplicationCreateInfo& appInfo)
{
  appInfo.dockSetup = [](ImGuiID viewportID) {
    ImGuiID settingID = ImGui::DockBuilderSplitNode(viewportID, ImGuiDir_Right, 0.25F, nullptr, &viewportID);
    ImGui::DockBuilderDockWindow("Advanced", settingID);
    ImGui::DockBuilderDockWindow("Quick controls", settingID);

    // Re-dock the Viewport to the central leaf node (viewportID was updated by SplitNode).
    // Without this, the Viewport's DockId still points to the root (now a split/parent node),
    // and ImGui's DockContextBindNodeToWindow undocks windows from split nodes.
    ImGui::DockBuilderDockWindow("Viewport", viewportID);
    if(ImGuiDockNode* centralNode = ImGui::DockBuilderGetNode(viewportID))
    {
      centralNode->LocalFlags |= ImGuiDockNodeFlags_NoTabBar;
    }

    ImGuiID profilerID = ImGui::DockBuilderSplitNode(settingID, ImGuiDir_Down, 0.35F, nullptr, &settingID);
    ImGui::DockBuilderDockWindow("Profiler", profilerID);

    // Quick controls is the front tab of a fresh layout. The selection is set
    // on the node that holds the tabs after the split, by tab ID (a docked
    // window's tab is "#TAB" in its ID scope).
    if(ImGuiDockNode* settingNode = ImGui::DockBuilderGetNode(settingID))
    {
      settingNode->SelectedTabId = ImHashStr("#TAB", 0, ImHashStr("Quick controls"));
    }
  };
}

// NGX bring-up and the DLSS-RR device-extension check.  Runs after
// nvapp::Application::init; every failure only clears app.dlssSupported, so
// the renderer starts without DLSS instead of aborting.
void initNgx(RunApp& app)
{
  NgxContext::InitInfo ngxInitInfo{};
  ngxInitInfo.instance       = app.vkContext.getInstance();
  ngxInitInfo.device         = app.vkContext.getDevice();
  ngxInitInfo.physicalDevice = app.vkContext.getPhysicalDevice();
  ngxInitInfo.appInfo        = makeNgxApplicationInfo(app);

  NVSDK_NGX_Result ngxResult{};
  {
    SCOPED_TIMER("NGX init");
    ngxResult = app.ngxContext.init(ngxInitInfo);
  }
  if(ngxResult != NVSDK_NGX_Result_Success)
  {
    LOGW("NGX init failed: %d - DLSS unsupported\n", ngxResult);
    app.dlssSupported = false;
    return;
  }
  app.ngxInitialized = true;

  std::vector<VkExtensionProperties> dlssExtensions;
  ngxResult = DlssRayReconstruction::getRequiredDeviceExtensions(app.ngxContext, dlssExtensions);
  if(ngxResult != NVSDK_NGX_Result_Success)
  {
    LOGW("Cannot query DLSS device extensions: %d - DLSS unsupported\n", ngxResult);
    app.dlssSupported = false;
  }
  for(const VkExtensionProperties& ext : dlssExtensions)
  {
    if(!hasEnabledDeviceExtension(app.vkSetup, ext.extensionName))
    {
      LOGW("DLSS-RR not available: extension %s not found in enabled device extensions\n", ext.extensionName);
      app.dlssSupported = false;
    }
  }
}

// Teardown for a failed Application::init (window, swapchain or ImGui): Streamline
// and the device context. Application::deinit assumes a complete init, so the
// partially built shell is left to process exit.
void teardownFailedInit(RunApp& app)
{
  if(app.appElement)
    app.appElement->m_renderer.dlssStreamline().deinit();
  app.vkContext.deinit();
}

// Step 4: appInfo setup (including setupDockLayout), ForestElement creation,
// Streamline init, nvapp::Application::init, then initNgx. Returns false when
// the application shell could not be created; the caller then runs
// teardownFailedInit.
//
// SL ordering: nvapp::Application::init MUST follow Streamline init.
// SL's manual-hooking install patches global Vulkan function pointers
// (vkCreateSwapchainKHR, vkAcquireNextImageKHR, vkQueuePresentKHR,
// vkDeviceWaitIdle, ...) that the swapchain and present paths invoke;
// if we created the swapchain first the proxies wouldn't see it.  The
// matching shutdown invariant is that the interposer DLL must remain
// loaded for every Vulkan call we make through teardown.
bool initApplicationStreamlineAndNgx(RunApp& app)
{
  app.appInfo.name           = TARGET_NAME;
  app.appInfo.instance       = app.vkContext.getInstance();
  app.appInfo.device         = app.vkContext.getDevice();
  app.appInfo.physicalDevice = app.vkContext.getPhysicalDevice();
  app.appInfo.queues         = app.vkContext.getQueueInfos();
  // One frame in flight: env-map resizes, CPU readbacks, heap slot reuse and the light staging buffer assume the
  // previous frame completed. Headless nvapp runs two; ForestElement::onUIRender waits for the previous one.
  app.appInfo.preferredFramesInFlight = 1;

  // `hdr: true` in the config asks for an HDR swapchain. scRGB half-float is the
  // request because the compositing pass already outputs linear extended-range
  // color; the swapchain falls back to an SDR format on its own if the surface
  // doesn't advertise it, and ForestElement::onAttach reads back what was
  // actually created rather than assuming this succeeded.
  if(app.appConfig && app.appConfig->values().hdrOutput)
  {
    app.appInfo.preferredSurfaceFormat.surfaceFormat = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT};
  }

  setupDockLayout(app.appInfo);

  app.appElement = std::make_shared<ForestElement>();
  app.appElement->m_renderer.setConfig(app.appConfig);
  // A headless benchmark that silently kept a previous pipeline would
  // produce different images; a shader failure ends the run instead.
  app.appElement->m_renderer.m_res.shaderFailureIsFatal = app.appInfo.headless;
  StreamlineIntegration::InitInfo     streamlineInit{};
  const std::vector<nvvk::QueueInfo>& queueInfos = app.vkContext.getQueueInfos();
  const uint32_t graphicsSlot   = (app.slGraphicsQueueSlot < queueInfos.size()) ? app.slGraphicsQueueSlot : 0;
  const uint32_t computeSlot    = (app.slComputeQueueSlot < queueInfos.size()) ? app.slComputeQueueSlot : graphicsSlot;
  streamlineInit.instance       = app.vkContext.getInstance();
  streamlineInit.physicalDevice = app.vkContext.getPhysicalDevice();
  streamlineInit.device         = app.vkContext.getDevice();
  streamlineInit.graphicsQueueFamily = queueInfos[graphicsSlot].familyIndex;
  streamlineInit.graphicsQueueIndex  = queueInfos[graphicsSlot].queueIndex;
  streamlineInit.computeQueueFamily  = queueInfos[computeSlot].familyIndex;
  streamlineInit.computeQueueIndex   = queueInfos[computeSlot].queueIndex;
  if(app.appConfig && app.appConfig->isLoaded())
  {
    // Per-title identity from the config when present; otherwise the
    // project_identity defaults baked into InitInfo apply.
    const appconfig::StreamlineSettings& slCfg = app.appConfig->streamline();
    if(slCfg.applicationId != 0)
    {
      streamlineInit.applicationId = slCfg.applicationId;
      LOGD("SL startup: using applicationId=%u from config.\n", streamlineInit.applicationId);
    }
    if(!slCfg.projectId.empty())
    {
      streamlineInit.projectId = slCfg.projectId.c_str();
      LOGD("SL startup: using projectId='%s' from config.\n", streamlineInit.projectId);
    }
  }
  {
    // The most expensive step before the window appears: slInit loads and
    // signature-verifies every sl.*.dll plugin and probes for OTA updates, then
    // slSetVulkanInfo builds SL's device state.
    SCOPED_TIMER("Streamline init");
    app.streamlineEnabled = app.appElement->m_renderer.dlssStreamline().init(streamlineInit);
  }

#ifdef USE_STREAMLINE_FG
  if(app.streamlineEnabled)
  {
    const StreamlineIntegration::SupportDiagnostics& supportDiag =
        app.appElement->m_renderer.dlssStreamline().getSupportDiagnostics();
    if(supportDiag.requirementsValid)
    {
      const bool requiresVsyncOff =
          (supportDiag.requirementFlags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eVSyncOffRequired)) != 0;
      if(requiresVsyncOff && app.appInfo.vSync)
      {
        LOGW("DLSS-G requires V-Sync off; turning V-Sync off.\n");
        app.appInfo.vSync = false;
      }
    }
  }

#endif

  {
    SCOPED_TIMER("Application init (window + swapchain + ImGui)");
    if(app.application.init(app.appInfo) != VK_SUCCESS)
    {
      LOGE("Application init failed (window, swapchain or ImGui)\n");
      return false;
    }
  }
  if(!app.appInfo.headless)
  {
    GLFWwindow* window = app.application.getWindowHandle();
    if(window != nullptr)
    {
      glfwMaximizeWindow(window);
      // nvapp's creation-time focus request is dropped by Windows after the
      // long windowless bring-up, leaving the app behind other windows; ask
      // again and let the platform shim handle the foreground lock.
      glfwShowWindow(window);
      glfwFocusWindow(window);
      app_resources::bringWindowToFront(window);
    }
  }

  app.appConfig->applyUiParameters(*app.appElement);

  // After applyUiParameters on purpose: the JSON `player` section is applied
  // there, so setting this earlier would let a config file overwrite an
  // explicit command-line switch. The initial-state snapshot is taken later
  // still (first UI frame), so Reset restores the overridden value too.
  if(app.disableCameraTerrainBounds)
  {
    LOGW("Camera terrain-bounds restriction disabled (--nocamerabounds)\n");
    app.appElement->m_input.player.setRestrictToTerrainBounds(false);
  }

  initNgx(app);
  return true;
}

// Step 5: wire CLI / JSON config state into renderer fields (forced
// resolution override, playback / record paths, source
// folders, HDR knobs).  Returns false after logging when a switch or the
// playback file is unusable; the caller ends the run through the normal
// teardown, since exit() here would skip the NGX / Streamline shutdown.
bool configureRendererFromConfig(RunApp& app)
{
  const appconfig::ConfigValues& configValues = app.appConfig->values();

  // Validated in parseCommandLineAndLoadConfig; applied here, after
  // applyUiParameters, so the command line wins over the config's
  // forcedWidth / forcedHeight.
  if(app.forcedFinalResolution.has_value())
  {
    const VkExtent2D& resolution = app.forcedFinalResolution.value();
    LOGW("Overriding final render resolution to (%u, %u)\n", resolution.width, resolution.height);
    app.appElement->m_renderer.m_forcedFinalResolution = resolution;
    app.appElement->m_renderer.m_forceFinalResolution  = true;
    app.appElement->m_renderer.m_useCustomResolution   = false;
  }
  app.appElement->m_autoVideoCapturePath = app.videoCapturePath;
  if(app.rrPreset.has_value())
  {
    app.appElement->m_renderer.dlssRayReconstruction().m_preset = app.rrPreset.value();
    LOGI("DLSS-RR startup preset set to '%s' (enum %d)\n", app.rrPresetArg.c_str(), int32_t(app.rrPreset.value()));
  }
  if(!configValues.paths.play.empty())
  {
    const std::string playPath = nvutils::utf8FromPath(std::filesystem::path(configValues.paths.play));
    if(!app.appElement->m_renderer.m_recording.load(playPath))
    {
      LOGE("Cannot play back '%s'.\n", playPath.c_str());
      return false;
    }
    // stats.csv is written after the last frame: fail now if it cannot be.
    if(FILE* statsProbe = fopen("stats.csv", "ab"))
    {
      fclose(statsProbe);
    }
    else
    {
      LOGE("Cannot write stats.csv in the working directory; the playback statistics would be lost.\n");
      return false;
    }
    app.appElement->m_renderer.m_playbackMode         = true;
    app.appElement->m_renderer.m_recordStats          = true;
    app.appElement->m_renderer.m_forceFinalResolution = true;
    app.appElement->m_dumpPngFrequency                = app.dumpPngFrequency;
    app.appElement->m_dumpPngStartFrame               = app.dumpPngStartFrame;
    app.appElement->m_dumpPngEndFrame                 = app.dumpPngEndFrame;

    LOGI("====== PLAYBACK STARTED ======\n");
    if(app.dumpPngFrequency >= 1)
      LOGI("PNG dump: every %d frame(s), playback frames [%d, %d]\n", app.dumpPngFrequency, app.dumpPngStartFrame, app.dumpPngEndFrame);
  }

  if(app.bench)
  {
    // Playback without a file: BenchMode fills the recording and moves its cursor.
    app.appElement->m_bench                           = app.bench;
    app.appElement->m_renderer.m_playbackMode         = true;
    app.appElement->m_renderer.m_benchMode            = true;
    app.appElement->m_renderer.m_forceFinalResolution = true;
  }

  app.appElement->m_renderer.m_recordingFileName =
      !configValues.paths.play.empty() ? configValues.paths.play : configValues.paths.record;

  if(!configValues.paths.record.empty())
  {
    if(!configValues.paths.play.empty())
    {
      LOGW("Cannot record and play back at the same time. Playback will be used.\n");
    }
    else
    {
      const std::string recordPath = nvutils::utf8FromPath(std::filesystem::path(app.appElement->m_renderer.m_recordingFileName));
      LOGI("Camera recording output: %s\n", recordPath.c_str());
      if(app.appElement->m_renderer.m_recording.beginRecording(recordPath))
      {
        app.appElement->m_renderer.m_recordCamera = true;
        LOGI("====== RECORDING STARTED ======\n");
      }
      else
      {
        LOGE("Camera recording could not start; no frames will be recorded.\n");
      }
    }
  }

  app.appElement->m_renderer.m_sourceBiomeFolder   = configValues.paths.biome;
  app.appElement->m_renderer.m_sourceTerrainFolder = configValues.terrain.sourceTerrainFolder;
  app.appElement->m_renderer.m_useTerrainMapSpec   = configValues.terrain.useMapSpec;
  app.appElement->m_renderer.m_terrainMapSpec      = configValues.terrain.mapSpec;
  app.appElement->m_renderer.m_aircraftModelPath   = configValues.paths.aircraft;
  app.appElement->m_renderer.m_terrainSizeOverride = configValues.terrain.sizeOverride;
  app.appElement->m_renderer.m_hdrPaperWhite =
      std::clamp(configValues.hdrPaperWhite, app_common::kHdrPaperWhiteMinNits, app_common::kHdrPaperWhiteMaxNits);
  app.appElement->m_renderer.m_hdrPeakNits =
      std::clamp(configValues.hdrPeakNits, app_common::kHdrPeakMinNits, app_common::kHdrPeakMaxNits);
  if(configValues.hdrCompositing)
    app.appElement->m_renderer.m_hdrCompositing = true;
  return true;
}

// Step 6: register the IAppElements (default menu, FG-aware title,
// profiler, ForestElement), build Renderer::InitInfo
// from vkContext / application state for ForestElement's staged loader, and
// drive the main loop via application.run().
void registerElementsAndRun(RunApp& app)
{
  g_cameraManip = std::make_shared<nvutils::CameraManipulator>();
  nvutils::cameraPlugins().push_back(g_cameraPathPlugin);

  nvapp::ElementProfiler::ViewSettings viewSettings{.name       = "Profiler",
                                                    .defaultTab = nvapp::ElementProfiler::TABLE,
                                                    .pieChart   = {.cpuTotal = false, .levels = 2},
                                                    .lineChart  = {.cpuLine = false}};

  // Chrome gate: File / View (and their Ctrl+Q / Ctrl+Shift+V shortcuts),
  // the profiler and the log window all disappear while the splash screen
  // is up and again while fullscreen is hiding its controls.  The
  // ForestElement shared_ptr is captured by value so the lambda stays
  // safe even if main()'s teardown order shifts.
  std::shared_ptr<ForestElement> appElementForMenu = app.appElement;
  auto                           hideUiFn          = [appElementForMenu]() -> bool {
    return appElementForMenu && (appElementForMenu->isLoading() || appElementForMenu->isUiHiddenForFullscreen());
  };

  std::shared_ptr<UiGatedProfiler> elemProfiler = std::make_shared<UiGatedProfiler>(
      &g_profilerManager, std::make_shared<nvapp::ElementProfiler::ViewSettings>(std::move(viewSettings)), hideUiFn);

  app.application.addElement(std::make_shared<UiGatedDefaultMenu>(hideUiFn));
  // FORCE_RENDER_RESOLUTION_1080P only labels the window title; it forces nothing.
#ifdef FORCE_RENDER_RESOLUTION_1080P
  const std::string titlePrefix = "Internal render resolution 1920x1080";
#else
  const std::string titlePrefix;
#endif
  // FG-aware title bar. ImGui::GetIO().Framerate is render-loop FPS, not
  // display FPS, so a plain FPS title looks "stuck" once SL starts
  // generating frames. The element polls numFramesActuallyPresented once
  // per second and prints displayed FPS = render FPS * multiplier; without
  // Streamline the getter reports 1 and the title falls back to the plain
  // FPS / frametime line. Capturing appElement by copy keeps the renderer
  // alive for the title element independent of teardown order.
  std::shared_ptr<ForestElement> capturedAppElement = app.appElement;
  forest_app::ElementFgWindowTitle::PresentMultiplierGetter fgPresentMultiplierGetter = [capturedAppElement]() -> uint32_t {
    if(!capturedAppElement)
    {
      return 1u;
    }
    StreamlineIntegration& sl = capturedAppElement->m_renderer.dlssStreamline();
    if(!sl.isFrameGenerationSupported())
    {
      return 1u;
    }
    const uint32_t reported = sl.getFrameGenerationState().numFramesActuallyPresented;
    return (reported == 0u) ? 1u : reported;
  };
  app.application.addElement(std::make_shared<forest_app::ElementFgWindowTitle>(titlePrefix, std::string{},
                                                                                std::move(fgPresentMultiplierGetter)));
  app.application.addElement(elemProfiler);

  // The renderer is not initialized here: that would freeze the window for
  // the entire load. The InitInfo is handed to ForestElement before it is
  // attached; onUIRender spawns a loader thread that runs the init stages back
  // to back while the splash + log overlay stay animated.
  Renderer::InitInfo initInfo{};
  initInfo.device         = app.vkContext.getDevice();
  initInfo.instance       = app.vkContext.getInstance();
  initInfo.physicalDevice = app.vkContext.getPhysicalDevice();
  initInfo.queue          = app.vkContext.getQueueInfos()[0];
  initInfo.viewportSize   = app.application.getViewportSize();
  initInfo.ngxContext     = app.dlssSupported ? (&app.ngxContext) : nullptr;
  initInfo.streamlineFgSupported =
      app.streamlineEnabled && app.appElement->m_renderer.dlssStreamline().isFrameGenerationSupported();
  app.appElement->setPendingInit(initInfo);

  // addElement runs onAttach inline (see Application::addElement); the
  // splash texture is loaded there and beginStagedInit captures the
  // info above (or, when a config chooser is installed, from
  // ForestElement::onUIRender once the user has picked a config). The
  // loader thread that runs the stages is spawned from onUIRender once
  // Application::run() begins driving frames.
  app.application.addElement(app.appElement);
  app.application.addElement(app.loggerElement);

  app.application.setVsync(app.appInfo.vSync);
  s_runningElement = app.appElement.get();
  try
  {
    app.application.run();
  }
  catch(const std::exception& e)
  {
    // Nothing above this frame would log it: an exception escaping the main
    // loop terminates the process before anyone can say why.
    fatalerrorlog::fatal(("uncaught exception in the main loop: " + std::string(e.what())).c_str());
  }
  s_runningElement = nullptr;
}

// Step 7: ordered teardown (application.deinit -> NGX -> vkContext), then the
// streamed camera recording is closed.
void teardownApp(RunApp& app)
{
  // Shutdown order is load-bearing. application.deinit() drives
  // ForestElement::onDetach -> Renderer::deinit, which releases DLSS-RR
  // through the still-loaded SL interposer (so the NGX feature handle is
  // recognized). Only after that is the app-level NgxContext torn down.
  // Streamline itself is released inside Renderer::deinit and must NOT
  // FreeLibrary the interposer DLL because the surrounding deinit chain still
  // calls patched Vulkan thunks.
  app.application.deinit();

  if(app.ngxInitialized)
  {
    // After slShutdown ran inside the renderer deinit, NGX's global refcount
    // is already zero. NgxContext::deinit treats NotInitialized as a soft
    // success so we don't spam a misleading "NGX Error:" on exit.
    app.ngxContext.deinit();
  }

  app.vkContext.deinit();

  Renderer& renderer = app.appElement->m_renderer;
  if(renderer.isRecordingCamera())
  {
    if(renderer.recording().m_recordingWriteFailed)
      LOGE("====== RECORDING FAILED after %llu frames ======\n",
           static_cast<unsigned long long>(renderer.recording().m_recordedFrames));
    else
      LOGI("====== RECORDING FINISHED (%llu frames) ======\n", static_cast<unsigned long long>(renderer.recording().m_recordedFrames));
    renderer.recording().endRecording();
  }
}

// Top-level orchestrator.  Walks the seven steps above in order and
// returns the first non-zero exit code (or 0 on a clean run).
int32_t runApplication(int32_t argc, char** argv)
{
  // Start the clock for the "Startup complete" line ForestElement logs when
  // the loader finishes; time spent in the config dialog is excluded (see
  // promptForForestConfig).
  LoadingScreen::markStartupBegin();

  // FOREST_VERBOSE=1 drops the log floor to eDEBUG and turns on nvvk's own
  // context chatter (enabled instance/device extension lists). The LOGD lines
  // around the Streamline requirement query and the NGX extension query are
  // the only record of what the SDKs asked us to enable, so without this a
  // requirement mismatch is invisible.
  if(app_common::envFlagSet("FOREST_VERBOSE"))
  {
    nvutils::Logger::getInstance().setMinimumLogLevel(nvutils::Logger::eDEBUG);
  }

  // Before anything that can fail: from here on an uncaught exception or an
  // abort() on any thread is named in the log instead of ending the process
  // silently.
  fatalerrorlog::install();
  s_mainThreadId = std::this_thread::get_id();
  nvvk::CheckError::getInstance().setCallbackFunction(onVulkanCheckFailure);

  // Bring GLFW up first: nvapp::Application::init queries the monitors to
  // restore the saved window geometry before its own glfwInit(), which is a
  // no-op on an initialized library. Application::deinit() owns glfwTerminate().
  if(glfwInit() != GLFW_TRUE)
  {
    LOGE("Failed to initialize GLFW\n");
    return 1;
  }

  RunApp app;

  // Capture logs before any initialization starts. The loading overlay remains
  // visible during staged startup; the logger element takes over as the
  // interactive log window once the loader has finished.
  app.loggerElement = std::make_shared<UiGatedLogger>(false, [&app]() {
    return !app.appElement || app.appElement->isLoading() || app.appElement->isUiHiddenForFullscreen();
  });
  app.loggerElement->setLevelFilter(nvapp::ElementLogger::eBitAll);
  std::weak_ptr<UiGatedLogger> weakLogger = app.loggerElement;
  // Clears the callback on every return path: it reaches the LoadingScreen
  // singleton, which a log line during static destruction must not touch.
  struct LogCallbackReset
  {
    ~LogCallbackReset() { nvutils::Logger::getInstance().setLogCallback(nullptr); }
  } logCallbackReset;
  LoadingScreen::installLogCallback([weakLogger](nvutils::Logger::LogLevel level, const std::string& message) {
    if(std::shared_ptr<UiGatedLogger> logger = weakLogger.lock())
    {
      logger->enqueue(level, message);
    }
  });

  // Select CLI or bundled configuration, or defer the no-argument chooser until the window is painted.
  if(int32_t rc = parseCommandLineAndLoadConfig(argc, argv, app, std::nullopt); rc != 0)
    return rc;
  if(app.helpRequested)
    return 0;

  {
    // No window exists until Application::init inside
    // initApplicationStreamlineAndNgx, so every phase here is timed. Named
    // ScopedTimers rather than SCOPED_TIMER: two nested uses of that macro
    // collide (its local is literally "scopedTimer__LINE__", C4456). Named for
    // launch: on the interactive path the config is chosen later.
    nvutils::ScopedTimer startupTimer("Startup: device, window and SDK bring-up");
    {
      nvutils::ScopedTimer extensionTimer("Vulkan extension/feature setup");
      if(!prepareVulkanInitInfo(app))
        return 1;
    }

    if(int32_t rc = initVulkanContext(app); rc != 0)
      return rc;

    if(!initApplicationStreamlineAndNgx(app))
    {
      teardownFailedInit(app);
      return 1;
    }
  }

  if(app.deferredConfigDialog)
  {
    // The window now exists but has not been painted yet.  ForestElement
    // paints the splash on its kickoff frame and calls this back on the
    // NEXT frame, so by the time the modal dialog goes up the splash is
    // genuinely on screen behind it.  Everything the config feeds --
    // renderer fields, UI parameters, vSync -- is applied here, before
    // ForestElement is allowed to start the staged loader.
    //
    // Capturing `app` by reference is safe: the callback only fires from
    // inside registerElementsAndRun's Application::run(), which is a
    // deeper frame of this same function.
    app.appElement->setConfigChooser([&app]() -> bool {
      const std::optional<std::filesystem::path> chosen = promptForForestConfig(app.application.getWindowHandle());
      if(!chosen.has_value())
        return false;  // canceled: ForestElement closes the app

      // A failed load is not a cancel: request exit code 1 with the real
      // reason first, so ForestElement's "canceled" request is ignored.
      // Parameters were registered and parsed on the first pass; this pass
      // only loads the chosen config, so it needs no arguments.
      if(parseCommandLineAndLoadConfig(0, nullptr, app, chosen) != 0)
      {
        app.appElement->m_renderer.requestExit(1, "the chosen forest configuration could not be loaded");
        return false;
      }

      // The swapchain and the Streamline / NGX identity were created before
      // the dialog, from the defaults.
      const appconfig::ConfigValues& chosenValues = app.appConfig->values();
      if(chosenValues.hdrOutput)
      {
        LOGW("The chosen config sets \"hdr\", which only applies when the .nvforest is passed on the command line.\n");
      }
      if(chosenValues.streamline.applicationId != 0 || !chosenValues.streamline.projectId.empty())
      {
        LOGW(
            "The chosen config sets the Streamline application / project ID, which only applies when the .nvforest is "
            "passed on the command line.\n");
      }

      app.appConfig->applyUiParameters(*app.appElement);
      if(!configureRendererFromConfig(app))
      {
        app.appElement->m_renderer.requestExit(1, "the chosen forest configuration is not usable");
        return false;
      }
      // vSync is a config value, and registerElementsAndRun already applied
      // the default before run() started; re-apply now that we know what the
      // config actually asked for.
      app.application.setVsync(app.appInfo.vSync);
      return true;
    });
  }
  else if(!configureRendererFromConfig(app))
  {
    // ForestElement is never attached, so its onDetach cannot shut Streamline
    // down; with no device yet, Renderer::deinit does only that.
    app.appElement->m_renderer.deinit();
    teardownApp(app);
    return 1;
  }
  registerElementsAndRun(app);

  // Read the requested exit code before teardown: a run that ended by asking
  // the app to close -- playback finishing, or an init stage giving up on
  // unsupported hardware -- reports its status here rather than calling exit()
  // from the render loop or the loader worker, which would skip this whole
  // teardown and crash in NGX; see Renderer::requestExit.
  int32_t exitCode = app.appElement ? app.appElement->m_renderer.m_exitCode : 0;
  // A headless run without its vegetation is not a valid benchmark.
  if(exitCode == 0 && app.appInfo.headless && app.appElement && app.appElement->m_renderer.m_forestInitFailed)
  {
    LOGE("Forest initialization failed during this headless run (exit code 4)\n");
    exitCode = 4;
  }

  teardownApp(app);

  // The teardown finalizes the video: a headless --videocapture run that did
  // not produce a complete one fails.
  if(exitCode == 0 && app.appInfo.headless && !app.videoCapturePath.empty() && app.appElement
     && (app.appElement->m_autoVideoCaptureFailed || app.appElement->m_videoCaptureSystem.capture.writeFailed()))
  {
    LOGE("Video capture failed during this headless run (exit code 1)\n");
    exitCode = 1;
  }

  return exitCode;
}

}  // namespace

int32_t main(int32_t argc, char** argv)
{
  return runApplication(argc, argv);
}
