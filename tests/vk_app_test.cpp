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

// nvapp::Application smoke test: one element logs its callbacks while the
// application runs 5 headless frames, then 30 windowed frames (closing itself
// from the element on the 30th) with a screenshot taken along the way.

// The VMA implementation lives in the application's renderer.cpp; the test
// carries its own copy.
#define VMA_IMPLEMENTATION

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <volk.h>

#include <imgui/imgui.h>
#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>
#include <nvvk/barriers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/context.hpp>
#include <nvvk/default_structs.hpp>
#include <nvvk/resource_allocator.hpp>
#include <nvvk/validation_settings.hpp>
#include <nvapp/application.hpp>
#include <nvapp/imgui_texture.hpp>

#include "fatal_error_log.hpp"

namespace {

// LOGE calls, including the validation layer's error messages, fail the run.
std::atomic<int> g_loggedErrors{0};

struct TestElement : nvapp::IAppElement
{
  nvvk::ResourceAllocator* alloc{nullptr};
  uint32_t                 closeAtFrame{0};  // 0: never
  std::filesystem::path    screenshot;       // taken at frame 5 when set
  nvapp::Application*      app{nullptr};
  nvvk::Image              image;
  nvapp::ImTexture         texture;
  uint32_t                 renderCount{0};
  uint32_t                 uiCount{0};
  uint32_t                 resizeCount{0};
  bool                     lastHeadless{false};

  void onAttach(nvapp::Application* a) override
  {
    app = a;
    LOGI("onAttach\n");
    VkImageCreateInfo info = DEFAULT_VkImageCreateInfo;
    info.format            = VK_FORMAT_R8G8B8A8_UNORM;
    info.extent            = {64, 64, 1};
    info.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageViewCreateInfo viewInfo = DEFAULT_VkImageViewCreateInfo;
    viewInfo.format                = info.format;
    NVVK_CHECK(alloc->createImage(image, info, viewInfo));
    VkCommandBuffer cmd = app->createTempCmdBuffer();
    nvvk::cmdImageMemoryBarrier(cmd, image, {.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
    app->submitAndWaitTempCmdBuffer(cmd);
    texture.init(image.descriptor.imageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  }
  void onDetach() override
  {
    LOGI("onDetach (render %u, ui %u, resize %u)\n", renderCount, uiCount, resizeCount);
    vkDeviceWaitIdle(app->getDevice());
    texture.deinit();
    alloc->destroyImage(image);
  }
  void onResize(VkCommandBuffer, const VkExtent2D& size) override
  {
    resizeCount++;
    LOGI("onResize %u x %u\n", size.width, size.height);
  }
  void onUIMenu() override
  {
    if(ImGui::BeginMenu("Test"))
    {
      ImGui::MenuItem("Item");
      ImGui::EndMenu();
    }
  }
  void onUIRender() override
  {
    uiCount++;
    ImGui::Begin("Settings");
    ImGui::Text("Frame %u", renderCount);
    ImGui::End();
    ImGui::Begin("Viewport");
    ImGui::Image(texture, ImVec2(64, 64));
    ImGui::End();
  }
  void onPreRender() override { LOGI("onPreRender frame %u\n", renderCount); }
  void onRender(VkCommandBuffer cmd) override
  {
    const uint32_t frame = renderCount++;
    // Pretend to write the preview image, then hand it back to ImGui in the
    // layout its descriptor was created with.
    nvvk::cmdImageMemoryBarrier(cmd, image, {.newLayout = VK_IMAGE_LAYOUT_GENERAL});
    nvvk::cmdImageMemoryBarrier(cmd, image, {.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
    if(!screenshot.empty() && frame == 5)
    {
      app->requestScreenShot(screenshot);
    }
    if(closeAtFrame != 0 && frame + 1 >= closeAtFrame)
    {
      LOGI("close() from frame %u\n", frame);
      app->close();
    }
  }
  void onLastHeadlessFrame() override
  {
    lastHeadless = true;
    LOGI("onLastHeadlessFrame\n");
  }
};

bool runOnce(nvvk::Context& ctx, nvvk::ResourceAllocator& alloc, bool headless)
{
  // Designated initializers, as the samples write them: the fields are direct members.
  nvapp::ApplicationCreateInfo info{.name                    = headless ? "vk_app_test (headless)" : "vk_app_test",
                                    .instance                = ctx.getInstance(),
                                    .device                  = ctx.getDevice(),
                                    .physicalDevice          = ctx.getPhysicalDevice(),
                                    .queues                  = ctx.getQueueInfos(),
                                    .windowSize              = {800, 600},
                                    .vSync                   = false,
                                    .persistSettings         = false,
                                    .headless                = headless,
                                    .headlessFrameCount      = 5,
                                    .preferredFramesInFlight = 2};

  auto element          = std::make_shared<TestElement>();
  element->alloc        = &alloc;
  element->closeAtFrame = headless ? 0 : 30;
  if(!headless)
  {
    element->screenshot = std::filesystem::temp_directory_path() / "vk_app_test.png";
    std::error_code ec;
    std::filesystem::remove(element->screenshot, ec);
  }

  nvapp::Application app;
  if(app.init(info) != VK_SUCCESS)
  {
    LOGE("Application init failed\n");
    return false;
  }
  app.addElement(element);
  app.run();

  bool ok = true;
  if(headless)
  {
    ok = element->renderCount == 5 && element->lastHeadless && element->resizeCount >= 1;
    if(!ok)
    {
      LOGE("headless: expected 5 rendered frames, got %u (last-frame callback %d)\n", element->renderCount,
           int(element->lastHeadless));
    }
  }
  else
  {
    ok = element->renderCount == 30 && element->resizeCount >= 1;
    if(!ok)
    {
      LOGE("windowed: expected 30 rendered frames, got %u\n", element->renderCount);
    }
    if(!std::filesystem::exists(element->screenshot))
    {
      LOGE("windowed: screenshot %s was not written\n", element->screenshot.string().c_str());
      ok = false;
    }
  }

  app.deinit();
  return ok;
}

std::optional<VkLayerProperties> findInstanceLayer(const char* layerName)
{
  if(volkInitialize() != VK_SUCCESS)
    return std::nullopt;
  uint32_t count = 0;
  if(vkEnumerateInstanceLayerProperties(&count, nullptr) != VK_SUCCESS || count == 0)
    return std::nullopt;
  std::vector<VkLayerProperties> layers(count);
  if(vkEnumerateInstanceLayerProperties(&count, layers.data()) != VK_SUCCESS)
    return std::nullopt;
  for(const VkLayerProperties& layer : layers)
  {
    if(std::strcmp(layer.layerName, layerName) == 0)
      return layer;
  }
  return std::nullopt;
}

}  // namespace

// nvgui caches the default ImFont* in a global, so a second ImGui context in
// the same process dereferences a stale font. The headless pass therefore
// runs in a child process (--headless); the parent runs the windowed pass.
int main(int argc, char** argv)
{
  // Logs a symbolized stack if the application crashes.
  fatalerrorlog::install();
  setvbuf(stdout, nullptr, _IONBF, 0);
  setvbuf(stderr, nullptr, _IONBF, 0);
  const bool headless = argc > 1 && std::string(argv[1]) == "--headless";
  nvutils::Logger::getInstance().setLogCallback([](nvutils::Logger::LogLevel level, const std::string&) {
    if(level == nvutils::Logger::LogLevel::eERROR)
      g_loggedErrors++;
  });
  bool childOk = true;
  if(!headless)
  {
    // std::system runs cmd /c, which strips the outer quotes of a line that holds
    // special characters; wrapping the whole command keeps the path quoted.
    const std::string command = "\"\"" + nvutils::getExecutablePath().string() + "\" --headless\"";
    childOk                   = std::system(command.c_str()) == 0;
    if(!childOk)
    {
      LOGE("headless child process failed\n");
    }
  }

  nvvk::ValidationSettings validation{};
  nvvk::ContextInitInfo    ctxInfo{};
  ctxInfo.applicationName    = "vk_app_test";
  ctxInfo.verbose            = false;
  ctxInfo.instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
  if(!headless)
  {
    nvvk::addSurfaceExtensions(ctxInfo.instanceExtensions, &ctxInfo.deviceExtensions);
  }
  if(findInstanceLayer("VK_LAYER_KHRONOS_validation").has_value())
  {
    validation.setPreset(nvvk::ValidationSettings::LayerPresets::eStandard);
    validation.printf_to_stdout    = VK_TRUE;
    validation.unique_handles      = VK_FALSE;
    ctxInfo.enableValidationLayers = true;
    ctxInfo.instanceCreateInfoExt  = validation.buildPNextChain();
  }
  else
  {
    ctxInfo.enableValidationLayers = false;
  }

  nvvk::Context ctx;
  if(ctx.init(ctxInfo) != VK_SUCCESS)
  {
    LOGE("Context init failed\n");
    return 1;
  }
  nvvk::ResourceAllocator alloc;
  {
    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.flags            = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    allocatorInfo.physicalDevice   = ctx.getPhysicalDevice();
    allocatorInfo.device           = ctx.getDevice();
    allocatorInfo.instance         = ctx.getInstance();
    allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_4;
    NVVK_CHECK(alloc.init(allocatorInfo));
  }

  bool ok = runOnce(ctx, alloc, headless) && childOk;

  alloc.deinit();
  ctx.deinit();

  if(g_loggedErrors != 0)
  {
    LOGI("%d error(s) logged (validation layers or application)\n", g_loggedErrors.load());
    ok = false;
  }

  LOGI("vk_app_test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
