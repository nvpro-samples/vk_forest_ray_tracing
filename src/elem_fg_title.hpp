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

// FG-aware drop-in replacement for nvapp::ElementDefaultWindowTitle.
//
// Shows what the default window-title element shows (executable name, viewport
// size, per-second FPS / frametime) and additionally the Streamline DLSS-G
// frame multiplier when one is reported. The element does not depend on
// Streamline directly; the caller injects a getter returning the most recent
// value of `numFramesActuallyPresented`, so this header stays free of SL types
// and compiles in non-FG builds (where the getter returns 1 and the title
// falls back to the default formatting).

#pragma once

#include <functional>
#include <string>

#include <nvapp/application.hpp>

namespace forest_app {

// Default getter used when the caller does not supply one: keeps the title
// element at multiplier == 1, i.e. behaviorally identical to
// nvapp::ElementDefaultWindowTitle.
inline uint32_t identityPresentMultiplier()
{
  return 1u;
}

class ElementFgWindowTitle : public nvapp::IAppElement
{
public:
  using PresentMultiplierGetter = std::function<uint32_t()>;

  // `getPresentMultiplier`, when callable, must return the number of frames
  // actually presented per render call as reported by Streamline (i.e.
  // `FrameGenerationState::numFramesActuallyPresented`). 1 means
  // pass-through / FG off. Larger values mean FG is generating frames.
  ElementFgWindowTitle(std::string prefix = {}, std::string suffix = {}, PresentMultiplierGetter getPresentMultiplier = &identityPresentMultiplier);

  void onAttach(nvapp::Application* app) override;
  void onUIRender() override;

private:
  nvapp::Application*     m_app{nullptr};
  float                   m_dirtyTimer{0.0f};
  std::string             m_prefix;
  std::string             m_suffix;
  PresentMultiplierGetter m_getPresentMultiplier;
};

}  // namespace forest_app
