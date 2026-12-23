# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.22...3.31)
project(vk_forest_ray_tracing VERSION 2.0 LANGUAGES C CXX)

# The application uses C++20 (designated initializers, std::span); nvpro_core2
# requires the same standard.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT WIN32)
  message(FATAL_ERROR "vk_forest_ray_tracing requires Windows for its external-memory and Streamline integration.")
endif()

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "The forest sample requires a 64-bit toolchain. Select an x64 or ARM64 compiler or generator platform.")
endif()

# Fail before downloading SDKs when a source archive lacks required submodules.
foreach(_required_file
    external/LASzip/CMakeLists.txt
    external/tinyxml2/tinyxml2.cpp
    external/cereal/include/cereal/cereal.hpp
    external/eigen/Eigen/Core)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_required_file}")
    message(FATAL_ERROR
      "Missing ${_required_file}. From the repository root, run "
      "`git submodule update --init --recursive`, then configure again.")
  endif()
endforeach()

option(USE_STREAMLINE_FG "Enable NVIDIA Streamline DLSS Frame Generation integration" ON)
option(VKFOREST_ENABLE_AUDIO "Build the audio subsystem (miniaudio playback, procedural drives)" ON)
option(VKFOREST_BUILD_BACKEND_TEST "Build the test executables found under tests/" ON)
set(STREAMLINE_SDK_ROOT "" CACHE PATH "Path to NVIDIA Streamline SDK root")

# Add the cmake folder to the module path
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
set(NVPRO2_ENABLE_nvslang TRUE)
find_package(NvproCore2 REQUIRED)

#------------------------------------------------------------------------------------------------------------------------------
# The target (and executable) is named after the checkout folder.
get_filename_component(PROJECT_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)

#------------------------------------------------------------------------------
# Application sources, grouped per module so Visual Studio's Solution Explorer
# reflects the on-disk folder layout under src/. Explicit lists (no file(GLOB))
# so that adding or moving a file is a deliberate edit and CMake regenerates
# reliably.
#
# Folder/group mapping:
#   src/                       -> "app"        (entry point, config, UI, app state)
#   src/forest/                -> "forest"     (incl. plant_lod/ as a subgroup)
#   src/terrain/               -> "terrain"
#   src/scene/                 -> "scene"      (materials, lights, wind, aircraft, scattered objects)
#   src/postprocess/           -> "postprocess"
#   src/renderer/              -> "renderer"
#   src/input/                 -> "input"
#   src/audio/                 -> "audio"
#   src/auxiliary/             -> "auxiliary"  (capture / upscale / video capture)
# 'auxiliary' is spelled out instead of 'aux' because AUX is a reserved
# DOS device name on Windows, which makes git refuse to track the path.
#------------------------------------------------------------------------------
set(APP_SOURCES
  src/main.cpp
  src/app_config.cpp            src/app_config.hpp
  src/app_resources.cpp         src/app_resources.hpp        src/app_resources.h
  src/camera_path.cpp           src/camera_path.hpp
  src/fatal_error_log.cpp       src/fatal_error_log.hpp
  src/elem_fg_title.cpp         src/elem_fg_title.hpp
  src/project_identity.hpp
  src/forest_element.cpp        src/forest_element.hpp
  src/loading_screen.cpp        src/loading_screen.hpp
  src/app_common.hpp
  src/app_ui.hpp
  src/app_ui_advanced.cpp
  src/app_ui_file_dialog.cpp   src/app_ui_file_dialog.hpp
  src/app_ui_basic.cpp
  src/app_ui_frame.cpp
  src/app_ui_keybinds.cpp
)

set(FOREST_SOURCES
  src/forest/forest_generator.cpp               src/forest/forest_generator.hpp
  src/forest/forest_generator_cache.cpp
  src/forest/forest_loader.cpp                  src/forest/forest_loader.hpp
  src/forest/forest_loader_speedtree_xml.cpp
  src/forest/forest_lod_config.h
  src/forest/mesh_normals.hpp
  src/forest/forest_vk.cpp                      src/forest/forest_vk.hpp
  src/forest/forest_vk_accel.cpp
  src/forest/forest_vk_clusters.cpp
  src/forest/forest_vk_init.cpp
  src/forest/forest_vk_pipelines.cpp
  src/forest/forest_vk_write_instances.cpp
)

set(FOREST_PLANT_LOD_SOURCES
  src/forest/plant_lod/plant_lod_types.hpp
  src/forest/plant_lod/plant_lod_internal.hpp
  src/forest/plant_lod/plant_lod_bone_fit.cpp
  src/forest/plant_lod/plant_lod_omm_proxy.cpp
  src/forest/plant_lod/plant_lod_bake.cpp
)

set(TERRAIN_SOURCES
  src/terrain/terrain_generator.cpp              src/terrain/terrain_generator.hpp
  src/terrain/terrain_loader.hpp
  src/terrain/terrain_loader_laz.cpp
  src/terrain/terrain_loader_maps.cpp
  src/terrain/terrain_tessellation_table_vk.cpp  src/terrain/terrain_tessellation_table_vk.hpp
  src/terrain/terrain_tessellation_table_raw.hpp
  src/terrain/terrain_texture_baker.cpp          src/terrain/terrain_texture_baker.hpp
  src/terrain/terrain_vk.cpp                     src/terrain/terrain_vk.hpp
  src/terrain/terrain_vk_maps.cpp
  src/terrain/terrain_water_bake.cpp
)

# Everything that populates the world -- materials, lights, wind, aircraft,
# scattered objects -- both the loaders and their Vulkan glue.
set(SCENE_SOURCES
  src/scene/scene.hpp
  src/scene/accel_buildinfo.cpp                src/scene/accel_buildinfo.hpp
  src/scene/accel_compaction.hpp
  src/scene/cache_stream.hpp
  src/scene/worker_threads.hpp
  src/scene/scene_vk.cpp                       src/scene/scene_vk.hpp
  src/scene/scene_vk_textures.cpp
  src/scene/scattered_objects_loader.cpp       src/scene/scattered_objects_loader.hpp
  src/scene/scattered_objects_vk.cpp           src/scene/scattered_objects_vk.hpp
  src/scene/gltf_loader.cpp                    src/scene/gltf_loader.hpp
  src/scene/tinygltf_impl.cpp
  src/scene/noise_texture.cpp                  src/scene/noise_texture.hpp
  src/scene/light_generator.cpp                src/scene/light_generator.hpp
  src/scene/light_vk.cpp                       src/scene/light_vk.hpp
  src/scene/wind_vk.cpp                        src/scene/wind_vk.hpp
  src/scene/player_wake.cpp                    src/scene/player_wake.hpp
  src/scene/aircraft.cpp                       src/scene/aircraft.hpp
  src/scene/aircraft_vk.cpp                    src/scene/aircraft_vk.hpp
)

# Post-process chain: fog ray-march, DLSS guide cleanup, DLSS, compositing and
# P010 packing.
set(POSTPROCESS_SOURCES
  src/postprocess/postprocess.hpp
  src/postprocess/fog_ray_march.cpp      src/postprocess/fog_ray_march.hpp
  src/postprocess/compositing.cpp        src/postprocess/compositing.hpp
  src/postprocess/guide_cleanup.cpp      src/postprocess/guide_cleanup.hpp
  src/postprocess/p010_encode.cpp        src/postprocess/p010_encode.hpp
  src/postprocess/dlss.cpp               src/postprocess/dlss.hpp
)

# The renderer module: the top-level Renderer class, the RenderSubsystems
# aggregator, every per-stage Vulkan helper, the shared Resources and the
# TLAS/PTLAS infrastructure.
set(RENDERER_SOURCES
  src/renderer/renderer.cpp                 src/renderer/renderer.hpp
  src/renderer/renderer_settings.hpp
  src/renderer/renderer_pipelines.cpp
  src/renderer/renderer_scene.cpp
  src/renderer/render_subsystems.hpp
  src/renderer/sky_env_map.cpp              src/renderer/sky_env_map.hpp
  src/renderer/g_buffer.cpp                 src/renderer/g_buffer.hpp
  src/renderer/acceleration_structures.cpp  src/renderer/acceleration_structures.hpp
  src/renderer/ray_tracing_pipeline.cpp     src/renderer/ray_tracing_pipeline.hpp
  src/renderer/player_probe.cpp             src/renderer/player_probe.hpp
  src/renderer/aircraft_probe.cpp           src/renderer/aircraft_probe.hpp
  src/renderer/shader_hit_groups.hpp
  src/renderer/accel_tlas.cpp               src/renderer/accel_tlas.hpp
  src/renderer/accel_partitioned.hpp
  src/renderer/resources.cpp                src/renderer/resources.hpp
  src/renderer/resource_heap_manager.cpp    src/renderer/resource_heap_manager.hpp
)

set(INPUT_SOURCES
  src/input/input_gamepad.cpp          src/input/input_gamepad.hpp
  src/input/input_mouse_keyboard.cpp   src/input/input_mouse_keyboard.hpp
  src/input/input_player.cpp           src/input/input_player.hpp
  src/input/input_system.hpp
)

# 'audio' = miniaudio device/voice management + the procedural ion drive.
# audio_miniaudio_impl.cpp is the single TU that compiles the miniaudio
# single-header library (a submodule); see the comment at its top.
# The two headers are always listed: app_config embeds audio::Settings and
# parses the audio section either way, so a scene config round-trips unchanged
# in a build without audio. The sources, and the miniaudio submodule they
# need, are conditional; the call sites carry matching VKFOREST_ENABLE_AUDIO
# guards.
set(AUDIO_SOURCES
  src/audio/audio_settings.hpp
  src/audio/audio_system.hpp
)
if(VKFOREST_ENABLE_AUDIO)
  list(APPEND AUDIO_SOURCES
    src/audio/audio_system.cpp
    src/audio/audio_ion_drive.cpp         src/audio/audio_ion_drive.hpp
    src/audio/audio_miniaudio_impl.cpp
  )
endif()

# 'auxiliary' = capture (recording + video) + upscale (DLSS + Streamline) +
# the video capture orchestrator + the benchmark mode. Spelled out because AUX is a reserved DOS
# device name on Windows and cannot be used as a folder path under git.
set(AUXILIARY_SOURCES
  src/auxiliary/bench_mode.cpp            src/auxiliary/bench_mode.hpp
  src/auxiliary/capture_image.cpp     src/auxiliary/capture_image.hpp
  src/auxiliary/capture_recording.cpp     src/auxiliary/capture_recording.hpp
  src/auxiliary/capture_video.cpp         src/auxiliary/capture_video.hpp
  src/auxiliary/upscale_dlss.cpp          src/auxiliary/upscale_dlss.hpp
  src/auxiliary/upscale_streamline.cpp    src/auxiliary/upscale_streamline.hpp
  src/auxiliary/video_capture_system.cpp  src/auxiliary/video_capture_system.hpp
)

set(EXE_SOURCES
  ${APP_SOURCES}
  ${FOREST_SOURCES}
  ${FOREST_PLANT_LOD_SOURCES}
  ${TERRAIN_SOURCES}
  ${SCENE_SOURCES}
  ${POSTPROCESS_SOURCES}
  ${RENDERER_SOURCES}
  ${INPUT_SOURCES}
  ${AUDIO_SOURCES}
  ${AUXILIARY_SOURCES}
)

# Vendored third-party translation units compiled into the exe target
file(GLOB TINYXML2_SOURCES    "${CMAKE_CURRENT_SOURCE_DIR}/external/tinyxml2/tinyxml2.cpp")
# nvpro_core2 may live outside this tree (see cmake/FindNvproCore2.cmake), so its
# third-party sources are addressed through the root the finder resolved.
set(TINYEXR_SOURCES           "${NvproCore2_ROOT}/nvpro_core2/third_party/basis_universal/encoder/3rdparty/tinyexr.cpp")

# Solution Explorer grouping (one group per top-level src/ folder).
source_group("app"                  FILES ${APP_SOURCES})
source_group("forest"               FILES ${FOREST_SOURCES})
source_group("forest/plant_lod"     FILES ${FOREST_PLANT_LOD_SOURCES})
source_group("terrain"              FILES ${TERRAIN_SOURCES})
source_group("scene"                FILES ${SCENE_SOURCES})
source_group("postprocess"          FILES ${POSTPROCESS_SOURCES})
source_group("renderer"             FILES ${RENDERER_SOURCES})
source_group("input"                FILES ${INPUT_SOURCES})
source_group("audio"                FILES ${AUDIO_SOURCES})
source_group("auxiliary"            FILES ${AUXILIARY_SOURCES})
source_group("external/tinyXML2"      FILES ${TINYXML2_SOURCES})
source_group("external/tinyEXR"       FILES ${TINYEXR_SOURCES})

#------------------------------------------------------------------------------------------------------------------------------
# Add LASzip as a subdirectory
set(LASZIP_BUILD_STATIC ON CACHE INTERNAL "Build LASzip as static library")

# Save current warning flags
if(MSVC)
    set(SAVED_CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W0")
else()
    set(SAVED_CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -w")
endif()

# LASzip requests cmake_minimum_required(VERSION 2.8.11), which CMake 4.x
# rejects; substitute a supported range while its subdirectory is processed.
# Defined once: redefining it would make _cmake_minimum_required recurse.
function(cmake_minimum_required)
    if(_VKFOREST_LASZIP_POLICY_RANGE)
        _cmake_minimum_required(VERSION 3.5...3.31)
    else()
        _cmake_minimum_required(${ARGV})
    endif()
endfunction()

# Suppress CMake warnings for LASzip; the user's settings are restored below.
set(_SAVED_CMAKE_WARN_DEPRECATED "$CACHE{CMAKE_WARN_DEPRECATED}")
set(_SAVED_CMAKE_SUPPRESS_DEVELOPER_WARNINGS "$CACHE{CMAKE_SUPPRESS_DEVELOPER_WARNINGS}")
set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS ON CACHE BOOL "" FORCE)

# Set policies to avoid warnings
cmake_policy(PUSH)
cmake_policy(SET CMP0048 NEW)  # project() command manages VERSION variables
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)  # Set download timestamp
endif()

set(_VKFOREST_LASZIP_POLICY_RANGE ON)
add_subdirectory(external/LASzip EXCLUDE_FROM_ALL)
unset(_VKFOREST_LASZIP_POLICY_RANGE)

# Restore policies
cmake_policy(POP)

# Restore warning settings
foreach(_var CMAKE_WARN_DEPRECATED CMAKE_SUPPRESS_DEVELOPER_WARNINGS)
    if(_SAVED_${_var} STREQUAL "")
        unset(${_var} CACHE)
    else()
        set(${_var} "${_SAVED_${_var}}" CACHE BOOL "" FORCE)
    endif()
endforeach()
set(CMAKE_CXX_FLAGS "${SAVED_CMAKE_CXX_FLAGS}")

# Third-party code: silence its warnings and keep its per-configuration
# outputs apart.
if(TARGET laszip3)
    if(MSVC)
        target_compile_options(laszip3 PRIVATE /W0)
    else()
        target_compile_options(laszip3 PRIVATE -w)
    endif()

    if(WIN32)
        set_target_properties(laszip3 PROPERTIES
            ARCHIVE_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/external/LASzip/lib/Debug"
            ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/external/LASzip/lib/Release"
            ARCHIVE_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_BINARY_DIR}/external/LASzip/lib/RelWithDebInfo"
            ARCHIVE_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_BINARY_DIR}/external/LASzip/lib/MinSizeRel"
            LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/external/LASzip/bin/Debug"
            LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/external/LASzip/bin/Release"
            LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_BINARY_DIR}/external/LASzip/bin/RelWithDebInfo"
            LIBRARY_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_BINARY_DIR}/external/LASzip/bin/MinSizeRel"
            RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/external/LASzip/bin/Debug"
            RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/external/LASzip/bin/Release"
            RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_BINARY_DIR}/external/LASzip/bin/RelWithDebInfo"
            RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_BINARY_DIR}/external/LASzip/bin/MinSizeRel"
        )
    endif()
endif()

#------------------------------------------------------------------------------------------------------------------------------
# ommlod library. enable_testing() here lets `ctest` from the build root find its unit test.
enable_testing()
option(OMMLOD_BUILD_TESTS "Build the ommlod unit tests" ON)
add_subdirectory(libs/ommlod)

# Packaging checks need Python, but building the application does not.
find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_package.py")
  add_test(NAME package_test
    COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover
            -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p test_package.py -v)
  set_tests_properties(package_test PROPERTIES LABELS cpu TIMEOUT 60)
endif()

# Screenshot encoding and file replacement use no GPU or scene content.
if(VKFOREST_BUILD_BACKEND_TEST AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/capture_image_test.cpp")
  add_executable(capture_image_test tests/capture_image_test.cpp src/auxiliary/capture_image.cpp)
  target_link_libraries(capture_image_test PRIVATE nvpro2::nvutils)
  target_include_directories(capture_image_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${NvproCore2_ROOT}/nvpro_core2/third_party
    ${NvproCore2_ROOT}/nvpro_core2/third_party/zstd/lib)
  set_target_properties(capture_image_test PROPERTIES FOLDER "tests")
  add_test(NAME capture_image_test COMMAND capture_image_test)
  set_tests_properties(capture_image_test PROPERTIES LABELS cpu TIMEOUT 30)
endif()

# The audio system on a miniaudio engine without a device: scenarios rendered
# offline and measured (clipping, fades, envelopes, hand-overs).
if(VKFOREST_BUILD_BACKEND_TEST AND VKFOREST_ENABLE_AUDIO AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/audio_offline_test.cpp")
  add_executable(audio_offline_test tests/audio_offline_test.cpp
    src/audio/audio_system.cpp src/audio/audio_ion_drive.cpp src/audio/audio_miniaudio_impl.cpp)
  target_link_libraries(audio_offline_test PRIVATE nvpro2::nvutils)
  target_include_directories(audio_offline_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src/audio)
  target_include_directories(audio_offline_test SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external/miniaudio)
  target_compile_definitions(audio_offline_test PRIVATE VKFOREST_ENABLE_AUDIO=1)
  set_target_properties(audio_offline_test PROPERTIES FOLDER "tests")
  add_test(NAME audio_offline_test COMMAND audio_offline_test)
  set_tests_properties(audio_offline_test PROPERTIES LABELS cpu TIMEOUT 120)
endif()

#------------------------------------------------------------------------------------------------------------------------------
# Test executables, built when tests/ is present. They run without scene
# content and find the shaders through absolute source paths; the shared DLLs
# are copied next to them like the application's.
#
# Backend: device bring-up, buffers, images, the descriptor heap, a
# runtime-compiled compute shader, cluster builds and a BLAS / TLAS /
# vkCmdTraceRaysKHR round trip. The compile-only header shaders under
# tests/shaders go through compile_glsl, so a broken shared header fails the build.
if(VKFOREST_BUILD_BACKEND_TEST AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vk_backend_test.cpp")
  set(VKFOREST_TEST_LIBS nvpro2::nvapp nvpro2::nvgui nvpro2::nvutils nvpro2::nvvk nvpro2::nvvkglsl)
  set(VKFOREST_TEST_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/renderer
    ${CMAKE_CURRENT_SOURCE_DIR}/external/cereal/include
  )

  file(GLOB VKFOREST_TEST_SHADER_GLSL CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/*.glsl")
  file(GLOB VKFOREST_TEST_SHADER_H    CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/*.h")
  compile_glsl(
    "${VKFOREST_TEST_SHADER_GLSL}"
    "${CMAKE_BINARY_DIR}/_autogen/tests"
    VKFOREST_TEST_SHADER_HEADERS
    EXTRA_FLAGS "-I${NVSHADERS_DIR};-I${CMAKE_CURRENT_SOURCE_DIR}/shaders;-I${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders"
  )

  add_executable(vk_backend_test
    tests/vk_backend_test.cpp
    src/renderer/resource_heap_manager.cpp src/renderer/resource_heap_manager.hpp
    ${VKFOREST_TEST_SHADER_GLSL} ${VKFOREST_TEST_SHADER_H} ${VKFOREST_TEST_SHADER_HEADERS}
  )
  target_link_libraries(vk_backend_test PRIVATE ${VKFOREST_TEST_LIBS})
  target_include_directories(vk_backend_test PRIVATE ${VKFOREST_TEST_INCLUDES})
  target_compile_definitions(vk_backend_test PRIVATE
    VKFOREST_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    VKFOREST_TEST_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders"
  )
  set_target_properties(vk_backend_test PROPERTIES FOLDER "tests")
  source_group("Shaders"          FILES ${VKFOREST_TEST_SHADER_GLSL} ${VKFOREST_TEST_SHADER_H})
  source_group("Shaders/Compiled" FILES ${VKFOREST_TEST_SHADER_HEADERS})

  # nvapp::Application: headless frames, then a window with ImGui, a preview
  # image and a screenshot. ctest runs the headless pass; run vk_app_test
  # without arguments for the windowed pass and the screenshot.
  add_executable(vk_app_test
    tests/vk_app_test.cpp
    src/fatal_error_log.cpp src/fatal_error_log.hpp
  )
  target_link_libraries(vk_app_test PRIVATE ${VKFOREST_TEST_LIBS})
  if(WIN32)
    target_link_libraries(vk_app_test PRIVATE dbghelp)  # fatal_error_log.cpp: symbolized crash stacks
  endif()
  target_include_directories(vk_app_test PRIVATE ${VKFOREST_TEST_INCLUDES})
  set_target_properties(vk_app_test PROPERTIES FOLDER "tests")

  foreach(_TEST vk_backend_test vk_app_test)
    if(MSVC)
      target_compile_definitions(${_TEST} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    if(WIN32)
      set(_HAVE_RUNTIME_DLLS $<BOOL:$<TARGET_RUNTIME_DLLS:${_TEST}>>)
      set(_COPY_DLLS ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_RUNTIME_DLLS:${_TEST}>" "$<TARGET_FILE_DIR:${_TEST}>")
      add_custom_command(TARGET ${_TEST} POST_BUILD
        COMMAND "$<${_HAVE_RUNTIME_DLLS}:${_COPY_DLLS}>"
        COMMAND_EXPAND_LISTS
      )
    endif()
  endforeach()
  add_test(NAME vk_backend_test COMMAND vk_backend_test)
  add_test(NAME vk_app_test COMMAND vk_app_test --headless)
  set_tests_properties(vk_backend_test vk_app_test PROPERTIES
    LABELS gpu RESOURCE_LOCK forest_gpu TIMEOUT 180)
endif()

#------------------------------------------------------------------------------------------------------------------------------

# Add the executable
add_executable(${PROJECT_NAME} ${EXE_SOURCES} ${TINYXML2_SOURCES} ${TINYEXR_SOURCES})

# Link libraries and include directories
target_link_libraries(${PROJECT_NAME} PRIVATE
  nvpro2::nvapp
  nvpro2::nvgui
  nvpro2::nvutils
  nvpro2::nvvk
  nvpro2::nvshaders_host
  nvpro2::nvaftermath
  nvpro2::nvvkgltf
  nvpro2::nvvkglsl
  nvpro2::nvslang
  nvpro2::nvgpu_monitor
  ommlod::ommlod
  laszip3 # Link LASzip
  libzstd_static # Compressed forest/terrain asset caches (see cache_stream.hpp)
)

# The RT pipeline runs a short spirv-opt pass list on its shaders (ray_tracing_pipeline.cpp).
# The Vulkan SDK ships the optimizer as static libraries only, with a debug-runtime set, built
# with a recent MSVC: an older toolset (Visual Studio 2019) cannot link them, and the pass is
# then left out, at a cost in ray-tracing performance.
get_filename_component(VULKAN_SDK_LIB_DIR "${Vulkan_LIBRARY}" DIRECTORY)
find_library(SPIRV_TOOLS_OPT_LIBRARY SPIRV-Tools-opt HINTS ${VULKAN_SDK_LIB_DIR} REQUIRED)
find_library(SPIRV_TOOLS_LIBRARY SPIRV-Tools HINTS ${VULKAN_SDK_LIB_DIR} REQUIRED)
find_library(SPIRV_TOOLS_OPT_LIBRARY_DEBUG SPIRV-Tools-optd HINTS ${VULKAN_SDK_LIB_DIR})
find_library(SPIRV_TOOLS_LIBRARY_DEBUG SPIRV-Toolsd HINTS ${VULKAN_SDK_LIB_DIR})
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES ${Vulkan_INCLUDE_DIR})
set(CMAKE_REQUIRED_LIBRARIES ${SPIRV_TOOLS_OPT_LIBRARY} ${SPIRV_TOOLS_LIBRARY})
set(CMAKE_TRY_COMPILE_CONFIGURATION Release)  # the release libraries need the release runtime
check_cxx_source_compiles([[
#include <spirv-tools/optimizer.hpp>
int main()
{
  spvtools::Optimizer optimizer(SPV_ENV_VULKAN_1_4);
  optimizer.RegisterPass(spvtools::CreateMergeReturnPass()).RegisterPass(spvtools::CreateInlineExhaustivePass());
  std::vector<uint32_t> optimized;
  return optimizer.Run(nullptr, 0, &optimized) ? 0 : 1;
}]] VKFOREST_SPIRV_TOOLS_OPT_LINKS)
unset(CMAKE_REQUIRED_INCLUDES)
unset(CMAKE_REQUIRED_LIBRARIES)
unset(CMAKE_TRY_COMPILE_CONFIGURATION)
if(VKFOREST_SPIRV_TOOLS_OPT_LINKS)
  if(SPIRV_TOOLS_OPT_LIBRARY_DEBUG AND SPIRV_TOOLS_LIBRARY_DEBUG)
    target_link_libraries(${PROJECT_NAME} PRIVATE
      optimized ${SPIRV_TOOLS_OPT_LIBRARY} optimized ${SPIRV_TOOLS_LIBRARY}
      debug ${SPIRV_TOOLS_OPT_LIBRARY_DEBUG} debug ${SPIRV_TOOLS_LIBRARY_DEBUG})
  else()
    target_link_libraries(${PROJECT_NAME} PRIVATE ${SPIRV_TOOLS_OPT_LIBRARY} ${SPIRV_TOOLS_LIBRARY})
  endif()
  target_compile_definitions(${PROJECT_NAME} PRIVATE VKFOREST_RT_SHADER_INLINING=1)
else()
  target_compile_definitions(${PROJECT_NAME} PRIVATE VKFOREST_RT_SHADER_INLINING=0)
  message(WARNING "The Vulkan SDK's SPIRV-Tools-opt does not link with this compiler: the ray-tracing shaders "
                  "are not inlined, which costs GPU performance. Visual Studio 2022 or newer links it.")
endif()

# zstd ships its headers next to the sources rather than in an interface target.
target_include_directories(${PROJECT_NAME} PRIVATE ${NvproCore2_ROOT}/nvpro_core2/third_party/zstd/lib)

if(WIN32)
  target_link_libraries(${PROJECT_NAME} PRIVATE mfplat mfreadwrite mfuuid mf)
  target_link_libraries(${PROJECT_NAME} PRIVATE dbghelp)  # fatal_error_log.cpp: symbolized crash stacks
endif()

#------------------------------------------------------------------------------
# Embed the splash JPG and the application icon (media/icon.ico) directly
# into the .exe via a Win32 resource script: rc.exe produces standard RCDATA /
# ICON entries without a large C++ array literal. The .rc is configured from
# a template so the absolute paths to the media files are baked in.
#------------------------------------------------------------------------------
if(WIN32)
  set(_GENERATED_RC "${CMAKE_BINARY_DIR}/_autogen/app_resources.rc")
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/src/app_resources.rc.in"
    "${_GENERATED_RC}"
    @ONLY
  )
  target_sources(${PROJECT_NAME} PRIVATE "${_GENERATED_RC}")
  # Make the splash JPG and the app icon explicit dependencies of the
  # .rc TU. CMake's default scanner only picks up #include lines, not
  # the RCDATA / ICON file paths, so without this an edit to either
  # asset would leave the .res stale until the user did a clean
  # rebuild.
  set_source_files_properties("${_GENERATED_RC}" PROPERTIES
    OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/media/splash.jpg;${CMAKE_CURRENT_SOURCE_DIR}/media/icon.ico"
  )
  source_group("app" FILES "${_GENERATED_RC}"
                           "${CMAKE_CURRENT_SOURCE_DIR}/src/app_resources.rc.in")
  # Surface the .rc.in template in the IDE solution alongside the
  # generated copy so it's editable without grepping the source tree.
  target_sources(${PROJECT_NAME} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/app_resources.rc.in"
  )
  set_source_files_properties(
    "${CMAKE_CURRENT_SOURCE_DIR}/src/app_resources.rc.in"
    PROPERTIES HEADER_FILE_ONLY TRUE
  )
endif()

add_project_definitions(${PROJECT_NAME})

if(MSVC)
    target_compile_definitions(${PROJECT_NAME} PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# Include directories. Every src/ subfolder is on the include path, so sources
# include project headers by bare name (e.g. `#include "scene.hpp"`).
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/forest
    ${CMAKE_CURRENT_SOURCE_DIR}/src/forest/plant_lod
    ${CMAKE_CURRENT_SOURCE_DIR}/src/terrain
    ${CMAKE_CURRENT_SOURCE_DIR}/src/scene
    ${CMAKE_CURRENT_SOURCE_DIR}/src/postprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/src/renderer
    ${CMAKE_CURRENT_SOURCE_DIR}/src/input
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio
    ${CMAKE_CURRENT_SOURCE_DIR}/src/auxiliary
    ${CMAKE_CURRENT_SOURCE_DIR}/external/tinyxml2
    ${CMAKE_CURRENT_SOURCE_DIR}/external/cereal/include
    ${CMAKE_CURRENT_SOURCE_DIR}/external/eigen
    ${NvproCore2_ROOT}/nvpro_core2/third_party/basis_universal/encoder/3rdparty
    ${CMAKE_CURRENT_SOURCE_DIR}/external/LASzip/include
)

if(VKFOREST_ENABLE_AUDIO)
  # miniaudio is a submodule (see .gitmodules); SYSTEM so its own warnings never
  # trip VKFOREST_STRICT_WARNINGS.
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/miniaudio/miniaudio.h")
    message(FATAL_ERROR
      "external/miniaudio is empty -- run `git submodule update --init external/miniaudio`, "
      "or configure with -DVKFOREST_ENABLE_AUDIO=OFF to build without audio.")
  endif()
  target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/external/miniaudio
  )
  target_compile_definitions(${PROJECT_NAME} PRIVATE VKFOREST_ENABLE_AUDIO=1)
  message(STATUS "Audio: enabled")
else()
  target_compile_definitions(${PROJECT_NAME} PRIVATE VKFOREST_ENABLE_AUDIO=0)
  message(STATUS "Audio: disabled (VKFOREST_ENABLE_AUDIO=OFF) -- audio call sites compiled out")
endif()

# Shadowing warnings are always on, independently of VKFOREST_STRICT_WARNINGS:
# an inner declaration hiding an outer one is a real bug class that is cheap to
# catch at build time.
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE
        /w14456  # declaration of 'identifier' hides previous local declaration
        /w14457  # declaration of 'identifier' hides function parameter
        /w14458  # declaration of 'identifier' hides class member
        /w14459  # declaration of 'identifier' hides global declaration
    )
else()
    target_compile_options(${PROJECT_NAME} PRIVATE -Wshadow)
endif()

# Full-strict warning level on the exe target only (submodules are left alone).
# Off by default because nvpro_core2 headers warn under /W4.
option(VKFOREST_STRICT_WARNINGS "Enable /W4 /permissive- on the exe target" OFF)
if(VKFOREST_STRICT_WARNINGS)
    if(MSVC)
        target_compile_options(${PROJECT_NAME} PRIVATE /W4 /permissive-
            # High-noise warnings that would bury real issues.
            /wd4100  # unreferenced formal parameter
            /wd4189  # local variable initialized but not referenced
            /wd4201  # nameless struct/union (used by GLM and our push constants)
            /wd4324  # structure padded due to alignment (natural for std430)
        )
    else()
        target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra
            -Wno-unused-parameter -Wno-unused-variable)
    endif()
endif()

unset(FOREST_STREAMLINE_BIN_DIR CACHE)
if(USE_STREAMLINE_FG)
  # Match FindNGX's target selection. The Visual Studio host and target can differ.
  if(CMAKE_VS_PLATFORM_NAME)
    string(TOLOWER "${CMAKE_VS_PLATFORM_NAME}" _SL_TARGET)
  else()
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _SL_TARGET)
  endif()
  if(_SL_TARGET MATCHES "^(arm64|aarch64)$")
    set(_SL_ARCH arm64)
    set(_SL_SUFFIX "-aarch64")
  else()
    set(_SL_ARCH x64)
    set(_SL_SUFFIX "")
  endif()

  # Auto-download the Streamline SDK from GitHub if STREAMLINE_SDK_ROOT is not set or invalid.
  # Set STREAMLINE_SDK_ROOT to a local path to use a specific SDK version instead.
  set(STREAMLINE_SDK_VERSION "2.14.1" CACHE STRING "Streamline SDK version to auto-download from GitHub")
  if(NOT STREAMLINE_SDK_ROOT OR NOT EXISTS "${STREAMLINE_SDK_ROOT}/include/sl.h")
    message(STATUS "STREAMLINE_SDK_ROOT not set or invalid, downloading Streamline SDK v${STREAMLINE_SDK_VERSION}...")
    set(_SL_URLS "https://github.com/NVIDIA-RTX/Streamline/releases/download/v${STREAMLINE_SDK_VERSION}/streamline-sdk-v${STREAMLINE_SDK_VERSION}${_SL_SUFFIX}.zip")
    # The source archive fallback below builds x64 binaries.
    if(_SL_ARCH STREQUAL "x64")
      list(APPEND _SL_URLS "https://github.com/NVIDIA-RTX/Streamline/archive/refs/tags/v${STREAMLINE_SDK_VERSION}.zip")
    endif()
    download_package(
      NAME Streamline
      URLS ${_SL_URLS}
      VERSION "${STREAMLINE_SDK_VERSION}${_SL_SUFFIX}"
      LOCATION STREAMLINE_SOURCE_DIR
    )
    # Auto-detect SDK root: the release asset and source archive have different folder names.
    file(GLOB _SL_CANDIDATES "${STREAMLINE_SOURCE_DIR}/*/include/sl.h")
    if(_SL_CANDIDATES)
      list(GET _SL_CANDIDATES 0 _SL_HEADER)
      get_filename_component(_SL_HEADER "${_SL_HEADER}" DIRECTORY)
      get_filename_component(STREAMLINE_SDK_ROOT "${_SL_HEADER}" DIRECTORY)
    elseif(EXISTS "${STREAMLINE_SOURCE_DIR}/include/sl.h")
      set(STREAMLINE_SDK_ROOT "${STREAMLINE_SOURCE_DIR}")
    else()
      message(WARNING "Could not locate sl.h in downloaded Streamline SDK at ${STREAMLINE_SOURCE_DIR}")
    endif()
  endif()

  if(_SL_ARCH STREQUAL "arm64" AND NOT EXISTS "${STREAMLINE_SDK_ROOT}/bin/arm64/sl.interposer.dll")
    message(FATAL_ERROR "Set STREAMLINE_SDK_ROOT to the pre-built Arm64 Streamline SDK or disable USE_STREAMLINE_FG.")
  endif()

  # If bin/x64/ is missing, the download was a source-only archive.
  # Run setup.bat + build.bat + package.bat to produce the pre-built binaries.
  if(_SL_ARCH STREQUAL "x64" AND STREAMLINE_SDK_ROOT AND NOT EXISTS "${STREAMLINE_SDK_ROOT}/bin/x64/sl.interposer.dll")
    if(EXISTS "${STREAMLINE_SDK_ROOT}/setup.bat")
      message(STATUS "Streamline SDK bin/x64/ not found -- running setup.bat + build.bat + package.bat ...")
      execute_process(
        COMMAND cmd /c setup.bat vs2022
        WORKING_DIRECTORY "${STREAMLINE_SDK_ROOT}"
        RESULT_VARIABLE _SL_SETUP_RESULT
      )
      if(_SL_SETUP_RESULT EQUAL 0 AND EXISTS "${STREAMLINE_SDK_ROOT}/build.bat")
        execute_process(
          COMMAND cmd /c build.bat -develop
          WORKING_DIRECTORY "${STREAMLINE_SDK_ROOT}"
          RESULT_VARIABLE _SL_BUILD_RESULT
        )
        if(_SL_BUILD_RESULT EQUAL 0 AND EXISTS "${STREAMLINE_SDK_ROOT}/package.bat")
          execute_process(
            COMMAND cmd /c package.bat -develop -dir "${STREAMLINE_SDK_ROOT}/_sdk"
            WORKING_DIRECTORY "${STREAMLINE_SDK_ROOT}"
            RESULT_VARIABLE _SL_PACKAGE_RESULT
          )
          if(_SL_PACKAGE_RESULT EQUAL 0 AND EXISTS "${STREAMLINE_SDK_ROOT}/_sdk/include/sl.h")
            set(STREAMLINE_SDK_ROOT "${STREAMLINE_SDK_ROOT}/_sdk")
            message(STATUS "Streamline SDK built and packaged to: ${STREAMLINE_SDK_ROOT}")
          endif()
        endif()
      endif()
    endif()
    if(NOT EXISTS "${STREAMLINE_SDK_ROOT}/bin/x64/sl.interposer.dll")
      message(WARNING "Streamline bin/x64/ still missing after build attempt. "
        "Set STREAMLINE_SDK_ROOT to a pre-built SDK path or build the SDK manually.")
    endif()
  endif()

  if(EXISTS "${STREAMLINE_SDK_ROOT}/include/sl.h")
    message(STATUS "Using Streamline SDK from: ${STREAMLINE_SDK_ROOT}")
    target_compile_definitions(${PROJECT_NAME} PRIVATE USE_STREAMLINE_FG)
    target_include_directories(${PROJECT_NAME} PRIVATE "${STREAMLINE_SDK_ROOT}/include")

    if(WIN32)
      target_link_libraries(${PROJECT_NAME} PRIVATE dxgi)

      # package.py needs the plugin notices from the same SDK as the runtime.
      set(FOREST_STREAMLINE_BIN_DIR "${STREAMLINE_SDK_ROOT}/bin/${_SL_ARCH}" CACHE INTERNAL "Streamline runtime directory")
      set(_STREAMLINE_DLL_NAMES
        sl.interposer.dll sl.common.dll sl.dlss.dll sl.dlss_d.dll sl.dlss_g.dll
        sl.reflex.dll sl.pcl.dll sl.nis.dll sl.directsr.dll
        nvngx_dlss.dll nvngx_dlssd.dll nvngx_dlssg.dll
      )
      if(_SL_ARCH STREQUAL "x64")
        list(APPEND _STREAMLINE_DLL_NAMES sl.nvperf.dll NvLowLatencyVk.dll)
      endif()
      set(STREAMLINE_DLLS "")
      foreach(_DLL ${_STREAMLINE_DLL_NAMES})
        if(EXISTS "${FOREST_STREAMLINE_BIN_DIR}/${_DLL}")
          list(APPEND STREAMLINE_DLLS "${FOREST_STREAMLINE_BIN_DIR}/${_DLL}")
        else()
          message(WARNING "Streamline DLL not found (will not be copied): ${FOREST_STREAMLINE_BIN_DIR}/${_DLL}")
        endif()
      endforeach()
      if(STREAMLINE_DLLS)
        add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different ${STREAMLINE_DLLS} $<TARGET_FILE_DIR:${PROJECT_NAME}> VERBATIM
        )
        install(FILES ${STREAMLINE_DLLS} DESTINATION .)
      endif()
    endif()
  else()
    message(WARNING "USE_STREAMLINE_FG is ON, but Streamline SDK could not be found or downloaded. Building without Streamline FG.")
  endif()
endif()

#------------------------------------------------------------------------------------------------------------------------------
# Compile shaders
#
# The layout under shaders/ mirrors src/: files are grouped into forest/,
# terrain/, scene/, postprocess/, renderer/, and the cross-cutting headers
# (shaderio_core.h, misc_utils.h, heap_resources.h, gl_nv_partitioned_acc.h)
# sit at the shaders/ root. Of this repository only shaders/ itself is on the
# GLSL include path (next to nvpro_core2's shader directory), so includes
# that cross module boundaries carry the subfolder
# (e.g. `#include "scene/scene_shaderio.h"`).
#------------------------------------------------------------------------------------------------------------------------------
set(_SHADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")

file(GLOB SHADER_GLSL_ROOT       CONFIGURE_DEPENDS "${_SHADERS_DIR}/*.glsl")
file(GLOB SHADER_GLSL_FOREST     CONFIGURE_DEPENDS "${_SHADERS_DIR}/forest/*.glsl")
file(GLOB SHADER_GLSL_TERRAIN    CONFIGURE_DEPENDS "${_SHADERS_DIR}/terrain/*.glsl")
file(GLOB SHADER_GLSL_SCENE      CONFIGURE_DEPENDS "${_SHADERS_DIR}/scene/*.glsl")
file(GLOB SHADER_GLSL_POSTPROC   CONFIGURE_DEPENDS "${_SHADERS_DIR}/postprocess/*.glsl")
file(GLOB SHADER_GLSL_RENDERER   CONFIGURE_DEPENDS "${_SHADERS_DIR}/renderer/*.glsl")

file(GLOB SHADER_H_ROOT          CONFIGURE_DEPENDS "${_SHADERS_DIR}/*.h" "${_SHADERS_DIR}/*.glsl.h")
file(GLOB SHADER_H_FOREST        CONFIGURE_DEPENDS "${_SHADERS_DIR}/forest/*.h" "${_SHADERS_DIR}/forest/*.glsl.h")
file(GLOB SHADER_H_TERRAIN       CONFIGURE_DEPENDS "${_SHADERS_DIR}/terrain/*.h" "${_SHADERS_DIR}/terrain/*.glsl.h")
file(GLOB SHADER_H_SCENE         CONFIGURE_DEPENDS "${_SHADERS_DIR}/scene/*.h" "${_SHADERS_DIR}/scene/*.glsl.h")
file(GLOB SHADER_H_POSTPROC      CONFIGURE_DEPENDS "${_SHADERS_DIR}/postprocess/*.h" "${_SHADERS_DIR}/postprocess/*.glsl.h")
file(GLOB SHADER_H_RENDERER      CONFIGURE_DEPENDS "${_SHADERS_DIR}/renderer/*.h" "${_SHADERS_DIR}/renderer/*.glsl.h")

file(GLOB NVVK_SHADER_H_FILES    CONFIGURE_DEPENDS "${_SHADERS_DIR}/nvvkhl/shaders/*.h")

set(SHADER_GLSL_FILES
    ${SHADER_GLSL_ROOT}
    ${SHADER_GLSL_FOREST}
    ${SHADER_GLSL_TERRAIN}
    ${SHADER_GLSL_SCENE}
    ${SHADER_GLSL_POSTPROC}
    ${SHADER_GLSL_RENDERER}
)
set(SHADER_H_FILES
    ${SHADER_H_ROOT}
    ${SHADER_H_FOREST}
    ${SHADER_H_TERRAIN}
    ${SHADER_H_SCENE}
    ${SHADER_H_POSTPROC}
    ${SHADER_H_RENDERER}
)

# Generated shader headers / SPIR-V (-> ${CMAKE_BINARY_DIR}/_autogen).
#
# Shaders are compiled at run time by nvvkglsl::GlslCompiler (and nvslang for
# the ommlod Slang kernel), reading the .glsl / .slang files from the source
# tree, or from the copies next to the executable in a package or install.
# The build-time step below only validates them so errors show up in the IDE
# error list; its outputs, kept in the build tree, are not consumed by the
# runtime.
set(SHADER_OUTPUT_DIR "${CMAKE_BINARY_DIR}/_autogen")

compile_glsl(
   "${SHADER_GLSL_FILES}"
   "${SHADER_OUTPUT_DIR}"
   GENERATED_SHADER_GLSL_HEADERS
   EXTRA_FLAGS "-I${NVSHADERS_DIR};-I${_SHADERS_DIR}"
 )

# Solution Explorer grouping mirrors the on-disk layout under shaders/.
source_group("Shaders"             FILES ${SHADER_GLSL_ROOT}     ${SHADER_H_ROOT})
source_group("Shaders/forest"      FILES ${SHADER_GLSL_FOREST}   ${SHADER_H_FOREST})
source_group("Shaders/terrain"     FILES ${SHADER_GLSL_TERRAIN}  ${SHADER_H_TERRAIN})
source_group("Shaders/scene"       FILES ${SHADER_GLSL_SCENE}    ${SHADER_H_SCENE})
source_group("Shaders/postprocess" FILES ${SHADER_GLSL_POSTPROC} ${SHADER_H_POSTPROC})
source_group("Shaders/renderer"    FILES ${SHADER_GLSL_RENDERER} ${SHADER_H_RENDERER})
source_group("Shaders/nvvkhl"      FILES ${NVVK_SHADER_H_FILES})
source_group("Shaders/Compiled"    FILES ${GENERATED_SHADER_GLSL_HEADERS})

# Add the output shader headers (target) directly to the executable
# This allows to compile the shaders when the executable is built
target_sources(${PROJECT_NAME} PRIVATE ${GENERATED_SHADER_GLSL_HEADERS} ${SHADER_H_FILES} ${NVVK_SHADER_H_FILES})

# compile_glsl tracks only the .glsl file itself; a change to any shared header
# revalidates every app and compile-only test shader.
foreach(_shaderOutput IN LISTS GENERATED_SHADER_GLSL_HEADERS VKFOREST_TEST_SHADER_HEADERS)
  add_custom_command(OUTPUT ${_shaderOutput} APPEND DEPENDS ${SHADER_H_FILES} ${NVVK_SHADER_H_FILES} ${VKFOREST_TEST_SHADER_H})
endforeach()

#------------------------------------------------------------------------------------------------------------------------------
# Use nvpro_core2's target-specific NGX libraries and runtime DLLs.
set(DLSS_VERSION "310.9.1" CACHE STRING "DLSS version to download")
find_package(NGX REQUIRED MODULE)
set(FOREST_DLSS_ROOT "${DLSS_ROOT}" CACHE INTERNAL "Resolved DLSS SDK for package.py")

target_link_libraries(${PROJECT_NAME} PRIVATE ngx)
target_compile_definitions(${PROJECT_NAME} PRIVATE USE_DLSS)

# An nvngx DLL the Streamline runtime also ships is taken from Streamline only,
# so the two copy steps do not overwrite each other; the others still come
# from the DLSS package.
foreach(_SL_DLL ${STREAMLINE_DLLS})
  get_filename_component(_SL_DLL_NAME "${_SL_DLL}" NAME)
  if(_SL_DLL_NAME MATCHES "^nvngx_")
    list(FILTER DLSS_DLLS EXCLUDE REGEX ".*[\\\\/]${_SL_DLL_NAME}$")
  endif()
endforeach()

if(DLSS_DLLS)
  add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DLSS_DLLS} $<TARGET_FILE_DIR:${PROJECT_NAME}> VERBATIM
  )
  install(FILES ${DLSS_DLLS} DESTINATION .)
endif()

#------------------------------------------------------------------------------------------------------------------------------
# Installation and runtime copies. The install folder has the layout of
# package.py's output without the licenses and assets: shaders/ and
# libs/ommlod/{shaders,include}, where the shader compiler looks next to the
# executable. The built executable also finds them in the source tree.
copy_to_runtime_and_install(${PROJECT_NAME}
  DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
  FILES ${NsightAftermath_DLLS} ${Slang_GLSLANG}
  AUTO
)

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/libs/ommlod/shaders" "${CMAKE_CURRENT_SOURCE_DIR}/libs/ommlod/include"
        DESTINATION libs/ommlod)

# Make Visual Studio use this project as the startup project
set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT ${PROJECT_NAME})
