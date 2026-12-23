# vk_forest_ray_tracing

![A path-traced forest rendered by the demo](media/splash.jpg)

Vulkan ray-tracing demo showing how to render large dynamic forests in
real time by combining three Vulkan extensions:

- **Partitioned TLAS** ([`VK_NV_partitioned_acceleration_structure`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_NV_partitioned_acceleration_structure.html))
  — incremental rebuilds of the top-level acceleration structure. Active
  zones of a 2D quadtree over the world map to PTLAS partitions, and only
  the partitions whose instances changed are rebuilt, so per-frame work
  scales with what changed, not with the total instance count.
- **Cluster Acceleration Structures** ([`VK_NV_cluster_acceleration_structure`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_NV_cluster_acceleration_structure.html))
  — runtime tessellation of terrain into CLAS templates that are
  cheaply instantiated per frame. The terrain BLAS is built fresh
  every frame from compute output; no static terrain mesh exists on
  the GPU. Plant LODs use CLAS too: the bake splits each plant's LOD-1
  geometry per bone into clusters that the intermediate LODs share, and
  each of them adds only a cluster BLAS over them; LOD 0 and the final
  AABB-proxy LOD use regular BLASes (see
  [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md#bake-time-pipeline-one-shot-per-scene)).
- **Opacity Micromaps** ([`VK_EXT_opacity_micromap`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_EXT_opacity_micromap.html))
  — per-triangle 1-bit (2-state) opacity grids baked from the foliage
  geometry at scene load (and cached), so traversal resolves leaf
  transparency in hardware and the foliage needs no any-hit shader.

The application also integrates **NVIDIA DLSS Ray Reconstruction**
(through NGX) and, optionally, **DLSS Frame Generation**, **Reflex** and
**PC Latency (PCL)** through NVIDIA Streamline.

## Paper

The techniques in this demo are described in:

> **Real-time Path Tracing of Massive Dynamic Foliage.**
> Dirk Gerrit van Antwerpen, Edd Biddulph, Pascal Gautron, Christoph Kubisch,
> Jan Schmid, Martin Stich.
> *High-Performance Graphics 2026.*
> <https://dl.acm.org/doi/10.1145/3820021>

## Requirements

- **Windows 10 or 11, 64-bit**, with **Visual Studio 2022** or newer (x64 or
  Arm64 C++ toolset). The demo uses
  Win32-only Streamline / NGX integration paths and the
  `VK_KHR_external_*_win32` extensions; other platforms are not supported.
  Visual Studio 2019 (16.11.14 or newer, for `std::format` under C++20) builds
  the demo without the ray-tracing shader inlining pass (it cannot link the
  Vulkan SDK's SPIRV-Tools-opt), which runs slower.
- **CMake 3.22** or newer, and **Git** for the submodules.
- **Internet access** on the first configure, which downloads the Slang,
  DLSS and Streamline SDKs.
- **Vulkan SDK 1.4.350** or newer (LunarG); older SDKs lack the headers for
  the extensions below.
- **Python 3.10** or newer, for packaging and the package checks in CTest.
- **An NVIDIA RTX GPU** with driver `616.92` or newer. The
  device must expose `VK_NV_partitioned_acceleration_structure`,
  `VK_NV_cluster_acceleration_structure`, `VK_EXT_opacity_micromap`,
  `VK_KHR_internally_synchronized_queues`, `VK_EXT_descriptor_heap` and
  `VK_KHR_shader_untyped_pointers`, together with the other device
  extensions `prepareVulkanInitInfo` in `src/main.cpp` requires.
- **The forest content pack** (see [Getting the assets](#getting-the-assets)):
  the application has no built-in or procedurally generated scene.
- **Disk:** about 4 GB for the content pack, plus about 1.4 GB for the cache
  the first launch writes. An SSD is strongly recommended.
- **Memory:** 32 GB of system RAM is recommended. With the shipped content
  pack, the first launch's cache bake peaks at about 25 GB; later launches
  need less.
- **Paths:** the scene, cache and install folder paths must be representable
  in the system code page.

Blackwell-class GPUs run the full-density forest. On Ada or Ampere GPUs,
lower the top-level `forestPtlasMaxInstanceCountPercentage` key of the
`.nvforest` file (`0`–`100`, default `100`) if the forest does not fit in GPU
memory.

## Getting the assets

The application needs a scene to run and generates none itself: the plants
come from SpeedTree XML files, the terrain from height maps or LAZ files, and
none of them is part of this repository. Download the content pack
from [https://developer.download.nvidia.com/ProGraphics/nvpro-samples/forest_ray_tracing_assets_20261112.zip](https://developer.download.nvidia.com/ProGraphics/nvpro-samples/forest_ray_tracing_assets_20261112.zip).
It is released by NVIDIA under the MIT License, with
some third-party items under CC0 1.0 and CC BY 4.0; see the `README.md` and
`LICENSE` inside the pack. Unzip it anywhere and launch the `.nvforest` file
at its root.

The first launch takes a few minutes: the application builds the terrain,
turns the plant library into level-of-detail meshes and opacity micromaps,
lays out the forest and writes the result to the cache folder named by the
`.nvforest`. Later launches reuse the cache.

## Building

[nvpro_core2](https://github.com/nvpro-samples/nvpro_core2) and most
third-party libraries under `external/` are git submodules (meshoptimizer is
vendored), so clone recursively, or run
`git submodule update --init --recursive` in an existing checkout:

```
git clone --recursive https://github.com/nvpro-samples/vk_forest_ray_tracing.git
cd vk_forest_ray_tracing
cmake -S . -B _build
cmake --build _build --config RelWithDebInfo --parallel
```

For a native Windows Arm64 build, install the Arm64 Vulkan SDK, set
`VULKAN_SDK` to its root and pass `-A ARM64` to the Visual Studio generator.
Use a separate checkout for each architecture so the runtime DLLs in
`_bin` stay together.

The first configure downloads the pinned DLSS, Streamline and Slang SDKs
into the build tree. A warning that the Slang download from its CDN failed is
harmless: the download falls back to GitHub.

If the `nvpro_core2` submodule is absent, `cmake/FindNvproCore2.cmake` looks
for an `nvpro_core2/` checkout beside this one (or up to two directories
above it) and otherwise clones its `main` branch (`NVPRO_GIT_TAG`) into the
build tree; the submodule pins the supported revision. Set `NvproCore2_ROOT`
to the directory that contains your `nvpro_core2/` clone to use that one, or
`NVPROCORE2_DOWNLOAD=OFF` to fail instead of cloning. The application links
the in-tree `libs/ommlod/` library; no separate `ommlod` package is needed.
The CMake options and build-time defines are listed in
[docs/REFERENCE.md](docs/REFERENCE.md#cmake-options).

The CMake target, and therefore the executable, is named after the checkout
folder. For an unmodified clone the executable is
`_bin/<config>/vk_forest_ray_tracing.exe`; a clone into `my-forest-fork/`
produces `my-forest-fork.exe`.

With Python 3.10 or newer, `python package.py <out-dir> [config.nvforest]` assembles a redistributable
folder from `_bin\Release\` by default (add `--build-config RelWithDebInfo` for
the configuration built above); see
[Packaging a redistributable](docs/REFERENCE.md#packaging-a-redistributable).

## Running

Launch the executable with a forest configuration file:

```
vk_forest_ray_tracing.exe "D:\Assets\my_forest.nvforest"
```

Dragging a `.nvforest` file onto the executable works too. Without arguments,
the application loads the first `.nvforest` in an `assets` folder beside the
executable, and opens a file dialog when there is none. `--biome` and
`--terrain` override the configuration's plant and terrain sources with a
folder of SpeedTree XML plants and a folder of LAZ terrain files; without any
configuration (no file and no `assets` folder) they define the scene. There is
no procedural plant generator, so `--biome` is then required;
`--terrain procedural` only replaces the terrain with a flat debug plane.

`<exe> --help` lists every switch; the full reference, with defaults, is in
[docs/REFERENCE.md](docs/REFERENCE.md#command-line-switches). The most used:

| Switch | Effect |
|---|---|
| `--forcedresolution 1080` | Force the output height in pixels: `720`, `1080`, `1440`, `1620` or `2160`. |
| `--vsync 0` | Override the scene's V-Sync setting. Frame Generation needs V-Sync off. |
| `--rrpreset F` | DLSS Ray Reconstruction preset: `Default`, `D`, `E` or `F`. |
| `--record path.rec` | Record the camera path to a file. |
| `--play path.rec` | Replay a recorded camera path and write per-frame statistics to `stats.csv`. |
| `--headless 1` | Run without a window; only together with `--play` or `--bench`. |
| `--videocapture path.mp4` | Record the rendered output to an MP4 file. |
| `--nocamerabounds` | Let the camera leave the terrain footprint. |

Boolean switches take a numeric value (`--vsync 0`, not `--vsync false`).

### Recordings

`recordings/` holds camera paths recorded in the content-pack scene:
`over_treetops.rec`, `through_trees_fast.rec` and `zoom_out.rec`. A benchmark
run replays one without a window and writes `stats.csv` to the working
directory:

```
vk_forest_ray_tracing.exe <scene>.nvforest --play recordings/zoom_out.rec --headless 1
```

## Controls

Press `H` in the application for the key-bindings overlay. The
[user interface](docs/REFERENCE.md#user-interface) section of the reference
describes the panels.

The application has three player modes: **Fly** (free-flying camera, the
default), **Walk** (walking on the terrain with physics) and **Aircraft**
(drone-style controls with physics).

### Keyboard

| Key | Action |
|-----|--------|
| H | Toggle the key bindings overlay |
| F11 | Toggle fullscreen |
| Esc | Exit fullscreen |
| R | Recompile all shader pipelines (the viewport must be hovered) |
| M | Cycle player mode (Walk -> Fly -> Aircraft -> Walk) |
| Home | Return to the starting position (the camera, or the aircraft in aircraft mode) |
| V | Cycle aircraft camera modes (Chase / Detached free / Orbit / Drone) |
| F | Cast spell (shoots a light projectile) |
| E | Toggle flashlight |
| X | Drop flashlight |
| T | Place a torch at the player's position |
| C | Crouch (walk mode) |
| Space | Jump / climb (walk mode) |

The movement keys are bound to key *positions*, not to printed letters, so the
cluster stays under the left hand on any layout: an AZERTY keyboard drives it
with ZQSD, a Dvorak one with `,AOE`. The key-bindings overlay (H) shows the
labels your own keyboard uses. The named action keys above (F, E, X, T, M, V,
...) are the letters printed on the keycaps; one that your layout puts on a
movement key (E on Dvorak, R on Colemak, H on Workman, Ctrl+Q on AZERTY) is
ignored, so moving never triggers it, and the overlay dims it.

| Key | Fly / Walk mode | Aircraft mode |
|-----|-----------------|---------------|
| W/S, Up/Down | Move forward / backward | Pitch forward / backward (move forward / back) |
| A/D, Left/Right | Strafe left / right | Yaw left / right (rotate) |
| Shift | Ascend (fly mode); toggle walking / running pace (walk mode) | Ascend |
| Ctrl | Descend (fly mode) | Descend |

### Mouse

- **Left-click drag** — Look around (Fly, Walk and the aircraft's Detached free camera).
- **Right-click drag** — Pitch / roll in aircraft Chase and Drone modes.
- **Alt + Left-click** — Pick the plant under the cursor (see Advanced > Forest LOD > Plant selection).
- **Left/Right-click drag** — Orbit around the aircraft (aircraft Orbit mode).
- **Middle-click drag** — Pan camera.
- **Scroll wheel** — Fly and the aircraft's Detached free camera: camera speed (tops out at 343 m/s); aircraft Chase / Drone: flying speed; Orbit: zoom. Walk keeps the walk / run pace (Shift); with Collision & climbing off it walks at the camera speed, which the wheel sets.

### Gamepad (Xbox layout)

| Button | Action |
|--------|--------|
| D-pad Up | Cycle player mode (Walk -> Fly -> Aircraft -> Walk) |
| D-pad Right | Cycle aircraft camera modes |
| D-pad Down | Place torch |
| D-pad Left | Toggle flashlight |
| X | Cast spell |
| Y | Drop flashlight |

| Input | Fly mode | Walk mode | Aircraft mode (Mode 2 drone controls) |
|-------|----------|-----------|---------------------------------------|
| Left Stick | Move forward / back, strafe left / right | Move forward / back, strafe left / right | Y: throttle (up = ascend); X: yaw |
| Right Stick | Look around | Look around | Y: pitch (up = fly forward); X: roll / strafe |
| LB/RB | Descend / Ascend | — | Cast spells |
| LT/RT | Decrease / increase movement speed | — | Decrease / increase movement speed |
| A | — | Jump / climb | — |
| B | — | Crouch (held) | — |
| RT | — | Cast spell | — |
| L3 (left stick click) | — | Toggle walking / running pace | — |

Each trigger press changes the speed in proportion to how far the trigger
travels; holding it does not keep changing it. In Walk mode the buttons follow the usual first-person layout.

### Aircraft camera modes

In aircraft mode, press V (keyboard) or D-pad Right (gamepad) to cycle
through:

1. **Chase** — Camera follows behind and above the aircraft; the mouse controls pitch/roll.
2. **Detached free** — Free-flying camera like Fly mode (WASD moves, mouse looks, wheel changes speed); the aircraft stays in place.
3. **Orbit** — Camera orbits around the aircraft: mouse orbits, wheel zooms in/out.
4. **Drone** — Fixed camera position, controls move the aircraft.

## Documentation

| Document | Contents |
|---|---|
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development workflow, test commands and contribution requirements. |
| [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md) | Architecture overview for graphics/Vulkan engineers: the per-frame pipeline, the PTLAS-driven forest plant instancing chain, the CLAS-driven runtime terrain tessellation, the OMM bake, the upscaling/frame-generation chain, and the init/teardown order. **Read this first.** |
| [docs/REFERENCE.md](docs/REFERENCE.md) | Command-line switches, configuration-only settings, environment variables, CMake options, build-time defines, packaging and the user interface. |
| [libs/ommlod/IMPLEMENTATION_NOTES.md](libs/ommlod/IMPLEMENTATION_NOTES.md) | Internals of the in-tree `ommlod` library: skeleton merging, mesh simplification, OMM proxy generation, the GPU bake. |
| [libs/ommlod/INTEGRATION_NOTES.md](libs/ommlod/INTEGRATION_NOTES.md) | Integrating `ommlod` into another application: LOD generation, instance grouping, OMM generation, OMM baking and runtime usage. |

## Licenses

vk_forest_ray_tracing is licensed under Apache 2.0. Please see the copyright notice in [LICENSE](LICENSE).

This repository includes the following pieces of open-source software:
* cereal (see PACKAGE-LICENSES/cereal-LICENSE.md)
* eigen (see PACKAGE-LICENSES/eigen-LICENSE.md)
* LASzip (see PACKAGE-LICENSES/LASzip-LICENSE.md)
* meshoptimizer (see PACKAGE-LICENSES/meshoptimizer-LICENSE.md)
  * Meshoptimizer has been forked and modified from [upstream commit 5b3becdaff6d6f98cd05dbdd89974ccdd4615e5b](https://github.com/zeux/meshoptimizer/tree/5b3becdaff6d6f98cd05dbdd89974ccdd4615e5b). In addition to the copyright notice, places where NVIDIA has made modifications are wrapped by `/* NVIDIA BEGIN */` and `/* NVIDIA END */` markers; single changed lines end with `// NVIDIA`. Like all packages, it contains a copy of its own license that matches the one in PACKAGE-LICENSES.
* miniaudio (see PACKAGE-LICENSES/miniaudio-LICENSE)
* nvpro_core2 (see nvpro_core2/LICENSE and its dependencies in nvpro_core2/PACKAGE-LICENSES)
* tinyxml2 (see PACKAGE-LICENSES/tinyxml2-LICENSE.txt)

`shaders/nvvkhl/shaders` holds modified copies of nvpro_core's `nvvkhl/shaders`
headers; the third-party code in them (minimal AgX, MIT) is covered by
PACKAGE-LICENSES/minimal-agx-LICENSE.md.

At configure time CMake downloads the NVIDIA DLSS SDK (NVIDIA RTX SDKs
License), the NVIDIA Streamline SDK (MIT; plugins under their own licenses)
and Slang (Apache-2.0 WITH LLVM-exception). They are not part of this
repository and are governed by their own licenses.

The build links SPIRV-Tools-opt from the LunarG Vulkan SDK and a package ships
its shaderc runtime; their notices (glslang, SPIRV-Tools, shaderc) are in
PACKAGE-LICENSES, and package.py adds the Vulkan SDK license.

## Trademarks

NVIDIA, RTX, DLSS and Reflex are trademarks and/or registered trademarks of
NVIDIA Corporation. Vulkan is a registered trademark of the Khronos Group Inc.
SpeedTree is a registered trademark of Unity Technologies. Other names may be
trademarks of their respective owners.
