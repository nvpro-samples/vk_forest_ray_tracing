# {exe_stem}

Vulkan ray-tracing demo that renders a large dynamic forest in real time. It
combines three NVIDIA Vulkan extensions -- partitioned top-level acceleration
structures, cluster acceleration structures for the terrain and the plant
levels of detail, and opacity micromaps for the foliage -- with DLSS Ray
Reconstruction and, optionally, DLSS Frame Generation and Reflex through
Streamline.

Source code and full documentation:
<https://github.com/nvpro-samples/vk_forest_ray_tracing>

## Requirements

- Windows 10 or 11, 64-bit.
- An NVIDIA RTX GPU with driver `616.92` or newer, exposing
  `VK_NV_partitioned_acceleration_structure`,
  `VK_NV_cluster_acceleration_structure`, `VK_EXT_opacity_micromap`,
  `VK_KHR_internally_synchronized_queues`, `VK_EXT_descriptor_heap` and
  `VK_KHR_shader_untyped_pointers`.
- Disk space for the packaged runtime, scene assets and generated cache.
  The reference scene adds about 1.4 GB of cache data. An SSD is recommended.
- 32 GB of system RAM is recommended for the reference scene; its initial
  cache bake peaks at about 25 GB. Requirements vary with the scene.
- The folder paths of this package and of any scene it loads must be
  representable in the system code page.

Blackwell-class GPUs run the full-density forest. On Ada or Ampere GPUs,
lower the top-level `forestPtlasMaxInstanceCountPercentage` key of the
scene's `.nvforest` file (0 to 100, default 100) if the forest does not fit in
GPU memory.

Install the Microsoft Visual C++ Redistributable
for Visual Studio 2017-2026 matching the executable (x64 or Arm64).
`vulkan-1.dll` comes with the NVIDIA
driver, and every other DLL the executable loads sits next to it. The
shaders compile at startup from the `shaders` folders shipped here.

## Running

Start `{exe}`. Without arguments it loads the first `.nvforest` file in the
`assets` folder beside it, and opens a file dialog when there is none.
{bundled}

The first scene load generates terrain and plant data and can take several
minutes. A bundled scene stores its generated cache in `assets\cache`;
other scenes use the `cachePath` in their `.nvforest` configuration (relative
to that file, or the working directory when absent). Later launches reuse
cached data, but still initialize GPU resources; startup time depends on
scene size and hardware.

Caches are derived data and can be deleted while the application is closed.
After editing scene assets, clear the scene's cache to force regeneration;
same-size file edits are not detected by the cache's filename/size checks.

Other scenes load the same way, `{exe} path\to\scene.nvforest`, or by
dragging the file onto the executable. `{exe} --help` lists every switch;
the ones most worth knowing:

| Switch | Effect |
|---|---|
| `--forcedresolution 1080` | Force the output height in pixels: 720, 1080, 1440, 1620 or 2160. |
| `--vsync 0` | Override the scene's V-Sync setting. Frame Generation needs V-Sync off. |
| `--rrpreset F` | DLSS Ray Reconstruction preset: `Default`, `D`, `E` or `F`. |
| `--play path.rec` | Replay a recorded camera path and write per-frame statistics to `stats.csv` in the working directory, which must be writable; add `--headless 1` to run without a window. |
| `--nocamerabounds` | Let the camera leave the terrain footprint. |

The application writes `log_{exe_stem}.txt` and its UI settings next to the
executable.

## Controls

Press `H` in the application for the bindings of the current mode; they switch to the gamepad layout while a gamepad
is in use.

| Key | Action |
|---|---|
| W A S D, arrow keys | Move |
| Left mouse drag | Look around |
| Scroll wheel | Movement speed |
| Shift, Ctrl | Ascend, descend (Fly mode); Shift toggles walking and running (Walk mode) |
| Space, C | Jump, crouch (Walk mode) |
| M | Cycle player mode: Walk, Fly, Aircraft |
| V | Cycle the aircraft camera |
| F, E, T | Cast a light spell, toggle the flashlight, place a torch |
| Home | Return to the start position |
| F11, Esc | Enter, leave fullscreen |

The movement keys are bound to key positions, not letters, so the same
cluster works on AZERTY or Dvorak layouts.

## What is in this folder

| Path | Contents |
|---|---|
| `{exe}` | The application. |
| `*.dll` | NVIDIA DLSS (`nvngx_*.dll`), Streamline when present (`sl.*.dll`, `NvLowLatencyVk.dll`), the Slang compiler and shaderc. |
| `shaders\`, `libs\ommlod\` | GLSL and Slang sources compiled at startup. |
| `assets\` (when bundled) | The packaged configuration, referenced scene content and available asset notices. |
| `PACKAGE-LICENSES\` | License texts for everything listed below. |

## Licenses

The application is licensed under the Apache License 2.0; see `LICENSE`.
Third-party software it contains or ships with:

| Component | License text |
|---|---|
| cereal, Eigen, LASzip, meshoptimizer (forked and modified), miniaudio, tinyxml2, minimal AgX | `PACKAGE-LICENSES\*-LICENSE*` |
| nvpro_core2 and its dependencies | `PACKAGE-LICENSES\nvpro_core2-LICENSE`, `PACKAGE-LICENSES\nvpro_core2\` |
| NVIDIA DLSS (`nvngx_dlss.dll`, `nvngx_dlssd.dll`) | `PACKAGE-LICENSES\DLSS-LICENSE.txt` |
| NVIDIA Streamline, DLSS Frame Generation, Reflex, NIS, Nsight Perf (`sl.nvperf.dll`), when present | `PACKAGE-LICENSES\streamline\` |
| Slang (`slang-compiler.dll`, `slang-glslang.dll`) | `PACKAGE-LICENSES\slang-LICENSE`, and for the glslang and SPIRV-Tools code it contains `PACKAGE-LICENSES\glslang-LICENSE.txt`, `PACKAGE-LICENSES\SPIRV-Tools-LICENSE.txt` |
| SPIRV-Tools optimizer, statically linked from the LunarG Vulkan SDK | `PACKAGE-LICENSES\SPIRV-Tools-LICENSE.txt` |
| shaderc (`shaderc_shared.dll`), from the LunarG Vulkan SDK | `PACKAGE-LICENSES\shaderc-LICENSE.txt`, `PACKAGE-LICENSES\VulkanSDK-LICENSE.txt`, and for the glslang and SPIRV-Tools code it contains `PACKAGE-LICENSES\glslang-LICENSE.txt`, `PACKAGE-LICENSES\SPIRV-Tools-LICENSE.txt` |

This application statically links LASzip (<https://github.com/LASzip/LASzip>),
licensed under the GNU LGPL v2.1 (`PACKAGE-LICENSES\LASzip-LICENSE.md`). The
complete source of LASzip and of this application, sufficient to modify LASzip
and relink the executable, is available at
<https://github.com/nvpro-samples/vk_forest_ray_tracing> (submodule
`external/LASzip`).

Bundled assets have their own license terms. Read the notices under `assets`,
including `assets\README.md` and `assets\LICENSE` when present; the
application's Apache-2.0 license does not cover scene content.
