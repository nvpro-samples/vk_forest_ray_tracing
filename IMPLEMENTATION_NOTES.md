# Implementation Notes

Architectural orientation for the Vulkan ray-tracing forest demo. Intended for
a graphics/Vulkan engineer reading the code for the first time. For controls
and assets see [README.md](README.md); for command-line switches, build-time
defines and CMake options see [docs/REFERENCE.md](docs/REFERENCE.md).

The application demonstrates real-time ray-traced rendering of a dynamic
foliage-and-terrain scene at scale, using three Vulkan
features:

- **PTLAS** (`VK_NV_partitioned_acceleration_structure`) — partitioned TLAS,
  lets the renderer rebuild only the partitions of an enormous instance
  set whose instances changed.
- **CLAS** (`VK_NV_cluster_acceleration_structure`) — cluster-level
  acceleration structures, used by the runtime terrain tessellator and the
  forest plant-LOD geometries.
- **Opacity Micromaps (OMM)** — per-triangle 1-bit (2-state) opacity grids
  baked from foliage geometry at scene load (and cached), dropping any-hit
  cost on hundreds of millions of microtriangles. The library that bakes /
  packs / serves OMM data lives at [libs/ommlod/](libs/ommlod/) — see its
  [IMPLEMENTATION_NOTES.md](libs/ommlod/IMPLEMENTATION_NOTES.md) and
  [INTEGRATION_NOTES.md](libs/ommlod/INTEGRATION_NOTES.md).

Frame-generation (DLSS-G, Reflex, PCL) and ray-reconstruction (DLSS-RR) are
integrated through Streamline + raw NGX respectively (see "Upscaling and
frame generation" below).

## Repository layout

```
src/                  Application code
  main.cpp                 Entry point, init/teardown order, CLI registration,
                           Streamline VUID filter.
  app_common.hpp           Shared UI / config limits, the terrain-type table,
                           the environment-flag helper.
  app_config.{cpp,hpp}     .nvforest (JSON) load/save; CLI defaults come from
                           it (round-trips unknown keys).
  app_ui.hpp, app_ui_*.cpp ImGui: frame glue, basic/advanced panels,
                           key-bindings overlay, native save dialog.
  app_resources.{h,hpp,cpp}, app_resources.rc.in
                           Embedded splash/icon RCDATA + Win32 helpers
                           (the .rc is configured by CMake).
  elem_fg_title.{cpp,hpp}  Window-title element that also shows the DLSS-G
                           frame multiplier.
  forest_element.{cpp,hpp} The nvapp element the app runs.
  loading_screen.{cpp,hpp} Splash + log overlay + worker-to-render-thread
                           dispatch used while init runs.
  camera_path.{cpp,hpp}    CameraPathPlugin: waypoint camera paths built on
                           nvutils::CameraManipulator presets.
  fatal_error_log.{cpp,hpp} std::terminate / abort hooks that log the reason
                           before the process ends.
  project_identity.hpp     Streamline / NGX project GUID and engine version.

  forest/        Plant ingestion, LOD baking, asset/layout caches, runtime
                 plant instancing pipeline, OMM bake wiring.
  terrain/       Heightmap ingest (LAZ / maps), stamp baking, runtime
                 tessellation tables and dispatcher, water bake.
  scene/         SceneVk registry and per-domain GPU writers: lights +
                 light grid, wind, aircraft, scattered objects, player wake,
                 GLTF loader, noise texture, cache streams.
  renderer/      Renderer + RenderSubsystems (sky, G-buffer, acceleration
                 structures, RT pipelines, player/aircraft probes),
                 descriptor-heap manager, per-frame schedule.
  postprocess/   Fog ray march, DLSS-RR guide cleanup, DLSS state,
                 compositing (bloom, local + eye adaptation), P010 encoder.
  input/         Mouse+keyboard, gamepad, player FSM (Fly / Walk / Aircraft).
  audio/         miniaudio-based audio system + procedural aircraft drive.
  auxiliary/     DLSS-RR (NGX), Streamline (DLSS-G / Reflex / PCL), camera
                 recording, screenshots, video capture, the `--bench` A/B
                 benchmark (spec in docs/REFERENCE.md).

shaders/       GPU code (GLSL + .h shared shader I/O headers).
  forest/        Multi-pass plant instancing, plant hit-shader
                 utilities, OMM lookups, plant instancing for the stamp bake.
  terrain/       Multi-pass tessellation/CLAS/BLAS pipeline, heightmap bake,
                 terrain materials, stamp utilities.
  scene/         Lights + light grid, wind solver, aircraft, scattered
                 objects, player/aircraft probes, noise bake, BC compress.
  postprocess/   Fog march/apply, DLSS guide cleanup, compositing, P010.
  renderer/      Ray-tracing pipelines (rgen/rmiss/rchit), sky envmap +
                 importance map, froxel volumetrics; shared payload,
                 bindings, cull mask.
  nvvkhl/        Locally modified copies of nvpro_core's nvvkhl shader
                 headers (BSDFs, materials, sky, tonemap); see its README.
  shaderio_core.h, heap_resources.h, misc_utils.h, gl_nv_partitioned_acc.h
                 Cross-cutting utilities (root-only headers).

libs/ommlod/   Self-contained C ABI library for plant LOD + OMM baking.

tests/         Backend, application-shell, screenshot-encoding and offline
               audio tests, packaging tests, compile-only shader header checks.

external/      Submodules: cereal, eigen, LASzip, miniaudio, tinyxml2.
               meshoptimizer is vendored in-tree (modified fork, src/ only).
nvpro_core2/   Submodule (or fetched by cmake/FindNvproCore2.cmake)
               providing nvvk, nvapp, nvslang, etc.
cmake/         FindNvproCore2.cmake (nvpro_core2 provides FindNGX.cmake).
docs/          REFERENCE.md (command line, build options, user interface),
               partitioned_tlas.png (referenced from "Forest module" below) and
               package_readme.md (template of the package README).
media/         Splash image and icon embedded into the executable.
recordings/    Sample camera recordings (.rec) for --play.
package.py     Assembles the redistributable folder.
```

## Top-level objects

The application instantiates a single `nvapp::Application` and attaches one
`ForestElement` to it. Everything else is owned through that:

- `ForestElement` (`src/forest_element.{hpp,cpp}`) — implements the nvapp
  element callbacks (`onAttach`, `onDetach`, `onResize`, `onUIMenu`,
  `onUIRender`, `onPreRender`, `onRender`). Owns the `Renderer`, the
  `InputSystem` (`Player`, `MouseKeyboardController`, `GamepadController`),
  the `AudioSystem`, the `VideoCaptureSystem`, the loader thread that runs
  the renderer's init stages, and the startup config chooser. The camera
  manipulator is the shared `g_cameraManip`.

- `Renderer` (`src/renderer/renderer.{hpp,cpp}`) — the heavy lifter.
  Aggregates the scene subsystems by composition:
    - `forestgen::Forest` + `ForestVk` (CPU-side baked plant data +
      GPU-side runtime plant instancing pipeline)
    - `terraingen::Terrain` + `TerrainVk` (heightmap data + runtime
      tessellation table & cluster pipeline)
    - `SceneVk` (central registry: materials, geometries, instances,
      lights, light grid)
    - `LightsVk`, `WindVk`, `AircraftVk` (+ the aircraft fleet),
      `ScatteredObjectsVk` (per-domain GPU writers; data is registered
      into `SceneVk`'s shared tables)
    - `NoiseTexture` (pre-baked 3D noise for clouds, fog and froxels)
    - `CameraRecording` (timed camera path serializer)
  Plus a single `RenderSubsystems m_render` aggregator
  ([src/renderer/render_subsystems.hpp](src/renderer/render_subsystems.hpp))
  containing the renderer-internal GPU resources:
    - `sky` (`SkyEnvMap`) — RGBA32F lat/long sky envmap, re-baked when the
      sky parameters change.
    - `gBuffer` (`GBuffer`) — two `nvvk::RenderTarget`: `main`, the
      render-resolution attachment set (color, AO, depth, diffuse/specular
      albedo, normal-roughness, motion vectors, specular motion vectors), and
      `dlssOut`, the display-resolution DLSS output.
    - `accel` (`AccelerationStructures`) — PTLAS by default, or a classic
      TLAS when `useRegularTlas` is set (mutually exclusive backends).
    - `rtPipeline` (`RayTracingPipeline`) — three SBT variants (Minimal,
      AuxBuffers, BeautyGI), see "Ray-tracing pipelines" below.
    - `postprocess` (`PostProcess`) — `fog` (`FogRayMarch`), `comp`
      (`Compositing`), `guide` (`GuideCleanup`), `dlss` (`Dlss`: NGX
      `rayReconstruction`, `streamline`, FG hudless buffer), `p010`
      (`P010Encode`).
    - `playerProbe`, `aircraftProbe` — one-workgroup ray casts against the
      TLAS that drive walk-mode collision / climbing and aircraft clearance.

- `appconfig::Config` (`src/app_config.{cpp,hpp}`) — the forest
  configuration: a `.nvforest` file whose payload is plain JSON, passed
  via `--forest` / `-f` or as a bare positional argument. With neither, the
  app takes the alphabetically first `.nvforest` in an `assets` folder
  beside the executable. With no arguments and no bundled config, it opens
  a file dialog.

  `main()` registers options once and parses them to select the config,
  including arguments expanded from `--configfile`. It loads the selected
  config, then parses the same arguments again so their settings override
  file defaults. Repeated arguments use their last occurrence. UI controls
  edit the active settings. `loadFromFile` / `saveAllParameters` preserve unknown keys via a
  raw-text round-trip; a few load-time keys also accept snake_case or
  all-lowercase aliases (`scatterradius`, `sl_project_id`, the terrain map
  keys), and saves emit camelCase.

  Only `.nvforest` files are accepted; any other extension is rejected
  with an error.

## Init order (load-bearing)

`main.cpp` builds the stack in exactly this order. Reordering breaks
Streamline's manual hooks for `vkCreateSwapchainKHR`, `vkAcquireNextImageKHR`,
`vkQueuePresentKHR`, `vkDeviceWaitIdle`.

```
1. Forest config load, then CLI parse  → appconfig::Config
2. nvvk::Context                      → device, queues, debug utils
3. StreamlineIntegration::init        → ONLY before nvapp; patches the
                                         Vulkan loader's globals.
4. nvapp::Application::init           → swapchain, ImGui, profiler, UI
5. NgxContext::init                   → DLSS-RR, hooked through SL when
                                         SL is present.
6. Renderer init stages              → ForestElement::onAttach calls
                                         beginStagedInit; onUIRender then
                                         spawns the worker thread that runs
                                         the stages: Vulkan resources, GLSL/Slang
                                         compilation, BLAS/PTLAS allocation,
                                         baked plant LODs, terrain
                                         heightmap, OMM baking.
```

With no argument on the command line, step 1 runs on built-in defaults and
the forest configuration is chosen later: `ForestElement` paints the splash
on its first frame and then invokes the chooser installed by
`runApplication` (`promptForForestConfig`), which loads the `.nvforest`,
re-runs `parseCommandLineAndLoadConfig` with it, applies the UI parameters
and `configureRendererFromConfig`, and only then lets the staged renderer
init start. Only `hdr` (swapchain format, step 4) and the
Streamline `projectId` / `applicationId` are read before the window exists;
on this path they keep their defaults, and everything else is applied by
the late load.

Teardown is the mirror image. `Renderer::deinit()` runs `Dlss::deinit`,
which waits for the device, releases the NGX features
(`DlssRayReconstruction::deinit`) through the still-loaded SL interposer and
then calls `StreamlineIntegration::deinit` (`slShutdown()`); afterwards the
app deinits `NgxContext`, then `vkContext`. The interposer DLL is never
unloaded (see "Upscaling and frame generation"; the requirements-query probe
in `upscale_streamline.cpp` loads and frees its own temporary copy before any
hooks are installed).

### Threaded loading

Renderer initialization is split into the `Renderer::InitStage` sequence
(`kAlloc`, `kBuffers`, `kScene`, `kRtxPipe`, `kAuxPipes`, `kSky`, `kAccel`,
`kGBuffer`) and run on a worker thread spawned from
`ForestElement::onUIRender`, so the render loop keeps painting the splash
(`LoadingScreen`) and the log while the scene builds. Two rules make that
safe:

- **The render thread owns the queue.** The device is created with
  `VK_KHR_internally_synchronized_queues`, so queue access needs no
  application mutex, but submission and device-idle waits still follow one
  ownership model (the same as vk_gltf_renderer's TimelinePipeline): workers
  prepare work and hand submits (upload batches included,
  `Resources::flushUploads`; the exception is an uploader batch that passes
  its 4 GiB flush size, which submits from the loader thread) back through
  `LoadingScreen::dispatchToMainThreadAndWait`, which the render thread
  drains from `onUIRender` *and* from `onUIMenu` — the latter because
  `drawFrame` (and therefore `onUIRender`) is skipped whenever
  `prepareFrameResources` fails, i.e. on any window resize or move.
- **The splash is paced.** Between handoffs the render thread waits in
  `LoadingScreen::waitForMainThreadTask` for up to one frame budget. A queued
  task wakes it immediately, keeping loader latency low without busy-spinning.

The pipeline-building stages (`kRtxPipe`, `kAuxPipes`) also run on the
render thread, serializing pipeline creation with splash submissions.
`FOREST_LOADER_PROBE` polls device liveness once per splash frame and logs
the active init stage for diagnostics.

Scene uploads use the renderer's `AsyncUploader` on the rendering queue.
Check each `append*` result, then call `Resources::flushUploads()` before
submitting commands that consume the uploaded data. It submits copies without
waiting; `Resources::finishUploads()` also waits for completion. Keep destination
resources alive until their copies complete, and release completed staging
allocations after loading and during frame maintenance.

## Per-frame pipeline

CPU readback and mapped-buffer updates require the preceding submission to
finish before the next frame starts. Interactive rendering requests one
frame in flight; headless rendering explicitly waits for the preceding
frame in `ForestElement::onUIRender`, which then (in every mode) invalidates
the host readback allocations before the CPU reads them. Preserve this ordering if you change
frame buffering or move the readback consumers.

`Renderer::render(cmd)` is a short orchestrator over private phase helpers,
interleaved with full `memoryBarrier(cmd)` calls so the dispatch graph stays
trivially correct. Debug-utils scopes (`NVVK_DBG_SCOPE`) label the frame for
RenderDoc / Nsight Graphics captures. The phases, in order:

```
1. Clock advance, light / flashlight animation.
2. RT pipeline validity guard (early-out on invalid shaders).
3. Playback bookkeeping (this frame's recorded camera, recording advance,
   stats CSV), then resetProgressiveAccumIfCameraChanged, so a cut in a
   recording restarts accumulation on the frame it happens.
4. Acceleration-structure rebuild on a PTLAS <-> TLAS toggle.
5. Selection / pick resolve, per-frame buffer zeroing.
6. Projection matrix, FrameInfo upload, sky env-map update (if dirty).
7. Wind simulation (zero step while paused), then the instance writers
   (forest, terrain, lights, scattered objects, light grid, aircraft), then
   the TLAS build (vkCmdBuildAccelerationStructuresKHR) or PTLAS build
   (vkCmdBuildPartitionedAccelerationStructuresNV).
8. Froxel volumetrics (updateFroxelOrFogDisable) — a fog / dust
   transmittance volume, sampled only by the compositing visibility blur; the
   fog march evaluates the densities directly. Runs when fog
   contributes extinction; the wind-speed overlay alone only uploads
   FroxelConfig.
9. Ray-tracing dispatch: one of the three pipelines, chosen by render mode.
10. Fog compute, two dispatches: the veil march (only when fog or the
    wind overlay is on) and the apply, which runs even with fog off
    because it also owns the firefly clamp, the progressive accumulation
    and the haze guide. Then player / aircraft probe dispatch, readback
    copy, heap -> descriptor-set flip, guide cleanup, DLSS-RR.
11. Compositing: visibility-blur copy, luma + local adaptation, bloom
    (Kawase), tonemap + eye adaptation.
12. Finalize: stash Streamline's previous matrices, advance
    `m_pushConst.frameIndex` and (outside playback) `m_frameNbr`, record stats /
    camera frames.
```

ImGui drawing, the DLSS-G hudless blit and the P010 encode for HDR video
capture happen in `ForestElement` around `Renderer::render`, not inside it.

DLSS-G runs *outside* the rendered frame. Streamline's interposer hooks
`vkQueuePresentKHR` and inserts N generated frames around our one rendered
frame; the application sees only the original Render -> Present flow.

## Ray-tracing pipelines

Three independent heap-driven pipelines, each with its own SBT but sharing the
TLAS, are built up-front in
[src/renderer/ray_tracing_pipeline.{hpp,cpp}](src/renderer/ray_tracing_pipeline.hpp)
(`RayTracingPipeline::Kind`):

- `eMinimal` — the diagnostic raygen behind `MODE_MINIMAL`: the least
  work that still exercises the whole pipeline path. Tiny payload
  (`MinimalHitPayload`), one rgen, one rmiss, and one closest-hit shader
  bound to all three hit-group slots. Like `eAuxBuffers`, it bypasses
  DLSS-RR.
- `eBeautyGlobalIllumination` — primary lighting + GI, full `HitPayload`,
  same 5-stage layout. The only kind DLSS-RR runs on (`Dlss::currentMode`
  returns the configured mode for `MODE_BEAUTY_GI` /
  `MODE_UPDATED_PARTITIONS` and `eOff` otherwise).
- `eAuxBuffers` — backs every debug render mode (heatmap, instances,
  BLAS, LOD, wireframe, ...) — see `Renderer::getCurrentPipeline`. It
  writes color and AO only; the DLSS-RR guides (motion vectors,
  world normals, roughness, specular albedo) come from the beauty pass.
  Uses the
  same `HitPayload` but with `FOREST_AUX_SHADER` defined; the define
  *changes the size of `HitPayload`* (it adds `color`, `primary` and
  `primaryHitId`, see `shaders/renderer/payload.h`), so every shader bound
  into the `eAuxBuffers` SBT (rgen, rmiss, every rchit) must define it
  before the payload header is included. Otherwise the pipeline silently
  fails SPIR-V validation at create.

Each pipeline lays out its 5 stages identically
(`shader_hit_groups::Stage`):

| Group | Shader                | Bound to                           |
|-------|-----------------------|------------------------------------|
| 0     | raygen                | dispatched once per pixel          |
| 1     | miss                  | shared                             |
| 2     | closest-hit (generic) | hit-group offset 0 (forest, scattered, aircraft) |
| 3     | closest-hit (terrain) | hit-group offset 1 (terrain)       |
| 4     | closest-hit (lights)  | hit-group offset 2 (light spheres) |

Hit-group selection is encoded per (P)TLAS instance via
`instanceContributionToHitGroupIndex` (`instanceShaderBindingTableRecordOffset`
on the classic TLAS path), set by each domain's
`*_write_instances.comp.glsl`. The SBT layout for all three pipelines must
stay in lock-step or rays will jump into the wrong shader on hit.

`shaders/renderer/raytrace_cull_mask.h` allocates the 8-bit instance mask:

| Bit    | Meaning                                                              |
|--------|----------------------------------------------------------------------|
| 0      | Emissive light spheres. Seen by primary and bounce (GI) rays; shadow rays skip them. |
| 1      | `RT_INSTANCE_VISIBILITY_SOLID_BIT` — geometry the player can stand on or is blocked by (terrain, non-foliage scatter). Read only by the player probe. |
| 2      | `RT_INSTANCE_VISIBILITY_BULKY_BIT` — geometry an aircraft must not fly into (everything solid plus forest plants). Read only by the aircraft probe. |
| 3..6   | Default geometry bucket; set by every world-geometry writer.         |
| 7      | `RT_INSTANCE_VISIBILITY_SELECTED_BIT` — the user-selected plant / instance for isolation debug views. |

Lights, scattered objects and aircraft write the named masks from that
header: `RT_INSTANCE_MASK_LIGHT` (`0x01`), `RT_INSTANCE_MASK_DEFAULT`
(`0x7F`) or `RT_INSTANCE_MASK_GROUND_COVER` for foliage scatter, and
`RT_INSTANCE_MASK_AIRCRAFT` (the last two clear both solid and bulky).
Terrain and forest write literal masks: terrain uses `0xFF` (every bit,
including 0 and 7); forest plants use `0xFF` with the solid bit cleared
(`0xFD`), and while a plant is selected the other plants drop bit 7
(`0x7D`). Primary and bounce rays trace
with `0xFF` (`rtCullMaskPrimary`), shadow rays with `0xFE` so lights never
shadow (`rtCullMaskShadow`); the isolation view tightens both to `0x80`.
Adding a new geometry kind requires a bit here and an updated
`*_write_instances.comp.glsl` on the writer side.

## Forest module (`src/forest/`)

The forest module is the largest in the project and the highest-impact
performance pillar. This is where the project's ray-tracing thesis
lives: keep millions of plant instances renderable and animated by
shifting all per-frame work to the GPU and rebuilding only the parts of
the acceleration structure that actually changed, using
[`VK_NV_partitioned_acceleration_structure`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_NV_partitioned_acceleration_structure.html)
(PTLAS) as the substrate. The extension splits the TLAS into partitions
that are rebuilt independently, with per-instance indirect update
granularity and a global partition optimized for frequent updates:

![Partitioned TLAS overview](docs/partitioned_tlas.png)

### What the module owns

1. **Asset ingestion** — the SpeedTree XML loader
   (`forest_loader_speedtree_xml.cpp`) feeds a flat `Plant` list; the biome
   loader collects `.xml` files only.
2. **Plant LOD baking** (`src/forest/plant_lod/`) — runs once at scene load.
3. **Caches** (`forest_generator_cache.cpp`) — the asset cache (baked
   plants, geometries, OMM descriptors; `FOREST_ASSET_CACHE_VERSION`; the
   baked OMM data lives in the `_omm_data_` side-car) and the layout
   cache (plant scattering; `FOREST_LAYOUT_CACHE_VERSION`), the former
   zstd-compressed through `scene/cache_stream.hpp`, the latter a flat
   uncompressed POD file, so future runs skip the bake.
4. **Per-frame GPU pipeline** (`src/forest/forest_vk*.cpp`) — the
   per-frame multi-pass plant instancing chain (described below).
5. **BLAS / cluster construction and OMM wiring** (`forest_vk_accel.cpp`,
   `forest_vk_clusters.cpp`).

### Bake-time pipeline (one-shot per scene)

The bake produces every artifact the runtime needs to instance a plant
without further CPU cost. It runs at scene load (or is restored from
the asset cache):

1. **Loaders → flat plant list.** Each `Plant` lists, per LOD, indices
   into the forest-wide `Forest::elements` (geometry index, transform,
   material index and one bone weight each) and owns one skeleton per LOD;
   geometries (shared between the plants of a folder when mesh names and
   sizes match) and materials live in forest-wide arrays.
2. **Bone animation parameters.** `plant_lod::computeBoneAnimationParams`
   (`plant_lod_bone_fit.cpp`) initializes per-bone sway / lean amplitudes
   from the LOD-0 skeleton topology (bone depth, leaf bones) and the plant
   type's rigidity; they feed the LOD-0 wind animation and the
   per-LOD fits below.
3. **Family partitioning (DSU).** `plant_lod::bakePlantLods` partitions
   plants into *families* via a Disjoint-Set Union over shared
   geometries: two plants are in the same family iff they share any
   geometry. Families are independent and are baked on separate threads.
4. **Per-family bake (parallel)** — for each family:
   - **LOD geometry simplification** — `libs/ommlod/`'s simplifier
     (meshoptimizer collapse history) is queried at increasing error
     budgets; `ommlod_simplify` re-extracts the index buffer at each
     error. With clusters (the default), LOD 1 builds per-bone CLAS shared
     by every intermediate LOD, each adding only a cluster BLAS; LOD 0 and
     the final LOD keep regular BLASes. Without clusters each LOD has its
     own geometry.
   - **Skeleton merging** — `ommlod_createBoneMergeSchedule` produces a
     *bone-merge schedule*: as the geometry simplifies, low-motion bones
     are merged into their parent, and `fitLodBoneAnimationFromElements`
     refits the reduced skeleton's wind response so every LOD is driven by
     the same animation parameters.
   - **OMM proxy generation** — `plant_lod_omm_proxy.cpp` converts plant
     geometry to `ommlod_createOmmProxies` inputs and produces OMM proxies
     (per source geometry for LOD 1, optionally per merged bone, and a
     3-triangle AABB proxy for the final LOD): a coarser surface to bake
     the opacity micromap onto so
     the OMM cost scales with surface area, not triangle count. The bake is
     tuned through the library's own `ommlod_OmmOptions`, filled from
     `ommlod_getDefaultOmmOptions()` in `plant_lod_bake.cpp` and
     `plant_lod_omm_proxy.cpp`.
   Group OMM proxies (`plant_lod::createGroupOmmGeometry`) are built after
   scattering on every run and are not cached.
5. **CPU cache write.** `loadOrBuildForestAssets` (`forest_generator.cpp`)
   calls `saveForestAssetCache` (`forest_generator_cache.cpp`) before any
   GPU work. The asset cache stores
   the plants, LOD geometries and OMM proxy descriptors produced above.
   The inputs only the GPU OMM bake needs — per-source-triangle arrays
   and `eGeometryTemporary` geometry — go to a `_bake_inputs_` side-car
   (`ForestBakeInputs`), because a warm run that finds the
   `_omm_data_` cache never reads them. When both side-cars are missing
   or unreadable, the assets are rebuilt.
6. **GPU OMM bake** (later, in `ForestVk::init`; `forest_vk_accel.cpp`,
   `generateOpacityMicromapData`, with `buildOmmDescsForGeometry` as the
   single source of `ommlod_OmmDesc` construction) — a two-pass GPU
   dispatch through `ommlod_vk_recordBake` (heap-only pipeline, bake
   TLAS passed as a device address):
   - Pass 0 writes the opacity bits and allocates sparse blocks, counting
     the fragments that need a per-fragment record into an atomic counter.
   - The host reads the counter and allocates two sparse records per fragment
     (front and back). A zero counter fails the bake.
   - Before pass 1, the host builds the shared hardware OMM array and the
     proxy BLASes / CLASes that reference it. Each geometry's triangle-to-OMM
     indices address that common array.
   - Pass 1 writes the front/back sparse shading records (UV, normal, AO and
     material offset). Hardware opacity and sparse shading remain separate
     resources at runtime.
   - `writeOmmData` then saves the baked GPU buffers (opacity data,
     sparse blocks, sparse data) to the `_omm_data_` cache, which
     `readOmmData` restores on a warm run instead of baking.

### Per-frame GPU pipeline

The runtime is a chain of compute dispatches in
`ForestVk::writeInstances` (in `forest_vk_write_instances.cpp`). Each
pass strictly depends on buffers produced by the previous pass,
synchronized between dispatches by `memoryBarrier()` (`scene_vk.cpp`), a
full sync1 `vkCmdPipelineBarrier` with `ALL_COMMANDS` on both sides. The whole
pipeline operates in a *2D quadtree zone partition* of the terrain:
every plant in the world sits in a leaf zone. A zone owns a PTLAS
*partition* when it holds at most `ZONES_MAX_INSTANCES` instances (leaves
may exceed it) and its parent overflows; a leaf inherits the partition of
its nearest owning ancestor. Instances whose zone has none (the whole forest
fits in one zone), whose zone found no slot in the full partition hash table,
or whose LOD sets the "Global partition" flag, go to the global partition, which also
holds the per-frame dynamic instances (lights, aircraft, scattered objects).

```
1. forest_1_cleanup_partitions            (zero per-zone counters)
2. forest_2_update_groups                 (per-group INDIVIDUAL/GEOMETRY/HEIGHTMAP FSM)
3. forest_3_register_plants               (per-plant LOD pick + alloc requests)
3.z1 forest_3_z1_propagate_zone_occupancy (quadtree bottom-up sum)
3.z2 forest_3_z2_allocate_partitions      (zone -> PTLAS partition hash)
3.z3 forest_3_z3_finalize_partitions      (leaf zones inherit ancestor partitions)
4. forest_4_cleanup_items                 (recycle slots, refresh previousTransform)
5. forest_5_allocate_plants               (pull free items from ring buffer)
6. forest_6_write_instances               (emit TLAS/PTLAS instance records)
```

Plants are animated as per-node rigid instance transforms: the wind-driven
bone transforms are evaluated per instance in pass 6
(`computeNodeBoneTransform3x4`). There is no vertex skinning.

**1. Cleanup partitions.** Zero per-zone instance counters and reduce the
free-item ring head modulo the ring size (it only grows otherwise, and the
32-bit counter would wrap). Frame 0 also initializes the zone-to-partition
hash table and the per-zone partition info.

**2. Update groups.** Plants are binned into *groups*: a 128 m terrain
cell × a size layer (one layer for medium/large plants, the others for
small plants by LOD transition distance). Each group is in one of three
states:
- `GROUP_STATE_INDIVIDUAL` — each plant is rendered as a separate
  instance.
- `GROUP_STATE_GEOMETRY` — the whole group is rendered as one merged
  geometry instance (one BLAS merging each plant's coarsest-LOD OMM proxy;
  only groups that contain a medium or large plant have one).
- `GROUP_STATE_HEIGHTMAP` — the group has been baked into the terrain
  heightmap; no plant geometry is rendered at all (used at distance).

The shader evaluates each group's distance and frustum state and records
state transitions as group ops. A transition out of `HEIGHTMAP` sets
`GROUP_OP_FLAG_EXITING_HEIGHTMAP` on the op so pass 3 can XOR the
per-group `stampMap` delta into / out of the live heightmap material
map. XOR is self-inverse, so the same delta toggling twice undoes itself —
there is no separate "undo" buffer to keep in sync.

**3. Register plants.** Per-plant LOD pick. For each plant in a group
touched by a group op:
- Pick the LOD from the projected screen footprint (camera distance divided
  by the plant's size), with frustum-based demotion and the wind /
  visibility / freeze / min-max overrides.
- Atomic-increment the per-zone counter for the plant's leaf zone.
- On a LOD change, append an alloc request to the *bucket* whose slot size
  fits the plant's node count (`computeAllocBucket`,
  `allocBucketSlotSizes[]`) and bump that bucket's dispatch group count,
  so pass 5 can claim same-sized item runs per dispatch.

**3.z1 Propagate zone occupancy.** Quadtree bottom-up sum of zone
counters, one dispatch per mip level. After this pass every internal
zone holds the total instance count of its subtree.

**3.z2 Allocate partitions.** A lock-free open-addressing hash table
(`scene.zonePerPartition`) maps zones with non-zero counts to PTLAS
partition indices: `atomicCompSwap` claims or releases a slot, linear
probing with a `wangHash` rehash every 32 probes handles collisions, and
after 1024 probes the zone falls back to
`VK_PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV`. A zone
needs its own partition iff its count is non-zero and fits
`ZONES_MAX_INSTANCES` (or it is a leaf) while its parent overflows. The
budget of partitions matches what the driver can rebuild in a frame —
exceeding it is recoverable (overflow zones just go global) but expensive.

**3.z3 Finalize partitions.** Leaves inherit ancestor partition
indices, so any zone whose effective partition changed gets flagged
for `forest_6` to emit a PTLAS write for every plant in it.

**4. Cleanup items.** For each *active item* (item = a slot in the
plant ring buffer):
- Refresh `previousTransform` if `INSTANCE_FLAG_TRANSFORM_CHANGED` is
  set (used by motion vector generation).
- Request PTLAS removal on render-mode flip.
- Recycle the slot to the ring buffer when the plant becomes inactive.

The free list is a ring indexed by `(freeItemsBegin + freeItemsCount) %
itemsListsCount`. Recycle is just `freeItemsCount++`.

**5. Allocate plants.** One dispatch per bucket (`shaderIO.passId` is the
bucket index). Pull the bucket's (plant, node) requests, claim free items,
bind metadata. Uses `atomicAdd(freeItemsCount, -1)` then puts the counter
back if it goes negative — meaning there were no spare slots and the
alloc must be canceled. Cancellations are counted in
`canceledAllocations`; the ring is sized once at load from the
instance budget and never grows, so the CPU logs a rate-limited warning
that the budget was exceeded and the adaptive LOD budget pulls the LOD
distances in.

**6. Write instances.** Emit the final `VkAccelerationStructure
InstanceKHR` records (for TLAS) or PTLAS write descriptors. PTLAS
update descriptors (UPDATE_INSTANCE, refreshing a resident plant that only
switched LOD instead of rewriting it) exist only when the compile-time
switch `FOREST_PTLAS_UPDATE_PATH` in `src/renderer/accel_partitioned.hpp`
is 1; it is 0, and the path is kept as an API demonstration.
Each thread classifies its item into one of seven paths (inactive,
removal, invalid plant, skip-visibility, skip-animation, skip-bounds, full)
and emits zero or one instance per path. Subgroup-cooperative atomicAdd
packs the writes: `subgroupBallotExclusiveBitCount` produces per-thread
offsets within the subgroup, then a single subgroup-wide
`atomicAdd(globalCount, subgroupBallotBitCount(ballot))` reserves the
slice. This collapses what would otherwise be one atomic per active thread
into one per active subgroup.

After pass 6, the readback counters (`ForestShaderOutput`) are copied to
the host for the Stats panel, the overflow and invalid-LOD warnings, the
adaptive LOD budget, the alt-click pick, the player-wake foliage sound,
bench mode, the stats CSV and the FOREST_DEBUG_TLAS dump. The TLAS / PTLAS
builds do not depend on them: PTLAS storage is sized at load and the
per-frame builds read GPU-written counts.

### Why this layout works

The pipeline is structured so that **per-frame CPU work is constant**
(submit a small number of dispatches with indirect counts) and
**per-frame GPU work scales with what changed** (only zones whose
plant population changed enter the PTLAS rebuild). The choreography
between zones, partitions and ring-buffered items is what lets the
demo carry millions of plants while only paying for the deltas.

### Material index sentinels

Plant (OMM proxy) triangles carry a *negative* `materialIndex`:
`<= -STAMP_MATERIAL_ID_FIRST` (that is `<= -2`, the same boundary as
ommlod's `OMMLOD_OMM_MATERIAL_MICROMAP_BASE`), and
`materialIndexToOmmIndex(m) = -m - 2` recovers the OMM index — see
[libs/ommlod/IMPLEMENTATION_NOTES.md](libs/ommlod/IMPLEMENTATION_NOTES.md)
for the full encoding. Decode happens in
[shaders/terrain/stamp_utils.h](shaders/terrain/stamp_utils.h)
(`isPlantMaterialIndex`, `materialIndexToOmmIndex`).

## Terrain module (`src/terrain/`)

Terrain is rebuilt every frame from a base heightmap via *runtime
tessellation* feeding [`VK_NV_cluster_acceleration_structure`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_NV_cluster_acceleration_structure.html)
(CLAS). The pipeline produces a fresh BLAS each frame so dynamic plant
stamps and downwash-driven water waves show up without re-baking. There is no static terrain mesh on the GPU — the
geometry is materialized every frame from the heightmap by compute
shaders, the same way a shader-only fluid sim would.

### What the module owns

**Heightmap ingestion**
- `terrain_loader_laz.cpp` — LAZ point-cloud ingest (described below).
- `terrain_loader_maps.cpp` — heightmaps from image files (map spec).
- `terrain_generator.cpp` — `createTerrain()`: loads the `Terrain` from the
  asset cache or builds it with one of three generators (map spec, LAZ,
  flat debug plane) and serializes it (cereal through the zstd cache
  stream), gated by `TERRAIN_ASSET_CACHE_VERSION` in
  `terrain_generator.hpp`. Bump on any layout change.

**Heightmap baking** (one-shot per scene)
- `terrain_texture_baker.{hpp,cpp}` — RT-driven plant heightmap
  stamping; emits the per-group XOR-encoded `stampMap` deltas
  that allow forest LOD switches to toggle a group's heightmap
  contribution without rebaking. Its cache is gated by
  `STAMP_CACHE_VERSION`.
- `terrain_water_bake.cpp` — water surface height map.

**Runtime tessellation tables** (one-shot, GPU-resident)
- `terrain_tessellation_table_vk.{hpp,cpp}` (+ `terrain_tessellation_table_raw.hpp`)
  — pre-builds CLAS templates indexed by edge-subdivision count: one table
  for quads, one for triangles (doubled with a winding-flipped copy that
  serves the mirrored (x, z, y) edge-factor slots, flagged by bit 15 in
  terrainTessConfig).

**Per-frame dispatcher**
- `terrain_vk.cpp` — runtime per-frame dispatcher (`TerrainVk::writeInstances`).
- `terrain_vk_maps.cpp` — GPU maps (`TerrainVk::initMaps`) and material
  variants (`TerrainVk::initMaterials`).

### LAZ ingestion pipeline

LAZ point clouds are how real-world scans land in the demo (LiDAR
output). `terrain_loader_laz.cpp` (`loadLazTerrain`) runs a sequential
chain of phase helpers over a shared `LazContext`:

1. **Header scan** — read LAZ headers across all files, compute the
   bounding box, decide grid resolution.
2. **Multi-threaded per-tile accumulators** — worker threads pull whole
   tiles from a shared atomic counter. Points falling in a tile are
   classified by their ASPRS class (`ground`, `vegetation`, `building`,
   `water`, ...) and accumulated in a private per-tile grid, which is
   spike-rejected locally before it is merged.
3. **CAS-min on float bit-pattern** — the merge into the shared grid is
   per grid cell: the lowest ground height is written with a CAS-min on
   the `uint32_t` reinterpretation of the float bit pattern, which is
   correct because IEEE-754 non-negative floats have the same total
   ordering as their unsigned bit pattern.
4. **Priority-resolved terrain type** — when multiple classes contend
   for a tile, a per-class priority decides, so that a single building
   point doesn't reclassify a forest.
5. **Flood-fill water** — connected-component fill on water-class
   tiles, then water-touching holes are snapped to the single average
   water level of all class-9 points (LiDAR shoots through water surfaces and produces gaps
   around lakes; flood-fill closes them).
6. **Bounded-radius median gap fill** — gaps not adjacent to water
   are filled with the median of a small radius around each missing
   tile.
7. **Growth loop** — iteratively fill still-missing tiles with the 3x3
   neighbor median height and most common land type until every tile is
   filled (growth reaches the whole grid from any valid tile). A grid with
   no valid cell after ingest fails the load (flat-terrain fallback).
8. **Median + MAD outlier clamp** — robust outlier detection
   (median absolute deviation) clamps points more than k×MAD from the
   local median. Spurious LiDAR returns (birds, dust) get ignored.
9. **Slope retag** — cells whose local gradient exceeds a threshold
   are retagged to `rock` so cliffs don't sprout trees: every
   non-water, non-road cell. Bare ground is not spared here (the map
   loader spares it) because in LiDAR data a cliff face *is* a cell of
   ground-class returns; the map loader's ground and snow are authored.
10. **5×5 median + bilateral filter** — denoise without softening
    edges.
11. **Thin-peak erosion** — erode single-tile-wide pillars (LiDAR
    artifacts).
12. **Gradient clamp** — limit the maximum slope between adjacent
    tiles to keep the heightmap representable in the runtime
    tessellation budget.
13. **Cliff softening** — break sharp vertical faces into a few
    intermediate steps the tessellator can resolve.
14. **Broad pillar suppression / small plateau flattening** —
    additional artifact filters.
15. **Water consistency** — snap water cells to the average water level
    and turn every other cell at or within about half a meter above that
    level (0.1% of the height range on tall terrains) into water.
16. **Ground buffer** — insert a band of ground-without-vegetation
    between rock and vegetation.

The order matters: each step assumes its predecessors have run.
Notably, the median pre-fill must happen before the slope retag
(otherwise gaps look like cliffs and get retagged) but after the
flood-fill (otherwise the median sees water as missing data).

### Heightmap baking pipeline (per scene)

Once the raw heightmap is in place, plant groups in `HEIGHTMAP` state
need to be *stamped* into it: the silhouette of distant tree groups
becomes a height bump on the terrain so the silhouette is preserved
when the plants themselves are not rendered.

`TextureBaker::bake` processes groups in ascending order of their stamp
transition distance (`endDistance`, or `min(startDistance, endDistance)`
for groups without merged geometry; ties by group index), the order in
which the runtime activates stamps, so the groups that switch to
heightmap nearest the camera stamp first. Per group:
1. `generate_plant_instances` — instantiate the group's plants into a
   per-group TLAS (regular `vkCmdBuildAccelerationStructuresKHR`,
   not PTLAS, because this is a one-shot bake).
2. `bake_heightmap_delta` — trace top-down rays per heightmap texel,
   ending at the sampled terrain height: find the highest hit on any
   plant in the group's TLAS (it holds no terrain), and accumulate the
   height delta and material id.
3. The per-group `stampMap` delta is XORed into the global map so
   subsequent groups stack on top.

After all groups are processed, `writeCache()` persists the per-group
deltas so a warm start re-uploads them without re-tracing. The stamp map
is not folded into the heightmap: the tessellator reads it at runtime
through `TerrainBuilding::stampMap` (`terrain_tessellation.h`).
`shaders/terrain/normalize_displacement.comp.glsl` is unrelated to this
bake; `SceneVk` runs it on material displacement textures at load time to
recenter them around 0.5 (a reduction pass, then a normalize pass).

The XOR encoding of `stampMap` is the trick that makes runtime
forest LOD switching cheap: when a group enters or leaves
`HEIGHTMAP`, `forest_3_register_plants` simply XORs the same delta into
the live map. There is no per-group "this is currently stamped"
bookkeeping.

### Per-frame runtime tessellation pipeline

Every pass and buffer below is sized by one grid hierarchy (defaults in
`TerrainVk::InitInfo`, `terrain_shaderio.h`): a **grid cell** spans
`coarseTileStride` (16) heightmap texels; a **coarse tile** spans
`TESS_TILE_SIZE`² (8×8) cells and is the LOD unit; a **cluster** holds at most
`TESSTABLE_QUAD_SIZE`² (8×8) quads (a coarse-fast tile emits up to 16); a
**BLAS** covers `blasStride`² (4×4) coarse tiles and is one TLAS instance.

`TerrainVk::writeInstances` numbers its steps as below; steps 4-9 are
skipped while the terrain is hidden or its tessellation is frozen.

```
1. applyTessellationRateAdaptation           (host: rate controller, below)
2. updatePerFrameShaderio                    (host: per-frame TerrainBuilding
                                              fields)
3. prePassFillsAndBind                       (upload TerrainBuilding, clear
                                              the build ranges)
4. coarse_lod                                (per coarse tile; coarse-fast
   + build_setup (FINE_LOD)                   or fine; prime the indirect
                                              dispatch)
5. fine_lod                                  (per fine cell, 4 lanes; defer
   + build_setup (QUAD_INSTANTIATE)           to splitter on > 8 edges)
6. [triangle_split +] quad_instantiate       (split: persistent kernel,
   [+ build_setup (TRIANGLE_INSTANTIATE)      queue producer/consumer,
    + triangle_instantiate]                   only when splitting is enabled;
                                              then per-cluster CLAS params)
7. vkCmdBuildClusterAccelerationStructure    (driver: instantiate CLASes)
   IndirectNV (CLAS template instantiation)
   + blas_setup_insertion                    (allocate each BLAS's slice)
8. blas_clusters_insert                      (each cluster writes its CLAS
   [+ build_setup (STATS)]                    addr into its BLAS slice;
                                              no-split path: feedback for
                                              the rate controller)
9. vkCmdBuildClusterAccelerationStructure    (driver: build BLASes)
   IndirectNV (BLAS build)
10. terrain_write_instances                  (TLAS/PTLAS instance records)
```

**4. Coarse LOD.** The terrain is partitioned into coarse tiles of `8×8` cells.
For each tile, the 4 edges × 8 vertices are distributed across the 32
lanes of a subgroup. The shader computes the screen-projected length of
each vertex-pair segment and derives a tessellation factor. When every
factor of the tile is at most `TESS_FINE_CELL_FINE_FACTOR` (subgroup
ballot), the tile takes the "coarse-fast" path: a regular grid of
sub-cells with the cached CLAS templates. Otherwise it goes to
`fineTiles` (atomic append) for the fine pass. An edge whose 8 factors
are all at most that limit is snapped up to a power of two and marked with
bit 31, so the fine tile inherits its segment count.

**5. Fine LOD.** For each fine cell, four lanes co-operate (one per
quad edge). If any edge requires more than 8 subdivisions, the cell
is deferred to the triangle splitter with a *diagonal-split hint*
chosen by the cell's checkerboard parity (`cellPos.x & 1 == cellPos.y & 1`),
so adjacent split cells choose consistent diagonals and don't produce
T-junctions.

**6. Triangle split** (split path only). A *persistent* compute kernel that runs as
a single dispatch and consumes work off a linear queue of
`TerrainTriangleCluster` (no wraparound). The queue uses three counters:
- `splitWriteCounter` — next slot for a producer.
- `splitReadCounter` — next slot for a consumer.
- `splitTriangleCounter` — triangles in flight; the kernel exits when it
  reaches zero.

Children spawned by a split are packed across the subgroup using
`SPLIT_DISTRIBUTION_BIT_SEARCH`: instead of running a `for` loop with
imbalanced iteration counts (one lane producing 4 children, another
producing 1), the kernel gives each task a start offset with
`subgroupInclusiveAdd` and ORs the starts that fall in the current run of
32 children into one bitmask (`subgroupOr`). A lane's task is the number of
set bits at or below it (`bitCount(startBits & gl_SubgroupLeMask)`) past the
previous run's last task, and its child index is its offset from that
task's start. A split that emits 4+2+1 children across three lanes packs
into 7 contiguous lanes of one run.

`USE_ATOMIC_LOAD_STORE` (atomic stores of the queue records and an
atomic load of the in-flight counter) is **required** because the
producer→consumer visibility of `coherent` + `volatile` is not reliable
across all drivers; the atomics carry the release / acquire semantics.

**6. Quad / triangle instantiate.** For each surviving cluster, write
the displaced vertex positions and the instantiation parameters: source
CLAS template address (from `terrain_tessellation_table_vk`), cluster-ID
offset, vertex buffer address and stride. These records become the input
to the driver's CLAS instantiation call.

**7. CLAS template instantiation** (driver) —
`vkCmdBuildClusterAccelerationStructureIndirectNV` reads the
per-cluster instantiation params and produces a CLAS per cluster.
Because the CLAS is *instantiated* from a pre-built template (not
built from raw triangles), this is much cheaper than a normal BLAS
build: the BVH structure of the template is reused; only leaf
positions are rewritten. `blas_setup_insertion` then hands each BLAS a
contiguous slice of the shared cluster-address pool sized by its reference
count (counted with atomicAdd by the LOD tilings and the splitter as they
emit clusters; one atomicAdd per BLAS, so the slice order is not
deterministic) and resets the counter.

**8. BLAS clusters insert, stats.** `blas_clusters_insert` re-increments
each BLAS's count as every cluster writes its CLAS device address into the
BLAS's contiguous slice. On the no-split path a single-thread
`build_setup (STATS)` then collects `numGenVertices` and other feedback
for the rate controller (on the split path
`build_setup (TRIANGLE_INSTANTIATE)` writes the same statistics in step 6).

**9. BLAS build** (driver) —
`vkCmdBuildClusterAccelerationStructureIndirectNV` for the BLAS
build. Each BLAS is built from a list of CLAS device addresses
(rather than triangles), which is the second performance win of
CLAS: BLAS construction over CLASes is ~O(clusters) not O(triangles).

**10. Write instances.** Writes one instance record per terrain BLAS
(a `blasStride`² block of coarse tiles) into the TLAS / PTLAS slice that
`TerrainVk` owns; runs even when the build is frozen or the terrain is
hidden so per-frame state stays current.

### Rate controller

`TerrainVk::applyTessellationRateAdaptation`, called first in
`writeInstances`, reads the previous frame's vertex usage and steers
`m_pixelsPerSegment` (higher = coarser) with a hysteresis band. Every rate
change re-tessellates the whole terrain, which reads as crawling, so the rate
holds while usage stays within 60-90 %; once usage leaves that band, steps of
at most 1 % per frame (usage scales as 1 / pixelsPerSegment²) bring it back to
70-80 % within a few dozen frames, and the rate holds again. An emergency
`x1.3` applies above 95 % or on a fine-tile, cluster, split-stack or CLAS-data
pool overflow (ignored while it persists at the coarsest rate). Frames whose
build was skipped (terrain hidden or frozen) keep the rate; a manual
`m_pixelsPerSegmentManual >= 1` pins the rate instead.

The material displacement is band-limited to the expected vertex spacing,
distance / tessRate (at least the minimum edge length): each octave reads the
mip whose texels match that spacing, never finer than
`TERRAIN_TESS_DISP_SAMPLE_LOD`. A change of the tessellation then resamples a
smooth surface instead of making the detail between vertices crawl. The
displacement textures get a sampler over the full mip chain for this; other
material textures stop at mip 5 to protect the plant atlas padding.

### Terrain materials and variants

Orthogonal to the geometry pipeline above: what the terrain hit shader
reads once a ray lands. Set up in `TerrainVk::initMaterials` /
`addTypeMaterials` ([src/terrain/terrain_vk_maps.cpp](src/terrain/terrain_vk_maps.cpp)),
consumed by
[shaders/forest/raytrace_forest_utils.h](shaders/forest/raytrace_forest_utils.h)
and [shaders/terrain/raytrace_terrain_utils.h](shaders/terrain/raytrace_terrain_utils.h).

Each `TerrainType` declares a list of **material variants** in the
terrain config (up to 16). They are flattened into a single
`TerrainMaterialEntry[]` and addressed by an 8-bit **flat material id**
stored per texel in the material map:

```
flatId = (variantIndex << 4) | terrainType     // kMaterialIdShift == 4,
                                               // TERRAIN_MATERIAL_TYPE_MASK == 0x0F
```

so the low nibble answers "what type is this?" without an indirection,
and the high nibble picks the variant. `TerrainMaterialLayout`
([shaders/terrain/terrain_shaderio.h](shaders/terrain/terrain_shaderio.h))
is the header the GPU sees: the entry buffer ref, plus
`defaultMaterialIds[]` and `strataMaterialIds[]` per type. The same
variant indices are republished on the host as `TerrainVariantIndices`
for `ScatteredObjectsVk`.

Two invariants here are easy to break and expensive to debug:

- **Named variants are resolved by name, never by index.**
  `findMaterialIndexByName` looks up `"wet"`, `"damaged"`, `"dirty"` and
  `"strata"`. The config's variant order is alphabetical, so a
  hardcoded index silently points at a different rock the first time
  someone renames a variant. A missing name yields `0xFFFFFFFF`, and
  every consumer must treat that as "this type has no such variant"
  rather than as an id.
- **Shading-time variants must be excluded from the map baker's random
  draw.** `resolvePerCellMaterialIds` picks a per-cell variant with
  `seed % pickable`. Any variant that is instead selected at shading
  time has to be skipped there, or it also shows up as random blotches
  across the map. `"strata"` is such a variant: the draw steps over
  the strata index.

That second point exists because rock strata are modeled as a *second
rock*, not as a tint. `terrainRockIsBed` evaluates a dipped, folded,
frayed bedding field and, on a hit, swaps `flatId` to
`strataMaterialIds[TERRAIN_TYPE_ROCK]` **before** the material is
loaded. Albedo, normal, roughness, AO and relief therefore all change
together through the existing variant machinery, with no second material
evaluation. The tuning constants (`TERRAIN_ROCK_BED_*`) live in
`terrain_shaderio.h` and are documented in place.

### World-space detail fields

The terrain materials tile every few meters, so anything that has to vary
at a scale larger than a tile cannot be baked into the texture — it would
repeat with the tile and read as tiling. Such variation is added in world
space at shading time instead, and there are two distinct mechanisms.
Pick by asking whether the *surface* changes or only its *appearance*:

- **Variant swap**, when the answer is a genuinely different material.
  Rewrite `flatId` before the entry is fetched (as strata does above);
  albedo, normal, roughness, AO and relief then all move together for
  free.
- **Break-up field**, when the same material needs structure the tile
  cannot carry. `terrainGroundClumpD` evaluates five rotated value-noise
  octaves (`TERRAIN_VEG_CLUMP_WL0..4`, from ~0.5 m blades and litter to
  patches) in world space and returns a signed field plus its world-XZ
  gradient; `terrainBreakupResponse` maps it per terrain type into an
  albedo swing, a normal tilt (relief) and a dry tint, blending soil and
  cover responses on `ground` by the macro cover so banks pass between the
  two without a seam. Ground-cover albedos carry fine detail but are nearly
  flat at macro scale, so without this a hillside filters to one green
  wash.

Any such field must fade its own octaves out as they approach the pixel
footprint — `terrainBandFade(wavelength, pixelWorld)`. An octave that
keeps being evaluated once it is sub-pixel does not read as detail, it
shimmers, and it does so only at distance where it is easy to miss while
authoring up close. `pixelWorld` is already computed in the same block
(`terrainPixelWorld`, which also drives `terrainLod`); reuse it rather
than deriving it again.

### Why this layout works

Runtime tessellation gives the terrain three properties simultaneously:

1. **Adaptive detail** — vertex density follows screen-space need; the
   tessellation rate scales by camera distance, view direction, and
   the rate controller's feedback. The terrain near the camera has
   sub-meter triangles, terrain at the horizon has ~kilometer
   triangles.
2. **Cheap deformation** — the geometry is rebuilt every frame from the
   heightmap, the plant stamp map and the wind emitters, so stamp changes
   and downwash-driven water waves need no offline rebuild.
3. **Cheap acceleration structures** — CLAS template instantiation is
   far cheaper than a from-scratch BLAS build over the same triangles,
   and the BLAS-over-CLASes build is far cheaper than a
   BLAS-over-triangles build at the same vertex count. Together they
   make per-frame terrain BLAS rebuild affordable.

## Scene module (`src/scene/`)

`SceneVk` is the central registry that every other domain (lights, wind,
aircraft, scattered, forest, terrain) registers into. It holds:

- `materials`, `geometryAddresses`, `instances` — global arrays sized during
  the renderer's staged init.
- `lights` + `lightMetadata` — unified static + dynamic light arrays.
  Static lights come from `lightgen::generateLights` once at scene load
  (torches placed on trail tiles, magic stones on any non-water ground,
  fireflies; density 0 disables them).
  Dynamic lights are appended each frame by the renderer (projectiles,
  dropped flashlights, spell glows). Only that tail is re-sent per frame
  (`SceneVk::uploadLightRange`); the static prefix is uploaded in full when
  its composition changes.
- The light grid — a 2D spatial grid (XZ only) used by the beauty raygen's
  light sampling and the fog march to bound the per-pixel light search;
  rebuilt every frame by
  `SceneVk::updateLightGrid` (`scene_update_light_grid.comp.glsl`), an
  empty light list clears it.

Sub-domain GPU writers (all in `src/scene/`):

- `LightsVk` runs `lights_update` (animated lights: firefly motion, torch
  bobbing) then `light_geometry_write_instances` once per frame, and
  dispatches over `max(currentLightCount, previousLightCount)` so removed
  dynamic lights also clear their stale (P)TLAS instances.
- `WindVk` is a fully-on-GPU 2D wind-velocity solver
  (`wind_update.comp.glsl`) with one pass per simulated frame — it injects
  the emitter, spell, terrain and global-wind velocity, advects dust,
  integrates the water disturbance and updates the plant deflection and the
  wind-LOD peak — plus an initialization dispatch on a scene load and after
  each reset. No pass runs under Random breeze or while paused, and with
  Continuous update off only after a reset or while a blast lives. The pass
  reads neighbor cells from copies of the grids taken just before it.
- `AircraftVk` runs `aircraft_write_instance.comp.glsl` once per aircraft
  per frame; carries `previousTransform` for DLSS motion vectors. Collision
  uses the model's AABB hull plus the renderer's aircraft probe (an
  outward ray bundle traced with the solid / bulky mask bits). Downwash
  drives `WindVk` emitters, attenuated by terrain-relative altitude.
- `ScatteredObjectsVk` runs three dispatches per frame (`passId` 0 / 1 /
  2): clear bitmap, scatter (claims persistent hash-table slots),
  cleanup. The slot-claim table is initialized to `SLOT_EMPTY`
  (`0xFFFFFFFFFFFFFFFF`) once and *never re-cleared* — that is what makes
  instance IDs stable across frames (so DLSS sees consistent
  motion-vector continuity). Placement is not uniform: spawn probability
  is modulated by a smoothstep-interpolated value-noise patch field
  (`clumpPatchField`) so models clump, and a clump re-picks its model from
  a patch-constant seed so it tends towards one species. Foliage and
  props carry separate patch size, strength and field seed — herbs grow
  in tight patches, stones gather far more loosely, and the two fields do
  not line up.
  Instances are seated on the terrain's *band-limited* displacement: the
  writer reads each octave at the mip the tessellator uses at that distance
  (`TerrainVk::getTessRate` / `getMinEdgeLength` / `getTessViewPos`), and
  rewrites a reclaimed prop once its seat moves by
  `SCATTER_SEAT_REWRITE_EPS`, since the drawn ground flattens as the camera
  recedes. Scatter lives in the global partition, so the 24-bit partition
  field of its `PerInstanceIndexMetadata` carries ground-blend data instead
  (`SCATTER_META_*` in `scene_shaderio.h`; debug views read the partition
  through `instanceMetadataPartitionIndex`): a distance-fade byte that pulls
  the object to the ground color before it shrinks away, and a contact band
  (ground-plane offset and height, in cm, capped at 12 cm with a noisy
  edge) inside which props shift their mean color to the ground's while
  keeping their own texture detail. The hit shader
  (`applyScatterGroundBlend`) also ramps the object's aerial-map tint with
  distance exactly as the terrain does, and takes the ground color from the
  terrain type's tiled material mixed with the aerial map, not from the
  aerial map alone.
  Props (everything but foliage) are placed out to a separate, larger
  distance (`propRadius`, "Prop max distance", 2x the scatter radius by
  default; the prop grid is capped at 2047 cells of radius, one dispatch's
  reach in the D3D12 port, so both apps place the same props): with every
  reach clamped at the scatter radius, a generous budget gave all props the
  same reach and they ended together at one line. The grid spans
  `propRadius`; cells beyond the scatter radius reject everything that is not
  a prop able to reach them (one material tap against `slotPropReach`, each
  (type, variant) slot's largest prop static reach) before the full selection.
  Two exact early-outs keep the far cells cheap: once the model and scale are
  drawn, a cell beyond that instance's largest possible reach (no slope or
  contrast reduction) leaves before the height, footprint-fit, displacement
  and contrast taps, and the model pick binary-searches its slot's CDF
  instead of scanning 17-47 entries. On the 20261112 pack's user view (prop
  radius 1024 m) the place pass costs about 0.34 ms, against 0.20 ms with
  props stopping at the scatter radius.
  `updateReachScale` also grows from a count of zero: from high enough
  nothing is within reach, and holding there would keep props absent until
  the camera came back down.
- `gltf_loader.{cpp,hpp}` is the universal asset loader; both
  `AircraftVk` and `ScatteredObjectsVk` route through it.
- `NoiseTexture` (`noise_texture.{cpp,hpp}`, owned by `Renderer`) bakes
  the 3D noise used by clouds, fog and froxels
  (`bake_noise_texture.comp.glsl`); every consumer reconstructs it through
  the shared `shaders/renderer/texture_noise.h`.

## Postprocess chain (`src/postprocess/`)

Display ordering, in the sequence the frame invokes them:

| Stage             | Resolution | Notes                                                   |
|-------------------|------------|---------------------------------------------------------|
| RT pipeline       | render     | Beauty/GI emits color + AO + guides.                    |
| `FogRayMarch`     | veil -> render | Two dispatches: `fog_raymarch` marches at veil resolution (render / `veilDivisor`), `fog_apply` composites into the color buffer at render resolution. Pre-DLSS so fog is part of the upscaler input. |
| `GuideCleanup`    | render     | Filters the depth / normal-roughness / motion-vector / specular-albedo guides for DLSS-RR; its tunables raise `dlssResetRequested` so history is reset when they change. |
| `Dlss`            | render -> display | DLSS-RR (default) or DLSS-SR fallback.            |
| `Compositing`     | display    | Multi-pass via the `passId` in `CompositingShaderData` (`PASS_*` in `render_shaderio.h`): `PASS_LUMA_WRITE` and the local-adaptation base passes -> bloom extract + Kawase iterations -> `PASS_TONEMAPPING` -> 1x1 `PASS_ADAPTATION`. |
| `P010Encode`      | display    | Optional, only for HDR HEVC capture; dispatched from `ForestElement`'s capture path. |
| Streamline FG     | swapchain  | Outside the rendered frame; SL hooks Present.           |

When DLSS is `eOff` or `eOffAccumulation`, render and display are the
same resolution but the output image type flips between rgba32f
(accumulation) and rgba16f (live) via the `OUTPUT_IMAGE_RGBA32F` define
(`OUTPUT_IMAGE_TYPE` names the format in the compile options). Fog,
compositing and P010 see the same flip — their `recompile()` calls in
`renderer_pipelines.cpp` take the same `eOffAccumulation` flag and must stay
in lock-step.

## Input layer (`src/input/`)

`InputSystem` bundles the two source controllers (`MouseKeyboardController`,
`GamepadController`) and the `Player`. Both controllers fill a shared
`PlayerInput` struct; `Player::update` runs the mode FSM:

```
Fly mode      ↔ Walk mode      ↔ Aircraft mode
                                 (AircraftCameraMode: Chase / DetachedFree /
                                  DetachedOrbit / StaticDrone)
```

Mode transitions reset velocities. Entering Aircraft mode in Chase puts the
craft at the eye, facing the view, with the chase camera behind it; in the
other camera modes it re-anchors the craft to the camera pose
(`anchorToCameraPose`) so the view does not move. Leaving Aircraft mode keeps
the camera where it is. `applyLook()` synthesizes a mouse delta from
`input.look` and re-uses `CameraManipulator::motion(LookAround)`, so
gamepad right-stick and mouse drag share the same orbit primitive.

`Player::updateWalkMode` moves the eye and re-derives the camera target
from the pre-move XZ offset, so the look direction survives landings and
collisions; slope handling uses a normalized copy of that direction with
hysteresis on the steep-slope state.

The keyboard layer deliberately knows nothing about the active player
mode: it fills the abstract `PlayerInput` (`move`, `altitude`, `look`,
plus edge-triggered action flags) and `Player::update` re-routes those
axes per mode — in Aircraft mode outside DetachedFree, `move.y` becomes
pitch and `move.x` becomes yaw. Adding a mode must not add a branch in
`input_mouse_keyboard.cpp`.

## Upscaling and frame generation (`src/auxiliary/`)

Two orthogonal integrations:

- **DLSS-RR** (`upscale_dlss.{cpp,hpp}`) goes through raw NGX. The wrapper
  defines two NGX features in one class: `m_handleRR` (DLSS-RR /
  DLSS_D, transformer preset, requires normals/roughness/albedo) and
  `m_handleSR` (DLSS Super Resolution, fallback). `cmdInit` creates only
  the feature `m_useRR` selects; toggling RR re-creates it through the
  resize path, so only one NGX model is resident.
- **DLSS-G + Reflex + PCL** (`upscale_streamline.{cpp,hpp}`) goes through
  Streamline's `sl.interposer.dll`. The integration is compiled in with
  `USE_STREAMLINE_FG` and enabled at runtime by support probes.
  Manual-hooking mode patches global Vulkan function pointers
  (`vkCreateSwapchainKHR`, `vkAcquireNextImageKHR`, `vkQueuePresentKHR`,
  `vkDeviceWaitIdle`) with proxy thunks resolved through the interposer
  DLL. The application must **never** `FreeLibrary(sl.interposer.dll)` —
  those proxy thunks stay live for the rest of `Renderer::deinit` and any
  later hooked Vulkan call would jump into unmapped memory.

When SL is present, its interposer wraps the NGX entry points used by
DLSS-RR. Strict shutdown order: `DlssRayReconstruction::deinit()` ->
`slShutdown()` -> `NgxContext::deinit()`. Out-of-order shutdown produces
"invalid handle" / "NotInitialized" errors.

The "windowed scene + dockspace" topology uses SL's **final color
subrect** path: the scene-viewport rect (`Renderer::m_sceneViewportRect`,
captured from the docked viewport panel) is tagged as the backbuffer's
`sl::Extent`; SL runs FG inside the rect and copies the backbuffer
verbatim outside it, so the dockspace panels are never warped.

`sl::Extent` is `{ top, left, width, height }` (NOT `{ x, y, w, h }`).

### DLSS-RR guides

- **Writer.** `tracePath` in `shaders/renderer/raytrace_beauty_gi.rgen.glsl`
  writes the guides at the primary hit: depth (linear or NDC, per
  `LIGHTING_FLAG_DLSS_LINEAR_DEPTH`), motion vectors, diffuse albedo (alpha =
  geometry mask), normal + roughness, specular albedo (`EnvBRDFApprox` of the
  material F0) and the specular motion vector. `writeMissDlssData` writes
  the sky values.
- **Foliage.** An OMM card hit is shaded from its baked sparse record
  (`lookUpOmmSparseData` in `shaders/forest/omm_sparse_data_utils.h`: UV,
  normal, material, AO), so the guides describe the leaf, not the card. The
  diffuse-albedo guide fades toward gray once a pixel covers more than a leaf
  (`flattenAlbedoGuide`, `FrameInfo::dlssGuideFlattenMax`).
- **Cleanup and haze.** The optional `GuideCleanup` pass
  (`src/postprocess/guide_cleanup.cpp`,
  `shaders/postprocess/dlss_guide_cleanup.comp.glsl`) filters depth,
  normal-roughness, motion vectors and specular albedo before RR.
  `shaders/renderer/haze_guide.h` carries the aerial-perspective
  transmittance through the resolve in the color alpha.
- **NGX.** `src/auxiliary/upscale_dlss.cpp` binds the guide images to the
  DLSS-RR evaluation.

## Capture and recording (`src/auxiliary/`)

- `CameraRecording` is a tiny custom binary serializer (header + packed
  `Frame` array) for camera paths. Not designed for cross-version
  interoperability — `format_version` lives in the header and `load()`
  rejects a mismatch. The `StatsFrame` per-frame counters (forest
  readback + nvutils profiler timeline) are *not* serialized; the
  playback stats writer turns them into `stats.csv`.
- `VideoCapture` is a producer/consumer encoder. The render thread
  enqueues raw frames; one worker thread runs Media Foundation, and all
  MF/COM calls are confined to it. Media Foundation captures keep the capture size
  rounded up to even (NV12 / P010 need even dimensions); the encoder pads to its
  block size and signals the crop in the stream. SDR video uses BT.709
  limited-range YUV and signals BT.709 primaries, transfer and matrix.
- HDR / HEVC Main 10 frames are P010 written by the GPU compute shader
  (`P010Encode`); a capture does not start without it.
- `VideoCaptureSystem` is the orchestrator: it records only the readback
  copies of a finished frame and never waits on the device or queries the
  frame-signal semaphore; the caller owns the timeline semaphore + wait-idle.

## Resource binding

Every pipeline the application creates (ray tracing and compute) is
*heap-only*: created with `VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT` and no
pipeline layout or descriptor set.

- **Images and samplers** live in one resource heap and one sampler heap
  (`VK_EXT_descriptor_heap`, `VK_KHR_shader_untyped_pointers`).
  `ResourceHeapManager` hands out stable slots; a subsystem acquires its slots
  once and rewrites the descriptor when it recreates the image. Shaders index
  the heap arrays declared in `heap_resources.h`.
- **Buffers** are reached through device addresses (`SHIO_*` buffer
  references, `shaderio_core.h`); no buffer descriptor exists.
- **Per-dispatch data** (slots, addresses, constants) goes through
  `vkCmdPushDataEXT`. The ray-tracing pipelines read the long-lived slots and
  addresses from the host-visible `RtBindings` buffer whose address travels in
  `PushConstant::rtBindings` (`Renderer::populateRtBindings`).
- **Binding rule:** binding the heaps (`ResourceHeapManager::cmdBindHeaps`)
  invalidates bound descriptor sets and the reverse. NGX, Streamline and ImGui
  use descriptor sets, so the renderer flips back to classic binding
  (`Renderer::flipHeapToClassicBinding`) before them, and every heap consumer
  binds the heaps again before its dispatch.

## Shader-IO conventions

Cross-cutting headers at [shaders/](shaders/) root:

- `shaderio_core.h` — `SHIO_*` buffer-reference macros (a uint64 address
  plus alignment `static_assert`s on the C++ side, `layout(buffer_reference,
  scalar)` blocks in GLSL), `BUFFER_REF_DECL`, and access helpers such as
  `SHIO_ARRAY_ELEM`. Pulled in by every per-domain `*_shaderio.h`.
- `heap_resources.h` — `layout(descriptor_heap)` array declarations for
  every (image type, access mode) combination the shaders use, plus the
  `HEAP_TEX_SAMPLE_*` / `HEAP_IMG_LOAD_*` / `HEAP_IMG_STORE_*` wrappers. Slot indices come from
  `ResourceHeapManager` (`src/renderer/resource_heap_manager.{hpp,cpp}`)
  and are pushed to the shaders; host code never includes this header.
- `misc_utils.h` — color/hash/math utilities. `wangHash` is deliberately
  callable from C++ (used by `render_shaderio.h::sampleDeltaWangHash`).
- `gl_nv_partitioned_acc.h` — PTLAS extension constants and ABI structs
  (op-type enum, indirect-build, write-instance, update-instance,
  write-partition-translation) for the instance-writing shaders,
  layout-identical to the vulkan_core.h types the host uses.

Per-domain shaders live in `shaders/<module>/` mirroring the `src/<module>/`
layout. Cross-folder includes always use the explicit `module/file.h` form.
Same-folder includes also use the explicit form so runtime shaderc / Slang
compilation resolves them identically to build-time `glslangValidator`; the
`shaders/nvvkhl` fork keeps nvpro's relative includes.

## Build / run

Building, assets and controls: [README.md](README.md). CMake options and
command-line switches: [docs/REFERENCE.md](docs/REFERENCE.md). The Visual
Studio solution has one filter per `src/<module>/` and `shaders/<module>/`.

---

# Appendix: per-pipeline lift-out manifests

Six pipelines in this project can be lifted out as standalone
components. Each manifest lists the
files you copy, the external dependencies they need, the
adapter/integration points you have to rewrite, and an
"independence rating" (1 = drop in with a `find_package`, 5 = substantial
rework, treat as algorithmic reference).

The lift-out target is always **another project that wants to reuse
the algorithm or data flow without inheriting this renderer**. Where
the manifest below talks about "adapter points", it means the places
where application-specific types appear in the interface; rewriting
those is the bulk of the integration work for each pipeline.

## A. `libs/ommlod` — plant LOD + OMM proxy + GPU OMM bake

**Independence: 1 (already its own CMake target with `find_package`
support).**

This component is a library; everything below is a copy/paste
checklist.

| What                              | Where                                                                  |
|-----------------------------------|------------------------------------------------------------------------|
| Code (12 files)                   | `libs/ommlod/include/` (5 headers), `libs/ommlod/src/` (2 headers, 5 .cpp) |
| Bake shaders (HLSL + Slang)       | `libs/ommlod/shaders/`                                                 |
| CMake recipe                      | `libs/ommlod/CMakeLists.txt`, `libs/ommlod/cmake/ommlodConfig.cmake.in`|
| Library docs                      | `libs/ommlod/IMPLEMENTATION_NOTES.md`, `libs/ommlod/INTEGRATION_NOTES.md` |

External dependencies (consumer-supplied):

| Dep              | CMake variable                       | Used for                              |
|------------------|--------------------------------------|---------------------------------------|
| meshoptimizer    | `OMMLOD_MESHOPTIMIZER_SOURCE_DIR`    | Edge-collapse simplifier (compiled in)|
| Eigen            | `OMMLOD_EIGEN_INCLUDE_DIR`           | OBB tree principal-axis solver        |
| (optional) Vulkan headers | none                       | Only if you use the `ommlod_vk.h` adapter |

`libs/ommlod/include/ommlod_dx12.h` is the Direct3D 12 counterpart of
`ommlod_vk.h`, driving the HLSL port of the bake shader
(`libs/ommlod/shaders/ommlod_omm_bake.hlsl`); `ommlod_cpu_bake.h` bakes
on the CPU over a caller-supplied tracer.

Adapter points the consumer rewrites:

- The bake-time TLAS / pipeline wiring. ommlod ships a `recordBake`
  recorder that takes a caller-owned pipeline (+ optional layout) and
  push constants; buffers, micromap creation, and BLAS chaining via
  `VK_EXT_opacity_micromap` remain yours.
- The scene-description structs at the top of `ommlod_omm_bake.slang`
  through which the bake reads your source geometry.
- The hit-shader sentinel decoding for material indices. Consumer
  inlines a one-liner; reference impl is in
  [shaders/terrain/stamp_utils.h](shaders/terrain/stamp_utils.h).
- The sparse-fragment-record lookup. The bake writes
  `ommlod_GpuOmmSparseData` (UV, normal, AO, material offset); the
  in-tree reader is `shaders/forest/omm_sparse_data_utils.h`.

Lift-out steps:

1. Copy `libs/ommlod/` into a fresh repo (or import as a submodule).
2. Bring along `external/meshoptimizer/` from this repository (a modified
   fork that adds `meshopt_simplifyWithRecord`; upstream meshoptimizer does
   not build ommlod) and an Eigen copy.
3. Build standalone:
   `cmake -S /path/to/ommlod -B /tmp/build \
          -DOMMLOD_MESHOPTIMIZER_SOURCE_DIR=... \
          -DOMMLOD_EIGEN_INCLUDE_DIR=...`, then
   `cmake --build /tmp/build --config Release` (and `--config Debug` for
   debug consumers).
4. `cmake --install /tmp/build --config Release --prefix /tmp/ommlod-install`,
   once per configuration built; the debug library is `ommlodd.lib`.
5. Consumer project: `find_package(ommlod 1.2 CONFIG REQUIRED)` then
   follow `libs/ommlod/INTEGRATION_NOTES.md`.

## B. Forest plant instancing pipeline (PTLAS-driven instance management)

**Independence: 4 (algorithmic reference; ships zone partitioning,
LOD picking and PTLAS partition allocation but is heavily wired into
`SceneVk`).**

The reusable thesis here is the per-frame **multi-pass plant
instancing chain** that maps millions of plants onto
`VK_NV_partitioned_acceleration_structure` partitions, plus the
in-bucket allocation pattern that makes `forest_5` close to free.
See "Forest module" above for the full pass-by-pass walkthrough.

| Group                              | Files                                                                |
|------------------------------------|----------------------------------------------------------------------|
| Per-frame compute chain (shaders)  | `shaders/forest/forest_{1..6}*.comp.glsl` (9 files incl. `forest_3_z{1..3}`) |
| Shared shader I/O                  | `shaders/forest/forest_shaderio.h`, `shaders/forest/raytrace_forest_utils.h`, `shaders/forest/omm_utils.h`, `shaders/forest/omm_sparse_data_utils.h` |
| GPU bake-time stamp instancing     | `shaders/forest/generate_plant_instances.comp.glsl`                  |
| Host-side runtime dispatcher       | `src/forest/forest_vk.{cpp,hpp}`, `forest_vk_init.cpp`, `forest_vk_pipelines.cpp`, `forest_vk_clusters.cpp`, `forest_vk_write_instances.cpp`, `forest_vk_accel.cpp` |
| Host-side asset/bake               | `src/forest/plant_lod/`, `forest_lod_config.h`, `mesh_normals.hpp`, `forest_loader*.{cpp,hpp}`, `forest_generator*.{cpp,hpp}`, `forest_generator_cache.cpp` |

External dependencies:

- `libs/ommlod` (Manifest A) — the bake-time foundation, including the
  bone-merge schedule + simplifier + OMM proxy generator.
- `meshoptimizer` — via ommlod, and directly: `forest_vk_clusters.cpp`
  calls `meshopt_*`. It compiles against nvpro_core2's `meshoptimizer.h`
  and links to the copy embedded in `ommlod.lib`, whose declarations of
  those functions match.
- `nvvk` (`nvpro_core2`) — debug utils, command pool, scope helpers.
  Could be replaced by your own thin wrappers; the calls are mostly
  `vkCmdDispatch` and the sync1 `vkCmdPipelineBarrier` inside
  `memoryBarrier()` (`src/scene/scene_vk.cpp`).
- `glm` — used in the host code for the same matrix shapes the
  shaders see.
- `tinyxml2` (only if you keep `forest_loader_speedtree_xml.cpp`).

Adapter points the consumer rewrites:

1. **`SceneVk` decoupling.** At init, `ForestVk` writes one static
   `InstanceMetadata` row per plant node into `SceneVk::instances`
   (`buildPlantNodesArray`); its per-frame instance records go to the
   PTLAS write-info / TLAS instance buffers instead. It also reads
   materials / geometry addresses from `SceneVk` arrays. To lift out cleanly, hoist the four touch
   points (instance-output buffer, material table, geometry-address
   table, current camera) into a small "scene context" struct the
   consumer fills in.
2. **Acceleration-structure backend.** The forest pipeline supports
   two backends — TLAS (one instance buffer) and PTLAS (one write-instance
   array whose records carry a partition index, plus an indirect-build
   descriptor) — chosen by config. PTLAS is a hard dep on
   `VK_NV_partitioned_acceleration_structure`; if your renderer is
   TLAS-only, drop `forest_3_z{1,2,3}`, the partition parts of `forest_1`
   (keep its `freeItemsBegin` reduction, which stops the ring index from
   wrapping) and the PTLAS-specific paths in `forest_6_write_instances`
   (the UPDATE_INSTANCE branch is already behind `FOREST_PTLAS_UPDATE_PATH`).
3. **Heightmap stamping.** `INDIVIDUAL`/`GEOMETRY`/`HEIGHTMAP` group
   FSM in `forest_2` only matters if you also lift the terrain
   pipeline (Manifest C). Stub it out to "always INDIVIDUAL" for a
   foliage-only project; that disables the
   `stampMap`-XOR machinery without breaking anything else.
4. **Wind.** The per-instance bone transforms computed in `forest_6`, and
   the wind terms of the LOD choice in `forest_3`, read the `WindVk` fields
   (Manifest E). Either lift wind too or feed
   a constant field — plants stop swaying, everything else still works.
5. **OMM bake integration.** `forest_vk_accel.cpp` chains OMMs into
   BLAS builds via `VK_EXT_opacity_micromap`. Optional; if your hit
   shaders skip the alpha test, drop the OMM path entirely.

Independence rating breakdown:

- **Per-frame compute chain alone: 2.** The `.comp.glsl` files speak
  almost exclusively to `forest_shaderio.h` and a handful of scene-
  side constant buffers. They lift cleanly with their host
  dispatcher.
- **Including the bake side: 4.** The bake reaches into ommlod, the
  asset loaders, and the caches. Most of the effort is in rewriting
  the loaders for your asset format.

## C. Terrain runtime tessellation (CLAS-driven)

**Independence: 4 (algorithmic reference; the persistent triangle
splitter and CLAS template instantiation are unique here, but the
heightmap I/O and stamp pipeline cross-cut into forest).**

The reusable thesis here is **runtime tessellation feeding
`VK_NV_cluster_acceleration_structure`** — a persistent compute
splitter packs cluster work into a linear producer/consumer queue using
subgroup-cooperative bit-search, and CLAS template instantiation
plus BLAS-over-CLASes makes per-frame BLAS rebuild affordable. See
"Terrain module" above for the full pass-by-pass walkthrough.

| Group                              | Files                                                                |
|------------------------------------|----------------------------------------------------------------------|
| Per-frame tessellation chain       | `shaders/terrain/terrain_{coarse_lod,fine_lod,build_setup,triangle_split,quad_instantiate,triangle_instantiate,blas_setup_insertion,blas_clusters_insert,write_instances}.comp.glsl` (9 files) |
| Tessellation table data            | `shaders/terrain/terrain_tessellation.h`, `terrain_tilings.h`, `terrain_quad_cluster.h`, `terrain_triangle_cluster.h` |
| Heightmap baking (one-shot)        | `shaders/forest/generate_plant_instances.comp.glsl`, `shaders/terrain/bake_heightmap_delta.comp.glsl`, `stamp_utils.h` |
| Material displacement (SceneVk)    | `shaders/terrain/normalize_displacement.comp.glsl` (recenters material displacement textures at load; not part of the heightmap bake) |
| Hit shader / shared utilities      | `shaders/terrain/raytrace_terrain_utils.h`, `terrain_material_utils.h`, `terrain_shaderio.h`, `terrain_type_defs.h` |
| Host-side runtime + tables         | `src/terrain/terrain_vk.{cpp,hpp}`, `terrain_vk_maps.cpp`, `terrain_tessellation_table_vk.{cpp,hpp}`, `terrain_tessellation_table_raw.hpp` |
| Host-side baker                    | `src/terrain/terrain_texture_baker.{cpp,hpp}`, `terrain_water_bake.cpp`, `terrain_generator.{cpp,hpp}` |
| Loaders                            | `src/terrain/terrain_loader.hpp` (facade), `terrain_loader_laz.cpp`, `terrain_loader_maps.cpp` |

External dependencies:

- `nvvk` — same usage as the forest pipeline.
- `glm`.
- `LASzip` — only for `terrain_loader_laz.cpp` (Manifest D, which is
  itself a separate lift-out).
- `cereal` (or any binary serializer) — only for the heightmap cache
  in `terrain_generator.cpp`. Drop if you don't want a cache.

Adapter points the consumer rewrites:

1. **Heightmap source.** Replace `Terrain` with your own heightmap
   container; the runtime tessellator only needs a 2D float texture
   and per-cell `TerrainType`. The loaders (`terrain_loader_laz.cpp`,
   `terrain_loader_maps.cpp`) are independently liftable.
2. **Rate controller.** `TerrainVk::applyTessellationRateAdaptation`
   reads `numGenVertices` from the previous frame's counter buffer (see
   "Rate controller" above); tune its steps and thresholds for your camera
   dynamics.
3. **Group-based stamp deltas.** If you lift terrain without forest,
   skip `bake_heightmap_delta` and the XOR-encoded `stampMap`
   machinery; the per-frame tessellation chain doesn't need them.
4. **Cull mask + hit-group bits.** The terrain hit shader uses the
   default bucket plus `RT_INSTANCE_VISIBILITY_SOLID_BIT` /
   `RT_INSTANCE_VISIBILITY_BULKY_BIT` of the 8-bit visibility mask and
   hit-group offset 1 (`shader_hit_groups.hpp`). Reassign to whatever
   your scheme uses.

Independence rating breakdown:

- **Per-frame tessellation alone: 3.** The compute chain is small (9
  files), self-contained, and well documented. Wiring depends on the
  CLAS extension being available.
- **With heightmap baking + stamping: 5.** The stamp pipeline is
  intentionally co-designed with the forest pipeline (Manifest B);
  rewriting it independent of forest is a real refactor.

## D. LAZ point-cloud → heightmap ingest

**Independence: 2 (CPU-only ingestion with application helpers to adapt).**

The pipeline is organized as an orchestrator (`loadLazTerrain`) over phase helpers
(see "LAZ ingestion pipeline" above and the file's own doc comment);
each helper documents what it reads/writes through `LazContext`.

| Files                                                  | Role                              |
|--------------------------------------------------------|-----------------------------------|
| `src/terrain/terrain_loader_laz.cpp`                   | The pipeline (single TU) |
| `src/terrain/terrain_loader.hpp`                       | Loader facade: `loadLazTerrain` / `loadMapTerrain` + the shared slope constants |
| `src/terrain/terrain_generator.hpp`                    | Where the public types live: `Terrain`, `TerrainCreateInfo`, `TerrainSample`, `TerrainType` |

External dependencies:

- `LASzip` (`external/LASzip/` or an installation exposing `laszip_*`).
- `glm` for grid sizes, coordinates and constants.
- `nvutils` for path conversion, logging and the row-processing thread pool,
  or equivalent helpers from the consumer.
- C++17 standard library (`std::filesystem`, `std::thread`, `std::atomic`).
  Building with the supplied nvpro_core2 helpers requires C++20.

Adapter points the consumer rewrites:

- The `Terrain` output container. The loader fills `terrain.samples`
  (a flat `TerrainSample[gridSize*gridSize]` of `{height,
  terrainType}`); your downstream pipeline can be anything from a
  GPU texture upload to a saved image.
- The `TerrainType` enum (`terrain_generator.hpp`). Nine values:
  `eWater`, `eGroundWithoutVegetation`, `eLowVegetation`,
  `eMediumVegetation`, `eHighVegetation`, `eRoad`, `eSnow`, `eShore`,
  `eRock`. It is kept in sync with the shader-side
  `TERRAIN_TYPE_*` defines by a `static_assert` on
  `TERRAIN_TYPE_COUNT`; rename / collapse / extend both sides
  together.
- Logging and paths. Replace `LOGI` / `LOGE`, `nvutils` path conversion
  and `scene::toLowerCopy` if you do not retain those utilities.
- Worker lifetime. Keep `src/scene/worker_threads.hpp` or provide equivalent
  joining and exception propagation for both tile and row processing.
- Type-name diagnostics. Replace `app_common::kTerrainTypeNames` with your
  terrain names; the rest of `app_common.hpp` is not needed by this loader.

Lift-out steps:

1. Copy `terrain_loader_laz.cpp` and the grid helpers from
   `terrain_loader.hpp`. Extract the required `Terrain*` types,
   `TILE_SIZE` and `tileAlignedResolution` from `terrain_generator.hpp`;
   omit its application-specific serialization and scene includes.
2. Adapt the helper dependencies above, then link LASzip and the utilities
   you retained. Preserve their accompanying license notices.
3. Verify a small LAZ input against the reference heightmap, including its
   coordinate scale, terrain classification and water level.

## E. GPU 2D wind-velocity solver

**Independence: 2 (small, self-contained, talks to the rest of the
app through one shared shader I/O header).**

A useful one-shot lift: the wind sim is a compact 2D
wind-velocity solver running on GPU grids, with one pass per simulated
frame (velocity from emitters, spells, terrain and global wind, plus dust
advection, the water disturbance, plant deflection and the wind-LOD peak)
and an initialization dispatch on a scene load and after each reset.
The player wake, aircraft downwash and the explosion / fan emitters push
into it; consumers without those can stub the inputs to zero.

| Files                                       | Role                                       |
|---------------------------------------------|--------------------------------------------|
| `src/scene/wind_vk.{cpp,hpp}`               | Host-side dispatcher + grid copies         |
| `shaders/scene/wind_update.comp.glsl`       | The solver                                 |
| `shaders/scene/wind_shaderio.h`             | Push-constants + buffer layouts            |
| `shaders/scene/wind_grid.h`                 | Cell addressing shared by most readers     |

External dependencies:

- `nvvk` (could be a thin wrapper around your own command-buffer
  helpers).
- `glm`.
- The application's animation time and frame delta (`WindVk::UpdateInfo`).

Adapter points the consumer rewrites:

- **Emitter inputs.** Per-frame the host pushes a small array of
  emitters (point + radius + strength; frequency and phase only for
  blasts). The writers are the player wake (`Renderer`, `renderer.cpp`), the
  steady aircraft downwash (`aircraft.cpp`) and the explosion and fan emitters of
  `WindVk` (`wind_vk.cpp`); either rebuild your own emitter source or
  feed an empty array (the solver free-runs).
- **Output bind point.** The solved wind grids are read by the forest
  instance writer's bone animation, the forest LOD pass (`forest_3`, the
  wind-LOD peak), the scattered-object writer, the
  terrain build (quad / triangle instantiate and tessellation: the water
  swell), the froxel volumetrics (dust) and the ray-traced water shading.
  Most address cells through `wind_grid.h`; the terrain build
  (`terrainWaterWindSpeed`) and the froxels (`windGridFootprint`) compute
  the same corner-aligned cells themselves. The consumer wires them into
  whatever shader needs the current displacement field.

## F. XOR-encoded heightmap stamp deltas

**Independence: 1 (purely a data-encoding trick; one header, one
function, one paragraph of explanation).**

When a stamp delta is committed to the live `stampMap` via XOR, the same delta XOR'd a second time
undoes the commit. That's what makes runtime forest LOD switching
between `INDIVIDUAL`/`GEOMETRY`/`HEIGHTMAP` cheap — there is no
"is currently stamped" bookkeeping, the heightmap state IS the
bookkeeping.

| File                                  | Role                                              |
|---------------------------------------|---------------------------------------------------|
| `shaders/terrain/stamp_utils.h`       | Material-index sentinels + stamp packing/unpacking |

(The algebra in that one header is the deliverable.)

External dependencies: none. The constants, sentinel helpers and raw
field decoders are shared with C++; packing, quantization and the float
decoders are GLSL only.

Adapter points the consumer rewrites:

- The 32-bit packed entry shape. `packStampEntry` lays out the bits as
  a stamp material id, quantized barycentric coordinates, a proxy-frame
  index, quantized occlusion and a fixed-point height; if your stamp
  data has a different shape, change the layout and the XOR identity
  still holds (XOR is bitwise, so any partition of the 32 bits works).
- The sentinel base. The header uses `STAMP_MATERIAL_ID_FIRST` (2, so
  plant material indices are `<= -2`, the same boundary as
  `OMMLOD_OMM_MATERIAL_MICROMAP_BASE`); rename to whatever fits your
  project.

Why mention this on its own: callers who only want the runtime LOD
switching trick (without the rest of the forest or terrain
pipelines) can extract this header alone, write their own group FSM,
and get the same toggle-without-undo-buffer behavior for whatever
"toggle in / out" decision they have.

---

The ommlod manifest describes a standalone library. The other manifests
identify source files and integration work for reusing individual algorithms
and their GPU dispatch sequence in another renderer.
