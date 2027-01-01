# Engine hook reference

This is the reference for every point where application code plugs into iroha.
It is updated with each milestone. Hooks listed under [Planned hooks](#32-planned-hooks) do not exist yet.

Headers live in `engine/include/iroha/`. `#include <iroha/iroha.hpp>` pulls in all of them.

- [1. Application lifecycle hooks](#1-application-lifecycle-hooks)
- [2. Frame order contract](#2-frame-order-contract)
- [3. ApplicationConfig](#3-applicationconfig)
- [4. Events](#4-events)
- [5. Input polling](#5-input-polling)
- [6. Window](#6-window)
- [7. Time](#7-time)
- [8. Logging hooks](#8-logging-hooks)
- [9. Assertion hook](#9-assertion-hook)
- [10. Errors (`Expected<T>`)](#10-errors-expectedt)
- [11. Paths and files](#11-paths-and-files)
- [12. Rendering: Renderer and FrameContext](#12-rendering-renderer-and-framecontext)
- [13. Render graph](#13-render-graph)
- [14. Pipelines and shader hot reload](#14-pipelines-and-shader-hot-reload)
- [15. GPU resources (Device)](#15-gpu-resources-device)
- [16. Bindless resources](#16-bindless-resources)
- [17. Deferred deletion and the frame timeline](#17-deferred-deletion-and-the-frame-timeline)
- [18. Debug UI (Dear ImGui)](#18-debug-ui-dear-imgui)
- [19. Math helpers](#19-math-helpers)
- [20. Assets: images and glTF models](#20-assets-images-and-gltf-models)
- [21. GPU scene: meshes, textures, materials, instances](#21-gpu-scene-meshes-textures-materials-instances)
- [22. Scene (ECS): entities, transforms, lights, cameras](#22-scene-ecs-entities-transforms-lights-cameras)
- [23. Post-processing: lens effects, exposure, tonemapping, anti-aliasing](#23-post-processing-lens-effects-exposure-tonemapping-anti-aliasing)
- [24. Shallow water](#24-shallow-water)
- [25. Ocean and wind](#25-ocean-and-wind)
- [26. Skinning and morph targets](#26-skinning-and-morph-targets)
- [27. Custom shaders: surface shaders and pass hooks](#27-custom-shaders-surface-shaders-and-pass-hooks)
- [28. Sound](#28-sound)
- [29. Physics](#29-physics)
- [30. Lua scripts](#30-lua-scripts)
- [31. Build hooks (CMake)](#31-build-hooks-cmake)
- [32. Planned hooks](#32-planned-hooks)

---

## 1. Application lifecycle hooks

`iroha::Application` (`iroha/app/application.hpp`) owns the platform, the window and the
main loop. Derive from it and override the virtual hooks you need; every hook has an
empty default.

| Hook | When | Notes |
|---|---|---|
| `bool onInit()` | once, after the window exists | Return `false` to abort; `run()` then returns 1. `onShutdown` still runs. |
| `void onShutdown()` | once, after the loop ends | Runs while the window and renderer still exist, after the GPU is idle: destroy GPU resources here. |
| `void onEvent(Event&)` | for every platform event | Runs before EventBus listeners. Set `event.handled = true` to stop delivery. |
| `void onFixedUpdate(f64 dt)` | 0..N times per frame | `dt` is always `config.fixedTimestep`. Put deterministic simulation here. |
| `void onUpdate(f64 dt)` | once per frame | `dt` is the scaled frame delta. Gameplay, camera controls. |
| `void onLateUpdate(f64 dt)` | once per frame, after `onUpdate` | Work that depends on everything having moved (camera follow). |
| `void onGui()` | once per frame, after `onLateUpdate` | Build Dear ImGui windows (`#include <imgui.h>`). Only called when the debug UI is enabled. See [Debug UI](#18-debug-ui-dear-imgui). |
| `void onRender(FrameContext& frame)` | once per frame, last | Add passes to `frame.graph`. Skipped on frames without a swapchain image (minimized, mid-resize). See [Rendering](#12-rendering-renderer-and-framecontext). |

Methods you call on the application:

| Method | Purpose |
|---|---|
| `int run()` | Initialize, loop until quit, shut down. Returns the exit code. |
| `void requestQuit(int exitCode = 0)` | Stop after the current frame. |
| `bool isQuitRequested() const` | |
| `Window& window()` | The main window (valid from `onInit` to `onShutdown`). |
| `Renderer* renderer()` | The renderer, or `nullptr` when `enableRenderer` is false. Valid from `onInit` to `onShutdown`. |
| `Audio* audio()` | [Sound](#28-sound), or `nullptr` when it is disabled. Valid from `onInit` to `onShutdown`. |
| `Input& input()` | Polled keyboard and mouse state. |
| `EventBus& events()` | Subscribe callbacks to events. |
| `const FrameTime& time() const` | Timing for the current frame. |
| `void setTimeScale(f64)` | 0 pauses simulation time; 0.5 runs it at half speed. |
| `const ApplicationConfig& config() const` | |

Minimal application:

```cpp
#include <iroha/iroha.hpp>

class Game : public iroha::Application {
public:
    using Application::Application;
protected:
    bool onInit() override { return true; }
    void onUpdate(iroha::f64 dt) override { /* ... */ }
};

int main() {
    iroha::ApplicationConfig cfg;
    cfg.window.title = "Game";
    return Game(cfg).run();
}
```

## 2. Frame order contract

Each iteration of the main loop runs these steps in this order:

1. `Input::beginFrame()` clears the per-frame edge flags and deltas.
2. Every pending OS event is translated and delivered, one at a time, in this order:
   0. The debug UI sees it first. If ImGui wants the mouse (for mouse events) or the
      keyboard (for key and text events), delivery stops here, except that key and
      button *releases* still reach `Input` so nothing stays stuck down.
   1. `Input` updates its state (always, even if the event ends up handled)
   2. `Application::onEvent`
   3. EventBus listeners, in subscription order, until one marks the event handled
   4. Default handling: an unhandled `WindowCloseRequestedEvent` calls `requestQuit(0)`
3. If the window is minimized and `pauseWhenMinimized` is set, sleep about 16 ms and
   skip to the next iteration. Time does not accumulate while minimized.
4. The frame delta is measured and clamped to `maxFrameDelta`. `FrameTime` is updated.
5. `onFixedUpdate(fixedTimestep)` runs while the accumulator holds at least one step,
   at most `maxFixedStepsPerFrame` times. Beyond that, excess time is dropped.
6. `onUpdate(delta)`
7. `onLateUpdate(delta)`
8. `onGui()`, between `ImGui::NewFrame()` and `ImGui::Render()` (debug UI enabled only).
9. `Renderer::beginFrame()`: wait for this frame slot's previous GPU work, run the
   deletion queue, poll shader hot reload, deliver finished screenshots (their
   `onComplete` callbacks run here), acquire a swapchain image. If no image is
   available (minimized, out of date), steps 10 and 11 are skipped.
10. `onRender(frame)`: the app adds render-graph passes.
11. `Renderer::endFrame()`: clear the backbuffer if no pass wrote it, copy what
    requested screenshots need out of it, add the debug UI pass, execute the graph,
    submit, present.
12. `Audio::update()`: positions, volume changes, `onFinished` callbacks (on frames without a
    swapchain image too).
13. `frameIndex` increments. If `maxFrames` is reached, the app quits.

At shutdown: `Device::waitIdle()`, `Renderer::flushScreenshots()` (screenshots of the last
frames are written and their callbacks run), then `onShutdown()`, then the sound, the
renderer and the window are destroyed.

## 3. ApplicationConfig

| Field | Default | Meaning |
|---|---|---|
| `window` | see [Window](#6-window) | Main window parameters. |
| `fixedTimestep` | `1/60` | Seconds per `onFixedUpdate`. |
| `maxFixedStepsPerFrame` | `8` | Spiral-of-death guard. |
| `maxFrameDelta` | `0.25` | Frame-delta clamp, in seconds. |
| `maxFrames` | `0` | Quit after this many frames; 0 runs forever. Used for CI smoke tests. |
| `pauseWhenMinimized` | `true` | Skip update and render while minimized. |
| `enableRenderer` | `true` | Create the Vulkan renderer. Without it, `onGui` and `onRender` never run. |
| `renderer` | see below | `RendererConfig`. |
| `audio` | see [Sound](#28-sound) | `AudioConfig`. |
| `failOnValidationErrors` | `false` | `run()` returns 3 if the Vulkan validation layer reported an error (CI). |

`RendererConfig` (`iroha/render/renderer.hpp`):

| Field | Default | Meaning |
|---|---|---|
| `device.rayTracing` | `true` | Use the GPU's ray queries if it has them ([global illumination](#global-illumination), [reflections](#ray-traced-reflections)). |
| `device.validation` | on in debug builds | Enable `VK_LAYER_KHRONOS_validation` if installed (a warning is logged if not). |
| `device.preferDiscreteGpu` | `true` | Rank discrete GPUs above integrated ones. |
| `device.applicationName` | window title | Reported to the driver. |
| `device.bindless` | `{16384, 4096, 256}` | Sampled images, storage images, samplers. Clamped to device limits. |
| `gpuTimings` | `true` | Time every render graph pass on the GPU ([GPU timings](#gpu-timings)). |
| `gpuCounters` | `false` | Also count the vertex and fragment shader runs of graphics passes (`setGpuCounters`). |
| `presentMode` | `Fifo` | `Fifo` (vsync), `Mailbox`, `Immediate`. Falls back to `Fifo` if unsupported. |
| `enableGui` | `true` | Dear ImGui debug UI. |
| `guiMaxTextures` | `1024` | Textures the debug UI can show at once ([`addGuiTexture`](#textures-in-the-ui)). |
| `shaderHotReload` | on in debug builds | Watch shader sources and rebuild pipelines on change. |
| `shaderSourceDirs` | empty | Your `.slang` folders to watch (the engine's folder is added automatically in development builds). |

## 4. Events

`iroha/platform/event.hpp`. An `Event` holds a `std::variant` payload plus a `handled` flag.

| Payload | Fields | Notes |
|---|---|---|
| `WindowCloseRequestedEvent` | none | Also raised for OS quit (Ctrl+C, Cmd+Q). **Mark it handled to veto the quit.** |
| `WindowResizedEvent` | `width, height` | Logical size (screen coordinates). |
| `FramebufferResizedEvent` | `width, height` | Pixel size. Size render targets from this. |
| `WindowMinimizedEvent` / `WindowRestoredEvent` | none | |
| `WindowFocusEvent` | `focused` | On focus loss, Input releases every held key and button. |
| `KeyEvent` | `key, mods, pressed, repeat` | `key` is a physical key position (see [Input](#5-input-polling)). |
| `TextInputEvent` | `text` (UTF-8) | For text entry. Respects keyboard layout and IME. |
| `MouseButtonEvent` | `button, pressed, clicks, x, y` | |
| `MouseMoveEvent` | `x, y, dx, dy` | `dx/dy` are valid in relative mode. |
| `MouseWheelEvent` | `dx, dy` | Normalized so +y always means "away from the user". |
| `FileDropEvent` | `path` | A file was dropped on the window. |

Inspecting an event:

```cpp
void onEvent(iroha::Event& e) override {
    if (auto* k = e.as<iroha::KeyEvent>(); k && k->pressed && k->key == iroha::Key::Escape) {
        requestQuit();
        e.handled = true;
    }
}
```

### EventBus (callback hooks)

```cpp
// All events:
iroha::ListenerId id = events().subscribe([](iroha::Event& e) { /* ... */ });

// One payload type. A void callback observes:
events().on<iroha::KeyEvent>([](const iroha::KeyEvent& k) { /* ... */ });

// A bool callback consumes the event when it returns true:
events().on<iroha::MouseButtonEvent>([&](const iroha::MouseButtonEvent& m) { return gizmo.tryGrab(m); });

events().unsubscribe(id);
```

- Listeners run in subscription order.
- Subscribing or unsubscribing inside a callback is safe. New listeners start with the next event.
- `listenerCount()` reports how many listeners are active.

## 5. Input polling

`iroha/platform/input.hpp`, accessed through `app.input()`.

| Method | Meaning |
|---|---|
| `isKeyDown(Key)` | The key is held now. |
| `wasKeyPressed(Key)` / `wasKeyReleased(Key)` | The key changed state during this rendered frame. OS auto-repeat is ignored. |
| `isMouseDown(MouseButton)`, `wasMousePressed`, `wasMouseReleased` | The same, for mouse buttons. |
| `mousePosition()` | Window coordinates. |
| `mouseDelta()` | Motion accumulated this frame. |
| `wheelDelta()` | Wheel motion accumulated this frame. |
| `mods()` | Modifier state from the latest key event. |
| `setRelativeMouseMode(bool)` / `relativeMouseMode()` | Hides the cursor and reports unbounded motion (mouse look). |

Rules:

- `Key` values are **physical** positions (USB HID codes, the same as SDL scancodes).
  `Key::W` stays in the same place on AZERTY. Use `TextInputEvent` for typed characters.
- Read edge flags (`was*`) in `onUpdate`. A frame can run zero or several fixed steps,
  so in `onFixedUpdate` read levels (`is*Down`) instead.
- `keyName(Key)` returns a display name such as "Left Shift".

## 6. Window

`iroha/platform/window.hpp`, accessed through `app.window()`.

`WindowDesc` (set it in `ApplicationConfig::window`):

| Field | Default |
|---|---|
| `title` | `"iroha"` |
| `width`, `height` | `1600 x 900` (logical) |
| `resizable` | `true` |
| `fullscreen` | `false` (borderless desktop) |
| `maximized` | `false` |
| `highDpi` | `true` |

| Method | Meaning |
|---|---|
| `size()` | Logical size. |
| `framebufferSize()` | Size in pixels. The swapchain follows this. |
| `displayScale()` | UI content scale. |
| `aspectRatio()` | Width over height in pixels. Returns 1 when minimized. |
| `isMinimized()`, `isFocused()`, `isFullscreen()` | |
| `setTitle()`, `setFullscreen()`, `setSize()` | |
| `nativeHandle()` | The underlying `SDL_Window*`, as `void*`. |

## 7. Time

`iroha/core/time.hpp`. `app.time()` returns a `FrameTime`:

| Field | Meaning |
|---|---|
| `delta` | Scaled seconds since the last frame. |
| `unscaledDelta` | Real seconds since the last frame (clamped). Use it for UI and free-fly cameras that should still move while paused. |
| `elapsed` / `unscaledElapsed` | Total scaled and real time. |
| `fixedDelta` | The fixed step. |
| `interpolationAlpha` | Fraction of a fixed step left over, in [0,1). Use it to interpolate rendered transforms between simulation states. |
| `timeScale` | The current scale. |
| `frameIndex` | Number of frames completed before this one. |
| `fixedStepsThisFrame` | How many `onFixedUpdate` calls ran this frame. |

`iroha::monotonicSeconds()` is a high-resolution clock.

## 8. Logging hooks

`iroha/core/log.hpp`

```cpp
iroha::log::info("Loaded {} meshes", n);   // trace, debug, info, warn, error, fatal
iroha::log::setLevel(iroha::LogLevel::Trace);
iroha::LogSinkId id = iroha::log::addSink([](iroha::LogLevel lvl, std::string_view msg) {
    myConsole.push(lvl, msg);                // e.g. an in-game console
});
iroha::log::removeSink(id);
iroha::log::setConsoleEnabled(false);       // silence the built-in stderr sink
```

- Formatting uses `std::format`. A format string error fails at compile time.
- Calls to sinks are serialized behind a mutex, so a sink must not log.
- The default level is `Debug` in debug builds and `Info` otherwise.

## 9. Assertion hook

`iroha/core/assert.hpp`

```cpp
IROHA_ASSERT(index < count, "index {} out of range {}", index, count);  // debug builds only
IROHA_VERIFY(file.is_open());                                          // always checked
IROHA_UNREACHABLE("bad enum {}", int(v));

iroha::setAssertHandler([](const iroha::AssertInfo& a) {
    showCrashDialog(a.expression, a.message, a.file, a.line);
    return false;   // false = abort, true = continue
});
```

Define `IROHA_ENABLE_ASSERTS=1` to keep `IROHA_ASSERT` in release builds.

## 10. Errors (`Expected<T>`)

`iroha/core/expected.hpp`. Fallible engine APIs return `iroha::Expected<T>`, which is
`tl::expected<T, iroha::Error>` and has the same interface as C++23 `std::expected`.

```cpp
iroha::Expected<Mesh> load(std::string_view path) {
    if (bad) return iroha::makeError(iroha::ErrorCode::ParseError, "bad header in {}", path);
    return mesh;
}
```

`Error` has a `code` (`ErrorCode`) and a `message`. `toString(ErrorCode)` names the code.

## 11. Paths and files

`iroha/core/paths.hpp`

| Function | Meaning |
|---|---|
| `paths::executableDir()` | The folder that holds the executable. |
| `paths::shaderDir()` | Where compiled `.spv` files load from (resolution order below). |
| `paths::setShaderDir(dir)` | Override the shader folder. |
| `paths::shaderPath("passes/fullscreen.spv")` | `shaderDir() / relative`. |
| `paths::readBinaryFile(path)` | Returns `Expected<std::vector<u8>>`. |

`shaderDir()` resolution: the `setShaderDir()` override, then the `IROHA_SHADER_DIR`
environment variable, then `<exe>/shaders`, then the build tree's shader folder
(development builds only).

## 12. Rendering: Renderer and FrameContext

`iroha/render/renderer.hpp`. The `Renderer` owns the `Device`, swapchain, frames in
flight (`Renderer::kFramesInFlight` = 2), `PipelineManager`, `RenderGraph` and debug UI.
Application drives it; you reach it through `renderer()` and the `FrameContext`.

`FrameContext`, passed to `onRender`:

| Field | Meaning |
|---|---|
| `renderer` | The `Renderer`. |
| `graph` | This frame's `RenderGraph`. Add passes to it. |
| `backbuffer` | The swapchain image as a `GraphImage`. Whatever you write to it is presented. |
| `backbufferFormat` | SDR: `VK_FORMAT_B8G8R8A8_UNORM` (or `R8G8B8A8_UNORM`). **Not sRGB:** encode sRGB in your final pass (`linearToSrgb` in `iroha/common.slang`). HDR10: `A2B10G10R10_UNORM_PACK32` (or `A2R10G10B10`). scRGB: `R16G16B16A16_SFLOAT`. |
| `display` | `DisplayOutput`: the backbuffer's encoding (`mode`: `Sdr`, `Hdr10` or `ScRgb`) and the `DisplaySettings` (paper white, peak). See [Display output](#display-output-sdr-hdr10-scrgb). |
| `extent` | Backbuffer size in pixels (`glm::uvec2`). |
| `frameIndex` | Frames rendered before this one. |
| `frameSlot` | `0 .. kFramesInFlight-1`. Index per-frame CPU data (e.g. ring-buffered uniforms) with it. |

`Renderer` methods for applications:

| Method | Meaning |
|---|---|
| `device()` | The `Device` ([GPU resources](#15-gpu-resources-device)). |
| `pipelines()` | The `PipelineManager` ([pipelines](#14-pipelines-and-shader-hot-reload)). |
| `swapchain()` | `extent()`, `format()`, `imageCount()`. |
| `setPresentMode(PresentMode)` / `presentMode()` | Takes effect at the next frame (the swapchain is recreated). |
| `sampler(DefaultSampler)` | The four default samplers (see [Bindless](#16-bindless-resources)). |
| `addBlitPass(graph, name, source, target)` | Copy and rescale a sampled 2D image into a color target, typically the backbuffer. The values are copied as they are: give it an image encoded for the display mode (the `PostProcess` output). |
| `addSdrBlitPass(graph, name, source, target)` | Like `addBlitPass` for an sRGB-encoded SDR image (overlays, SDR-only effects): `target` receives it encoded for the display mode, white at paper white. A plain blit in SDR. |
| `setDisplayMode(DisplayMode)` / `requestedDisplayMode()` | Ask for SDR, HDR10 or scRGB output; the swapchain is recreated before the next frame. |
| `displayMode()` | The mode the swapchain has: the requested one, or `Sdr` when the display does not offer it. |
| `displayModeSupported(DisplayMode)` | Whether the surface offers a format and color space for the mode. |
| `setDisplaySettings(DisplaySettings)` / `displaySettings()` | Paper white and peak brightness (also sent as HDR metadata). The peak is raised to at least paper white. |
| `displayOutput()` | `{displayMode(), displaySettings()}`, the same as `FrameContext::display`. |
| `displayTargetFormat(DisplayMode)` | A storage-capable format for an image holding values encoded for the mode: `R8G8B8A8_UNORM` (SDR), `A2B10G10R10_UNORM_PACK32` (HDR10; `R16G16B16A16_SFLOAT` if the GPU cannot store to it), `R16G16B16A16_SFLOAT` (scRGB). |
| `requestScreenshot(ScreenshotRequest)` | Capture the screen after post-processing, without the debug UI: the whole screen or a region, to a PNG or PPM file and/or to memory. See [Screenshots](#screenshots). |
| `pendingScreenshots()` / `flushScreenshots()` | Screenshots requested or in flight; wait for the GPU and deliver them all now. |
| `gpuTimings()` / `setGpuTimings(bool)` | GPU time of every pass; measure it or not. See [GPU timings](#gpu-timings). |
| `stats()` | `RendererStats`: CPU record time, the time the CPU waited for the GPU (`cpuWaitMs`), the last frame's uploads (`uploads`: count, `bytes`, and `waits` / `waitMs` of blocking submissions), GPU time of the frame (`gpuMs`, smoothed), passes, barriers, transient images and bytes, pending deletions, bindless slots used, swapchain recreations, frames rendered. |

Window resizes are handled for you: the swapchain is recreated whenever the framebuffer
size changes, or the presentation engine reports it out of date. Size your render
targets from `frame.extent` each frame and transient images follow automatically.

### GPU timings

`Renderer::gpuTimings()` lists what the GPU spent on each render graph pass, the
application's own included: `name`, `ms` (the latest frame read back, a frame or two old) and
`meanMs` (smoothed over about 30 frames). Passes with the same name are added up.

```cpp
for (const auto& pass : renderer()->gpuTimings())
    if (pass.meanMs > 0.5) log::info("{:.2f} ms  {}", pass.meanMs, pass.name);
```

Each pass counts from the end of the one before it to its own end, so the sum
(`RendererStats::gpuMs`) is the GPU's time for the frame, and a pass that waits for an earlier one's
work includes the wait. If `gpuMs` is well below the frame time, the CPU (or vsync) is
what holds the frame back. The list is empty on GPUs without timestamps and with
`RendererConfig::gpuTimings` off. The sandbox shows it under *GPU*, and `--timings` logs it.

With `RendererConfig::gpuCounters` or `setGpuCounters(true)`, graphics passes also have
`vertices` and `fragments`: how often their shaders ran. `fragments` of `scene: draw` over the
number of pixels is the overdraw, close to 1 with the depth prepass (drivers may count the
helper pixels of small triangles as well). It needs `GpuInfo::pipelineStatistics`.

### Screenshots

`iroha/render/screenshot.hpp`. `Renderer::requestScreenshot` captures the frame as it is
presented: the backbuffer after everything the application drew into it in `onRender`
(the scene, post-processing, its own overlays), copied out in `endFrame` just before the
debug UI is composited, so ImGui windows are never in it. Call it any time: a request
made during a frame (in `onUpdate`, `onGui` or `onRender`) captures that frame, one made
between frames the next.

```cpp
// The whole screen to a file; the outcome is logged.
renderer()->requestScreenshot({.path = "screenshots/shot.png"});

// A 640 x 360 rectangle from (100, 50), in memory.
renderer()->requestScreenshot({
    .region = iroha::ScreenshotRegion{{100, 50}, {640, 360}},
    .onComplete = [](const iroha::Expected<iroha::Screenshot>& shot) {
        if (shot) upload(shot->pixels, shot->extent);   // RGBA8 sRGB, top row first
    }});
```

`ScreenshotRequest`:

| Field | Meaning |
|---|---|
| `path` | File to write: `.png` (RGB, no alpha) or `.ppm` (binary P6), by extension, any case. Missing folders are created. Empty = memory only. |
| `region` | `ScreenshotRegion{offset, size}` in pixels from the screen's top-left corner; `nullopt` (the default) = the whole screen. Clipped to the screen when the frame is captured; a region entirely off screen fails. |
| `onComplete` | `void(const Expected<Screenshot>&)`, run on the main thread from a later `beginFrame` (or `flushScreenshots`) with the screenshot or the reason it failed. Without it, success and failure are logged. |

`Screenshot`: `offset` and `extent` (the clipped region), `pixels` (RGBA8, sRGB-encoded,
rows top to bottom, alpha 255), `source` (the display mode the frame was encoded for),
`frameIndex` (the frame it shows) and `path` (the file written, if any).

- **Refused at once** (`requestScreenshot` returns an error): a path that is not `.png`
  or `.ppm`, no path and no `onComplete`, a region of zero width or height, or a
  swapchain whose images cannot be copied from (the surface does not offer
  `TRANSFER_SRC` usage, which the swapchain otherwise always asks for).
- **No stall.** The region is copied into a host-visible buffer inside the frame's
  graph; once the frame timeline passes that frame (usually two frames later), a worker
  thread converts the texels and writes the file, and the callback runs at the next
  `beginFrame` after that. Several requests in one frame share the frame and are
  delivered in request order.
- **HDR displays.** HDR10 (PQ, BT.2020) and scRGB frames are decoded and mapped to SDR,
  paper white (`DisplaySettings::paperWhiteNits`) as white; brighter highlights clip, as
  on an SDR display.
- **What is captured** is exactly what reaches the display minus the UI: with the
  sandbox's false color view or HDR preview on, that view.

### Display output (SDR, HDR10, scRGB)

`iroha/render/display.hpp`. `RendererConfig::displayMode` (default `Sdr`) and
`RendererConfig::display` choose the output; `Renderer::setDisplayMode` and
`setDisplaySettings` change them at run time.

| Mode | Swapchain format, color space | Values in the backbuffer |
|---|---|---|
| `Sdr` | `B8G8R8A8_UNORM` (or `R8G8B8A8`), `SRGB_NONLINEAR` | sRGB-encoded Rec.709, 0..1 |
| `Hdr10` | `A2B10G10R10_UNORM` (or `A2R10G10B10`), `HDR10_ST2084` | PQ (SMPTE ST 2084) of Rec.2020 light, 0..1 = 0..10 000 nits |
| `ScRgb` | `R16G16B16A16_SFLOAT`, `EXTENDED_SRGB_LINEAR` | Linear Rec.709, 1.0 = 80 nits, above 1 brighter |

HDR modes need `VK_EXT_swapchain_colorspace` (enabled on the instance when the loader
has it; `GpuInfo::swapchainColorSpace`) and a display, driver and OS with HDR on. When
the surface has no matching format the swapchain falls back to SDR, logs a warning once,
and `displayMode()` reports `Sdr`: render for `frame.display.mode`, not for the mode you
asked for. With `VK_EXT_hdr_metadata` (`GpuInfo::hdrMetadata`) the swapchain receives
HDR metadata: BT.2020 mastering primaries, `peakNits` as max luminance and max content
light level, `paperWhiteNits` as max frame-average light level, `minNits`.

`DisplaySettings`:

| Field | Default | Meaning |
|---|---|---|
| `paperWhiteNits` | 203 | Brightness of scene white (a tonemapped 1.0), of `addSdrBlitPass` images and of the debug UI, in HDR modes. 203 nits is the BT.2408 reference white. |
| `peakNits` | 1000 | The display's peak brightness. The tonemapper rolls highlights off toward it. |
| `minNits` | 0.005 | The display's black level (HDR metadata only). |

`DisplayOutput::headroom()` is `peakNits / paperWhiteNits` in HDR modes and 1 in SDR:
the range of tonemapped values above scene white.

In shaders, `iroha/display.slang` has the encodings: `encodeDisplay(linear, mode,
paperWhiteNits)` and `decodeDisplay`, `pqEncode` / `pqDecode`, `rec709ToRec2020` /
`rec2020ToRec709`, and `perceptualLuma` (for edge detection on any encoding). `mode` is
`DISPLAY_SDR`, `DISPLAY_HDR10` or `DISPLAY_SCRGB` (the `DisplayMode` values).

## 13. Render graph

`iroha/render/render_graph.hpp`. Each frame you declare passes and what they touch; the
graph inserts synchronization2 barriers and layout transitions, allocates transient
images, and begins and ends dynamic rendering.

```cpp
void onRender(iroha::FrameContext& f) override {
    using namespace iroha;
    RenderGraph& g = f.graph;
    GraphImage hdr = g.createImage("hdr", {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                           .width = f.extent.x, .height = f.extent.y});
    GraphImage ldr = g.createImage("ldr", {.format = VK_FORMAT_R8G8B8A8_UNORM,
                                           .width = f.extent.x, .height = f.extent.y});

    g.addGraphicsPass("scene",
        [&](PassBuilder& b) { b.color(hdr, LoadOp::Clear, {0, 0, 0, 1}); },
        [=, this](PassContext& ctx) {
            ctx.bindPipeline(scenePso_);
            ctx.pushConstants(sceneParams);
            ctx.drawFullscreen();
        });

    g.addComputePass("tonemap",
        [&](PassBuilder& b) {
            b.sampled(hdr, ShaderStages::Compute);
            b.storageWrite(ldr, ShaderStages::Compute);
        },
        [=, this](PassContext& ctx) {
            ctx.bindPipeline(tonemapPso_);
            ctx.pushConstants(TonemapParams{ctx.sampledIndex(hdr), ctx.storageIndex(ldr)});
            ctx.dispatchFor(f.extent.x, f.extent.y);   // 8x8 groups by default
        });

    f.renderer.addBlitPass(g, "present", ldr, f.backbuffer);
}
```

**Resources**

| Call | Meaning |
|---|---|
| `createImage(name, GraphImageDesc)` | Transient image for this frame. Usage flags are inferred from the passes. Pooled across frames (matched by description and usage, freed after 3 unused frames). Contents are undefined at first use each frame. |
| `importImage(name, image, layoutIfUnknown, finalLayout)` | A persistent `Image` whose layout changes (history buffers, shadow maps). Its state is tracked across frames by `Image::id`. |

Layered rendering: an attachment image with more than one layer (a cube map or an array
created with attachment usage) has `Image::attachmentView`, a 2D-array view of mip 0's
layers. A pass that uses it as an attachment renders with every layer
(`VkRenderingInfo::layerCount`); the vertex shader picks the layer with
`SV_RenderTargetArrayIndex` (needs `shaderOutputLayer`, which the device requires). Point
light cube shadow maps are drawn this way, six faces in one pass.
| `importBuffer(name, buffer)` | A persistent `Buffer`, so the graph can place buffer barriers. |
| `desc(image)`, `isWritten(image)` | Queries while building. |

Static textures that stay in `SHADER_READ_ONLY_OPTIMAL` (everything uploaded with
`Device::uploadImage`) never need importing: read them through their bindless index.

**PassBuilder: declaring usage**

| Call | Use |
|---|---|
| `color(img, LoadOp, clear)` | Color attachment, in the pipeline's `colorFormats` order. |
| `depth(img, LoadOp, clearDepth = 0, write = true)` | Depth attachment. Reverse-Z: clear to 0 (far). |
| `sampled(img, stages)` | Read through the bindless sampled-image array. |
| `storageRead / storageWrite / storageReadWrite(img, stages)` | Bindless storage-image access (mip 0). |
| `transferSrc / transferDst(img)` | Copies and blits in your own commands. |
| `buffer(buf, BufferAccess, stages)` | `StorageRead/Write/ReadWrite`, `Uniform`, `Vertex`, `Index`, `Indirect`, `TransferSrc/Dst`. |

`LoadOp` is `Load`, `Clear` or `DontCare`. Declare each resource once per pass;
combine read and write with the `*ReadWrite` variants.

**PassContext: recording**

| Call | Meaning |
|---|---|
| `cmd()` | The `VkCommandBuffer`; record anything with it. |
| `bindPipeline(handle)` | The bindless set is already bound for graphics and compute. |
| `pushConstants(T)` / `pushConstantsRaw(ptr, size)` | Up to 128 bytes, every stage, offset 0. |
| `drawFullscreen()` | `vkCmdDraw(3, 1, 0, 0)`. |
| `dispatch(x, y, z)` / `dispatchFor(w, h, d, gx = 8, gy = 8, gz = 1)` | Compute dispatch; `dispatchFor` rounds up. |
| `image(img)`, `buffer(buf)` | The underlying `Image` / `Buffer`. |
| `sampledIndex(img)`, `storageIndex(img)` | Bindless indices to pass to shaders. |
| `renderExtent()` | Attachment size (viewport and scissor are already set to it). |
| `device()`, `pipelines()` | |

Rules:

- Passes run in the order added. Nothing is culled or reordered.
- Execute callbacks run after `onRender` returns (during `endFrame`). **Capture by value**
  everything they use; `[&]` is fine in setup callbacks only.
- A pass that adds its own barriers (e.g. for host readback) records them with
  `vkCmdPipelineBarrier2` inside the callback.
- Each pass gets a debug label (visible in RenderDoc and Nsight).

## 14. Pipelines and shader hot reload

`iroha/render/pipeline.hpp`. Every pipeline uses the single bindless pipeline layout, so
a description only names shaders and fixed-function state.

```cpp
auto& pm = renderer()->pipelines();
iroha::Expected<iroha::PipelineHandle> scene = pm.createGraphics({
    .vertex = {"passes/fullscreen", "vsMain"},
    .fragment = {"game/scene", "psScene"},
    .colorFormats = {VK_FORMAT_R16G16B16A16_SFLOAT},
    .depthFormat = VK_FORMAT_D32_SFLOAT,
    .cullMode = VK_CULL_MODE_BACK_BIT,
    .depthTest = true,
    .depthWrite = true,
    .blend = {iroha::BlendState::opaque()},
    .debugName = "scene",
});
auto cull = pm.createCompute({.compute = {"game/cull", "csCull"}, .debugName = "cull"});
pm.destroy(*scene);   // deferred until in-flight frames finish
```

| `GraphicsPipelineDesc` field | Default |
|---|---|
| `vertex`, `fragment` | `ShaderRef{module, entry}`. `fragment` may be empty (depth-only). |
| `colorFormats`, `depthFormat` | none / `UNDEFINED` (dynamic rendering formats) |
| `topology`, `polygonMode` | triangle list, fill |
| `cullMode`, `frontFace` | none, counter-clockwise |
| `depthTest`, `depthWrite`, `depthCompare`, `depthClamp` | off, off, `GREATER_OR_EQUAL` (reverse-Z), off |
| `depthBiasConstant`, `depthBiasSlope`, `depthBiasClamp` | 0, 0, 0. Depth bias is enabled when either factor is non-zero; with reverse-Z use negative values to push depth away from the light (the shadow passes use -1 and -1.75). |
| `blend` | one `BlendState` per attachment; presets `opaque()`, `alphaBlend()`, `premultipliedAlpha()`, `additive()` |

A **module** is a path relative to the shader folder, without extension:
`"game/scene"` loads `paths::shaderDir()/game/scene.spv`, produced by
`iroha_add_shaders` from `<BASE_DIR>/game/scene.slang`.

**Shader search paths**

| Call | Meaning |
|---|---|
| `addSearchPath(dir)` → `bool` | Also look for `<module>.spv` in `dir`, after the engine's shader folder and the paths added before (for an `iroha_add_shaders` `OUTPUT_DIR` of your own, or shaders shipped beside a plugin). `false` if `dir` is not a folder. Modules already loaded keep their code. |
| `addSourcePath(dir)` → `bool` | Also look for `<module>.slang` in `dir`, and use `dir` for `import` and `#include`. Watched by hot reload. Without SPIR-V for a module, engines built with runtime Slang (`IROHA_SHADER_HOT_RELOAD`) compile its source from the first source path that has it. |
| `searchPaths()`, `sourcePaths()` | The folders, absolute. |
| `findModule(module)` → path | The file a module loads from: its SPIR-V, else its source, else empty. |

`RendererConfig::shaderSearchPaths` and `RendererConfig::shaderSourceDirs` add them at
startup (the source folders whether or not hot reload is on).

**Hot reload hooks**

| Call | Meaning |
|---|---|
| `PipelineManager::hotReloadSupported()` | `true` if built with `IROHA_SHADER_HOT_RELOAD` (default ON). |
| `setHotReload(enabled, sourceDirs)` | Usually configured through `RendererConfig`. Adds `sourceDirs` to the source paths; every source path is watched. |
| `hotReloadEnabled()` | |
| `addReloadListener(fn)` → id / `removeReloadListener(id)` | `fn(const ShaderReloadEvent&)` runs on the main thread after every reload attempt, inside `beginFrame`. |
| `reloadAll()` | Recompile every loaded module now (the sandbox binds it to F5). |
| `stats()` | Pipelines, modules, reloads, failed reloads. |

`ShaderReloadEvent` has `modules` (recompiled), `pipelinesRebuilt`, `success` and
`diagnostics` (the compiler output on failure).

Behaviour: every 0.25 s the manager checks the modification times of each loaded
module's source and every file it imports. On a change it recompiles the modules
(Slang, in-process), rebuilds only the pipelines whose SPIR-V changed, and sends the old
`VkPipeline`s to the deletion queue. `PipelineHandle`s stay valid. If compilation fails,
the error is logged, the old pipelines keep running, and the next save retries.

## 15. GPU resources (Device)

`iroha/render/device.hpp`, `iroha/render/resources.hpp`. Resources are plain value types.

```cpp
iroha::Device& dev = renderer()->device();

// A device-local storage buffer, filled once:
auto vb = dev.createBuffer({.size = bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                            .debugName = "vertices"});
dev.uploadBuffer(*vb, data, bytes);
params.vertices = vb->address;          // buffer device address, read in Slang via a pointer

// A persistently mapped buffer for per-frame data:
auto ubo = dev.createBuffer({.size = 2 * sizeof(Frame), .memory = iroha::MemoryUsage::CpuToGpu});
std::memcpy(static_cast<char*>(ubo->mapped) + frame.frameSlot * sizeof(Frame), &f, sizeof f);

// A texture with a full mip chain:
auto tex = dev.createImage({.format = VK_FORMAT_R8G8B8A8_SRGB, .width = w, .height = h,
                            .mipLevels = 0 /* full chain */, .debugName = "albedo"});
dev.uploadImage(*tex, pixels, w * h * 4, /*generateMips*/ true);
params.albedo = tex->sampledIndex;      // bindless index

dev.destroyImage(*tex);                 // deferred; also frees its bindless slot
```

| Method | Notes |
|---|---|
| `createBuffer(BufferDesc)` | `TRANSFER_DST` and `SHADER_DEVICE_ADDRESS` usage are always added. `MemoryUsage::GpuOnly`, `CpuToGpu` (mapped), `GpuToCpu` (mapped, cached; call `vmaInvalidateAllocation` before reading). |
| `destroyBuffer(Buffer&)` | Deferred until every recorded frame has finished; resets the handle. |
| `createSparseBuffer(BufferDesc, blockSize)` | With `GpuInfo::sparseBuffers`: a buffer that is only addresses. Give parts of it memory, in pieces of `blockSize` bytes, with `bindSparseMemory(buffer, offset, size)` → `Expected<VmaAllocation>`, ready for uploads and the frame being recorded; take it away with `unbindSparseMemory(buffer, offset, size, memory)` when no frame in flight uses it. Reading a part without memory is harmless but gives undefined values. After `destroyBuffer`, free what is left with `freeSparseMemory(memory)`. |
| `createImage(ImageDesc)` | Creates the image and a view of all mips and layers. With more than one mip and `TRANSFER_DST` usage, `TRANSFER_SRC` is added so `uploadImage` can blit the mip chain. `SAMPLED` usage registers a bindless sampled slot (`sampledIndex`); `STORAGE` registers a storage slot (`storageIndex`, view of mip 0). `mipLevels = 0` means a full chain. `ImageDimension::Tex2D`, `Tex3D`, `Cube` (6 layers). |
| `destroyImage(Image&)` | Deferred, and releases the bindless slots. |
| `createImageView(Image, ImageViewDesc)` | An extra view of mips `[baseMip, baseMip + mipCount)` of an image, all layers, with its own bindless slot (`ImageView::index`). `ImageViewUsage::Storage` (default): a 2D-array view for cubes and arrays, 2D or 3D otherwise, layout `GENERAL`; `Sampled`: the image's default view type, layout `SHADER_READ_ONLY_OPTIMAL`. The image needs the matching usage. Use it to write a mip chain from compute, one storage view per mip. |
| `destroyImageView(ImageView&)` | Deferred, and releases the slot. Destroy views before (or with) their image. |
| `createSampler(SamplerDesc)` / `destroySampler(Sampler&)` | Registers a bindless sampler slot (`Sampler::index`). `SamplerDesc` has filters, mipmap mode, `addressModeU/V/W` (default `REPEAT`), anisotropy, compare op and LOD range; `SamplerDesc::withAddressMode(mode)` sets all three axes, and descriptions compare with `==`. |
| `uploadBuffer(dst, data, size, offset)` | Copy CPU data into a buffer. Returns at once: the data goes to staging memory, and the GPU copies it before anything of the next frame submitted. Fine to call every frame (see [Uploads while the game runs](#uploads-while-the-game-runs)). |
| `uploadImage(dst, data, size, generateMips)` | As `uploadBuffer`, without waiting. Uploads mip 0 of every layer (tightly packed) and leaves the image in `SHADER_READ_ONLY_OPTIMAL`. |
| `uploadImageLevels(dst, span<ImageLevelUpload>)` | As `uploadBuffer`, without waiting. Uploads the listed mip levels (`ImageLevelUpload{mip, data, size}`, each tightly packed rows or blocks of every layer), e.g. a KTX2 file's pre-built, block-compressed mip chain, and leaves the whole image in `SHADER_READ_ONLY_OPTIMAL`. The format's texel block must be 1, 2, 4, 8 or 16 bytes (every 8-bit RGBA, half / float, BCn, ETC2 and ASTC format; not 3-channel 8-bit ones). |
| `uploadCommands()` → `Expected<VkCommandBuffer>` | The command buffer of the uploads waiting for the next submission, to record copies of your own into without waiting. Everything before it on the queue is done when it runs. End with a barrier that makes the result visible to later commands. |
| `immediateSubmit(fn)` | Record `fn(VkCommandBuffer)`, submit it after the uploads so far, wait. It waits for the frames in flight too: load time only. |
| `takeUploadStats()` | Uploads since the last call. The renderer calls it every frame: read `RendererStats::uploads` instead. |
| `info()` | `GpuInfo`: name, vendor, device type, API version, limits, `debugUtils`, `memoryBudget`, `maxBufferSize`, `deviceMemory` (the largest device-local heap, in bytes), `sparseBuffers`, and the optional compressed texture families `textureCompressionBC`, `textureCompressionASTC` (LDR), `textureCompressionETC2`, each enabled when the GPU has it. |
| `setDebugName`, `beginLabel`, `endLabel` | Debug-utils names and command labels (no-ops without the extension). |
| `validationErrorCount()` | Validation errors seen so far. |
| `instance()`, `physicalDevice()`, `handle()`, `graphicsQueue()`, `allocator()` | Raw handles for code that goes below the engine. Vulkan functions come from volk (`#include <volk.h>`, already done by the engine headers). |

#### Uploads while the game runs

`uploadBuffer`, `uploadImage`, `uploadImageLevels` and `GpuScene::createMesh` do not wait for the
GPU, so an application may create meshes and textures as its camera moves. The geometry
buffers grow and shrink, also without waiting: see [Geometry memory](#geometry-memory). What is
left is the CPU's own work: building the vertices and copying them. Spread large amounts over
several frames. More than 64 MiB (`Device::kUploadFlushBytes`) between two frames does wait once,
to give the staging memory back: that is loading, not streaming.

When a frame takes longer than its GPU time (`RendererStats::gpuMs`), the CPU holds it up:

| `RendererStats` | Meaning |
|---|---|
| `cpuWaitMs` near the frame time | The GPU limits the frame rate; look at `gpuTimings()`. |
| `cpuWaitMs` near 0, `cpuRecordMs` large | The engine's recording. |
| both small | Your own `onUpdate` and what it calls: time its parts. |
| `uploads.sparseBindMs` large | Memory for [sparse buffers](#geometry-memory). |
| `uploads.waits` > 0 | Something called `immediateSubmit` (or passed 64 MiB); `uploads.waitMs` is what it cost. |

Format helpers in `resources.hpp`: `withColorSpace(format, srgb)` gives the `_SRGB` or
`_UNORM` twin of an 8-bit RGBA / BGRA / RGB, BC1-3, BC7, ETC2 or ASTC format (others come
back unchanged); `isBlockCompressed(format)` is true for BCn, ETC2 / EAC and ASTC.

`IROHA_VK_CHECK(expr)` asserts on a non-success `VkResult`; `IROHA_VK_TRY(expr, "what")`
returns an `Expected` error from the calling function (`iroha/render/vulkan.hpp`).

Device requirements: Vulkan 1.3 with dynamic rendering, synchronization2, descriptor
indexing (update-after-bind, partially bound, runtime arrays, non-uniform indexing),
buffer device address, timeline semaphores, scalar block layout, draw indirect count,
multi-draw indirect, shader draw parameters, sampler anisotropy, storage image
read/write without format, shader demote-to-helper-invocation and `shaderOutputLayer`
(layer selection from the vertex shader). `Device::create` fails with `ErrorCode::Unsupported` otherwise.
Block-compressed texture support (BC, ASTC LDR, ETC2) is optional.

Threading: create and destroy resources on the main thread. `Device::defer` and
`DeletionQueue::push` are thread-safe.

## 16. Bindless resources

Every pipeline sees one descriptor set (set 0) with three runtime arrays:

| Binding | Slang (`import iroha.bindless;`) | C++ index |
|---|---|---|
| 0, sampled images | `gTextures2D[]`, `gTextures2DArray[]`, `gTexturesCube[]`, `gTextures3D[]`, `gDepthTextures2D[]` (`float`) | `Image::sampledIndex` |
| 1, storage images | `gStorage2D[]`, `gStorage2DArray[]`, `gStorage3D[]` (`float4`) | `Image::storageIndex` |
| 2, samplers | `gSamplers[]`, `gComparisonSamplers[]` | `Sampler::index` |

For depth comparisons (shadow maps), create a sampler with `SamplerDesc::compareEnable`
(and `compareOp`, `GREATER_OR_EQUAL` by default for reverse-Z) and call
`sampleDepthCompare(depthTexture, comparisonSampler, uv, reference)`: it returns the
filtered fraction of texels that pass the comparison.

Buffers are not in the set: pass their 64-bit `Buffer::address` and dereference it in
Slang. Per-draw data goes through push constants (128 bytes, all stages).

Default samplers, registered first: `DefaultSampler::LinearRepeat` (0), `LinearClamp` (1),
`NearestRepeat` (2), `NearestClamp` (3), matching `SAMPLER_*` in the Slang module.
`renderer()->sampler(DefaultSampler::LinearClamp)` returns the C++ object.

Slang helpers: `sampleTexture2D(tex, sampler, uv)`, `sampleTexture2DLevel(...)`,
`loadTexture2D(tex, pixel, mip)`, `textureSize2D(tex)`, `storeImage2D(img, pixel, v)`,
`loadImage2D(img, pixel)`, `imageSize2D(img)`, `storeImage2DArray(img, texel, v)`,
`loadImage2DArray(img, texel)` (texel.z = layer or cube face),
`sampleTextureCubeLevel(tex, sampler, dir, lod)`, `sampleTexture3DLevel(...)`,
`loadTexture3D(...)`, `storeImage3D(...)`. All wrap the index in
`NonUniformResourceIndex`. `INVALID_INDEX` is `0xFFFFFFFF`.

```slang
import iroha.bindless;
struct Params { uint albedo; uint sampler; };
[[vk::push_constant]] ConstantBuffer<Params> gPush;
float4 psMain(float2 uv : TEXCOORD0) : SV_Target0 {
    return sampleTexture2D(gPush.albedo, gPush.sampler, uv);
}
```

Low level, `device().bindless()` (`BindlessHeap`): `addSampledImage(view, layout)`,
`addStorageImage(view)`, `addSampler(sampler)`, `updateSampledImage(index, view)` (swap a
streamed texture in place), `release*(index)` (only once the GPU can no longer use it),
`capacity()`, `used()`, `pipelineLayout()`, `setLayout()`, `set()`, `bind(cmd, bindPoint)`.

## 17. Deferred deletion and the frame timeline

A timeline semaphore counts frames. `Device::currentFrameValue()` is the value the frame
being recorded will signal on the GPU; `completedFrameValue()` is how far the GPU got.

```cpp
// Destroy something only once no in-flight frame can still use it:
dev.defer([d = dev.handle(), view] { vkDestroyImageView(d, view, nullptr); });

// Or retire it at an explicit timeline value:
dev.deletionQueue().push(dev.currentFrameValue(), [=] { /* ... */ });
```

| Call | Meaning |
|---|---|
| `Device::defer(fn)` | Run `fn` after every frame recorded so far has completed on the GPU. |
| `DeletionQueue::push(value, fn)` | Run `fn` once the timeline reaches `value`. Thread-safe. |
| `DeletionQueue::pending()` | Entries waiting. |
| `Device::waitFrameValue(v)`, `completedFrameValue()`, `currentFrameValue()` | Timeline queries. |

The renderer collects finished entries at the start of every frame, and flushes all of
them at shutdown. All `destroy*` functions, pipeline destruction and hot reload use
this queue, so destroying anything mid-frame (for example from `onGui`) is always safe.

## 18. Debug UI (Dear ImGui)

With `RendererConfig::enableGui` (the default), override `onGui()` and use the ImGui API
directly. The engine starts and ends the ImGui frame, routes events, and draws the UI on
top of the backbuffer after your passes: into an `R8G8B8A8_UNORM` layer (pass
`debug ui`), composited onto the backbuffer encoded for the display mode, at paper white
in HDR (pass `debug ui composite`).

```cpp
#include <imgui.h>
void onGui() override {
    ImGui::Begin("Lighting");
    ImGui::SliderFloat("exposure", &exposure_, 0.1f, 8.f);
    ImGui::End();
}
```

- While ImGui wants the mouse or keyboard, those events skip `onEvent`, listeners
  and `Input` (see [frame order](#2-frame-order-contract)).
- Window layout is saved to `iroha_imgui.ini` in the working directory.
- ImGui's colors are sRGB-encoded and blended as such, so they appear as authored in
  every display mode.

### Textures in the UI

Register an image to get an id for `ImGui::Image` (a `GuiTextureId`, which is an
`ImTextureID`):

```cpp
auto id = renderer.addGuiTexture(image);  // Expected<GuiTextureId>
if (!id) log::warn("{}", id.error().message);
...
ImGui::Image(*id, ImVec2(128, 128));
...
renderer.removeGuiTexture(*id);           // before destroying the image
```

| Renderer member | Notes |
|---|---|
| `addGuiTexture(image or view, layout = SHADER_READ_ONLY_OPTIMAL)` → `Expected<GuiTextureId>` | One descriptor set (sampled image) from the UI's pool. The image must be in `layout` whenever the UI is drawn: uploaded images are (`uploadImage`); render-graph images are not, unless a pass leaves them so. Refused with a message when the UI is off (`Unsupported`), the view is null (`InvalidArgument`), all `RendererConfig::guiMaxTextures` slots are taken (`OutOfMemory`, naming the limit), or the allocation fails (`VulkanError`). An id that would draw another texture is never handed out. |
| `removeGuiTexture(id)` | Frees the slot once the GPU is done with the frames that drew it (until then it still counts). Unknown ids are ignored with a warning. |
| `guiTextureCount()`, `guiTextureCapacity()` | Slots in use (removed ones in flight included) and `guiMaxTextures` (0 with the UI off). |

`RendererConfig::guiMaxTextures` (default 1024) sizes the pool; ImGui's own font atlas
has descriptors of its own on top. Each slot is one small descriptor set, so raising it
costs little.

## 19. Math helpers

`iroha/core/math.hpp`. glm types throughout; the engine is right-handed with +Y up and
cameras looking down -Z.

| Function / type | Notes |
|---|---|
| `Aabb{min, max}` | Default-constructed empty. `empty()`, `center()`, `extent()`, `expand(point or Aabb)`, `transformed(mat4)` (the box around the transformed box). |
| `Sphere` | `glm::vec4`: xyz center, w radius. `boundingSphere(Aabb)`. |
| `perspectiveReverseZ(fovY, aspect, near)` | Reverse-Z, infinite far plane, Vulkan clip space (Y down, depth 0..1). Depth 1 is the near plane, 0 is infinitely far: clear depth to 0 and test with `GREATER_OR_EQUAL` (the default in `GraphicsPipelineDesc`). |
| `perspectiveReverseZ(fovY, aspect, near, far)` | The same with a finite far plane. |
| `orthographicReverseZ(l, r, b, t, near, far)` | Orthographic, same conventions. |
| `frustumPlanes(viewProj)` | Six normalized planes (left, right, top, bottom, near, far) with normals pointing inside. An infinite far plane comes back as `(0,0,0,1)`, which never culls. |
| `sphereInFrustum(planes, sphere)` | The CPU version of the GPU cull test. |
| `maxScale(mat4)` | Largest axis scale, to scale a bounding radius. |
| `ev100FromCamera(aperture, shutterSeconds, iso)` | Exposure value at ISO 100: `log2(N² / t · 100 / ISO)`. f/16, 1/125 s, ISO 100 gives 14.97 ("sunny 16"). |
| `ev100FromLuminance(averageLuminance)` | The EV100 a reflected-light meter (K = 12.5) picks for this average luminance (cd/m²): `log2(L · 100 / 12.5)`. |
| `exposureFromEv100(ev100)` | Factor from luminance (cd/m²) to display-referred values: `1 / (1.2 · 2^EV100)` (saturation-based, as in Frostbite and Filament). |

## 20. Assets: images, glTF models and palettes

`iroha/assets/image.hpp`, `iroha/assets/model.hpp`, `iroha/assets/palette.hpp`. Loaders return plain CPU data and
touch no engine state, so they can run on any thread. Upload the result on the main
thread (see [GPU scene](#21-gpu-scene-meshes-textures-materials-instances)).

```cpp
// Decode in the background, upload when ready:
auto future = std::async(std::launch::async, [] { return iroha::assets::loadGltf("ship.glb"); });
// ... later, in onUpdate:
if (future.wait_for(0s) == std::future_status::ready) {
    if (auto model = future.get()) {
        auto handle = scene_->uploadModel(*model);
        if (handle) scene_->instantiate(*handle, glm::mat4(1.f));
    } else {
        iroha::log::error("{}", model.error().message);
    }
}
```

### Images

| Function | Notes |
|---|---|
| `assets::loadImage(path, ImageLoadOptions)` | PNG, JPEG, TGA, BMP, PSD, GIF (first frame), HDR, PIC, PNM through stb_image, and KTX2 (recognized by its signature, whatever the extension). 8-bit files become `PixelFormat::Rgba8`, `.hdr` files `Rgba32F`, KTX2 files `Gpu`. |
| `assets::loadImageFromMemory(bytes, name, ImageLoadOptions)` | The same from memory. |
| `assets::loadKtx2FromMemory(bytes, name, ImageLoadOptions)` | A 2D KTX2 texture with any number of mips (cube maps, arrays and 3D textures fail with `ErrorCode::Unsupported`). Basis Universal payloads (ETC1S / BasisLZ and UASTC) are transcoded to `ImageLoadOptions::compression`; any other format (BCn, ASTC, ETC2, 8-bit, half or float, HDR ones included) is kept as stored. Zstandard and zlib supercompression are undone. |
| `assets::isKtx2(bytes)` | True if the bytes start with the KTX2 signature. |
| `assets::solidImage(w, h, r, g, b, a)` | A 1-color RGBA8 image (placeholders, defaults). |

`ImageData{width, height, format, pixels, name}`: for `Rgba8` and `Rgba32F`, tightly
packed RGBA with row 0 at the top. `valid()` checks it has pixels; `bytesPerPixel(format)`
gives 4, 16, or 0 for `Gpu`. More fields:

| Field | Meaning |
|---|---|
| `vkFormat` | `PixelFormat::Gpu`: the `VkFormat` of `pixels`. Formats that have an sRGB twin are stored as the `_UNORM` one; `GpuScene::createTexture(image, srgb)` picks the color space. |
| `mips` | `PixelFormat::Gpu`: `ImageMip{offset, size, width, height}` per level, level 0 first, all inside `pixels`. |
| `srgb` | The KTX2 file says its colors are sRGB-encoded (its transfer function). A hint: glTF decides by texture slot instead. |
| `hdr` | Float radiance: `Rgba32F`, or a half / float / B10G11R11 / E5B9G9R9 / BC6H / ASTC HDR KTX2. |
| `transcoded` | A Basis Universal KTX2, transcoded at load. |

`ImageLoadOptions::compression` is a `TextureCompression`: `Bc` (BC7, the default),
`Astc` (ASTC 4x4), `Etc2` (ETC2 RGBA8) or `None` (uncompressed RGBA8, 4 times the memory).
Pass `GpuScene::textureCompression()`, the best family the GPU samples.
`textureCompressionName(c)` gives a display name.

```cpp
auto sky = iroha::assets::loadImage("sky.ktx2", {.compression = gpu.textureCompression()});
auto tex = gpu.createTexture(*sky, /*srgb*/ sky->srgb);   // keeps the file's mips
```

### glTF 2.0

`assets::loadGltf(path, GltfLoadOptions)` reads `.gltf` (external, embedded or data-URI
buffers) and `.glb`. Blender's glTF exporter output loads as-is.

| `GltfLoadOptions` | Default | Meaning |
|---|---|---|
| `clusters` | false | Split large static meshes for [cluster culling](#cluster-culling) here, on the loading thread, rather than in the background after upload. |
| `generateTangents` | true | Compute tangents for primitives that have UVs but no `TANGENT`. |
| `generateNormals` | true | Flat normals for primitives without `NORMAL`. |
| `decodeThreads` | 0 | Image decode threads (0 = hardware concurrency). |
| `textureCompression` | `Bc` | Transcode target for KTX2 images (`KHR_texture_basisu`); pass `GpuScene::textureCompression()`. |

Supported: triangle primitives (indexed or not), `POSITION`, `NORMAL`, `TANGENT`,
`TEXCOORD_0`, `JOINTS_0` and `WEIGHTS_0` in any accessor type (normalized or quantized),
skins (joints, inverse bind matrices, skeleton) and morph targets (`POSITION`, `NORMAL` and
`TANGENT` offsets, the mesh's default `weights`, node `weights`, and target names from the
mesh's `extras.targetNames`, as Blender writes them; see [Skinning and morph
targets](#26-skinning-and-morph-targets)), animations (positions, rotations, scales and morph
weights with step, linear or cubic spline keys; see [Animations](#animations)), sparse accessors, PNG and
JPEG images, KTX2 images through `KHR_texture_basisu` (preferred over the texture's PNG /
JPEG `source`, which is then not decoded; if the KTX2 image fails, the `source` is used
instead), samplers, the metallic-roughness model, node hierarchies with TRS or
matrices, `KHR_lights_punctual`, `KHR_materials_emissive_strength`, `_unlit`, `_ior`,
`_transmission`, `_volume`, `_dispersion`, `_diffuse_transmission`, `_sheen`,
`_anisotropy`, `KHR_mesh_quantization`.

Further joint sets (`JOINTS_1` / `WEIGHTS_1`, ...) are folded in: each vertex keeps its
four largest weights, renormalized (with a warning if a nonzero weight was dropped).
Weights are renormalized to sum to 1; a vertex whose weights are all 0 keeps its bind pose.
Warnings also flag a skinned mesh whose node has no skin (drawn in the bind pose) and
joint indices the node's skin does not have (those influences are ignored).

Skipped with a warning (logged once and listed in `ModelData::warnings`): non-triangle
primitives, `KHR_texture_transform`, texture coordinate
sets other than 0, vertex colors, WebP and DDS images, Draco and meshopt compression.
An image that fails to decode is replaced by a magenta placeholder. Images no texture
uses are not decoded (they stay empty in `ModelData::images`).

`ModelData` is index-based, mirroring glTF:

| Field | Contents |
|---|---|
| `images` | `ImageData`, decoded (empty for images no texture uses). |
| `textures` | `TextureData{image, sampler (SamplerDesc), name}`. |
| `materials` | `MaterialData`: base color, metallic, roughness, normal (+scale), occlusion (+strength), emissive (+strength) factors and `TextureRef`s; `alphaMode`, `alphaCutoff`, `doubleSided`, `unlit`; `ior` (`KHR_materials_ior`), `transmissionFactor` + `transmissionTexture` (R) (`KHR_materials_transmission`), `thicknessFactor` + `thicknessTexture` (G), `attenuationColor`, `attenuationDistance` (`KHR_materials_volume`; an infinite distance becomes 0), `dispersion` (`KHR_materials_dispersion`, 20 / Abbe number), `diffuseTransmissionFactor` + `diffuseTransmissionTexture` (A), `diffuseTransmissionColorFactor` + `diffuseTransmissionColorTexture` (sRGB) (`KHR_materials_diffuse_transmission`), and `subsurface` + `subsurfaceRadius`: glTF has no published subsurface extension, so the loader sets `subsurface = 1` for thick translucent materials (diffuse transmission with a `KHR_materials_volume` thickness), each channel's scatter distance being the volume's mean free path, `attenuationDistance / -ln(attenuationColor)` (at most 10 × `attenuationDistance`; without an attenuation distance the default radius stays). See [Subsurface scattering](#subsurface-scattering-and-diffuse-transmission). `sheenColorFactor` + `sheenColorTexture` (sRGB RGB), `sheenRoughnessFactor` + `sheenRoughnessTexture` (A) (`KHR_materials_sheen`; one texture may serve both, uploaded once per color space). See [Sheen](#sheen-cloth). `anisotropyStrength`, `anisotropyRotation`, `anisotropyTexture` (linear: RG direction, B strength) (`KHR_materials_anisotropy`). `hair`, `hairShift`, `hairScatter`, `hairSpecular`: glTF has no hair extension, so the loader reads them from the material's `extras`, `"iroha_hair": {"shift": 0.035, "scatter": 0.5, "specular": 1}` (any key may be left out; the object's presence turns hair on), which Blender writes from a material's custom properties. See [Anisotropy and hair](#anisotropy-and-hair). |
| `meshes` | `MeshData{name, vertices, indices, material, bounds, skin, morphTargets}`, one per glTF primitive. `skin` holds one `SkinVertex{joints (u16 × 4), weights (float × 4)}` per vertex, or is empty for an unskinned mesh. `morphTargets` holds `MorphTarget{name, defaultWeight, positions, normals, tangents, vertices}`, each array one offset per vertex or empty when the target leaves that attribute alone. |
| `nodes` | `NodeData{name, parent, children, local, world, meshes, light, camera, skin, morphWeights, inScene}`. `world` is computed for the default scene; `skin` indexes `skins` (-1 = none) and deforms the node's skinned meshes; `morphWeights` (glTF node `weights`, empty = none) override its meshes' default weights. |
| `skins` | `SkinData{name, joints (node indices), inverseBindMatrices (one per joint, identity when the file has none), skeleton (-1 = none)}`. |
| `roots` | Root nodes of the default scene. |
| `lights` | `LightData{name, type, color, intensity, range, innerConeAngle, outerConeAngle}` (used from M3). |
| `cameras` | `CameraData{name, perspective, yfov, aspectRatio, xmag, ymag, znear, zfar}` (used from M3). |
| `animations` | `AnimationClip{name, duration, channels}` per glTF animation; see [Animations](#animations). |
| `bounds` | World-space bounds of the default scene (skinned meshes in their bind pose). |
| `warnings` | Features that were skipped. |

`Vertex` is the engine's only vertex format: `position`, `normal`, `tangent` (xyz, w =
bitangent sign), `uv`; 48 bytes. `assets::generateTangents(vertices, indices)` can be called
on procedural meshes. Tangents follow the glTF convention: `cross(normal, tangent.xyz) *
tangent.w` points toward decreasing v, and normal maps have +Y up (OpenGL style, which is
what Blender bakes).

### Palettes

Color lists for `PostProcess`'s color quantization (`ColorQuantizationSettings::palette`):
sRGB-encoded `glm::vec3` colors (0..1) in file order, at most `kMaxPaletteColors` (256).

| Function | Notes |
|---|---|
| `assets::loadPalette(path)` | By extension: `.hex` (one `RRGGBB` per line, `#` allowed; Lospec's export), `.gpl` (GIMP: the `GIMP Palette` header, `Name:` / `Columns:` / `#` lines skipped, then `R G B [name]` in 0..255), `.txt` (Paint.NET: `AARRGGBB` per line, `;` comments, alpha ignored), anything else is loaded as an image (8-bit: PNG, BMP, GIF, ...) and its distinct opaque colors are taken in reading order. |
| `assets::parsePalette(text, PaletteFormat)` | The text formats from memory (`Hex`, `Gpl`, `PaintNet`). |

Errors: `ParseError` with the line number for a malformed line or no colors,
`InvalidArgument` past 256 colors.

```cpp
if (auto colors = iroha::assets::loadPalette("palettes/dusk16.hex")) {
    post_->settings.quantization.mode = iroha::QuantizeMode::Palette;
    post_->settings.quantization.palette = std::move(*colors);
}
```

## 21. GPU scene: meshes, textures, materials, instances

`iroha/render/gpu_scene.hpp`. `GpuScene` owns GPU geometry, textures, materials,
instances, lights and fog volumes, and draws them with GPU frustum culling,
indirect-count draws, clustered (Forward+) lighting, shadow maps, froxel volumetric fog,
weighted blended order-independent transparency and screen-space refraction (see
[architecture.md](architecture.md#gpu-driven-scene-m2)). It is the rendering backend of
the ECS [Scene](#22-scene-ecs-entities-transforms-lights-cameras), which most
applications use instead; it can also be driven directly, as below.

```cpp
class Game : public iroha::Application {
    std::unique_ptr<iroha::GpuScene> scene_;

    bool onInit() override {
        auto scene = iroha::GpuScene::create(*renderer());
        if (!scene) return false;
        scene_ = std::move(*scene);

        auto model = iroha::assets::loadGltf("level.glb");
        if (!model) return false;
        auto level = scene_->uploadModel(*model);
        scene_->instantiate(*level);                       // at its glTF transform

        // Procedural geometry and a hand-made material:
        std::vector<iroha::Vertex> verts = makeQuad();
        std::vector<iroha::u32> idx = {0, 1, 2, 0, 2, 3};
        iroha::assets::generateTangents(verts, idx);
        auto quad = scene_->createMesh(verts, idx, "quad");
        auto gold = scene_->createMaterial({.name = "gold", .baseColorFactor = {1.f, 0.78f, 0.34f, 1.f},
                                            .metallicFactor = 1.f, .roughnessFactor = 0.3f});
        sign_ = *scene_->addInstance(*quad, *gold, glm::translate(glm::mat4(1.f), {0, 2, 0}));
        return true;
    }

    void onRender(iroha::FrameContext& f) override {
        auto hdr = f.graph.createImage("hdr", {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                               .width = f.extent.x, .height = f.extent.y});
        auto depth = f.graph.createImage("depth", {.format = iroha::GpuScene::kDepthFormat,
                                                   .width = f.extent.x, .height = f.extent.y});
        iroha::SceneView view;
        view.view = camera_.view();
        view.proj = iroha::perspectiveReverseZ(glm::radians(60.f), aspect, 0.05f);
        view.preExposure = iroha::exposureFromEv100(15.f); // or let PostProcess::prepare pick it
        scene_->addPasses(f, view, hdr, depth);
        // ... tonemap hdr (PostProcess, section 23) and blit to f.backbuffer
    }

    void onShutdown() override { scene_.reset(); } // before the renderer goes away
};
```

### Creating the scene

`GpuScene::create(renderer, GpuSceneConfig)`:

| `GpuSceneConfig` | Default | Meaning |
|---|---|---|
| `surfaceShader` | `""` | Start with an application's surface shader ([Custom shaders](#27-custom-shaders-surface-shaders-and-pass-hooks)) instead of setting it later with `setSurfaceShader`, which compiles every mesh shader twice. `create` fails if it cannot be loaded. |
| `colorFormat` | `R16G16B16A16_SFLOAT` | Format of the color target given to `addPasses`. |
| `velocityFormat` | `R16G16_SFLOAT` | Format of the velocity target given to `addPasses`. |
| `maxInstances` | 65536 | Visible instances (draw records). Sizes the draw table and the command buffers. |
| `maxMaterials` | 8192 | Live materials. |
| `initialVertexCapacity` | 256 Ki | Vertices (48 bytes each) that have memory from the start and keep it. More comes as needed: see [Geometry memory](#geometry-memory). |
| `initialIndexCapacity` | 2 Mi | The same for indices (4 bytes each). |
| `sparseGeometry` | true | Give the vertex and index buffers memory in blocks, where the GPU can. Off: copy them to larger and smaller ones. |
| `maxLights` | 4096 | Lights of every type. |
| `sunShadowResolution` | 2048 | Size of each sun cascade shadow map. |
| `spotShadowResolution` | 1024 | Size of each spot light shadow map. |
| `maxSpotShadows` | 8 | Spot shadow maps per frame. The nearest casting spot lights in view get them. |
| `pointShadowResolution` | 512 | Face size of each point light's cube shadow map. |
| `maxPointShadows` | 4 | Point-light cube shadow maps per frame. The nearest casting point lights in view get them; each costs six culled views and one layered depth pass. |
| `clusterDepthRange` | 500 | Depth covered by the light clusters; the last slice extends to infinity. |
| `fogGrid` | (160, 90, 128) | Froxels of the volumetric fog: screen tiles across, down, and depth slices. Three 3D `RGBA16F` images of this size (8 bytes per froxel each, 14 MiB at the default) are created when fog is first enabled. Cost scales with the product. |
| `maxFogVolumes` | 256 | Fog volumes drawn per frame; the nearest ones in range are kept. |
| `causticResolution` | 1024 | Photons per side of the caustic map: one leaves each texel of the sun's view of the transmissive surfaces, and the caustic map and the sun's depth maps have this size. Cost scales with its square. Images (three `D32` depth maps, three `RGBA16F` and one `R32F` view of the transmissive surfaces, the `RGBA16F` map: 48 MiB at the default) and 12 MiB of photon sums are created the first time caustics run. |
| `causticVolumeGrid` | (128, 128, 32) | Caustic light in the air, for the fog: texels across and down the caustic map and depth layers along the sun. A 3D `RGBA16F` image of this size plus a photon buffer (12 bytes per texel). |
| `environmentResolution` | 256 | Face size of the image-based lighting cube maps: the sky capture (full mip chain) and the prefiltered reflections (one mip per roughness step down to 4 texels, at most 8). Both `RGBA16F`, about 8.5 MiB at the default with the 128² BRDF table, created the first time image-based lighting runs. |
| `environmentSamples` | 64 | GGX samples per texel when prefiltering the reflections (filtered importance sampling, so few are needed). |
| `reflectionProbeResolution` | 128 | Face size of each [reflection probe](#reflection-probes)'s prefiltered cube (`RGBA16F`, one mip per roughness step down to 4 texels, about 0.4 MiB at the default). Up to 4 sets of capture images (color, depth and source mips, about 1 MiB each at the default) are created as captures need them. |
| `maxReflectionProbes` | 64 | Reflection probes in the scene, which is also the most blended in a frame. |
| `reflectionProbeShadowResolution` | 1024 | Size of the sun shadow map each probe capture renders (one per capture of a frame, at most 4). |
| `giProbes` | (20, 10, 20) | Probes of each [global illumination](#global-illumination) grid (x, height, z; at least 4). About 1.6 KB per probe and grid, for 6 grids (38 MB), created when it first runs. |
| `rayTrianglesPerFrame` | 2000000 | Triangles whose acceleration structures are built per frame, at least one mesh. |
| `maxClusterCommands` | 262144 | For [cluster culling](#cluster-culling): the most clusters of the objects a view sees, per kind of material: the camera; half as many for a sun cascade, an eighth for other views (with more than eight of those, they share that of eight, down to a 64th each). Objects beyond that are drawn as a whole. 20 bytes each, taken only as far as the scene has clusters. 0 = no clusters. |

The depth target must be `GpuScene::kDepthFormat` (`D32_SFLOAT`). Destroy the scene
(reset the `unique_ptr`) in `onShutdown`, before the renderer shuts down.

### Geometry memory

All meshes share one vertex buffer and one index buffer. Their memory follows what is in them:

- **Growing.** Memory is added in blocks of 8 MiB, only for the places in use. Nothing is copied, the buffers never move, and
  there is no moment at which an old and a new buffer take memory side by side.
- **Shrinking.** `destroyMesh` frees a mesh's room once the frames in flight are done with it. New meshes take free places
  at low addresses first, so that the upper blocks run empty. A block that was empty for 120 frames gives its memory back to the
  system. A block that still holds a small part of one mesh stays.
- **Replacing a large part at once** (a teleport). Destroy the old, call `reclaim()`, then create the new: it takes the room of the old
  instead of blocks beside it.
- **What stays.** `initialVertexCapacity` and `initialIndexCapacity` have memory from the start and keep it. There is no
  need to raise them for a large world.
- **Other GPUs.** This needs sparse buffers (`GpuInfo::sparseBuffers`; NVIDIA, AMD and newer Intel GPUs have them). Without them, or with
  `sparseGeometry = false`, a full buffer is copied to one a quarter larger (more if it grows again in the same frame), and to a
  smaller one when the upper half has been empty for 120 frames. Both exist until the frames in flight are done.

`stats()` tells `geometryBytesUsed`, `geometryBytes` (the memory both buffers have) and `sparseGeometry` (whether they work in blocks);
`verticesUsed`, `vertexCapacity`, `indicesUsed` and `indexCapacity` tell the same per buffer. What it costs the CPU is in
`RendererStats::uploads`: `sparseBinds` (blocks added or removed in the last frame) and `sparseBindMs`. If a driver takes long for it
(frames that hitch while `sparseBinds` is above 0), set `sparseGeometry` to false or the initial capacities higher.

The index buffer holds the triangles of a mesh with [clusters](#cluster-culling) once, in the clusters' order. If your material blends
without order-independent transparency, the triangles of one mesh are then blended in another order than you gave: pass
empty clusters to `createMesh` to keep yours.

### Handles

`MeshHandle`, `TextureHandle`, `MaterialHandle`, `InstanceHandle`, `ModelHandle`, `LightHandle`, `FogVolumeHandle` and `ReflectionProbeHandle` are
`Handle<Tag>{index, generation}`. A default-constructed handle is invalid (`valid()`).
Destroying an object bumps its slot's generation, so a stale handle is detected: getters
return `nullptr` or `std::nullopt`, setters and destroys do nothing, and `updateMaterial`
returns false.

### API

| Method | Notes |
|---|---|
| `createMesh(vertices, indices, name, skin = {}, morphTargets = {}, clusters = nullptr)` | Upload a triangle list into the shared buffers, without waiting for the GPU. Computes object bounds. With `skin` (one `SkinVertex` per vertex) the mesh is skinned; with `morphTargets` its instances blend them by their weights: see [Skinning and morph targets](#26-skinning-and-morph-targets). `clusters`: see [Cluster culling](#cluster-culling). |
| `createGridMesh(vertices, size, uvMin = 0, uvMax = 1, name)` | A flat grid in the XZ plane facing +Y: `vertices.x` × `vertices.y` vertices (at least 2 each) spanning `size` meters, centered on the origin, UVs from `uvMin` to `uvMax` (u along +X, v along +Z), tangents along +X. For [displacement-mapped](#displacement-maps) surfaces put `uvMin` and `uvMax` at the centers of the map's first and last texels, so every vertex samples exactly one texel. |
| `destroyMesh(mesh)` | Removes the instances that use it; the range is reused once in-flight frames are done. |
| `reclaim()` | Waits for the GPU and frees at once what was destroyed: meshes' ranges, and every deferred buffer and image. It stalls. Only between frames (`onUpdate`, not `onRender`). |
| `meshBounds(mesh)` | Object-space `Aabb` (bind pose). |
| `meshJointCount(mesh)` | Joint matrices the mesh's instances take: 1 + its largest weighted joint index; 0 for an unskinned mesh. |
| `meshMorphTargets(mesh)` | `MorphTargetInfo{name, defaultWeight, maxOffset, vertices}` per morph target (empty if none). |
| `overrideVertices(instance, vertices)`, `releaseVertices(instance)` | Draw an instance of a skinned or morphed mesh with these vertices (a `Vertex` for each of the mesh, in object space) instead of its pose, until released: for skins you compute. `Garment`s use it. |
| `createDynamicMesh(vertices, indices, name)` | A mesh whose vertices you move each frame: cloth, or anything you compute. Each instance has vertices of its own, which start as these; triangles and UVs stay. Drawn as a whole, without clusters. |
| `createStrandMesh(StrandMeshDesc)` | Hair, fur or grass strands as camera-facing ribbons; see [Anisotropy and hair](#anisotropy-and-hair). Fails on a strand of fewer than 2 points, point counts that do not add up to the points given, or a root width that is not positive. |
| `meshStrandWidth(mesh)` | A strand mesh's (root, tip) widths; nullopt for other meshes. |
| `createTexture(image, srgb, generateMips = true)` | Upload an `ImageData` (blocking). `srgb` for color data (base color, emissive), false for data maps. `PixelFormat::Gpu` images (KTX2) keep their format and mip levels, with the color space from `srgb` where the format has an sRGB twin. Mips are generated with blits only for single-level images in a format that allows it (never block-compressed ones). Fails with `ErrorCode::Unsupported` if the GPU cannot sample the format. |
| `textureCompression()` | The best block-compressed family the GPU samples: `Bc`, then `Astc`, then `Etc2`, else `None`. Pass it to `ImageLoadOptions` / `GltfLoadOptions` when loading KTX2 files. |
| `importTexture(image)` | Use an `Image` you own as a material texture, e.g. one a compute pass rewrites every frame. It must have sampled usage and, whenever the scene passes draw, be in `SHADER_READ_ONLY_OPTIMAL` with its writes visible to the vertex and fragment shaders: end the passes that write it with a graph pass that declares it `sampled(image, ShaderStages::All)`. |
| `destroyTexture(texture)` | Deferred. Materials that use it lose that texture. An imported texture is forgotten, not destroyed: destroy its image yourself afterwards (`Device::destroyImage` defers until the frames in flight are done). |
| `sampler(SamplerDesc)` | Bindless index of a sampler with this description, created once and cached. |
| `createMaterial(Material)` / `updateMaterial(handle, Material)` / `material(handle)` / `destroyMaterial(handle)` | Materials are edited by value; an update reaches the GPU on the next frame. Instances of a destroyed material fall back to `defaultMaterial()`. |
| `defaultMaterial()` | White dielectric, roughness 0.5. Never destroyed. |
| `materials()` | Every live material, for editors. |
| `addInstance(mesh, material, transform)` | Place a mesh. An invalid material means the default. |
| `setVisibleToCamera(instance, bool)`, `setVisibleInReflections(instance, bool)` | Leave an instance out of the camera's view alone (it still casts shadows and shows in probes and [ray-traced reflections](#ray-traced-reflections)), or out of those reflections alone. Both true by default. |
| `rayTracingSupported()` | The GPU has the ray queries that `ReflectionSettings::rayTraced` needs. |
| `setTransform`, `transform`, `setMaterial`, `setVisible`, `setCastShadows`, `removeInstance` | Per-instance edits; all O(1). Hidden instances keep their data but are not sent to the GPU. Instances cast shadows by default; blended and transmissive materials never do. |
| `setSkinPose(instance, joints)`, `skinPose(instance)` | Pose an instance of a skinned mesh with joint matrices (mesh space to the instance's object space). See [Skinning and morph targets](#26-skinning-and-morph-targets). |
| `setVertices(instance, positions, normals = {}, tangents = {})` | For an instance of a dynamic mesh: one position per vertex, in object space, and as many normals and tangents, or none. Uploaded with the next frame (two times 48 bytes per vertex); one that is not set again costs nothing. Culling, shadows, motion blur, TAA and ray-traced light follow. False for the wrong number or another kind of mesh. |
| `setMorphWeights(instance, weights)`, `morphWeights(instance)` | Set the morph target weights of an instance of a mesh with targets. |
| `instanceBounds(instance)` | The object-space bounding sphere the instance is culled with: the mesh's, or for a skinned or morphed instance its current pose's and weights'. |
| `addLight(LightDesc)` / `updateLight(handle, LightDesc)` / `light(handle)` / `removeLight(handle)` / `lights()` | Point, spot and directional lights, edited by value. See [Lights](#lights). |
| `addFogVolume(FogVolumeDesc)` / `updateFogVolume(handle, FogVolumeDesc)` / `fogVolume(handle)` / `removeFogVolume(handle)` / `fogVolumes()` | Local boxes and ellipsoids of fog, edited by value. Drawn while `SceneView::fog` is enabled. See [Volumetric fog](#volumetric-fog). |
| `addReflectionProbe(ReflectionProbeDesc)` / `updateReflectionProbe(handle, desc)` / `reflectionProbe(handle)` / `removeReflectionProbe(handle)` / `reflectionProbes()` | Local reflection probes, edited by value. `addReflectionProbe` fails when `maxReflectionProbes` are in the scene. See [Reflection probes](#reflection-probes). |
| `captureReflectionProbe(handle)`, `captureReflectionProbes()`, `reflectionProbeReady(handle)` | Capture one probe or all of them again in coming frames; whether a probe has been captured at least once. |
| `uploadModel(ModelData)` | Upload every mesh, texture and material of a loaded model. Images used as base color or emissive go up as sRGB, others as linear (an image used both ways is uploaded twice). A texture whose format the GPU cannot sample (e.g. a pre-compressed ASTC KTX2 on a desktop GPU) is skipped with a warning. Returns a `ModelHandle`; `model(handle)` gives `ModelInfo` (created handles, instances, bounds, triangle count, and the model's nodes, roots, lights, cameras and animations for `Scene::instantiate`). |
| `instantiate(model, transform)` | One instance per mesh of every node in the default scene, at `transform * node.world`. Skinned meshes are posed once by their joints' default-scene transforms, and morphed meshes take their node's weights (else the mesh's defaults). Returns the instances; call it as often as you like. Lights and cameras are not created, and poses do not follow anything afterwards: use `Scene::instantiate` for those. |
| `destroyModel(model)` | Removes the instances `instantiate` made and frees its meshes, materials and textures. Destroy the entities `Scene::instantiate` made first. |
| `models()` | Every live model. |
| `setSurfaceShader(module)` → `Expected<void>` / `surfaceShader()` | Draw every mesh with an application's surface shader (a module that includes `passes/mesh.slang`, see [Custom shaders](#27-custom-shaders-surface-shaders-and-pass-hooks)); `""` returns to `passes/mesh`. On failure the current pipelines stay. |
| `addPasses(frame, SceneView, color, depth, velocity)` | Adds the scene passes to this frame's graph (see below). `velocity` receives per-pixel motion for TAA and motion blur. |
| `addPasses(frame, SceneView, color, depth)` | The same with a transient velocity target, for when nothing reads it. |
| `stats()` | `GpuSceneStats`: counts, geometry and texture memory, `compressedTextures` (block-compressed ones), and `visibleDraws` per bucket (from the GPU, two frames late). The 8 buckets, in order: opaque, masked, blend, transmission, each single- then double-sided (`GpuScene::kBucketCount`). |

`Material` mirrors `MaterialData` with handles instead of indices: each texture slot is a
`TextureBinding{texture, sampler}` where `sampler` is a bindless sampler index
(`LinearRepeat` by default, or one from `sampler(desc)`). Its transmission fields are
described under [Transparency](#transparency).

### Displacement maps

Not a glTF feature: a vector displacement map moves each vertex by an object-space offset,
in every pass that draws the mesh (camera, shadow maps, caustics), so a heightfield
rewritten on the GPU every frame needs no mesh upload. `ShallowWater` uses it for its
water surface and bed.

| `Material` field | Default | Meaning |
|---|---|---|
| `displacementTexture` | none | RGB = offset added to the vertex position (object units), sampled at the vertex's UV at mip 0. Use a float format (`RGBA32F` or `RGBA16F`) and a clamping sampler (`NearestClamp` when each vertex sits on a texel center). |
| `displacementScale` | 1 | Multiplies the offset. |
| `displacementBound` | 0 | The longest offset the map produces, after the scale: added to the mesh's bounding sphere for culling (and to the caustic region). Too small and displaced parts vanish at the screen's edges. |

Detail finer than the mesh's vertices is lost, so pair it with a normal map. Velocity
(TAA, motion blur) follows the instance's motion only, not the displacement's.

A material with `oceanSurface` set is displaced by the scene's ocean waves instead; see
[Ocean and wind](#25-ocean-and-wind).

### Lights

`LightDesc`:

| Field | Default | Meaning |
|---|---|---|
| `type` | `LightType::Point` | `Directional`, `Point` or `Spot`. |
| `position` | 0 | World position (point, spot). |
| `direction` | (0, 0, -1) | Direction the light travels (spot, directional). Normalized for you. |
| `color` | white | Linear RGB. |
| `intensity` | 1 | Candela (point, spot) or lux (directional), as in glTF `KHR_lights_punctual`. See [physical units](#physical-units). |
| `range` | 0 | Distance where the light reaches zero (point, spot). 0 derives it each frame from the intensity and `SceneView::preExposure`: the distance where the exposed light falls to 0.02. A lamp therefore reaches farther at night than in daylight. Smaller ranges mean fewer lights per cluster. |
| `innerConeAngle`, `outerConeAngle` | 0, π/4 | Spot cone half-angles in radians; full intensity inside the inner one, zero outside the outer one. |
| `castShadows` | false | Directional: the light chosen as the sun gets cascaded shadows (see `SceneEnvironment::sunLight`). Spot: a shadow map while it is among the `maxSpotShadows` nearest casting spots in view. Point: a cube shadow map while it is among the `maxPointShadows` nearest casting point lights in view (90-degree faces out to `range`, filtered like the others, also shadowing the fog). |
| `sourceRadius` | 0 | Point and spot: radius of the visible emitter (a bulb), meters. The light is drawn as a disk facing the camera at its physical radiance, `intensity / (π r²)` cd/m² (a 140 cd bulb of 3 cm: about 50 000), depth-tested and dimmed by the fog, so it blooms, flares and casts diffraction spikes. Spots are dimmed by their cone toward the camera. Disks under 1 pixel are drawn at 1 pixel with their energy kept, so distant bulbs stay points. 0: not drawn (the light only lights the scene, e.g. when a mesh models the lamp). Directional lights ignore it (the sun disk is `SceneEnvironment::sunDiskAngle`). |

Falloff follows the glTF recommendation: inverse square with a smooth window to zero at
`range`. Before each frame the CPU drops point and spot lights whose bounds are outside
the camera frustum, and the cluster pass assigns the rest to a 16 × 9 × 24 grid of
view-space clusters (at most 128 lights per cluster).

### Physical units

Light is specified in photometric units, and a camera exposure maps it to the display:

| Quantity | Unit | Typical values |
|---|---|---|
| Directional light | lux | direct sun 100 000–120 000, overcast 1 000–10 000, full moon 0.1–0.3 |
| Point and spot lights | candela | candle 1, 60 W bulb 70, 100 W bulb 140, car headlight 10 000+ |
| Sky, ambient, emissive | cd/m² | clear sky 5 000–15 000 (bright haze up to 30 000), night sky 0.001–0.05, monitor 100–300 |

`SceneView::preExposure` multiplies every light, sky and ambient value on the CPU (and
emissive through `emissiveLuminance`) so the color target holds exposed values that fit
in FP16. Unlit materials are written as is: their base color is a display value. Use
`PostProcess` (section 23), which picks the pre-exposure from the camera
(`SceneView::ev100`) or from auto exposure.

### SceneView

Per-frame input to `addPasses`:

| Field | Meaning |
|---|---|
| `view`, `proj` | World-to-view and projection (`perspectiveReverseZ` or `orthographicReverseZ`, without off-center terms). |
| `zNear`, `zFar` | The near and far distances used to build `proj` (`zFar = 0`: infinite). The clusters and the shadow cascades are laid out from them. `Scene::view` fills them. |
| `frustumCulling` | GPU frustum culling on (default) or off. Shadow views are always culled. |
| `opaqueDepthPrepass` | `true`: opaque surfaces get a depth prepass (`scene: depth prepass`, vertex shader only) and are then shaded at depth `EQUAL`, so each pixel is lit once however many surfaces overlap in it (grass, forests, rooms behind walls). `false`: one pass; saves the vertex shader's second run where little overlaps. The image is the same either way. |
| `maskedDepthPrepass` | `true`: alpha-masked surfaces get a depth prepass (in the same pass, vertex shader and alpha test) and are then shaded at depth `EQUAL` without discard, so hidden layers (hair cards, foliage) are not lit. `false`: one pass with discard and depth writes. The image is the same either way. |
| `detailError` | 1: draw parts of large static meshes with fewer triangles where that moves nothing by more than this many pixels: see [Detail levels](#detail-levels). 0 = always all triangles. |
| `occlusionCulling` | `true`: leave out draws hidden behind others: see [Occlusion culling](#occlusion-culling). Needs a depth prepass. The image is the same either way. |
| `cullViewProj` | Cull the camera view against this matrix instead of `proj * view`, to look at culling from outside. Turns occlusion culling off. |
| `debugView` | `SceneDebugView::Lit`, `BaseColor`, `Normals`, `Metallic`, `Roughness`, `Occlusion`, `Emissive`, `UV`, `DrawId`, `MaterialId`, `LightCount` (lights per cluster as a heat map, log scale), `ShadowCascades` (tinted by sun cascade), `Clusters` (one color per cluster), `FogTransmittance` (the fraction of a surface's or the sky's light that gets through the fog; white = no fog), `Caustics` (the caustic light's visibility at each surface without its shadow maps, halved: grey = direct light, black = blocked, brighter = focused light, colors = dispersion), `Ambient` (the ambient light alone: image-based or hemispheric, diffuse plus reflections), `Subsurface` (the light that travelled under or through surfaces alone: subsurface materials' scattered light after diffusion, and diffuse transmission), `Sheen` (the sheen lobe alone, direct and ambient light; black where there is none), `Direction` (the anisotropy direction, which is also hair's strand direction, as a color: xyz × 0.5 + 0.5), `Reflections` (what screen-space reflections see, times their confidence, alone over the whole image; black where they do not apply or found nothing; transparent surfaces are drawn over it), `ReflectionProbes` (what a mirror at each surface would reflect of the [reflection probes](#reflection-probes) and the sky, without screen-space reflections; black without image-based ambient light), `Clearcoat` (the [clear coat](#clear-coat) lobe alone, direct and ambient light; black where there is none). `GlobalIllumination` is the light of the ray-traced probes alone. |
| `environment` | `SceneEnvironment`, below. |
| `shadows` | `ShadowSettings`, below. |
| `fog` | `VolumetricFogSettings`: see [Volumetric fog](#volumetric-fog). Off by default. |
| `clouds` | `CloudSettings`: see [Clouds](#clouds). Off by default. |
| `transparency` | `TransparencySettings`: see [Transparency](#transparency). |
| `subsurface` | `SubsurfaceSettings`: see [Subsurface scattering](#subsurface-scattering-and-diffuse-transmission). On by default. |
| `reflections` | `ReflectionSettings`: see [Screen-space reflections](#screen-space-reflections), and [Ray-traced reflections](#ray-traced-reflections) (off by default). On by default. |
| `probes` | `ReflectionProbeSettings`: see [Reflection probes](#reflection-probes). On by default. |
| `globalIllumination` | `GlobalIlluminationSettings`: see [Global illumination](#global-illumination). Off by default. |
| `caustics` | `CausticSettings`: see [Caustics](#caustics). On by default. |
| `wind` | `Wind{speed (m/s, 5), direction (degrees, 0), gustStrength (0.4), gustSize (m, 20), turbulence (0.5), detailDistance (m, 40)}`: the global wind, blowing toward `direction` (0 = +X, 90 = +Z; `vector()` is the unit direction in xz). `Ocean` follows it and [vegetation](#wind-on-vegetation) sways with it; shaders read it as `SceneGlobals.wind` (x, z of the direction, speed, gust strength). See [Ocean and wind](#25-ocean-and-wind). |
| `clearColor` | Clear the color target first (`std::nullopt` keeps its contents). The sky covers it unless `environment.sky` is `None`. |
| `clearDepth` | Clear depth to 0 first (default true). |
| `time` | Seconds, for shaders that animate: vegetation's sway and gusts, and custom surface shaders (`CustomSurface::time`, `SceneGlobals.time`). Not advanced by the engine: set it every frame (0 by default; `Scene::view` leaves it 0, and vegetation then holds still, bent by the wind). |
| `ev100` | Exposure value of the camera (14.97: sunny 16). `Scene::view` fills it from `Camera`. Read by `PostProcess` in manual exposure mode; `GpuScene` ignores it. |
| `lens` | `CameraLens{focalLength (m, 0.05), aperture (f-number, 16; 0 = pinhole), focusDistance (m, 10), sensorHeight (m, 0.024), shutterSpeed (s, 1/125)}`: depth of field and motion blur in `PostProcess`. `Scene::view` fills it from `Camera::lens()`; `GpuScene` ignores it. |
| `preExposure` | Factor applied to all radiance written to `color` (1 = absolute cd/m²). `PostProcess::prepare` sets it. |
| `jitter` | Sub-pixel projection offset in pixels, for TAA (`PostProcess::prepare` sets it). Applied to rasterization only: velocity and light clusters ignore it. |
| `resetHistory` | This frame is a cut (camera switch, teleport): the previous camera and instance transforms are taken to equal the current ones, so velocity is zero. `PostProcess` also drops its TAA history and snaps auto exposure. |

`SceneEnvironment`:

| Field | Default | Meaning |
|---|---|---|
| `sky` | `SkyMode::Procedural` | `None` (keep the clear color), `Procedural` (zenith, horizon and ground gradient) or `Texture` (equirectangular panorama). |
| `zenithColor`, `horizonColor`, `groundColor` | blue, pale blue, brown | Procedural sky colors (linear). |
| `skyIntensity` | 12000 | Sky luminance in cd/m²: scales the procedural colors or the texture. With image-based lighting it also sets the ambient light, so it changes how dark shadows are. |
| `skyTexture` | none | Panorama for `SkyMode::Texture`. Create it with `createTexture(image, srgb = false)` for `.hdr` files. Sampled at mip 0: +Y is up, the image's center column looks down -Z. |
| `moonLight`, `moonDiskAngle`, `moonEarthshine`, `moonTexture` | none, 0.0093, 0.01, built-in | See [The moon](#the-moon). |
| `sunLight` | none | A directional light: it gets the cascaded shadows and is drawn as a disk in the sky. Without one, no directional light casts shadows. |
| `sunDiskAngle` | 0.0093 | Angular radius of the sun disk, radians. 0 hides it. The disk's radiance is the sun's illuminance over its solid angle (thousands of times scene white; clamped to 30 000 pre-exposed, below the FP16 limit), so bloom and lens flare see a real highlight; a larger disk is dimmer per pixel. |
| `ambient` | `AmbientMode::Environment` | Where ambient light comes from. `Environment`: image-based lighting from the sky without its sun (see [Image-based lighting](#image-based-lighting)); falls back to `Hemisphere` when `sky` is `None`. `Hemisphere`: the colors below. |
| `environmentIntensity` | 1 | Multiplier of the image-based ambient light (1 = the sky's own radiance). |
| `ambientSkyColor`, `ambientGroundColor`, `ambientIntensity` | sky blue, brown, 15000 | Hemispherical ambient light in cd/m² (sky from above, ground from below), for `AmbientMode::Hemisphere` or no sky. |
| `emissiveLuminance` | 10000 | Luminance (cd/m²) of an emissive value of 1 (glTF emissive factor × texture × `KHR_materials_emissive_strength`). |

`ShadowSettings`:

| Field | Default | Meaning |
|---|---|---|
| `enabled` | true | All shadows on or off. |
| `distance` | 60 | Sun shadows end this far from the camera (view depth). |
| `cascadeCount` | 4 | 1 to 4 cascades. |
| `splitLambda` | 0.75 | Blend between uniform (0) and logarithmic (1) cascade splits. |
| `normalBias` | 1 | Receiver offset along the surface normal, in shadow-map texels. Raise it for acne, lower it for peter-panning. |
| `filterRadius` | 1 | PCF footprint (3 × 3 tent) in texels. |
| `cascadeFade` | 0.1 | Fraction of the last cascade over which sun shadows fade out. |
| `detailError` | 1 | How far, in texels of the map, shadows may be off to save triangles: see [Detail levels](#detail-levels). 0 = all triangles. |
| `minCasterTexels` | 2 | Casters whose bounding sphere is less than this many shadow-map texels across are left out of that map (each cascade, spot map and cube face judges by its own texel size; for spot and point lights at the caster's distance from the light). They would leave a speck at most, and the far cascades are full of them. `GpuSceneStats::shadowDraws` shows the saving. 0 = draw every caster; raise it in scenes full of small props. |
| `reuse` | true | Keep each shadow map until something it shows changes, instead of drawing all of them every frame. The image is the same. See below. |
| `splitMoving` | true | Where a map keeps being drawn from the same place, keep its still casters in a second map and draw only the moving ones over a copy of it. The image is the same. See below. |
| `sunStepDegrees` | 0.1 | With `reuse`: while a cascade stays in place, its shadows follow the sun (or the moon) in steps of this many degrees, one cascade a frame, so that a day and night cycle does not redraw them all the time. A step moves the shadow of something 10 m up by 2 cm. 0 = follow it exactly, every frame. |
| `cascadeMargin` | 0.2 | Sun cascades cover this fraction more than the camera needs, and stay where they are until it walks or turns out of that, instead of following it every frame. Their texels, and the softness of sun shadows, grow by as much. 0 = follow the camera, for the sharpest shadows. |
| `staggerCascades` | true | With `reuse`: the third and the fourth sun cascade follow what moves in them (vegetation, characters) every second and every fourth frame, never both in the same one. Far shadows lag by up to three frames. Changes of still casters show at once in every cascade. |
| `staggerPoints` | true | With `reuse`: the maps of all but the four nearest point lights follow vegetation in the wind every fourth frame, taking turns. Its shadows there lag by up to three frames. Everything else that moves shows at once. |

With `reuse`, a map (for a point light, each of the six faces) is drawn again only when:

- its light moved, turned, or changed its range or cone (color and intensity do not count);
- a caster in its view was added, removed, moved, hidden, posed (joints, morph weights) or
  got another shape-changing material value (alpha mode, cutoff, base color alpha or texture
  of masked materials, transmission, displacement, wind);
- it sees vegetation and the wind blows, or a caster whose displacement (or masked base color)
  comes from an imported texture (`importTexture`), which the application may write at any time;
- for sun cascades, the camera left what the cascade covers (`cascadeMargin`) or the sun
  turned by `sunStepDegrees`. Spot and point maps do not depend on the camera.

With `splitMoving`, a character pacing in a room does not have the room drawn again: from the
third frame in a row that a face is drawn from the same place, the still casters are kept apart
and only the moving ones are drawn. Nothing needs to be marked as static. An instance counts as
moving once its transform, pose or shape changed in three frames shortly after one another, and
as still again 120 frames after its last change; vegetation always counts as moving. Everything
may change at any time: a wall that is built, dug away or pushed has the views that show it
drawn anew in that same frame, once. The second maps take as much memory as the
first ones (16 MB per cascade, 4 MB per spot, 6 MB per point light at the default resolutions)
and are created when first needed.

So a still room costs no shadow drawing, a walk through it the walker and now and
then a cascade, and setting an
instance to the transform it already has costs nothing. To profit, leave static objects with
`castShadows` near lights alone, and turn `castShadows` off for small things that always move.
The light a lamp gives may flicker freely; its position should not. An automatic light range
(`LightDesc::range` = 0) follows the exposure, so the maps use it rounded up in steps of 19 %.
`GpuSceneStats::shadowViews`, `shadowViewsDrawn` (with all casters) and `shadowViewsSplit` (moving
casters only) show what was drawn; the rest was kept. In a field of grass in the wind nearly every
caster moves: there only `staggerCascades` saves anything, and shorter or sparser grass, or grass that
does not cast shadows, saves most.

To undo the cascades that stay in place and take turns, and get the sharper shadows back that
follow the camera and everything that moves in every frame:

```cpp
view.shadows.cascadeMargin = 0.f;      // follow the camera, no wider than needed
view.shadows.staggerCascades = false;  // all cascades every frame
```

Both take effect in the next frame, so they can be a setting of the game.

### Occlusion culling

On by default (`SceneView::occlusionCulling`; with `Scene`, set it on the view that
`Scene::view` returns). An object whose bounding sphere is hidden behind what the depth prepass
drew is not drawn: not its vertices, not its pixels. That is decided on the GPU, in the
same frame, so nothing appears late after a turn, a cut or an opened door, and there is
nothing to prepare or bake.

- **What hides:** opaque and alpha-masked surfaces of the depth prepass (`opaqueDepthPrepass`,
  `maskedDepthPrepass`). Glass and blended surfaces hide nothing, but are left out when hidden.
- **What is left out:** whole instances, and [clusters](#cluster-culling) of large static ones. Skinned, morphed
  and small meshes have no clusters: there, one mesh per thing gains most. Bounds are
  spheres: long thin objects count as larger than they are, and are drawn more often.
- **Bounds must be true.** Surface shaders of your own that move vertices need
  `Material::displacementBound`, as for the frustum. Objects that reach out of their bounds used to vanish at
  the screen's edges only; now they do behind walls, too.
- **Not affected:** shadow maps, reflection probes, global illumination and CPU work.
- **Cost:** a depth pyramid and a second test per draw. In an open field where nothing hides anything, turn it off
  and compare `Renderer`'s GPU timings.
- `stats()`: `occlusionLastFrame`, `occludedDraws` (in the frustum, hidden), `lateDraws`
  (came into sight in that frame). `totalVisibleDraws` counts what was drawn.

### Cluster culling

On by default (`SceneView::clusterCulling`). Static meshes of 512 triangles and more are split into clusters of
about 128 neighboring triangles, and each view draws only the clusters it sees. That alone leaves the image the same.

| View | Left out |
|---|---|
| The camera | Clusters outside the frustum, facing away, or hidden behind others (with [occlusion culling](#occlusion-culling)) |
| Sun, spot and point shadow maps | Clusters outside the map |
| Reflection probe captures | Clusters outside the view or facing away |

With [detail levels](#detail-levels) (also on by default) the clusters far away have fewer triangles, too.

It is made for meshes of many triangles: detailed walls, ruins, rocks, scanned objects. In the sandbox's `--ruins`
the camera, close to a wall, draws 0.04 instead of 1.1 million triangles. Shadow maps gain less: a map sees most of what
is near.

**Nothing has to be done for it.** `createMesh` and `uploadModel` return at once, and up to four background threads split the meshes:
about 4 seconds of one thread for a million triangles in a release build. Until then a mesh is drawn as a whole. To have the
clusters from the first frame on, set `GltfLoadOptions::clusters`, or split a mesh on a thread of your own:

```cpp
#include <iroha/assets/mesh_clusters.hpp>

// On any thread:
iroha::MeshClusters clusters = iroha::buildMeshClusters(vertices, indices);
// On the main thread:
auto wall = gpuScene->createMesh(vertices, indices, "wall", {}, {}, &clusters);
```

`createMesh` checks that the clusters belong to these vertices and indices, and makes new ones if you changed the mesh in between.
Empty clusters (`iroha::MeshClusters whole;`) say that a mesh shall always be drawn as a whole.

- **Without clusters:** meshes with a skin or morph targets, dynamic meshes, strands, grids (`createGridMesh`), the ocean, and
  instances with a blended or transmissive material. These are drawn as before.
- **Double-sided materials** keep their back faces, so `doubleSided = false` where nobody sees them saves up to half.
  Materials that move vertices (wind, displacement) keep them, too.
- **Bounds:** as for occlusion culling, a surface shader that moves vertices needs `Material::displacementBound`.
- **Memory:** the mesh's triangles are kept only in the clusters' order, and the detail levels take about as much again: 24 instead of 12 bytes
  per triangle of the mesh, and about 1 byte per triangle for the clusters. The vertices are shared. While the background thread works
  the mesh has its triangles as given; that room is free again when it is done. With global illumination on, the
  acceleration structure of such a mesh is then built a second time (`rayTrianglesPerFrame` bounds how many in a frame).
- **Replacing a mesh every frame?** Pass empty clusters, or the background thread never catches up.
- `stats()`: `clusteredMeshes`, `clustersPending`, `clusters` (of all instances), `clustersTested` and `clustersDrawn` (the camera's),
  `trianglesDrawn` (the camera's) and `shadowTriangles`: compare them with `clusterCulling` on and off.

### Detail levels

On by default, for all meshes that have [clusters](#cluster-culling). Groups of neighboring clusters are simplified together to
half their triangles, those again, and so on. Each view draws every part of a mesh at the coarsest level whose error it cannot
see. So one large wall is fine near the camera and coarse at its far end, and each shadow map takes no more triangles than it can show.

| Setting | Default | Meaning |
|---|---|---|
| `SceneView::detailError` | 1 | How far, in pixels, the image may be off. Counts the shape, the texture's place and turned normals. 0 = all triangles, always. |
| `ShadowSettings::detailError` | 1 | How far, in texels of the map, a shadow may be off: the shape alone. 0 = all triangles. |

In the sandbox's `--ruins` (3 million triangles), over 24 views: the camera draws 0.40 million triangles, 0.69 without detail levels,
1.98 without clusters; the shadow maps 1.6, 5.7 and 8.6 million.

- **Shadows stay sharp:** the resolution of the maps does not change, and an edge moves by less than a texel, which the filter covers.
  A sun cascade's level depends on its texel size alone, so nothing changes as the camera or the sun moves.
- **No gaps, no popping parts:** levels meet at the same vertices, and the borders of open meshes (tiles of a floor, a terrain) stay as they are. A
  part changes its level where the difference is below a pixel.
- **Your own LOD** can stay: each of its meshes gets detail levels. But one mesh with detail levels often does as well.
- **All triangles** are drawn of materials that move vertices (`displacementBound`, wind), as the pieces between them would bend differently, and are used for
  ray-traced global illumination.
- A **surface shader** that takes something else from vertices than position, normal, tangent and UV interpolates it over larger triangles.
- **Faster still:** in still pictures of the ruins, 2 looks the same as 1, in both settings. If fine relief looks smoother than it should in the distance, use 0.5.
- `buildMeshClusters(vertices, indices, false)` makes clusters without detail levels, about eight times as fast and with half the triangles in memory: for the one mesh that must
  always be exact, or that changes often.

### Image-based lighting

With `SceneEnvironment::ambient = AmbientMode::Environment` (the default) and a sky,
surfaces are lit by the sky instead of the hemispheric ambient colors:

1. **Capture.** The sky without its sun disk and glow (the sun is a light) is rendered
   into a cube map (`environmentResolution`² per face, `RGBA16F`) and box-filtered down
   to a full mip chain. A panorama is read at the level whose texels match the cube's.
2. **Diffuse.** The cube's spherical harmonics up to L2 (9 coefficients), convolved
   with the clamped cosine: the irradiance arriving at any normal.
3. **Reflections.** A second cube with one mip per roughness step (roughness =
   mip / last mip), each GGX-prefiltered from the capture by filtered importance
   sampling (`environmentSamples` per texel), read along the reflection vector at the
   surface's roughness, and a 128² table of the split-sum BRDF scale and bias (made once).
4. **Shading.** Diffuse = albedo × irradiance × (1 − specular albedo); specular =
   prefiltered radiance × (F0 × scale + bias). Material occlusion darkens the diffuse
   part, and the specular part by the same occlusion adjusted for view angle and roughness
   (Lagarde and de Rousiers 2014).

The maps hold the sky relative to `skyIntensity`; intensity, `environmentIntensity` and
pre-exposure scale them while shading. They are refiltered only when the sky changes:
mode, procedural colors or panorama. Changing intensity or the time-of-day preset is
free. `stats().environmentLighting` says whether last frame used image-based lighting,
and `stats().environmentUpdates` counts refilters. The `Ambient` debug view shows the
result.

Limitations: one environment for the whole scene, seen from infinitely far away. The
scene does not shadow or reflect itself in it: interiors and the undersides of objects
get sky light only darkened by material occlusion, and mirrors show the sky's ground
color, not the floor. Bright panorama suns ring slightly in the L2 irradiance: keep the
sun as a directional light and out of the panorama (or dim it there).

### Volumetric fog

Fog fills a grid of froxels (frustum voxels: `GpuSceneConfig::fogGrid`, 160 × 90 screen
tiles by 128 depth slices) from the camera to `range`. Each frame a compute pass finds
the medium at a jittered point of every froxel (the height fog plus every fog volume
there), lights it with the directional lights (the sun through its shadow cascades), the
point and spot lights of the froxel's light cluster (spot lights through their shadow
maps) and the ambient, and blends it with last frame's result reprojected to the same
world point. A second pass integrates the froxels along each view ray. The draw pass
then attenuates every opaque, masked and blended surface and the sky by the fog in
front of it and adds the light the fog scatters toward the camera. Beyond `range` the
height fog continues analytically, lit by the directional lights and the ambient without
shadows, up to `maxDistance`; this is what fogs the horizon.

**Hidden fog is skipped** (`skipHidden`). The fog passes run after the depth prepass, which
says how far each part of the screen can be seen. Per 8 × 8 froxel columns, everything more
than a few slices behind the farthest visible surface is neither lit nor integrated. It
needs `SceneView::opaqueDepthPrepass` or `maskedDepthPrepass` (both on by default; surfaces
that no prepass drew hide nothing). It saves most indoors and when looking at the ground,
and nothing where the sky or anything beyond `range` is visible. Fog that comes into view
starts without history, so with `temporalBlend` it settles over a few frames.

The fog is applied in the `Lit` and `FogTransmittance` debug views only. Changing the
fog's settings takes effect on the next frame; the temporal blend fades the change in
over a few frames.

`VolumetricFogSettings` (`SceneView::fog`, `Scene::settings.fog`):

| Field | Default | Meaning |
|---|---|---|
| `enabled` | false | Froxel passes and fog on or off. While off, the passes are skipped and nothing is allocated. |
| `density` | 0.01 | Extinction coefficient of the height fog, in 1/m, at and below `baseHeight`. Visibility is about `3 / density` meters: 0.0003 clear air, 0.003 haze, 0.03 mist, 0.3 thick fog. 0 leaves only the fog volumes. |
| `baseHeight` | 0 | World Y below which the height fog is uniform. |
| `heightFalloff` | 0.2 | Above `baseHeight` the density is `density · exp(-heightFalloff · (y - baseHeight))`: it halves every `0.69 / heightFalloff` meters. 0 = uniform fog everywhere. |
| `albedo` | 0.9 | Fraction of the extinguished light that is scattered (the rest is absorbed), per channel. |
| `anisotropy` | 0.6 | Henyey-Greenstein `g`, -1 to 1. Positive values scatter light forward, so the fog glows around lights the camera looks toward; 0 scatters it evenly. |
| `ambientScale` | 1 | Multiplier of the scene's ambient light in the fog: the mean over the sphere of the image-based environment (its SH constant term) or of the hemisphere. |
| `range` | 100 | View depth covered by the froxels, in meters (at most the camera's far plane). Slices are spaced quadratically: thin near the camera, thick far away. |
| `maxDistance` | 5000 | The analytic height fog beyond `range` ends here; the sky counts as this far away. |
| `temporalBlend` | 0.9 | Weight of the reprojected previous frame. Higher is smoother but trails behind moving lights and objects; 0 turns the temporal filter (and the jitter) off. |
| `shadows` | true | Shadow maps darken the fog: light shafts. |
| `localLights` | true | Point and spot lights light the fog. |
| `skipHidden` | true | Compute no fog behind the walls and the ground that the depth prepass drew (see below). The image is the same; turn it off if one of your own shaders reads the fog at depths behind the visible surface. |

`FogVolumeDesc`:

| Field | Default | Meaning |
|---|---|---|
| `shape` | `FogVolumeShape::Box` | `Box` (the cube [-1, 1]³ of `transform`) or `Ellipsoid` (its unit sphere). |
| `transform` | identity | Unit shape to world. Rotation and non-uniform scale are fine. |
| `density` | 0.5 | Extinction coefficient in 1/m, added to the height fog's. |
| `albedo` | 1 | Scattered fraction of the extinguished light, per channel (a colored cloud). |
| `emission` | 0 | Light the medium emits, in cd/m² per meter of thickness (glowing gas, fire smoke). |
| `edgeFade` | 0.25 | Fraction of the volume's half-size over which the density fades to zero at its boundary (smoothstep); 0 is a hard edge. |

Volumes outside the camera frustum or beyond `range` are skipped on the CPU;
`stats().visibleFogVolumes` counts the rest. Every froxel tests every remaining volume,
so keep the count in the tens. Limitations: fog is computed at froxel resolution, so a
thin object can leak a little light or shadow into the fog next to it; shadows in the
fog use one shadow-map sample per froxel; blended surfaces are fogged by the fog in
front of them, but do not change the fog behind them; point lights cast no shadows into
the fog (they cast none at all yet).

### Transparency

Two kinds of see-through materials are drawn after the opaque scene and the sky:

- **Blended** (`alphaMode = AlphaMode::Blend`): the base color's alpha is coverage, like
  tinted film, smoke or a hologram. With `orderIndependent` (the default) they are drawn
  with weighted blended order-independent transparency (McGuire and Bavoil 2013): every
  blended fragment adds its color, weighted by coverage and distance, into two
  off-screen targets, and a full-screen pass composites the weighted average over the
  scene. No sorting is needed and overlapping surfaces never pop; nearer layers count
  more, but the order of layers with similar coverage and distance is not resolved
  exactly. Without it they are alpha blended in the order the cull pass appended them.
- **Transmissive** (`transmissionFactor > 0`, alpha mode opaque or mask): glass, water,
  gems. They write depth like opaque surfaces and show the scene behind them through a
  copy of the color target taken after the opaque scene and the sky. The copy has a full
  mip chain; rough surfaces read blurrier levels (frosted glass). With a `thickness`,
  the view ray bends by `ior` on the way in and is followed through the volume to
  find what is seen, and the light is absorbed along the way (`attenuationColor` after
  `attenuationDistance`). Fresnel reflection and the specular highlights stay on top. A
  blended material with transmission also refracts the copy.

`Material` fields (from `KHR_materials_ior`, `_transmission` and `_volume` for glTF):

| Field | Default | Meaning |
|---|---|---|
| `ior` | 1.5 | Index of refraction: 1.33 water, 1.5 glass, 2.4 diamond. Bends the refracted ray and sets the reflectance at normal incidence, `((ior - 1) / (ior + 1))²`, of every dielectric (1.5 gives the usual 4 %). |
| `transmissionFactor`, `transmissionTexture` (R) | 0 | Fraction of the light that passes through instead of being diffused. The base color tints it. Metals do not transmit. |
| `thicknessFactor`, `thicknessTexture` (G) | 0 | Thickness of the volume under the surface in mesh units, times the instance's largest scale. 0 = thin-walled: no bending, no absorption. |
| `attenuationColor`, `attenuationDistance` | 1, 0 | Light that travels `attenuationDistance` (m) through the volume turns `attenuationColor`. 0 = no absorption. |
| `dispersion` | 0 | Chromatic dispersion (`KHR_materials_dispersion`) as 20 / Abbe number: about 0.33 crown glass, 1 flint glass, 0.6 diamond-like. Red, green and blue refract with iors spread by `(ior - 1) · dispersion / 20` around `ior`, in the refracted view and in caustics: rainbow fringes. Only volumes with a thickness disperse. |

`TransparencySettings` (`SceneView::transparency`, `Scene::settings.transparency`):

| Field | Default | Meaning |
|---|---|---|
| `orderIndependent` | true | Weighted blended OIT for blended materials; false = alpha blending in draw order (right only for surfaces that do not overlap). |
| `refraction` | true | Transmissive materials refract the scene behind them. False = no background copy: they are shaded as opaque dielectrics. |

Limitations: refraction is screen-space, so what is behind a transmissive surface but
off screen or hidden behind another opaque object comes from the edge of the screen or
that object instead; transmissive surfaces do not see each other or blended surfaces
through themselves (only the opaque scene and sky); the back faces of a thick object are
not traced (one refraction, at the front). Blended materials cast no shadows and do not
change the fog behind them; transmissive materials cast no shadow-map shadows, and change
the sun's light behind them only through [caustics](#caustics). The background copy and the two OIT
targets are transient images (an extra full-screen color image with mips, and an
`RGBA16F` plus an `R16F` image) created only in frames that draw such materials.

### Subsurface scattering and diffuse transmission

Light that enters a material, scatters inside and leaves elsewhere: skin, wax, marble,
jade, milk, leaves, paper. Two `Material` features cover it, apart or together.

- **Subsurface scattering** (`subsurface > 0`): the share of the diffuse light that
  enters the surface comes out spread around the point it entered, by the material's
  Burley normalized diffusion profile (Christensen and Burley 2015): softer shadow edges
  and lighting, red glow where skin turns away from the light. Opaque and masked
  materials write that share (already fogged) to an extra target instead of the color,
  with their draw index in another; the `scene: subsurface` pass then gathers, for each
  of their pixels, `SubsurfaceSettings::samples` points on a disk facing the camera
  (radii importance sampled from the profile of the largest scatter distance through its
  exact inverse CDF, golden-angle angles rotated per pixel and, with TAA, per frame),
  weighs them per channel by the profile at their 3D distance (the depth difference
  added) and adds the normalized sum to the color. Points that are not on subsurface
  surfaces drop out, so silhouettes do not darken; neighboring subsurface materials do
  bleed into each other. A profile that fits within a pixel at that distance is not
  spread. The base color is applied before the diffusion (pre-scatter): texture detail
  softens within the scatter distance.
- **Diffuse transmission** (`diffuseTransmission > 0`, `KHR_materials_diffuse_transmission`):
  a share of the diffuse lobe leaves the other side, as `diffuseTransmissionColor / π`
  (the base color does not tint it) for light arriving from behind, the diffuse
  reflection keeping the rest; the specular lobe is unchanged. Thin-walled materials
  (`thicknessFactor` 0: leaves, paper, lamp shades) let light through where their light's
  shadow map sees past them (the shadow is looked up with the normal offset toward the
  light). Thick ones (`thicknessFactor > 0`: ears, wax, jade) dim it by the distance the
  light travels inside, measured in the light's shadow map (sun cascades, spot maps and
  point cube maps alike: the depth of the first surface the light met, against the
  point's own) through the profile's falloff `0.25 e^(-s/d) + 0.75 e^(-s/3d)` per
  channel; lights without a shadow map, and the ambient light from behind, use the
  material's thickness instead. Transmissive materials ignore it (transmission
  overrides diffuse transmission, as in glTF).

`Material` fields:

| Field | Default | Meaning |
|---|---|---|
| `subsurface` | 0 | Share of the diffuse lobe (diffuse transmission included) that scatters under the surface. 0 = off, 1 = all. Opaque and masked materials only; transmissive, blended, unlit and ocean materials shade without it. |
| `subsurfaceRadius` | (0.008, 0.003, 0.0015) | Scatter distance `d` per channel, in mesh units times the instance's largest scale: the light spreads over a few `d`. Skin-like by default (red furthest). Also how far light gets through thick translucent objects. |
| `diffuseTransmission`, `diffuseTransmissionTexture` (A) | 0 | Share of the diffuse lobe that leaves the far side. |
| `diffuseTransmissionColor`, `diffuseTransmissionColorTexture` (sRGB RGB) | 1 | Color of the light that gets through. |

`SubsurfaceSettings` (`SceneView::subsurface`, `Scene::settings.subsurface`):

| Field | Default | Meaning |
|---|---|---|
| `enabled` | true | The subsurface pass. False = subsurface materials shade with plain, local diffuse light (diffuse transmission still works). |
| `samples` | 32 | Disk samples per pixel (4 to 128). Fewer are cheaper and noisier; TAA averages the rotating pattern, without it the pattern stays fixed. |

Cost and limits: on frames that draw subsurface materials (and in the `Lit` and
`Subsurface` debug views), the opaque and masked buckets and the sky draw into two more
targets (`RGBA16F` and `R32F`), and the subsurface pass reads `samples` points per
subsurface pixel; other frames are unchanged. Diffusion is screen-space: light from
surfaces hidden behind others or off screen does not scatter in, and only what is in
front is spread. Transmitting surfaces still cast full shadows on what is behind them.

### Screen-space reflections

Reflections of what is on screen, for opaque and masked surfaces. The ambient light's
specular term (image-based or hemispheric) normally reflects the environment; where a
ray from the surface finds something on screen, that replaces the environment, weighted
by how sure the ray is (its confidence); elsewhere (rays leaving the screen, passing
behind objects or reaching the sky) the environment stays, so the two blend without a
seam. Direct light's highlights are unchanged.

Per frame, at the `Lit` and `Reflections` debug views: the opaque and masked buckets
write each pixel's shading normal and the reflectance of its ambient specular term (with
its roughness) to two more targets; a closest-depth pyramid is built from `depth`; one
ray per pixel of the trace resolution (half by default) marches it hierarchically,
along the mirror direction leaned toward the normal for rough surfaces (as the
environment lookup is); a hit reads the scene color (the mipmapped copy that refraction
uses, made once for both) at the level that matches the width of a lobe of that
roughness over the distance travelled, so rougher surfaces reflect a blurrier image; the
result is blended with earlier frames (reprojected by velocity, clamped to its
neighborhood); and a full-resolution pass gathers it around each pixel (wider for rougher
surfaces, weighted by depth and normal) and adds `reflectance × (reflected − confidence ×
environment)` to `color`.

`ReflectionSettings` (`SceneView::reflections`, `Scene::settings.reflections`):

| Field | Default | Meaning |
|---|---|---|
| `enabled` | true | Screen-space reflections on. |
| `halfResolution` | true | Trace one pixel of each 2 × 2 (a different one each frame under TAA, which the history averages). False traces every pixel: sharper, four times the rays. |
| `steps` | 48 | March iterations per ray (8 to 256). Hierarchical steps cover long distances quickly; more find hits behind detailed geometry. |
| `maxRoughness` | 0.6 | Rougher surfaces keep the environment; reflections fade out over the last quarter below it. |
| `thickness` | 0.15 | How far (meters, plus 2 % of the distance) a surface is taken to extend behind its depth: a ray passing further behind it misses it. Larger values close gaps behind thin objects but can smear reflections. |
| `temporal` | true | Blend with earlier frames: steadier, a little slower to follow motion. |
| `feedback` | 0.85 | Weight of the earlier frames (0 to 0.98). |

Limits: only what is on screen and in front can be reflected (no backs of objects, nothing
behind the camera); reflections of reflections and of transparent surfaces drawn later
are missing (the color copy is taken before them). Anisotropic, hair, transmissive,
blended and ocean surfaces keep the environment. A pixel reflects along one lobe: on a
[clear-coated](#clear-coat) surface, the coat's (its normal and roughness) where it reflects
more than the base, else the base's. The reflected color carries the fog
between the camera and what is hit, not between the surface and what is hit. Needs a GPU
with 6 color attachments (desktop GPUs have 8); with fewer, reflections stay off (logged
once).

### Ray-traced reflections

Mirrors that show what is off screen, behind the camera and behind the things in front: on
the same surfaces as screen-space reflections, whose settings struct and debug view they
share. Off by default.

```cpp
if (gpu->rayTracingSupported()) {
    auto& r = scene.settings.reflections;
    r.rayTraced = true;
    r.bounces = 2;                 // a mirror seen in a mirror
}
```

A mirror is any opaque material with `metallicFactor` 1 and `roughnessFactor` 0. Polished
floors (dielectric, low roughness), chrome, satin metals and clear coats reflect the same way.
Global illumination need not be on; with it, what a mirror shows is lit by its probes, too.

**What a ray does.** Smooth surfaces (roughness up to 0.12) trace one ray per pixel at full
resolution: no noise and nothing averaged over frames, so what moves in a mirror stays sharp.
Rougher ones trace a random direction of their lobe, a quarter of the pixels per frame with
`halfResolution`, then a filter as wide as the lobe is there (narrow near a contact, wide for
what is far off) and the earlier frames even them out. Above `rayRoughness` the march through
the depth buffer takes over, blending over the last quarter below it. Where a ray ends:

- *On something the camera sees face-on as well*, with `reuseScreen`: its color comes from the
  screen, without the camera's fog.
- *On anything else*: the hit is shaded with its textures (at the mip that suits the ray's
  width), normal map, metallic, sheen, clear coat and diffuse transmission, all directional
  lights and the `GlobalIlluminationSettings::maxLights` brightest lamps, ambient light and
  probe grids. Shadows come from the shadow maps where they reach and from rays elsewhere.
- *On another mirror* (roughness below 0.3), with `bounces` left: it goes on from there.
  The last one shows the environment.
- *Nowhere*: the sky, sharp in smooth surfaces unless there are clouds, which come from the
  environment map.

Height fog lies on the way of the ray, too.

| Field | Default | Meaning |
|---|---|---|
| `rayTraced` | false | On. Without ray queries on the GPU it has no effect, and the screen is traced as before. |
| `rayRoughness` | 0.4 | Rougher surfaces use the screen alone. Lower is cheaper: rough floors fill the screen and reflect little. |
| `bounces` | 2 | Mirrors deep (1 to 8). Costs only where mirrors face each other. |
| `shadowRays` | 4 | Lamps per hit that get a shadow ray if they have no shadow map (0 to 15): those with at least 5 % of the lamps' light there. |
| `rayDistance` | 1000 | Rays end here and see the sky (meters). |
| `reuseScreen` | true | Take the color of what is on screen from there. Cheaper, and shows custom surface shaders. Off: every hit is shaded anew. |
| `vegetation` | true | Reflect what sways in the wind, in its rest pose. Off: only where it is on screen, and dense grass costs the rays nothing. |

**Who is seen.** Two switches per instance (and per `MeshRenderer`, and in Lua):
`setVisibleToCamera(instance, false)` hides it from the camera but not from mirrors, and it
still casts shadows: the body of a first-person player.
`setVisibleInReflections(instance, false)` leaves it out of ray-traced reflections: the arms
and tools drawn for that player's view.

**Cost.** The acceleration structures are those of global illumination, built once for both.
On top come `scene: reflection rays`, `scene: reflection filter` and `scene: reflection temporal`.
The rays cost by the pixels that reflect and by the lights at the hits. To spend less: lower
`rayRoughness` first, then `vegetation`, `bounces` and `shadowRays`. While something is posed or
moves, the structures follow every frame.

Limitations: see-through, transmissive and ocean surfaces neither show nor are seen in
these reflections; hair of strands and particles are not seen in them. Displaced surfaces are
seen without their displacement, except where the screen shows them; custom surface shaders likewise show
the material's own colors. Rays meet the full mesh, not its detail levels. Meshes whose
structure is not built yet (`rayTrianglesPerFrame`) are missing. `stats().rayTracedReflections`
tells whether the last frame traced rays.

### Reflection probes

Local reflection probes stand in for the sky where the sky is the wrong answer: inside
rooms, courtyards, tunnels, under bridges. Each one is a cube map of the scene captured
at a point and filtered like the sky's (a GGX-prefiltered cube, one mip per roughness
step, plus L2 spherical harmonics for the diffuse light). Inside its volume it replaces
the sky's reflections and diffuse ambient light; screen-space reflections, where they
find something on screen, replace it in turn.

```cpp
iroha::ReflectionProbeDesc room;
room.transform = glm::translate(glm::mat4(1.f), {0.f, 1.5f, 0.f})
               * glm::scale(glm::mat4(1.f), {3.f, 1.5f, 3.f}); // a 6 x 3 x 6 m room (cube [-1, 1]^3)
room.blendDistance = 0.25f;   // fade out over 25 cm beyond the walls
room.priority = 1;            // over the larger probe outside
auto probe = gpu->addReflectionProbe(room);   // captured in a coming frame
// ... after moving furniture or changing the lights:
gpu->captureReflectionProbe(*probe);
```

`ReflectionProbeDesc`:

| Field | Default | Meaning |
|---|---|---|
| `shape` | `Box` | `Box` (the cube [-1, 1]³ of `transform`) or `Ellipsoid` (its unit sphere). |
| `transform` | identity | Unit shape to world: position, rotation and half-size (scale) of the volume. |
| `captureOffset` | 0 | Where the cube is captured from, relative to the volume's center (meters, world axes). Keep it inside the volume, away from surfaces. |
| `blendDistance` | 0.5 | The weight is 1 inside the volume and falls to 0 over this distance outside it (meters; 0 = hard edge). Fit the volume to a room's walls, floor and ceiling: they are then fully inside, and the blend spills a little past them. |
| `intensity` | 1 | Scales the probe's light. |
| `captureDistance` | 100 | Far plane of the capture (meters; the sky shows beyond it), the radius its sun shadow covers, and the radius in which lights are gathered for it. |
| `priority` | 0 | Higher priorities blend first; at equal priority, smaller volumes first. |
| `parallax` | true | Parallax-correct reflections against the volume (below). Off: read the cube along the reflected direction, as if the surroundings were infinitely far. |

**Blending.** Each frame the ready probes whose volumes (grown by `blendDistance`) are in
the camera's frustum are sorted by priority, then volume, and the first
`maxReflectionProbes` go to the shaders. At a surface the first probe takes its weight,
the next ones a share of what is left, and the sky the rest, for reflections and diffuse
light alike. A small high-priority probe inside a large one (a room inside a courtyard)
therefore wins where both cover a point.

**Parallax correction.** The volume is also the stand-in for the surroundings: a
reflected ray is followed from the surface to where it leaves the volume (box slabs or
the sphere, in the volume's local space), and the cube is read toward that point from the
capture point. When the volume matches the walls, reflections of the walls line up with
them wherever the camera stands. Objects inside the room (not on its walls) are drawn at
the wall behind them, as seen from the capture point, so their reflections shift as the
camera moves.

**Captures.** A probe is captured when added, when its transform, capture offset or
capture distance changes, on `captureReflectionProbe(s)`, and (with
`recaptureOnSkyChange`) when the sky's environment maps are refiltered. Up to
`capturesPerFrame` (at most 4) are captured per frame, oldest request first. A capture:

1. renders the sun's shadow for it (one orthographic cascade around the capture point,
   `reflectionProbeShadowResolution`²);
2. draws the opaque and masked buckets into six cube faces (`reflectionProbeResolution`²,
   `RGBA16F`, culled per face), shaded by the mesh shader (the application's surface
   shader too) with the sun and its shadow, the point and spot lights reaching the capture
   sphere (the nearest 128, with the shadow maps the camera's frame has), emissive light
   and the sky's image-based ambient light, but no probes (one bounce), no fog, caustics,
   subsurface diffusion or screen-space reflections;
3. fills the background with the sky (without the sun disk), and filters the cube into
   the probe's prefiltered cube and SH as the sky's maps are (`environmentSamples` per
   texel).

Blended and transmissive surfaces are not captured, and neither are the light sources'
visible disks. A probe stores its light at its capture frame's pre-exposure and is
rescaled as exposure changes. A probe is used from the frame of its first capture.

`ReflectionProbeSettings` (`SceneView::probes`, `Scene::settings.probes`):

| Field | Default | Meaning |
|---|---|---|
| `enabled` | true | Use and capture probes. Off: the sky lights everything, as before probes. |
| `capturesPerFrame` | 1 | Captures per frame (0 to 4). 0 pauses captures; probes already captured keep lighting. |
| `recaptureOnSkyChange` | true | Capture every probe again when the sky's environment maps are refiltered (colors, mode or panorama). Light changes do not recapture: call `captureReflectionProbes()`. |

Probes apply when the ambient light is image-based (`AmbientMode::Environment` with a
sky); with hemispheric ambient they are ignored (and not counted visible). The ocean keeps
the sky. Stats: `reflectionProbes`, `readyReflectionProbes` (captured at least once),
`visibleReflectionProbes` (blended last frame), `probeCapturesLastFrame` and
`probeCaptures` (since creation). The `ReflectionProbes` debug view shows what a mirror
at each surface would see of them.

Limitations: a capture is a single point of view, so what is near the capture point and
not on the volume's walls reflects from the wrong place (above); probes do not see each
other (one bounce); objects that move after a capture keep their old place in it until
it is captured again; light leaks through thin walls where a volume's blend spills past
them (keep `blendDistance` short there).

### Global illumination

`GlobalIlluminationSettings` (`SceneView::globalIllumination`,
`Scene::settings.globalIllumination`): light bounced between surfaces, the sky's light where
geometry lets it in, and the light of emissive surfaces, all of it following moving
objects, lights and sky with no baking. Off by default.

```cpp
if (gpu->globalIlluminationSupported()) {      // the GPU has ray queries
    auto& gi = scene.settings.globalIllumination;
    gi.enabled = true;
    gi.spacing = 0.75f;                        // finest probes 75 cm apart
}
```

Nested grids of probes surround the camera. Every frame some of them trace rays through
the scene; each hit is lit by the directional lights and one point or spot light (picked by
its brightness there), with shadow rays, and by the probes' own light of the last update, so
light bounces once more with every update. A probe keeps the light arriving from every
direction and the distance to the surfaces around it, which keeps the light of one room out of the next.

Where the grids reach, they replace the ambient light of the sky and the reflection
probes on diffuse surfaces and in the fog. Reflections keep their sources (screen space,
reflection probes, sky), but the sky's are dimmed where the probes see geometry instead of
sky. Beyond the coarsest grid the light is as without global illumination.

| Field | Default | Meaning |
|---|---|---|
| `enabled` | false | Turning it off frees its memory. |
| `intensity` | 1 | Scales the light the probes give to surfaces and fog. |
| `spacing` | 1 | Meters between probes of the finest grid; each further grid doubles it. Rooms need two or three probes across. Changing it starts over. |
| `cascades` | 4 | Grids (1 to 6). With the default counts and spacing they reach 10, 20, 40 and 80 m to each side, half that up and down. |
| `cascadesPerFrame` | 2 | Grids updated per frame: the finest always, the others in turn (1: all in turn). The cost of the rays is proportional to it. |
| `raysPerProbe` | 64 | Rays per update (32 to 512, steps of 32), plus 32 that place the probe while it is new and every eighth update after. More finds small bright things better. |
| `hysteresis` | 0.97 | Weight of the earlier light. Lower follows changes faster and flickers more. Lasting changes are followed faster anyway, and probes whose light is noisy take up to four times as long. |
| `rayDistance` | 500 | Rays end here and see the sky (meters). |
| `normalBias`, `viewBias` | 0.2, 0.15 | How far off the surface, along its normal and toward the camera, light is looked up (in probe spacings). More hides self-shadowing blotches, less leaks less. |
| `specularOcclusion` | true | Dim the sky's reflections where geometry hides it. |
| `halfResolution` | true | Look the probes up once per 2 × 2 pixels and share that between everything shaded there (see Cost below). Off: several full lookups per pixel, as before it existed. |
| `vegetation` | false | Materials that sway in the wind block and bounce light too, in their rest pose. Dense grass slows the rays down. |
| `maxLights` | 64 | Point and spot lights the hits can pick from, in view or not: the brightest and nearest first. |
| `showProbes` | false | Draw the probes as spheres lit by what they hold (red: inside geometry, unused). |

`GpuSceneConfig::giProbes` (20, 10, 20) sets the probes of each grid (x, height, z), and
`rayTrianglesPerFrame` (2 million) how many triangles get acceleration structures per
frame: while a large scene loads, the meshes not built yet block and bounce no light.

It needs `VK_KHR_ray_query` and `VK_KHR_acceleration_structure`, used when the GPU has them unless
`RendererConfig::device.rayTracing` is false (`GpuInfo::rayQuery` tells), and image-based
ambient light. Without them the settings have no effect and the sky and the reflection
probes light the scene as before. Stats: `globalIllumination` (ran last frame),
`giProbesUpdated` (at most), `giProbesLit` (in fact), `giRays` (traced, without shadow rays), `giRaysPerProbe`, `giLights`, `rayGeometries`, `rayInstances`,
`rayPending`, `rayBytes`. `SceneDebugView::GlobalIllumination` shows the probes' light alone.
Reflection probes are captured again once the grids have settled (48 updates).

**Small bright things.** A candle flame a few centimeters across is hit by a handful of the
frame's rays, now here and now there, and would make single probes flash. So one ray never
brings a probe more than twice the light it already has, and most of the light
of a small, very bright emissive surface is left out. Give flames and bulbs a point light of their
own (as they need anyway to light what is near them); large emissive surfaces need none.

**Cost.** The rays are the smaller part of it. In this order:

- *Lookups*: every lit point reads 8 probes (16 where two grids blend) and tests whether each
  sees it. With `halfResolution`, `scene: gi screen` does that once per 2 × 2 pixels of the
  depth prepass and keeps the light from every direction, so that `scene: draw` and
  `scene: reflections` take the light on both sides of a leaf, its reflections and its clear
  coat from one read of 10 texels. It needs `SceneView::opaqueDepthPrepass` or
  `maskedDepthPrepass` (both on by default). See-through surfaces, and the few thin things that no
  texel hit, take full lookups. The two look the same but for the shapes of the light in
  corners, and blades of grass, which lose dark blotches near the ground. To undo it:
  `scene.settings.globalIllumination.halfResolution = false;`.
- *Full lookups* (`halfResolution` off, no prepass, and see-through surfaces) cost 24 texture reads
  or more per pixel. On an RTX 4060 at 1080p they took 4 to 5 ms of `scene: draw` and
  `scene: reflections`, and 12 ms in a field of grass without the depth prepass.
  `specularOcclusion` off saves a third of them. The fog reads on a grid of half its resolution.
- *Rays*: `cascadesPerFrame` x `raysPerProbe`, about 1 ms there with the defaults. Probes in the
  open air and out of view take every fourth turn, and those with steady light every other one;
  `giRays` tells how many are left.
- *Acceleration structures*: every posed (skinned or morphed) instance is refitted, and the list of
  all instances rebuilt on the CPU and the GPU, on each frame that poses anything.

[Architecture](architecture.md#ray-traced-global-illumination-m33) has numbers.

Limitations: blended and transmissive surfaces, the ocean and strands receive the light but
do not block or bounce any, and neither does displacement mapping (the undisplaced mesh does). An
application's surface shader does not run at the hits: they use the material's own base color and
emission. Walls thinner than about a quarter of the spacing let some light through at their
edges. Shadows and details smaller than the spacing are missed. It takes a second or so to settle after a sudden
change, and longer in the coarse grids.

### Sheen (cloth)

Fabric fibers catch light at grazing angles: velvet glows at its silhouette and darkens
facing the eye, satin shows a soft sheen along its folds. `Material::sheenColor > 0`
(`KHR_materials_sheen`) puts a sheen layer over the base material:

- **The lobe** is Charlie's (Estevez and Kulla 2017): distribution
  `(2 + 1/α) sin(θh)^(1/α) / 2π`, `α = sheenRoughness²`, with their shadowing term in the
  curve fit of the Khronos glTF sample viewer, times `sheenColor`, without Fresnel. Low
  roughness gives a thin rim at grazing angles, high roughness a broad glow.
- **Energy:** the base material (diffuse, specular and diffuse transmission) keeps
  `min(1 − max(sheenColor) E(N·V), 1 − max(sheenColor) E(N·L))` of its light, `E` being the
  sheen's directional albedo (the extension's albedo scaling), so a white sheen over a white
  base reflects no more than comes in. `E` is a 32 × 32 `R16F` table by (N·V, sheen
  roughness), precomputed by `tools/assets/make_sheen_lut.py` into
  `engine/src/render/sheen_lut.inc` and uploaded when the `GpuScene` is created.
- **Lights and environment:** every light adds the lobe. The image-based environment adds
  its prefiltered reflections at the sheen's roughness (as Filament does) times
  `sheenColor · E(N·V)`; the hemispheric ambient light does the same with its sky and
  ground colors. Ambient occlusion dims it like the diffuse light.

`Material` fields:

| Field | Default | Meaning |
|---|---|---|
| `sheenColor`, `sheenColorTexture` (sRGB RGB) | 0 | Color of the sheen. Black = no sheen (the base shades as before, at no cost). |
| `sheenRoughness`, `sheenRoughnessTexture` (A) | 0 | Perceptual roughness of the sheen, clamped to 0.07..1 (the lobe gets too narrow to shade below that). |

Sheen works on every material but unlit and ocean ones, blended and transmissive
included, and on subsurface materials (the base's scattered light is dimmed first).
Velvet: a dark base color with a bright `sheenColor` and `sheenRoughness` around 0.8.
Satin: `sheenRoughness` around 0.3 over a smoother base.

### Clear coat

A clear, thin dielectric layer over the whole material: car paint (a sharp coat over rough
metallic flakes), lacquered wood, varnish, polished stone, a wet surface. `Material::clearcoat
> 0` (`KHR_materials_clearcoat`) adds it:

- **The lobe** is GGX with the coat's own roughness and normal, a dielectric of ior 1.5
  (F0 = 0.04, `kClearcoatF0`), times `clearcoat`: a second highlight and a second reflection
  of the environment over the base's.
- **Energy:** everything under the coat (diffuse, specular, sheen, diffuse transmission,
  the refracted background of transmissive materials, subsurface light and emission) keeps
  `1 − clearcoat · F(N_coat · V)` of its light, the extension's layering, so a coat reflects
  more and lets less through at grazing angles.
- **Normal:** `clearcoatNormalTexture` in the mesh's tangent frame; without it the coat
  follows the geometry, not the base's normal map, so a smooth varnish over a bumpy material
  has sharp reflections over a bumpy base. The coat catches light from its own normal, even
  where the base's faces away.
- **Lights and environment:** every light adds the lobe; the image-based environment (and
  reflection probes) adds the prefiltered radiance at the coat's roughness along its normal,
  times its split-sum albedo, with its own specular occlusion; the hemispheric ambient light
  does the same with its sky and ground colors. Screen-space reflections follow the coat
  where it reflects more than the base (see [Screen-space reflections](#screen-space-reflections)).

`Material` fields:

| Field | Default | Meaning |
|---|---|---|
| `clearcoat`, `clearcoatTexture` (R) | 0 | Weight of the coat, 0..1. 0 = no coat (the material shades as before). |
| `clearcoatRoughness`, `clearcoatRoughnessTexture` (G) | 0 | Perceptual roughness of the coat, clamped to 0.045..1 like the base's. |
| `clearcoatNormalTexture`, `clearcoatNormalScale` | none, 1 | Tangent-space normal map of the coat (orange peel, brush strokes in varnish); the scale multiplies its x and y. |

The coat works on every material but unlit, hair and ocean ones, blended and transmissive
included. The `Clearcoat` debug view shows its lobe alone. A surface shader can set the
coat's fields in `customSurface` (`clearcoat`, `clearcoatRoughness`, `clearcoatNormal`).

### Wind on vegetation

Grass, shrubs and trees sway with the global wind (`SceneView::wind`) when their material
sets `windBend` or `windFlutter`. The offset is computed in the vertex shaders of every
pass that places the mesh (camera, shadow maps, caustics, reflection probe captures), so
shadows sway too, and motion vectors include it (from last frame's wind and time), so TAA
and motion blur follow it.

```cpp
iroha::Material grass{.name = "grass", .baseColorFactor = {0.16f, 0.36f, 0.06f, 1.f}, .doubleSided = true,
                      .windBend = 0.35f, .windFlutter = 0.01f, .windFrequency = 1.6f, .windHeight = 0.5f,
                      .windGroup = 7};    // each blade: 7 consecutive vertices
view.time = float(time().elapsed);   // sway needs time (Scene::view leaves it 0)
view.wind = {.speed = 8.f, .direction = 30.f, .gustStrength = 0.5f, .turbulence = 0.6f};
```

- **Bend.** The mesh bends over its root, the object's origin, with +Y up: a vertex at
  `windHeight` above it leans downwind by `windBend` × `windHeight` at 10 m/s. The push
  grows with the square of the speed (like drag), up to 3 times that; lower vertices lean
  less (by the square of their relative height) and higher ones more (up to 1.25 times
  `windHeight`). Vertices move on an arc around a point under them, so leaning tops sink
  instead of stretching.
- **Stems.** `windGroup` splits a mesh into stems of that many consecutive vertices (a
  blade of grass, a leaf card), each swaying on its own: its own phase, a pace of 0.8 to
  1.25 × `windFrequency` and a stiffness of 0.8 to 1.2. With 0 (the default) the whole
  mesh is one stem, its phase taken from the instance's position, so neighbouring plants
  are out of step but pieces of one plant (trunk and canopy) stay together.
- **Sway.** The lean oscillates around its mean at the stem's pace, with the top lagging
  behind the base, so a stem curves as it swings back instead of tilting like a board. A
  second, faster mode with a node about two thirds up whips the tip, and the stem also
  sways a little across the wind (more with `turbulence`).
- **Gusts.** The push varies by `gustStrength` (0 = steady, 1 = from calm to about twice
  the mean) in fronts `gustSize` meters apart that drift downwind at the wind's speed, so
  waves run across a field of grass. They behave like a fluid by `turbulence`: the fronts
  are laid out in coordinates warped by a noise field that drifts more slowly than the
  air, so they bend, curl and break and keep changing shape; their strength is patchy;
  how turbulent the air is varies from area to area (a large, slow field); and the wind's
  direction wanders with the eddies (up to about 30° at full turbulence). At 0 the fronts
  are only a little uneven.
- **Detail near the camera.** Within `Wind::detailDistance` (40 m) of the camera,
  vegetation gets the stems' second mode, the sway across the wind, flutter and a finer
  octave of gusts; they fade out over the last quarter of the distance and are skipped
  beyond it, which saves most of the per-vertex sway work on distant vegetation (the gust
  fronts and the main sway stay). 0 = full detail everywhere. The distance is measured
  from the camera even in reflection probe captures (`SceneGlobals.windEye`).
- **Flutter.** Leaves and blade tips move along their normal by `windFlutter` (mesh units
  at 10 m/s, linear in the speed, times the gusts) at 8 × the stem's pace, out of step
  between stems (or, without stems, along the mesh).
- **One plant, several materials.** Parts of a plant (trunk and canopy) that share
  `windBend`, `windFrequency`, `windHeight`, `windGroup` = 0 and the instance transform
  bend together; only the leaves need `windFlutter`.
- **Culling** widens the mesh's bounds by the largest offset the wind can produce.

`Material` fields:

| Field | Default | Meaning |
|---|---|---|
| `windBend` | 0 | Lean of the top (fraction of `windHeight`) at 10 m/s. 0 = no bend. Grass 0.2 to 0.5, shrubs 0.1, trees 0.03 to 0.08. |
| `windFlutter` | 0 | Flutter amplitude (mesh units) at 10 m/s. 0 = none. Leaves 0.01 to 0.05. |
| `windFrequency` | 1 | Sway frequency, Hz: about 0.3 for trees, 1 for shrubs, 2 for grass. Flutter runs 8 times faster. |
| `windHeight` | 0 | Height above the root (mesh units) at which the lean is `windBend`; 0 = the top of the mesh's bounds. Set it per plant type for a mesh of many plants (a field of grass: the blade height), so every blade bends by its own height. |
| `windGroup` | 0 | Vertices per stem: runs of this many consecutive vertices (by index in the mesh's vertex buffer) sway independently. 0 = one stem (whole plants; keep 0 on the parts of one plant). Gusts still move neighbouring stems together. |
| `windWhole` | false | The whole instance feels the wind at its root. Otherwise every vertex feels it at its own place, as a field of grass in one mesh must; across a trunk the gusts then differ a little, and it visibly grows thicker and thinner in a strong wind. Set it on single trees and shrubs, alike on all the parts of one plant. Not read from glTF extras. |

glTF has no wind extension: the loader reads these from the material's extras,
`"iroha_wind": {"bend": .., "flutter": .., "frequency": .., "height": .., "group": ..}` (each optional),
as Blender writes custom properties. Materials without them do not sway, at the cost of
one material read per vertex.

Cost: a swaying vertex evaluates the gust field (five 2D gradient noises, six within the
detail distance) and a few sines, in every pass that draws it, twice in the camera pass
(this frame and last, for motion vectors). Stems need no vertex data: the vertex shaders
pass `SV_VertexID` (the index within the mesh) to `displacedWorldPosition`.

Limits: normals are not bent (lighting follows the rest pose, which reads well for leaning
of a few tens of degrees); stems are runs of consecutive vertices, so a mesh whose blades
are not stored that way (or are welded together) needs `windGroup` = 0; branches of one
plant do not bend on their own; the gust field is analytic (noise carried by the wind, not
a fluid simulation), the same for every plant at a point, so vegetation does not shelter
what is downwind of it.

### Anisotropy and hair

**Anisotropy** (`KHR_materials_anisotropy`): brushed metal, satin weaves and vinyl stretch
their highlights along a direction on the surface. The direction is the tangent turned
counterclockwise by `anisotropyRotation` (radians), then by the texture's direction (RG,
-1..1 in tangent space; B multiplies `anisotropyStrength`). Along it the GGX roughness rises
from `roughness²` to 1 with strength² (anisotropic GGX with its height-correlated
visibility); across it, it stays. Environment reflections use a normal bent across the
direction (as the glTF sample viewer does), which stretches them the same way. Meshes need
tangents (the loader generates them when a file has none).

**Hair** (`Material::hair`): a fiber model replaces the metallic-roughness BRDF:
Marschner's three lobes in Karis's approximation (2016), along the strand (the anisotropy
direction: the tangent unless rotated):

- **R**, reflection off the cuticle: a white highlight, shifted toward the root by
  `2 × hairShift`, scaled by `hairSpecular`.
- **TRT**, in, reflected inside and out: a broader highlight tinted by the base color
  (twice, through the fiber), shifted toward the tip by `4 × hairShift`.
- **TT**, through the fiber: light from behind glowing through the strands.
- **Multiple scattering** between strands: a Kajiya-Kay-like diffuse term, `hairScatter`
  × the square root of the base color.

The base color is the fiber's (what it lets through), `roughnessFactor` the lobes'
longitudinal width. Lights apply from every side (no N·L); ambient light is the model lit
from the strand's view-facing normal with widened lobes. Metallic, transmission, diffuse
transmission, sheen, subsurface and `anisotropyStrength` are ignored.

| Field | Default | Meaning |
|---|---|---|
| `anisotropyStrength` | 0 | 0 = isotropic. |
| `anisotropyRotation` | 0 | Radians from the tangent. For hair cards whose strands run along v: π/2. |
| `anisotropyTexture` | none | Linear. RG: direction (0.5 = 0), B: strength. |
| `hair` | false | The hair model. |
| `hairShift` | 0.035 | Cuticle tilt (radians): how far the highlights shift along the strand. |
| `hairScatter` | 0.5 | Light scattered between strands (0..1): more for light hair. |
| `hairSpecular` | 1 | Scale of the primary highlight. |

**Strands.** `GpuScene::createStrandMesh(StrandMeshDesc)` makes a mesh of strands, each a
polyline from root to tip, drawn as ribbons that turn toward the viewer:

| `StrandMeshDesc` field | Default | Meaning |
|---|---|---|
| `points` | | Every strand's points, root first, strand after strand. |
| `pointCounts` | | Points per strand (at least 2), summing to `points.size()`. |
| `rootWidth`, `tipWidth` | 0.002, 0.0005 | Ribbon width at the root and the tip (mesh units, scaled with the instance), tapering by distance along the strand. |
| `name` | | Debug name. |

Each point becomes two vertices: the strand's centerline (`position`), its direction
(`tangent.xyz`), the ribbon's side (`tangent.w`, ±1) and `uv` = (side 0 or 1, distance along
the strand 0..1). The vertex shaders spread the two edges along tangent × (direction to the
viewer): toward the camera in the camera's passes (at least a pixel wide, so distant hair
does not break up), toward the light in shadow maps (at least a texel wide). Strands are
ordinary meshes otherwise: instance them, give them any material (hair for strand
shading), skin or morph them. Their bounds are widened by half the larger width. Use TAA:
strands a pixel wide alias without it. Strand meshes are not refractive or blended
correctly (no sorting), and do not cast caustics.

Hair cards (alpha-masked quads with a strand texture, the usual game hair) need no strand
mesh: give them a hair material whose anisotropy direction follows the strands.

### Caustics

Transmissive surfaces focus the sun's light (caustic light-space mapping with photon
splatting, after Wyman and Davis 2006). Each frame:

1. **Region.** The caustic light is `environment.sunLight` if it is a directional
   light, else the first directional light that casts shadows. An orthographic box
   along its direction is fitted around the transmissive instances within `distance`
   of the camera (and widened by a tenth of `depthRange` for light bent outward),
   clipped to the camera frustum out to `distance`. It reaches from just above them to
   `depthRange` below them. The square is sized in steps of 0.5 m and its center is
   snapped to its texel grid, so the photons stay still while the camera moves.
2. **The light's view.** A cull view renders, at `causticResolution`², the depth of
   the opaque and masked surfaces, then the transmissive front faces (normal-mapped
   shading normal, thickness, transmitted color = base color × transmission ×
   (1 - metallic), draw id) and, for single-sided transmissive volumes, their back faces
   (normal and depth).
3. **Photons.** One photon per texel that shows a transmissive front face: it loses
   the Fresnel reflection and refracts by `ior`. A thick volume with a back face below
   (a glass ball, a prism) is crossed in one step (the back face depth under the entry
   point, scaled by the refracted ray's slant) and refracted out through the back
   face's normal, or reflected on total internal reflection; absorption follows
   `attenuationColor` / `attenuationDistance`. A thick surface without a back face (a
   water surface: a single-sided plane with a thickness) keeps the photon in the medium
   to where it lands, absorbing on the way. A thin surface passes it straight on,
   tinted. The photon is then marched through the opaque depth map (32 steps and a
   bisection) and splatted, bilinearly with fixed-point atomics, into the caustic map
   where it lands. With `dispersion`, red, green and blue are traced as three photons
   with their own iors.
4. **Volume.** With `volumetric` on and the fog enabled, every fourth photon or so
   (`volumeStride`) is also splatted into each depth layer of the caustic volume it
   crosses, weighted to the same irradiance scale.
5. **Resolve.** The sums become the caustic map (a 5 × 5 filter that stays on one
   surface) and the volume (a 3 × 3 filter per layer), as irradiance relative to the
   light's unobstructed irradiance, per channel.

When shading, the caustic light's visibility at a point behind a transmissive surface
(from the light) is the caustic map instead of its shadow map: its shadow, its focused
spots and its rainbow fringes. Points the light reaches directly keep the shadow map
and add any caustic light that lands on them. In the fog, froxels behind a transmissive
surface take the caustic volume: under water, shafts of light where the waves focus it.
The caustic map fades into the plain shadowed light over the outer 5 % of its square.

`CausticSettings` (`SceneView::caustics`, `Scene::settings.caustics`):

| Field | Default | Meaning |
|---|---|---|
| `enabled` | true | Caustic passes on or off. Nothing runs (and nothing is allocated) in frames without a caustic light or a transmissive instance in range. |
| `distance` | 40 | Transmissive instances up to this far from the camera (m) cast caustics. A smaller value packs the map's texels more tightly around the nearby ones. |
| `depthRange` | 15 | How far past the transmissive surfaces (m, along the light) photons are followed and the volume reaches: the deepest water, the longest throw. |
| `intensity` | 1 | Multiplier of the caustic light (1 = physical). |
| `volumetric` | true | The caustic volume lights the volumetric fog behind transmissive surfaces. Needs `VolumetricFogSettings::enabled`. |

`stats().causticExtent` is the side of last frame's caustic square in meters (0 = no
caustics); its texel size is `causticExtent / causticResolution`. The `Caustics` debug
view shows the result.

To make water: a single-sided surface facing up with `transmissionFactor` 1, `ior` 1.33,
a `thicknessFactor` about the water's depth, a light `attenuationColor` and a ripple
normal map (move the instance or its normal map's UVs to animate the caustics); add a
fog volume under it for shafts.

Limitations: one light (the sun) and one bounce: photons leave the transmissive surface
nearest the light and land on the first opaque surface; transmissive surfaces do not
receive caustics from each other, and caustic light is not reflected. Photons leave only
the frontmost transmissive layer, cross a closed volume in one step (the back-face
estimate is approximate for strongly bent rays), and land on what the light's depth map
sees, so a surface hidden from the light under another opaque one gets none. Rough
transmissive surfaces focus as if smooth. The region is a single square: a large view
with spread-out glass gets coarse texels (lower `distance`). Blended materials cast no
caustics.

### Clouds

Layers of volumetric clouds that the camera can fly through, and thin sheets of high clouds, lit by the sun and
drifting with the global wind. They hide the sun, and what is behind them, by as much as they let through.

```cpp
scene.settings.clouds = iroha::CloudSettings::sky(iroha::CloudSky::Scattered); // a whole sky
scene.settings.clouds.layers[0].coverage = 0.6f;                               // changed

// Or put together:
iroha::CloudSettings& c = scene.settings.clouds;
c.enabled = true;
c.layers = {iroha::CloudLayer::of(iroha::CloudType::Stratocumulus)};
c.sheets = {iroha::CloudSheet::of(iroha::CloudSheetType::Cirrus)};

// The weather turns, t from 0 to 1 over some minutes:
scene.settings.clouds = iroha::CloudSettings::mix(fair, storm, t);
```

Set `SceneView::time` every frame, or the clouds stand still.

**Whole skies** (`CloudSettings::sky`): `Clear`, `Fair`, `Scattered`, `Broken`, `Overcast`, `Rain`, `Storm`, `Mackerel`,
`Veiled`. They return settings with `enabled` on, to change as you like.

**Layers** (`CloudLayer::of(type)`, up to `kMaxLayers` = 4, which may overlap): `FairCumulus`, `Cumulus`, `ToweringCumulus`,
`Cumulonimbus`, `Stratocumulus`, `Stratus`, `Nimbostratus`, `Altocumulus`, `Altostratus`. A type is only a set of values:

| Field of `CloudLayer` | Default (cumulus) | Meaning |
|---|---|---|
| `base`, `thickness` | 1200, 1800 | Height of the undersides, and from there to the tallest tops (m, world Y). A `Stratus` with its base at the ground is hill fog. |
| `coverage` | 0.4 | Share of the sky that is cloud, about, seen from right below; toward the horizon tall clouds close the gaps. |
| `variation` | 0.4 | How much that differs from region to region, each some ten clouds wide. |
| `size` | 2500 | Width of a typical cloud with its gap (m). Changing it moves the whole pattern. |
| `density` | 0.05 | Extinction in the core (1/m): 0.01 a thin mist, 0.1 as thick as clouds get. |
| `relief` | 0.8 | 0 = level tops, 1 = domes and towers. |
| `bottomFade`, `topFade` | 0.08, 0.45 | Shares of the height over which the base thickens and the top thins out: small = flat. |
| `softness` | 0.4 | How gradually clouds end to the sides. |
| `billows`, `detail`, `wisps` | 0.7, 0.5, 0.2 | How deep the large and the small bulges cut, and whether the small ones are round (0) or torn (1). |
| `anvil` | 0 | How far the tops spread sideways (thunderstorms). |
| `rain` | 0 | Darker, denser clouds. |
| `stretch`, `streakDirection` | 1, 0 | Clouds in rows: length over width, and which way (degrees, as `Wind::direction`). |
| `windScale` | 1.5 | Speed, times the global wind's. |
| `lean` | 300 | Meters that the tops are ahead of the bases, at 5 m/s of wind. |
| `followsMap` | true | `CloudSettings::map` applies to it. |

**Sheets** (`CloudSheet::of(type)`, up to 3): `Cirrus`, `Cirrocumulus`, `Cirrostratus`. A curved surface without thickness, so
nearly free: `height`, `coverage`, `thickness` (optical), `size`, `stretch`, `streakDirection`, `windScale`.

**Your own weather map** (`CloudSettings::map`): a texture over a region of the world (`center`, `size` in meters), for a storm
over one valley or clear sky over the town. Red is the coverage (in place of the layer's), green the height (times the
layer's), blue rain (added). It fades into the layers' own values at the edges. Create it with `srgb = false`.

`CloudSettings`, the rest:

| Field | Default | Meaning |
|---|---|---|
| `albedo` | 1 | Color of the clouds themselves: ash, dust, another planet. |
| `sunScale`, `ambientScale` | 1, 1 | Multipliers of the sunlight, and of the light of the sky and the ground, in the clouds. |
| `anisotropy` | 0.8 | How strongly light goes on forward: the silver lining around the sun. |
| `hazeDistance` | 45000 | Meters at which a cloud has taken on about two thirds of the color of the sky behind it. 0 = no haze. |
| `maxDistance` | 120000 | Nothing is drawn beyond (m). |
| `planetRadius`, `groundLevel` | 6371000, 0 | Clouds sink below the horizon with distance; the ground at that height hides what is below it. |
| `evolution`, `timeScale` | 1, 1 | How fast clouds change shape; and the speed of that and the drift together (30 = a time-lapse). |
| `offset` | 0, 0 | Shifts the pattern (m): another sky from the same settings, the same one every time. |

**Quality.** `setQuality(CloudQuality::Low, Medium, High or Cinematic)` sets these, which can also be set one by one:

| Field | Medium | Meaning |
|---|---|---|
| `resolutionDivisor` | 2 | The clouds' image is this much smaller than the screen: 1, 2 or 4. |
| `interleaved` | true | Compute one pixel in four of that image per frame, the others from the last frames. |
| `steps`, `stepGrowth` | 96, 0.015 | Most samples along a ray, and their distance over that from the camera. |
| `lightSteps` | 6 | Samples toward the sun from each of them. |
| `response` | 0.25 | Weight of a new sample over what is there: less is smoother, more follows quick changes of light sooner. |

`Cinematic` is for pictures and films: full resolution, very fine steps. Clouds that fill the screen cost the most, above
all when flying in and out of them; a clear sky costs next to nothing. The pass `scene: clouds` in the
[GPU timings](#gpu-timings) says how much. `stats().cloudLayers` and `cloudSize` say what was drawn.

**With the rest of the scene.** Clouds go over the opaque scene and the sky, up to each pixel's surface, so mountains stand
in them and an airplane's wing stays in front. Transmissive and blended surfaces (water, glass) put the clouds in front of
themselves, as they do with the fog. A custom shader that is drawn after `AfterOpaque` can do the same:

```hlsl
import iroha.clouds;
float4 fog = withClouds(g, fogAtPoint(g, worldPos, pixel, viewDepth), worldPos, viewDepth); // color * fog.a + fog.rgb
```

Sun shafts, bloom, lens flare and spikes follow the clouds. The light is that of `SceneEnvironment::sunLight` (or the first
directional light), so a moon that takes its place at night lights them, too. The clouds are drawn in the `Lit` debug view only.

From up there one sees far: the ocean's grid ends 6 km from the camera by default (`OceanDesc::meshExtent`; 60 000 fits
cameras at some kilometers), and so do terrains and the like.

**Light on the rest of the scene.** Clouds dim the sun and the moon on everything these shine on: the ground, water, fog (shafts
of light between clouds), spray, and what ray-traced global illumination brings indoors. They are part of the ambient light and of
reflections, so it gets dark in a storm and the sea mirrors them.

| Field of `CloudSettings` | Default | Meaning |
|---|---|---|
| `shadows`, `shadowStrength` | true, 1 | The shadows of the clouds. |
| `shadowDistance` | 8000 | Half the side (m) of the area around the camera with shadows at full resolution. Eight times as far they are coarse; beyond, the ground gets the average. |
| `shadowResolution` | 512 | Texels along that side (128 to 2048): one is 31 m by default, about as soft as the shadow of a real cloud. |
| `lightEnvironment` | true | The clouds are in the ambient light and in reflections (`AmbientMode::Environment`). |

It costs little: shadows change slowly, so a texel is computed every 16 frames (sooner if the clouds or the sun move fast), and of
the clouds all around, one side of a small cube a frame. When a turn is complete, every sixth frame, the environment maps
are filtered anew (`scene: environment` in the GPU timings), as they are when the sky changes its colors.
`stats().cloudSunlight` is the share of the light that reaches the ground, on average. Reflection probes get the average, too, and are
captured again when it has changed by 0.15 (`recaptureOnSkyChange`).

In a shader, multiply directional light number `i` by `cloudShadow(g, i, worldPos)` (`import iroha.cloud_shadows;`).
`customSunLight` already does.

**Asking where the clouds are**, on the CPU: the same clouds that are drawn, as of the last frame.

| `GpuScene` | |
|---|---|
| `cloudDensity(point)` | Extinction there (1/m), 0 = in the clear. One sees about 3 / density meters far: for the sound of the wind in a cloud, ice on a wing, a sensor. |
| `cloudSunlight(point)` | Share of the sunlight (at night: the moonlight) that gets there, 0..1: solar panels, plants, temperature. |
| `cloudTransmittance(from, to)` | Share of the light that gets through from one point to the other: can the tower see the airplane? |
| `cloudsKnown()` | False in the first frames with clouds (until then, and without clouds, the others answer as for a clear sky). |

They cost some microseconds each, or some tens for long ways through clouds: fine for a few objects a frame, not for thousands. Scripts
have them as `iroha.world.cloudDensity` and so on.

Limits: point and spot lights do not light clouds, and lightning is up to the application.

### The moon

A second directional light, given as `SceneEnvironment::moonLight`:

```cpp
scene.settings.environment.sunLight = scene.registry().get<iroha::Light>(sun).handle;
scene.settings.environment.moonLight = scene.registry().get<iroha::Light>(moon).handle; // 0.25 lux: a full moon
```

Keep both lights where they are in the sky, all the time, and their intensity as it is at the ground; GpuScene does the rest:

- It draws the moon as a disk whose lit side faces the sun (`moonDiskAngle`, `moonEarthshine`; `moonTexture` for a face of your own).
- One of them lights the scene at a time, the brighter one that is above the horizon, and has the sun's shadow cascades
  if it casts shadows. Around the moment they change places, when both are equally bright, that light is faded out, so shadows
  do not jump from one direction to the other. Both should cast shadows, or neither.
- Clouds get light from both, and from a sun that has just set below the horizon if its intensity is not 0 yet.

Without a `moonLight` nothing of this happens, and a single light can still play both parts.

### Sun shafts

Crepuscular rays: haze in front of the sun scatters its light toward the camera, and
whatever stands between the haze and the sun shades it, leaving darker streaks. Each
pixel's screen ray toward the sun is checked for open sky, at half resolution, and the
lit share of it sets how much of the haze's in-scattered sunlight the pixel gets:
`sun light × intensity × HG(angle to the sun, anisotropy) × lit share`. The light comes
from the sun itself (its illuminance, pre-exposed), so the shafts are strong by day,
faint by moonlight, and need no tuning per preset. They fade out as the sun sets (from
3.4° of elevation to 1° below the horizon) and as it leaves the screen (the sky beyond
the edge is unknown), and are skipped with the sun behind the camera, an orthographic
camera, no sun, or a debug view.

`SunShaftSettings` (`SceneView::sunShafts`, `Scene::settings.sunShafts`):

| Field | Default | Meaning |
|---|---|---|
| `enabled` | true | Sun shafts on or off. |
| `intensity` | 0.05 | Optical depth of the haze in front of the sun: the fraction of the sun's light a ray in full sunlight sends toward the camera, before the phase function. 0.02 is clear air, 0.1 a hazy afternoon. |
| `anisotropy` | 0.8 | Henyey-Greenstein g of the haze: closer to 1 gathers the glow and the shafts more tightly around the sun. |
| `length` | 0.9 | Fraction of the on-screen distance to the sun each pixel's ray covers. Shorter rays make shorter, crisper shafts that react only to nearby occluders. |
| `samples` | 16 | Samples per ray in each of the two blur passes; the second refines between the first's samples, so the ray is resolved in `samples²` steps. Fewer is faster and noisier (TAA smooths the jitter). |

`stats().sunShafts` is true when the shafts were drawn last frame.

The occluders are what the depth buffer holds: blended surfaces (which write no depth)
do not cast shafts, transmissive ones do. With the volumetric fog on, the fog adds its
own, physical but coarse (froxel-sized) shafts in the lit air; the two add up.

### Passes added to the graph

| Pass | Queue work |
|---|---|
| `scene: environment` | Compute, when the sky changed (and on first use): capture the sky into the cube map, downsample its mips, prefilter the reflection mips, project the SH irradiance, and (once) compute the BRDF table. The pass records its own barriers on these persistent maps and leaves them readable by every later fragment and compute shader. |
| `scene: reset counts` | Transfer: zero the bucket counters of every view. |
| `scene: skinning` | Compute, when skinned or morphed instances changed pose or weights this frame or last frame: one dispatch per instance (64 threads per group, one thread per vertex) blends its morph targets, applies its joints, and writes the posed vertices and last frame's positions into its own ranges of the vertex buffer. The pass orders its writes against earlier frames' readers and makes them visible to every later stage itself (the ranges live outside the graph). |
| `scene: cull` | Compute: one thread per draw record and view (the camera, then each sun cascade, then each spot shadow, then the six faces of each point shadow); frustum test; append a `VkDrawIndexedIndirectCommand` to the view's bucket. Shadow views skip blended and transmissive materials and instances that do not cast shadows; the caustic view (last, when caustics run) skips blended materials and opaque instances that do not cast shadows, and keeps the transmissive ones; then, per probe captured this frame, six face views (opaque and masked only) and its sun shadow view. Skipped when there are no instances. |
| `scene: cull clusters` | Compute, with `clusterCulling` and meshes that have clusters: one group per up to 64 clusters of a draw that `scene: cull` found visible (indirect dispatch); tests each and appends one command per run of visible neighbors. |
| `scene: light clusters` | Compute: one thread per cluster; builds its view-space box and lists the point and spot lights whose bounding spheres touch it. |
| `scene: sun shadow cascade` / `scene: spot shadow` / `scene: point shadow` | Graphics, one pass per shadow map that has to be drawn (maps whose content is unchanged are kept: `ShadowSettings::reuse`): depth-only indirect-count draws of the opaque and masked buckets of that view (masked materials alpha-test). Cascades use depth clamping so casters behind the near plane still cast. A point shadow renders its cube map's six layers in one layered pass, each face's draws from its own view. |
| `scene: probe sun shadow` | Graphics, one per probe captured this frame, with a sun: depth of the opaque and masked buckets from the sun, an orthographic box around the capture sphere. |
| `scene: probe capture` | Graphics, one per probe captured this frame: the opaque and masked buckets of its six face views into a cleared `RGBA16F` cube and `D32` depth cube (layered, each face's draws from its own view), lit by the capture's own globals (one light cluster, its sun shadow). |
| `scene: probe filter` | Compute, after each capture: copy the capture, with the sky where nothing was drawn, into a mipmapped source cube, downsample it, GGX-prefilter it into the probe's cube and project its SH, with its own barriers (the probe's images live outside the graph). |
| `scene: caustic depth` | Graphics, with caustics: depth of the opaque and masked buckets from the caustic light (no bias, depth clamped). |
| `scene: caustic depth copy` | Transfer: copy that depth into the front-face and back-face depth maps. |
| `scene: caustic emitters` | Graphics: the transmission buckets' front faces (all faces when double-sided) over the opaque depth into three targets: normal and thickness, transmitted color, draw id. |
| `scene: caustic back faces` | Graphics: the single-sided transmission bucket's back faces: outward normal and depth. |
| `scene: caustic clear` | Transfer: zero the photon sums. |
| `scene: caustic photons` | Compute: one thread per texel of the light's view (8 × 8 groups) traces its photon(s) and adds them to the map's (and the volume's) sums with atomics. |
| `scene: caustic resolve` | Compute: sums to the caustic map (`RGBA16F`), and to the caustic volume (3D `RGBA16F`) when it is used. |
| `scene: fog scatter` | Compute, with fog on: one thread per froxel (8 × 8 × 1 groups) reads the media, the lights of its cluster, the shadow maps, the caustic volume and last frame's froxels (reprojected), and writes this frame's (rgb in-scattered light per meter, a extinction). |
| `scene: fog integrate` | Compute, with fog on: one thread per froxel column accumulates in-scattered light and transmittance from the camera outward. |
| `scene: depth prepass` | Graphics into `depth` only, on frames with opaque draws and `SceneView::opaqueDepthPrepass` or alpha-masked draws and `maskedDepthPrepass` (both default): the opaque buckets with `vsMesh` and no fragment shader, then the masked ones with `vsMesh` and `psMaskedDepth` (the alpha test), depth writes on. Clears `depth` in place of `scene: draw` when it runs. |
| `scene: occlusion pyramid` | Compute, with `occlusionCulling`, after the prepass: the farthest depth of each 4 × 4 pixels, then of each 2 × 2 of the level above, into a buffer. |
| `scene: cull hidden` | Compute, one thread per draw: tests the draws that `scene: cull` found hidden in the last frame's pyramid, and all blended and transmissive ones, against this frame's; appends the visible ones to a view of their own. |
| `scene: cull hidden clusters` | Compute, like `scene: cull clusters`: the clusters of those draws, and those hidden in the last frame's pyramid, against this frame's. |
| `scene: depth prepass (late)` | Graphics into `depth`: the opaque and masked draws that test found visible after all. |
| `scene: draw` | Graphics into `color` + `velocity` + `depth`, sampling the shadow maps, the caustic map and the integrated fog: one `vkCmdDrawIndexedIndirectCount` per bucket in the order opaque, opaque double-sided, masked, masked double-sided, then the sky (a fullscreen triangle at the far plane). After the depth prepass, they are shaded at depth `EQUAL` with writes off and no discard (only the visible layer is lit); without it, with depth writes, the masked ones with discard. On frames with subsurface materials, also into a cleared `RGBA16F` target (their scattering light) and an `R32F` target (their draw index + 1), which the sky leaves untouched. With screen-space reflections, two more after those: an `A2B10G10R10` target (the shading normal) and an `RGBA16F` one (the reflectance of the ambient specular term, fogged, and the roughness; 0 where reflections do not apply), which the sky leaves untouched too. |
| `scene: subsurface` | Graphics, full-screen triangle over `color`, additive, on those frames: spreads the scattering light of each subsurface pixel by its material's profile (sampling both targets and `depth`). |
| app passes (`PassHookPoint::AfterOpaque`) | Whatever the application's hooks add (see [Custom shaders](#27-custom-shaders-surface-shaders-and-pass-hooks)), on `color` in place, with `depth` and `velocity`. Reflections, the refraction background and transparency see their result. |
| `scene: refraction background` | Transfer, with `refraction` on and transmissive draws (or blended ones with transmission) present, or with screen-space reflections: blit `color` into a transient image of the same format with a full mip chain, then blit the chain down. With both, once more after `scene: reflections`, so that mirrors behind glass and water show what they reflect. |
| `scene: depth pyramid` | Compute, with screen-space reflections, one pass per level: the largest (closest, reverse-Z) depth of each 2 × 2 of the level above (`depth` for the first), into transient `R32F` images, down to 1 × 1 or 11 levels. |
| `scene: reflection trace` | Compute, at the trace resolution: one ray per pixel through the pyramid; premultiplied reflected radiance and confidence into a transient `RGBA16F` image. |
| `scene: reflection rays`, `scene: reflection filter` | Compute, in place of the trace with `rayTraced` (at full resolution): one ray per smooth pixel, and per traced pixel of rougher surfaces, and what it meets; then the gathering over the lobe's width. |
| `scene: reflection temporal` | Compute, with `temporal`: blends the trace with last frame's result (reprojected by `velocity`, clamped to the 3 × 3 neighborhood) into a persistent `RGBA16F` image (two, alternating between frames). |
| `scene: reflections` | Graphics, full-screen triangle over `color`, additive (opaque in the `Reflections` debug view): gathers the result around each reflecting pixel and swaps it for the environment's share of the ambient specular term. |
| `scene: refraction depth` | Compute, when surfaces refract the background (or transmissive draws exist and ocean waves are set): copy `depth` (the opaque scene) into a transient `R32F` image. Refracting surfaces use it to leave out what stands in front of them, the ocean also for its water depth under each pixel. |
| `scene: transmission` | Graphics into `color` + `velocity` + `depth` (depth written), when transmissive draws exist: the transmission buckets, single- and double-sided, sampling the background copy (and the refraction depth). |
| `scene: oit accumulate` | Graphics, with `orderIndependent` on and blended draws present: the blend buckets into two transient targets, `RGBA16F` (weighted premultiplied colors added in rgb, revealage = product of (1 - alpha) in a) and `R16F` (weights added), testing `depth` without writing it. Both targets use one blend state. |
| `scene: oit composite` | Graphics, full-screen triangle over `color`: weighted average color with coverage 1 - revealage, straight alpha blending. |
| `scene: blend` | Graphics, with `orderIndependent` off: the blend buckets alpha blended into `color`, in draw order. |
| `scene: light sources` | Graphics, additive over `color`, testing `depth` without writing it, when point or spot lights in view have a `sourceRadius`: one camera-facing disk per light (6 vertices, instanced), at the light's radiance (pre-exposed, clamped to 30 000), with fog transmittance. |
| `scene: cloud noise` | Compute and transfer, in the first frame with clouds: their tiling noise textures and mips. |
| `scene: cloud shadows` | Compute, before anything is shaded: the light that gets through the clouds, its average, and copies for the CPU. |
| `scene: clouds around` | Compute, with `lightEnvironment`: a side of the cube map of the clouds for the ambient light. |
| `scene: clouds` | Compute, with clouds on, after the opaque scene and subsurface scattering: marches a ray per traced pixel. |
| `scene: clouds resolve` | Compute: gathers this frame's pixels and the last ones into the clouds' image. |
| `scene: clouds composite` | Graphics, full-screen triangle over `color` and `velocity`: the clouds in front of each pixel, with haze and fog. |
| `scene: sun shaft mask` | Compute, half resolution, with sun shafts on and the sun in front of the camera: the sky coverage of each 2 × 2 block of depth (reverse-Z 0 = sky), R16F. |
| `scene: sun shaft blur`, `scene: sun shaft blur (fine)` | Compute, half resolution: the average coverage along the ray toward the sun, jittered per pixel and frame; the second pass steps between the first's samples. |
| `scene: sun shafts` | Graphics, full-screen triangle over `color`, additive: the haze's in-scattered sunlight times the lit share. |
| `scene: stats readback` | Transfer: copy the counters to a host buffer for `stats()`. |

`stats()` also reports `lights`, `visibleLights` (directional plus in-view point and spot
lights), `shadowMaps` (cascades, spot maps and point cube maps in use), `pointShadowMaps`, `shadowViews` (one per map, six per cube), `shadowViewsDrawn` (with all their casters) and `shadowViewsSplit` (only the moving ones; the others were kept: `ShadowSettings::reuse`, `splitMoving`), `shadowDraws`, `fogVolumes`, `visibleFogVolumes`, `causticExtent`,
`environmentLighting`, `environmentUpdates`, `cloudLayers`, `cloudSize`, `cloudSunlight`, `sunShafts`, `lightSources` (point and spot
lights in view drawn as emitters), `skinnedInstances` (instances of skinned or morphed
meshes), `skinnedLastFrame` (instances the last frame's skinning pass posed) and
`skinnedVertices` (the vertices it posed), `morphTargetsLastFrame` and `morphBytes` (morph
targets it blended, and the memory of all of them), `subsurfaceDraws` (draw records with subsurface
materials), `subsurfaceLastFrame` (the last frame ran the subsurface pass), `opaquePrepassLastFrame` and `maskedPrepassLastFrame` (the last frame ran the depth prepass for opaque and for masked draws), `occlusionLastFrame`, `occludedDraws` and `lateDraws` ([Occlusion culling](#occlusion-culling)), `hairDraws`
(draw records with hair materials), `strandDraws` (draw records of strand meshes),
`reflectionsLastFrame` (the last frame traced screen-space reflections), `reflectionSize`
(their trace resolution), `reflectionLevels` (the depth pyramid's levels, the depth
buffer included), and the reflection probe counts (see [Reflection probes](#reflection-probes)).

The velocity target holds, per pixel, the UV-space motion since the last frame (current
UV minus previous UV, without jitter). Opaque and masked draws and the sky write it
(cleared to 0), and so do transmissive draws; blended draws do not. The previous transforms come from the last frame's
camera and from each instance's last `setTransform`, so call `setTransform` once per
frame for moving instances. Skinned and morphed instances also carry last frame's posed
positions, so joint and morph motion show in the velocity too.

Shadow maps are persistent `D32_SFLOAT` images, the fog froxels persistent 3D
`RGBA16F` images (two for the lit froxels, alternating between frames, and one
integrated), and the caustic images and photon buffers, the environment maps and the
reflection history (two `RGBA16F` images at the trace resolution) persistent too; all are created
the first time they are needed and kept for later frames.

Passes added after `addPasses` that read `color` or `depth` are synchronized by the
graph as usual.

Threading: call `GpuScene` from the main thread. The blocking uploads (`createMesh`,
`createTexture`, `uploadModel`) wait for the GPU, so do them at load time or between
levels, not every frame.

## 22. Scene (ECS): entities, transforms, lights, cameras

`iroha/scene/scene.hpp`, `iroha/scene/components.hpp`. `Scene` is an
[EnTT](https://github.com/skypjack/entt) registry with a transform hierarchy, kept in
sync with a `GpuScene`: meshes become GPU instances, lights become GPU lights, fog
volumes become GPU fog volumes, reflection probes become GPU reflection probes, and the
active camera gives the `SceneView`.

```cpp
class Game : public iroha::Application {
    std::unique_ptr<iroha::GpuScene> gpu_;
    std::unique_ptr<iroha::Scene> scene_;
    iroha::Entity sun_, player_;

    bool onInit() override {
        gpu_ = std::move(*iroha::GpuScene::create(*renderer()));
        scene_ = std::make_unique<iroha::Scene>(*gpu_);

        auto level = gpu_->uploadModel(*iroha::assets::loadGltf("level.glb"));
        scene_->instantiate(*level);                 // entities for nodes, lights, cameras

        sun_ = scene_->createLight("sun", {.type = iroha::LightType::Directional,
                                           .intensity = 110000.f, .castShadows = true}); // lux
        scene_->lookAt(sun_, {-0.4f, -1.f, -0.3f});  // aim -Z (from the origin)

        scene_->settings.fog.enabled = true;         // a light morning mist
        scene_->settings.fog.density = 0.02f;
        scene_->createFogVolume("smoke", {.shape = iroha::FogVolumeShape::Ellipsoid, .density = 2.f},
                                {.position = {4.f, 1.f, 0.f}, .scale = {3.f, 2.f, 3.f}}); // 3 x 2 x 3 m

        player_ = scene_->createEntity("player");
        iroha::Entity cam = scene_->createCamera("eyes", {.fovY = glm::radians(75.f)},
                                                 {.position = {0.f, 1.7f, 0.f}}, player_);
        scene_->setActiveCamera(cam);
        return true;
    }

    void onUpdate(iroha::f64 dt) override {
        scene_->setPosition(player_, scene_->transform(player_).position + velocity_ * float(dt));
    }

    void onRender(iroha::FrameContext& f) override {
        scene_->update();                            // push changes to the GPU scene
        scene_->settings.environment.sunLight = scene_->registry().get<iroha::Light>(sun_).handle;
        iroha::SceneView view = scene_->view(float(f.extent.x) / float(f.extent.y));
        post_->prepare(f, view, {f.extent.x, f.extent.y}); // exposure from the camera
        gpu_->addPasses(f, view, hdr, depth, velocity); // targets as in sections 21 and 23
        post_->addPasses(f, view, hdr, depth, velocity, ldr);
    }

    void onShutdown() override {
        scene_.reset();                              // before the GpuScene
        gpu_.reset();
    }
};
```

### Components

`Entity` is `entt::entity`; `kNullEntity` is the null entity. `Scene::createEntity` adds
the first four components below to every entity.

| Component | Fields | Notes |
|---|---|---|
| `Name` | `value` | Shown by editors; `Scene::find(name)` looks it up. |
| `Transform` | `position`, `rotation` (quaternion), `scale` | Local, relative to the parent. `matrix()` (T·R·S), `forward()` (-Z), `right()`, `up()`; `Transform::fromMatrix(m)` decomposes a matrix; `Transform::fromEuler({pitch, yaw, roll})` and `toEuler(q)` convert Euler angles (radians, yaw then pitch then roll). |
| `Hierarchy` | `parent`, `children` | Maintained by the Scene; change it with `setParent`. |
| `WorldTransform` | `matrix` | Local-to-world, written by `update()`. Read-only. |
| `MeshRenderer` | `mesh`, `material` (invalid = default), `visible`, `castShadows`, `visibleToCamera`, `visibleInReflections` | Drawn at the entity's world transform. `instance` and `syncedMesh` are managed. |
| `Skin` | `joints` (entities), `inverseBindMatrices` (one per joint), `outlines` (per joint, the outermost vertices that move with it; for ragdolls, may be empty) | Deforms the entity's skinned mesh (its `MeshRenderer`) by the joint entities; see [Skinning](#26-skinning-and-morph-targets). A `kNullEntity` (or destroyed) joint keeps its bind pose. |
| `Vehicle` | `desc` (a `VehicleDesc`), `input`, `wheels` | The entity drives, beside a Dynamic `RigidBody`. `vehicle` is managed. See [Vehicles](#vehicles). |
| `RigidBody` | `desc` (a `BodyDesc`) | The entity is solid. `body` is managed: its handle in the `Physics`. See [Bodies in a scene](#bodies-in-a-scene). |
| `Ragdoll` | `desc` (a `RagdollDesc`), `muscles` | The model can go limp. The rest is managed. See [Ragdolls](#ragdolls). |
| `Cloth` | `desc` (a `ClothDesc`), `ties`, `uvs`, `pulls` | The entity is cloth; its dynamic mesh follows. `cloth` is managed. See [Cloth](#cloth). |
| `Garment` | `mesh`, `desc` (a `GarmentDesc`), `active` | The skinned mesh is worn as cloth. The rest is managed. See [Clothes](#clothes). |
| `ClothSurface` | `mesh` | Garments lie on it. See [Clothes](#clothes). |
| `RailCar` | `desc`, `input`, `place`, `parts` | The entity runs on rails; the rest is managed. See [Trains](#trains). |
| `CharacterController` | `desc`, `input` | The entity walks. `character` is managed. See [Characters](#characters). |
| `SoundSource` | `sound`, `volume`, `loop`, `playing`, distances, ... | A sound at the entity's position. See [Sound sources in a scene](#sound-sources-in-a-scene). |
| `MorphWeights` | `weights` (one per target) | The morph weights of the entity's mesh, handed to its instance by every `update()` (unchanged weights cost nothing), so they can be edited directly or with `patch`. |
| `Light` | `type`, `color`, `intensity` (10), `range` (0 = auto), `innerConeAngle`, `outerConeAngle`, `castShadows`, `sourceRadius` (0 = no visible bulb) | A `LightDesc` at the entity's position, shining along its -Z axis (like glTF). `handle` is managed: the `GpuScene` light, valid after `update()`. |
| `FogVolume` | `shape` (`Box`, `Ellipsoid`), `density` (0.5 /m), `albedo` (1), `emission` (0 cd/m² per m), `edgeFade` (0.25), `visible` | A `FogVolumeDesc` of size 1 m at the entity's world transform, so the entity's scale is its size in meters. `handle` is managed: the `GpuScene` fog volume, valid after `update()` while `visible`. |
| `ReflectionProbe` | `shape` (`Box`, `Ellipsoid`), `captureOffset` (0, meters, world axes), `blendDistance` (0.5), `intensity` (1), `captureDistance` (100), `priority` (0), `parallax` (true), `visible` | A `ReflectionProbeDesc` of size 1 m at the entity's world transform, so the entity's scale is the volume's size in meters. Captured again when the entity (or a parent) moves or the capture fields change; other edits (intensity, blend, priority) do not recapture. `handle` is managed: the `GpuScene` probe, valid after `update()` while `visible`; pass it to `GpuScene::captureReflectionProbe` after changing the scene around it. |
| `Camera` | `projection` (`Perspective`, `Orthographic`), `fovY` (60°), `orthoHeight` (10), `zNear` (0.05), `zFar` (0 = infinite), `aspect` (0 = the target's); exposure: `aperture` (f-stop, 16), `shutterSpeed` (seconds, 1/125), `iso` (100); lens: `sensorHeight` (0.024 m), `focusDistance` (10 m) | Looks down the entity's -Z axis. `projectionMatrix(aspect)` gives the reverse-Z projection. `ev100()` gives the exposure value (`Scene::view` puts it in `SceneView::ev100`). `focalLength()` and `setFocalLength(meters)` convert between `fovY` and a lens focal length on `sensorHeight`. `lens()` gives the `CameraLens` for depth of field (aperture, focal length, focus distance) and motion blur (shutter speed); an orthographic camera's lens has no depth of field. |

Change engine components through the Scene (setters, or `scene.patch<T>(entity, fn)`), so
the change is tracked. Writing through `registry().get<T>()` skips the tracking. Your own
components can live in the same registry (`scene.registry()`).

### API

| Method | Notes |
|---|---|
| `createEntity(name, parent, transform)` | All arguments optional. |
| `destroyEntity(e)` | Destroys the entity and all of its descendants, with their GPU instances, lights, fog volumes and reflection probes. |
| `valid(e)`, `find(name)`, `name(e)`, `setName(e, name)`, `entityCount()` | `find` returns the first entity created with that name, or `kNullEntity`. |
| `setParent(child, parent, keepWorldTransform = true)` | `kNullEntity` makes it a root. Returns false (and changes nothing) if `parent` is the child or one of its descendants. |
| `parent(e)`, `children(e)`, `roots()` | `roots()` is in creation order. |
| `transform(e)`, `setTransform(e, t)`, `setPosition`, `setRotation`, `setScale` | Local transform. |
| `lookAt(e, target, up)` | Rotate so -Z points at a world-space target. |
| `worldMatrix(e)`, `worldPosition(e)`, `setWorldMatrix(e, m)` | Computed from the parent chain on demand, so they are current even before `update()`. `setWorldMatrix` derives the local transform. |
| `patch<T>(e, fn)` | Edit a component in place and mark it changed. |
| `setMesh(e, mesh, material)`, `removeMesh(e)` | Add or change the `MeshRenderer`. |
| `setSkin(e, Skin)`, `removeSkin(e)` | Add or change the entity's `Skin`; removing it returns the mesh to its bind pose. |
| `setMorphWeights(e, weights)` | Add or replace the entity's `MorphWeights`. Removing the component leaves the instance at its last weights. |
| `setLight(e, Light)`, `removeLight(e)`, `createLight(name, Light, transform, parent)` | Add, change or remove a light. |
| `setFogVolume(e, FogVolume)`, `removeFogVolume(e)`, `createFogVolume(name, FogVolume, transform, parent)` | Add, change or remove a fog volume. |
| `setReflectionProbe(e, ReflectionProbe)`, `removeReflectionProbe(e)`, `createReflectionProbe(name, ReflectionProbe, transform, parent)` | Add, change or remove a reflection probe. |
| `createCamera(name, Camera, transform, parent)` | The first camera created becomes the active one. |
| `setActiveCamera(e)`, `activeCamera()`, `cameras()` | `cameras()` is in creation order. Destroying the active camera makes the first remaining one active. |
| `instantiate(model, transform, parent)` | Entities for a model uploaded with `GpuScene::uploadModel`: a root named after the model, and one child per glTF node with its local transform. Each node's first mesh goes on its entity and further meshes on children named `"<node>#<k>"`. glTF lights become `Light` components (without shadows) and glTF cameras become `Camera` components. A node's skinned meshes get a `Skin` whose joints are the entities of the skin's joint nodes, and its meshes with morph targets a `MorphWeights` (the node's weights, else the mesh's defaults). If the model has animations, the root gets an `Animator`. Returns the root. |
| `animate(dt)`, `playAnimation`, `stopAnimation`, `animation` | glTF animations: see [Animations](#animations). Call `animate(dt)` once per frame before `update()`. |
| `setRailway`, `setRailCar`, `removeRailCar`, `railInput`, `railCar`, `measureRailCar`, `createTrack` | See [Trains](#trains). |
| `setPhysics`, `setRigidBody`, `setCharacter`, `setVehicle`, `vehicleInput`, `measureWheel`, `setRagdoll`, `measureRagdoll`, `goLimp`, `recover`, `ragdollState`, `ragdollBody`, `boneOf`, `createCloth`, `setCloth`, `removeCloth`, `cloth`, `dress`, `setGarment`, `removeGarment`, `setClothSurface`, `garmentCloth`, `stepGarments`, `body`, `entityOf`, `stepPhysics`, `applyPhysics` | See [Physics](#29-physics). |
| `update()` | Call once per frame before rendering: recomputes world transforms of changed subtrees, pushes changed meshes, lights, fog volumes and reflection probes to the `GpuScene`, poses every skinned mesh from its joints and hands every `MorphWeights` to its instance (an unchanged pose or set of weights costs no GPU work). |
| `view(aspect)`, `view(camera, aspect)` | A `SceneView` from the active (or given) camera: view and projection matrices, near and far, `ev100`, and the scene's `settings`. Adjust it (debug view, culling, `resetHistory` on a camera switch) before `addPasses`. |
| `settings` | `SceneSettings{environment, shadows, fog, transparency, subsurface, reflections, probes, caustics, sunShafts, clouds, wind, windField, reverb}`, copied into every view. |

Destroy the `Scene` before its `GpuScene`, and destroy a model's entities before
`GpuScene::destroyModel`. Main thread only.

## 23. Post-processing: lens effects, exposure, tonemapping, anti-aliasing

`iroha/render/post_process.hpp`. `PostProcess` takes the HDR scene target to the display:
depth of field and motion blur from the camera's lens and shutter, temporal
anti-aliasing, bloom, lens flare, lens dirt and diffraction spikes, manual (camera) or histogram-based auto exposure, a tonemapping
curve, optional color grading in Oklab, display encoding, FXAA, dithering and optional
color quantization (fewer colors, with or without ordered dithering). It writes values encoded for the display
mode (`FrameContext::display`): sRGB for SDR, PQ / Rec.2020 for HDR10, linear scRGB.

```cpp
std::unique_ptr<iroha::PostProcess> post_;

bool onInit() override {
    post_ = std::move(*iroha::PostProcess::create(*renderer()));
    post_->settings.tonemapper = iroha::Tonemapper::AgX;
    post_->settings.antiAliasing = iroha::AntiAliasing::Taa;
    post_->settings.exposure.mode = iroha::ExposureMode::Manual; // from the camera
    return true;
}

void onRender(iroha::FrameContext& f) override {
    const glm::uvec2 size = f.extent;
    auto hdr = f.graph.createImage("hdr", {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .width = size.x, .height = size.y});
    auto depth = f.graph.createImage("depth", {.format = iroha::GpuScene::kDepthFormat, .width = size.x, .height = size.y});
    auto velocity = f.graph.createImage("velocity", {.format = VK_FORMAT_R16G16_SFLOAT, .width = size.x, .height = size.y});
    auto out = f.graph.createImage("display", {.format = f.renderer.displayTargetFormat(f.display.mode),
                                               .width = size.x, .height = size.y});

    scene_->update();
    iroha::SceneView view = scene_->view(float(size.x) / float(size.y));
    post_->prepare(f, view, size);                      // jitter and pre-exposure
    gpu_->addPasses(f, view, hdr, depth, velocity);
    post_->addPasses(f, view, hdr, depth, velocity, out);  // encoded for f.display
    f.renderer.addBlitPass(f.graph, "present", out, f.backbuffer);
}

void onShutdown() override { post_.reset(); /* then the scene */ }
```

| Method | Notes |
|---|---|
| `create(renderer, PostProcessConfig)` | Builds the pipelines and the exposure buffers. |
| `prepare(frame, SceneView&, renderSize)` | Call once per frame before `GpuScene::addPasses`. Sets `view.jitter` (TAA only, Lit view only) and `view.preExposure`. |
| `addPasses(frame, view, hdr, depth, velocity, output, display = {})` | The passes below. `hdr`, `depth` and `velocity` as rendered by `GpuScene::addPasses` with the prepared view; `output` (storage usage is added by the graph, the size of `hdr`) receives values encoded for `display`, by default `frame.display`. Give `output` the format `Renderer::displayTargetFormat(mode)`. Passing another `DisplayOutput` encodes for that mode instead, e.g. to preview HDR on an SDR display. |
| `resetHistory()` | Drop the TAA history and snap auto exposure and auto focus to their targets on the next frame. `SceneView::resetHistory` does the same for one frame. |
| `stats()` | `PostStats`: `ev100`, `exposure`, `averageLuminance` (cd/m²), `focusDistance` (m, the focus in use), the 256-bin `histogram`, `valid`. Read back from the GPU two frames late. |
| `settings` | `PostSettings`, below; read every frame. |

`PostSettings`:

| Field | Default | Meaning |
|---|---|---|
| `tonemapper` | `AgX` | `None` (clamp), `Reinhard` (on luminance), `Aces` (Stephen Hill's fit of the RRT + sRGB ODT), `AgX` (Troy Sobotka's AgX, base look, Benjamin Wrensch's fit), `KhronosNeutral` (Khronos PBR Neutral: keeps base colors up to the highlights). In HDR modes, see [HDR tonemapping](#hdr-tonemapping). |
| `antiAliasing` | `Taa` | `None`, `Fxaa` (FXAA 3.11 quality-style on the display-encoded image; on scRGB it detects edges on a PQ luma) or `Taa`. |
| `taa.feedback` | 0.9 | Weight of the history. Higher is smoother and more stable, lower reacts faster. |
| `taa.jitterSamples` | 8 | Length of the Halton(2, 3) jitter sequence. |
| `taa.clipGamma` | 1.25 | Width of the variance box the history is clipped to, in standard deviations of the 3 × 3 neighborhood. Lower ghosts less and flickers more. |
| `dither` | true | ±0.5 LSB interleaved-gradient noise before quantization, against banding: 8-bit steps in SDR, 10-bit in HDR10, none in scRGB (FP16). Added by the Oklab pass instead of the tonemap pass when Oklab grading is on; off while color quantization is on (it brings its own). |
| `exposure.mode` | `Manual` | `Manual`: `SceneView::ev100` (the camera's aperture, shutter speed and ISO). `Auto`: metered from a luminance histogram of the frame. |
| `exposure.compensation` | 0 | Stops added in both modes (+1 is twice as bright). |
| `exposure.minEv100`, `maxEv100` | -6, 18 | Range auto exposure adapts within. |
| `exposure.lowPercentile`, `highPercentile` | 0.5, 0.95 | Auto exposure averages the log luminance of the pixels between these fractions of the histogram, ignoring the darkest and the brightest. |
| `exposure.speedBrighter`, `speedDarker` | 3, 1 | Adaptation rates (1/s) toward a brighter or a darker scene. |
| `depthOfField.enabled` | true | Thin-lens depth of field from `SceneView::lens`. A pinhole lens (`aperture` 0) or an orthographic view has none. |
| `depthOfField.focus` | `Manual` | `Manual`: `lens.focusDistance`. `Auto`: the nearest depth around `focusPoint`, measured on the GPU each frame. |
| `depthOfField.focusPoint` | (0.5, 0.5) | Auto focus: where to measure, in UV. |
| `depthOfField.focusSpeed` | 6 | Auto focus adaptation rate (1/s), in log distance. |
| `depthOfField.maxCocRadius` | 16 | Largest blur radius in output pixels; stronger blur is clamped. |
| `motionBlur.enabled` | true | Smear moving pixels by their motion while the shutter is open. |
| `motionBlur.shutterScale` | 1 | Multiplies `lens.shutterSpeed` for the blur only (0 = no blur, 2 = twice as long), without touching exposure. |
| `motionBlur.maxRadius` | 32 | Largest half-length of a blur in pixels. |
| `motionBlur.samples` | 12 | Taps per pixel (rounded up to even). |
| `bloom.enabled` | true | Lens glow: the image is blended toward a wide blur of itself. |
| `bloom.intensity` | 0.04 | Fraction of the light that is spread out. Energy-conserving: `color × (1 - intensity) + blur × intensity`, so there is no threshold and nothing gets brighter overall. |
| `bloom.filterRadius` | 1 | Radius of the upsampling tent filter, in texels of the smaller level. |
| `bloom.levels` | 6 | Half-size levels in the chain; each doubles the reach. Fewer are used on small targets. |
| `lensFlare.enabled` | true | Ghosts and a halo from light reflected between lens surfaces, and lens dirt. |
| `lensFlare.ghostIntensity` | 2e-4 | Share of a source's light in a ghost of weight 1 (coated lenses reflect about 1e-4 into each ghost). Image-based with no threshold: every pixel flares by its brightness, so only very bright sources (the sun, lamps against a night sky) leave visible ghosts, and an occluded source leaves none. |
| `lensFlare.haloIntensity` | 3e-4 | Brightness of the halo ring relative to its source. |
| `lensFlare.haloRadius` | 0.45 | Radius of the halo, as a fraction of the image height. |
| `lensFlare.chromaticAberration` | 0.03 | Relative size difference between the red and blue copies of each ghost and of the halo (color fringes). |
| `lensFlare.dirtIntensity` | 0.6 | Lens dirt: scattered light (the flare, and bloom from highlights) lights smudges and dust on the front element. 0 turns it off. |
| `lensFlare.dirtThreshold` | 1 | Exposed brightness (1 = scene white) of the blurred image above which bloom lights the dirt, so an evenly bright scene does not show the smudges. |
| `spikes.enabled` | true | Diffraction spikes: a star around very bright sources from the aperture's straight blade edges. Image-based with no threshold, like the flare: the sun (crisp when a sliver of it shows past an edge) and bulbs at night (with `LightDesc::sourceRadius`) show them, scene-white surfaces do not. |
| `spikes.points` | 6 | 4 (two pairs of parallel edges) or 6 (a hexagonal aperture); any even number from 2 to 8. |
| `spikes.intensity` | 3e-3 | Share of a source's light in the spikes, at f/8. |
| `spikes.scaleWithAperture` | true | Multiply the share by `sqrt(f-number / 8)` from `SceneView::lens`, clamped to 0.5–2: stopped-down lenses spike more. |
| `spikes.length` | 0.08 | Falloff length as a fraction of the image height: the brightness drops by e over it. |
| `spikes.rotation` | 0 | Rotation of the star in radians; 0 puts a spike straight up. |
| `spikes.chromaticSpread` | 0.2 | Red spikes reach farther than blue by this fraction (diffraction scales with wavelength). |
| `quantization.mode` | `Off` | Color quantization of the whole image after tonemapping and FXAA: `Levels` (evenly spaced levels per channel) or `Palette` (the nearest of a list of colors). It works in the sRGB encoding at paper white, so in HDR modes the image then stays at or below paper white. Lit view only. |
| `quantization.levels` | (8, 8, 4) | `Levels`: levels of red, green and blue, 2 to 256 each, on the sRGB-encoded values. 8, 8, 4 is the 256-color 3-3-2 cube, 32, 64, 32 is 16-bit color, (2, 2, 2) 8 colors. |
| `quantization.palette` | empty | `Palette`: sRGB-encoded colors, at most 256 (see [Palettes](#palettes)). Empty: no quantization. |
| `quantization.metric` | `Oklab` | `Palette`: what "nearest" means: `Oklab` (perceptual: the color that looks closest) or `Srgb` (distance between encoded values). |
| `quantization.dither` | `Bayer` | `None` keeps the banding (each pixel rounds to its nearest color); `Bayer` dithers with a Bayer matrix (the regular cross-hatch of 1990s 256-color graphics); `VoidAndCluster` with a blue-noise threshold map (Ulichney's void-and-cluster method: even grain, no visible grid). |
| `quantization.bayerSize` | 8 | Bayer matrix: 2, 4 or 8 (2: coarse, few in-between shades; 8: 64 shades between two colors). |
| `quantization.ditherStrength` | 1 | Dither amplitude in steps between neighboring colors: 1 places each pixel's threshold over exactly one step; less leaves some banding, more adds noise. |
| `quantization.paletteSpread` | 0 | `Palette`: the step between neighboring palette colors in sRGB units, which the dither spreads over. 0 estimates it from the palette size: `1 / (cbrt(n) - 1)` (0.66 for 16 colors, 0.19 for 256). |
| `quantization.animateDither` | false | `VoidAndCluster`: shift the noise map every frame (R2 sequence), so the eye averages successive frames at high frame rates. Off: the pattern stays fixed to the screen. |
| `lensFlare.dirtTexture` | `kInvalidBindlessIndex` | Bindless sampled index of your own dirt mask (red channel, stretched over the image); the default is a built-in procedural mask (640 × 360, R8). You keep the image alive. |

Oklab grading, e.g. a warm, punchy look with teal shadows:

```cpp
iroha::OklabGradingSettings& g = post_->settings.oklab;
g.enabled = true;
g.contrast = 1.15f;
g.vibrance = 0.4f;                  // livens muted colors, leaves vivid ones
g.tint = {0.01f, 0.02f};            // warmer
g.shadowTint = {-0.02f, -0.03f};    // teal shadows
```

| Field | Default | Meaning |
|---|---|---|
| `oklab.enabled` | false | Color grading in Oklab right after tonemapping (before FXAA and quantization), in every display mode. Oklab separates lightness from color perceptually: more chroma does not brighten a color, a hue shift keeps its lightness. The defaults below change nothing (the image matches within one 8-bit step, from the dither). Lit view only. |
| `oklab.lightness` | 1 | Multiplies Oklab L (0 black, 1 paper white). L is roughly the cube root of luminance, so 1.1 is about 33% more light. |
| `oklab.contrast` | 1 | Power curve on L through `pivot`: `L' = pivot (L / pivot)^contrast`. Above 1 darkens below the pivot and brightens above it; black stays black. |
| `oklab.pivot` | 0.5646 | The L that contrast keeps: 18% grey (cube root of 0.18). |
| `oklab.chroma` | 1 | Multiplies chroma (colorfulness): 0 gives greys of the same lightness, 2 doubles it. |
| `oklab.vibrance` | 0 | Extra chroma, `chroma × (1 + vibrance × (1 - C / 0.25))`: lifts muted colors more than vivid ones (which are left alone from chroma 0.25). Negative mutes them. -1 to 4. |
| `oklab.hueShift` | 0 | Rotates every hue, in degrees. |
| `oklab.tint` | (0, 0) | Oklab (a, b) added everywhere, times L so black stays neutral: a white balance. a: green − / red +, b: blue − / yellow +. Useful sizes are about 0.01 to 0.05; (0.02, 0.03) is warmer. |
| `oklab.shadowTint`, `oklab.highlightTint` | (0, 0) | Like `tint`, blended from the shadows to the highlights by lightness (smoothstep over the display's L range): split toning, e.g. teal shadows (-0.02, -0.04) and orange highlights (0.02, 0.04). |
| `oklab.gamutMapping` | true | Colors the grading pushes past the display (above paper white in SDR or the peak in HDR, or outside the sRGB gamut) keep their lightness (clamped to the display's range) and hue and lose chroma until they fit (bisection). Off: each channel is clipped, which shifts hues (about 11° on average where it clips, against under 1° with gamut mapping, in the sandbox scene with chroma 2). |

`PostProcessConfig`: `hdrFormat` (`R16G16B16A16_SFLOAT`; also the TAA history format),
`histogramMinLog2` and `histogramMaxLog2` (-12 and 18: the log2 luminance range of the
histogram, starlight to sunlit snow).

Passes:

| Pass | Work |
|---|---|
| `post: clear exposure` | Transfer, first frame only: zero the exposure state and histogram. |
| `post: dof focus` | Compute, one thread: the focus distance in use (manual, or auto focus with adaptation), kept in the GPU state buffer. |
| `post: dof prefilter` | Compute, half resolution: Karis-weighted color and the signed circle of confusion (negative in front of the focus plane). |
| `post: dof tiles`, `post: dof dilate` | Compute: the largest near and far CoC per 16 × 16-pixel tile, then the 3 × 3 tile maximum, so near blur spills over sharp neighbors. |
| `post: dof gather` | Compute, half resolution: 80 taps on four rings (rotated per pixel and frame; TAA removes the noise), into a far layer and a near layer with coverage. |
| `post: dof composite` | Compute: sharp image, far layer by CoC, near layer by coverage. |
| `post: taa` | Compute, TAA only. Reprojects last frame's output with the velocity of the closest depth in the 3 × 3 neighborhood, samples it with a 5-tap Catmull-Rom filter, clips it to the neighborhood's variance box in YCoCg (on reversibly tonemapped colors), and blends. The history lives in two persistent images that swap each frame, recreated on resize. |
| `post: motion blur tiles`, `post: motion blur neighbors` | Compute: the longest blur vector per 16 × 16 tile, then the 3 × 3 maximum. |
| `post: motion blur` | Compute: McGuire-style reconstruction along the neighborhood's dominant direction, weighing samples by depth order and blur length, so moving objects smear over the background and not the other way round. |
| `post: bloom downsample` × levels | Compute: 13-tap filter (Call of Duty: Advanced Warfare), with a Karis average on the first level against fireflies. |
| `post: bloom upsample` × (levels - 1) | Compute: 3 × 3 tent of the smaller level plus the level's own downsample. |
| `post: flare downsample` × 4 | Compute: quarter resolution (4 × 4 box average, energy kept), then three halvings with the bloom's 13-tap filter (no Karis average, so the sun keeps its energy). |
| `post: flare ghosts` | Compute, quarter resolution: eight ghosts, each a copy of the image scaled through the center (most of them mirrored), tinted by its coating, divided by its scale squared (each carries a fixed share of the light), and read from the blurred copy whose blur matches its defocus size; red and blue scaled slightly apart. Plus the halo: each pixel reads the image `haloRadius` closer to the center. Sources fade toward the image corners. |
| `post: flare blur` × 2 | Compute, quarter resolution: separable 13-tap Gaussian, horizontal then vertical. |
| app passes (`PassHookPoint::BeforeTonemap`) | Lit view only: the application's hooks, on a copy of the image the effects above produced (so the TAA history keeps none of it). Bloom, flare, spikes, exposure and tonemapping read their result. |
| `post: histogram` | Compute: 256-bin histogram of log2 luminance (shared-memory atomics, then global). |
| `post: exposure` | Compute, one group: percentile-filtered average, target EV100, exponential adaptation (auto) or the camera EV100 (manual). Writes the exposure into a GPU buffer. |
| `post: spike downsample` | Compute, half resolution: 2 × 2 box average (one bilinear tap), clamped to 65 000. |
| `post: spike streak` × lines × passes | Compute, half resolution: per line (`points / 2`), passes with steps 1, 4, 16, ... pixels (enough to reach 4 falloff lengths, at most 6), each 7 taps at -3..3 steps weighted by `exp(-distance / length)` per channel; outside the image counts as black. The passes compose into a long, smooth streak (Kawase). |
| `post: spike combine` | Compute, half resolution: each line's streak minus its center weight times the source (the source itself), renormalized, summed and scaled to the share of light. |
| `post: tonemap` | Compute: bloom blend, flare and spikes added, lens dirt (`dirt mask × dirtIntensity × (flare + spikes + bloom above dirtThreshold)`), `× exposure / preExposure`, the curve (range-aware in HDR), display encoding, dithering. |
| `post: oklab` | Compute, Oklab grading only: the tonemap pass writes into an FP16 image instead (no dither), so stretching it does not show 8-bit steps; this pass decodes to display-linear light, converts to Oklab and LCh, applies lightness, contrast, chroma, vibrance, hue and tints, gamut-maps or clips, encodes for the display and adds the anti-banding dither. |
| `post: fxaa` | Compute, FXAA only. |
| `post: quantize` | Compute, color quantization only, last: decodes the display values to display-linear light, clamps to paper white, sRGB-encodes, adds the dither threshold (Bayer, computed from the pixel coordinates, or the 64 × 64 void-and-cluster map, generated on the CPU the first time it is needed, about 0.1 s), rounds to levels or searches the palette (all colors, in Oklab or sRGB; the palette is written into a per-frame-slot buffer with its Oklab values), and encodes back. |
| app passes (`PassHookPoint::AfterTonemap`) | Every view, last: the application's hooks, on `output` in place (encoded for the display). |
| `post: readback` | Transfer: copy the exposure state and histogram to a host buffer for `stats()`. |

How it fits together: the exposure the tonemap applies is computed on the GPU in the same
frame, so auto exposure has no readback latency. The pre-exposure is chosen on the CPU
before rendering, from the camera (manual) or from the last value read back (auto, two
frames old); the tonemap pass corrects the small difference, and TAA rescales its history
by the ratio of this frame's pre-exposure to the last.

Lens effects in physical terms:

- **Depth of field.** The circle of confusion of a point at distance z is
  `A · f · |z - S| / (z · (S - f))` on the sensor, with the aperture diameter `A = f / N`
  (focal length over f-number), the focal length `f` and the focus distance `S`, and it
  is scaled to pixels by `image height / sensor height`. Long lenses, wide apertures and
  close focus blur the most. Changing the f-stop also changes the exposure, as on a real
  camera: to keep the brightness, change the shutter speed by the same number of stops.
- **Motion blur.** A pixel's blur is its motion during the shutter time:
  `velocity × shutterSpeed / frame time` (capped at 4 frames of motion), centered on the
  pixel. At 60 fps a 1/120 s shutter blurs half a frame of motion, like a film camera's
  180° shutter.
- **Limitations.** Blended surfaces do not write depth, so depth of field and motion
  blur see the surface behind glass. The near-field blur of depth of field is an
  approximation at half resolution.

### HDR tonemapping

In HDR modes the curves map scene light to display light from 0 to the headroom
(`peakNits / paperWhiteNits`), where 1.0 is shown at paper white (`tonemapHdr` in
`iroha/tonemap.slang`):

- `None`: clamped to the headroom.
- `Reinhard`: `c / (1 + L / headroom)` on luminance.
- `KhronosNeutral`: the Khronos curve compressing toward the headroom instead of 1.
- `Aces`, `AgX`: these are fits of SDR curves. Their SDR result is kept, and luminance
  above scene white (1.0) is expanded smoothly into the extra range (0 with zero slope
  at 1.0, approaching the peak for very bright highlights). Mid-tones look as in SDR;
  highlights get brighter instead of clipping.

All of them equal their SDR curve at headroom 1. The output is then encoded for the
mode (Rec.709 → Rec.2020 and PQ for HDR10, `× paperWhite / 80` for scRGB).

With a debug view other than `Lit`, the image is shown as is: no lens effects, TAA,
bloom, exposure or curve (in HDR, 0..1 at paper white), and auto exposure keeps its last
state. Main thread only.

## 24. Shallow water

`iroha/render/shallow_water.hpp`. `ShallowWater` simulates water that is shallow compared
to its extent (ponds, rivers, floods, puddles, waves running up a beach) on the GPU with
the 2D shallow water equations, over a bed heightfield. It creates two meshes in a
`GpuScene` and rewrites their textures every frame: the water surface (transmissive, so
it refracts, absorbs by its simulated depth and casts caustics) and the bed (opaque,
displaced ground). Place both with the same transform.

```cpp
iroha::ShallowWaterDesc desc;
desc.resolution = {256, 256};
desc.cellSize = 0.1f;          // a 25.6 m square
desc.bed = heights;            // 256 × 256 bed heights in meters, x fastest (empty = flat at 0)
desc.level = 0.5f;             // fill up to y = 0.5 wherever the bed is lower
water_ = std::move(*iroha::ShallowWater::create(*renderer(), *gpu_, desc));
gpu_->addInstance(water_->surfaceMesh(), water_->surfaceMaterial(), transform);
gpu_->addInstance(water_->bedMesh(), water_->bedMaterial(), transform);

// onRender, before GpuScene::addPasses:
water_->addPasses(f, time().delta, view.wind, transform); // the wind and transform are optional
water_->addWater({2.f, 0.f}, 0.5f, 0.2f); // a splash: 0.2 m³ over a 0.5 m disk
```

With the ECS `Scene`, give an entity each mesh with `Scene::setMesh(entity, mesh,
material)`.

Coordinates are the simulation's local meters: x and z from the domain's center (the
meshes' origin), y up. Cell (i, j) covers x in [i, i + 1] × `cellSize` − `size().x` / 2,
and likewise z with j.

`ShallowWaterDesc`:

| Field | Default | Meaning |
|---|---|---|
| `resolution` | (256, 256) | Cells along x and z, 2 to 4096 each. |
| `cellSize` | 0.1 | Meters. |
| `bed` | empty | Bed height per cell (m), x fastest, `resolution.x × resolution.y` values. Empty = flat at 0. |
| `depth` | empty | Initial water depth per cell (m), x fastest. Empty = water up to `level` wherever the bed is below it. |
| `level` | 0 | See `depth`. |
| `name` | "shallow water" | Prefix of the meshes', materials' and images' debug names. |

`ShallowWaterSettings` (the public `settings` member, read every `addPasses`):

| Field | Default | Meaning |
|---|---|---|
| `paused` | false | Stop time; the meshes keep the last state. |
| `timeScale` | 1 | Simulated seconds per real second. |
| `gravity` | 9.81 | m/s². |
| `friction` | 0.1 | Bottom friction (1/s): velocity decays by exp(−friction × t). 0 = waves bounce forever, 0.5 = still within seconds. |
| `maxTimeStep` | 1/120 | Longest substep (s). Substeps also shrink so the fastest wave (√(g × depth) plus the flow) crosses at most 0.4 cells per step (from the depth and speed read back a few frames ago). |
| `maxSubsteps` | 16 | Substeps per frame at most; past that the simulation runs slower than real time. |
| `boundary` | `Wall` | `Wall`: water reflects at the domain's edges (a closed basin). `Open`: water flows out freely and none flows in (a river leaving the domain). |
| `edges` | unset | The boundary of one edge in place of `boundary`: −X, +X, −Z, +Z. A river is walled, with the edge it leaves by `Open`. |
| `foam` | 1 | How readily foam forms: where fast water runs into slower water (below a drop, against a rock) or shoots down a steep bed. 0 = none. |
| `foamDecay` | 0.6 | Foam fades by exp(−`foamDecay` × t) (1/s) while the current carries it. |
| `dryDepth` | 0.001 | Cells shallower than this (m) are dry: no water leaves them. The surface is cut away (alpha test) where the water is shallower than 10 × `dryDepth`, at least 5 mm (or a tenth of a cell, if that is less: small basins). |
| `windDrag` | 10 | Drag of the wind given to `addPasses` (see [below](#wind-on-shallow-water)). 1 = the stress of real air on the whole water column, 0 = none. |

API:

| Method | Notes |
|---|---|
| `create(renderer, scene, desc)` | Creates the images, the two grid meshes (one vertex per cell center), their textures (imported into `scene`) and materials. Fails with `InvalidArgument` for a resolution outside 2 to 4096, a cell size ≤ 0, or `bed` / `depth` of the wrong size. `scene` must outlive it. |
| `addPasses(frame, deltaTime, wind = none, transform = identity)` | Advance by `deltaTime × timeScale` in substeps and update the meshes' textures. Once per frame, before `GpuScene::addPasses`. `wind` (e.g. `SceneView::wind`) drags the water along; `transform` is the meshes' object-to-world matrix, for the wind's direction in the domain and where its gusts are. |
| `addWater(position, radius, volume)` | Add (or, negative, remove) `volume` m³ at once as a cosine bump over a disk: a splash or a dropped bucket, sending out waves. Applied in the next `addPasses`. Removal stops at empty cells. |
| `addSource(ShallowWaterSource)` / `updateSource(id, source)` / `removeSource(id)` | Continuous sources (`rate` > 0, m³/s) and drains (`rate` < 0) over a disk (`position`, `radius`), applied every substep. `velocity` is the momentum the water arrives with (a river's inflow), `spread` the speed it runs outward at the rim (a jet from above), `foam` the foam it brings. Up to 256 sources and pending `addWater` calls per frame. |
| `addProbe(position)` / `moveProbe(id, position)` / `removeProbe(id)`, `probe(id)` | Follow the water at a point (local x, z) on the CPU: `ShallowWaterSample{valid, wet, surface, depth, bed, velocity}`, a few frames old. `valid` is false until the first readback and outside the domain. Up to 128. |
| `noise()` | Where the water is loud, for sounds: a `WaterNoise{position, amount}` for each block of 16 x 16 cells with white or fast water. See [The engine's own sounds](#the-engines-own-sounds). |
| `addBody(WaterBody)` / `updateBody(id, body)` / `removeBody(id)`, `body(id)`, `splashes()` | Objects in the water: see [Objects in water](#objects-in-water). Up to 64. |
| `setBed(heights)` | Replace the bed (same size); the water keeps its depth. |
| `setDepth(depth, level = 0)` | Replace the water at rest (empty = up to `level`). Resets `simulatedTime` and `addedVolume`. |
| `resolution()`, `cellSize()`, `size()`, `bed()` | The grid, its extent in meters, and the CPU copy of the bed. |
| `stats()` | `ShallowWaterStats` from the GPU, a few frames old: `volume` (m³), `maxDepth`, `maxSpeed`, `wetCells`, plus `substeps` and `timeStep` of the last `addPasses`, `simulatedTime` and `addedVolume` (water added by sources and `addWater` minus drains, as asked). With walls, `volume` = initial volume + `addedVolume`. `valid` is false until the first readback. |
| `surfaceMesh()`, `surfaceMaterial()` | The water: transmissive, `ior` 1.33, roughness 0.04, double-sided, absorbing toward green-blue by its depth (`thicknessTexture` = the simulated depth). Edit it with `GpuScene::updateMaterial`, keeping its textures and alpha mode. |
| `bedMesh()`, `bedMaterial()` | The bed: opaque and sandy by default; give it any base color texture (UVs span the domain), keeping the displacement and normal textures. |
| `textures()` | The imported textures: `displacement` (`RGBA32F`, (0, surface height, 0)), `normal` (tangent space, `RGBA16F`), `flow` (R speed m/s, G depth m), `coverage` (alpha: 1 where the water shows, the surface's alpha-tested base color texture), `bedDisplacement`, `bedNormal`, `motion` (R, G velocity along x and z in m/s, B foam: the surface's `flowTexture`). |

The scheme: a staggered grid (depth at cell centers, velocity on the faces), semi-
Lagrangian advection of the velocity, a flux-form upwind depth update whose outflow is
scaled so that no cell goes below zero (the volume is conserved to rounding), then
gravity along the surface slope, friction and wet/dry handling on the faces. Sources are
normalized on the CPU so the volume added is exact.

Passes (compute, 8 × 8 groups; the first four once per substep):

| Pass | Work |
|---|---|
| `shallow water: sources` | Adds the sources' water this substep (and `addWater` on the first substep). Only when there are sources. |
| `shallow water: advect` | Semi-Lagrangian advection of the face velocities. |
| `shallow water: height` | Depth update from the face fluxes. |
| `shallow water: velocity` | Gravity, the wind's drag, friction, wet/dry and boundary handling on the faces. |
| `shallow water: surface` | Surface height, normals, flow and coverage textures. |
| `shallow water: bed` | Bed height and normals, when the bed changed. |
| `shallow water: bodies` | What the bodies displace, per cell. Only while there are bodies in the water. |
| `shallow water: queries` | The water under the probes and around the bodies, into a host-visible buffer. Only when there are any. |
| `shallow water: stats` | Per-16 × 16 sums (volume, wet cells, max depth and speed) into a host-visible buffer, read when the frame slot comes back. |
| `shallow water: publish` | Empty: hands the textures to the scene passes (sampled by every stage). |

### Wind on shallow water

The global wind acts on the water in two ways, each with its own control:

- **Drift** (`ShallowWaterSettings::windDrag`, in the simulation). The wind given to
  `addPasses` pulls the water toward its own velocity with the stress air has on water
  (air density × drag coefficient × speed²), spread over the depth, so shallow water moves
  sooner. Water drifts downwind, stands a little higher against the far shore, and gusts
  (`Wind::gustStrength`, `gustSize`, `turbulence`: the same field vegetation sways in) push
  harder where they pass. The volume stays exact. Real drift takes minutes to build up, so
  the default exaggerates it tenfold.
- **Ripples** (`Material::windRipples`, in the shading). Waves 2.5 to 50 cm long, finer
  than the grid's cells, tilt the surface's normal per pixel, for reflections, refraction
  and the caustics on the bed. The water's material has `windRipples` = 1 (as on a pond);
  it is read from `SceneView::wind`, so it works without passing the wind to `addPasses`.
  They run downwind, each length at its own speed, steeper with the wind's speed (smooth
  below about 1 m/s) and in gusts, weaker where the water is shallow (`thicknessTexture`)
  and gone in films. Far away, ripples finer than a pixel widen the reflections
  (roughness) instead of shimmering.

`windRipples` works on any level surface: set it on the material of a puddle, a pool or a
glass of water drawn without the simulation (default 0). It has no effect on the ocean,
whose cascades have ripples of their own. It needs `SceneView::time` to move.

```cpp
iroha::Material puddle{.name = "puddle", .roughnessFactor = 0.05f, .transmissionFactor = 1.f, .ior = 1.33f,
                       .windRipples = 0.6f};
```

Where the water flows, the current carries small ripples of its own and the wind's fade
(see [Flowing water](#flowing-water)).

Limits: ripples are a normal effect (the surface's outline and the simulated height do not
change), and do not know about shelter: banks and objects
do not shield the water from the wind.

Limitations: one layer of water with a single velocity per column, so no breaking waves,
overturning; water running off a cliff in the bed stays a steep, fast flow (draw the fall
with a [`WaterStream`](#water-in-the-air-waterstream) instead);
velocity is clamped to half a cell per substep; the surface is a heightfield of the grid's
resolution (no detail between cells beyond the normals).

### Flowing water

A river is a `ShallowWater` over a sloping bed with a source upstream and an open edge
downstream:

```cpp
river_->settings.edges[1] = iroha::ShallowWaterBoundary::Open; // leaves by +X
river_->addSource({.position = {-13.f, 0.f}, .radius = 0.8f, .rate = 0.75f, .velocity = {1.f, 0.f}});

const u32 probe = river_->addProbe({2.f, 0.f});   // read back on the CPU
const iroha::ShallowWaterSample s = river_->probe(probe);
if (s.valid && s.wet) push(raft, s.velocity);     // surface, depth, bed, velocity
```

The surface shows the current by itself: the simulation writes velocity and foam into
`textures().motion`, bound as the material's `Material::flowTexture`. Ripples and a lace of
foam ride along with the water, in the shading and in the caustics on the bed, and wind
ripples fade where the water runs fast. `flowTexture` works on any level water: a linear
texture with the velocity along the object's +X and +Z (m/s) in R and G and foam (0 to 1) in
B, painted by hand for a stream without a simulation.

#### Baking a river

The simulation runs on the GPU in every `addPasses`, and costs the same whether anything
happens or not. A river nobody touches does not need it: let it settle, then stop calling
`addPasses`. Its meshes keep their shape, and ripples and foam keep moving along the current
(they follow `SceneView::time`). It no longer reacts to bodies, sources or splashes until
`addPasses` runs again, for example when the player comes near. A `WaterStream` is not a
simulation (its flight is a formula): keep calling its `addPasses`, or it stands still.

### Objects in water

A `WaterBody` is a solid ball, box or capsule that displaces the water of a `ShallowWater`:
waves run off where it falls in, a wake follows it, and water piles up against it in a
current. With the engine's [physics](#29-physics), `WaterPhysics` does all this for every body and
character. With your own physics, or for something you animate, move the body yourself, and take the
water's force from `body(id)` if it should float.

```cpp
id_ = river_->addBody({.shape = iroha::WaterBodyShape::Capsule, .halfExtents = {0.08f, 0.2f, 0.f}});

// Every frame, before the water's addPasses (which needs the domain's transform):
river_->updateBody(id_, {.shape = iroha::WaterBodyShape::Capsule, .transform = shinMatrix,
                         .halfExtents = {0.08f, 0.2f, 0.f}, .velocity = shinVelocity});
const iroha::WaterBodyState w = river_->body(id_);
if (w.inWater) applyForce(w.force, w.centerOfBuoyancy); // newtons, world space
```

A person wading: one capsule per shin and thigh, and one for the body when it goes deeper.

`WaterBody` (world space):

| Field | Default | Meaning |
|---|---|---|
| `shape` | `Ball` | `Ball`, `Box` or `Capsule`. |
| `transform` | identity | Center and axes. |
| `halfExtents` | 0.5 | Ball: x = radius. Box: half its sides. Capsule: x = radius, y = half its axis (local Y) without the round ends. |
| `velocity` | 0 | m/s. It drives splashes, foam and the pull on the water: always pass it. |
| `drag` | 0.6 | Drag coefficient, for `WaterBodyState::force`. |

`WaterBodyState` (from the water a few frames ago): `valid`, `wet` (there is water below or around
it), `inWater`, `surface` (height of
the water around it), `submergedVolume` (m³), `submergedFraction`, `centerOfBuoyancy`,
`flow` (velocity of the water, m/s), `force` (buoyancy and drag, N).

`splashes()` lists what the bodies threw up in the last `addPasses`, for sounds and for
`WaterSpray`: `WaterSplash{kind, position, velocity, radius, across, volume, duration, body}`,
with `kind` `Entry` (fell or stepped in), `Wade` (ploughs through, about 15 times a second) or
`Exit` (came out, dripping).

Limits: bodies thinner than a cell displace the right volume, but spread over that cell; a
fast, light body needs small physics steps, since the force is a few frames old (damp it).

### Spray: WaterSpray

`iroha/render/water_spray.hpp`. Drops and mist, on any water. Create one for the whole scene:

```cpp
spray_ = std::move(*iroha::WaterSpray::create(*renderer()));

// onRender, after the waters' addPasses and before GpuScene::addPasses:
spray_->from(*river_);                         // what its bodies threw up
spray_->from(*waterfall_, time().delta);       // where a WaterStream lands
spray_->addPasses(f, time().delta, view.wind);

// By hand, e.g. on the ocean:
spray_->splash({.position = hit, .velocity = {0.f, -6.f, 0.f}, .radius = 0.3f, .volume = 0.004f});
```

`WaterSprayDesc`: `maxDrops` (24000, drops and puffs in the air at once; the oldest bursts go
first), `name`. `WaterSpraySettings` (`settings`):

| Field | Default | Meaning |
|---|---|---|
| `amount` | 1 | Scales the number of drops of new splashes. 0 = none. |
| `mist` | 1 | Scales how dense the mist is. 0 = drops only. |
| `dropSize` | 0.01 | Radius of a large drop (m) of a splash 15 cm in radius; smaller splashes have finer drops. |
| `height` | 1 | Scales how fast drops are thrown up. |
| `gravity` | 9.81 | m/s². |
| `streak` | 0.012 | Seconds of flight a drop is drawn along. |
| `timeScale` | 1 | |

| Method | Notes |
|---|---|
| `create(renderer, desc)` | Fails with `InvalidArgument` for `maxDrops` 0. Draws through `PassHookPoint::AfterTransparency` while it exists; `renderer` must outlive it. |
| `splash(WaterSplash)` | A splash now; drops end where they fall back to `position.y`. |
| `from(water)`, `from(stream, deltaTime)` | The splashes of a `ShallowWater`; the spray where a `WaterStream` lands. |
| `addPasses(frame, deltaTime, wind = none)` | Once per frame. |
| `clear()`, `stats()` | `stats()`: `bursts` and `drops` in the air. |

Costs nothing while no drops are in the air. Limits: drops do not collide with the scene
(they end at the height of the water they came from), do not cast shadows and are not seen in
reflections or refractions.

### Water in the air: WaterStream

`iroha/render/water_stream.hpp`. Taps, hoses, fountains, spouts, weirs and waterfalls. Water
leaves a nozzle and flies under gravity, each bit on its own path: a moving nozzle whips the
stream around, and one that is turned off lets the last of it fall. The stream thins as it
speeds up, beads and frays, and lands on a level floor or in a `ShallowWater`, adding its
flow, momentum and foam there. It makes its own instance in the `GpuScene`; all in world space.

```cpp
tap_ = std::move(*iroha::WaterStream::create(*renderer(), *gpu_));
tap_->settings.position = {0.f, 1.2f, 0.f};
tap_->settings.speed = 1.f;
tap_->settings.radius = 0.008f;
tap_->pourInto(sink_.get(), sinkTransform); // optional

// onRender, before the ShallowWater's and the GpuScene's addPasses:
tap_->addPasses(f, time().delta);
```

`WaterStreamDesc`: `sheet` (false; flat and wide instead of round), `rings` (80, 8 to 256
cross-sections along the stream), `name`.

`WaterStreamSettings` (`settings`, read every `addPasses`):

| Field | Default | Meaning |
|---|---|---|
| `running` | true | Off: the water in the air still falls. |
| `position`, `direction` | (0, 1, 0), down | The nozzle and the way it points. |
| `speed` | 1 | m/s at the nozzle. |
| `radius` | 0.01 | Of the nozzle (m); of a sheet, half its thickness. |
| `width`, `across` | 1, +X | Sheets: meters across, and the way the width runs. |
| `gravity` | 9.81 | m/s². |
| `floor` | 0 | World height it lands at where it is not over the water of `pourInto`. |
| `turbulence` | 0.2 | Beads, ripples and frayed edges, growing as it falls. 0 = as glass, 1 = a torrent. |
| `aeration` | 0 | White water: 0 = clear, 1 = foaming all the way. |
| `timeScale` | 1 | |

| Method | Notes |
|---|---|
| `create(renderer, scene, desc)` | Fails with `InvalidArgument` for a ring count outside 8 to 256. `scene` must outlive it. |
| `addPasses(frame, deltaTime)` | Once per frame, before the `addPasses` of the water it pours into and of the scene. |
| `pourInto(water, transform)` | Land in `water` (nullptr = none). The water must outlive the stream or be taken off first. |
| `flowRate()` | m³/s leaving the nozzle with the current settings. |
| `landing()` | `WaterStreamLanding{landing, position, velocity, radius, across, flow}`: where it meets the floor or the water now (for sounds). |
| `instance()`, `material()` | Edit the material with `GpuScene::updateMaterial`, keeping its textures. |

Limits: a stream passes through objects on its way, and lands on a floor or on the water
only. A river's own drop does not turn into a `WaterStream` by itself: place one at the ledge.

## 25. Ocean and wind

### Wind

`Wind{speed, direction}` (`iroha/render/gpu_scene.hpp`) is the scene's global wind:
`speed` in m/s, `direction` in degrees, the way it blows toward (0 = +X, 90 = +Z).
`vector()` is the unit direction in the xz plane. Set it on `Scene::settings.wind` (or
`SceneView::wind`); `GpuScene` uploads it every frame as `SceneGlobals.wind` = (x, z of the
direction, speed, gust strength), for any shader. The ocean follows it (without gusts), and
vegetation sways with it, gusts included (see [Wind on vegetation](#wind-on-vegetation)),
as shallow water drifts and ripples with it ([Wind on shallow water](#wind-on-shallow-water)):
`gustStrength` (0.4) is how much the push varies (0 = steady, 1 = from calm to about twice
the mean), `gustSize` (20 m) the distance between gust fronts, which drift downwind at the
wind's speed, `turbulence` (0.5) how much they curl and break like a fluid, and
`detailDistance` (40 m) how far from the camera vegetation sways in full detail.
`SceneGlobals` holds them as `gustSize`, `windTurbulence`, `windDetailDistance` and
`windEye` (the camera's position, which probe captures keep), and `prevWind` / `prevTime`
last frame's wind and time (for motion vectors).

On the CPU, `windAt(wind, xz, time)` gives the `WindSample{gust, direction}` at a point as the shaders
see it, with `time` as in `SceneView::time`.

`map` (true): the gusts are computed once per frame into a 512 × 512 map around the camera
(`scene: wind`), 24 texels per `gustSize`, so about 21 × `gustSize` wide: 213 m each way at
the default 20 m. Vegetation's vertices, in every pass that draws them, and the ripples on water
read it instead of computing the noise; last frame's map gives the motion vectors. Each vertex
still bends on its own (stem, phase, height, flutter). Outside the map, and with `map = false`,
the noise is computed on the spot, with the same result to about 0.3 % of the gusts. The map is only
made while something in the scene sways or ripples and the wind blows.

### Ocean

`iroha/render/ocean.hpp`. `Ocean` simulates deep-water waves for seas and large lakes
(Tessendorf 2001): a wind-driven wave spectrum is advanced in frequency space and turned
into displacement and slope maps by inverse FFTs on the GPU, every frame, in 1 to 4
cascades of different tile sizes (large swells and short ripples together, without visible
tiling). It draws as one instance: a grid that follows the camera, dense near it and
stretching to the horizon, with a transmissive material that takes its shape, normals and
foam from the cascades at each point's world position.

```cpp
ocean_ = std::move(*iroha::Ocean::create(*renderer(), *gpu_, {.level = 0.f}));
oceanEntity_ = scene_->createEntity("ocean");
scene_->setMesh(oceanEntity_, ocean_->mesh(), ocean_->material());
scene_->settings.wind = {.speed = 10.f, .direction = 30.f};

// Every frame, before Scene::update: center the grid under the camera.
scene_->setWorldMatrix(oceanEntity_, ocean_->meshTransform(cameraPosition));
// onRender, before GpuScene::addPasses:
ocean_->addPasses(f, time().delta, view.wind);
```

Without the ECS, `gpu_->addInstance(ocean_->mesh(), ocean_->material(), ...)` and
`setTransform` it every frame. One ocean per `GpuScene`.

`OceanDesc`:

| Field | Default | Meaning |
|---|---|---|
| `resolution` | 256 | Texels per side of each cascade: 64, 128, 256 or 512. |
| `cascadeCount` | 3 | 1 to 4. |
| `patchSizes` | (250, 17, 5, 1.5) | Tile size of each cascade (m), largest first, decreasing. The first cascade holds every wavelength from its tile size down to 1/6 of the next tile; each further one from there down to 1/6 of the next; the last one down to its texels. |
| `level` | 0 | Height of the sea at rest (y). `setLevel` changes it. |
| `meshResolution` | 256 | Grid vertices per side, 2 to 1024. |
| `meshSpacing` | 0.1 | Vertex spacing at the grid's center (m). The spacing grows exponentially with distance. |
| `meshExtent` | 6000 | Distance the grid reaches from its center (m). |
| `seed` | 1 | Random phases of the waves. |
| `shoreResolution`, `shoreWindow` | 1024, 512 | Texels per side (64 to 2048, a power of 2) and size (m) of the window around the camera in which the waves at a [shore](#shorelines) are computed. Its images (about 21 MB by default) exist from the first `setSeabed` on. |
| `name` | "ocean" | Prefix of the images', mesh's and material's debug names. |

`OceanSettings` (the public `settings` member, read every `addPasses`):

| Field | Default | Meaning |
|---|---|---|
| `paused`, `timeScale` | false, 1 | Stop time or scale it. |
| `windResponse` | 3 | Seconds for the sea to follow a change of wind (exponential approach); 0 = at once. |
| `fetch` | 100 000 | Distance (m) the wind has blown over open water. Short fetches give short, steep waves; past about 1700 U² m (U in m/s) the sea is fully developed and a longer fetch changes nothing. |
| `depth` | 500 | Water depth (m): shallower than about half a wavelength, waves slow, shorten and lose energy (TMA). |
| `amplitude` | 1 | Wave height multiplier. |
| `choppiness` | 1 | Horizontal displacement toward the crests: 0 = round waves, 1 = sharp crests; past about 1.3 crests fold over. |
| `swell` | 0.2 | 0 = waves spread widely around the wind, 1 and more = long-crested, aligned with it. |
| `peakEnhancement` | 3.3 | JONSWAP γ (1 = Pierson-Moskowitz). |
| `shortWavesFade` | 0.01 | Damping of waves shorter than this (m). |
| `repeatPeriod` | 200 | The waves repeat after this many seconds (frequencies are rounded to it), so time never loses precision. |
| `foamThreshold`, `foamDecay`, `foamIntensity` | 0.8, 0.8, 1 | Whitecaps: foam forms where the long waves (first cascade) compress the surface below this Jacobian (1 = flat, lower = rarer), fades at `foamDecay` per second. The defaults cover about 0.4 % of the sea at 6 m/s, 1 % at 10 and 4 % at 20, near observed whitecap coverage. |
| `foamColor` | (0.9, 0.92, 0.92) | |
| `absorption`, `scattering` | (0.45, 0.07, 0.035), (0.004, 0.012, 0.018) | The water's coefficients (1/m): clear open ocean, deep blue. More scattering gives greener, milkier water. |
| `crestGlow` | 0.6 | Sunlight through the thin tops of waves toward the camera. |
| `shore` | | `OceanShoreSettings`, see [Shorelines](#shorelines). |

API:

| Method | Notes |
|---|---|
| `create(renderer, scene, desc)` | Creates the cascades' images (displacement and derivatives, `RGBA16F` with mips, imported into `scene` as textures), the grid mesh and the material. Fails with `InvalidArgument` for a resolution that is not 64 to 512 and a power of 2, a cascade count outside 1 to 4, patch sizes that are not positive and decreasing, or a mesh resolution outside 2 to 1024. `scene` must outlive it; destroying it clears the scene's waves. |
| `addPasses(frame, deltaTime, wind)` | Advance by `deltaTime × timeScale` toward `wind` (regenerating the spectrum when the wind or a spectrum setting changed), update the cascades and hand them to the scene (`GpuScene::setOceanWaves`). Once per frame, before `GpuScene::addPasses`. |
| `meshTransform(cameraPosition)` | The grid's transform: under the camera, snapped to `meshSpacing`, at the sea level. The shore's window follows the last position given here. |
| `surfaceAt(xz, ahead = 0)` | Where the water is now, waves included: see [below](#where-is-the-water). |
| `level()`, `setLevel(y)` | Height of the sea at rest. With a seabed, a change of more than 2 cm recomputes the shores in the next `addPasses`. |
| `setSeabed(OceanSeabed)`, `clearSeabed()`, `hasSeabed()`, `shoreAt(xz)` | See [Shorelines](#shorelines). |
| `mesh()`, `material()` | The grid and the material: transmissive (1), `ior` 1.33, roughness 0.04, `oceanSurface`. Edit it with `GpuScene::updateMaterial`, keeping `oceanSurface` and the transmission; its attenuation (what caustics under the water use) follows `settings.absorption`. |
| `desc()`, `stats()` | `OceanStats` from the CPU: `wind` the sea follows now (x, z in m/s), `significantHeight` (mean height of the highest third of the waves, 4√m0 of the spectrum), `peakWavelength`, `peakPeriod`, `time` and `spectrumUpdates`; with a seabed `shoreDepth`, `shoreWaveHeight` and `dryBasinArea`. |

The spectrum: JONSWAP for a fetch-limited wind sea (Hasselmann et al. 1973), capped at
full development (Pierson-Moskowitz), with the TMA depth correction, Toba's ω⁻⁴ range for
the short waves (their energy grows with the wind, so stronger wind also roughens the
ripples) and a frequency-dependent cos-2s directional spread around the wind (Mitsuyasu,
after Horvath 2015). At 10 m/s: Hs 2 m, peak wavelength 57 m, period 6 s.

Shading (`Material::oceanSurface`, below): the surface reflects the sky (reflections that
point below the horizon are mirrored up: they meet more water), refracts what lies under
it, and the water body absorbs and scatters along the path to it (from the depth of the
opaque scene; nothing under it in view = deep water). Sun and sky light scattered back up
gives the deep color; shadows (the sun's cascades) darken it. Foam is a rough white layer
over the water. Caustics fall on anything under the surface. The sea casts no shadows
(transmissive).

Passes (compute, 8 × 8 groups, unless noted):

| Pass | Work |
|---|---|
| `ocean: spectrum` | h0(k) and ω(k) of every cascade, when the spectrum changed. |
| `ocean: evolve` | h(k, t) and the spectra of the displacement and its derivatives, packed two real fields per complex number (4 per cascade). |
| `ocean: fft rows`, `ocean: fft columns` | Radix-2 inverse FFTs, one line per 128-thread group in shared memory. |
| `ocean: assemble` | Displacement (x, y, z, foam) and derivatives (dy/dx, dy/dz, dx/dx, dz/dz) per cascade; the Jacobian and foam. |
| `ocean: mips` | Transfer: the cascades' mip chains (the far grid reads coarser mips). |
| `ocean: shore waves`, `ocean: shore slopes`, `ocean: shore mips` | With a seabed: the waves at the shore and their foam in the window around the camera, their derivatives, and the mips of both. |
| `ocean: publish` | Empty: hands the textures to the scene passes (sampled by every stage). |

### Where is the water?

`surfaceAt` answers for any point of the world, at once: the CPU computes the waves that the graphics
card draws, from the same spectrum and the same random numbers, so nothing is read back and nothing is
late. Shore waves, cliffs and dry basins are included.

```cpp
const iroha::OceanSurfacePoint w = ocean_->surfaceAt({eye.x, eye.z});
const bool underwater = w.wet && eye.y < w.height;
```

| `OceanSurfacePoint` | Meaning |
|---|---|
| `height` | World y of the surface, waves included. |
| `normal` | Of the surface. |
| `velocity` | Of the water there (m/s): with the waves round and round. 0 while the ocean is paused. |
| `depth` | From the surface to the seabed; `OceanSettings::depth` without one. |
| `wet` | False on dry land and in basins that the sea cannot reach. |

`ahead` looks into the future (or back) by seconds, for example at where a projectile will land. The time is
that of the last `addPasses`; before the first one the sea is flat. To let bodies float, use
[`WaterPhysics`](#floating-waterphysics), which does all this for you.

- A point costs a few microseconds, so hundreds per frame are fine. Eight times per second of the sea's time
  the next waves are transformed, which takes about a millisecond, and only if somebody asks.
- Waves shorter than about 4 m are left out (with the default patch sizes), as are the ripples: what is drawn differs by
  some centimeters, about 4 % of the waves' height at sea and 5 to 10 % in shallow water.
- A change of the wind reaches `surfaceAt` within a quarter of a second of the drawn waves.
- Far from the camera the drawn sea is smoother than the true one, and shore waves are drawn only in the window
  around the camera; `surfaceAt` has them everywhere.
- Call it from one thread at a time.

Limitations: no spray, and no interaction with objects other than the seabed (they stand or float
in the sea without displacing it: no wakes, and water shows inside an open boat); seen from
under the surface it is not shaded as water; the grid is a heightfield displaced
horizontally, so very choppy settings can fold it over itself.

### Shorelines

Without a seabed the sea is open everywhere, and passes through any ground. Give it the
terrain's heights, and it meets a solid shore:

```cpp
ocean_->setSeabed({.heights = heights,          // world y of each sample, x fastest
                   .resolution = {513, 513},
                   .cellSize = 1.f,             // meters between samples
                   .center = {0.f, 0.f}});      // world x, z of the grid's center
```

The waves of the open sea calm down over the shallows, long ones first, and waves that
travel to the shore take over: they turn with the coast, close up, steepen, break into foam
and run up the beach, whose waterline moves with every wave. Cliffs and rocks stop the
water, which rises and foams against them. Ground below the sea's level that the sea
cannot reach (a hollow behind the dunes) stays dry.

The heights are copied. The ocean does not draw the ground: draw the terrain yourself,
from the same heights (sample (i, j) of an N × M grid lies at `center` + ((i, j) − (N − 1,
M − 1) / 2) × `cellSize`). Ground and heights that differ show as a gap or as water in the
sand; samples of 0.5 to 2 m suit beaches. Call `setSeabed` again when the terrain changes. It
runs on the CPU, in time proportional to the samples, and waits for its upload: do it at
load time, not every frame. The same goes for `setLevel` with a seabed.

Past the grid's edge the ground goes on: land as land, sea floor falling 1 in 10. Let the
grid end in deep water or well inland; shore waves fade out over its outer 8 %.

`OceanShoreSettings` (`settings.shore`):

| Field | Default | Meaning |
|---|---|---|
| `waveHeight` | 1 | Height of the waves that reach the shore, relative to the sea's (0 = none). |
| `depth` | 0 | Water depth (m) where they begin to take over. 0 = from the sea: 15 % of the peak wavelength, at least 3 × the significant height, 0.5 to 15 m. |
| `runup` | 1 | How far waves run up the beach (0 = a still waterline). |
| `variation` | 1 | How much waves differ from each other and along their crests, up to 1.5. |
| `leeExposure` | 0.25 | Wave height on shores the wind blows away from, relative to those it blows onto. |
| `foamIntensity`, `foamDecay`, `foamScale` | 1, 0.5, 0.6 | The foam: amount, fading per second, and the size of its pattern's cells (m). |
| `minIslandArea` | 150 | Land patches smaller than this (m²) stop waves but do not turn them toward themselves. Read by `setSeabed` and `setLevel`. |

| Method | Notes |
|---|---|
| `setSeabed(OceanSeabed)` | Fails with `InvalidArgument`, keeping the previous seabed, for a grid outside 3 to 4096 samples per side, a wrong number of heights, heights that are not finite or a cell size that is not positive. |
| `clearSeabed()`, `hasSeabed()` | Back to the open sea. |
| `shoreAt(xz)` | What the ocean knows about a point of the seabed (`std::optional<OceanShorePoint>`): `depth`, `distance` to the waterline, `travelTime` to the shore, `slope` of that shore, and `reached` (false in dry basins). For placing foam emitters, sounds or spawn points. It describes the sea at rest, not the current wave. |

Limitations: waves always travel to the nearest shore (in time), so there is no diffraction
behind islands, and no reflected wave train leaves a cliff; breakers lean but do not curl
over; the sand does not darken where it was wet; overhangs and caves cannot be in a
heightfield. The grid near the camera must resolve the beach: raise `meshResolution` if the
waterline looks angular from far away.

### Ocean hooks of GpuScene

| Hook | Meaning |
|---|---|
| `Material::oceanSurface` | The material belongs to the ocean: its vertices are moved by the waves at their world xz (the grid follows the camera, the waves stay put), and its fragments take their normal and foam from the cascades. Its UV is the undisplaced world xz. Velocity ignores the grid's motion (only the waves' would count). `displacementBound` sets the culling margin. |
| `setOceanWaves(OceanWaves)` / `oceanWaves()` | The waves materials with `oceanSurface` use: `cascadeCount` (0 = none: such materials draw as plain transmissive surfaces), per cascade `displacement` and `derivatives` (`TextureBinding`s, a repeating sampler) and `patchSize` (m), `texels`, `level`, `absorption`, `scattering`, `foamColor`, `crestGlow`, and `lodSpacing` / `lodGrowth` (vertex spacing at distance d ≈ lodSpacing + lodGrowth × d from the camera: the vertex shader reads the mip that matches it), and `shore` (`OceanShoreWaves`: the seabed's field, the shore waves' textures and window, and the depth each cascade fades out under; unset = open sea). `Ocean::addPasses` sets it every frame. |

Shaders read the waves through `SceneGlobals.ocean` (`GpuOcean`) with the helpers of
`iroha/scene.slang`: `isOcean`, `oceanDisplacement`, `displacedWorldPosition`,
`oceanSurface`, `hasShore`, `oceanShore` (see [shaders.md](shaders.md)).

## 26. Skinning and morph targets

Skinned and morphed glTF meshes are deformed on the GPU. Morph targets (blend shapes)
add weighted per-vertex offsets to the bind pose; skinning then moves each vertex by the
weighted sum of up to four joint matrices (linear blend skinning). A mesh can have
either or both.

**Data.** `assets::loadGltf` reads `JOINTS_0` / `WEIGHTS_0` into `MeshData::skin` (see
[glTF 2.0](#gltf-20)) and the file's skins into `ModelData::skins`. `GpuScene::uploadModel`
passes each mesh's stream to `createMesh(vertices, indices, name, skin)`, which stores it
in the vertex buffer next to the bind-pose vertices (two 24-byte `SkinVertex` per 48-byte
vertex slot) and computes, per joint, a bounding sphere of the vertices it influences.

Morph targets go to `createMesh(..., morphTargets)` the same way. Only the vertices a target
moves are kept: 36 bytes each (position, normal and tangent offsets), plus 8 bytes per 32 vertices
of the mesh and target to find them, in the vertex buffer. A vertex counts as moved if its
position shifts by more than a millionth of the mesh's radius, or its normal or tangent by more than
0.0001 (exporters write rounding noise for the others). Each target's largest position offset is
kept for bounds.

For meshes you build yourself, `MorphTarget::vertices` may name the vertices the offsets belong to
(ascending), so that the arrays need no zeros:

```cpp
iroha::MorphTarget blink{.name = "blink",
                         .positions = {{0.f, -0.01f, 0.f}, {0.f, -0.012f, 0.f}},
                         .vertices = {118, 119}};   // two vertices of the mesh; empty = one offset per vertex
auto face = gpu.createMesh(vertices, indices, "face", {}, std::span(&blink, 1));
```

`createMesh` returns an error if the list does not ascend, leaves the mesh, or differs in length from
the offsets. `loadGltf` still gives one offset per vertex, sparse accessors included.

**Instances.** `addInstance` on a skinned or morphed mesh gives the instance two vertex
ranges of its own: the posed vertices, which its draw reads instead of the mesh's, and
last frame's posed positions, for velocity. Every pass that pulls vertices (the camera,
shadow maps, caustics) therefore sees the posed geometry. A new instance starts in the
bind pose with the targets' default weights.

**Posing.**

| Hook | Notes |
|---|---|
| `GpuScene::setSkinPose(instance, joints)` | `joints[j]` takes the mesh's bind-pose vertices to the instance's object space. For glTF: `inverse(meshNodeWorld) * jointWorld[j] * inverseBindMatrices[j]`, so the instance keeps the mesh node's transform and moving the whole rig needs no re-skinning. Extra matrices are ignored; missing ones keep their value. An unchanged pose is ignored. Returns false for an instance of an unskinned mesh. |
| `GpuScene::skinPose(instance)` | The current joint matrices (empty if the instance is not skinned). |
| `GpuScene::meshJointCount(mesh)` | Matrices a pose needs (0 = not skinned). |
| `GpuScene::instanceBounds(instance)` | The culling sphere. Morphing moves a vertex by at most Σ \|weight\| × the target's largest offset, which widens every bind-space sphere; each joint's widened sphere is moved by its matrix (center transformed, radius times the matrix's largest scale), and the result is the sphere around those. A blended vertex lies in the convex hull of its joints' moved spheres, so the bounds hold for any pose and weights. |
| `Skin` component, `Scene::setSkin` / `removeSkin` | `Scene::update` recomputes every skinned entity's pose from its joint entities' world transforms and calls `setSkinPose`. `Scene::instantiate` adds the `Skin`s of a glTF model; animate it by setting the joints' `Transform`s (the sandbox sways the test scene's tentacle this way). |
| `GpuScene::setMorphWeights(instance, weights)` / `morphWeights(instance)` | One weight per target, usually 0 to 1 (other values extrapolate). Extra weights are ignored, missing ones keep their value; an unchanged set is ignored. Returns false for an instance of a mesh without targets. |
| `GpuScene::meshMorphTargets(mesh)` | `MorphTargetInfo{name, defaultWeight, maxOffset, vertices}` per target (`vertices`: how many it moves). |
| `GpuSceneStats::morphTargetsLastFrame`, `morphBytes` | Targets blended last frame over all instances, and the memory of all meshes' targets. |
| `MorphWeights` component, `Scene::setMorphWeights` | `Scene::update` hands each entity's weights to its instance. `Scene::instantiate` adds them for a glTF model's morphed meshes (the node's weights, else the mesh's defaults); the sandbox animates the test scene's blob and the tentacle's swell this way. |

**GPU work.** A pose or weight change re-skins the instance on the next two frames: the
frame of the change (current state, and last frame's into the previous positions), and
the one after (the previous positions catch up, so a still pose ends with zero
velocity). After that a still instance costs nothing. The pass, `scene: skinning`, runs
before culling: one compute dispatch per instance, reading the bind-pose vertices, the
morph offsets, the joint influences and this slot's palette buffer (both poses as 3 × 4
rows, and a row per morph target in use). Targets whose current and previous weights are
both 0 are left out, so a rig may have as many as it likes; the others cost a vertex they do not
move one 8-byte read. Normal offsets are added before skinning; normals and tangents are
then transformed by the blended 3 × 3 and renormalized (exact for rotations and uniform
scale). `shaders/passes/skinning.slang` holds the kernel.

**Limits.** Four influences per vertex (more are folded in by the loader), joint indices
up to 65535, linear blending (no dual quaternions: strong twists lose volume). To drive the joints and
weights from glTF animations, see [Animations](#animations).

### Animations

glTF animations play on the entities `Scene::instantiate` makes (`iroha/scene/animation.hpp`).
`loadGltf` reads them into `ModelData::animations`; if a model has any, its root entity gets an
`Animator`, which plays nothing until told to.

```cpp
iroha::Entity hero = scene_->instantiate(model);
scene_->playAnimation(hero, "walk");
// Later: cross-fade over 0.3 s, starting as far through as the walk is, so the feet stay in step.
scene_->playAnimation(hero, "run", {.fade = 0.3f, .matchPhase = true});
// Over it, once, on the joints the clip moves; then back to the run.
scene_->playAnimation(hero, "wave", {.loop = false, .layer = 1, .stopAtEnd = true});

// Each frame (onUpdate(dt)): before scene_->update(). Nothing moves without this call.
scene_->animate(static_cast<iroha::f32>(dt));
```

| Hook | Notes |
|---|---|
| `Scene::animate(dt)` | Advances every `Animator` by `dt` seconds and writes the pose to the nodes' `Transform`s and `MorphWeights`; `update()` then poses the skins. Pass a `dt` of 0 for a paused game. Unchanged states cost nothing. |
| `Scene::playAnimation(root, name, AnimationPlay)` | Play a clip, fading the others of its layer out. If it is already playing it goes on (with the new loop, speed and weight). Returns false if the entity has no `Animator` or the model no such clip. Another overload takes a `std::shared_ptr<const AnimationClip>`: a clip you built, or one of another model with the same nodes in the same order. |
| `Scene::stopAnimation(root, name = {}, fade = 0.2)` | Fade one clip (or all) out, back to the layers below or the rest pose. |
| `Scene::animation(root, name)` | The playing clip's `AnimationState{clip, time, speed, weight, loop, paused, layer, ...}` to read or edit, or `nullptr`. `finished()`: it does not loop and has ended; `phase()`: how far through it is, 0 to 1. The pointer is valid until the next call that plays, stops or animates. |
| `Animator` component | `clips`, `states`, `speed`, `paused`, and `nodes` (the entity, rest `Transform` and rest weights of every node of the model). Read and edit it through `registry()`. |
| `sampleAnimation(channel, time, out)` | One channel's value, for your own use. |
| `ModelData::animations`, `ModelInfo::animations` | `AnimationClip{name, duration, channels}`; `AnimationChannel{node, path, interpolation, width, times, values}`. Nameless animations are called `"animation <index>"`. |

`AnimationPlay`:

| Field | Default | Effect |
|---|---|---|
| `fade` | 0.2 | Seconds to fade in while the layer's others fade out. The first clip on an idle `Animator` starts at once. |
| `loop`, `speed`, `weight` | true, 1, 1 | A negative speed plays backward (give `time` the clip's duration to start at its end). |
| `time` | 0 | Seconds into the clip to start at. |
| `layer` | 0 | Clips of one layer replace each other; a higher layer covers the lower ones where its clips animate something. |
| `stopAtEnd` | false | Without `loop`: fade out while it ends. Otherwise it holds its last frame until replaced or stopped. |
| `matchPhase` | false | Start as far through as the layer's strongest clip. |
| `restart` | false | Start again even if it is playing. |

**Blending.** Each property (a node's position, rotation, scale or weights) starts from the rest
pose. Each layer covers it with the average, by weight, of its clips that animate the property;
if their weights add up to less than 1, what is below shows through. To blend clips yourself (walk
and run by speed, say), push several `AnimationState`s of one layer into `Animator::states` and set
their `weight`s every frame.

**Your own changes.** Properties no playing clip animates are yours; one that is no longer animated
goes back to the rest pose once. To add to an animated joint (a head that looks at something), change it
after `animate()` and before `update()`, every frame.

**Limits.** Clips are averaged, not added (no additive clips). Movement stays in the model: a clip
that walks forward moves its nodes, not the root entity (no root motion). `KHR_animation_pointer`
(animated materials, lights, cameras) is not read. `GpuScene::instantiate`, without a `Scene`, does not
animate. In the sandbox, `--characters N` shows it, a model given with `--model` plays its first
clip, and the Scene section lists the clips.

## 27. Custom shaders: surface shaders and pass hooks

Applications plug in their own Slang shaders in three ways, none of which needs an
engine change:

1. **Their own pipelines**, built with `PipelineManager` from their modules (section 14),
   for passes they add to the graph themselves.
2. **A surface shader** that shades their materials inside the scene's mesh passes, with
   the engine's lighting, shadows, fog, transparency, subsurface scattering and
   reflections around it.
3. **Pass hooks**: callbacks that `GpuScene::addPasses` and `PostProcess::addPasses` run at
   fixed points of the frame, where the application adds compute or full-screen passes
   on the frame's images.

### Surface shaders

A surface shader is a module that defines one or both hook functions, says which with a
define, and includes the engine's mesh pass (`iroha/custom.slang` has the types):

```slang
// game/surface.slang
#define IROHA_CUSTOM_SURFACE   // call customSurface
#define IROHA_CUSTOM_COLOR     // call customColor
import iroha.custom;

// Before lighting: change the surface the engine filled in from the material.
void customSurface(inout SurfaceData s, CustomSurface c) {
    if (c.shader != 1) return;
    float stripe = step(0.5, frac(c.worldPos.y * c.params[0].a - c.time));
    s.albedo = lerp(s.albedo, c.params[0].rgb, stripe);
    s.emissive += c.params[0].rgb * stripe * c.params[1].x;
}

// After lighting, before emission and fog: change the lit color (pre-exposed radiance).
float3 customColor(float3 color, SurfaceData s, CustomSurface c) {
    if (c.shader != 2) return color;
    float3 toLight, radiance;
    if (!customSunLight(c, toLight, radiance)) return color;
    float band = floor(saturate(dot(s.normal, toLight)) * 3.0 + 0.5) / 3.0;
    return s.albedo * radiance * band / 3.14159265;
}

#include "passes/mesh.slang"
```

The hooks cannot change which pixels a material covers. Do not `discard` in them: the depth
prepass has already written the pixel's depth, and nothing else would be drawn there. For
masked materials the alpha test
(base color alpha against `alphaCutoff`) runs before them, and with the
prepass (`SceneView::maskedDepthPrepass`) it runs only in `psMaskedDepth`, which the
engine takes from the same module (the included `passes/mesh.slang`).

```cpp
// Compile it at build time (iroha_add_shaders) or keep its folder in the source paths.
if (auto ok = gpu->setSurfaceShader("game/surface"); !ok) log::error("{}", ok.error().message);

Material m = *gpu->material(handle);
m.customShader = 1;                                  // which of the module's shaders
m.customParams[0] = {0.2f, 0.9f, 1.f, 5.f};          // free for the shader
m.customTextures[0] = {texture};                     // free for the shader
gpu->updateMaterial(handle, m);
```

| `Material` field | Default | Meaning |
|---|---|---|
| `customShader` | 0 | Which of the application's shaders shades the material (`CustomSurface::shader`). 0: the engine's shading alone, and the hooks are not called. Ignored while no surface shader is set. |
| `customParams` | 0 | Two `vec4`s for the shader (`CustomSurface::params`). |
| `customTextures` | none | Four `TextureBinding`s for the shader (`CustomSurface::textures`, packed; sample them with `customTexture(c, slot, uv, fallback)`). |

`CustomSurface` (what the hooks get besides the surface): `shader`, `params[2]`,
`textures[4]`, `uv`, `worldPos`, `geometricNormal` (facing the viewer on back faces of
double-sided materials), `toEye` (unit, toward the camera), `pixel` (render target
pixel), `frontFace`, `drawIndex`, `materialIndex`, `time` (`SceneView::time`) and
`globals` (the frame's `SceneGlobals`: camera, lights, shadows, ...). Helpers:
`customTexture` and `customSunLight` (the first directional light's direction toward it
and its pre-exposed radiance).

`SurfaceData` (`iroha/pbr.slang`) holds what the engine's lighting reads: `albedo`,
`metallic`, `roughness`, `occlusion`, `normal` (renormalized after the hook), `emissive`,
`f0`, `transmission`, diffuse transmission, sheen, anisotropy, hair and clear coat terms
(`clearcoat`, `clearcoatRoughness`, `clearcoatNormal`, all renormalized or clamped after the hook).

Behaviour:

- `GpuScene::setSurfaceShader(module)` rebuilds every mesh draw pipeline (each bucket,
  the subsurface and reflection target variants, OIT) from the module; the vertex
  shader and entry points are the engine's. On failure (no such module, a compile error)
  it returns the error and the current pipelines stay. `""` returns to `passes/mesh`.
  `surfaceShader()` names the module in use. If it is always the same one, give it to `create` as
  `GpuSceneConfig::surfaceShader`: the mesh shaders are then compiled once, not twice, at startup.
- The hooks run in every color pass of the meshes (opaque, masked, blended,
  transmissive, OIT, and reflection probe captures, whose `vsProbe` / `psProbe` /
  `psProbeMasked` entries come from `passes/mesh.slang` too), and in the debug views that show the surface (base color, normals,
  roughness...). Depth-only passes (shadow maps, caustic depth) use the engine's shaders:
  alpha testing and shadows keep using the base color's alpha and the mesh.
- One module serves all of an application's custom materials: branch on `c.shader`.
- Hot reload recompiles the module when it, or any engine shader it includes or imports,
  changes (it is a module like any other).
- `passes/mesh.slang` changes with the engine; a surface shader depends only on
  `iroha/custom.slang`, `SurfaceData` and the two function signatures.

### Pass hooks

`iroha/render/pass_hooks.hpp`, reached through `Renderer::passHooks()`:

```cpp
// A compute pass that darkens edges, after the opaque scene.
hookId_ = renderer()->passHooks().add(iroha::PassHookPoint::AfterOpaque, [pso](iroha::PassHookContext& c) {
    c.frame.graph.addComputePass("game: outline",
        [&](iroha::PassBuilder& b) {
            b.storageReadWrite(c.color, iroha::ShaderStages::Compute);
            b.sampled(c.depth, iroha::ShaderStages::Compute);
        },
        [pso, color = c.color, depth = c.depth, size = c.size](iroha::PassContext& ctx) {
            ctx.bindPipeline(pso);
            ctx.pushConstants(OutlinePush{ctx.storageIndex(color), ctx.sampledIndex(depth), size});
            ctx.dispatchFor(size.x, size.y);
        });
});
...
renderer()->passHooks().remove(hookId_);
```

| `PassHookPoint` | Run by | `color` |
|---|---|---|
| `AfterOpaque` | `GpuScene::addPasses`: after opaque and masked geometry, the sky, subsurface scattering and clouds; before screen-space reflections, the refraction background, transparency, light sources and sun shafts (which all see the result). | The scene's HDR target (pre-exposed radiance, `GpuSceneConfig::colorFormat`). |
| `BeforeTonemap` | `PostProcess::addPasses`, lit view only: after depth of field, TAA and motion blur; before bloom, lens flare, spikes, the histogram and tonemapping. | A copy of the image at that point (RGBA16F, pre-exposed), so the TAA history keeps none of the hooks' work. |
| `AfterTransparency` | `GpuScene::addPasses`: after transmissive and blended surfaces; before light sources and sun shafts. For particles. | The scene's HDR target. |
| `AfterTonemap` | `PostProcess::addPasses`, every view: after tonemapping, Oklab grading, FXAA and quantization. | The post output, encoded for `display` (sRGB in SDR, PQ in HDR10, linear scRGB). |

| `PassHooks` call | Meaning |
|---|---|
| `add(point, hook)` → id | `hook(PassHookContext&)` runs every frame at `point`, in the order hooks were added. |
| `remove(id)`, `clear()` | |
| `empty(point)`, `count(point)` | |
| `run(context)` | Run the hooks of `context.point` (`GpuScene` and `PostProcess` call it). |

| `PassHookContext` member | Meaning |
|---|---|
| `frame`, `view` | The frame (its `graph`, `renderer`, `frameIndex`, ...) and the `SceneView` being drawn. |
| `point` | Which point runs. |
| `color` | The image to change, in place: `storageReadWrite` in a compute pass, or a color attachment with `LoadOp::Load` in a graphics pass. |
| `depth`, `velocity` | The scene's depth (reverse-Z; read it) and motion (UV units). |
| `size`, `colorFormat` | Of `color`. |
| `display` | How `AfterTonemap`'s `color` is encoded. |
| `sceneGlobals` | Points of `GpuScene`: device address of the view's `SceneGlobals` (`iroha.scene`: camera, lights, shadows, fog) for the hook's shaders; read images through it in fragment shaders only. 0 elsewhere. |
| `copyColor(name)` → `GraphImage` | Add a pass that copies `color` into a new image (`Renderer::addBlitPass`), to sample while writing `color` (blurs, distortions). |

Hooks run while the graph is built, on the main thread; what they capture must outlive
them (remove them before it goes away). A hook that adds nothing costs nothing.

### Sandbox

`--custom-shaders` (or *Custom shaders* in the GUI) turns on
`apps/sandbox/shaders/sandbox/surface.slang` (toon bands on the pyramid, glowing stripes
that scroll on the painted blocks) and three hook passes of
`sandbox/hooks.slang`: depth outlines after the opaque scene, chromatic fringes before
tonemapping (reading `copyColor`), and a vignette after it.

## 28. Sound

`iroha/audio/audio.hpp` and `iroha/assets/sound.hpp`. The application owns one `Audio`
(`audio()`), which mixes on a thread of its own. A **sound** (`SoundHandle`) is the data; a
**voice** (`VoiceHandle`) is one playing instance of it. All methods are for the main thread.

```cpp
iroha::Audio& a = *audio();
shot_ = *a.load("shot.wav");                              // decoded into memory
song_ = *a.load("song.ogg", {.stream = true});            // read from disk while it plays

a.play(shot_, {.pitchVariation = 0.05f});                 // heard as it is
a.play(shot_, {.position = muzzle, .minDistance = 2.f});  // from a place in the world
music_ = a.play(song_, {.bus = iroha::AudioBus::Music, .loop = true, .fadeIn = 2.f});

// Cross-fade to another song:
a.stop(music_, 3.f);
music_ = a.play(other_, {.bus = iroha::AudioBus::Music, .loop = true, .fadeIn = 3.f});
```

`AudioConfig` (`ApplicationConfig::audio`):

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `true` | `false`: `audio()` is null. It is also null if the mixer could not start (an error is logged; the application runs on). |
| `device` | `true` | Play on the system's default device, following it when the user switches. Without a device everything runs silently (a warning is logged). `false`: call `mix()` for the samples. |
| `sampleRate` | 48000 | Of the mix. Other sounds are converted when loaded. |
| `maxVoices` | 128 | At once. Beyond it, the voice of lowest priority, then the quietest, gives way. |
| `masterVolume` | 1 | |

### Sounds

| Function | Notes |
|---|---|
| `load(path, {stream, name})` | WAV, FLAC, MP3 or Ogg Vorbis. `stream` reads the file while playing: for music and long ambience. Fails with `NotFound`, `IoError` or `ParseError`. |
| `create(SoundData, name)` | From samples of your own (1 or 2 channels, any rate; copied). |
| `destroy(sound)` | Stops its voices. |
| `valid(sound)`, `duration(sound)` | Seconds; 0 = unknown (some streamed files). |
| `assets::loadSound(path)`, `assets::decodeSound(bytes)` | Decode to a `SoundData{samples, channels, sampleRate}` on any thread, e.g. in the background, then `create` it on the main thread. |

In memory a sound takes 2 bytes per sample: about 100 KB per second in mono, 200 in stereo.

### Voices

`play(sound, SoundPlay)` returns a handle that may be ignored: a voice frees itself at its end.
It is invalid if the sound is, or if `maxVoices` more important voices play. Handles of ended
voices are safe to use; nothing happens.

| `SoundPlay` field | Default | Meaning |
|---|---|---|
| `bus` | `Effects` | `Effects`, `Music`, `Ambience`, `Speech` or `Interface`. |
| `volume`, `pitch` | 1 | Linear gain; playback speed (2 = an octave up). |
| `pitchVariation`, `volumeVariation` | 0 | Random differences, so that repeated sounds (footsteps, shots) do not sound the same. |
| `pan` | 0 | -1 to 1, for sounds without a position. |
| `loop`, `fadeIn`, `delay`, `startAt`, `paused` | off | Times in seconds. |
| `position` | none | World position. With one, the sound gets quieter with distance and comes from its direction; stereo is mixed down to one channel. |
| `minDistance`, `maxDistance`, `rolloff` | 1, 60, 1 | Full volume up to `minDistance` (make it the size of the source), nothing from `maxDistance` on, and in between about half per doubling of the distance (`rolloff` 1; less carries further). `Audio::distanceGain` is this curve. |
| `reverb` | 1 | Its share in the echo of the space (below). |
| `doppler` | 1 | How much its motion bends its pitch: 0 = not, 1 = as in nature. |
| `occlusion`, `occludable` | 0, `true` | Muffled by what stands in the way, 0 to 1; whether the occlusion query decides it. |
| `priority` | 0 | Higher ones are kept when voices run out. |
| `onFinished` | none | Called on the main thread (from `update`) when it has played to its end. Not when stopped. |

| Method | Notes |
|---|---|
| `stop(voice, fade)`, `stopAll(fade)`, `stopAll(bus, fade)` | Seconds; 0 fades just long enough (10 ms) not to click. |
| `playing(voice)` | True while paused, false from `stop` on. |
| `setPaused`, `setVolume(voice, v, seconds)`, `setPitch`, `setPan`, `setLoop`, `seek` | No clicks: gains follow within 10 ms. |
| `setPosition`, `setDistances` | Call `setPosition` each frame for what moves, or use a `SoundSource`. |
| `setOcclusion(voice, amount)`, `occlusion(voice)` | By hand; the occlusion query no longer counts for this voice. |
| `time(voice)`, `paused(voice)`, `audibility(voice)` | |

### Mix

| Method | Notes |
|---|---|
| `setListener({position, forward, up})` | Where the ears are. `Scene` does it (below). |
| `setMasterVolume`, `setBusVolume(bus, v)` | Linear. For an options slider, map its 0..1 to decibels: `decibelsToGain(40 * (x - 1))`, and 0 at 0. |
| `setBusPaused(bus, paused)` | Its voices wait where they are. For a pause menu, pause `Effects`, `Ambience` and `Speech`. |
| `setBusMuffle(bus, amount)` | Dull it, as if heard through a wall (0 to 1): the music behind a menu, a stunned player. |
| `setBusReverb(bus, amount)` | Its share in the echo. Default 1, but 0 for `Music` and `Interface`. |
| `setSuspended(suspended)` | Freeze everything. The application does it while it is minimized and `pauseWhenMinimized` is set. |
| `update(dt)` | The application calls it after `onRender`, every frame. |
| `mix(out)` | Without a device: the next samples, interleaved stereo. |
| `stats()` | `voices`, `sounds`, `soundBytes`, `stolen`, `peakLeft`, `peakRight`, `limiterGain`, `sampleRate`, `device`. |

A limiter at the end of the mix holds it below full scale when many loud sounds meet, instead
of letting it distort. If `limiterGain` is often well below 1, turn the sounds down.

Sound ignores `setTimeScale`: in slow motion, lower the pitch of your voices yourself.

### The world around the listener

```cpp
scene_->settings.reverb = iroha::ReverbSettings::forest();       // outside every zone
scene_->createReverbZone("great hall", {.reverb = iroha::ReverbSettings::hall(), .blendDistance = 2.f},
                         iroha::Transform{.position = center, .scale = {20.f, 8.f, 30.f}}); // its size in meters

audio()->setOcclusionQuery([this](const glm::vec3& sound, const glm::vec3& ears) {
    return myWorld_.rayHits(sound, ears) ? 0.8f : 0.f;           // your own ray cast
});
audio()->setOcclusionQuery(iroha::soundOcclusion(*physics_));    // or that of the engine's physics
audio()->setUnderwater(cameraIsUnderWater ? 1.f : 0.f);          // each frame
```

**Echo.** `ReverbSettings`: `level` (loudness of the echo next to the sound; 0 = none), `decay`
(seconds until it has died away, by 60 dB), `damping` (how much faster the high frequencies go:
0 = tiles, 1 = curtains) and `preDelay` (seconds, up to 0.2). Presets: `none`, `room`, `bathroom`,
`hall`, `cathedral`, `cave`, `tunnel`, `forest`. `mix(a, b, t)` blends two.

| `ReverbZone` field | Default | Meaning |
|---|---|---|
| `reverb` | `hall()` | |
| `shape` | `Box` | `Box` or `Ellipsoid`, of size 1 m at the entity: its scale is the size in meters. |
| `blendDistance` | 1 | Meters outside it over which it fades. |
| `priority` | 0 | Higher over lower; of equal ones, the smaller over the larger. |
| `enabled` | `true` | |

There is one echo at a time, that of the space the listener is in. Sounds far away have more echo
in them than near ones. `Scene::reverbAt(position)` is what a listener there would hear. Without
`Scene::setAudio`, set it yourself with `Audio::setReverb`; with it, the scene overwrites
that every update.

**Things in the way.** The engine does not know your walls. `setOcclusionQuery(query, perUpdate)`
asks you how much stands between a sound and the ears: 0 = nothing, 0.8 = a wall, 1 = a thick wall
all around. It is called on the main thread for voices with a position: when they start, and then in
turns, at most `perUpdate` (16) a frame. The changes are smoothed. Sounds behind something
get duller and quieter, their echo less so. Do not call `Audio` from inside the query.

| Method | Notes |
|---|---|
| `setUnderwater(amount)` | Dulls `Effects`, `Ambience` and `Speech`; music and interface stay clear. The application says when: compare the camera with the water's surface. |
| `setDoppler(factor)` | Scales the Doppler effect of everything (1 = as in nature, 0 = off). Speeds come from the positions of voices and listener, frame to frame. A jump of more than 100 m/s is a teleport and not heard; for something faster, set `pitch` yourself. |
| `setAirAbsorption(factor)` | How much the air dulls distant sounds (1 = as in nature, 0 = off). |

### Sound sources in a scene

```cpp
scene_->setAudio(audio());                                       // once
scene_->setSoundSource(fire, {.sound = crackle_, .bus = iroha::AudioBus::Ambience,
                              .minDistance = 1.5f, .maxDistance = 25.f});
```

| `Scene` method | Notes |
|---|---|
| `setAudio(audio)` | Let `update()` play the scene's sources and move the listener. |
| `setListener(entity)` | Who hears. Default: the active camera. |
| `setSoundSource(e, source)`, `removeSoundSource(e)`, `createSoundSource(name, source, transform, parent)` | |
| `setReverbZone(e, zone)`, `removeReverbZone(e)`, `createReverbZone(name, zone, transform, parent)` | See above. |
| `reverbAt(position)` | |

`SoundSource`: `sound`, `bus`, `volume`, `pitch`, `loop` (true), `playing` (true), `fade` (0.05 s),
`minDistance`, `maxDistance`, `rolloff`, `reverb`, `doppler`, `priority`. It follows the entity. Edit it with `patch`
or through the registry; set `playing` to start and stop it. One that does not loop turns
`playing` off at its end. Destroying the entity fades it out.

### The engine's own sounds

`iroha/audio/world_sounds.hpp`. `WorldSounds` plays splashes, streams, rivers, the sea, the wind,
footsteps and things knocking together where they happen and as loud as they are. It makes the sounds itself, so there is nothing
to load.

```cpp
sounds_ = std::move(*iroha::WorldSounds::create(*audio()));   // once; takes up to a second, 16 MB

// Each frame in onRender, after the addPasses of the water:
sounds_->from(*river_, riverTransform);                        // white water, and what falls into it
sounds_->from(*waterfall_);                                    // a WaterStream, where it lands
sounds_->from(*ocean_);                                        // the surf
sounds_->wind(scene_->settings.wind, view.time);
sounds_->walk(0, {.position = feet, .surface = iroha::StepSurface::Grass, .onGround = grounded});
sounds_->update(deltaTime);                                    // last
```

Call only what you have. What is not mentioned in a frame fades out, and everything does while
`deltaTime` is 0.

| Method | Notes |
|---|---|
| `from(shallowWater, transform)` | Its splashes (`WaterBody`s falling in, wading, coming out), and a brook, rapids or a roar by its white water. Include it for a pool without a current too: for the splashes. |
| `from(waterStream)` | A trickle, a pour or a waterfall, by the power of the fall. |
| `from(ocean)` | With a seabed (`Ocean::setSeabed`): surf along the shores near the listener, and single waves breaking there. Elsewhere open water. |
| `flow(id, points)` | A river of your own that is only a mesh: `WaterNoise{position, amount}` along it, in world space, every few meters. `amount` 1 = a brook over stones, 100 = rapids. |
| `fall(id, landing)` | A waterfall of your own: a `WaterStreamLanding` with `landing` true, `position`, `velocity`, `flow` (m³/s) and, if it is wide, `across`. |
| `wind(wind, time)` | With the time you give to `SceneView::time`, a gust is heard as it passes over the grass around you. |
| `walk(id, Walker)` | Someone on foot, every frame, with a number of its own: a step for each stride, and one on landing. `position` of the feet, `surface`, `onGround`, `stride` (0 = by the speed), `weight` (1 = a person). |
| `drive(id, physics, vehicle, alpha)` | The engine and tires of a [vehicle](#vehicles), every frame, with a number of its own: by revolutions, throttle, speed, surface and sliding, the size by its mass. `alpha` as given to `applyPhysics`. |
| `drive(id, Driving)` | The same for a vehicle of your own: `position`, `rpm` (0 = the engine is off, e.g. for an electric car or a cart), `throttle`, `speed`, `slide`, `surface`, `onGround`, `size` (1 = a car). |
| `step(Footstep)` | One step now, for example from an animation. Use this or `walk` for the same feet, not both. |
| `from(physics)` | Knocks, by what the two things are made of, how heavy they are and how fast they met. Call it after every step, in `onFixedUpdate`. Characters make none: use `walk`. |
| `impact(Impact)` | A knock of your own: `position`, `speed` (m/s), `mass` (kg), surfaces `a` and `b`. Of many in one frame, the six loudest are heard. |
| `splash(WaterSplash)` | A splash of your own. |
| `setSounds(kind, handles)`, `resetSounds(kind)`, `sounds(kind)` | Your recordings in place of a built-in sound, one or several (a random one plays each time). An empty list silences it. The sounds stay yours: put the built-in one back before you destroy them. |
| `clear()` | Fade out all loops, e.g. when changing the level. |
| `stats()` | `loops`, `splashes`, `breakers`, `steps`, `impacts`, `gust`. |

`WorldSoundSettings` (`settings`): volumes `splashes`, `water`, `sea`, `wind`, `footsteps`, `impacts`, `engines`, `tires` (1);
`leaves` (0): how many leaves around the listener the wind can rustle, 1 = in a forest; `shelter`
(0): 1 = behind closed doors, where the wind is dull and quiet; `reach` (1): how far sounds carry.

`StepSurface`: `Grass`, `Dirt`, `Sand`, `Gravel`, `Stone`, `Wood`, `Metal`, `Snow`, `Water`.
`NaturalSound` lists all kinds. `synthesizeSound(kind, variation)` returns the samples of one, for a
`SoundSource` of your own or to save.

Loops play on the `Ambience` bus, engines, tires and the rest on `Effects`; echo, muffling by walls and the
underwater effect apply as to any sound (for the wind it is `shelter` instead of the occlusion
query).

What they are made from is there for your own use too: `ShallowWater::noise()` (where the water is
loud) and `windAt(wind, xz, time)` (the gust and the direction of the wind at a point, as vegetation
feels it: for sails, smoke or cloth).

Limits: output is stereo (on a surround system, the front speakers); sounds in front and behind
differ only as the head turns; one echo at a time, without the shape of the room (no single
echoes from a far wall); sound does not bend around corners or come through a door by itself.

## 29. Physics

`iroha/physics/physics.hpp`. `Physics` is a world of rigid bodies: they fall, collide, stack, slide,
hang on joints and float; characters walk among them, and rays ask what is where. Units are meters,
kilograms, seconds and newtons, Y is up. It knows nothing of the renderer and works alone; with a
`Scene` it moves the entities.

```cpp
std::unique_ptr<iroha::Physics> physics_;

bool onInit() override {
    physics_ = std::move(*iroha::Physics::create());
    scene_->setPhysics(physics_.get());

    // The ground: the level's own triangles. It never moves.
    const auto level = *iroha::assets::loadGltf("level.glb");
    scene_->setRigidBody(levelEntity_, {.shapes = {iroha::PhysicsShape::of(*physics_->createMesh(level))}});

    // A crate that falls. Without shapes it is a box around the entity's mesh.
    scene_->setRigidBody(crate_, {.type = iroha::BodyType::Dynamic, .density = 500.f, .surface = iroha::StepSurface::Wood});

    scene_->setCharacter(player_, {.radius = 0.3f, .height = 1.8f});
    return true;
}

void onFixedUpdate(iroha::f64 dt) override {
    scene_->characterInput(player_)->velocity = wantedVelocity_;     // m/s
    scene_->stepPhysics(static_cast<iroha::f32>(dt));
    sounds_->from(*physics_);                                         // knocks (WorldSounds)
}

void onRender(iroha::FrameContext& f) override {
    scene_->applyPhysics(static_cast<iroha::f32>(time().interpolationAlpha)); // smooth at any frame rate
    scene_->update();
    // ...
}

void onShutdown() override {
    scene_->setPhysics(nullptr);   // before either of them goes
    physics_.reset();
}
```

Everything is for the main thread, except `createHull`, `createMesh` and `createHeightField`, which
any thread may call (a loading thread, for a large level). `step` uses threads of its own. The same
calls give the same result every time, whatever the number of threads (on the same build).

`Physics::create` fails with `Unsupported` on a processor without AVX2. `PhysicsConfig`:

| Field | Default | Meaning |
|---|---|---|
| `gravity` | 0, -9.81, 0 | m/s² |
| `maxBodies` | 16384 | `createBody` fails beyond. |
| `maxContacts` | 16384 | Pairs that touch at once; more are missed, with a warning. |
| `threads` | -1 | For `step`, besides the caller's. -1 = one per processor less one, at most 7. |

### Shapes

A body is made of one or more `PhysicsShape`s, each with a `position` and `rotation` in the body:

| Shape | For |
|---|---|
| `box(halfExtents)`, `ball(radius)`, `capsule(radius, halfHeight)`, `cylinder(radius, halfHeight)` | The fastest; use them where they fit. A capsule's half height is without its round ends. |
| `of(createHull(points))` | Anything that moves and is neither: the tightest solid without dents around the points. Several hulls make a body with dents. |
| `of(createMesh(vertices, indices, surfaces))`, `of(createMesh(meshData))`, `of(createMesh(modelData))` | Buildings, rocks, caves: the triangles as they are, solid from their front. Not for `Dynamic` bodies. `surfaces` has one `StepSurface` per triangle. |
| `of(createHeightField(desc))` | Terrain: much smaller and faster than the same ground as a mesh. |

A geometry handle can be used for any number of bodies. `destroyGeometry` lets go of it; bodies
made with it keep it. `HeightFieldDesc` has `heights` (`size.x * size.y`, x fastest, NaN = a hole),
`size`, `spacing` (meters) and `surfaces` (one per square). The grid lies around the origin: sample
(x, z) is at `((x - (size.x - 1) / 2) * spacing.x, height, (z - (size.y - 1) / 2) * spacing.y)`.

For complex buildings, collide with a simple mesh of the same outline rather than with every
ornament: it is faster, and characters do not catch on details.

### Bodies

`BodyDesc`:

| Field | Default | Meaning |
|---|---|---|
| `type` | `Static` | `Static` never moves, `Kinematic` is moved by you and pushes others (lifts, doors), `Dynamic` is moved by forces. |
| `shapes` | | See above. |
| `position`, `rotation`, `scale` | | With a `Scene`, the entity's. |
| `velocity`, `angularVelocity` | 0 | m/s, rad/s |
| `mass` | 0 | kg; 0 = volume x `density` |
| `density` | 500 | kg/m³: wood 500, water 1000, stone 2500, steel 7800. Below 1000 it floats. |
| `massOffset` | 0 | m: moves the center of mass from where the shapes have it. Lower = harder to tip over |
| `friction` | 0.5 | 0 = ice, 1 = rubber |
| `bounce` | 0.1 | 0 = lands dead, 1 = comes back up all the way |
| `linearDamping`, `angularDamping` | 0.05 | Share of the speed lost per second. |
| `gravityFactor` | 1 | |
| `layer` | 0 | 0 to 15. `setLayersCollide(a, b, false)` lets two layers pass through each other. |
| `sensor` | false | Notices what enters, and stops nothing. |
| `continuous` | false | For small fast things (bullets), which would otherwise pass through thin walls between two steps. |
| `canSleep` | true | Rests when it lies still, and costs nothing until something touches it. |
| `lockRotation` | false | Never turns. |
| `surface` | `Stone` | A `StepSurface`, for steps and knocks. |
| `userData` | 0 | Yours. With a `Scene`, taken by the entity: use `Scene::entityOf`. |

| Method | Notes |
|---|---|
| `createBody(desc)`, `destroyBody(b)`, `valid(b)` | Destroying it takes its joints along. |
| `pose(b, alpha = 1)`, `setPose(b, pose)` | `alpha` between the last two steps. `setPose` puts it there at once and wakes it. |
| `moveTo(b, pose)` | Kinematic: be there after the next step, carrying and pushing what is in the way. |
| `velocity`, `angularVelocity`, `velocityAt(b, point)`, `setVelocity`, `setAngularVelocity` | A kinematic body goes on at the velocity it is given. |
| `addForce(b, newtons[, point])`, `addTorque` | For the next step: call them every step for a lasting force. |
| `addImpulse(b, kgMetersPerSecond[, point])` | A knock: explosions, shots. |
| `applyBuoyancy(b, FluidPlane, dt)` | Lift and drag of a fluid of your own, by how much of the body is under its surface. For the engine's water use `WaterPhysics`. |
| `mass`, `volume`, `centerOfMass`, `active`, `bounds`, `localBounds`, `type`, `surface`, `shapes` | |
| `setCollide(a, b, collide)` | Whether these two bodies collide, whatever their layers say. One may be a character's. |
| `wake`, `setType`, `setLayer`, `setFriction`, `setBounce`, `setGravityFactor`, `setScale`, `setUserData` | `setType(b, Kinematic)` while the player carries it, then back. |

### Bodies in a scene

| Method of `Scene` | Notes |
|---|---|
| `setPhysics(physics)` | It must outlive the scene, or be taken away with `nullptr` first. |
| `setRigidBody(entity, desc)`, `removeRigidBody(entity)` | Position, rotation and scale come from the entity. The body exists from the next `stepPhysics` on. |
| `body(entity)`, `entityOf(body)` | From one to the other: for forces and joints, for contacts and ray hits. |
| `stepPhysics(dt)` | From `onFixedUpdate`: brings what you moved to the physics, and steps it. |
| `applyPhysics(alpha)` | Once per frame before `update()`: moves the entities. |

A `Dynamic` entity goes where the physics puts it; setting its transform puts it somewhere else at
once. A `Static` or `Kinematic` one goes where you put it: move a lift with `setPosition` in
`onFixedUpdate`, and it carries what stands on it. Children follow their entity as always. Clips that
move a `Kinematic` entity work too, but move it in `onFixedUpdate` for an even speed.

### Contacts and sensors

After each step, `contacts()` lists the pairs that began (`began`) or ceased to touch:
`Contact{began, sensor, a, b, position, normal, speed, mass, surfaceA, surfaceB}`. `speed` is how
fast they met, for damage and sounds. It holds one step only, so read it in `onFixedUpdate`.

A `Contact` tells only of the first touch of two bodies. For every blow, also between bodies that touch already, `watchBlows(body, true)` and read
`blows()` after each step: `Blow{body, other, position, normal, speed, mass, slide, radius, surface}`, one for each place that is struck (from 0.5 m/s)
or scraped along (from 1.5 m/s). `mass` is what stops there, so `impulse()` is how hard it was. [Damage](#damage) is made of these.
Falling asleep is not parting. `touching(body)` is who touches it now, `touching(a, b)` whether
two do.

```cpp
for (const iroha::Contact& c : physics_->contacts()) {
    if (c.began && c.sensor && scene_->entityOf(c.a) == goal_) win(scene_->entityOf(c.b));
}
```

A `Static` sensor notices what moves; it does not notice other static bodies.

### Joints

`createJoint(JointDesc)` ties body `a` to body `b`, or to the world if `b` is left out, as they
stand now, at `anchor` (in the world):

| `type` | |
|---|---|
| `Fixed` | Glued together. |
| `Point` | A ball in a socket: chains, pendulums. |
| `Hinge` | Turns about `axis`: doors, wheels. `min` and `max` in radians. |
| `Slider` | Moves along `axis`: drawers, lifts. `min` and `max` in meters. |
| `Distance` | Keeps `anchor` on `a` and `anchorB` on `b` between `min` and `max` meters apart: ropes (`min` 0), rods. |
| `Cone` | Swings up to `coneAngle` from `axis` and twists between `min` and `max`: shoulders. |

Further fields: `springFrequency` (0 = hard stops) and `springDamping` soften the limits; `friction`;
`breakForce` (N): pulled harder it gives way, and `valid(joint)` turns false; `collide`: whether the
two still collide with each other.

`setMotorSpeed(joint, speed, strength)` drives a hinge or slider, and brakes it with speed 0.
`setMotorTarget(joint, value, strength, frequency, damping)` pulls it to a place like a spring: a
door that falls shut. `motorOff(joint)`. `jointValue(joint)` is where it is now. A joint that weighs
much less than what hangs on it stretches a little: keep neighbors within a factor of about 100, or raise
`JointDesc::iterations` (20 for a chain of ten).

`setMotorTarget(joint, rotation, strength, give, time)` is a muscle, for `Cone` and `Hinge`: it turns `a` to where its
rotation is that of `b` times `rotation`, with at most `strength` N·m, which it reaches when `give` radians off, in about
`time` seconds. `friction` works for `Cone` too.

### Characters

Someone on foot is not a rolling body but an upright capsule that goes where you say. It climbs
steps up to `stepHeight`, walks slopes up to `maxSlope` as fast as on the level, slides along walls
and down what is too steep, rides on what moves under it, and pushes things aside.

`CharacterDesc`: `radius` (0.3), `height` (1.8), `maxSlope` (50 degrees, in radians), `stepHeight`
(0.35), `mass` (75), `strength` (400 N, for pushing), `acceleration` (40 m/s²), `airAcceleration` (8),
`layer`.

`CharacterInput` holds until you change it: `velocity` (wanted, m/s, in the world), `jump` (take-off
speed; 4.5 = a meter high; used up by the jump) and `floating` (no gravity, and `velocity.y` counts:
swimming, ladders).

`CharacterState` (`state(character, alpha)`): `position` (feet), `velocity` as it really moved,
`height`, `onGround`, `sliding`, `groundNormal`, `groundVelocity`, `ground` (the body), `surface` (of
the ground, for `WorldSounds::walk`) and `body`.

With a `Scene`: `setCharacter(entity, desc)`, and `characterInput(entity)` to steer it. The entity's
position is that of the feet; its rotation is yours. Without: `createCharacter`, `setInput`,
`setPosition`, `destroyCharacter`. `setVelocity` throws it. `setHeight` ducks, and returns false when there
is no room to stand up.

Others meet a character through its `body`: it is in `contacts()` and ray hits, and
`characterOf(body)` tells it from things. Give it as `QueryFilter::ignore` to a ray that starts inside.
What is lighter than the character and flies at it bounces off; what is heavier, like a car, pushes it out of the
way and goes on. Both are in `contacts()`, with the speed at which they met: enough to decide who falls (see below).

### Ragdolls

A model with bones can go limp: shot, hit by a car, fallen off a roof. Its bones become bodies with joints between them that bend
as far as a person's, and later it gets up again.

```cpp
const iroha::Entity npc = scene_->instantiate(model, {.position = start});
scene_->setCharacter(npc, {});
scene_->setRagdoll(npc, {.mass = 75.f});            // measured from its skeleton and skin

// In onFixedUpdate, after stepPhysics:
for (const iroha::Contact& c : physics_->contacts()) {
    if (!c.began || c.speed < 5.f || c.mass < 3.f || scene_->entityOf(c.b) != npc) continue;   // and the same for c.a
    scene_->goLimp(npc);                             // falls with the speed it had
    physics_->addImpulse(scene_->ragdollBody(npc, "head"), 5.f * c.speed * c.normal);
}
const iroha::RagdollState s = scene_->ragdollState(npc);
if (s.whole && s.still > 1.5f) scene_->recover(npc, 0.8f);                                      // up again
```

| Method of `Scene` | Notes |
|---|---|
| `setRagdoll(entity, desc)`, `removeRagdoll(entity)` | `entity`: the one `instantiate` returned. False, with a log, if it has no bones. |
| `measureRagdoll(entity, desc)` | A `RagdollDesc` with its `parts` filled in, to look at, change, and give to `setRagdoll`; also for other instances. |
| `goLimp(entity, {bone, muscles, velocity, off})` | At once: `ragdollBody` is valid when it returns, for impulses and joints. `bone`: only this one and what is below it, while the rest goes on: a shot arm. `off`: an entity it does not collide with, e.g. the motorcycle it is thrown from. |
| `recover(entity, seconds)` | Blends from how it lies into what the `Animator` plays. |
| `ragdollState(entity)` | `limp` (some of it), `whole` (all of it), `recovering`, `still` (seconds since it came to rest), `position` (of the hips), `upright`, `faceUp`, `facing` (where it will look when up). |
| `ragdollBody(entity, bone)`, `ragdollBodies(entity)` | Of a bone, by default the hips. A bone without a body of its own, like a finger, stands for the part it belongs to. |
| `boneOf(body)` | The bone entity; `entityOf(body)` is the model. For ray hits and contacts. |

While all of it is limp, the entity stays on the ground below the hips, so what follows it still finds it; its
`CharacterController` has no capsule, and gets one back when it recovers. `body(entity)` is that of the hips. The entity should have a
`CharacterController` or no body of its own, not a `RigidBody`.

**Muscles.** With `muscles` above 0 the joints turn toward the pose that the `Animator` plays (or that you set on the bones):
about 0.15 falls less like a sack, 1 holds an arm out, 0 is limp. Play a clip of flailing arms for a long fall. Change
`registry().get<Ragdoll>(entity).muscles` at any time, for example down to 0 as someone faints.

**Getting up.** `recover` turns the entity the way it lies and blends the bones. For a clip of getting up, start it right before
`recover`, from the back or the belly by `faceUp`, and blend for 0.3 s or so.

**Aiming.** With `desc.solid = true` the bones have bodies all the time, that follow the animation: a ray then tells the
head from a leg. Put them on a `layer` of their own, and leave the layer of the character's capsule out of the ray's `layers`.

`RagdollDesc`, beside `parts`:

| Field | Default | Meaning |
|---|---|---|
| `mass`, `density` | 0, 985 | kg in all; 0 = by volume. |
| `forward` | +Z | Which way the model looks: which way knees and elbows bend. |
| `stiffness` | 1 | Friction in the joints: 0 = a string puppet, 3 = a stiff doll. |
| `friction`, `bounce`, `layer`, `surface` | 0.6, 0, 0, Dirt | Of its bodies. `surface`: the sound as it lands. |
| `solid` | false | Bodies while animated, too. |

`RagdollPart`: `bone` and `parent` (names; parents first), `shapes` (in the bone's space), `mass`, `joint` (`Ball`, `Hinge`, `Fixed`),
`middle` (the bone's rotation in its parent's, from which the limits count), `axis`, `swing`, `min`, `max`.

How it measures: bones are recognized by the usual names (Mixamo, Blender, Unreal, VRM: hips or pelvis, spine or chest, neck, head,
upper and lower arms and legs, hands, feet); fingers, toes and twist bones belong to the part above them. A bone with another
name gets a body if it is larger than an eighth of the model, with a ball joint: tails, wings, animals. Shapes
enclose the skin that moves mostly with the bone, or, for a model of rigid pieces, its meshes. **A limb bends the wrong way?** Check
`forward`. **Something odd?** The "outlines of what collides" in the sandbox show the shapes; change `parts`.

Limits: limbs do not stretch, so a part that is torn at hard is drawn a little beside its body; no tearing
off; a scale changed while limp is not followed. A person costs up to 0.1 ms a step while falling and nothing while lying still.

### Vehicles

Cars, trucks, motorcycles: a Dynamic body that is the chassis, and wheels that feel the ground below it, with springs,
an engine, a gearbox and tires.

```cpp
const iroha::Entity car = scene_->instantiate(carModel, {.position = start});
scene_->setRigidBody(car, {.type = iroha::BodyType::Dynamic,
                           .shapes = {iroha::PhysicsShape::box({0.85f, 0.3f, 2.f}, {0.f, 0.65f, 0.f})}, // without the wheels
                           .mass = 1200.f, .massOffset = {0.f, -0.25f, 0.f}});
iroha::VehicleDesc desc;
desc.forward = {0.f, 0.f, 1.f};                                 // this model looks along +Z
std::vector<iroha::Entity> wheels;
for (const char* name : {"wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"}) {
    const iroha::Entity e = findBelow(car, name);               // your search through scene_->children()
    iroha::WheelDesc w = scene_->measureWheel(car, e);          // position, radius and width from its mesh
    const bool front = name[6] == 'f';
    w.steer = front ? 0.6f : 0.f;                               // radians at full lock
    w.drive = front ? 0.f : 1.f;                                // rear-wheel drive
    w.handBrake = front ? 0.f : 1.f;
    desc.wheels.push_back(w);
    wheels.push_back(e);
}
scene_->setVehicle(car, desc, wheels);

// Whenever the driver changes something (a player, or an NPC's code):
*scene_->vehicleInput(car) = {.throttle = 1.f, .steer = -0.3f};

// Each frame, for engine and tires:
sounds_->drive(0, *physics_, scene_->vehicle(car), alpha);
```

| Method of `Scene` | Notes |
|---|---|
| `setVehicle(entity, desc, wheels)`, `removeVehicle(entity)` | Made by the next `stepPhysics`. `wheels`: the entities that show them, in the order of `desc.wheels`, anywhere below the entity and standing as at rest; `applyPhysics` steers, rolls and springs them. `kNullEntity`: nothing to show. |
| `vehicleInput(entity)` | What the driver does. Holds until changed. nullptr if it is no vehicle. |
| `vehicle(entity)` | Its `VehicleHandle` for the methods below. |
| `measureWheel(vehicle, wheel)` | A `WheelDesc` with `position`, `radius` and `width` from the meshes of an entity. |

Without a scene: `createVehicle(body, desc)`, `destroyVehicle`, `setInput`, `bodyOf`, `vehicleOf(body)`, `description`.

`VehicleInput`: `throttle` (-1 to 1; below 0 it brakes while it rolls ahead, then drives back), `steer`
(-1 left, 1 right), `brake`, `handBrake` (0 to 1), `gear` (empty = automatic; -1 reverse, 0 neutral, 1 first ...).

`state(vehicle)`: `speed` (m/s ahead), `rpm`, `gear`, `shifting`, `throttle`, `brake` (for the brake lights), `steer`,
`wheelsOnGround`, `slide`. `wheel(vehicle, index, alpha)`: `pose` in the body, `steer`, `spin`, `onGround`,
`ground`, `contact`, `normal`, `surface`, `load` (N), `slide` (m/s: skid marks, dust and smoke from 2 or so), `sink` (m).

`WheelDesc`:

| Field | Default | Meaning |
|---|---|---|
| `position` | | Its center when the vehicle stands still: where the model shows it. The springs are set so that it does. |
| `radius`, `width` | 0.35, 0.22 | m |
| `drive` | 0 | Its part of the engine's force. All 1 = four-wheel drive. |
| `steer` | 0 | Radians at full lock; below 0 = the other way, for steered rear axles. The inner wheel turns further by itself. |
| `brake`, `handBrake` | 1, 0 | Its part of `VehicleDesc::brake` and `handBrake`. |
| `grip` | 1 | Slicks 1.4, worn tires 0.7. |
| `springFrequency`, `springDamping` | 1.6, 0.5 | Bounces per second (1.2 soft, 3 a race car); 1 = no bouncing after a bump. |
| `travelUp`, `travelDown` | 0.12 | m it can move from where it is at rest. More for off-road. |
| `suspension` | -Y | The way it goes down: slanted for the fork of a motorcycle. |
| `mass` | 20 | kg, for how fast it spins up. |

`VehicleDesc`, beside `wheels`:

| Field | Default | Meaning |
|---|---|---|
| `forward` | -Z | X or Z of the body. |
| `torque` | 250 | N·m, the engine at its best. A small car 120, a truck 1100, a motorcycle 70. |
| `idleRpm`, `maxRpm` | 900, 6500 | |
| `gears`, `reverseGear`, `finalDrive` | 3.6 to 0.8, 3.4, 3.7 | Turns of the engine per turn of the axle, and of the axle per turn of the wheel. One gear = electric. |
| `shiftUpRpm`, `shiftDownRpm`, `shiftTime` | 0, 0, 0.25 | Of the automatic gearbox: 0 = 80 % and 35 % of `maxRpm`; s without drive. |
| `brake`, `handBrake` | 9, 6 | m/s², if the tires hold. |
| `antiRoll` | 0.4 | Stiffness against leaning in corners, as a part of the springs'. |
| `drag`, `downforce` | 0.4, 0 | N per (m/s)². `drag` replaces the body's `linearDamping`. |
| `steerTime` | 0.3 | s from straight ahead to full lock. |
| `steerAssist`, `antiLock`, `antiSpin`, `antiSkid` | true | Steer only as far as the tires follow; brakes that do not lock; no spinning wheels; a tail that is caught. All off = a car for experts, that spins easily. |
| `hold` | true | Stands still when nobody drives, also on a slope. |
| `leans`, `maxLean` | false, 0.8 | A motorcycle: keeps its balance and leans into corners. For two wheels, one behind the other. |
| `surfaceGrip` | | Per `StepSurface`, as a part of that on dry stone. `defaultSurfaceGrip()`: snow is slippery, gravel loose. |
| `surfaceSink` | 0 | Per `StepSurface`: meters a wheel sinks in under its part of the weight, more under more. The vehicle stands lower and rolls harder. `VehicleDesc::softGround()`: 7 cm in snow, 4.5 in sand, 2 in dirt. |

Rain, for example, is `for (auto& g : desc.surfaceGrip) g *= 0.7f`; to change a desc, set the vehicle again
(it keeps its speed). `BodyDesc::friction` of the ground counts too: 0.5, the default, is neutral.

**It tips over?** Lower its center of mass with `massOffset`. **It is sluggish?** More `torque`, or larger `gears`. **It
drifts too little?** `antiSkid = false`, or less `grip` on the rear wheels.

A trailer is a vehicle whose wheels have no `drive`, joined to the truck with a `Point` joint; set its `hold` to
false and pass it the truck's `state().brake`. The sandbox's `--vehicles` has one.

An NPC drives with the same input. A simple driver steers toward a point ahead on the road:

```cpp
const glm::vec3 to = glm::inverse(car.rotation) * (pointAhead - car.position);          // forward = -Z
const float curve = 2.f * to.x / (to.x * to.x + to.z * to.z);                           // 1 / radius
input.steer = std::clamp(std::atan(curve * wheelBase) / fullLock, -1.f, 1.f);
input.throttle = speed < wanted ? 0.7f : 0.f;
```

**Lamps.** Name the parts of the model that light up, and switch them:

```cpp
scene_->setVehicleLights(car, {{.kind = iroha::VehicleLampKind::Head, .entity = headLeft, .castShadows = true},
                               {.kind = iroha::VehicleLampKind::Tail, .entity = tailLeft},
                               {.kind = iroha::VehicleLampKind::Left, .entity = indicatorLeft}});
iroha::VehicleLights& lights = *scene_->vehicleLights(car);
lights.on = night;                                           // head and tail lamps; highBeam, too
lights.indicator = iroha::VehicleIndicator::Hazard;
```

Tail lamps brighten with the brakes and `Reverse` lamps follow the gear by themselves. A lamp's meshes get a copy of their material that
glows, and a spot light in front of them. `VehicleLamp`: `kind`, `entity` or `position` (gives light, nothing glows), `color`, `glow` (emissive
strength), `intensity` (candela; 0 = glows only, which is free), `castShadows`, `broken`. What is below 0 is as usual for the kind. In a
crowd of cars give only the near ones an `intensity`. The indicators blink by the physics' time.

**Skid marks, tracks, smoke, dust**: see [Ground effects](#ground-effects). **Dents and breakdowns**: see [Damage](#damage).

**Broken by hand.** `Physics::setCondition(vehicle, {.engine = 0.5f, .wheels = {{.air = 0.f}, {.bent = 0.1f}, {.lost = true}}})`: a weak engine
(0 = dead, or out of fuel), a flat tire, a wheel that points 0.1 rad to the right, and one that is gone. It holds until changed; `condition(vehicle)`
reads it. An entity with `Damage` sets this itself, so do not do both.

Limits: no tracks (tanks); wheels push what they stand on, but things that lie on the ground are met by the chassis or driven over, not
squeezed. `contacts()` tells of the chassis only.

### Trains

Rails, switches and everything that runs on them: trains, trams, subways, minecarts, roller coasters. A `Railway` holds them; cars are not
balanced on their wheels but go along the track, so long and heavy trains run smoothly on tracks of any form.

```cpp
railway_ = iroha::Railway::create(physics_.get());
scene_->setRailway(railway_.get());                             // after setPhysics; stepPhysics steps it from now on

iroha::RailPath path(start, 0.f);                               // heading 0 = toward -Z
path.straight(300.f).turn(200.f, glm::pi<f32>()).straight(300.f).turn(200.f, glm::pi<f32>()); // angle above 0 = left
const iroha::TrackHandle oval = *railway_->addTrack({.name = "oval", .points = path.points(), .loop = true, .cantSpeed = 25.f});
scene_->createTrack("oval", oval, {.rails = steel, .sleepers = wood, .bed = gravel}); // rails, sleepers and ballast to see and to walk on

const iroha::Entity loco = scene_->instantiate(locoModel, {});
scene_->setRigidBody(loco, {.type = iroha::BodyType::Kinematic, .shapes = {iroha::PhysicsShape::box({1.4f, 1.6f, 9.f}, {0.f, 2.2f, 0.f})}});
iroha::RailCarDesc desc = scene_->measureRailCar(loco, wheels); // length, width, bogies, wheels from the meshes
desc.mass = 80000.f;
desc.power = 2e6f;                                              // W, and
desc.force = 2.5e5f;                                            // N at most: cars that are pulled have neither
scene_->setRailCar(loco, desc, {oval, 60.f}, {.bogies = bogies, .wheels = wheels}); // 60 m from the start of the track

iroha::RailInput& driver = *scene_->railInput(loco);            // holds until changed; the whole train obeys
driver = {.on = true, .speed = 15.f};                           // keep 15 m/s, or .throttle and .brake by hand
```

**Tracks** (`TrackDesc`). `points`: a smooth curve is laid through them, on top of the rails. `RailPath` makes them from `straight`, `turn(radius, angle)`,
`grade(rise)` (0.02 = 2 m up in 100) and `ease(length)`, over which curves begin and end; or take them from your editor or your terrain. `loop`.
`startDirection` and `endDirection` (from `Railway::direction(tip)`) go on straight from another track. `gauge` (1.435).
`cantSpeed`: curves are banked so that nobody is pushed aside at this speed, up to `maxCant`; `cants` or `ups`, one per point, bank by hand, up to loops
and corkscrews. `roughness` (1): how much cars shake. `stop`: `Buffers` at ends that lead nowhere, or `Open`.

| `Railway` | |
|---|---|
| `addTrack`, `removeTrack`, `findTrack(name)`, `tracks()`, `length`, `description` | |
| `sample(track, distance)` | `position` (midway between the tops of the rails), `direction`, `up`, `curvature`: also for signs, masts and cameras along the line. |
| `nearest(point, reach)`, `along(place, distance)` | The place on the rails near a point; the one so many meters on, through switches as they are set. |
| `connect(tip, tip)`, `disconnect` | A `TrackTip` is `{track, end}` (`end = false`: its start). False if they are more than 0.5 m or 10 degrees apart. |
| `split(track, at)` | Cut it in two, to put a switch there. A loop opens instead. |
| `addSwitch(stem, branches, name)` | 2 or more tracks that begin where `stem` ends. `setSwitch(s, branch)` moves it (false while a car stands on it), `branch`, `occupied`. From the wrong branch a train pushes it over (`SwitchForced`). |
| `addCar(desc, place, body)`, `removeCar`, `place`, `setMass`, `addForce`, `setSpeed`, `derail` | Without a Scene. `place` also puts a derailed car back. |
| `setInput`, `state(car)`, `pose(car, alpha)`, `bogie`, `wheelAngle` | See `RailInput` and `RailCarState`: speed, acceleration, what engine and brakes do, slip of the wheels, `side` (m/s² a passenger feels), pulls in the couplers, place, neighbors. |
| `train(car)`, `driver(car)` | All cars coupled to it, from front to rear. |
| `couple(car, front, reach)`, `uncouple(car, front, brake)` | Cars also couple by themselves when they touch gently. The part without a driver brakes, or rolls on if `brake` is false. |
| `events()` | Since the last step: `Coupled`, `Uncoupled`, `CouplerBroke`, `Bumped`, `Collided`, `Derailed`, `Obstacle`, `SwitchForced`, with cars, place and speed. Read them in `onFixedUpdate`. |

**Cars** (`RailCarDesc`). Size: `length` (coupler to coupler), `width`, `middle`, `forward`, `rail` (height of the rails in the model), `bogies` (where it stands on the
rails, front to rear; axles if it has none), `wheelRadius`: `measureRailCar` finds them. Weight: `mass`, `centerHeight` (high ones tip over sooner). Engine:
`power`, `force`, `maxSpeed`, `throttleTime`, `driven` (part of the weight on driven wheels). Brakes: `brake` (m/s²), `brakeTime`,
`brakeDelay` (seconds later than the car before it, as with air brakes; 0 = all at once). Running: `rolling`, `drag`. Couplers: `slack` (0.02 m; 0.1 clanks), `strength`,
`autoCouple`. Body: `sway`, `swayFrequency`, `tilt` (tilting trains), `clamped` (roller coasters: cannot leave the rails). New cars stand with their brakes on until
someone drives.

**Driving** (`RailInput`): `on`, `throttle` (-1 to 1), `brake`, `engineBrake`, `emergency`, `sand` (grip in the wet), `speed` (keep it). With several drivers in a train the
first one counts, and all engines of the train pull.

**`Railway::settings`**: `adhesion` (dry 0.3, wet 0.18, leaves 0.08: heavy trains start slowly and brake long in the rain), `antiSlip`, `derail`, `coupleSpeed` (2.5 m/s),
`crashSpeed` (7), `bufferSpeed` (4), `derailBlow` (2.5).

**Accidents.** Too fast in a curve, hit hard, or through the buffers, a car leaves the rails, becomes a `Dynamic` body and tumbles. `settings.derail = false`, or `clamped`
for a car, prevents it. With [`Damage`](#damage) on the car it gets dents, too.

**What it looks like.** `createTrack` makes entities in pieces of 40 m, for culling, and the blades of switches, which move. Make the switches first. Steep or odd ground:
the ballast goes `mesh.bedDepth` down. `mesh` (`TrackMeshDesc`) has the sizes, and `sleepers = false` or `bed = false` leave them out (rails in a street). `solid = false`: nothing
to walk on. `buildTrackMeshes` gives you the `MeshData` instead, on any thread. Bogies turn with the track under them, wheels roll.

**Passengers.** Trains are moving ground: characters stand and walk in them, and bodies ride along.

**Cost.** 200 cars in 10 trains take about 1.5 ms a step in a Debug build, on one thread. Call from the main thread.

Limits: a train on the rails is moved, not pushed, so it does not notice static things on the track (a wall, terrain): keep them clear. Dynamic bodies it hits slow it down. Derailed
cars are not held together by their couplers. Cars without a body never derail. Only the ballast is solid, not the rails. Tracks may cross on the level, and trains
that meet there collide, but the rails drawn have no gaps for it; no turntables. No sounds, signals or timetables yet.

### Damage

Crashes dent the model, loosen and tear off its parts, break glass and lamps, and wreck wheels and engine. For anything with a `Dynamic` body:

```cpp
scene_->setDentable(car, *modelData);      // what was uploaded, still in memory: every mesh of the model can bend
scene_->setDamage(car, {.parts = {
    {.entity = door, .mass = 25.f, .hinge = {0.9f, 0.8f, -0.5f}, .axis = {0.f, 1.f, 0.f}},      // meters in the car's space
    {.entity = bumper, .toughness = 0.8f, .mass = 8.f},
    {.entity = windscreen, .kind = iroha::DamagePartKind::Glass}}});

scene_->repair(car);                       // as new
scene_->hitDamage(car, point, direction, 0.2f, 0.5f);   // an explosion, a hammer: 0.2 m deep, 0.5 m wide
```

`stepPhysics` does the rest. Order does not matter, as long as the car has its body when it is first stepped. `setDamage` again starts afresh with
other values. `removeDamage` repairs and stops. `destroyEntity(car)` takes along what fell off.

| `DamageDesc` | Default | |
|---|---|---|
| `toughness` | 1 | 2 = everything takes twice as much. A car hits a wall at 50 km/h and is pushed in by 0.35 m or so. |
| `yield` | 1.5 | m/s: softer blows do nothing. Light things count less: a crate of 13 kg does nothing to a car at 50 km/h. |
| `maxDent` | 0.35 | m the surface moves at most. Keep it below what lies behind it. |
| `detail` | 0.09 | m: longer edges are divided at the first dent, so that a flat door can bend. Smaller = finer and heavier. |
| `parts` | | See below. |
| `wheels` | true | They bend, then burst, then come off. |
| `engine`, `engineRadius` | near the front of the shapes, 0.9 | Where it is, and how close a blow must be to weaken it. A radius of 0 = it never dies. |
| `lostLife` | 0 | Seconds after which lost parts are hidden and stop colliding. 0 = they stay. Set it in a game with much traffic. |

| `DamagePart` | Default | |
|---|---|---|
| `entity` | | Below the damaged one; with all that is below it. |
| `kind` | `Panel` | A panel first hangs loose, then falls off as a body of its own. `Glass` breaks and is gone. |
| `toughness`, `mass` | 1, 10 | |
| `hinge`, `axis`, `opens` | none, none, 1.1 | A loose part swings about this line as the car moves, up to `opens` radians by the right-hand rule, and bangs until it tears off. No axis: it stays put until it falls. |

`VehicleLights` near a blow break by themselves.

**What broke.** `damageEvents()` after `update()` for effects and points; `stepDamageEvents()` in `onFixedUpdate` for rules. `DamageEvent{kind, entity, part,
position, normal, velocity, strength, surface}`; `kind`: `Blow`, `Scrape`, `PartLoose`, `PartLost`, `GlassBroke`, `LampBroke`, `WheelBent`, `TireBurst`,
`WheelLost`, `EngineDied`. `damage(car)` reads the state: `taken` (m of all dents), `condition`, `parts`, `wheels`.

**Sparks, bits and smoke**: with [Ground effects](#ground-effects), once per frame after `update()`:

```cpp
scene_->showDamage(*effects_, deltaTime);   // steam from a weak engine, dark smoke from a dead one, glass, sparks where metal scrapes
```

**One mesh at a time.** `setDentable(entity, meshData)` takes a `shared_ptr`, so cars of a kind share the data. `Dentable::dented` holds the bent vertices.
Skinned and morphed meshes do not bend.

**What it costs.** Nothing until the first blow. Then each struck mesh becomes a [dynamic mesh](#21-gpu-scene-meshes-textures-materials-instances) of its own, with vertices every `detail`
meters (at most 60000); a blow moves the vertices within its reach once, on the CPU. `repair` gives the memory back.

Limits: the physics shape stays as it was, only what is seen bends. Glass has no cracks, it is whole or gone. Loose parts swing but do not collide until they are off.
Wheels and other `parts` do not bend unless they are `Dentable`; the wheels of a vehicle never do. Damage is not saved: keep `Damage` and `Dentable::dented` yourself.
There is no sound for breaking glass; play one on `GlassBroke`.

### Ground effects

What wheels leave on the ground and throw into the air. One object for all vehicles:

```cpp
effects_ = std::move(*iroha::GroundEffects::create(*renderer()));

// onRender, after Scene::applyPhysics(alpha) and before GpuScene::addPasses:
effects_->from(*physics_, alpha, deltaTime);        // every vehicle; or from(*physics_, vehicle, alpha, deltaTime)
effects_->addPasses(f, view, deltaTime);
```

What happens depends on the `StepSurface` below each wheel, its load, its speed and how much it slides: on asphalt, sliding tires leave rubber and
smoke; dirt, sand and snow get ruts with the tire's pattern, dust or powder, and flying clods; whoever comes off a muddy field
leaves dirty tracks on the road for some 15 meters. Destroy it before the `Renderer`.

**Tracks** are projected onto what the camera sees, so they lie on any ground, also displaced walls and terrain, with any material or custom shader, and are lit
with it. A rut has real depth to the eye, though the mesh is untouched. With `VehicleDesc::surfaceSink` the wheels stand in it.

| `GroundEffectsSettings` | Default | |
|---|---|---|
| `tracks`, `puffs` | true | |
| `trackLife` | 0 | Seconds until a track has faded (snowfall, rain). 0 = until its place is needed: `GroundEffectsDesc::maxTrackPoints` (24576, some 7 km of one wheel). |
| `trackDistance`, `grooveDistance` | 120, 30 | m from the camera up to which there are tracks, and up to which ruts have depth and not just shading. |
| `reach` | 0.12 | m above and below the track that take it. More where the visible ground strays from the solid one; less if things on the ground get marked. |
| `amount`, `opacity` | 1 | How many puffs, and how dense. |
| `wetness` | 0 | 1 = rain: spray off hard ground, no smoke or dust, paler rubber. (Grip is `surfaceGrip`.) |
| `puffDistance` | 150 | m beyond which vehicles throw up nothing. |
| `looks` | `defaultLooks()` | A `GroundLook` per `StepSurface`: `track` and `skid` (`TrackLook{darken, color, cover, depth, tread}`), `dust` (its color), `dustRolling`, `dustSliding`, `stones`, `smoke`, `powder`, `carry`. |
| `lookAt` | | Instead: a function of the place and the surface, e.g. with the terrain's own color. |

**By hand**, for sledges, landings, explosions, grinding metal:

```cpp
effects_->track(id, {.position = p, .across = 0.15f * right, .look = {.depth = 0.05f}});   // each frame; endTrack(id) lifts it off
effects_->puff({.kind = iroha::PuffKind::Sparks, .position = p, .velocity = 4.f * away, .color = {1.f, 0.6f, 0.2f}, .count = 30.f});
```

`PuffKind`: `Smoke`, `Dust`, `Powder`, `Spray`, `Stones`, `Sparks`. `stats()`: `trackPoints`, `tracksDrawn`, `bursts`, `puffs`.

**What it costs.** Tracks by the pixels they cover, a few at most. Smoke by its area on screen times its layers: a camera inside the plume of a burnout is the
worst case. `amount` and `opacity` trade one for the other. The passes are `ground tracks` and `ground puffs`.

Limits: ruts do not steer the wheels that cross them, and a new track over an old one does not dig deeper. What stands on a track within `reach` gets marked, too.
No tracks on ground that moves. They and the puffs are not in ray-traced reflections off screen, nor in probes; puffs cast no shadows.

### Cloth

Flags, curtains, sails, tablecloths, hammocks, scarves, balloons. In a scene:

```cpp
// A flag of 3 x 2 m in 30 x 20 cells, held along its left edge.
iroha::ClothDesc flag{.fabric = iroha::ClothFabric::nylon()};
for (u32 row = 0; row <= 20; ++row) flag.pins.push_back({.vertex = row * 31});
flag_ = scene_->createCloth("flag", iroha::clothSheet({3.f, 2.f}, {30, 20}), flag, red_, {.position = {0.f, 8.f, 0.f}}, pole_);
```

It hangs from the next `stepPhysics` on, waves in `settings.wind` with its gusts, falls over what is solid, makes way for
characters, and is drawn by `update()` with shadows, motion blur and ray-traced light. The material should be
`doubleSided`; `sheenColor` suits many fabrics. `clothSheet` is an upright sheet facing +Z whose top edge is at y = 0, vertex = row ×
(columns + 1) + column; any other mesh will do as well, in the shape in which it was cut (folds it is modelled with stay in it, like pleats).

**What holds it.** `ClothPin{vertex, body, breakForce}`. A pin without a body is held by the `RigidBody` of the entity or of the closest one above
it: a sail that is a child of a boat pulls the boat. Without any, it goes with the entity. `ClothTie{vertex, entity,
breakForce}` in `createCloth(..., ties)` does the same with another entity: a corner tied to a crate, or to the bone of a hand. What pulls
harder than `breakForce` (N) tears it off there; the fabric itself does not tear.

| `ClothDesc` | |
|---|---|
| `fabric` | `ClothFabric{weight, stretch, shear, bend, damping, friction, air}` in real units, so a finer mesh behaves like a coarser one. Ready: `silk()`, `nylon()`, `cotton()` (default), `jersey()`, `wool()`, `denim()`, `leather()`, `canvas()`, `rubber()`. |
| `pins` | See above. |
| `thickness` (0.01 m) | Half of it stays between cloth and what it touches. |
| `selfCollision` (false) | Folds lie on each other instead of passing through: for piles, tablecloths, close-ups. |
| `iterations` (10) | More = less stretchy and slower. 20 for a curtain of 3000 vertices, 30 and more for close-ups and editors, 80 for 20 kg on a strip of canvas. |
| `wind` (1), `gravityFactor` (1) | How much of each it gets: 0 wind for a room. |
| `pressure` (0 Pa) | Air in a closed mesh: balloons, cushions. |
| `layer`, `canSleep`, `userData` | As for bodies. |
| `vertices`, `indices`, `position`, `rotation`, `scale` | Without a `Scene`, or for `setCloth`: `ClothDesc::sheet(size, cells)` or `ClothDesc::of(mesh)`. |

| `Physics`, with a `ClothHandle` | |
|---|---|
| `createCloth(desc)`, `destroyCloth(c)` | A scene does it for you; `Scene::cloth(entity)` is the handle, and `Scene::entityOf(cloth)` the way back. |
| `state(c)` | `ClothState{active, vertices, pins, touching, stretch, speed, center}`. |
| `vertexCount(c)`, `clothVertices(c, positions, normals, alpha)` | Where each vertex of the desc is, in the world. |
| `pin(c, ClothPin)`, `unpin(c, vertex)`, `pinned`, `movePin(c, vertex, position)` | Take hold of a vertex where it is, let go, take it along by hand. |
| `pinForce(c, vertex)` | N it pulls with there. Only pins that can tear, or that a Dynamic body holds, know. |
| `moveCloth(c, by, turn, around)` | At once, as it hangs. A scene does this when an entity jumps. |
| `addClothImpulse(c, impulse, point, radius)` | A blow, a gust from an explosion. |
| `setCollide(c, body, bool)` | Cloth passes through the bodies that hold it, and touches all others: change either here. |
| `setClothWind`, `setClothPressure`, `setClothIterations`, `setUserData` | While it hangs. |
| `setWind(function)` | m/s at a point, asked at the corners of each cloth's bounds in every step. A scene sets it. |
| `stepCloth(c, dt, steps)` | Step this cloth alone while the world stands still: see below. |

**The wind in a scene** is `windAt(settings.wind, ...)`, at the time the physics has stepped. `settings.windField`, a function of the point, takes
its place: lee behind a house, a fan, no wind indoors, or gusts in step with your `SceneView::time`:

```cpp
scene_->settings.windField = [this](const glm::vec3& p) {
    if (house_.contains(p)) return glm::vec3(0.f);
    const auto w = iroha::windAt(scene_->settings.wind, {p.x, p.z}, view_.time);
    return glm::vec3(w.direction.x, 0.f, w.direction.y) * (w.gust * scene_->settings.wind.speed);
};
```

**In an editor**, quality counts and not time. Fine mesh, `selfCollision`, `iterations = 40`, and small steps while nothing else moves:

```cpp
physics_->stepCloth(cloth, 1.f / 120.f, 4);      // per frame while the user watches it settle
if (!physics_->state(cloth).active) save();      // at rest: clothVertices is the result
```

It stops by itself once the cloth lies still. Dynamic bodies count as fixed then and are not pushed. `Physics::pinForce` still says how hard it pulls.

**Rays** pass through cloth unless `QueryFilter::cloth` is set; then `RayHit::cloth` and `RayHit::vertex` say what was hit, e.g. to grab it with
`pin` and `movePin`. Overlaps and sweeps do not find it.

**Limits.** Only its vertices touch things, so a sharp edge can show between two of them: make the body a little larger than what is drawn, or the
mesh finer. Two cloths pass through each other, except for [clothes](#clothes). In a tight pile a few threads (about 1 in 100) may get through a fold
even with `selfCollision`; it lies still after some 10 seconds. Something heavier than about ten times the cloth needs more `iterations`, or a joint
(`JointType::Distance`) that carries the load. Characters are not held up by cloth.

**What it costs.** Twenty flags of 651 vertices take about 6 to 9 ms per step on a small server processor (`--cloth-test` prints it for
yours; Debug builds with Visual Studio do not optimize the solver and take two to eight times as long); at rest it costs nothing. Cloth that hangs on what does not move is stepped on all threads. Self-collision (two to six times
as much), pins that can tear, and pins on Dynamic bodies need smaller steps of their own, one cloth after the other.
`stats()` counts `cloths` and `clothVertices` (awake).

### Clothes

Skinned meshes of a character that move like cloth, on the skin of the one who wears them: shirts, skirts, capes, coats, hair pieces, bags.
A model with a node for the body and one for each garment, all on the same skeleton, needs one call per garment:

```cpp
const auto data = *iroha::assets::loadGltf("hero.glb");               // keep it while you dress characters
hero_ = scene_->instantiate(*gpu_->uploadModel(data));
scene_->dress(hero_, data, "skirt", {"body"}, {
    .cloth = {.fabric = iroha::ClothFabric::wool(), .iterations = 15},
    .looseAt = [](const iroha::Vertex& v) { return glm::clamp((1.f - v.position.y) * 1.5f, 0.f, 0.5f); }}); // sewn on at y = 1 m
scene_->dress(hero_, data, "cape", {"body", "skirt"}, {...});          // over both
```

The scene has a `Physics` (`setPhysics`). Then nothing more is to do: `update()` steps the clothes on the very pose it draws, by the time that
`stepPhysics` went on. They follow animations, ragdolls, joints moved by hand, morph targets (a belly slider) and the entity's scale; they
feel the scene's wind and touch the bodies of the world, but not those of their wearer. Paused, they go with the character as they hang.

| `GarmentDesc` | |
|---|---|
| `loose`, `looseAt(vertex)` | Meters that each vertex may get away from where the skin alone would put it. 0 = sewn on, infinity = free. Neither set: 0.3 m. This is what makes clothes last: whatever happens, none goes farther. Tight clothes 0.02 to 0.1, sleeves 0.1, a hem 0.5, the end of a cape 1. |
| `on` | What it lies on: entities with a `ClothSurface`, or other `Garment`s. `dress` fills it in from the names. |
| `vertices` | Simulate at most about that many, and let them carry the mesh that is drawn: for dense meshes, thick ones, buttons and trim. 0 = every vertex. |
| `range` | Meters from the active camera, beyond which it is skinned as usual, for next to nothing. 0 = always cloth. It changes over within 0.25 s. |
| `cloth` | A `ClothDesc` of which these count: `fabric`, `thickness` (0.008 suits clothes), `iterations` (for 1/60 s, whatever the frame rate; 15), `selfCollision`, `wind`, `gravityFactor`, `layer`, and the next two. |
| `cloth.shape` (0) | Pulls it back to its cut: 5 = a stiff coat, 20 = moves a little. |
| `cloth.inertia` (1) | How much of its wearer's own way it feels. 1 = it trails behind; 0 = as if they stood still. 0.3 to 0.5 for characters that dart about. Whoever is put somewhere else takes their clothes along, whatever this is. |

| `Scene` | |
|---|---|
| `dress(root, model, garment, {bodies}, desc)` | As above. Returns how many meshes it is (0 with a log: no such node). Dress from the inside out. |
| `setGarment(entity, mesh, desc)`, `removeGarment(entity)` | The same for any entity that draws `mesh` (a `shared_ptr<const MeshData>`), with a skin or morph targets. |
| `setClothSurface(entity, mesh)` | Garments can lie on this entity's mesh as it is posed. A simpler mesh with the same skin will do, and is faster. |
| `garmentCloth(entity)` | The `ClothHandle` while it is cloth, for `Physics::state`, `addClothImpulse`, `setCollide`. It changes when the character's shape does. |
| `stepGarments(dt, steps)` | Go on by hand, for editors: see below. |
| `Garment::active` | False: skinned as usual, from the next moment on. Hidden garments cost nothing either. |

**In an editor.** Nothing has to run in real time, so take more of everything, and go on until it lies still:

```cpp
desc.cloth.iterations = 40;
desc.cloth.selfCollision = true;                       // folds lie on each other
scene_->dress(hero_, data, "shirt", {"body"}, desc);   // again, to change the desc
// Each frame, while the world stands still (no stepPhysics):
scene_->stepGarments(1.f / 60.f, 2);
scene_->update();
```

When the character's shape or size changes, the garment is cut anew for it and keeps hanging as it did. What was made without a
skeleton gets one with `copySkin(garment, body)` before the model is uploaded: every vertex takes the joints and weights of the closest place of the body.
`coarserCloth(mesh, count, loose)` is what `vertices` does, to look at or to bake. `Garment::drawn` holds the vertices as they are drawn, in the
entity's space: export them, or bake them into a pose.

**Without a scene**: `ClothDesc::start`, `loose`, `shape`, `inertia`, `bodies`, and `alone = true`, which keeps `Physics::step` away from it.

| `Physics` | |
|---|---|
| `createClothBody(vertices, indices)`, `destroyClothBody`, `valid` | A surface that cloth lies on and that is not rigid: a skin, another cloth. Best closed; cloth goes in where it is open. |
| `moveClothBody(body, vertices)` | Where it is at the end of the cloths' next step. |
| `setClothBodies(c, bodies)`, `setClothTargets(c, positions)` | What the cloth lies on, and where each of its vertices belongs at the end of its next step. |
| `stepCloths(cloths, dt)` | Many at once, on all threads, in as many small steps as `dt` takes. |
| `carryCloth(c, by, turn, around)` | In its next step it is taken along by this without feeling it. |
| `parallel(count, work)` | Run `work(k)` on its threads. |

**Limits.** The inner garment moves the outer one, not the other way round. Where the body goes through itself, as in an armpit of an arm held close,
nothing can be outside; `loose` decides there. A vertex may be a few millimeters inside for a moment when limbs are fast: `thickness` hides it, and
so does cutting the skin under tight clothes out of the body that is drawn (a `ClothSurface` can be another mesh than the drawn one).
Below 15 frames per second a runner's clothes start to clip.

**What it costs.** A cape or a skirt of about 1200 vertices takes 4 to 8 ms per frame on one thread of a small server processor, a tight shirt of 2700 vertices 9
to 11; garments are spread over the threads of the `Physics`. `vertices = 400` brings each to about 2 ms, which is the thing to do in a game;
`range` leaves the crowd in the distance out. `--clothes-test` prints it for yours.

### Queries

| Method | Notes |
|---|---|
| `raycast(origin, direction, maxDistance, filter)` | The first hit: `RayHit{body, position, normal, distance, surface}`. |
| `sweep(shape, pose, direction, maxDistance, filter)` | The same with a shape: a camera that stays out of walls, a thick ray. |
| `overlap(shape, pose, filter)` | The bodies a shape would touch: who is in the blast. |
| `bodiesIn(box, filter)` | By their bounds: faster, and a little too many. |

`overlap(body, filter)` does it for a body where it stands. `QueryFilter{layers, sensors, ignore, ignoreAlso}`; `ignoreAlso` is a list, e.g. `Scene::ragdollBodies`. Bodies made by `Scene::setRigidBody` are found from the next
`stepPhysics` on.

`debugLines(out, center, radius)` gives the outlines of what collides, to draw over the picture (the
sandbox does in its "Physics" panel). `stats()`: `bodies`, `active`, `joints`, `characters`,
`vehicles`, `cloths`, `clothVertices`, `touching`, `stepMs`. `soundOcclusion(physics, filter)` is a ready query for
`Audio::setOcclusionQuery`: walls muffle what is behind them.

### Floating: WaterPhysics

`iroha/physics/water_physics.hpp`. Joins the physics and the engine's water, both ways: bodies and
characters push the water aside, splash and leave wakes; dynamic bodies float by their density, tip
over, drift with the current and are carried off by a river.

```cpp
water_ = std::make_unique<iroha::WaterPhysics>(*physics_);

void onFixedUpdate(iroha::f64 dt) override {
    const auto h = static_cast<iroha::f32>(dt);
    water_->couple(*river_, riverTransform, h);   // every ShallowWater; before the step
    water_->couple(*ocean_, h);
    scene_->stepPhysics(h);

    // Swimming from chest height on:
    const iroha::BodyHandle me = scene_->body(player_);
    scene_->characterInput(player_)->floating = water_->depth(me) > 1.3f;
}
```

| Method | Notes |
|---|---|
| `couple(shallowWater, transform, dt)` | `transform` as given to its `addPasses`. A `ShallowWater` allows 64 bodies: of more, the lowest count. |
| `couple(ocean, dt)` | The sea with its waves ([`Ocean::surfaceAt`](#where-is-the-water)): bodies rise, fall, tilt and move with them, and wake when waves reach them. Any number of bodies, everywhere. They make no waves themselves. |
| `release(shallowWater)` | Before the water is destroyed. |
| `depth(body)`, `current(body)` | How deep its lowest point is under water, and how the water flows there. |
| `settings` | `density` (1000), `linearDrag` (0.6), `angularDrag` (0.05), `oceanSamples` (3): the points per side at which the sea is looked at under a body longer than 1.5 m. More for ships longer than some 20 m, so that they bridge the waves. |

Floating on the sea: a body floats by its density, and a hull is as heavy as its mass over the volume of its
shapes, for a hollow boat closed boxes of about 250 kg/m³. Lower the center of mass with `BodyDesc::massOffset`, or it
rolls over. Breaking waves carry things to the beach; for that the ground must be solid: a height field from the same
heights as `Ocean::setSeabed`. `depth(body)` follows the waves, for swimming. Try the sandbox with `--floaters`, also with
`--shore` or `--wind 15,0`.

Do not also call `addBody` for the same thing. The basin itself must be solid for things to lie on its
bed: make a height field from the same heights as `ShallowWaterDesc::bed`.

Limits: in a `ShallowWater`, the water around a body is known a few frames late, and by its bounds (a ball, a box or a
capsule).

### When does it cost what?

Sleeping bodies cost next to nothing, static ones only when something is near. In the sandbox's test,
2000 crates that touch each other take about 2 ms per step on a small server processor
(`--physics-test` prints it for yours), and 100 cars that drive about 1 ms (`--vehicle-test`); parked ones sleep. The first steps after many bodies are made cost the most.
When frames take long, several steps run per frame (`ApplicationConfig::maxFrameDelta` limits it).

## 30. Lua scripts

`#include <iroha/script/lua_api.hpp>` (not in `iroha.hpp`), and link `iroha::lua` beside `iroha::iroha`.

The engine does not run scripts. An application that does has a Lua state; `LuaApi::install` adds one table to
it, `iroha`, with functions for entities, animation, physics, sound, input and events. What scripts can do
with it is in [scripting.md](scripting.md). Your loading, sandboxing, saving and scheduling of scripts stay as
they are, and so do your own functions.

```cpp
// Once, after the scene and its Physics are there. L: Lua 5.4, from luaL_newstate, sol2 (lua.lua_state()), ...
iroha::LuaApiDesc desc{.scene = scene_.get(), .audio = audio(), .input = &input()};
desc.model = [this](std::string_view name) { return models_.handle(name); }; // what "oak" means in a script
desc.sound = [this](std::string_view name) { return sounds_.handle(name); };
auto made = iroha::LuaApi::install(L, std::move(desc));
if (!made) return fail(made.error().message);
lua_ = std::move(*made);

void onFixedUpdate(f64 dt) override {
    scene_->stepPhysics(h);
    lua_->fixedUpdate(h);            // after every step: collisions
}
void onUpdate(f64 dt) override {
    scene_->applyPhysics(alpha);
    scene_->animate(h);
    lua_->update(h);                 // timers and the other events
    scene_->update();
}
```

**With scripts you already have.** Nothing of theirs changes; they can use `iroha` beside your functions. To
give an NPC its entity, push it where your code expects it. With sol2:

```cpp
lua_->push(L, npc.entity);                                   // the same value scripts get from iroha.scene
npcTable["entity"] = sol::stack::pop<sol::object>(L);
```

If your scripts run in environments of their own (`sol::environment`, `_ENV`), put the table there as well:
`lua_->push(L)` pushes it.

| `LuaApiDesc` | |
|---|---|
| `scene`, `audio`, `input` | What scripts reach. Null: that part is missing. They must outlive the `LuaApi`. |
| `physics`, `world` | false: no bodies, characters and rays; no wind and sky. |
| `global` | The table's name, `"iroha"`. Empty: no global; use `push`. |
| `modelData` | A name to the `ModelData` it was loaded as, null = unknown: for `entity:dress`. |
| `model`, `mesh`, `material`, `sound`, `geometry` | A name in a script to a handle. An invalid handle = unknown, an error for the script. Unset: scripts cannot use these. |
| `waterDepth` | How deep a point is under water, for `iroha.world.waterDepth`. At sea: `const auto w = ocean.surfaceAt({p.x, p.z}); return w.wet ? std::max(w.height - p.y, 0.f) : 0.f;` |
| `pushVector` | Give scripts your own vector type instead of `iroha.vec3`. Taking vectors needs no hook: anything with `x`, `y`, `z` works. |
| `onError` | Errors in functions the engine called, with traceback. Default: the log. |

| `LuaApi` | |
|---|---|
| `install(L, desc)` | One per state. An error if the state is of another Lua version. Several states (one per NPC, say) can each have one; call the updates of each. |
| `fixedUpdate(dt)` | After each `Scene::stepPhysics`. Without it: no `"touch"`, `"touchEnd"`, `"fixedUpdate"`, joints that wait or break. |
| `update(dt)` | Once per frame, after `Scene::animate`. Pass game time: 0 while paused. |
| `push(L)`, `push(L, entity)`, `push(L, vec3)` | The table; an entity; a vector. `L` may be a coroutine of the state. |
| `toEntity(L, index)`, `toVector(L, index)` | Back: for functions of yours that scripts call with them. |
| `callbackCount()` | Listeners and timers that wait. One that only grows is a leak in a script. |

Order of destruction does not matter between the state and the `LuaApi`. Functions a script kept from a `LuaApi` that is
gone raise an error. To reload scripts, close your state and make both anew, or destroy the `LuaApi` (which removes
every listener and timer) and install it again. Entities the scripts made stay; destroy them yourself.

**What scripts are trusted with.** The functions check their arguments, so a wrong one is a Lua error and no crash. They do not
limit how much a script does: it can destroy any entity of the scene, make a million, or loop forever. For scripts of strangers (mods), open only safe
libraries of Lua, and set an instruction hook (`lua_sethook`).

**One Lua.** The program must contain one copy of Lua: link the same library as `iroha::lua` does
([building.md](building.md#lua)). It must be compiled as C (the usual case), or, if it is compiled as C++, `lua.hpp` must say so.

Everything runs on the main thread. A call costs a fraction of a microsecond; vectors are small objects
for the garbage collector.

## 31. Build hooks (CMake)

These are available to any project that adds iroha with `add_subdirectory`.

| Function / target | Purpose |
|---|---|
| `iroha::iroha` | Link this to use the engine. |
| `iroha::lua` | Link this too for `LuaApi` (section 30). Exists if `IROHA_LUA` is on and Lua was found: `if(TARGET iroha::lua)`. |
| `iroha_add_shaders(<name> SOURCES ... [BASE_DIR] [INCLUDE_DIRS] [OUTPUT_DIR] [DEFINES])` | Compile Slang modules to SPIR-V at build time. See [shaders.md](shaders.md). |
| `iroha_set_target_options(<target>)` | Apply iroha's warning flags and platform defines. |
| `iroha_copy_slang_runtime(<target>)` | On Windows, copy the Slang DLLs next to an executable. Required for executables linking iroha with `IROHA_SHADER_HOT_RELOAD` on. |
| `iroha::slang` | Imported Slang library target. |

Cache options: `IROHA_BUILD_SANDBOX`, `IROHA_WARNINGS_AS_ERRORS`, `IROHA_SHADER_DEBUG_INFO`,
`IROHA_SHADER_HOT_RELOAD` (link Slang into the engine; default ON), `IROHA_LUA` (build `iroha::lua`; default ON), `IROHA_LUA_TARGET`, `IROHA_SLANG_ROOT`,
`IROHA_SLANG_VERSION`, `IROHA_SLANG_DOWNLOAD`, `IROHA_SHADER_OUTPUT_DIR`.

To hot-reload your own shaders, add their source folder to
`RendererConfig::shaderSourceDirs` (or `PipelineManager::addSourcePath`). SPIR-V written to
another folder than the engine's (`OUTPUT_DIR`) is found through
`RendererConfig::shaderSearchPaths` (or `PipelineManager::addSearchPath`). The sandbox passes its folder through a compile
definition:

```cmake
target_compile_definitions(my_game PRIVATE MY_SHADER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
```

## 32. Planned hooks

Planned (see [roadmap.md](roadmap.md)):

- **Later:** for scripts, materials, fog volumes and probes, loading of assets, and waiting inside coroutines; for physics, vehicles on tracks, soft bodies with a volume, cloth that tears within the fabric or lies on other cloth (beyond clothes), and wakes of boats on the ocean;
  for sound, rain and thunder, and rustling at each tree;
  for animation, additive clips, root motion, masks per joint and inverse
  kinematics; for reflections, stochastic rays (importance-sampled lobes with a denoiser,
  for rough surfaces and anisotropy), reflections of transparent surfaces and of the
  previous frame (multiple bounces);
  for occlusion culling, shadow casters, and clusters of large meshes;
  for vegetation, bent normals, branches that bend on their own (a hierarchy of bends, from
  vertex colors), and wind that plants shelter;
  for screenshots, HDR files (OpenEXR, or PNG with PQ) and captures larger than the
  screen (tiled);
  for clear coat, absorption in a tinted coat and the coat's refraction of the base (its
  lobes seen through the coat), and `KHR_materials_iridescence` (thin-film colors);
  for reflection probes, probes that see each other (several bounces), probes placed and
  fitted automatically, captures spread over frames (a face at a time), real-time probes
  that follow a moving object, and probes for the ocean;
  for hair, deep opacity maps (soft self-shadowing through the volume of
  hair), strand simulation (gravity, wind, collisions), level of detail for strands, and
  order-independent transparency for thin strands; an anisotropic prefiltered environment
  (today a bent normal stretches reflections); a Charlie-prefiltered environment for sheen (today the GGX-prefiltered one
  stands in), multiple-scattering sheen (Zeltner et al. 2022); for subsurface scattering, keeping neighboring subsurface materials from
  bleeding into each other, post-scatter texturing (sharp albedo detail), colored shadows
  behind diffusely transmitting surfaces, and `KHR_materials_volume_scatter` should
  Khronos publish it; hue-selective grading (adjust one hue range) and color lookup tables (LUTs)
  for the Oklab pass, an FFT starburst from a rendered aperture shape (spikes with their
  interference fringes, and bokeh of the same shape), a parametric HDR AgX, Dolby Vision / HDR10+ dynamic metadata, a
  calibration screen for paper white and peak (today, set them from the display's
  specs or OS settings), more pass hook points (before the shadow maps) and custom vertex shading for surface shaders (displacement and wind in the
  application's own code), caustics from more than
  one light, KTX2 cube maps and texture arrays (pre-filtered environment maps from
  files), baked shallow water saved to a file, water spilling over a drop as a `WaterStream` by itself, and a level of detail for large shallow water domains; for the ocean,
  plunging breakers, wet sand, objects that float and leave wakes, spray, an underwater view, and gusts (wind that varies in space
  and time).
