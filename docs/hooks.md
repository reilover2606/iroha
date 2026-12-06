# Engine hook reference

This is the reference for every point where application code plugs into iroha.
It is updated with each milestone; anything marked *(planned)* does not exist yet.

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
- [12. Build hooks (CMake)](#12-build-hooks-cmake)
- [13. Planned hooks](#13-planned-hooks)

---

## 1. Application lifecycle hooks

`iroha::Application` (`iroha/app/application.hpp`) owns the platform, the window and the
main loop. Derive from it and override the virtual hooks you need; every hook has an
empty default.

| Hook | When | Notes |
|---|---|---|
| `bool onInit()` | once, after the window exists | Return `false` to abort; `run()` then returns 1. `onShutdown` still runs. |
| `void onShutdown()` | once, after the loop ends | Runs while the window still exists. |
| `void onEvent(Event&)` | for every platform event | Runs before EventBus listeners. Set `event.handled = true` to stop delivery. |
| `void onFixedUpdate(f64 dt)` | 0..N times per frame | `dt` is always `config.fixedTimestep`. Put deterministic simulation here. |
| `void onUpdate(f64 dt)` | once per frame | `dt` is the scaled frame delta. Gameplay, camera controls. |
| `void onLateUpdate(f64 dt)` | once per frame, after `onUpdate` | Work that depends on everything having moved (camera follow). |
| `void onRender()` | once per frame, last | M0 has no renderer yet. From M1 this hook receives the frame's render context. |

Methods you call on the application:

| Method | Purpose |
|---|---|
| `int run()` | Initialize, loop until quit, shut down. Returns the exit code. |
| `void requestQuit(int exitCode = 0)` | Stop after the current frame. |
| `bool isQuitRequested() const` | |
| `Window& window()` | The main window (valid from `onInit` to `onShutdown`). |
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
8. `onRender()`
9. `frameIndex` increments. If `maxFrames` is reached, the app quits.

When a debug UI is added (M1), it gets first refusal on events, ahead of `onEvent`.

## 3. ApplicationConfig

| Field | Default | Meaning |
|---|---|---|
| `window` | see [Window](#6-window) | Main window parameters. |
| `fixedTimestep` | `1/60` | Seconds per `onFixedUpdate`. |
| `maxFixedStepsPerFrame` | `8` | Spiral-of-death guard. |
| `maxFrameDelta` | `0.25` | Frame-delta clamp, in seconds. |
| `maxFrames` | `0` | Quit after this many frames; 0 runs forever. Used for CI smoke tests. |
| `pauseWhenMinimized` | `true` | Skip update and render while minimized. |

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

## 12. Build hooks (CMake)

These are available to any project that adds iroha with `add_subdirectory`.

| Function / target | Purpose |
|---|---|
| `iroha::iroha` | Link this to use the engine. |
| `iroha_add_shaders(<name> SOURCES ... [BASE_DIR] [INCLUDE_DIRS] [OUTPUT_DIR] [DEFINES])` | Compile Slang modules to SPIR-V at build time. See [shaders.md](shaders.md). |
| `iroha_set_target_options(<target>)` | Apply iroha's warning flags and platform defines. |
| `iroha_copy_slang_runtime(<target>)` | On Windows, copy the Slang DLLs next to an executable (needed once runtime shader compilation is used). |
| `iroha::slang` | Imported Slang library target. |

Cache options: `IROHA_BUILD_SANDBOX`, `IROHA_WARNINGS_AS_ERRORS`, `IROHA_SHADER_DEBUG_INFO`,
`IROHA_SLANG_ROOT`, `IROHA_SLANG_VERSION`, `IROHA_SLANG_DOWNLOAD`, `IROHA_SHADER_OUTPUT_DIR`.

## 13. Planned hooks

Planned, by milestone (see [roadmap.md](roadmap.md)):

- **M1:** `onRender(FrameContext&)` (command buffer, frame index, swapchain image);
  `onGui()` for Dear ImGui; `Renderer` access; `DeletionQueue::push`;
  bindless resource handles; shader hot-reload callback; `onResize`.
- **M2:** `assets::loadGltf`; mesh and texture handles; indirect draw submission.
- **M3:** Scene and ECS API (`Scene::createEntity`, components); light add, remove and edit;
  camera add, remove and switch.
- **M4–M7:** post-process settings structs (tonemapper, bloom, depth of field, motion blur,
  fog, OIT and refraction), plus custom render-pass registration in the render graph.
