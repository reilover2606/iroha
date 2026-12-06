# Building iroha

## Prerequisites

| Tool | Version |
|---|---|
| C++ compiler | MSVC 2022 (17.6+), GCC 13+, or Clang 17+ |
| CMake | 3.25+ |
| Conan | 2.x (`pip install conan`) |
| Python | 3.8+ (for Conan) |
| GPU driver | Vulkan 1.3 or newer |

You do not need the Vulkan SDK. Vulkan headers, volk and the other libraries come from
Conan, and Slang is downloaded automatically (see [Slang](#slang)). The SDK is still
worth installing for the validation layers, which iroha enables in debug builds from M1.

## Quick start

```bash
conan profile detect            # once per machine
```

```bash
conan install . --build=missing -s compiler.cppstd=20 -s build_type=Release -s "&:build_type=Debug"
```

```bash
cmake --preset conan-debug
```

```bash
cmake --build --preset conan-debug
```

The sandbox lands in `build/Debug/bin/Debug/iroha_sandbox`.

### Windows (MSVC)

The Visual Studio generator is multi-config, so the configure preset is `conan-default`.
Because the dependencies are Release binaries, iroha's Debug build must use the release
C runtime for the two to link:

```bash
conan install . --build=missing -s compiler.cppstd=20 -s build_type=Release -s "&:build_type=Debug" -s "&:compiler.runtime_type=Release"
```

```bash
cmake --preset conan-default
```

```bash
cmake --build --preset conan-debug
```

The sandbox lands in `build\bin\Debug\iroha_sandbox.exe`. To use the debug CRT
everywhere, run `conan install` with `-s build_type=Debug` only. That builds every
dependency from source.

`-s build_type=Release -s "&:build_type=Debug"` builds the third-party libraries in
Release and iroha itself in Debug. It is much faster, because ConanCenter ships prebuilt
Release binaries for most packages. To debug inside the dependencies too, use
`-s build_type=Debug` alone.

For a release build:

```bash
conan install . --build=missing -s compiler.cppstd=20 -s build_type=Release
```

```bash
cmake --preset conan-release
```

```bash
cmake --build --preset conan-release
```

### Linux system packages

SDL3 needs the X11 and Wayland development headers. Conan can install them for you:

```bash
conan install . --build=missing -s compiler.cppstd=20 -s build_type=Release -s "&:build_type=Debug" \
    -c tools.system.package_manager:mode=install -c tools.system.package_manager:sudo=True
```

The audio backends (PulseAudio, ALSA, sndio) are disabled in `conanfile.py`, because
audio is not in scope yet.

### Ninja

Conan uses Makefiles on Linux and Visual Studio on Windows by default. To use Ninja:

```bash
conan install . ... -c tools.cmake.cmaketoolchain:generator=Ninja
```

## Slang

Slang is not on ConanCenter. `cmake/IrohaSlang.cmake` looks for it in this order:

1. `-DIROHA_SLANG_ROOT=<dir>` or the `SLANG_ROOT` environment variable. The folder must
   contain `include/slang.h` and `lib/` (plus `bin/` on Windows).
2. The Vulkan SDK, through `VULKAN_SDK` (SDK 1.3.296 and newer include Slang).
3. A download of the pinned release (`IROHA_SLANG_VERSION`) from GitHub into
   `build/.../_deps`. Set `-DIROHA_SLANG_DOWNLOAD=OFF` to forbid this.

Shaders compile with `iroha_shaderc`, a small tool in `tools/shaderc` that links the
Slang library. It is built first, and every `.slang` entry-point module becomes a
`.spv` under `build/<config>/shaders/`. See [shaders.md](shaders.md).

## Running

```bash
./build/Debug/bin/Debug/iroha_sandbox
```

| Flag | Meaning |
|---|---|
| `--frames N` | Quit after N frames. |
| `--strict` | Exit with code 3 if the Vulkan validation layer reported any error. |
| `--capture F` | Read back the tonemapped image of frame 30 (or the last frame) and write it to `F` as a PPM. |
| `--no-gui` | Disable the Dear ImGui debug UI. |

Sandbox keys: **Esc** quit, **F11** fullscreen, **P** pause simulation, **F5** recompile
all shaders. Edit any `.slang` file under `shaders/` or `apps/sandbox/shaders/` while it
runs and the affected pipelines are rebuilt within a quarter of a second.

Exit codes: 0 success, 1 initialization failure (no Vulkan 1.3 GPU, missing shaders),
3 validation errors under `--strict`.

Environment variables:

| Variable | Meaning |
|---|---|
| `IROHA_SHADER_DIR` | Load SPIR-V from this folder. |
| `SDL_VIDEO_DRIVER=offscreen` | Run without a display (CI, containers). |

### Headless smoke test (Linux)

With Mesa's software Vulkan driver (lavapipe) and the validation layers
(`apt install mesa-vulkan-drivers vulkan-validationlayers`):

```bash
SDL_VIDEO_DRIVER=offscreen ./build/Debug/bin/Debug/iroha_sandbox --frames 120 --strict --capture frame.ppm
```

Debug builds enable `VK_LAYER_KHRONOS_validation` automatically when it is installed.
On Windows it ships with the Vulkan SDK.

## Continuous integration

`.github/workflows/ci.yml` builds on Ubuntu 24.04 (GCC 13) and Windows Server 2022
(MSVC), and runs the headless smoke test on Linux with lavapipe and the validation layers
(`--strict`). The captured frame is uploaded as a build artifact. The Conan cache is
kept between runs.
