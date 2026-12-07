# iroha

A 3D rendering and simulation engine built directly on Vulkan 1.3, in C++20, for Windows and Linux.

**Status:** milestone M4 (exposure, tonemapping, anti-aliasing). On top of the Vulkan
core from M1, the GPU-driven glTF renderer from M2 and the scene, Forward+ lights and
shadows from M3, lighting is now physical (lux, candela, cd/m²) and rendered pre-exposed
into an FP16 target with per-pixel velocity. Cameras carry an f-stop, shutter speed and
ISO that set the exposure, or a luminance histogram drives auto exposure; ACES, AgX,
Khronos PBR Neutral and Reinhard tonemappers are selectable, and TAA (with FXAA as a
fallback) smooths edges. Bloom, depth of field and motion blur arrive in M5.
See [docs/roadmap.md](docs/roadmap.md).

## Planned feature set

- Clustered Forward+ lighting with sun, point and spot lights
- Bindless descriptors, GPU-driven indirect drawing, and a deletion queue that never frees in-flight resources
- FP16 HDR scene target, physical camera exposure, ACES / AgX / Neutral tonemapping
- Compute bloom (Call of Duty-style mip pyramid), depth of field driven by f-stop, shutter-driven motion blur
- Froxel volumetric fog
- Weighted blended order-independent transparency with refraction
- glTF 2.0 loading (Blender export), PBR materials, multiple cameras

Built with volk, vk-bootstrap, VulkanMemoryAllocator, glm, SDL3, EnTT, Dear ImGui, fastgltf, stb_image and Slang.

## Build

```bash
conan install . --build=missing -s compiler.cppstd=20 -s build_type=Release -s "&:build_type=Debug"
```

```bash
cmake --preset conan-debug
```

```bash
cmake --build --preset conan-debug
```

Full instructions, including Slang setup and headless runs, are in [docs/building.md](docs/building.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/hooks.md](docs/hooks.md) | **Engine hook reference:** lifecycle, events, input, rendering, render graph, pipelines, GPU resources, bindless, deletion queue, debug UI, assets (glTF, images), the GPU scene and build hooks |
| [docs/architecture.md](docs/architecture.md) | Layout, layers and design decisions |
| [docs/shaders.md](docs/shaders.md) | Slang conventions and compiling your own shaders |
| [docs/building.md](docs/building.md) | Prerequisites, build, run, CI |
| [docs/roadmap.md](docs/roadmap.md) | Milestones |

The API reference is generated from header comments with `doxygen Doxyfile` and written to `build/docs/html`.

## License

MIT. See [LICENSE](LICENSE).
