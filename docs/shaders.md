# Shaders (Slang)

All iroha shaders are written in [Slang](https://shader-slang.org) and compiled to
SPIR-V 1.6 when the project builds.

## Layout

```
shaders/
  iroha/        importable library modules (no entry points), e.g. iroha/common.slang
  passes/       entry-point modules, each compiled to one .spv
```

Library modules are imported by dotted path: `import iroha.common;`.

| Module | Contents |
|---|---|
| `iroha.common` | `PI`, `TWO_PI`, `INV_PI`, `linearToSrgb`, `srgbToLinear`, `luminance` |
| `iroha.bindless` | The bindless arrays, default sampler indices and access helpers (see [hooks.md](hooks.md#16-bindless-resources)) |
| `iroha.scene` | GPU scene layouts shared with C++: `Vertex`, `GpuMaterial`, `GpuDraw`, `DrawCommand`, `SceneGlobals`, `ScenePush`; bucket, alpha-mode and flag constants; `transformPoint`, `transformNormal`, `transformDirection`, `textureIndex`, `samplerIndex` |
| `iroha.pbr` | `SurfaceData`, `D_GGX`, `V_SmithGGXCorrelated`, `F_Schlick`, `evaluateLight` (one light, GGX + Lambert), `envBRDFApprox`, `evaluateAmbient` (hemispheric) |

| Pass module | Entry points |
|---|---|
| `passes/fullscreen` | `vsMain` (fullscreen triangle), `psDebugUV` |
| `passes/blit` | `psBlit` (used by `Renderer::addBlitPass`) |
| `passes/cull` | `csCull`: frustum culling and indirect command generation (64 threads per group) |
| `passes/mesh` | `vsMesh` (vertex pulling), `psOpaque`, `psMasked` (alpha test); debug views |

## Conventions

- **One `.spv` per module, holding every entry point.** Each entry point keeps its
  source name, so a pipeline refers to `"vsMain"` or `"psDebugUV"` in the module, never `"main"`.
- **Entry point names:** `vs*` vertex, `ps*` fragment, `cs*` compute, `ms*`/`ts*` mesh and task.
- **Matrices are column-major,** to match glm. Write `mul(M, v)`: the matrix goes on the left.
- **Clip space is Vulkan's:** depth runs 0..1 (`GLM_FORCE_DEPTH_ZERO_TO_ONE`) and +Y points
  down in NDC. Projection matrices built by the engine account for this.
- **Fullscreen passes** draw 3 vertices with `passes/fullscreen.slang`'s `vsMain`.
  It outputs `uv` with (0,0) at the top-left.
- **Scene data is read through pointers.** `ScenePush` holds a `SceneGlobals*`; the
  globals hold pointers to the vertex, draw, material, command and count buffers. Pointer
  memory uses scalar layout, so the C++ mirrors in `engine/src/render/gpu_scene_types.hpp`
  are plain structs with `static_assert`ed sizes. Change both sides together.
- **The draw index** is `SV_StartInstanceLocation` (the command's `firstInstance`), and
  `SV_VertexID` already has the base vertex subtracted.
- **`discard`** compiles to `OpDemoteToHelperInvocation`, so derivatives stay valid after
  it; the device enables `shaderDemoteToHelperInvocation` for that.
- **Library symbols must be `public`.** Library modules start with a `module <name>;`
  declaration, and anything not marked `public` stays private to the module.
- **Resources are bindless.** Import `iroha.bindless`, take indices from push constants,
  and never declare your own descriptor bindings: every pipeline shares one layout.
- **Push constants** are a single `[[vk::push_constant]] ConstantBuffer<T> gPush;` of at
  most 128 bytes, visible to every stage. Lay `T` out to match the C++ struct (scalar
  layout: 4-byte `uint`/`float`, 8-byte `uint64_t` buffer addresses).
- **`operator` is a reserved word** in Slang; don't use it as a field name.
- Warnings 39001 (bindless arrays overlap a binding on purpose) and 41012 (profile
  upgraded for an extension) are disabled.

## Compiling your own shaders

```cmake
iroha_add_shaders(my_game_shaders
    BASE_DIR     "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    SOURCES      shaders/water.slang shaders/terrain.slang
    INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/lib"
    DEFINES      MAX_WAVES=8)
add_dependencies(my_game my_game_shaders)
```

Each source compiles to `${IROHA_SHADER_OUTPUT_DIR}/<path relative to BASE_DIR>.spv`.
The engine's `shaders/` folder is always on the import path. Changing an imported module
recompiles every shader that imports it, because depfiles track the imports.

`iroha_shaderc` can also be run by hand:

```
iroha_shaderc [-I dir]... [-D NAME[=VALUE]]... [-g] [-O0..3] [--depfile out.d] -o out.spv in.slang
```

## Runtime compilation (hot reload)

With `IROHA_SHADER_HOT_RELOAD` (default ON), the engine links Slang through the same
`iroha_slang_compiler` library that `iroha_shaderc` uses, with the same options plus
debug info (so RenderDoc shows Slang source).
When `RendererConfig::shaderHotReload` is on (debug builds), saving a `.slang` file
recompiles it and rebuilds the pipelines that use it; a compile error is logged and the
previous pipeline keeps running. Watched folders are the engine's `shaders/` (development
builds) plus `RendererConfig::shaderSourceDirs`. Build-time SPIR-V stays the shipping
path: a release build can turn the option off and drop the Slang runtime library.

On Windows, call `iroha_copy_slang_runtime(<exe>)` so the Slang DLLs sit next to your
executable.
