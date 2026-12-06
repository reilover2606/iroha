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

## Conventions

- **One `.spv` per module, holding every entry point.** Each entry point keeps its
  source name, so a pipeline refers to `"vsMain"` or `"psDebugUV"` in the module, never `"main"`.
- **Entry point names:** `vs*` vertex, `ps*` fragment, `cs*` compute, `ms*`/`ts*` mesh and task.
- **Matrices are column-major,** to match glm. Write `mul(M, v)`: the matrix goes on the left.
- **Clip space is Vulkan's:** depth runs 0..1 (`GLM_FORCE_DEPTH_ZERO_TO_ONE`) and +Y points
  down in NDC. Projection matrices built by the engine account for this.
- **Fullscreen passes** draw 3 vertices with `passes/fullscreen.slang`'s `vsMain`.
  It outputs `uv` with (0,0) at the top-left.
- **Library symbols must be `public`.** Library modules start with a `module <name>;`
  declaration, and anything not marked `public` stays private to the module.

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

## Runtime compilation

From M1, the engine also links Slang at runtime to hot-reload shaders during development.
Build-time SPIR-V stays the shipping path.
