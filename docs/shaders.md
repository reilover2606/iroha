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
| `iroha.common` | `PI`, `TWO_PI`, `INV_PI`, `linearToSrgb`, `srgbToLinear`, `max3`, `luminance`, `wrapped` (modulo, right for negative numbers too: `%` alone is not) |
| `iroha.bindless` | The bindless arrays, default sampler indices and access helpers (see [hooks.md](hooks.md#16-bindless-resources)). `gDepthTextures2D` and `gComparisonSamplers` alias the sampled-image and sampler arrays for depth comparisons; `sampleDepthCompare(texture, sampler, uv, reference)`, and `gDepthTexturesCube` with `sampleDepthCubeCompare(texture, sampler, dir, reference)` for cube shadow maps; 3D: `sampleTexture3DLevel`, `loadTexture3D`, `storeImage3D`; 2D arrays and cube faces: `storeImage2DArray`, `loadImage2DArray`; cubes: `sampleTextureCubeLevel` |
| `iroha.scene` | GPU scene layouts shared with C++: `Vertex`, `GpuMaterial`, `GpuDraw` (with `prevBaseVertex`: last frame's vertices of skinned and morphed draws, and the strand widths), `windHeight`, `windBound` (how far the wind can move a draw's vertices, for culling), `windField` and `windFieldAt` (the gust field at a point: push factor and local direction), `windRipples` and `applyWindRipples` (wind ripples on water: slopes, and the mean square slope too fine for the pixel), `windOffset` (vegetation's bend, per-stem sway, gusts and flutter), `previousWorldPosition(globals, draw, vertex, vertexId)` (last frame's position, wind included, for motion vectors), `isStrand`, `strandOffset` (a strand vertex's offset toward the eye, with a minimum width), `DrawCommand`, `GpuView` (with `eye`, a position or a direction, `texelSize` for shadow views, and `origin`: its `viewProj` maps world position − origin), `viewClip(view, worldPos)`, `GpuLight`, `GpuShadow` (its `viewProj` maps world position − `origin`, an anchor near the camera or light, for precision far from the world origin), `shadowClip(shadow, worldPos)` (use it rather than `mul(viewProj, …)`), `GpuFog`, `GpuFogVolume`, `GpuCaustics`, `GpuOcean`, `SceneGlobals` (with the global `wind` and the `ocean` waves), `ScenePush` (with the refraction background's and depth's indices and the layer of layered shadow passes); `SHADOW_*` kinds; bucket, alpha-mode, material-flag, view, light, cluster, fog, caustic, sky and ambient (`AMBIENT_*`) constants; `ambientAverage(globals)` (mean ambient radiance, for the fog); `materialIndex(draw)`, `transformPoint`, `transformNormal`, `transformDirection`, `textureIndex`, `samplerIndex`; `displacedPosition(globals, draw, vertex)` (the vertex moved by its material's displacement map), `displacedWorldPosition(globals, draw, vertex, vertexId[, out rest])` (its world position as every vertex shader that draws scene meshes places it, `vertexId` the index within the mesh for the wind's stems: displaced by its map, or for ocean draws by the waves at its world xz, returned in `rest`); ocean: `isOcean(globals, draw)`, `oceanDisplacement(globals, xz)` (the cascades summed at the mip of the grid's spacing), `oceanSurface(globals, xz)` (normal, foam and Jacobian from the derivative cascades, for fragment shaders) |
| `iroha.pbr` | `SurfaceData` (with `f0` from the ior and the transmitted share), `dielectricF0`, `D_GGX`, `V_SmithGGXCorrelated`, `F_Schlick`, `Lighting` (diffuse, specular, transmitted, kept apart for subsurface materials, sheen and clear coat; for ambient light also `reflectance` and `clearcoatReflectance`, the specular parts' weights), `burleyTransmittance` (the Burley profile's falloff over a distance), `kMinSheenRoughness`, `hasSheen`, `sheenAlbedo` (the sheen albedo table), `sheenScaling`, `prepareSheen` (the view's sheen albedo, once per fragment), `D_Charlie`, `V_Sheen`; clear coat: `kClearcoatF0`, `hasClearcoat`, `clearcoatScaling` (the share of the layers under the coat that gets out), `prepareClearcoat` (the coat's Fresnel toward the eye), `prepareLayers` (sheen and coat, once per fragment), `clearcoatLight` (the coat's GGX lobe for one light); `evaluateLight` (one light, GGX + Lambert, under a Charlie sheen and a clear coat), `evaluateTransmittedLight` (diffuse transmission: Lambert on the far side), `envBRDFApprox`, `evaluateAmbient` (hemispheric, with light from behind for diffuse transmission, sheen and clear coat), `D_GGXAnisotropic`, `V_SmithGGXCorrelatedAnisotropic`, `reflectionVector` (the reflection about the bent normal of anisotropic surfaces), `hairGaussian`, `hairFresnel`, `hairNormal` (a strand's view-facing normal), `hairBSDF` (Marschner's R, TT and TRT lobes in Karis's approximation, and multiple scattering), `evaluateHairAmbient` |
| `iroha.tonemap` | `TONEMAP_*` constants matching `iroha::Tonemapper`; `tonemapReinhard`, `tonemapAces`, `tonemapAgx`, `tonemapKhronosNeutral(color, white = 1)`, `tonemap(color, op)` (SDR, 0..1), `tonemapHdr(color, op, headroom)` (HDR displays, 0..peak / paper white); `interleavedGradientNoise(pixel, frame)` |
| `iroha.display` | `DISPLAY_*` constants matching `iroha::DisplayMode`; `encodeDisplay(linear, mode, paperWhiteNits)` and `decodeDisplay` (display-linear Rec.709 with 1.0 at paper white, to and from sRGB, HDR10 or scRGB), `pqEncode` / `pqDecode` (SMPTE ST 2084, 1.0 = 10 000 nits), `rec709ToRec2020` / `rec2020ToRec709`, `perceptualLuma(encoded, mode)` |
| `iroha.oklab` | Oklab (Björn Ottosson): `linearSrgbToOklab`, `oklabToLinearSrgb`, `oklabToLch`, `lchToOklab` (lightness, chroma, hue in radians) |
| `iroha.fog` | Volumetric fog shared by the fog passes and the forward shaders: `fogSliceDepth`, `fogSliceCoord` (quadratic slices), `henyeyGreenstein`, `heightFogDensity`, `heightFogOpticalDepth` (exact integral along a segment), `farFogRadiance`, `evaluateFog` (integrated froxels plus analytic far fog: rgb in-scattered light, a transmittance), `fogAtPoint`, `fogViewPoint` |
| `iroha.clouds` | The clouds in front of a point, from their image: `cloudsEnabled(g)`, `cloudsInFront(clouds, uv, distance)`, `hazyClouds` (with haze and fog), `withClouds(g, fog, worldPos, viewDepth)` (fog and clouds in one, for surfaces drawn after them) |
| `iroha.cloud_shadows` | `cloudShadow(g, light, worldPos)`: what the clouds let through of a directional light (1 without clouds); `cloudShadowMean`, `cloudAltitude` |
| `iroha.cloud_density` | Where clouds are in the world: `cloudsAt`, `cloudLayerAt`, `sheetDepth` |
| `iroha.postfx` | `PostState` (the `PostProcess` GPU state: exposure, auto focus); `viewDistance(depth, p22, p32)` from reverse-Z depth; `circleOfConfusion` (thin lens, signed, in pixels); `karisWeight` |
| `iroha.gi` | Ray-traced global illumination's probe grids: `giEnabled(g)`, `giSample(gi, P, N, V, dir)` (light at a point from the hemisphere around `dir`: `irradiance` / π, `sky`, the share of it that is open sky, and `weight`, 0 outside the grids; `N` and `V` 0 for a point in the air), `giSamplePair(gi, P, N, V, dir, dir2)` (two directions at once: `first`, `second`), `giScreenField(g, pixel, viewDepth, N, V)` (the half-resolution light at a pixel as a `GiField`: light from every direction, `weight` < 0 = none there), `giFieldLight(field, dir)`, `giFieldAt` (a `GiField` from the grids), `octEncode`, `octDecode`, and the addressing the passes share (`giSlot`, `giProbeIndex`, `giTile`, `giAtlasUv`) |
| `iroha.rays` | Ray queries into the scene (`traceRay`, `shadowRay`, `MASK_...`), `triangleOf`, `sampleCoarse`, `random`. Only for passes that need `VK_KHR_ray_query`. |
| `iroha.screen_trace` | `traceScreen`: the march through the depth pyramid; `worldAt`, `viewDepthOf`, `reflectionDirection` |
| `iroha.airborne` | `airborneLight`: the light on a drop or puff in the air; `next`: random numbers |
| `iroha.lighting` | `distanceAttenuation`, `spotAttenuation`, `lightBounds`; clusters: `clusterSlice`, `sliceDepth`, `clusterIndex`; shadows: `sampleShadow` (3 × 3 tent PCF), `cascadeIndex`, `sunShadow`, `spotShadow`, `pointShadow` (cube map, tent filter in the plane facing the light), `localLightShadow` (point or spot), and for the fog `shadowVisibility` (one comparison), `cubeShadowVisibility`, `localLightShadowVolume` and `sunShadowVolume`; `orthoShadowThickness`, `perspectiveShadowThickness`, `cubeShadowThickness` (how far light travels from the first surface a shadow map saw to a point); `evaluateLights` (directional lights plus the fragment's cluster, returning a `Lighting`; the caustic light through `causticSurfaceLight`; light from behind diffusely transmitting surfaces, thin through the flipped-normal shadow, thick dimmed by the shadow-map thickness); `skyBackground` (the sky without its sun), `skyRadiance`; `shIrradiance` and `environmentIrradiance` (L2 SH); reflection probes: `probeLocal`, `probeWeight` (1 inside the volume, fading outward over the blend distance), `probeDirection` (parallax: the exit point of the reflected ray, seen from the capture point), `ambientRadiance` and `ambientIrradiance` (the probes in priority order, then the sky with the weight left); `evaluateAmbientLight(g, s, worldPos, V, skyOnly)` (image-based or hemispheric ambient, with specular occlusion; `skyOnly` mirrors reflections that point below the horizon, for water; `Lighting.reflectance` is its specular term's weight), with global illumination the probe grids give the irradiance and dim the sky (`iroha.gi`); `ambientReflection(g, worldPos, N, V, roughness)` (the probes' and environment's radiance that term reflects, which screen-space reflections swap out) |
| `iroha.custom` | For applications' surface shaders (see [hooks.md](hooks.md#27-custom-shaders-surface-shaders-and-pass-hooks)): re-exports `iroha.common`, `iroha.bindless`, `iroha.scene` and `iroha.pbr`; `CustomSurface` (the material's custom shader id, parameters and textures, uv, world position, normals, the direction to the eye, pixel, time and the scene globals), `customTexture(c, slot, uv, fallback)`, `customSunLight(c, out toLight, out radiance)` |
| `iroha.caustics` | Caustics shared by the photon passes, the forward shaders and the fog: `causticCoord` / `causticWorld` (world to and from the caustic light's clip space), `causticTexel`, `insideBox`, `behindTransmissive` (and filtered over 2 × 2 texels), `causticSurfaceLight` (a surface's visibility of the caustic light, rgb), `causticVolumeLight` (the same for a point in the fog) |

| Pass module | Entry points |
|---|---|
| `passes/fullscreen` | `vsMain` (fullscreen triangle), `psDebugUV` |
| `passes/light_sources` | `vsSource` (instanced camera-facing disk per point / spot light), `psSource` (additive, fog-attenuated): the `GpuScene` visible light emitters |
| `passes/sun_shafts` | `csMask`, `csBlur` (half resolution, two passes), `psComposite` (additive): the `GpuScene` sun shafts |
| `passes/clouds` | `csWeather`, `csShape`, `csDetail` (noise, once), `csTrace`, `csResolve`, `psComposite`: clouds; `csShadow`, `csState`, `csMap`, `csCube`: their light on the scene |
| `passes/blit` | `psBlit` (used by `Renderer::addBlitPass`), `psBlitSdr` (`Renderer::addSdrBlitPass` and the debug UI composite: sRGB SDR content encoded for the display mode, optionally premultiplied) |
| `passes/cull` | `csCull`: frustum culling and indirect command generation for every view (64 threads per group; dispatch y = view), for the camera also the first phase of occlusion culling; `csPyramid`: a level of the farthest-depth pyramid; `csCullLate`: the second phase |
| `passes/clusters` | `csClusterLights`: assigns point and spot lights to the light clusters (one thread per cluster) |
| `passes/shadow` | `vsShadow`, `vsShadowMasked`, `psShadowMasked` (alpha test): depth-only shadow-map rendering of `ScenePush::view` (strands widened toward the light, at least a texel: `shadowWorldPosition`); `vsShadowLayered`, `vsShadowMaskedLayered`: the same into layer `ScenePush::layer` (cube faces) |
| `passes/mesh` | `vsMesh` (vertex pulling; previous positions from `prevBaseVertex` for skinned and morphed draws; strands widened toward the camera, at least a pixel), `psOpaque` (also alpha-blended surfaces without OIT), `psMasked` (alpha test; probe captures and custom pipelines), `psMaskedDepth` (masked surfaces in the depth prepass: the alpha test alone, depth only; opaque ones have no fragment shader there; the scene pass then shades both with `psOpaque*` at depth `EQUAL`), `materialBaseColor` and `alphaTestFails` (the one alpha test every discarding entry point uses), `psTransmission` (refracts the background copy, per channel with dispersion; ocean draws: the water body under the surface, absorbed and scattered over the depth to the opaque scene), `psOit` (weighted blended OIT accumulation), `psOpaqueSubsurface` / `psMaskedSubsurface` (frames with subsurface materials: targets 2 and 3 get their scattering light and draw index + 1), `psOpaqueReflections` / `psMaskedReflections` (frames with screen-space reflections: targets 2 and 3 get the shading normal and the ambient specular reflectance with the roughness), `psOpaqueSubsurfaceReflections` / `psMaskedSubsurfaceReflections` (both: targets 2 to 5); lighting, fog, refraction and debug views. `vsProbe` (layered: each face's draws to its cube layer) with `psProbe` / `psProbeMasked` (one color target): reflection probe captures. Applications' surface shaders `#include` it with `IROHA_CUSTOM_SURFACE` / `IROHA_CUSTOM_COLOR` defined (the hooks `customSurface` and `customColor`) |
| `passes/subsurface` | `psSubsurface`: screen-space subsurface scattering (full screen, with `passes/fullscreen` `vsMain`, additive): a disk gather by each material's Burley profile, importance sampled through its inverse CDF |
| `passes/ground_tracks`, `passes/ground_puffs` | [Ground effects](hooks.md#ground-effects): `vsTrack`, `psTrack` (bands projected onto the depth buffer), `vsPuff`, `psPuff` |
| `passes/ray_reflections` | [Ray-traced reflections](hooks.md#ray-traced-reflections): `csTrace` (rays, and the shading of what they meet), `csFilter` (over the lobe's width), `csAccumulate` (earlier frames, for rough surfaces), `psComposite` |
| `passes/reflections` | Screen-space reflections: `csDepthPyramid` (closest depth of each 2 × 2, one level per dispatch), `csTrace` (one ray per pixel of the trace resolution, hierarchical march through the pyramid, scene color from the mip of the lobe's footprint; premultiplied radiance and confidence), `csTemporal` (reprojected history, neighborhood-clamped), `psComposite` (full screen, additive: roughness-aware bilateral gather, then reflectance × (reflected − confidence × `ambientReflection`)) |
| `passes/oit` | `psComposite`: weighted blended OIT composite (full screen, with `passes/fullscreen` `vsMain`) |
| `passes/sky` | `vsSky` (fullscreen triangle at the far plane), `psSky` (procedural or panorama sky, with velocity from camera rotation) |
| `passes/wind` | `csField`: the global wind's gusts around the camera, once per frame (`WindParts`, read by `iroha.scene`'s `windField`) |
| `passes/gi` | Ray-traced global illumination (pipelines only where the GPU has ray queries): `csTrace` (rays from the probes, lit where they hit), `csIrradiance`, `csDistance` (blend them into the probe atlases), `csClassify` (probe placement), `csProbeLight` (the probes' light along the axes), `csScreen` (the grids' light per 2 × 2 pixels of the depth prepass), `vsProbe` / `psProbe` (the probes as spheres) |
| `passes/fog` | `csColumns` and `csColumnTiles` (how far the fog can be seen, from the depth prepass), `csLightGrid` (global illumination in the fog, one thread per 2 × 2 × 2 froxels), `csScatter` (one thread per froxel), `csIntegrate` (one thread per froxel column): volumetric fog |
| `passes/caustics` | `vsCaustic`, `psCausticEmit` (transmissive front faces: normal and thickness, transmitted color, draw id), `psCausticBack` (back faces: normal), `csPhotons` (one thread per texel of the light's view), `csResolveMap` (5 × 5 depth-aware filter), `csResolveVolume` (3 × 3 per layer): caustics |
| `passes/environment` | `csCapture` (the sky into the cube map's mip 0), `csDownsample` (2 × 2 box, mip to mip), `csPrefilter` (GGX filtered importance sampling, one mip per roughness), `csSH` (one group of 64: L2 SH irradiance), `csBrdfLut` (split-sum table): image-based lighting; `csProbeCopy` (a probe's capture, with the sky where its depth is empty, into its source cube; the rest of the probe's filtering reuses the passes above) |
| `passes/post` | `csTaa`, `csHistogram` (16 × 16), `csExposure` (one group of 256), `csTonemap`, `csFxaa`: the `PostProcess` passes |
| `passes/post_dof` | `csFocus` (one thread), `csPrefilter`, `csTiles`, `csDilate`, `csGather`, `csComposite`: depth of field |
| `passes/post_motion_blur` | `csTiles`, `csNeighbor`, `csBlur`: motion blur |
| `passes/post_bloom` | `csDownsample`, `csUpsample`: bloom |
| `passes/post_oklab` | `csOklab`: the `PostProcess` Oklab grading (lightness, contrast, chroma, vibrance, hue, tints, gamut mapping) |
| `passes/post_quantize` | `csQuantize`: the `PostProcess` color quantization (levels or palette, Bayer or void-and-cluster dithering) |
| `passes/post_spikes` | `csDownsample` (half resolution), `csStreak` (one pass of a line), `csCombine`: the `PostProcess` diffraction spikes |
| `passes/ocean` | `csSpectrum` (h0 and ω per cascade), `csEvolve` (h(k, t) and the derivative spectra, two real fields per complex number), `csFft` (radix-2 inverse FFT of a row or column in shared memory, 128 threads), `csAssemble` (displacement, derivatives, Jacobian and foam): the `Ocean` cascades |
| `passes/ocean_shore` | `csShore` (the waves at a shore from the travel time to it: shoaling, breaking, run-up, foam with history), `csShoreDerive` (their slopes): one more cascade, in a window around the camera |
| `passes/depth_copy` | `csCopyDepth`: depth into an `R32F` image (`GpuScene`'s refraction depth: what is behind refracting surfaces) |
| `passes/skinning` | `csSkin` (64 threads per group, one per vertex): `GpuScene`'s skinning pass; blends the morph targets of one instance that have a weight, where they move the vertex (`MorphBlock` masks), then poses the vertex (linear blend of up to four joint matrices), writing it into the instance's range of the vertex buffer and last frame's position into another |
| `passes/water_spray` | `vsSpray`, `psSpray`: the drops and mist of `WaterSpray`, each worked out from its burst and the time since, lit by lights, shadows, ambient light and fog. |
| `passes/water_stream` | Compute: poses the rings of a `WaterStream` (joint matrices) and writes its normals, look (transmission, thickness) and coverage. |
| `passes/shallow_water` | `csSources`, `csAdvect`, `csHeight`, `csVelocity` (with the wind's drag) (per substep), `csBodies` (what `WaterBody` objects displace), `csQuery` (probes and the water around bodies), `csSurface`, `csBed`, `csStats` (16 × 16 groups, partial sums): the `ShallowWater` simulation |
| `passes/post_flare` | `csDownsample` (quarter resolution), `csGhosts`, `csBlur` (separable): the `PostProcess` lens flare |

## Conventions

- **One `.spv` per module, holding every entry point.** Each entry point keeps its
  source name, so a pipeline refers to `"vsMain"` or `"psDebugUV"` in the module, never `"main"`.
- **Entry point names:** `vs*` vertex, `ps*` fragment, `cs*` compute, `ms*`/`ts*` mesh and task.
- **Matrices are column-major,** to match glm. Write `mul(M, v)`: the matrix goes on the left.
- **Clip space is Vulkan's:** depth runs 0..1 (`GLM_FORCE_DEPTH_ZERO_TO_ONE`) and +Y points
  down in NDC. Projection matrices built by the engine account for this.
- **Depth is reversed:** near is 1, far is 0, tests use `GREATER_OR_EQUAL`. Shadow maps
  follow the same rule, so a comparison sampler with `GREATER_OR_EQUAL` returns 1 when
  the receiver is lit. A shadow-map lookup uses `uv = ndc.xy * 0.5 + 0.5` with no flip,
  because the map was rendered with the same clip-space convention.
- **Fullscreen passes** draw 3 vertices with `passes/fullscreen.slang`'s `vsMain`.
  It outputs `uv` with (0,0) at the top-left.
- **Scene data is read through pointers.** `ScenePush` holds a `SceneGlobals*`; the
  globals hold pointers to the vertex, draw, material, command, count, view, light,
  shadow, cluster, fog and caustics buffers. Pointer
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
  most 128 bytes, visible to every stage. Lay `T` out to match the C++ struct. Push
  constants follow **std430** rules, not scalar ones: `uint`/`float` are 4-byte aligned,
  pointers and two-component vectors (`uint2`, `float2`) 8-byte aligned, and three- and
  four-component vectors 16-byte aligned. glm vectors are only 4-byte aligned in C++, so
  add explicit `pad` members where needed and `static_assert` the offsets (see
  `engine/src/render/post_process.cpp`). Memory read through pointers is scalar.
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

Modules land in the engine's shader folder by default, where `PipelineManager` finds
them by name (`"game/water"`). With an `OUTPUT_DIR` of your own, add that folder with
`PipelineManager::addSearchPath` or `RendererConfig::shaderSearchPaths`.

## Custom material shading

To shade your own materials inside the scene's passes, write a surface shader: a module
that defines `customSurface` and/or `customColor`, says which with
`#define IROHA_CUSTOM_SURFACE` / `#define IROHA_CUSTOM_COLOR`, imports `iroha.custom` and
ends with `#include "passes/mesh.slang"`. Compile it like any other module and pass its
name to `GpuScene::setSurfaceShader`. The sandbox's `apps/sandbox/shaders/sandbox/surface.slang`
is a complete example; [hooks.md](hooks.md#27-custom-shaders-surface-shaders-and-pass-hooks)
documents the hooks, `CustomSurface` and the pass hooks for full-screen and compute passes.

## Runtime compilation (hot reload)

With `IROHA_SHADER_HOT_RELOAD` (default ON), the engine links Slang through the same
`iroha_slang_compiler` library that `iroha_shaderc` uses, with the same options plus
debug info (so RenderDoc shows Slang source).
When `RendererConfig::shaderHotReload` is on (debug builds), saving a `.slang` file
recompiles it and rebuilds the pipelines that use it; a compile error is logged and the
previous pipeline keeps running. Watched folders are the engine's `shaders/` (development
builds) plus `RendererConfig::shaderSourceDirs` and folders added with
`PipelineManager::addSourcePath`. A surface shader recompiles when it or any engine
module it includes or imports changes. Build-time SPIR-V stays the shipping
path: a release build can turn the option off and drop the Slang runtime library.

On Windows, call `iroha_copy_slang_runtime(<exe>)` so the Slang DLLs sit next to your
executable.
