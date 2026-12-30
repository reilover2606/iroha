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

SDL's audio backends (PulseAudio, ALSA, sndio) are disabled in `conanfile.py`: sound goes through
miniaudio, a header-only package that finds the system's sound libraries at run time. Nothing to
install. On a Linux machine without a sound card, those libraries print a few harmless lines
(`ALSA lib ...`, `jack server is not running`) at startup; `--no-audio` avoids them.

Physics (M40) uses Jolt Physics from ConanCenter. Its prebuilt package needs a processor with AVX2
(Intel since 2013, AMD since 2015). After updating iroha from before M40, run `conan install` again: without it,
CMake stops with "Could not find a package configuration file provided by Jolt".

Splitting meshes into clusters (M44) uses meshoptimizer from ConanCenter: after updating iroha from before M44, run
`conan install` again.

### Lua

`iroha::lua` (M41) is the engine's functions for Lua scripts, a library of its own. Conan installs Lua 5.4.8 for it; after
updating iroha from before M41, run `conan install` again. Without Lua the engine builds as before, and CMake says
`no Lua ... so no iroha::lua`.

An application with Lua of its own must share it, since two copies in one program crash. The engine takes the CMake
target `lua::lua` (what Conan's `lua` package makes) if your project has it, or finds it in your `conanfile`:

```python
self.requires("lua/5.4.8", force=True)  # force: sol2's recipe asks for another 5.4
```

If your Lua is a target of another name, define it before `add_subdirectory(iroha)` and say so: `set(IROHA_LUA_TARGET my_lua)`.
Any 5.4 will do. `-DIROHA_LUA=OFF` leaves the library out; `conan install ... -o "&:with_lua=False"` leaves out the package.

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
| `--capture F` | Screenshot frame 30 (or the last frame) to `F`, a `.png` or `.ppm` file (`Renderer::requestScreenshot`: after post-processing, without the debug UI). |
| `--capture-frame N` | With `--capture`: that frame instead of frame 30. |
| `--capture-region X,Y,W,H` | With `--capture`: only that rectangle, in pixels from the top-left corner (clipped to the screen). |
| `--no-gui` | Disable the Dear ImGui debug UI. |
| `--no-shadow-reuse` | Draw every shadow map every frame (`ShadowSettings::reuse`). Also in the GUI, to compare frame times. |
| `--no-opaque-prepass` | Shade opaque surfaces without a depth prepass (`SceneView::opaqueDepthPrepass`). Also in the GUI, to compare frame times. |
| `--no-masked-prepass` | Draw alpha-masked surfaces in one pass with discard instead of a depth prepass then shading at depth `EQUAL` (`SceneView::maskedDepthPrepass`). Also in the GUI, to compare frame times. |
| `--gui-max-textures N` | Textures the debug UI can show at once (`RendererConfig::guiMaxTextures`, default 1024). |
| `--world-offset X,Y,Z` | Move every root entity and the camera by this many metres, to check precision far from the world origin (shadows, sky). Water and ocean stay where they are. |
| `--model PATH` | Load a glTF 2.0 file (`.gltf` or `.glb`); repeatable. Default: `apps/sandbox/assets/test_scene.glb`. |
| `--grid N` | Place an N x N grid of copies of every model (culling stress test). |
| `--lights N` | Add N random point lights over the scene (clustered lighting stress test). |
| `--sky PATH` | Use an equirectangular image (`.hdr`, `.ktx2` or LDR) as the sky. |
| `--sun AZ,EL` | Sun azimuth and elevation in degrees (default `50,50`). |
| `--view X,Y,Z,TX,TY,TZ` | Start the editor camera at X,Y,Z looking at TX,TY,TZ (close-up captures). |
| `--debug-view N` | Start in a debug view: 0 lit, 1 base color, 2 normals, 3 metallic, 4 roughness, 5 occlusion, 6 emissive, 7 UV, 8 draw id, 9 material id, 10 lights per cluster, 11 shadow cascades, 12 clusters, 13 fog transmittance, 14 caustics, 15 ambient light alone, 16 light under or through surfaces alone (subsurface scattering and diffuse transmission), 17 sheen alone, 18 anisotropy (strand) direction, 19 screen-space reflections alone. |
| `--no-occlusion` | Draw also what is hidden behind other objects (`SceneView::occlusionCulling`). Also in the GUI, to compare frame times. |
| `--no-cull` | Start with GPU frustum culling off. |
| `--no-shadows` | Start with shadows off. |
| `--min-caster-texels N` | Shadow casters fewer than N shadow-map texels across are skipped (`ShadowSettings::minCasterTexels`, default 2; 0 = draw every caster). |
| `--paused` | Start with simulation time paused, so animated objects hold still (deterministic captures). |
| `--self-test` | Exercise runtime paths: async model load and removal from tiny geometry buffers (so they grow), re-instancing, material edits, adding and removing lights (a shadow-casting point light's cube map checked to be drawn), fog volumes and cameras, an orthographic camera, re-parenting (cycles must be refused, world transforms kept), every anti-aliasing mode, tonemapper and exposure mode, a debug view, a lighting preset change, a fast 85 mm f/1.4 lens with auto focus and a long shutter (depth of field, motion blur and bloom on, then off), the fog transmittance view, fog volume edits with the fog's shadows, local lights and the fog itself toggled, a material made transmissive and another blended with transmission (moving draws between buckets), order-independent transparency and refraction toggled off and back on, caustics checked to run (a region fitted around the glass) at the default and a short range, with the fog's caustic volume and then caustics off, a material given dispersion, image-based lighting checked to run, to skip refiltering on an intensity change and to refilter on a sky color change (in the ambient debug view), the hemispheric ambient and the no-sky fallback, a KTX2 sky (`apps/sandbox/assets/test_sky.ktx2`, Basis Universal ETC1S transcoded at load: checked to be block-compressed unless the target is `none`, to refilter the environment and to be freed), sun shafts (the editor camera leveled toward a low sun, checked to be drawn, then fewer samples and shorter rays), lens flare toward that sun (strong ghosts without halo or color fringes, then lens dirt lit by bloom alone from a user mask, a small checkerboard image), diffraction spikes (a point light with a visible bulb added in front of the camera and checked to be drawn, four rotated spikes without the aperture factor, then eight long colorless ones with the light turned into a spot facing away), color quantization (3-3-2 levels with animated blue-noise dithering after FXAA, the palette parser checked on each text format and on malformed input, the test palette by sRGB distance with a 4 × 4 Bayer matrix, then two colors by Oklab distance without dithering), Oklab grading alongside each of those quantization steps (contrast, chroma, hue and tint; then greyscale with split toning and per-channel clipping; then lightness and chroma pushed past an scRGB peak below paper white, with gamut mapping), and display output: HDR10 then scRGB requested (checked to be granted, or to fall back to SDR when the display has no HDR), both encoded through the HDR preview with FXAA on the encoded image, paper-white and peak changes (a peak below paper white checked to be clamped), then the command line's settings restored, and shallow water (a 48 × 48 pond and a flat 16 × 16 basin with open edges; a bad resolution and a wrong-sized bed checked to be refused; the open basin checked to lose water, the pond to keep its volume to 0.1 % and stay calm; then a splash, a source and rain checked to add their volume, the bed replaced, the edges opened, and the water destroyed with its instances), and an FFT ocean (a small one, 64 texels and 2 cascades; a bad resolution, cascade count, patch sizes and mesh resolution checked to be refused; a 10 m/s wind toward 30° checked to be followed at once, with a plausible wave height and the waves handed to the scene; a coast given to it, a bad seabed refused, depth, distance and travel time checked at sea, in the surf and on land, the hollow checked to stay dry, and a higher sea level to move the waterline inland; then a 15 m/s wind toward 120° checked to regenerate the spectrum with higher waves, and the ocean destroyed with its instance and waves), and skinning (the tentacle checked to be instantiated with its four-joint skin and posed by its bent joints, with bounds that follow the pose; a joint turned and checked to re-pose the mesh and move its bounds, then checked to cost no skinning work once still; the skin removed and the bind pose checked to return), and morph targets (the tentacle's swell target and the blob's three named targets checked, with the blob's node weights applied over the mesh's defaults; new weights checked to reach the instance and move its bounds, and to cost nothing once still; a skin pose refused by the morph-only blob and morph weights by a plain mesh), and subsurface scattering (the wax's profile checked against its volume's attenuation, the leaves checked to transmit without scattering, subsurface draws counted, the pass checked to run, then to be skipped when turned off), and sheen (the velvet's sheen color and roughness checked, the satin cushion's one texture checked to be bound as two, sRGB color and linear roughness, and a material without the extension checked to have none), and screen-space reflections (traced at half resolution with a depth pyramid in the lit view, at full resolution without the history, in their debug view, and skipped when off), and anisotropy and hair (the brushed steel's and gold's anisotropy and direction texture, a hair card's `iroha_hair` extras and rotation, the strand hair ball's widths and hair material, hair and strand draws counted, and bad strand meshes checked to be refused), and custom shaders (a missing surface shader module checked to be refused and to keep the current one, the app's module found by name, a missing search path refused; then the sandbox's surface shader and hook passes turned on for frames 21 to 31, each hook point checked to run, the demo materials checked to carry their custom shader ids, and the engine's mesh shader restored), and wind (the leaves' bend, flutter, frequency and stem size loaded from their material's extras, none on other materials), and clear coat (the car paint's factors, the orange peel's coat normal map and scale, the lacquered tiles' weight and roughness from one texture uploaded once, no coat on materials without the extension, then two frames in the clear coat debug view), and screenshots (a whole-screen one, a region, a region past the screen's corner checked to be clipped, all checked to be the same frame's pixels, one off the screen checked to fail, one written as PNG into a new folder, and requests to refuse: an unsupported file type, no file and no callback, an empty region), and the opaque and masked depth prepass (checked to run, then to be skipped when off), and debug UI textures (registered up to `guiMaxTextures`, each with its own id, the next one checked to be refused with a message, the removed ones checked to wait for the GPU and then be freed and reused; without the UI, checked to be refused), and reflection probes (a box and an ellipsoid probe checked to be captured in one frame, ready and blended; the ellipsoid moved and checked to be captured again, an intensity change checked not to be; a sky color change checked to recapture both, hemispheric ambient checked to blend none; then one removed with its entity and the other by removing its component). Exits with code 4 if a check fails. Use with `--strict` and `--frames 40` or more. |
| `--preset NAME` | Lighting and camera preset: `day` (default: 110 000 lux sun, f/16 1/125 s ISO 100), `sunset`, `night` (moonlight, f/1.4 1/8 s ISO 3200). |
| `--tonemapper T` | `none`, `reinhard`, `aces`, `agx` (default), `neutral`. |
| `--aa MODE` | `none`, `fxaa`, `taa` (default). |
| `--auto-exposure` | Histogram auto exposure instead of the camera's settings. |
| `--aperture N` | f-stop of the starting camera. The shutter speed changes with it so the exposure stays the same (aperture priority). |
| `--focus M` | Focus distance in meters (manual focus). |
| `--focal-length MM` | Lens focal length in millimeters on the 24 mm-high sensor (sets the field of view). |
| `--shutter S` | Shutter speed in seconds (changes the exposure and the motion blur). |
| `--auto-focus` | Focus on whatever is at the center of the image. |
| `--no-dof`, `--no-motion-blur`, `--no-bloom` | Start with that effect off. |
| `--no-fog` | Start with volumetric fog off (it is on by default in the sandbox). |
| `--no-fog-skip` | Compute the fog hidden behind geometry too (`VolumetricFogSettings::skipHidden` off), to compare. |
| `--fog-density D` | Height fog extinction in 1/m, instead of the preset's (day 0.004, sunset 0.01, night 0.015). Visibility is about 3 / D meters. |
| `--fog-volume` | Add a box of fog over the loaded models, glowing faintly blue. |
| `--no-oit` | Alpha blend blended materials in draw order instead of weighted blended order-independent transparency. |
| `--no-refraction` | Transmissive materials do not refract: no background copy, shaded as opaque. |
| `--no-caustics` | Start with caustics off. |
| `--no-sun-shafts` | Start with sun shafts off. |
| `--no-subsurface` | Start with subsurface scattering off (subsurface materials shade with plain diffuse light; diffuse transmission stays). |
| `--no-reflections` | Start with screen-space reflections off (the ambient light reflects the environment alone). |
| `--probes` | Add a reflection probe room 9 m past the scene (red, green and blue walls, a polished floor, a mirror block and a rough gold one, lit by a lamp) with a box probe fitted to it and an ellipsoid probe over its open side, and start the camera looking into it. |
| `--gi` | Ray-traced global illumination, if the GPU has ray queries (a warning otherwise). `--probes --gi` shows it in a room. |
| `--gi-probes` | The same, with its probes drawn as spheres. |
| `--no-wind-map` | Compute the wind at every vertex instead of once per frame (`Wind::map` off), to compare. |
| `--gi-full` | Global illumination with full lookups per pixel (`halfResolution` off), to compare. |
| `--gi-grids N`, `--gi-rays N` | Its grids (1 to 6) and rays per probe (32 to 512). |
| `--hall` | Add a closed dark hall lit by twelve candles, with a figure pacing in it, and start the camera inside: the hard case for global illumination's steadiness. Use with `--preset night --gi`. |
| `--max-frame-delta S` | A frame advances time by at most S seconds (`ApplicationConfig::maxFrameDelta`, default 0.25). With a value every frame exceeds, such as 0.02 on a software GPU, runs repeat exactly: for comparing captures. |
| `--no-shadow-split` | Draw still and moving shadow casters together (`ShadowSettings::splitMoving`). Also in the GUI. |
| `--shadow-margin F` | How much more than needed the sun's shadow maps cover, to stay in place while the camera moves (`ShadowSettings::cascadeMargin`; 0 = follow it). Also in the GUI. |
| `--churn N,F` | N patches of ground beside the scene, destroyed and created anew every frame (until frame F, if given), as a game does that streams its world. Logs the CPU time that takes, and fails if any of it waits for the GPU. |
| `--no-shadow-stagger` | Far sun shadows follow moving casters every frame (`ShadowSettings::staggerCascades`). Also in the GUI. |
| `--walk M,D` | The camera walks M meters and turns D degrees every frame, whatever the frame rate; logs how many shadow views the walk drew. For timings and comparisons: `--walk 0.08,1` is a brisk walk at 60 frames a second. |
| `--town` | Add a hundred houses with things in them, 1900 draws, and start the camera in a street: a case for occlusion culling. |
| `--occlusion-test` | Implies `--town --paused --aa none`. Move, turn and cut the camera through the town while objects move, with occlusion culling and then again without it, and compare all frames. Exits with code 4 when a pixel differs. Use with `--frames 110`. |
| `--ruins` | Add walls of rough bricks, 3 million triangles in 11 draws, and start the camera at one: a case for cluster culling. |
| `--ruins-pose N` | Start at one of the 24 places of `--cluster-test`, and wait for the background threads that split the meshes. |
| `--cluster-test` | Implies `--ruins --paused --aa none`. Move, turn and cut the camera through the ruins with cluster culling and then again without it, lit and as normals, and compare all frames; then with detail levels, which must be nearly the same. Exits with code 4 when they differ. Use with `--frames 160`. |
| `--detail N` | `SceneView::detailError` and `ShadowSettings::detailError`: pixels and shadow texels that detail levels may be off. 0 = all triangles. |
| `--shadow-detail N` | `ShadowSettings::detailError` alone. |
| `--no-clusters` | Draw meshes as a whole (`SceneView::clusterCulling`). |
| `--cluster-commands N` | `GpuSceneConfig::maxClusterCommands`. |
| `--ray-reflections` | [Ray-traced reflections](hooks.md#ray-traced-reflections) (needs a GPU with ray queries). `--reflection-bounces N`: mirrors deep. `--shade-reflections`: shade every hit anew, also what is on screen. |
| `--mirrors` | A room with facing mirrors, a polished floor, metals, someone walking, and the viewer, whom only the mirrors show. `--mirrors-behind`: the big mirror's picture seen directly. |
| `--mirror-test` | Compare the two and quit (exit code 4 if they differ). |
| `--drift` | `--vehicles`, with the car spinning its tires in circles: skid marks and smoke |
| `--vehicle-lights` | `--vehicles` with the lamps on (try `--preset night`) |
| `--track-samples` | Tracks on a sheet of each kind of ground, in the middle of the course |
| `--crash N` | `--vehicles`, with the car going into a concrete block at N m/s. The "Physics" panel does it again, and repairs. |
| `--wet`, `--no-ground-effects` | Spray instead of dust and smoke; none of it |
| `--geometry-test` | Create, replace and destroy 24 large meshes, and check that the memory of the vertex and index buffers follows. Quits when it is done, after about 300 frames. Exits with code 4 on a failed check. |
| `--no-sparse-geometry` | `GpuSceneConfig::sparseGeometry` off: those buffers are copied to larger and smaller ones. |
| `--shadow-test` | Implies `--hall --paused`. Change one thing every third frame (a figure, its material, a candle, the camera) and check that the shadow maps showing it, and no others, are drawn again; then let a figure pace, move a wall behind it, turn the sun slowly and walk the camera. Exits with code 4 if too much or too little is drawn. Use with `--frames 128`, with `--preset night` for the strictest checks. |
| `--hall-dark N` | Put the candles out at frame N. |
| `--steadiness N` | Over the last N frames, measure how much 16 × 16 pixel patches of the image change, and log it at the end (with `--hall-dark`, also the mean light of each frame). Use with `--frames` and `--paused`. |
| `--timings` | Log the GPU time of every pass at the end, averaged over the second half of the run (with `--frames`), and the rays traced. Also how often the vertex and fragment shaders of the scene passes ran in the latest frame, per pixel (overdraw). |
| `--no-ray-tracing` | Do not use the GPU's ray queries even if it has them. |
| `--size WxH` | Window size (default 1600x900). |
| `--no-probes` | Start with reflection probes off (the sky lights everything). |
| `--characters N` | N × N robots (N up to 32) from `assets/character.glb` playing glTF animations: idle, walk and run in turns, some waving, all blinking. |
| `--faces N` | N × N heads (N up to 16) of 8 k vertices with 52 morph targets each, all animated: a stress test for blend shapes. |
| `--field N` | `--vegetation` with N × N patches of the grass (N up to 32, 6000 blades each): a stress test for overlapping surfaces and vertex work. |
| `--vegetation` | Add a meadow beyond the scene (toward -z): 6000 grass blades on a dirt slab, each swaying as a stem of its own (`windGroup` 7), and three trees (trunk and leaf-card canopy) swaying with the wind (`--wind` sets it), and start the camera looking at it. Also in the GUI (Wind and ocean). |
| `--custom-shaders` | Start with the sandbox's custom shaders on: its surface shader (`sandbox/surface.slang`: toon bands on the pyramid, scrolling glowing stripes on the painted blocks) and its hook passes (`sandbox/hooks.slang`: depth outlines after the opaque scene, chromatic fringes before tonemapping, a vignette after it). Also in the GUI. |
| `--shaft-intensity X` | Optical depth of the haze that makes the sun shafts (default 0.05; 0.02 clear air, 0.1 hazy). |
| `--no-lens-flare` | Start with lens flare (ghosts, halo and lens dirt) off. |
| `--no-lens-dirt` | Start with lens dirt off (`dirtIntensity` 0). |
| `--flare-intensity X` | Share of a source's light in each ghost (default 2e-4). |
| `--quantize MODE` | Color quantization: `off` (default), `levels`, `palette`. |
| `--levels R,G,B` | Levels per channel (default 8,8,4: 256 colors); turns `levels` on. |
| `--palette FILE` | Quantize to a palette: `.hex`, `.gpl`, Paint.NET `.txt` or an image of up to 256 colors; turns `palette` on. Without it, `--quantize palette` uses `apps/sandbox/assets/test_palette.hex` (16 colors). |
| `--dither NAME` | Quantization dither: `none` (keep banding), `bayer` (default) or `blue-noise` (void-and-cluster). |
| `--bayer-size N` | Bayer matrix size: 2, 4 or 8 (default). |
| `--oklab` | Turn on color grading in Oklab after tonemapping (with the defaults, which change nothing). Each `--oklab-*` option below also turns it on. |
| `--oklab-lightness X` | Multiply Oklab lightness (default 1). |
| `--oklab-contrast X` | Contrast around 18% grey (default 1). |
| `--oklab-chroma X` | Multiply chroma (0 = greyscale, default 1). |
| `--oklab-vibrance X` | Extra chroma for muted colors (default 0). |
| `--oklab-hue DEG` | Rotate hues (default 0). |
| `--oklab-tint A,B` | Oklab a, b tint, a white balance (e.g. `0.02,0.03` for warmer). |
| `--no-gamut-mapping` | Clip each channel instead of lowering chroma to fit the display. |
| `--shallow-water` | Add a 10 m pond simulated with the shallow water equations (`ShallowWater`) behind the test scene: a dam break across a basin with an island and a beach, and a spring. Without `--view`, the camera starts looking at it. |
| `--water-cells N` | The pond's resolution, N × N cells (default 128; 2 to 4096). Implies `--shallow-water`. |
| `--water-open` | The pond's edges let water out instead of reflecting it. Implies `--shallow-water`. |
| `--river` | Add a river (`ShallowWater` with an inflow, an open edge and foam): banks, rocks, a drop with rapids and a cliff with a waterfall (`WaterStream`). The camera starts there. |
| `--sounds` | A humming ball that circles the scene and passes behind a wall, and music (made in code); the sounds of water and wind in scenes that have them (try it with `--river`, `--faucet`, `--wading` or `--ocean --shore`). The "Sound" panel has the volumes, the echo, underwater and Doppler, plays each of the engine's sounds, lets the camera walk on a surface, and plays files. |
| `--no-audio` | Without sound. |
| `--sound-test` | Play, mix and measure without a window or a sound device, then exit (4 if a check fails). Takes a few seconds. |
| `--sound-demo F` | Mix three minutes of examples into the WAV file `F`, then exit. |
| `--physics` | Add a yard with crates, a brick wall and a wrecking ball, a door, stairs, a lift, a seesaw, a pad that lights up, and a robot that walks through it by itself. Arrows walk it (right Shift runs), Space jumps, X ducks, B throws a ball from the camera. The "Physics" panel starts over, blasts, changes gravity and draws the outlines of what collides. Add `--sounds` to hear it. The camera starts there. |
| `--vehicles` | Add a course with a car, a motorcycle and a truck with a trailer that drive round by themselves, over a jump, through crates, gravel and snow. The camera follows one: C changes to the next, then flies freely. Arrows drive it, Space is the hand brake, R puts it back on its wheels. The "Physics" panel tunes it. Add `--sounds` to hear it. |
| `--trains` | Add an oval of track with a platform and a siding. A passenger train goes round and stops at the platform; a shunter and three freight cars stand in the siding. C changes the camera (beside the train, cab, platform, shunter, free), up and down drive the watched train, Space brakes, X is the emergency brake, V throws the switches. |
| `--rush N`, `--wreck`, `--train-time N` | `--trains`, with the train at N m/s without a stop (from 21 or so it leaves the curve); with the switches set to the occupied siding; begun N seconds later. |
| `--rail-test` | Tracks, switches, couplers, brakes, grip and accidents without a window or a GPU, then exit (4 if a check fails). Takes a few seconds. |
| `--rail-scene-test` | Check trains and tracks in a scene, the demo and the scripts' functions, then exit (4 if a check fails). Needs a GPU; part of `--self-test`. |
| `--cloth` | Add a stage with a flag, washing on a line, a curtain a robot walks through with a scarf in the hand, a laid table, silk over a ball, a ball in a hammock and a cart under sail. V throws a ball. |
| `--cloth-test` | Hang, drape, blow, load and tear cloth without a window or a GPU, then exit (4 if a check fails). Takes half a minute. |
| `--cloth-scene-test` | Check cloth in a scene and what is drawn of it, then exit (4 if a check fails). Needs a GPU; part of `--self-test`. |
| `--clothes` | Add a stage where people in shirt, skirt and cape stand, walk, run, spin, bend, wave and sit. The "Physics" panel gives them a belly, lets all do the same, and changes between cloth and plain skinning. The camera starts there. |
| `--clothes-test` | Dress a mannequin that does all of this, at 8 to 144 frames per second and as an editor would, without a window or a GPU, then exit (4 if a check fails). Takes half a minute. |
| `--clothes-scene-test` | Check clothes in a scene and what is drawn of them, then exit (4 if a check fails). Needs a GPU; part of `--self-test`. |
| `--ragdolls` | Add a stage where robots go their rounds, are knocked down by balls, fall down stairs, and get up again; one hangs from a bar, one has a limp arm. V throws a ball, K knocks everybody down. In `--vehicles`, a crash (or T) throws the rider off the motorcycle; R puts them back. |
| `--ragdoll-test` | Check ragdolls and exit (4 if a check fails). Needs a GPU, as models do; part of `--self-test`. |
| `--vehicle-test` | Accelerate, brake, turn, climb, jump and lean without a window or a GPU, then exit (4 if a check fails). Takes a second. |
| `--vehicle-scene-test` | Check vehicles' lamps, tracks and damage in a scene, then exit (4 if a check fails). Needs a GPU; part of `--self-test`. |
| `--script F` | Run a Lua file with the engine's functions ([scripting.md](scripting.md)). `apps/sandbox/assets/scripts/guard.lua` is a guard who walks his round, sees a visitor and runs after him. Its globals `eye` and `target` place the camera. Exits with 4 after an error in the script. |
| `--script-test` | Check vectors, events, timers, sounds, errors and lifetimes of the Lua functions without a window or a GPU, then exit (4 if a check fails). `--self-test` checks the rest. |
| `--floaters` | Implies `--ocean`. Add a boat, a raft, crates and buoys that ride the waves; with `--shore` off its beach. |
| `--ocean-test` | Implies `--floaters --shore`. Compare `Ocean::surfaceAt` with the sea as drawn, at sea, in a storm, in the shallows, in the surf and at cliffs, and check that things float on it, then exit (4 if a check fails). Needs `--frames 110`. |
| `--clouds NAME` | A sky with clouds: `clear`, `fair`, `scattered`, `broken`, `overcast`, `rain`, `storm`, `mackerel` or `veiled`. The GUI changes from one to another. |
| `--cloud-quality N` | 0 low, 1 medium (default), 2 high, 3 cinematic (`CloudSettings::setQuality`). |
| `--moon AZ,EL,LUX` | Add a moon (`SceneEnvironment::moonLight`) at this azimuth and elevation in degrees, e.g. `180,35,0.25`. |
| `--day S,T` | Let a day pass in S seconds, from T on (0 = sunrise, 0.25 = noon, 0.5 = sunset), with sun, moon, sky colors and automatic exposure. |
| `--cloud-test` | Check the clouds' coverage, brightness, heights, map, that nothing trails after moving, shadows and ambient light, sun and moon at dusk, and the CPU's answers, then exit (4 if a check fails). Needs `--frames 500`. |
| `--cloud-gallery DIR` | Save a picture of each kind of sky, from below, above and among the clouds. Needs `--frames 200`. |
| `--physics-test` | Drop, stack, walk, float and measure without a window or a GPU, then exit (4 if a check fails). Takes seconds. |
| `--wading` | Add a pool with a robot wading through it, and balls and crates that float in it (`WaterBody`, `WaterPhysics`, `WaterSpray`). The camera starts there. |
| `--faucet` | Add a tap running into a sink (`WaterStream` pouring into a `ShallowWater` with a drain). The camera starts there. |
| `--water-rain` | Raindrops on the pond (40 per second). Implies `--shallow-water`. |
| `--ocean` | Add an FFT ocean (`Ocean`) around the test scene, at y = −3 (under the platform), following the global wind. Without `--view`, the camera starts at the platform's edge looking out to sea. |
| `--ocean-resolution N` | Texels per side of each ocean cascade: 64, 128, 256 (default) or 512. Implies `--ocean`. |
| `--shore` | A 240 m coast in that ocean (`Ocean::setSeabed`): a beach, a headland with cliffs, rocks and a dry hollow below sea level. Without `--view`, the camera starts on the beach. Implies `--ocean`; also in the GUI (Wind and ocean). |
| `--wind S,DEG[,T]` | The global wind (`Scene::settings.wind`): speed in m/s, the direction it blows toward in degrees (0 = +X, 90 = +Z) and optionally the gusts' turbulence (0 to 1, how much the fronts curl and break). Default 5,0,0.5. |
| `--no-spikes` | Start with diffraction spikes off. |
| `--spike-points N` | Number of diffraction spike points: 4 or 6 (default 6; 2 to 8). |
| `--light-source-radius X` | Radius in meters of the visible bulb of point and spot lights (the test scene's, added and random lights; random ones get half). Default 0.03; 0 = lights not drawn. |
| `--hemisphere-ambient` | Light surfaces with the hemispheric ambient colors instead of image-based lighting from the sky. |
| `--texture-compression C` | Transcode target for Basis Universal KTX2 textures: `bc` (BC7), `astc` (ASTC 4x4), `etc2`, `none` (uncompressed RGBA8). Default: the best the GPU supports (`GpuScene::textureCompression()`). A target the GPU cannot sample makes those textures fail to load (with a warning), which is useful only for testing. |
| `--false-color` | Start with the exposure false-color view (stops from middle grey; an app-side shader). |
| `--display MODE` | Swapchain output: `sdr` (default), `hdr10` (PQ, BT.2020) or `scrgb` (linear FP16). Falls back to SDR, with a warning, when the display does not offer it (HDR must be on in the OS). |
| `--paper-white N` | Brightness of scene white and of the debug UI in HDR, in nits (default 203). |
| `--peak N` | The display's peak brightness in nits (default 1000); highlights roll off toward it. |
| `--hdr-preview MODE` | On an SDR display, encode the image for `hdr10` or `scrgb` anyway and show an SDR view of that signal (an app-side shader decodes it; captures too). Exercises the HDR output path on any machine. |
| `--hdr-preview-stops S` | Scale the preview by 2^S: `-log2(peak / paper white)` (about -2.3 at the defaults) shows the display's peak as white, so highlights above paper white become visible. |

Sandbox controls: hold the **right mouse button** and use **W A S D** (and **Q E** for
down and up) to fly the active camera, **Shift** to go faster and the **wheel** to change
speed. **C** switches to the next camera, **L** adds a shadow-casting point light in front of the
camera, **F** frames every model, **Esc** quits, **F11** toggles fullscreen, **F12** saves
a screenshot of the whole screen to `screenshots/` (the GUI's Display panel also captures a
region you type in), **P** pauses simulation and **F5** recompiles all shaders. Drop a `.gltf` or `.glb` file on the window
to load it (it is decoded on a worker thread), or an `.hdr` or `.ktx2` panorama to use it
as the sky. The sandbox gives glTF point and spot lights shadows (glTF has no such
flag). It starts with an editor camera at the pose of the first glTF camera, and
a shadow-casting sun in daylight units (see [hooks.md](hooks.md#physical-units)).

The debug UI has panels for the view (debug views, presets, anti-aliasing and TAA
settings, tonemapper, exposure mode and auto-exposure parameters, with a live luminance
histogram; lens effects: depth of field with manual or auto focus, motion blur and
bloom), cameras (switch, add, delete, projection, FOV or focal length, aperture with an
option to keep the exposure, shutter speed, ISO and focus distance), lighting
(add point, spot and directional lights, random light sets, the sun, sky, image-based or hemispheric ambient,
shadow, volumetric fog, transparency and caustics settings, and a button that adds a fog volume), models and materials (with transmission, ior, thickness, attenuation and dispersion), and an **Outliner** window: the entity tree
(drag an entity onto another to re-parent it) with an inspector for the transform, mesh,
light, fog volume and camera of the selected entity.

Edit any `.slang` file under `shaders/` or `apps/sandbox/shaders/` while the sandbox
runs and the affected pipelines are rebuilt within a quarter of a second.

### The test scene

`apps/sandbox/assets/test_scene.glb` is generated by `tools/assets/make_test_scene.py`
(Python 3 with NumPy and Pillow, and the KTX-Software `ktx` tool on `PATH` or in
`KTX_TOOL`; the Conan `ktx` package ships it in its `bin` folder). It covers textured ground with a normal map,
dielectric and metal roughness ramps, a crate with every texture slot and
`KHR_materials_emissive_strength` (its base color is an ETC1S KTX2, its normal and
metallic-roughness maps UASTC + Zstandard KTX2s, all with mips, through
`KHR_texture_basisu` with PNG fallbacks), a node hierarchy whose children share a mesh, alpha
masked and blended double-sided materials, refractive glass (a solid ball with
`KHR_materials_transmission`, `_ior` and `_volume` absorption, and a rough frosted block
with transmission and thickness maps), caustic casters (the ball with slight
`KHR_materials_dispersion`, a strongly dispersive prism on two posts that throws a band
with rainbow edges, and an aquarium: opaque walls, sand and pebbles, a blended glass
front, a single-sided water surface with a ripple normal map, and an empty
`underwater fog` node), a non-indexed mesh without normals, a skinned tentacle (a tapered
tube on a chain of four joints: `JOINTS_0` as bytes, `WEIGHTS_0` as normalized shorts, an
all-zero second joint set, inverse bind matrices, joints bent in the default scene, and a
"swell" morph target), a morph-target blob (a "squash" target with position and normal
offsets, a "spikes" target with positions only, and a "rest" target whose accessor has
no buffer view; names in `extras.targetNames`, node weights overriding the mesh's),
subsurface materials (a wax sphere and a jade cube: `KHR_materials_diffuse_transmission`
inside a `KHR_materials_volume`, which the loader turns into scatter profiles; the
tentacle is fleshy the same way, and the leaf cards transmit light thin-walled and sway with the wind, from their material's extras `iroha_wind`), cloth
(`KHR_materials_sheen`: a velvet sphere and a satin cushion whose sheen color and
roughness come from one striped texture), anisotropic metal (`KHR_materials_anisotropy`: a brushed steel plate whose direction texture runs in circles and a gold sphere), clear coat (`KHR_materials_clearcoat`: a car paint sphere, a blue sphere whose coat has an orange-peel normal map, and a tiled plate under a flat coat whose weight and roughness come from one banded texture), hair cards (alpha-masked strand quads with a hair material from `extras.iroha_hair`), a punctual light and a camera. The sandbox slides the node named `water` on a small
Lissajous path (its caustics move), sways the tentacle's joints (a wave running up the
chain) and animates the morph weights of the blob and the tentacle's swell (the GUI's
Scene section can stop both) and gives the `underwater fog` node a fog
volume (the shafts), and adds a ball of 1200 hair strands built with `createStrandMesh` beside the hair cards. The script
also writes `apps/sandbox/assets/test_sky.ktx2`, a 512 x 256 LDR sky panorama (ETC1S,
sRGB, with mips) used by `--self-test`. The output is deterministic. Regenerate both with:

```bash
KTX_TOOL=$(find ~/.conan2/p -path "*/bin/ktx" -type f | head -n 1) python3 tools/assets/make_test_scene.py
```

`tools/assets/make_character.py` (numpy and Pillow) writes `apps/sandbox/assets/character.glb`, the robot
of `--characters`: one skinned mesh on 11 joints, a head with two morph targets on two primitives,
and five animations with linear, step and cubic spline keys.

The sheen albedo table compiled into the engine (`engine/src/render/sheen_lut.inc`) is
generated by `tools/assets/make_sheen_lut.py` (numpy only, about 40 seconds):

```bash
python3 tools/assets/make_sheen_lut.py
```

Exit codes: 0 success, 1 initialization failure (no Vulkan 1.3 GPU, missing shaders),
3 validation errors under `--strict`, 4 a failed `--self-test` check.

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
(`--strict`): a 120-frame run with a frame capture, the `--self-test` runtime run, a
`--grid 10` culling run, a `--lights 1000 --preset night` clustered lighting run, FXAA and
auto-exposure runs, a lens run (85 mm f/1.4, auto focus, 1/20 s shutter), and a
night fog run with a fog volume and 200 lights, and a run with plain alpha blending and
no refraction (`--no-oit --no-refraction`), the caustics debug view and a run without
caustics, the ambient debug view and a run with the hemispheric ambient, quantization and Oklab grading runs, two shallow water runs, the sound test (on Windows too), a run with sound sources, a river, a faucet, a pool with bodies and spray, and three ocean runs (`--ocean --wind 10,30`, small cascades seen from above, and `--shore`). Volumetric fog is on in every run but the `--no-fog` one; order-independent
transparency, refraction and caustics are on in every run but their own. The captured frame is uploaded as a build
artifact. The Conan cache is
kept between runs.

When the sandbox crashes there, the step "Stack trace of a crash" prints where, for every thread, and uploads it as
`crash-<system>`. Linux only: Windows runs just the tests that need no GPU.
