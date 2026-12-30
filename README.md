# iroha

A 3D rendering and simulation engine built directly on Vulkan 1.3, in C++20, for Windows and Linux.

**Status:** milestone M48 (clouds in the light, the moon). On top of the Vulkan core from M1,
the GPU-driven glTF renderer from M2, the scene, Forward+ lights and shadows from M3, the
physical exposure, tonemapping and TAA of M4, the lens effects of M5 (depth of field,
motion blur, bloom), the froxel volumetric fog of M6, the order-independent transparency
and refraction of M7, the caustics of M8, the image-based lighting of M9, the KTX2
textures of M10, the point-light shadows of M11, the HDR output of M12, the sun shafts,
lens flare and diffraction spikes of M13 to M15, the color quantization of M16 (levels
or palettes, banding kept or Bayer or void-and-cluster dithering), the Oklab grading of
M17, the shallow water of M18 and the FFT ocean and global wind of M19, and the skinning of
M20 (joints as ECS entities, posed on the GPU in every pass with correct motion vectors),
and the morph targets of M21, materials can now scatter light under their surface (skin,
wax, jade) and let it through (leaves, paper): screen-space subsurface scattering by a
Burley profile and glTF diffuse transmission, with thickness taken from the shadow maps
(M22), and fabrics can show a sheen (velvet, satin): a Charlie lobe over the base,
energy-compensated, from glTF `KHR_materials_sheen` (M23), hair can be drawn as strands
or cards with Marschner's highlights, and metals brushed with anisotropic GGX (M24),
surfaces reflect what is on screen: hierarchical depth tracing, blended with the
environment where rays miss (M25), and applications can plug in their own Slang shaders:
surface shaders that shade their materials inside the scene's passes, and compute or
full-screen passes hooked in after the opaque scene and before and after tonemapping (M26),
and rooms reflect themselves: local reflection probes captured in the scene, parallax-corrected
against their box or ellipsoid and blended by priority, under screen-space reflections (M27),
and materials can wear a clear coat: a second GGX layer with its own roughness and normal over
car paint, lacquer and varnish, from glTF `KHR_materials_clearcoat` (M28), and grass and trees
sway with the global wind, each blade a flexible stem of its own, gust fronts curling across them like a fluid, in every pass and in the motion vectors (M29), and shallow water drifts and ripples in the same gusts (M30),
and glTF animations play on the entities, blended in cross-fades and layers (M32),
water flows and splashes (M34, M35), and the world can be heard, with the echo of its rooms and the walls in between (M36, M37), its water, wind and footsteps sounding by themselves (M38).
What is hidden behind other objects is no longer drawn (M39), and things fall, collide, float and make noise, among characters that walk (M40).
Lua scripts of an application can reach all of it (M41), cars, trucks and motorcycles drive (M42),
and characters go limp, fall and get up again (M43). Of detailed meshes, only the parts in sight are drawn (M44), with fewer triangles where nobody can tell (M45). Boats and crates ride the ocean's waves (M46), under clouds that one can fly through (M47), which cast shadows and dim the sky, by day and by moonlight (M48).
See [docs/roadmap.md](docs/roadmap.md).

## Feature set

- Clustered Forward+ lighting with sun, point and spot lights, all casting shadows
- Image-based lighting from the sky (procedural or HDR panorama)
- Bindless descriptors, GPU-driven indirect drawing, and a deletion queue that never frees in-flight resources
- Two-phase GPU occlusion culling: hidden objects cost no vertices and no pixels, without popping
- FP16 HDR scene target, physical camera exposure, ACES / AgX / Neutral tonemapping
- Compute bloom (Call of Duty-style mip pyramid), depth of field driven by f-stop, shutter-driven motion blur
- Sun shafts, image-based lens flare (ghosts, halo, chromatic aberration), lens dirt and diffraction spikes
- Color quantization to levels or palettes (.hex, .gpl, images), with Bayer or blue-noise (void-and-cluster) dithering
- Color grading in Oklab (lightness, contrast, chroma, vibrance, hue, split toning) with hue-preserving gamut mapping
- Flowing water: rivers with currents, rapids and foam, and taps, jets and waterfalls that pour into them
- Objects in water: they displace it, make waves and wakes, float and throw up spray and mist
- Physics (Jolt): rigid bodies, joints with motors and limits, sensors, characters that climb stairs and ride lifts, ray casts and sweeps, terrain and mesh colliders, coupled to the water and the sound
- Cluster culling: of detailed static meshes, the camera and each shadow map draw only the parts they see
- Detail levels made by themselves: each part of a mesh with as many triangles as a pixel, or a texel of the shadow map, can show
- Ragdolls: from any humanoid or other skeleton, limp or with muscles, whole or a single arm, and back into the animation
- Vehicles: springs, gearbox, tires by surface, driving aids, trailers, motorcycles that lean, with engine and tire sounds
- Cloth: flags, curtains, sails, tablecloths and balloons in real fabrics, that wave in the wind, fall over things, pull on what holds them and tear off; finer and slower for editors
- Clothes: skirts, capes and shirts of any skinned character that hang, swing and fold on the body as it moves, for games and character editors
- Lua: functions for the scripts of an application, added to its own Lua state: entities, animation, physics, characters, sound, input, timers, collisions
- 2D shallow water simulation (wetting and drying, sources and splashes, wind drift) rendered with displacement-mapped meshes, with gravity-capillary wind ripples in the shading and caustics
- FFT ocean (Tessendorf) driven by a global wind: JONSWAP spectrum in cascades, whitecaps, a camera-following grid to the horizon
- GPU skinning of glTF skins and sparse morph targets: a compute pre-pass poses each instance, culled by pose-driven bounds
- glTF animation playback (joints, nodes, morph weights): cross-fades, layers and one-shot clips on the scene's entities
- Subsurface scattering (Burley diffusion profiles, screen space) and diffuse transmission (`KHR_materials_diffuse_transmission`), thin or thick
- Clouds: volumetric layers of nine types to fly through, high sheets, weather that turns or follows a map, lit by the sun and the moon, casting shadows, in ambient light and reflections
- Cloth sheen (`KHR_materials_sheen`): Charlie distribution with energy compensation, lit by lights and the environment
- Screen-space reflections: Hi-Z ray marching at half resolution, roughness-aware cone filtering, temporal accumulation, falling back to the image-based environment
- Ray-traced reflections: true mirrors, polished floors and metals on GPUs with ray queries, mirrors within mirrors, instances that only mirrors show
- Vehicles leave skid marks, ruts with depth and dirt on the road, throw up smoke, dust, snow, spray and stones, and have working lamps
- Trains: tracks laid through points or from straights and curves, banked, with working switches; couplers, brakes, grip, derailments; passengers can walk about in them
- Crashes dent cars, tear off doors, hoods and bumpers, break glass, lamps, tires, wheels and engines
- Wind on vegetation: bend over the root on an arc, per-stem flexible sway (lagging tops, a whipping second mode, cross-wind sway), fluid-like gust fronts that curl and break, leaf flutter, full detail near the camera only, in every pass (shadows included), with motion vectors
- Clear coat (`KHR_materials_clearcoat`): a second specular layer with its own roughness and normal map, energy-conserving over the base, emission and transmission
- Local reflection probes: box or ellipsoid volumes captured in the scene into prefiltered cube maps and SH, parallax-corrected, blended by priority, recaptured when moved or when the sky changes
- Ray-traced global illumination (optional, GPUs with ray queries): nested probe grids around the camera, many bounces, emissive surfaces and sky occlusion, fully dynamic
- Hair: strand meshes drawn as camera-facing ribbons, Marschner-style R, TT and TRT lobes with multiple scattering; anisotropic GGX (`KHR_materials_anisotropy`)
- Screenshots after post-processing and without the debug UI: the whole screen or a region, to PNG, PPM or memory, read back without stalling (HDR displays mapped to SDR)
- Sound: WAV, FLAC, MP3 and Ogg Vorbis, streamed music, volume groups, fades, positions in the world, sound sources on entities
- Custom shaders: application surface shaders (per-material id, parameters and textures) inside the scene's passes, and pass hooks after the opaque scene and around tonemapping
- Froxel volumetric fog
- Weighted blended order-independent transparency with refraction
- Caustics from glass and water with chromatic dispersion and underwater light shafts
- glTF 2.0 loading (Blender export), PBR materials, multiple cameras
- KTX2 / Basis Universal textures, transcoded to BC7, ASTC or ETC2

Built with volk, vk-bootstrap, VulkanMemoryAllocator, glm, SDL3, EnTT, Dear ImGui, fastgltf (with simdjson), stb_image, KTX-Software and Slang.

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
| [docs/scripting.md](docs/scripting.md) | What Lua scripts can call |
| [docs/shaders.md](docs/shaders.md) | Slang conventions and compiling your own shaders |
| [docs/building.md](docs/building.md) | Prerequisites, build, run, CI |
| [docs/roadmap.md](docs/roadmap.md) | Milestones |

The API reference is generated from header comments with `doxygen Doxyfile` and written to `build/docs/html`.

## License

MIT. See [LICENSE](LICENSE).
