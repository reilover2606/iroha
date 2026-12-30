# Roadmap

Each milestone is pushed separately and reviewed before the next one starts.

| Milestone | Scope | Status |
|---|---|---|
| **M0** | Conan + CMake build, Slang build-time shader pipeline, SDL3 window, Application hooks with a fixed-timestep loop, events and input, logging, asserts, docs, CI | done |
| **M1** | Vulkan 1.3 device (volk + vk-bootstrap), VMA, swapchain, 2 frames in flight, bindless descriptor heap, safe deletion queue, lightweight render graph, Dear ImGui, shader hot-reload | done |
| **M2** | GPU-driven indirect drawing, glTF 2.0 loading (fastgltf), textures (stb_image + mip generation), PBR metallic-roughness materials | done |
| **M3** | ECS scene (EnTT) with a transform hierarchy, clustered Forward+ lighting, sun / point / spot lights (add, remove, edit), cascaded shadows for the sun, spot shadows, ambient + skybox, multiple cameras (add, remove, switch, FOV, transform) | done |
| **M4** | R16G16B16A16_SFLOAT HDR target, physical camera exposure (EV100 from f-stop, shutter and ISO), optional histogram auto-exposure, selectable ACES / AgX / Khronos Neutral tonemapping, TAA (FXAA fallback) | done |
| **M5** | Compute bloom (Call of Duty: Advanced Warfare-style mip pyramid), depth of field driven by the camera f-stop (CoC from focal length, sensor and focus distance), per-object velocity buffer and shutter-driven motion blur | done |
| **M6** | Froxel volumetric fog: height fog plus local fog volumes, lit by clustered lights and shadows, with temporal reprojection | done |
| **M7** | Weighted blended order-independent transparency, screen-space refraction (IOR, thickness, roughness; glTF transmission and volume extensions) | done |
| **M8** | Caustics: light-space caustic map with photon splatting for the sun, chromatic dispersion (`KHR_materials_dispersion`), caustic volume lighting the fog (underwater shafts) | done |
| **M9** | Image-based lighting: the sky (procedural or panorama) captured into a cube map, SH irradiance, GGX-prefiltered reflections with a split-sum BRDF table, specular occlusion, refiltered only when the sky changes | done |
| **M10** | KTX2 / Basis Universal textures (standalone and glTF `KHR_texture_basisu`), transcoded to block-compressed formats | done |
| **M11** | Point-light shadows: cube shadow maps, filtered, also lighting the fog | done |
| **M12** | HDR output: HDR10 (PQ, BT.2020) and scRGB swapchains, paper-white and peak brightness settings, SDR fallback | done |
| **M13** | Sun shafts: screen-space crepuscular rays from the sun, lit by its physical light, shaded by occluders | done |
| **M14** | Lens flare: ghosts, halo, chromatic aberration and lens dirt from bright sources | done |
| **M15** | Diffraction spikes (4 and 6 point): partly occluded bright lights such as the sun, and very bright lights in dark scenes | done |
| **M16** | Color quantization of the whole image: per-channel levels or a palette (loaded from .hex, .gpl, Paint.NET or an image), banding kept or ordered dithering (Bayer or void-and-cluster blue noise) | done |
| **M17** | Oklab grading after tonemapping: lightness, contrast, chroma, vibrance, hue and tints in a perceptual space, with gamut mapping that keeps hue | done |
| **M18** | 2D shallow water on the GPU: wetting and drying over a bed, exact volume, sources, drains and splashes, open or walled edges; rendered as displaced transmissive water over displaced ground | done |
| **M19** | FFT ocean for large bodies of water, driven by a global wind (speed and direction, later also for vegetation): a wind-driven spectrum in cascades, choppy crests and whitecaps, a deep water body that absorbs and scatters. Later: shorelines (waves that bend, break and run up a solid seabed) | done |
| **M20** | glTF joints and weights on vertices, skins, GPU skinning (compute pre-pass into per-instance vertex ranges, joint-driven bounds, skinned motion vectors), joints as ECS entities | done |
| **M21** | glTF morph targets: position, normal and tangent targets with per-instance weights (node and mesh defaults, target names), blended on the GPU before skinning, with weight-driven bounds and motion vectors | done |
| **M22** | Subsurface scattering: skin, wax, marble and leaves; screen-space diffusion of the diffuse lighting by a per-material Burley profile (scatter distance per channel), diffuse transmission (`KHR_materials_diffuse_transmission`: thin leaves through the shadow map, thick objects dimmed by the shadow-map thickness); glTF volumes with diffuse transmission become scatter profiles (`KHR_materials_volume_scatter` turned out not to be a published extension) | done |
| **M23** | Cloth shading: a sheen lobe (Charlie distribution, Estevez and Kulla) with its own color and roughness for velvet, satin and fabric, energy-compensated against the base layer, lit by lights and the environment (`KHR_materials_sheen`; the sheen albedo table is precomputed offline) | done |
| **M24** | Hair shading: strands drawn as camera-facing ribbons or cards, an anisotropic sheen along the strand tangent (two shifted highlights, primary white and secondary tinted, in the manner of Marschner and Kajiya-Kay), a scattering term for light through hair, and anisotropic GGX for brushed metal (`KHR_materials_anisotropy`) | done |
| **M25** | Screen-space reflections: hierarchical depth ray marching at reduced resolution, roughness-aware filtering, temporal accumulation, blended with the image-based environment where rays miss | done |
| **M26** | Custom shaders: applications plug in their own Slang shaders without forking the engine: custom material shading (a user surface function run by the scene's mesh passes, with its own parameters and textures), custom full-screen and compute passes inserted at documented points of the frame (after the opaque scene, before and after tonemapping), shader search paths for the app's own modules, and hot reload of the app's shaders like the engine's | done |
| **M27** | Local reflection probes: cube maps captured in the scene, prefiltered like the sky, placed as boxes or spheres with parallax correction and blending between overlapping probes; the fallback under screen-space reflections | done |
| **M28** | Clear coat: a second specular layer with its own roughness and normal over the base material, for car paint, lacquer, polished stone and wet surfaces (`KHR_materials_clearcoat`) | done |
| **M29** | Wind on vegetation: grass, shrubs and trees bend and sway with the global wind in every pass (shadows included), with fluid-like gust fronts that curl and break (turbulence), per-stem flexible sway, leaf flutter, full detail near the camera and correct motion vectors; per-material bend, flutter, frequency, height and stem size, loaded from glTF material extras | done |
| **M30** | Wind on shallow water: the global wind drags the surface (drift) and raises ripples on the simulated water (gravity-capillary waves in the shading and the caustics, stronger in gusts, calm in shallows) | done |
| **M31** | Sparse morph targets: store and blend only the vertices each target moves (a bit mask per 32 vertices and target finds them), and only targets with a weight; sparse input for meshes built in code | done |
| **M32** | glTF animation playback: joint, node and morph-weight clips, sampled and blended on the CPU (cross-fades, layers, one-shot clips), driving the scene's entities | done |
| **M33** | Ray-traced global illumination: acceleration structures of the scene, nested grids of light probes around the camera updated by ray queries (dynamic diffuse global illumination), many bounces, emissive surfaces, sky occlusion, lighting surfaces and fog; optional, for GPUs with ray queries | done |
| **M34** | Flowing water, from a faucet to a river: currents that carry ripples and foam in the shading and the caustics, sources with momentum, open edges one by one, white water below drops, probes for the CPU, and water in the air (`WaterStream`: taps, jets, spouts, waterfalls) that pours into the simulation | done |
| **M35** | Objects in water: bodies that displace and push shallow water, buoyancy and drag for the CPU, and sprays of droplets where things fall in, wade, or streams land | done |
| **M36** | Sound: loading (WAV, FLAC, MP3, Ogg Vorbis), streaming, mixing with volume groups, fades and a limiter, positions in the world, sound sources on entities | done |
| **M37** | Sound in the world: echo with zones for rooms, muffling by walls (the application's ray casts) and under water, the Doppler effect, distant sounds dulled by the air | done |
| **M38** | The engine's own sounds, synthesized and replaceable: splashes, streams, rivers, surf and breakers, wind with its gusts, footsteps on nine surfaces | done |
| **M39** | Occlusion culling: objects hidden behind others are not drawn, decided on the GPU in the same frame (two phases, a depth pyramid), with the same image | done |
| **M40** | Physics (on Jolt Physics): rigid bodies, joints, motors, sensors, characters on foot, ray casts and sweeps; entities moved by it; bodies that float and drift in the engine's water; the sounds of things knocking together | done |
| **M41** | Lua: the engine's functions for scripts, added to the Lua state an application has: entities, animation, physics, characters, sound, input, timers, collisions | done |
| **M42** | Vehicles: cars, trucks, trailers and motorcycles with springs, gearbox, tires by surface and driving aids; wheels of a model that steer and roll; the sound of engines and tires; for scripts too | done |
| **M43** | Ragdolls: measured from a model's skeleton and skin; limp or with muscles that follow the animation, whole or from one bone down; hits, getting up; characters notice what hits them; for scripts too | done |
| **M44** | Cluster culling: large static meshes are split into clusters of 128 triangles, and the camera and each shadow map draw only those they see | done |
| **M45** | Detail levels of clusters: far parts of a mesh, and all of it in coarse shadow maps, with fewer triangles, by less than a pixel or a shadow map texel | done |
| **M46** | Things that float on the ocean's waves: the sea computed on the CPU as the GPU draws it, for physics and for any question about where the water is | done |
| **M47** | Clouds: volumetric layers of nine types to fly through and thin high sheets, lit by the sun, blown by the wind, over a round planet; whole skies, weather that turns, an application's own weather map | done |
| **M48** | Clouds in the light: shadows on the ground and in the fog, ambient light and reflections with clouds, the moon beside the sun; asking where clouds are from the CPU | done |
| **M49** | Cloth: flags, curtains and sails in the wind, on Jolt's soft bodies: fabrics in real units, pins that pull on bodies and tear off, folds that lie on each other; also slower and finer, for editors. Dynamic meshes | done |
| **M50** | Clothing on characters: skinned meshes that move like cloth on the posed skin, in layers, from any animation; coarser for games, finer and slower for editors | done |
| **M51** | Geometry memory: the shared vertex and index buffers grow and shrink in blocks, without copies, and hold a clustered mesh's triangles once | done |
| **M52** | Ray-traced reflections: true mirrors, polished floors and metals show what is off screen and behind the camera; instances that only mirrors show | done |
| **M53** | Tracks and effects of vehicles: skid marks, ruts in soft ground, smoke, dust, spray, stones, dirty tires; lamps that follow brakes and gears | done |
| **M54** | Damage: dents where something was hit, parts that hang loose and fall off, breaking glass and lamps, bent, flat and lost wheels, weak engines; repair | done |
| **M55** | Rails and trains: smooth, banked tracks with switches, couplers with play, brakes that work down the train, grip, swaying cars, derailments; meshes for tracks; for scripts too | done |
| **M56** | Trains, continued: sounds of rails, engines and couplers, signals, trains that drive by themselves | proposed |

## Later

Not in order: other kinds of vehicle (boats, aircraft, tracked vehicles); soft, prefiltered detail for distant foliage (thinning with area kept, dithered edges). More ideas are listed under [planned hooks](hooks.md#32-planned-hooks).
