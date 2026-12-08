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
| **M19** | FFT ocean for large bodies of water, driven by a global wind (speed and direction, later also for vegetation): a wind-driven spectrum in cascades, choppy crests and whitecaps, a deep water body that absorbs and scatters | done |
| **M20** | glTF joints and weights on vertices, skins, GPU skinning (compute pre-pass into per-instance vertex ranges, joint-driven bounds, skinned motion vectors), joints as ECS entities | done |
| **M21** | glTF morph targets: position, normal and tangent targets with per-instance weights (node and mesh defaults, target names), blended on the GPU before skinning, with weight-driven bounds and motion vectors | done |

## Later

Local reflection probes, screen-space reflections, audio, physics and scripting.
