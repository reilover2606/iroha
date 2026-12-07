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

## Later

Image-based lighting, KTX2/BasisU textures, point-light shadows, HDR10/scRGB output,
audio, physics and scripting.
