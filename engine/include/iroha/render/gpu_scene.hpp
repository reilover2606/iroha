#pragma once

/// @file gpu_scene.hpp
/// @brief GPU-resident scene: meshes, textures, materials and instances, drawn with
/// GPU culling and indirect draws, lit by clustered Forward+ lights with shadows.
///
/// All geometry lives in one vertex buffer and one index buffer (sub-allocated, grown on
/// demand). Materials and per-instance draw records are tables in GPU memory, indexed by
/// shaders through buffer device addresses. Every frame:
///
///   1. a compute pass frustum-culls every instance against every view (the camera, the
///      sun's shadow cascades and shadowed spot lights) and appends a
///      VkDrawIndexedIndirectCommand to one of six buckets (opaque, alpha-masked and
///      blended, each single- or double-sided) of that view;
///   2. a compute pass assigns the visible point and spot lights to a 16 x 9 x 24 grid
///      of view-space clusters;
///   3. each shadow map is drawn with indirect-count draws from its view's commands;
///   4. the camera view draws opaque and masked buckets, the sky, then blended buckets,
///      each fragment shading the lights of its cluster, into an HDR color target
///      (pre-exposed radiance) and a velocity target (for TAA and motion blur).
///
/// The CPU never issues per-object draw calls: 10 or 100 000 instances cost the same
/// few draws per view.
///
/// @code
/// auto scene = iroha::GpuScene::create(*renderer());
/// auto model = iroha::assets::loadGltf("helmet.glb");
/// auto handle = (*scene)->uploadModel(*model);
/// (*scene)->instantiate(*handle, glm::translate(glm::mat4(1.f), {0, 1, 0}));
///
/// void onRender(iroha::FrameContext& f) override {
///     auto hdr = f.graph.createImage("hdr", {.format = VK_FORMAT_R16G16B16A16_SFLOAT, ...});
///     auto depth = f.graph.createImage("depth", {.format = iroha::GpuScene::kDepthFormat, ...});
///     scene_->addPasses(f, view, hdr, depth);
/// }
/// @endcode
///
/// Handles are generational: using a handle after its object was destroyed is detected
/// (the call is ignored or fails) instead of touching a reused slot.

#include "iroha/assets/model.hpp"
#include "iroha/core/expected.hpp"
#include "iroha/core/math.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/render_graph.hpp"
#include "iroha/render/resources.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace iroha {

class Renderer;
struct FrameContext;

/// @brief Generational handle. `Tag` only distinguishes the handle types.
template <class Tag>
struct Handle {
    static constexpr u32 kInvalid = 0xFFFFFFFFu;
    u32 index = kInvalid;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != kInvalid; }
    bool operator==(const Handle&) const = default;
};

using MeshHandle = Handle<struct MeshTag>;
using TextureHandle = Handle<struct TextureTag>;
using MaterialHandle = Handle<struct MaterialTag>;
using InstanceHandle = Handle<struct InstanceTag>;
using ModelHandle = Handle<struct ModelTag>;
using LightHandle = Handle<struct LightTag>;

/// @brief A texture plus the bindless sampler it is read with.
struct TextureBinding {
    TextureHandle texture;
    BindlessIndex sampler = static_cast<BindlessIndex>(DefaultSampler::LinearRepeat);
};

/// @brief Runtime material (glTF metallic-roughness). Edit with GpuScene::updateMaterial;
/// changes show up on the next frame.
struct Material {
    std::string name;
    glm::vec4 baseColorFactor{1.f};
    TextureBinding baseColorTexture;         ///< sRGB texture
    f32 metallicFactor = 0.f;
    f32 roughnessFactor = 0.5f;
    TextureBinding metallicRoughnessTexture; ///< G = roughness, B = metallic
    TextureBinding normalTexture;
    f32 normalScale = 1.f;
    TextureBinding occlusionTexture;         ///< R channel
    f32 occlusionStrength = 1.f;
    TextureBinding emissiveTexture;          ///< sRGB texture
    glm::vec3 emissiveFactor{0.f};
    f32 emissiveStrength = 1.f;
    AlphaMode alphaMode = AlphaMode::Opaque;
    f32 alphaCutoff = 0.5f;
    bool doubleSided = false;
    bool unlit = false;
    f32 ior = 1.5f;                          ///< used from M7
    f32 transmissionFactor = 0.f;            ///< used from M7
    f32 thicknessFactor = 0.f;               ///< used from M7
};

/// @brief A light in the GPU scene. Position and direction are world space.
///
/// Units are physical and follow glTF KHR_lights_punctual: `intensity` is candela for
/// point and spot lights (inverse-square falloff) and lux for directional lights (direct
/// sunlight is about 100 000 lux, an overcast day about 1 000, a 60 W bulb about 70 cd).
/// The camera's exposure (see PostProcess) maps them to the display.
struct LightDesc {
    LightType type = LightType::Point;
    glm::vec3 position{0.f};
    glm::vec3 direction{0.f, 0.f, -1.f}; ///< the direction the light travels (spot, directional)
    glm::vec3 color{1.f};                ///< linear RGB
    f32 intensity = 1.f;
    /// Influence radius of point and spot lights. 0 = derived each frame from intensity and
    /// SceneView::preExposure (where the exposed falloff drops below 1/50). A tight range
    /// makes clustering cheaper.
    f32 range = 0.f;
    f32 innerConeAngle = 0.f;            ///< spot: full intensity inside this half-angle (radians)
    f32 outerConeAngle = 0.785398f;      ///< spot: zero intensity outside this half-angle
    /// Directional: the first casting directional light gets cascaded shadows.
    /// Spot: up to GpuSceneConfig::maxSpotShadows visible spots get a shadow map.
    /// Point lights do not cast shadows yet.
    bool castShadows = false;
};

enum class SkyMode : u8 {
    None,       ///< keep SceneView::clearColor (or the target's contents)
    Procedural, ///< zenith / horizon / ground gradient with a sun disk
    Texture,    ///< equirectangular (latitude-longitude) texture, e.g. an .hdr panorama
};

/// @brief Sky, ambient and emissive light, in physical units (cd/m²) so they sit
/// correctly next to the lights. The defaults suit a sunny day (a sun of ~100 000 lux,
/// EV100 around 15).
struct SceneEnvironment {
    SkyMode sky = SkyMode::Procedural;
    glm::vec3 zenithColor{0.25f, 0.45f, 0.85f};
    glm::vec3 horizonColor{0.7f, 0.8f, 0.92f};
    glm::vec3 groundColor{0.28f, 0.25f, 0.22f};
    /// Luminance (cd/m²) of a sky color of 1, or of a texture texel of 1.
    f32 skyIntensity = 35000.f;
    TextureHandle skyTexture;      ///< for SkyMode::Texture (upload it with srgb = false for .hdr)
    /// Light drawn as the sun disk: the first directional light when invalid.
    LightHandle sunLight;
    f32 sunDiskAngle = 0.0093f;    ///< angular radius of the sun disk (radians)
    /// Hemispheric ambient: sky color from above, ground color from below.
    glm::vec3 ambientSkyColor{0.45f, 0.6f, 0.85f};
    glm::vec3 ambientGroundColor{0.25f, 0.22f, 0.2f};
    f32 ambientIntensity = 15000.f; ///< luminance (cd/m²) of an ambient color of 1
    /// Luminance (cd/m²) of a material emissive value of 1 (emissiveFactor x strength).
    f32 emissiveLuminance = 10000.f;
};

/// @brief Shadow quality settings, per frame.
struct ShadowSettings {
    bool enabled = true;
    f32 distance = 60.f;       ///< sun shadows end this far from the camera
    u32 cascadeCount = 4;      ///< 1 to 4
    f32 splitLambda = 0.75f;   ///< 0 = uniform cascade splits, 1 = logarithmic
    f32 normalBias = 1.f;      ///< receiver offset along the normal, in shadow-map texels
    f32 filterRadius = 1.f;    ///< PCF footprint in texels
    f32 cascadeFade = 0.1f;    ///< fraction of the last cascade over which shadows fade out
};

enum class SceneDebugView : u32 {
    Lit,
    BaseColor,
    Normals,
    Metallic,
    Roughness,
    Occlusion,
    Emissive,
    UV,
    DrawId,
    MaterialId,
    LightCount,     ///< lights per cluster (heat map)
    ShadowCascades, ///< tinted by sun cascade
    Clusters,       ///< one color per light cluster
};

/// @brief Per-frame camera and options for GpuScene::addPasses. Scene::view builds one
/// from the active camera.
/// @brief Physical lens and shutter of the view's camera, read by PostProcess for depth
/// of field and motion blur (GpuScene ignores it). Camera::lens() fills it.
struct CameraLens {
    f32 focalLength = 0.05f;       ///< meters
    f32 aperture = 16.f;           ///< f-stop (N); 0 = pinhole (no depth of field)
    f32 focusDistance = 10.f;      ///< meters
    f32 sensorHeight = 0.024f;     ///< meters
    f32 shutterSpeed = 1.f / 125.f;///< seconds the shutter is open
};

struct SceneView {
    glm::mat4 view{1.f};             ///< world to view (right-handed, looking down -Z)
    glm::mat4 proj{1.f};             ///< perspectiveReverseZ or orthographicReverseZ, no off-center terms
    f32 zNear = 0.05f;               ///< near plane distance used to build `proj` (light clusters, cascades)
    f32 zFar = 0.f;                  ///< far plane distance, 0 = infinite
    bool frustumCulling = true;
    /// Cull against this world-to-clip matrix instead of proj * view (to inspect culling
    /// from outside the frustum).
    std::optional<glm::mat4> cullViewProj;
    SceneDebugView debugView = SceneDebugView::Lit;
    SceneEnvironment environment;
    ShadowSettings shadows;
    /// Clear the color target to this before drawing (nullopt = keep its contents). The
    /// sky, when on, covers every pixel that geometry does not.
    std::optional<glm::vec4> clearColor = glm::vec4(0.f, 0.f, 0.f, 1.f);
    bool clearDepth = true;

    /// Exposure value of the camera at ISO 100 (Camera::ev100). Used by PostProcess in
    /// manual exposure mode; GpuScene ignores it.
    f32 ev100 = 14.97f;
    /// Lens and shutter of the camera: depth of field and motion blur (PostProcess).
    CameraLens lens;
    /// Factor applied to all radiance written to the color target, so that bright scenes
    /// stay inside FP16 range. Use the exposure the frame will be displayed with (or one
    /// close to it); PostProcess::prepare sets it. 1 = absolute luminance.
    f32 preExposure = 1.f;
    /// Sub-pixel offset of the projection, in pixels (TAA jitter). Set by
    /// PostProcess::prepare; velocity ignores it.
    glm::vec2 jitter{0.f};
    /// Treat this frame as a cut: previous-frame camera and object positions equal the
    /// current ones, so velocity is zero (camera switches, teleports).
    bool resetHistory = false;
};

struct GpuSceneConfig {
    /// Color attachment format of the targets passed to addPasses.
    VkFormat colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    /// Format of the velocity target (two channels: UV-space motion since last frame).
    VkFormat velocityFormat = VK_FORMAT_R16G16_SFLOAT;
    u32 maxInstances = 65536;
    u32 maxMaterials = 8192;
    u64 initialVertexCapacity = 1u << 20; ///< vertices (48 bytes each); grows as needed
    u64 initialIndexCapacity = 4u << 20;  ///< indices (4 bytes each); grows as needed
    u32 maxLights = 4096;                 ///< lights of every type
    u32 sunShadowResolution = 2048;       ///< per cascade
    u32 spotShadowResolution = 1024;
    u32 maxSpotShadows = 8;               ///< spot shadow maps per frame (nearest visible casting spots)
    /// Depth range covered by the exponential cluster slices (the camera's far plane when
    /// closer). The last slice extends to infinity.
    f32 clusterDepthRange = 500.f;
};

struct GpuSceneStats {
    u32 meshes = 0;
    u32 textures = 0;
    u32 materials = 0;
    u32 instances = 0;           ///< including hidden ones
    u32 drawRecords = 0;         ///< visible instances sent to the culling pass
    u32 models = 0;
    u64 verticesUsed = 0, vertexCapacity = 0;
    u64 indicesUsed = 0, indexCapacity = 0;
    u64 textureBytes = 0;
    /// Draws that survived culling, per bucket, read back from the GPU two frames late.
    std::array<u32, 6> visibleDraws{};
    u32 totalVisibleDraws = 0;
    u32 lights = 0;              ///< all lights
    u32 visibleLights = 0;       ///< directional lights plus point / spot lights in the view
    u32 shadowMaps = 0;          ///< cascades plus spot shadow maps rendered last frame
    u32 shadowDraws = 0;         ///< draws in all shadow views (two frames late)
};

/// @brief What uploadModel created.
struct ModelInfo {
    std::string name;
    std::vector<MeshHandle> meshes;        ///< one per ModelData::meshes entry (invalid if skipped)
    std::vector<MaterialHandle> meshMaterials;
    std::vector<MaterialHandle> materials; ///< one per ModelData::materials entry
    std::vector<TextureHandle> textures;
    std::vector<InstanceHandle> instances; ///< live instances created by instantiate()
    Aabb bounds;                           ///< default-scene bounds in model space
    usize triangles = 0;
    /// The model's node hierarchy, lights and cameras (copied from ModelData), used by
    /// Scene::instantiate to build entities. NodeData::meshes index `meshes` above.
    std::vector<NodeData> nodes;
    std::vector<u32> roots;
    std::vector<LightData> lights;
    std::vector<CameraData> cameras;
};

class GpuScene {
public:
    static constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
    static constexpr u32 kBucketCount = 6;

    [[nodiscard]] static Expected<std::unique_ptr<GpuScene>> create(Renderer& renderer, const GpuSceneConfig& config = {});
    ~GpuScene();
    GpuScene(const GpuScene&) = delete;
    GpuScene& operator=(const GpuScene&) = delete;

    // -- Meshes ---------------------------------------------------------------------
    /// @brief Upload a triangle list (blocking). Indices are relative to `vertices`.
    [[nodiscard]] Expected<MeshHandle> createMesh(std::span<const Vertex> vertices, std::span<const u32> indices,
                                                  std::string_view name = {});
    /// @brief Free the mesh (deferred until in-flight frames finish). Instances that use it are removed.
    void destroyMesh(MeshHandle mesh);
    [[nodiscard]] std::optional<Aabb> meshBounds(MeshHandle mesh) const;

    // -- Textures -------------------------------------------------------------------
    /// @brief Upload an image (blocking). `srgb` selects an _SRGB format for color data
    /// (base color, emissive); use false for normal, metallic-roughness and occlusion maps.
    [[nodiscard]] Expected<TextureHandle> createTexture(const ImageData& image, bool srgb, bool generateMips = true);
    /// @brief Free the texture (deferred). Materials that reference it lose the reference.
    void destroyTexture(TextureHandle texture);
    /// @brief Bindless index of a sampler with this description (created once, then cached).
    [[nodiscard]] BindlessIndex sampler(const SamplerDesc& desc);

    // -- Materials ------------------------------------------------------------------
    [[nodiscard]] Expected<MaterialHandle> createMaterial(const Material& material);
    /// @return false if the handle is stale
    bool updateMaterial(MaterialHandle handle, const Material& material);
    [[nodiscard]] const Material* material(MaterialHandle handle) const;
    /// @brief Instances that use it switch to defaultMaterial().
    void destroyMaterial(MaterialHandle handle);
    /// @brief Plain white dielectric used when none is given. Cannot be destroyed.
    [[nodiscard]] MaterialHandle defaultMaterial() const { return defaultMaterial_; }
    /// @brief Every live material, in slot order (for editors).
    [[nodiscard]] std::vector<MaterialHandle> materials() const;

    // -- Instances ------------------------------------------------------------------
    /// @brief Place a mesh in the world. An invalid `material` means defaultMaterial().
    [[nodiscard]] Expected<InstanceHandle> addInstance(MeshHandle mesh, MaterialHandle material,
                                                       const glm::mat4& transform);
    void setTransform(InstanceHandle instance, const glm::mat4& transform);
    [[nodiscard]] std::optional<glm::mat4> transform(InstanceHandle instance) const;
    void setMaterial(InstanceHandle instance, MaterialHandle material);
    /// @brief Hidden instances keep their data but are not sent to the GPU.
    void setVisible(InstanceHandle instance, bool visible);
    /// @brief Whether the instance is drawn into shadow maps (default true).
    void setCastShadows(InstanceHandle instance, bool castShadows);
    void removeInstance(InstanceHandle instance);

    // -- Lights ---------------------------------------------------------------------
    [[nodiscard]] Expected<LightHandle> addLight(const LightDesc& light);
    /// @return false if the handle is stale
    bool updateLight(LightHandle handle, const LightDesc& light);
    [[nodiscard]] const LightDesc* light(LightHandle handle) const;
    void removeLight(LightHandle handle);
    [[nodiscard]] std::vector<LightHandle> lights() const;

    // -- Models ---------------------------------------------------------------------
    /// @brief Upload every mesh, texture and material of a loaded model (blocking).
    /// Images used as base color or emissive are uploaded as sRGB, others as linear.
    [[nodiscard]] Expected<ModelHandle> uploadModel(const ModelData& model);
    /// @brief Create one instance per mesh of each node in the model's default scene,
    /// at `transform * node.world`.
    std::vector<InstanceHandle> instantiate(ModelHandle model, const glm::mat4& transform = glm::mat4(1.f));
    [[nodiscard]] const ModelInfo* model(ModelHandle handle) const;
    /// @brief Remove the model's instances and free its meshes, materials and textures.
    void destroyModel(ModelHandle handle);
    [[nodiscard]] std::vector<ModelHandle> models() const;

    // -- Rendering ------------------------------------------------------------------
    /// @brief Add the scene passes to this frame's graph: reset counters, cull, assign
    /// lights to clusters, render shadow maps, draw (opaque, masked, sky, then blended),
    /// and read back statistics. `color` must have GpuSceneConfig::colorFormat, `depth`
    /// kDepthFormat and `velocity` GpuSceneConfig::velocityFormat, all the same size.
    /// Velocity is cleared to 0 and written by opaque and masked geometry and the sky.
    void addPasses(FrameContext& frame, const SceneView& view, GraphImage color, GraphImage depth,
                   GraphImage velocity);
    /// @brief addPasses with a transient velocity target, for when nothing needs velocity.
    void addPasses(FrameContext& frame, const SceneView& view, GraphImage color, GraphImage depth);

    [[nodiscard]] GpuSceneStats stats() const;

private:
    struct Impl;
    explicit GpuScene(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    MaterialHandle defaultMaterial_;
};

} // namespace iroha
