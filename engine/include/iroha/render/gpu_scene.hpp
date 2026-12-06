#pragma once

/// @file gpu_scene.hpp
/// @brief GPU-resident scene: meshes, textures, materials and instances, drawn with
/// GPU culling and indirect draws.
///
/// All geometry lives in one vertex buffer and one index buffer (sub-allocated, grown on
/// demand). Materials and per-instance draw records are tables in GPU memory, indexed by
/// shaders through buffer device addresses. Every frame:
///
///   1. a compute pass frustum-culls every instance and appends a
///      VkDrawIndexedIndirectCommand to one of six buckets (opaque, alpha-masked and
///      blended, each single- or double-sided);
///   2. one vkCmdDrawIndexedIndirectCount per bucket draws the survivors.
///
/// The CPU never issues per-object draw calls: 10 or 100 000 instances cost the same
/// six draws.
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

/// @brief Placeholder lighting until scene lights arrive in M3: one sun plus a
/// two-color hemispheric ambient.
struct SceneEnvironment {
    glm::vec3 sunDirection{-0.4f, -1.f, -0.3f}; ///< direction the light travels (normalized internally)
    glm::vec3 sunColor{1.f, 0.96f, 0.9f};
    f32 sunIntensity = 3.f;
    glm::vec3 skyColor{0.45f, 0.6f, 0.85f};
    glm::vec3 groundColor{0.25f, 0.22f, 0.2f};
    f32 ambientIntensity = 0.5f;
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
};

/// @brief Per-frame camera and options for GpuScene::addPasses.
struct SceneView {
    glm::mat4 view{1.f};             ///< world to view (right-handed, looking down -Z)
    glm::mat4 proj{1.f};             ///< e.g. perspectiveReverseZ
    bool frustumCulling = true;
    /// Cull against this world-to-clip matrix instead of proj * view (to inspect culling
    /// from outside the frustum).
    std::optional<glm::mat4> cullViewProj;
    SceneDebugView debugView = SceneDebugView::Lit;
    SceneEnvironment environment;
    /// Clear the color target to this before drawing (nullopt = keep its contents).
    std::optional<glm::vec4> clearColor = glm::vec4(0.f, 0.f, 0.f, 1.f);
    bool clearDepth = true;
};

struct GpuSceneConfig {
    /// Color attachment format of the targets passed to addPasses.
    VkFormat colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    u32 maxInstances = 65536;
    u32 maxMaterials = 8192;
    u64 initialVertexCapacity = 1u << 20; ///< vertices (48 bytes each); grows as needed
    u64 initialIndexCapacity = 4u << 20;  ///< indices (4 bytes each); grows as needed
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
    void removeInstance(InstanceHandle instance);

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
    /// @brief Add the scene passes to this frame's graph: reset counters, cull, draw
    /// (opaque, masked, then blended), and read back statistics. `color` must have
    /// GpuSceneConfig::colorFormat and `depth` kDepthFormat, both the same size.
    void addPasses(FrameContext& frame, const SceneView& view, GraphImage color, GraphImage depth);

    [[nodiscard]] GpuSceneStats stats() const;

private:
    struct Impl;
    explicit GpuScene(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    MaterialHandle defaultMaterial_;
};

} // namespace iroha
