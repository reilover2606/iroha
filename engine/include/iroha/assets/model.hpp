#pragma once

/// @file model.hpp
/// @brief CPU-side models: meshes, materials, textures, node hierarchy, lights and
/// cameras, as loaded from glTF 2.0 (`.gltf` + `.bin` or `.glb`).
///
/// Loading is pure CPU work and safe on any thread. Upload the result to the GPU on the
/// main thread with GpuScene::uploadModel:
///
/// @code
/// auto future = std::async(std::launch::async, [] { return iroha::assets::loadGltf("ship.glb"); });
/// // ... later, on the main thread:
/// auto model = future.get();
/// if (model) {
///     auto handle = scene.uploadModel(*model);
///     scene.instantiate(*handle, glm::mat4(1.f));
/// }
/// @endcode

#include "iroha/assets/image.hpp"
#include "iroha/core/expected.hpp"
#include "iroha/core/math.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/resources.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace iroha {

/// @brief The engine's single vertex format, read by shaders through a buffer device
/// address (vertex pulling). Matches `Vertex` in shaders/iroha/scene.slang.
struct Vertex {
    glm::vec3 position{0.f};
    glm::vec3 normal{0.f, 1.f, 0.f};
    glm::vec4 tangent{1.f, 0.f, 0.f, 1.f}; ///< xyz tangent, w = bitangent sign (+1 or -1)
    glm::vec2 uv{0.f};
};
static_assert(sizeof(Vertex) == 48, "Vertex must match shaders/iroha/scene.slang");

enum class AlphaMode : u8 { Opaque, Mask, Blend };

/// @brief One drawable piece of geometry with one material (a glTF primitive).
struct MeshData {
    std::string name;
    std::vector<Vertex> vertices;
    std::vector<u32> indices; ///< triangle list, indices into `vertices`
    i32 material = -1;        ///< index into ModelData::materials, -1 = default material
    Aabb bounds;              ///< object-space bounds
};

/// @brief A texture: an image plus how it is sampled.
struct TextureData {
    i32 image = -1; ///< index into ModelData::images
    SamplerDesc sampler;
    std::string name;
};

struct TextureRef {
    i32 texture = -1; ///< index into ModelData::textures, -1 = none
    u32 texCoord = 0; ///< UV set; only set 0 is supported
    [[nodiscard]] bool valid() const { return texture >= 0; }
};

/// @brief glTF PBR metallic-roughness material, plus the extensions iroha reads.
struct MaterialData {
    std::string name;
    glm::vec4 baseColorFactor{1.f};
    TextureRef baseColorTexture;              ///< sRGB
    f32 metallicFactor = 1.f;
    f32 roughnessFactor = 1.f;
    TextureRef metallicRoughnessTexture;      ///< linear; roughness in G, metallic in B
    TextureRef normalTexture;                 ///< linear, tangent space
    f32 normalScale = 1.f;
    TextureRef occlusionTexture;              ///< linear, R channel
    f32 occlusionStrength = 1.f;
    TextureRef emissiveTexture;               ///< sRGB
    glm::vec3 emissiveFactor{0.f};
    f32 emissiveStrength = 1.f;               ///< KHR_materials_emissive_strength
    AlphaMode alphaMode = AlphaMode::Opaque;
    f32 alphaCutoff = 0.5f;
    bool doubleSided = false;
    bool unlit = false;                       ///< KHR_materials_unlit
    f32 ior = 1.5f;                           ///< KHR_materials_ior
    f32 transmissionFactor = 0.f;             ///< KHR_materials_transmission
    TextureRef transmissionTexture;           ///< linear, R channel
    f32 thicknessFactor = 0.f;                ///< KHR_materials_volume (0 = thin-walled)
    TextureRef thicknessTexture;              ///< linear, G channel
    glm::vec3 attenuationColor{1.f};          ///< color white light turns after attenuationDistance
    f32 attenuationDistance = 0.f;            ///< 0 = infinite (no absorption)
    f32 dispersion = 0.f;                     ///< KHR_materials_dispersion: 20 / Abbe number, 0 = none
};

enum class LightType : u8 { Directional, Point, Spot };

/// @brief KHR_lights_punctual light. Placed by the node that references it (used from M3).
struct LightData {
    std::string name;
    LightType type = LightType::Point;
    glm::vec3 color{1.f};
    f32 intensity = 1.f;  ///< candela (point, spot) or lux (directional)
    f32 range = 0.f;      ///< 0 = infinite
    f32 innerConeAngle = 0.f;
    f32 outerConeAngle = 0.785398f;
};

/// @brief glTF camera (used from M3).
struct CameraData {
    std::string name;
    bool perspective = true;
    f32 yfov = 0.8f;        ///< radians (perspective)
    f32 aspectRatio = 0.f;  ///< 0 = use the viewport's
    f32 xmag = 1.f, ymag = 1.f;
    f32 znear = 0.1f;
    f32 zfar = 0.f;         ///< 0 = infinite
};

struct NodeData {
    std::string name;
    i32 parent = -1;
    std::vector<u32> children;
    glm::mat4 local{1.f};
    glm::mat4 world{1.f};      ///< parent chain applied (default scene only)
    std::vector<u32> meshes;   ///< indices into ModelData::meshes (one per glTF primitive)
    i32 light = -1;            ///< index into ModelData::lights
    i32 camera = -1;           ///< index into ModelData::cameras
    bool inScene = false;      ///< reachable from the default scene's roots
};

struct ModelData {
    std::string name;
    std::filesystem::path source;
    std::vector<ImageData> images;
    std::vector<TextureData> textures;
    std::vector<MaterialData> materials;
    std::vector<MeshData> meshes;
    std::vector<NodeData> nodes;
    std::vector<u32> roots;     ///< root nodes of the default scene
    std::vector<LightData> lights;
    std::vector<CameraData> cameras;
    Aabb bounds;                ///< world-space bounds of every mesh in the default scene
    std::vector<std::string> warnings; ///< unsupported features that were skipped

    [[nodiscard]] usize triangleCount() const;
};

namespace assets {

struct GltfLoadOptions {
    /// Generate tangents for primitives that have UVs but no TANGENT attribute.
    bool generateTangents = true;
    /// Generate flat normals for primitives without NORMAL.
    bool generateNormals = true;
    /// Threads used to decode images (0 = hardware concurrency).
    u32 decodeThreads = 0;
    /// Transcode target for KHR_texture_basisu (KTX2) images: GpuScene::textureCompression().
    TextureCompression textureCompression = TextureCompression::Bc;
};

/// @brief Load a glTF 2.0 file (.gltf with external or embedded buffers, or .glb).
///
/// Supported: triangle primitives (indexed or not), POSITION / NORMAL / TANGENT /
/// TEXCOORD_0 in any accessor type (normalized, quantized), sparse accessors, PNG and
/// JPEG images (embedded, data URI or external), KTX2 images through KHR_texture_basisu
/// (preferred over the PNG / JPEG fallback, which is then not decoded; Basis Universal is
/// transcoded to `options.textureCompression`), samplers, the metallic-roughness model,
/// node hierarchies with TRS or matrices, KHR_lights_punctual, KHR_materials_emissive_strength,
/// _unlit, _ior, _transmission, _volume, KHR_mesh_quantization.
/// Skipped with a warning: non-triangle primitives, skins, morph targets, animations,
/// KHR_texture_transform, texture coordinate sets other than 0, vertex colors,
/// WebP and DDS images, Draco and meshopt compression.
[[nodiscard]] Expected<ModelData> loadGltf(const std::filesystem::path& path, const GltfLoadOptions& options = {});

/// @brief Compute per-vertex tangents for a triangle list (accumulated per-triangle UV
/// derivatives, Gram-Schmidt orthogonalized against the normal, with handedness in w
/// following the glTF convention: cross(normal, tangent) * w points toward decreasing v).
void generateTangents(std::vector<Vertex>& vertices, const std::vector<u32>& indices);

} // namespace assets
} // namespace iroha
