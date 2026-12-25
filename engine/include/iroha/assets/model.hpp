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
#include "iroha/assets/mesh_clusters.hpp"
#include "iroha/core/expected.hpp"
#include "iroha/core/math.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/resources.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/gtc/type_precision.hpp>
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

/// @brief Up to four joint influences of a vertex (glTF JOINTS_0 / WEIGHTS_0), in a
/// stream parallel to the vertices. Matches `SkinVertex` in shaders/passes/skinning.slang.
struct SkinVertex {
    glm::u16vec4 joints{0};   ///< indices into the skin's joint list
    glm::vec4 weights{0.f};   ///< sum to 1; all 0 = the vertex keeps its bind pose
};
static_assert(sizeof(SkinVertex) == 24, "SkinVertex must match shaders/passes/skinning.slang");

/// @brief A morph target (blend shape) of a mesh: per-vertex offsets added in proportion
/// to the target's weight (glTF `targets`). Each array holds one entry per vertex (or per
/// entry of `vertices`), or is empty when the target leaves that attribute alone.
struct MorphTarget {
    std::string name;            ///< from the mesh's `extras.targetNames` (Blender's shape key names), else empty
    f32 defaultWeight = 0.f;     ///< glTF mesh.weights
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec3> tangents; ///< xyz offset (the handedness does not morph)
    /// The vertices the offsets belong to, ascending: for a target that moves few of them.
    /// Empty = one offset per vertex of the mesh (as loadGltf makes them).
    std::vector<u32> vertices;
};

enum class AlphaMode : u8 { Opaque, Mask, Blend };

/// @brief One drawable piece of geometry with one material (a glTF primitive).
struct MeshData {
    std::string name;
    std::vector<Vertex> vertices;
    std::vector<u32> indices; ///< triangle list, indices into `vertices`
    i32 material = -1;        ///< index into ModelData::materials, -1 = default material
    Aabb bounds;              ///< object-space bounds
    /// Joint influences, one per vertex (empty when the mesh is not skinned). Joint
    /// indices refer to the joints of the skin of the node that places the mesh.
    std::vector<SkinVertex> skin;
    /// Morph targets, blended (with their weights) before skinning. Empty = none.
    std::vector<MorphTarget> morphTargets;
    /// The mesh in clusters (buildMeshClusters). May be empty, or outdated by changes of the
    /// vertices: createMesh notices.
    MeshClusters clusters;
};

/// @brief A glTF skin: the joints (nodes) that deform the meshes of nodes that use it.
struct SkinData {
    std::string name;
    std::vector<u32> joints;                    ///< node indices
    std::vector<glm::mat4> inverseBindMatrices; ///< one per joint: mesh space to the joint's bind space
    i32 skeleton = -1;                          ///< optional common root node, -1 = none
};

/// @brief What an AnimationChannel drives.
enum class AnimationPath : u8 { Translation, Rotation, Scale, Weights };

/// @brief How values between two keys are found (glTF's; Linear turns rotations along the
/// shortest arc).
enum class AnimationInterpolation : u8 { Linear, Step, CubicSpline };

/// @brief One animated property of one node over time.
struct AnimationChannel {
    u32 node = 0; ///< index into ModelData::nodes
    AnimationPath path = AnimationPath::Translation;
    AnimationInterpolation interpolation = AnimationInterpolation::Linear;
    u32 width = 3;            ///< floats per value: 3, 4 for a rotation (x, y, z, w), or the number of weights
    std::vector<f32> times;   ///< s, ascending
    std::vector<f32> values;  ///< `width` per key; CubicSpline: in-tangent, value, out-tangent (3 x width)
};

/// @brief A glTF animation: channels that play together. Scene::playAnimation plays it.
struct AnimationClip {
    std::string name;
    f32 duration = 0.f; ///< s: the last key of any channel
    std::vector<AnimationChannel> channels;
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
    f32 diffuseTransmissionFactor = 0.f;      ///< KHR_materials_diffuse_transmission
    TextureRef diffuseTransmissionTexture;    ///< linear, A channel
    glm::vec3 diffuseTransmissionColorFactor{1.f};
    TextureRef diffuseTransmissionColorTexture; ///< sRGB
    /// Subsurface scattering (GpuScene's Material::subsurface). glTF has no published
    /// extension for it: the loader turns it on (1) for thick translucent materials
    /// (diffuse transmission with a KHR_materials_volume thickness), with the scatter
    /// distance per channel taken from the volume's attenuation (its mean free path).
    f32 subsurface = 0.f;
    glm::vec3 subsurfaceRadius{0.008f, 0.003f, 0.0015f}; ///< scatter distance per channel (mesh units)
    glm::vec3 sheenColorFactor{0.f};          ///< KHR_materials_sheen
    TextureRef sheenColorTexture;             ///< sRGB, RGB
    f32 sheenRoughnessFactor = 0.f;
    TextureRef sheenRoughnessTexture;         ///< linear, A channel
    f32 anisotropyStrength = 0.f;             ///< KHR_materials_anisotropy
    f32 anisotropyRotation = 0.f;             ///< radians
    TextureRef anisotropyTexture;             ///< linear: RG direction, B strength
    f32 clearcoatFactor = 0.f;                ///< KHR_materials_clearcoat
    TextureRef clearcoatTexture;              ///< linear, R channel
    f32 clearcoatRoughnessFactor = 0.f;
    TextureRef clearcoatRoughnessTexture;     ///< linear, G channel
    TextureRef clearcoatNormalTexture;        ///< linear, tangent space
    f32 clearcoatNormalScale = 1.f;
    /// Hair (GpuScene's Material::hair): glTF has no hair extension; the loader reads it
    /// from the material's extras, `"iroha_hair": {"shift": .., "scatter": .., "specular": ..}`
    /// (each optional), as Blender writes custom properties.
    bool hair = false;
    f32 hairShift = 0.035f;
    f32 hairScatter = 0.5f;
    f32 hairSpecular = 1.f;
    /// Wind (GpuScene's Material::windBend and the fields after it): glTF has no wind
    /// extension; the loader reads it from the material's extras, `"iroha_wind": {"bend": ..,
    /// "flutter": .., "frequency": .., "height": .., "group": ..}` (each optional).
    f32 windBend = 0.f;
    f32 windFlutter = 0.f;
    f32 windFrequency = 1.f;
    f32 windHeight = 0.f;
    u32 windGroup = 0;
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
    i32 skin = -1;             ///< index into ModelData::skins (for its skinned meshes)
    std::vector<f32> morphWeights; ///< glTF node.weights: the morph weights of its meshes (empty = their defaults)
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
    std::vector<SkinData> skins;
    std::vector<AnimationClip> animations;
    Aabb bounds;                ///< world-space bounds of every mesh in the default scene (bind pose)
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
    /// Split large static meshes into clusters here, on the loading thread, to have them from the first frame
    /// on. Takes about 4 seconds for a million triangles. Otherwise GpuScene does it in the background.
    bool clusters = false;
};

/// @brief Load a glTF 2.0 file (.gltf with external or embedded buffers, or .glb).
///
/// Supported: triangle primitives (indexed or not), POSITION / NORMAL / TANGENT /
/// TEXCOORD_0 / JOINTS_0 / WEIGHTS_0 in any accessor type (normalized, quantized), skins
/// (joints and inverse bind matrices; JOINTS_1 / WEIGHTS_1 are folded in by keeping the
/// four largest weights), morph targets (POSITION / NORMAL / TANGENT offsets, default
/// mesh weights, node weights, `extras.targetNames`), animations (joints, nodes and morph weights;
/// step, linear and cubic spline keys), sparse accessors, PNG and
/// JPEG images (embedded, data URI or external), KTX2 images through KHR_texture_basisu
/// (preferred over the PNG / JPEG fallback, which is then not decoded; Basis Universal is
/// transcoded to `options.textureCompression`), samplers, the metallic-roughness model,
/// node hierarchies with TRS or matrices, KHR_lights_punctual, KHR_materials_emissive_strength,
/// _unlit, _ior, _transmission, _volume, KHR_mesh_quantization.
/// Skipped with a warning: non-triangle primitives,
/// KHR_texture_transform, texture coordinate sets other than 0, vertex colors,
/// WebP and DDS images, Draco and meshopt compression.
[[nodiscard]] Expected<ModelData> loadGltf(const std::filesystem::path& path, const GltfLoadOptions& options = {});

/// @brief Compute per-vertex tangents for a triangle list (accumulated per-triangle UV
/// derivatives, Gram-Schmidt orthogonalized against the normal, with handedness in w
/// following the glTF convention: cross(normal, tangent) * w points toward decreasing v).
void generateTangents(std::vector<Vertex>& vertices, const std::vector<u32>& indices);

} // namespace assets
} // namespace iroha
