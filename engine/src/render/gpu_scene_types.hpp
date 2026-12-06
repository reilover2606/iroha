#pragma once

// C++ mirrors of the structs in shaders/iroha/scene.slang (scalar layout). Keep the two
// files in sync; the static_asserts catch size drift.

#include "iroha/core/types.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace iroha::gpu {

inline constexpr u32 kNoTexture = 0xFFFFFFFFu;
inline constexpr u32 kMaterialDoubleSided = 1u << 0;
inline constexpr u32 kMaterialUnlit = 1u << 1;
inline constexpr u32 kSceneCulling = 1u << 0;

struct Material {
    glm::vec4 baseColorFactor;
    glm::vec3 emissive;
    f32 alphaCutoff;
    f32 metallic;
    f32 roughness;
    f32 normalScale;
    f32 occlusionStrength;
    u32 baseColorTexture;
    u32 metallicRoughnessTexture;
    u32 normalTexture;
    u32 occlusionTexture;
    u32 emissiveTexture;
    u32 alphaMode;
    u32 flags;
    u32 pad0;
    f32 ior;
    f32 transmission;
    f32 thickness;
    f32 pad1;
};
static_assert(sizeof(Material) == 96);

struct Draw {
    glm::vec4 model[3];
    glm::vec4 normalMatrix[3];
    glm::vec4 boundsSphere;
    u32 baseVertex;
    u32 firstIndex;
    u32 indexCount;
    u32 material;
};
static_assert(sizeof(Draw) == 128);

struct DrawCommand {
    u32 indexCount;
    u32 instanceCount;
    u32 firstIndex;
    i32 vertexOffset;
    u32 firstInstance;
};
static_assert(sizeof(DrawCommand) == 20);

struct SceneGlobals {
    glm::mat4 viewProj;
    glm::mat4 view;
    glm::mat4 proj;
    glm::vec4 cameraPosition;
    glm::vec4 frustum[6];
    glm::vec4 sunDirection;
    glm::vec4 sunColor;
    glm::vec4 skyColor;
    glm::vec4 groundColor;
    u64 vertices;
    u64 draws;
    u64 materials;
    u64 commands;
    u64 counts;
    u32 drawCount;
    u32 bucketCapacity;
    u32 flags;
    u32 debugView;
};
static_assert(sizeof(SceneGlobals) == 64 * 3 + 16 + 96 + 64 + 40 + 16);

struct ScenePush {
    u64 globals;
    u32 bucket;
    u32 pad;
};

} // namespace iroha::gpu
