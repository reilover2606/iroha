#pragma once

// C++ mirrors of the structs in shaders/iroha/scene.slang (scalar layout). Keep the two
// files in sync; the static_asserts catch size drift.

#include "iroha/core/types.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace iroha::gpu {

inline constexpr u32 kNoTexture = 0xFFFFFFFFu;
inline constexpr u32 kNoIndex = 0xFFFFFFFFu;
inline constexpr u32 kMaterialDoubleSided = 1u << 0;
inline constexpr u32 kMaterialUnlit = 1u << 1;

// SceneGlobals::flags
inline constexpr u32 kSceneOrthographic = 1u << 0;

// GpuView::flags
inline constexpr u32 kViewShadow = 1u << 0;  ///< no blended draws, no non-casters
inline constexpr u32 kViewNoCull = 1u << 1;  ///< frustum culling off
inline constexpr u32 kViewNoNear = 1u << 2;  ///< ignore the near plane (depth-clamped shadow cascades)

// Draw::material
inline constexpr u32 kDrawMaterialMask = 0x00FFFFFFu;
inline constexpr u32 kDrawNoShadow = 1u << 31;

inline constexpr u32 kLightDirectional = 0;
inline constexpr u32 kLightPoint = 1;
inline constexpr u32 kLightSpot = 2;

inline constexpr u32 kClusterX = 16;
inline constexpr u32 kClusterY = 9;
inline constexpr u32 kClusterZ = 24;
inline constexpr u32 kClusterCount = kClusterX * kClusterY * kClusterZ;
inline constexpr u32 kClusterMaxLights = 128;

inline constexpr u32 kSkyNone = 0;
inline constexpr u32 kSkyProcedural = 1;
inline constexpr u32 kSkyTexture = 2;

inline constexpr u32 kCountStride = 8; ///< counters per view (6 buckets, padded)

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
    u32 material; ///< material index | kDrawNoShadow
    glm::vec4 prevModel[3]; ///< model matrix rows of the previous frame (velocity)
};
static_assert(sizeof(Draw) == 176);

struct DrawCommand {
    u32 indexCount;
    u32 instanceCount;
    u32 firstIndex;
    i32 vertexOffset;
    u32 firstInstance;
};
static_assert(sizeof(DrawCommand) == 20);

struct View {
    glm::mat4 viewProj;
    glm::vec4 frustum[6];
    u32 commandBase;
    u32 countBase;
    u32 flags;
    u32 pad;
};
static_assert(sizeof(View) == 176);

struct Light {
    glm::vec3 position;
    f32 range;
    glm::vec3 direction; ///< the direction the light travels
    u32 type;
    glm::vec3 color;     ///< color * intensity
    i32 shadow;          ///< index into SceneGlobals::shadows, -1 = none
    f32 spotScale;
    f32 spotOffset;
    f32 pad0;
    f32 pad1;
};
static_assert(sizeof(Light) == 64);

struct Shadow {
    glm::mat4 viewProj;
    u32 texture;     ///< bindless sampled index of the depth map
    f32 texelScale;  ///< world size of a texel (orthographic) or per unit of distance (perspective)
    u32 perspective;
    f32 pad;
};
static_assert(sizeof(Shadow) == 80);

struct SceneGlobals {
    glm::mat4 viewProj;
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 invViewProj;
    glm::mat4 viewProjNoJitter; ///< viewProj without the TAA jitter
    glm::mat4 prevViewProj;     ///< last frame's viewProjNoJitter
    glm::vec4 cameraPosition;
    glm::vec4 viewport;      ///< width, height, 1 / width, 1 / height
    glm::vec4 clusterParams; ///< near, far, slice scale, slice bias
    glm::vec4 projParams;    ///< proj[0][0], proj[1][1], proj[3][0], proj[3][1]
    glm::vec4 cascadeSplits; ///< view depth where each cascade ends
    glm::vec4 skyZenith;
    glm::vec4 skyHorizon;
    glm::vec4 skyGround;
    glm::vec4 ambientSky;
    glm::vec4 ambientGround;
    glm::vec4 shadowParams;  ///< normal bias (texels), filter radius (texels), cascade fade fraction, unused
    glm::vec4 exposure;      ///< pre-exposure, emissive scale (luminance per unit * pre-exposure), unused, unused
    u64 vertices;
    u64 draws;
    u64 materials;
    u64 commands;
    u64 counts;
    u64 views;
    u64 lights;
    u64 shadows;
    u64 clusterLights;
    u64 clusterCounts;
    u32 drawCount;
    u32 viewCount;
    u32 lightCount;
    u32 directionalCount;
    u32 cascadeCount;
    i32 sunShadowLight; ///< index of the directional light that owns the cascades, -1 = none
    u32 flags;
    u32 debugView;
    u32 skyMode;
    u32 skyTexture;     ///< packed texture reference
    u32 shadowSampler;  ///< bindless index of the comparison sampler
    u32 sunLight;       ///< light drawn as the sun disk, kNoIndex = none
    u32 bucketOffset[8];///< start of each bucket inside a view's command region; [6] = total
};
static_assert(sizeof(SceneGlobals) == 64 * 6 + 16 * 12 + 8 * 10 + 4 * 12 + 4 * 8);

struct ScenePush {
    u64 globals;
    u32 bucket;
    u32 view;
};

} // namespace iroha::gpu
