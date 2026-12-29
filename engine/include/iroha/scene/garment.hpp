#pragma once

/// @file garment.hpp
/// @brief Clothes on characters: skinned meshes that move like cloth, on the skin of the one who wears them.
///
/// @code
/// const auto data = *iroha::assets::loadGltf("hero.glb");      // keep it, or load it once per kind of character
/// const iroha::Entity hero = scene.instantiate(*gpuScene->uploadModel(data));
/// // The mesh of the node "skirt" becomes cloth that lies on the mesh of "body": sewn on at the waist, freer
/// // toward the hem.
/// scene.dress(hero, data, "skirt", {"body"}, {
///     .cloth = {.fabric = iroha::ClothFabric::wool()},
///     .looseAt = [](const iroha::Vertex& v) { return glm::clamp((1.0f - v.position.y) * 1.5f, 0.f, 0.5f); }});
/// @endcode
///
/// Name what is worn beneath along with the body: dress(hero, data, "cape", {"body", "shirt"}), after the shirt.
///
/// Clothes are stepped by Scene::update, on the pose that is about to be drawn, by the time that stepPhysics has gone on; or by
/// Scene::stepGarments, in an editor. A Physics is needed (Scene::setPhysics); without one they are skinned like any mesh.

#include "iroha/assets/model.hpp"
#include "iroha/physics/cloth.hpp"
#include "iroha/render/gpu_scene.hpp"

#include <entt/entity/entity.hpp>
#include <glm/gtc/quaternion.hpp>

#include <functional>
#include <memory>
#include <vector>

namespace iroha {

using Entity = entt::entity;

/// @brief How a garment is worn and made.
struct GarmentDesc {
    /// fabric, thickness, iterations, selfCollision, wind, gravityFactor, shape, inertia and layer count; the rest comes from the mesh.
    /// `shape` keeps a coat's cut or a tie's place. `iterations` are for 1/60 s, whatever the frame rate.
    ClothDesc cloth;
    /// m that each vertex may get away from where the skin would put it: 0 = sewn on, infinity = free. Clothes that hold by
    /// themselves, like a shirt on shoulders, need nothing sewn on.
    std::vector<f32> loose;
    /// The same as a function of the vertex as it is in the mesh, if `loose` is empty. Neither: 0.3 m for all.
    std::function<f32(const Vertex&)> looseAt;
    /// What it lies on: entities with a ClothSurface (Scene::setClothSurface), and other Garments, worn beneath it.
    std::vector<Entity> on;
    /// Simulate at most about this many vertices, and let them carry the mesh that is drawn: for dense or thick meshes. 0 = every vertex.
    u32 vertices = 0;
    /// m from the camera: farther away it is skinned like any mesh, which costs next to nothing. 0 = always cloth.
    f32 range = 0.f;
};

/// @brief The skin of a character, or any other mesh of an entity, as something that Garments lie on: as it is posed and morphed.
struct ClothSurface {
    std::shared_ptr<const MeshData> mesh; ///< that the entity draws, or a simpler one with the same skin

    // Managed by Scene.
    ClothBodyHandle body;
    std::vector<glm::vec3> posed;
    bool failed = false;
};

/// @brief Clothing (Scene::setGarment). The entity has a mesh, and a Skin or MorphWeights as other meshes do.
struct Garment {
    std::shared_ptr<const MeshData> mesh; ///< the one that the entity draws
    GarmentDesc desc;
    bool active = true;   ///< false: skinned like any mesh. It changes over within a moment

    // Managed by Scene.
    /// A vertex that is drawn, on the triangle of the cloth that carries it.
    struct Carried {
        glm::uvec3 on{0};
        glm::vec3 part{0.f};   ///< of its corners; may be negative beyond an edge
        f32 height = 0.f;      ///< above it, along its normals
        glm::vec3 rest{0.f};   ///< and what is left, along the triangle's axes
        glm::vec3 normal{0.f}, tangent{0.f}; ///< of the drawn mesh, in the axes of its normal and first edge
    };
    struct Pattern {           ///< made once from the mesh
        std::vector<u32> source; ///< vertices of the mesh that are simulated
        std::vector<u32> indices;
        std::vector<Carried> carried; ///< each vertex of the mesh
        std::vector<f32> loose;  ///< of each vertex of the mesh
    };
    std::shared_ptr<const Pattern> pattern;
    ClothHandle cloth;
    ClothBodyHandle body;      ///< for what is worn over it
    std::vector<f32> weights;  ///< morph weights that it was cut with
    f32 scale = 1.f;           ///< that it was cut in
    f32 shown = 0.f;           ///< 1 = as cloth, 0 = skinned
    std::vector<glm::vec3> skinned, stepped; ///< where the skin puts each vertex of the mesh: now, and when it was last stepped
    std::vector<Vertex> drawn;
    InstanceHandle instance;
    bool failed = false;
};

/// @brief Give a mesh the joints and weights of the body it is worn on, for clothes that were modelled without a rig: each vertex takes
/// those of the closest place of the body. Both in the same pose and place. Needs a body with a skin; false if it has none.
bool copySkin(MeshData& garment, const MeshData& body);

/// @brief Cut a mesh for simulation: the vertices to keep, at most about `count`, spread evenly, and the triangles between them. Edges
/// of the cloth and vertices with `loose` 0 stay longest. Slivers go whatever the count. `GarmentDesc::vertices` does this.
struct ClothPattern {
    std::vector<u32> vertices; ///< of the mesh
    std::vector<u32> indices;  ///< into these
};
[[nodiscard]] ClothPattern coarserCloth(const MeshData& mesh, u32 count, std::span<const f32> loose = {});

} // namespace iroha
