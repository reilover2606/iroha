#pragma once

/// @file cloth.hpp
/// @brief Cloth for Physics::createCloth: flags, curtains, sails, tablecloths, nets, balloons.
///
/// @code
/// // A flag of 3 x 2 m on a pole, held along its left edge:
/// iroha::ClothDesc flag = iroha::ClothDesc::sheet({3.f, 2.f}, {30, 20});
/// for (u32 row = 0; row <= 20; ++row) flag.pins.push_back({.vertex = row * 31});
/// flag.position = {0.f, 8.f, 0.f};
/// flag.fabric = iroha::ClothFabric::nylon();
/// const iroha::ClothHandle cloth = *physics->createCloth(flag);
/// physics->setWind([](const glm::vec3&) { return glm::vec3(8.f, 0.f, 0.f); });
/// @endcode
///
/// With a Scene there is less to do: Scene::createCloth also draws it and brings the wind.

#include "iroha/core/types.hpp"
#include "iroha/physics/body_handle.hpp"

#include <glm/gtc/quaternion.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <limits>
#include <vector>

namespace iroha {

struct MeshData;

struct ClothHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const ClothHandle&, const ClothHandle&) = default;
};

/// @brief What cloth is made of, in the units of textile laboratories: a finer or coarser mesh of the
/// same fabric behaves alike.
struct ClothFabric {
    f32 weight = 0.15f;    ///< kg/m². Silk 0.05, cotton 0.15, denim 0.4, leather 1
    /// N per meter of width that would make it twice as long, along the threads. Cotton 4000, jersey 300,
    /// rubber 100. Heavy loads on light cloth need many iterations to reach it (ClothDesc::iterations).
    f32 stretch = 4000.f;
    f32 shear = 400.f;     ///< the same on the bias, across the threads: less for woven cloth
    f32 bend = 15.f;       ///< µN·m, against folds. Silk 3, cotton 15, denim 100, leather 1000
    f32 damping = 2.f;     ///< share of the motion between neighboring threads that is lost per second, about
    f32 friction = 0.4f;   ///< on other bodies: 0 = none, 1 = rubber
    /// How much air it catches: 1 = dense cloth, 0.3 = net, 0 = none (also no drag as it falls).
    f32 air = 1.f;

    [[nodiscard]] static ClothFabric silk();
    [[nodiscard]] static ClothFabric nylon();  ///< flags, tents, parachutes
    [[nodiscard]] static ClothFabric cotton(); ///< shirts, sheets, curtains
    [[nodiscard]] static ClothFabric jersey(); ///< stretches: T-shirts, tights
    [[nodiscard]] static ClothFabric wool();
    [[nodiscard]] static ClothFabric denim();
    [[nodiscard]] static ClothFabric leather();
    [[nodiscard]] static ClothFabric canvas(); ///< sails, tarpaulins
    [[nodiscard]] static ClothFabric rubber();
};

/// @brief A vertex that is held: by the world, or by a body, which it goes with and pulls.
struct ClothPin {
    u32 vertex = 0;
    BodyHandle body; ///< not valid = the world. The cloth does not collide with bodies that hold it
    /// N: pulled harder, it tears off. A pin that can tear, or that a Dynamic body holds, knows its force (Physics::pinForce); such
    /// cloth is stepped on one thread.
    f32 breakForce = std::numeric_limits<f32>::infinity();
};

struct ClothDesc {
    std::vector<glm::vec3> vertices; ///< the cloth at rest: how it was cut
    std::vector<u32> indices;        ///< triangles. Vertices at the same place are one (seams of a texture)
    glm::vec3 position{0.f};
    glm::quat rotation{1.f, 0.f, 0.f, 0.f};
    glm::vec3 scale{1.f};
    std::vector<ClothPin> pins;
    ClothFabric fabric;
    f32 thickness = 0.01f;    ///< m: it stays half of that away from what it touches
    /// Folds lie on each other, `thickness` apart, instead of passing through. For piles, tablecloths and close-ups: it costs two
    /// to five times as much, and such cloth is stepped on one thread.
    bool selfCollision = false;
    /// Of the solver in each step: more = less stretchy, slower. 10 for a flag, 20 for a curtain of 3000 vertices, 30 and
    /// more for close-ups and editors, 80 for 20 kg on a strip of canvas (its stiffness grows with their square).
    u32 iterations = 10;
    f32 gravityFactor = 1.f;
    f32 pressure = 0.f;       ///< Pa above the air around, for closed meshes: balloons, cushions
    f32 wind = 1.f;           ///< part of the wind that reaches it: 0 indoors
    u8 layer = 0;             ///< as BodyDesc::layer
    bool canSleep = true;
    u64 userData = 0;         ///< yours. With a Scene, the entity

    /// @brief A rectangle of size.x by size.y meters in cells.x by cells.y cells, upright, facing +Z: from the
    /// top left corner at (-size.x / 2, 0, 0) down to -size.y. Vertex = row * (cells.x + 1) + column.
    [[nodiscard]] static ClothDesc sheet(const glm::vec2& size, const glm::uvec2& cells);
    /// @brief Any mesh.
    [[nodiscard]] static ClothDesc of(const MeshData& mesh);
};

/// @brief The mesh of ClothDesc::sheet, with texture coordinates from the top left (0, 0) to 1: to draw it.
[[nodiscard]] MeshData clothSheet(const glm::vec2& size, const glm::uvec2& cells);

struct ClothState {
    bool active = false;     ///< false while it sleeps
    u32 vertices = 0;        ///< that are simulated: seams count once
    u32 pins = 0;            ///< that still hold
    u32 touching = 0;        ///< vertices that touched a body in the last step
    f32 stretch = 0.f;       ///< the most stretched edge: 0.1 = 10 % too long
    f32 speed = 0.f;         ///< m/s, on average
    glm::vec3 center{0.f};   ///< in the world
};

} // namespace iroha
