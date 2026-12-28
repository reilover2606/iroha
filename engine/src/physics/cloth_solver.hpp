#pragma once

// Cloth on Jolt's soft bodies: what they lack is here. Air, damping between neighbors, cloth on itself, and
// pins that feel the pull. Only physics.cpp and cloth_solver.cpp see this (they are compiled like Jolt).

#include "iroha/physics/physics.hpp"

#include "physics/cloth_body.hpp"

#include <Jolt/Jolt.h>

#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyLockInterface.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/SoftBody/SoftBodyCreationSettings.h>
#include <Jolt/Physics/SoftBody/SoftBodyMotionProperties.h>

#include <array>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace iroha {

/// Stays where it is: the contact listener looks at it during a step.
struct ClothData {
    struct Pin {
        u32 particle = 0;
        BodyHandle body;
        JPH::BodyID id;             ///< of the body, invalid = the world
        glm::vec3 at{0.f};          ///< where it is held: in the world, or from the body's center of mass, in its axes
        f32 breakForce = 0.f;
        glm::vec3 force{0.f}, settled{0.f}, last{0.f}; ///< settled: when the body that holds it fell asleep
        /// Nothing the cloth does moves it, and nobody asks for its force.
        [[nodiscard]] bool anchor(const JPH::Body* held) const { return !(held && held->IsDynamic()) && breakForce == std::numeric_limits<f32>::infinity(); }
    };
    ClothFabric fabric;
    f32 thickness = 0.01f, wind = 1.f, gravityFactor = 1.f;
    u32 iterations = 10;
    bool selfCollision = false;
    u8 layer = 0;
    u64 userData = 0;

    JPH::BodyID id;
    std::vector<u32> particleOf; ///< of each vertex of the desc
    std::vector<u32> faces;      ///< particles, three each
    std::vector<f32> mass;       ///< of each particle, kg
    std::vector<glm::vec3> rest; ///< of each particle, scaled
    std::vector<std::array<u32, 2>> edges; ///< each once
    std::vector<f32> lengths;    ///< of the edges at rest
    std::vector<Pin> pins;
    std::vector<std::pair<JPH::BodyID, bool>> meets; ///< bodies it was told to collide with, or not to
    std::vector<u32> anchors;    ///< particles that `weave` tied the others to
    /// Jolt steps cloth that hangs on what does not move. What pulls on others, tears off or lies on itself needs more than
    /// Jolt looks at: it takes its small steps one by one, after Jolt's.
    bool fine = false;
    bool stepping = false, still = false; ///< in such steps; and those of an editor, in which nothing else moves
    bool awake = true;                    ///< if fine; otherwise Jolt knows
    f32 calmFor = 0.f;
    std::vector<JPH::Vec3> stayedAt; ///< fine: where its particles have stayed for `stayedFor` seconds
    f32 stayedFor = 0.f;
    f32 slowFor = 0.f; ///< fine: s for which it has crept at most
    f32 apart = 0.f;             ///< distance kept between its own folds
    f32 edge = 0.f;              ///< how long its edges are, on average

    // Clothes.
    bool alone = false;
    bool aimed = false;                ///< it was told where its particles belong; until then, where they started
    f32 shape = 0.f, inertia = 1.f;
    std::vector<f32> loose;            ///< of each particle; empty: free
    std::vector<glm::vec3> from, to;   ///< where they belong: before the next step, and after it
    struct Lies {
        ClothBodyHandle handle;
        std::vector<u32> hints;        ///< of each particle: the triangle it was close to
        u64 seen = 0;                  ///< its version that the last step went to
        const ClothBodyData* body = nullptr; ///< during a step
    };
    std::vector<Lies> lies;
    bool carried = false;              ///< taken along in the next step
    glm::vec3 carryBy{0.f}, carryAround{0.f};
    glm::quat carryTurn{1.f, 0.f, 0.f, 0.f};
    struct Contact {
        u32 particle = 0;
        JPH::Vec3 point, normal, speed; ///< on the surface at the end of the step, in the world
        JPH::Vec3 from;                 ///< the particle from there, when it was found
    };
    std::vector<Contact> contacts, contactsBefore; ///< body by body, by particle
    std::vector<usize> contactEnds;    ///< of each body

    std::vector<glm::vec3> before, now; ///< particles in the world
    u32 touching = 0;            ///< written by the listener
    std::array<glm::vec3, 8> air{}; ///< wind at the corners of its bounds
    JPH::AABox bounds;
    std::vector<JPH::Vec3> change;  // scratch
    std::vector<u32> cells, sorted;
    std::vector<glm::ivec3> cellOf;
    struct Close {
        u32 particle, face;
        f32 side; ///< of the face the particle is on, 1 or -1
    };
    std::vector<Close> close, closeBefore; ///< by face

    /// Unless it was told otherwise, it passes through what holds it.
    [[nodiscard]] bool collidesWith(const JPH::BodyID& body) const;
    [[nodiscard]] bool toldOf(const JPH::BodyID& body) const;
    [[nodiscard]] Pin* pinOf(u32 particle);
    [[nodiscard]] const Pin* pinOf(u32 particle) const { return const_cast<ClothData*>(this)->pinOf(particle); }
};

/// Everything of the desc but the pins. `out.id` stays invalid; `settings` makes the soft body, once it is woven.
Expected<void> prepareCloth(const ClothDesc& desc, ClothData& out, JPH::SoftBodyCreationSettings& settings);

/// Its threads for Jolt: along, on the bias, against folds, and from each particle the longest way from the nearest of
/// `c.anchors`, so that it hangs without sagging however few the iterations are. The last kind pulls only on the cloth, not
/// back on the anchor, so none goes to pins whose force counts.
JPH::Ref<JPH::SoftBodySharedSettings> weave(const ClothData& c);

/// Before a step of `dt` seconds: moves its pins, and lets the wind and the friction within the cloth act.
void beforeClothStep(ClothData& c, JPH::Body& soft, const JPH::BodyLockInterface& bodies, f32 dt);

/// After it: reads where it is.
void afterClothStep(ClothData& c, JPH::Body& soft);

/// Between the two, for cloth that is `fine`: the step itself. Pulls on the bodies that hold it, unless the world stands still.
/// Pins that gave way are gone.
void fineClothStep(ClothData& c, JPH::Body& soft, JPH::PhysicsSystem& system, f32 dt);
/// Whether it has come to rest after a step of its own, and may; then it is still.
bool clothRests(ClothData& c, JPH::Body& soft, f32 dt, bool may);

} // namespace iroha
