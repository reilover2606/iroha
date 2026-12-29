#pragma once

/// @file damage.hpp
/// @brief Things that a crash dents and breaks: a component of an entity with a Dynamic RigidBody, a Vehicle or
/// anything else. Scene::stepPhysics takes the blows (Physics::blows) and passes them on to what is near.

#include "iroha/assets/model.hpp"
#include "iroha/core/types.hpp"
#include "iroha/physics/physics.hpp"
#include "iroha/render/handles.hpp"

#include <entt/entity/entity.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <memory>
#include <vector>

namespace iroha {

enum class DamagePartKind : u8 {
    Panel, ///< doors, bumpers, hoods, mirrors: loosen, then fall off
    Glass, ///< breaks and is gone
};

/// @brief Something of the model that comes off or breaks.
struct DamagePart {
    entt::entity entity{entt::null}; ///< below the damaged one, with all that is below it
    DamagePartKind kind = DamagePartKind::Panel;
    f32 toughness = 1.f;             ///< 2 = takes twice as much
    f32 mass = 10.f;                 ///< kg, once it has fallen off
    /// Panels only. A loose one swings about this line, in the damaged entity's space in meters (its model unscaled).
    /// No axis: it stays put until it falls off.
    glm::vec3 hinge{0.f}, axis{0.f};
    f32 opens = 1.1f;                ///< radians it swings at most, turning about `axis` by the right-hand rule
};

struct DamageDesc {
    f32 toughness = 1.f;   ///< 2 = everything takes twice as much
    f32 yield = 1.5f;      ///< m/s: a softer blow does nothing
    f32 maxDent = 0.35f;   ///< meters the surface is pushed in at most
    f32 detail = 0.09f;    ///< meters: triangles with longer edges are divided once they are dented
    std::vector<DamagePart> parts;
    bool wheels = true;    ///< of a Vehicle: they bend, burst and come off
    glm::vec3 engine{0.f}; ///< of a Vehicle, in its space; all 0 = near the front of its shapes
    f32 engineRadius = 0.9f; ///< blows this close weaken it; 0 = it never dies
    f32 lostLife = 0.f;    ///< seconds after which what fell off is hidden and stops colliding; 0 = it stays
};

/// @brief What broke, for sounds, particles and points.
struct DamageEvent {
    enum class Kind : u8 { Blow, Scrape, PartLoose, PartLost, GlassBroke, LampBroke, WheelBent, TireBurst, WheelLost, EngineDied };
    Kind kind = Kind::Blow;
    entt::entity entity{entt::null}; ///< the damaged one
    entt::entity part{entt::null};   ///< of it, if it is one with an entity
    glm::vec3 position{0.f};         ///< in the world
    glm::vec3 normal{0.f};           ///< into the damaged one
    glm::vec3 velocity{0.f};         ///< of it there; for Scrape, along the other
    f32 strength = 0.f;              ///< Blow: meters of dent. Scrape: m/s
    StepSurface surface = StepSurface::Stone; ///< of what it hit
};

/// @brief A mesh fine enough to bend, and how it is bent. To read, e.g. to save the wreck.
struct DentMesh {
    std::vector<Vertex> rest, vertices; ///< before and now
    std::vector<u32> indices;

    // Managed by Scene.
    std::vector<u32> group;           ///< of each vertex: those at one place with one normal are shaded as one
    std::vector<glm::vec3> flat;      ///< per group: the normal of its triangles at rest, times their area
    std::vector<glm::vec3> positions, normals;
    std::vector<glm::vec4> tangents;
};

/// @brief The entity's mesh can be dented, by the Damage of an entity above it (or its own). Set by Scene::setDentable.
struct Dentable {
    std::shared_ptr<const MeshData> mesh; ///< what its MeshRenderer draws

    // Managed by Scene.
    std::shared_ptr<DentMesh> dented; ///< from the first dent on
    MeshHandle whole, own;            ///< before it, and drawn instead
    bool changed = false;
};

struct Damage {
    DamageDesc desc;

    // Managed by Scene. To read:
    f32 taken = 0.f;            ///< meters of all dents together
    VehicleCondition condition; ///< of a Vehicle
    struct Part {
        f32 taken = 0.f; ///< 0.5 = loose, 1 = off
        bool loose = false, lost = false;
        f32 angle = 0.f, spin = 0.f;
        entt::entity parent{entt::null};
        glm::vec3 position{0.f}, scale{1.f};
        glm::quat rotation{1.f, 0.f, 0.f, 0.f};
        glm::mat4 rest{1.f}; ///< in the damaged entity's space, meters
        f32 lostFor = 0.f;
        bool gone = false;
    };
    std::vector<Part> parts;  ///< of desc.parts
    std::vector<Part> wheels; ///< of the Vehicle's
    std::vector<entt::entity> wheelEntities; ///< as they were
    std::vector<u32> brokenLamps;
    f32 engineTaken = 0.f;
    BodyHandle watched;
    VehicleHandle told;
    glm::vec3 velocity{0.f};
    bool ready = false;
};

} // namespace iroha
