#pragma once

/// @file rail.hpp
/// @brief Trains and tracks in a Scene: Scene::setRailway, setRailCar, createTrack.

#include "iroha/physics/physics.hpp"
#include "iroha/physics/rail_mesh.hpp"
#include "iroha/physics/railway.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/scene/components.hpp"

#include <glm/vec3.hpp>

#include <vector>

namespace iroha {

/// @brief Entities below a car, standing as at rest when it is made. kNullEntity (or shorter lists): none.
struct RailCarParts {
    std::vector<Entity> bogies; ///< in the order of RailCarDesc::bogies: they turn with the track under them
    std::vector<Entity> wheels; ///< roll about their own middle; below a bogie they go along with it
};

/// @brief The entity runs on rails, for a scene with a Railway. With a Kinematic RigidBody beside it, it is solid.
struct RailCar {
    RailCarDesc desc;   ///< its lengths are in meters, also if the entity has a scale
    RailInput input;    ///< what its driver does; edit it freely
    RailPosition place; ///< where it was put
    RailCarParts parts;

    // Managed by Scene.
    RailCarHandle car;
    struct Wheel {
        glm::vec3 pivot{0.f}, axis{1.f, 0.f, 0.f}; ///< in the space of its parent, at rest
        BodyPose rest;
    };
    std::vector<BodyPose> bogies; ///< of each bogie entity at rest, in the car's space
    std::vector<Wheel> wheels;
    f32 drawnAngle = 0.f;
    bool ready = false, failed = false;
};

/// @brief What a track looks like.
struct RailTrackLook {
    MaterialHandle rails, sleepers, bed; ///< not valid = the default material
    TrackMeshDesc mesh;
    bool solid = true;  ///< for a scene with a Physics: the bed is a Static body to walk on and to tumble over
    StepSurface surface = StepSurface::Gravel;
};

/// @brief A blade of a switch: it follows Railway::branch.
struct RailBlade {
    SwitchHandle rail;
    std::vector<u32> closed; ///< for these branches it lies against its rail
    glm::vec3 up{0.f, 1.f, 0.f};
    f32 open = 0.f;          ///< radians about `up` otherwise
    f32 seconds = 0.8f;      ///< it takes to move
    f32 at = -1.f;           ///< managed by Scene: 0 = closed, 1 = open
};

/// @brief A mesh that goes with its entity.
struct OwnMesh {
    MeshHandle mesh;
};

} // namespace iroha
