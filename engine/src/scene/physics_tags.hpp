#pragma once

// Tags of entities with a RigidBody, shared by scene.cpp and scene_physics.cpp.

namespace iroha {

struct BodyMoved {};    ///< its world transform changed, by the app or by applyPhysics
struct BodySettling {}; ///< its body moved: the entity follows

} // namespace iroha
