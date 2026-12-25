#pragma once

// Shared by scene.cpp, scene_physics.cpp and scene_ragdoll.cpp.

#include "iroha/scene/components.hpp"

namespace iroha {

inline constexpr u64 kEntityBit = u64{1} << 32; // so that entity 0 differs from "none"
/// BodyDesc::userData of the scene's bodies.
inline u64 toUserData(Entity e) { return kEntityBit | entt::to_integral(e); }

// Tags of entities with a RigidBody.

struct BodyMoved {};    ///< its world transform changed, by the app or by applyPhysics
struct BodySettling {}; ///< its body moved: the entity follows

} // namespace iroha
