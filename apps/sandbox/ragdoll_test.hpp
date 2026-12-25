#pragma once

#include <iroha/iroha.hpp>

namespace sandbox {

/// --ragdoll-test, and part of --self-test: the robot (character.glb) goes limp in every way there is.
/// In a Physics of its own, which the scene has no longer when it returns. Returns the number of failures.
int testRagdolls(iroha::Scene& scene, iroha::ModelHandle robot);

} // namespace sandbox
