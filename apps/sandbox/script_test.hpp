#pragma once

#include <iroha/iroha.hpp>

#include <filesystem>

namespace sandbox {

/// --script-test: vectors, events, timers, sounds, keys, errors and lifetimes, without a window or a
/// graphics card. Returns the number of failures.
int testScripts();

/// Part of --self-test: entities, animation and physics through scripts, in a scene of the caller with
/// no Physics of its own. `model` has the clips. Returns the number of failures.
int testSceneScripts(iroha::Scene& scene, iroha::MeshHandle box, iroha::ModelHandle model);

} // namespace sandbox
