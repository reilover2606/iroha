#pragma once

#include <iroha/iroha.hpp>

namespace sandbox {

/// --clothes-test: dress a mannequin that walks, runs, spins, bends and sits, without a window or a GPU, and check that its
/// clothes stay on, outside and in one piece. Returns how many checks failed.
int testClothes();

/// The same as entities of a scene: Scene::dress and what is drawn of it. Leaves the scene as it was. Returns how many failed.
int testSceneClothes(iroha::Scene& scene);

} // namespace sandbox
