#pragma once

#include <iroha/iroha.hpp>

namespace sandbox {

/// --cloth-test: what cloth does, without a window or a graphics card. Returns how many checks failed.
int testCloth();

/// --cloth-scene-test, and part of --self-test: cloth that is an entity, and what is drawn of it.
int testSceneCloth(iroha::Scene& scene);

} // namespace sandbox
