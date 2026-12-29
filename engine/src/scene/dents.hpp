#pragma once

// Pushing in the surface of a mesh.

#include "iroha/assets/model.hpp"
#include "iroha/scene/damage.hpp"

#include <glm/mat4x4.hpp>

namespace iroha {

/// `toMeters`: from the mesh's space to one in meters. Edges longer than `detail` are halved until they are not.
[[nodiscard]] DentMesh makeDentMesh(const MeshData& mesh, const glm::mat4& toMeters, f32 detail);

struct Dent {
    glm::vec3 at{0.f}, into{0.f}; ///< in meters' space; into: the way it is pushed, of length 1
    f32 depth = 0.f, radius = 0.f, most = 0.35f;
};
/// Returns whether anything moved.
bool dent(DentMesh& mesh, const glm::mat4& toMeters, const Dent& d);

} // namespace iroha
