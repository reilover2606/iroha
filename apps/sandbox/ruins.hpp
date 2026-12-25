#pragma once

// --ruins: walls of rough bricks with a crumbled top, each of several hundred thousand triangles: what
// cluster culling (SceneView::clusterCulling) is for. --cluster-test compares the image with and without it.

#include <iroha/iroha.hpp>

namespace sandbox {

class Ruins {
public:
    /// `step`: size of the walls' triangles in meters.
    Ruins(iroha::Scene& scene, const glm::vec3& origin, iroha::f32 step = 0.04f);

    /// Camera-to-world of --cluster-test's poses: along the walls, round corners, cuts.
    static constexpr iroha::u32 kPoses = 24;
    [[nodiscard]] glm::mat4 pose(iroha::u32 index) const;
    [[nodiscard]] bool valid() const { return valid_; }
    /// Triangles of all instances.
    [[nodiscard]] iroha::usize triangles() const { return triangles_; }

private:
    glm::vec3 origin_;
    iroha::usize triangles_ = 0;
    bool valid_ = false;
};

/// A wall of `size` (x along it, z its thickness), standing on y = 0, with the relief of its bricks and
/// a broken top. Without cracks: every edge belongs to two triangles.
[[nodiscard]] iroha::MeshData ruinedWall(const glm::vec3& size, iroha::f32 step, iroha::f32 seed);

/// Check buildMeshClusters and meshes with clusters of their own, outdated ones and none, and some that are
/// destroyed while they are split. Returns the number of failed checks.
[[nodiscard]] iroha::u32 testMeshClusters(iroha::GpuScene& gpu);

} // namespace sandbox
