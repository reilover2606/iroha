#pragma once

/// @file mesh_clusters.hpp
/// @brief Meshes split into clusters of neighboring triangles, so that the parts of a mesh that
/// a view does not see are not drawn (SceneView::clusterCulling), and with detail levels, so that
/// parts far away take fewer triangles (SceneView::detailError, ShadowSettings::detailError).
///
/// Nothing has to be done for it: GpuScene splits large static meshes on threads of its own, and draws
/// them as a whole until then. It takes about 4 seconds for a million triangles in a release build. An application that makes meshes on
/// worker threads can split them there, to have the clusters from the first frame on:
///
/// @code
/// // On any thread:
/// iroha::MeshClusters clusters = iroha::buildMeshClusters(vertices, indices);
/// // On the main thread:
/// auto wall = gpuScene->createMesh(vertices, indices, "wall", {}, {}, &clusters);
/// @endcode

#include "iroha/core/types.hpp"

#include <glm/vec3.hpp>

#include <span>
#include <vector>

namespace iroha {

struct Vertex;

/// @brief A run of up to 128 neighboring triangles. As the GPU reads it (scene.slang).
struct MeshCluster {
    glm::vec3 center{0.f}; ///< bounding sphere, object space
    f32 radius = 0.f;
    /// The triangles all face away from a viewer at `eye` if
    /// dot(center - eye, coneAxis) >= coneCutoff * |center - eye| + radius.
    glm::vec3 coneAxis{0.f};
    f32 coneCutoff = 1.f;
    u32 firstIndex = 0;    ///< in MeshClusters::indices
    u32 indexCount = 0;
    /// In MeshClusters::groups. The cluster is drawn where the error of `group` is small enough to go
    /// unseen and that of `coarser` is not: every place of the mesh is then drawn once.
    u32 group = 0;         ///< the triangles that were simplified to make this one; 0 = original triangles
    u32 coarser = 1;       ///< the group that this one was simplified in; 1 = there is nothing coarser
};
static_assert(sizeof(MeshCluster) == 48);

/// @brief Neighboring clusters that were simplified together, and are replaced together. As the GPU reads it.
struct MeshClusterGroup {
    glm::vec3 center{0.f}; ///< a sphere around all finer groups that it was made from
    f32 radius = 0.f;
    f32 error = 0.f;       ///< how far the simplified surface is from the original, object space: for shadow maps
    /// Never less: counts the texture's slide and turned normals, too, as lengths. A normal off by 1 (a radian) counts
    /// like a surface off by the size of the triangle that shows it. For all other views.
    f32 shadingError = 0.f;
    f32 pad[2] = {};
};
static_assert(sizeof(MeshClusterGroup) == 32);

/// @brief A detail level: clusters that follow one another. Level 0 has the original triangles, each further one about half.
struct MeshClusterLevel {
    u32 firstCluster = 0;
    u32 clusterCount = 0;
    f32 minError = 0.f; ///< the least error of its clusters' `group`
    f32 maxError = 0.f; ///< the largest of their `coarser`
    f32 minShadingError = 0.f, maxShadingError = 0.f;
    f32 pad[2] = {};
};
static_assert(sizeof(MeshClusterLevel) == 32);

/// @brief A mesh split into clusters.
struct MeshClusters {
    std::vector<u32> indices;          ///< the triangles, cluster by cluster, all of the mesh's own vertices
    std::vector<MeshCluster> clusters; ///< empty: the mesh is drawn as a whole
    std::vector<MeshClusterGroup> groups;
    std::vector<MeshClusterLevel> levels; ///< at most kMaxClusterLevels
    u64 source = 0;                    ///< which vertices and indices they were made from

    [[nodiscard]] bool empty() const { return clusters.empty(); }
    /// Whether they were made from this very mesh. createMesh makes new ones if not.
    [[nodiscard]] bool matches(std::span<const Vertex> vertices, std::span<const u32> indices) const;
};

/// Meshes below this are drawn as a whole: about four clusters.
inline constexpr usize kMinClusteredTriangles = 512;

inline constexpr usize kMaxClusterLevels = 16;

/// @brief Split a mesh, and simplify it level by level unless `detailLevels` is false. Empty if it is too small to
/// gain from it. The error of the levels counts positions, normals and UVs. From any thread.
[[nodiscard]] MeshClusters buildMeshClusters(std::span<const Vertex> vertices, std::span<const u32> indices, bool detailLevels = true);

} // namespace iroha
