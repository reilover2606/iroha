#pragma once

/// @file mesh_clusters.hpp
/// @brief Meshes split into clusters of neighboring triangles, so that the parts of a mesh that
/// a view does not see are not drawn (SceneView::clusterCulling).
///
/// Nothing has to be done for it: loadGltf splits large static meshes, and for other meshes
/// GpuScene::createMesh does it on a thread of its own, drawing them as a whole until then. It takes
/// about half a second for a million triangles in a release build. An application that makes meshes on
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
    u32 pad[2] = {};
};
static_assert(sizeof(MeshCluster) == 48);

/// @brief A mesh split into clusters.
struct MeshClusters {
    std::vector<u32> indices;          ///< the mesh's triangles, cluster by cluster
    std::vector<MeshCluster> clusters; ///< empty: the mesh is drawn as a whole
    u64 source = 0;                    ///< which vertices and indices they were made from

    [[nodiscard]] bool empty() const { return clusters.empty(); }
    /// Whether they were made from this very mesh. createMesh makes new ones if not.
    [[nodiscard]] bool matches(std::span<const Vertex> vertices, std::span<const u32> indices) const;
};

/// Meshes below this are drawn as a whole: about four clusters.
inline constexpr usize kMinClusteredTriangles = 512;

/// @brief Split a mesh. Empty if it is too small to gain from it. Only positions and indices count.
/// From any thread.
[[nodiscard]] MeshClusters buildMeshClusters(std::span<const Vertex> vertices, std::span<const u32> indices);
[[nodiscard]] MeshClusters buildMeshClusters(std::span<const glm::vec3> positions, std::span<const u32> indices);

} // namespace iroha
