#include "iroha/assets/mesh_clusters.hpp"

#include "iroha/assets/model.hpp"

#include <meshoptimizer.h>

#include <glm/geometric.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>

namespace iroha {
namespace {

// A cluster is one indirect draw command at most, so small ones cost more commands and large ones
// show more that nobody sees. The most vertices meshoptimizer takes is 256.
constexpr usize kMaxTriangles = 128;
constexpr usize kMinTriangles = 48;
constexpr usize kMaxVertices = 255;
/// How much clusters whose triangles face the same way are preferred to round ones.
constexpr f32 kConeWeight = 0.25f;

u64 mix(u64 h, u64 v) {
    h ^= v;
    h *= 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 32);
}

/// The positions of a mesh, as they are stored.
struct Positions {
    const glm::vec3* first;
    usize stride;
    usize count;
    const glm::vec3& operator[](usize i) const {
        return *reinterpret_cast<const glm::vec3*>(reinterpret_cast<const std::byte*>(first) + i * stride);
    }
};

Positions positionsOf(std::span<const Vertex> vertices) {
    return {vertices.empty() ? nullptr : &vertices[0].position, sizeof(Vertex), vertices.size()};
}

u64 fingerprint(const Positions& positions, std::span<const u32> indices) {
    u64 h = mix(positions.count, indices.size());
    for (usize i = 0; i < positions.count; ++i) {
        const glm::vec3& p = positions[i];
        h = mix(h, (u64(std::bit_cast<u32>(p.x)) << 32) | std::bit_cast<u32>(p.y));
        h = mix(h, std::bit_cast<u32>(p.z));
    }
    const usize pairs = indices.size() / 2;
    for (usize i = 0; i < pairs; ++i) h = mix(h, (u64(indices[2 * i]) << 32) | indices[2 * i + 1]);
    return indices.size() % 2 ? mix(h, indices.back()) : h;
}

MeshClusters build(const Positions& points, std::span<const u32> indices) {
    MeshClusters out;
    if (indices.size() / 3 < kMinClusteredTriangles || indices.size() % 3 != 0) return out;
    if (std::any_of(indices.begin(), indices.end(), [&](u32 i) { return i >= points.count; })) return out;

    const f32* positions = &points[0].x;
    std::vector<meshopt_Meshlet> meshlets(meshopt_buildMeshletsBound(indices.size(), kMaxVertices, kMinTriangles));
    std::vector<u32> meshletVertices(indices.size());
    std::vector<u8> meshletTriangles(indices.size() + meshlets.size() * 3);
    meshlets.resize(meshopt_buildMeshletsFlex(meshlets.data(), meshletVertices.data(), meshletTriangles.data(), indices.data(),
                                              indices.size(), positions, points.count, points.stride, kMaxVertices,
                                              kMinTriangles, kMaxTriangles, kConeWeight, 2.f));

    out.clusters.reserve(meshlets.size());
    out.indices.reserve(indices.size());
    for (const meshopt_Meshlet& m : meshlets) {
        u32* const v = meshletVertices.data() + m.vertex_offset;
        u8* const t = meshletTriangles.data() + m.triangle_offset;
        meshopt_optimizeMeshlet(v, t, m.triangle_count, m.vertex_count);
        const meshopt_Bounds b = meshopt_computeMeshletBounds(v, t, m.triangle_count, positions, points.count, points.stride);
        MeshCluster c;
        c.center = {b.center[0], b.center[1], b.center[2]};
        c.coneAxis = {b.cone_axis[0], b.cone_axis[1], b.cone_axis[2]};
        c.coneCutoff = b.cone_cutoff;
        c.firstIndex = static_cast<u32>(out.indices.size());
        c.indexCount = m.triangle_count * 3;
        // The sphere again, from the vertices: meshoptimizer leaves out degenerate triangles, and
        // rounding must not leave a vertex outside.
        for (u32 i = 0; i < m.vertex_count; ++i) c.radius = std::max(c.radius, glm::distance(points[v[i]], c.center));
        c.radius = c.radius * 1.0001f + 1e-6f * (glm::length(c.center) + c.radius);
        for (u32 i = 0; i < c.indexCount; ++i) out.indices.push_back(v[t[i]]);
        out.clusters.push_back(c);
    }
    if (out.clusters.size() < 4 || out.indices.size() != indices.size()) return {};
    out.source = fingerprint(points, indices);
    return out;
}

} // namespace

bool MeshClusters::matches(std::span<const Vertex> vertices, std::span<const u32> meshIndices) const {
    return indices.size() == meshIndices.size() && source == fingerprint(positionsOf(vertices), meshIndices);
}

MeshClusters buildMeshClusters(std::span<const Vertex> vertices, std::span<const u32> indices) {
    return build(positionsOf(vertices), indices);
}

MeshClusters buildMeshClusters(std::span<const glm::vec3> positions, std::span<const u32> indices) {
    return build({positions.data(), sizeof(glm::vec3), positions.size()}, indices);
}

} // namespace iroha
