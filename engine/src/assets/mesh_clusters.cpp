#include "iroha/assets/mesh_clusters.hpp"

#include "iroha/assets/model.hpp"

#include <meshoptimizer.h>

#include <glm/geometric.hpp>
#include <glm/common.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>

namespace iroha {
namespace {

// A cluster is one indirect draw command at most, so small ones cost more commands and large ones
// show more that nobody sees. The most vertices meshoptimizer takes is 256.
constexpr usize kMaxTriangles = 128;
constexpr usize kMinTriangles = 48;
constexpr usize kMaxVertices = 255;
/// How much clusters whose triangles face the same way are preferred to round ones.
constexpr f32 kConeWeight = 0.25f;
/// Clusters that are simplified together: more of them leave fewer vertices locked at their border, fewer
/// of them let the detail follow the distance more closely.
constexpr usize kGroupClusters = 16;
/// How much the simplifier keeps triangles where normals change, for their size.
constexpr f32 kNormalWeight = 1.f;
/// The share of a group's vertices that must be shaded within the error.
constexpr f32 kShadingShare = 0.95f;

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

/// Triangles about to become or being clusters of a level.
struct Level {
    std::vector<u32> indices;
    std::vector<MeshCluster> clusters; ///< firstIndex in `indices` above
};

/// Split `indices` into clusters, appended to `out`.
void split(const Positions& points, std::span<const u32> indices, u32 group, Level& out) {
    const f32* positions = &points[0].x;
    std::vector<meshopt_Meshlet> meshlets(meshopt_buildMeshletsBound(indices.size(), kMaxVertices, kMinTriangles));
    std::vector<u32> meshletVertices(indices.size());
    std::vector<u8> meshletTriangles(indices.size() + meshlets.size() * 3);
    meshlets.resize(meshopt_buildMeshletsFlex(meshlets.data(), meshletVertices.data(), meshletTriangles.data(), indices.data(),
                                              indices.size(), positions, points.count, points.stride, kMaxVertices,
                                              kMinTriangles, kMaxTriangles, kConeWeight, 2.f));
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
        c.group = group;
        // The sphere again, from the vertices: meshoptimizer leaves out degenerate triangles, and
        // rounding must not leave a vertex outside.
        for (u32 i = 0; i < m.vertex_count; ++i) c.radius = std::max(c.radius, glm::distance(points[v[i]], c.center));
        c.radius = c.radius * 1.0001f + 1e-6f * (glm::length(c.center) + c.radius);
        for (u32 i = 0; i < c.indexCount; ++i) out.indices.push_back(v[t[i]]);
        out.clusters.push_back(c);
    }
}

/// Sort the clusters of a level by the groups that are simplified together: neighbors, about kGroupClusters each.
/// Returns where each group begins, and the end.
std::vector<u32> partition(const Positions& points, std::span<const u32> samePosition, Level& level) {
    const usize count = level.clusters.size();
    if (count <= kGroupClusters) return {0, static_cast<u32>(count)};
    std::vector<u32> indices(level.indices.size()), counts(count), part(count);
    for (usize i = 0; i < indices.size(); ++i) indices[i] = samePosition[level.indices[i]];
    for (usize i = 0; i < count; ++i) counts[i] = level.clusters[i].indexCount;
    const usize parts = meshopt_partitionClusters(part.data(), indices.data(), indices.size(), counts.data(), count, &points[0].x,
                                                  points.count, points.stride, kGroupClusters);
    // Groups near each other follow one another, so that tasks of 64 clusters are of one place.
    std::vector<glm::vec3> places(parts, glm::vec3(0.f));
    for (usize i = 0; i < count; ++i) places[part[i]] = level.clusters[i].center;
    std::vector<u32> order(parts);
    meshopt_spatialSortRemap(order.data(), &places[0].x, parts, sizeof(glm::vec3));
    std::vector<u32> starts(parts + 1, 0);
    for (u32& p : part) ++starts[(p = order[p]) + 1];
    for (usize p = 0; p < parts; ++p) starts[p + 1] += starts[p];
    std::vector<u32> next(starts.begin(), starts.end() - 1);
    std::vector<MeshCluster> sorted(count);
    for (usize i = 0; i < count; ++i) sorted[next[part[i]]++] = level.clusters[i];
    level.clusters = std::move(sorted);
    return starts;
}

/// A sphere around those of the clusters' groups: with that, and an error that only grows, a coarser group is
/// never drawn where a finer one that it came from would not do.
MeshClusterGroup around(std::span<const MeshCluster> clusters, std::span<const MeshClusterGroup> groups) {
    std::vector<glm::vec4> spheres;
    MeshClusterGroup g;
    for (const MeshCluster& c : clusters) {
        const MeshClusterGroup& from = groups[c.group];
        spheres.push_back(c.group == 0 ? glm::vec4(c.center, c.radius) : glm::vec4(from.center, from.radius));
        g.error = std::max(g.error, from.error);
        g.shadingError = std::max(g.shadingError, from.shadingError);
    }
    const meshopt_Bounds b = meshopt_computeSphereBounds(&spheres[0].x, spheres.size(), sizeof(glm::vec4), &spheres[0].w, sizeof(glm::vec4));
    g.center = {b.center[0], b.center[1], b.center[2]};
    for (const glm::vec4& s : spheres) g.radius = std::max(g.radius, glm::distance(glm::vec3(s), g.center) + s.w);
    g.radius = g.radius * 1.0001f + 1e-6f * (glm::length(g.center) + g.radius);
    return g;
}

/// What the simplifier weighs besides positions, in units that make their errors lengths too: UVs times the length
/// that a unit of them spans (how far the texture slides), normals (weighted by the size of triangles, below).
constexpr usize kAttributes = 5;
std::vector<f32> attributesOf(std::span<const Vertex> vertices, std::span<const u32> indices) {
    f64 area = 0, uvArea = 0;
    for (usize i = 0; i < indices.size(); i += 3) {
        const Vertex &a = vertices[indices[i]], &b = vertices[indices[i + 1]], &c = vertices[indices[i + 2]];
        area += glm::length(glm::cross(b.position - a.position, c.position - a.position));
        const glm::vec2 u = b.uv - a.uv, v = c.uv - a.uv;
        uvArea += std::abs(u.x * v.y - u.y * v.x);
    }
    const f32 span = uvArea > 0 ? static_cast<f32>(std::sqrt(area / uvArea)) : 0.f;
    std::vector<f32> out;
    out.reserve(vertices.size() * kAttributes);
    for (const Vertex& v : vertices) out.insert(out.end(), {v.normal.x, v.normal.y, v.normal.z, v.uv.x * span, v.uv.y * span});
    return out;
}

/// The point of a triangle nearest to `p`, as weights of its corners. (Ericson, Real-Time Collision Detection.)
glm::vec3 nearestOn(const glm::vec3& p, const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    const glm::vec3 ab = b - a, ac = c - a, ap = p - a;
    const f32 d1 = glm::dot(ab, ap), d2 = glm::dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) return {1.f, 0.f, 0.f};
    const glm::vec3 bp = p - b;
    const f32 d3 = glm::dot(ab, bp), d4 = glm::dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) return {0.f, 1.f, 0.f};
    const f32 vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) return {1.f - d1 / (d1 - d3), d1 / (d1 - d3), 0.f};
    const glm::vec3 cp = p - c;
    const f32 d5 = glm::dot(ab, cp), d6 = glm::dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) return {0.f, 0.f, 1.f};
    const f32 vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) return {1.f - d2 / (d2 - d6), 0.f, d2 / (d2 - d6)};
    const f32 va = d3 * d6 - d5 * d4;
    if (va <= 0.f && d4 - d3 >= 0.f && d5 - d6 >= 0.f) {
        const f32 t = (d4 - d3) / (d4 - d3 + d5 - d6);
        return {0.f, 1.f - t, t};
    }
    const f32 sum = va + vb + vc;
    if (!(sum > 0.f)) return {1.f, 0.f, 0.f}; // no area
    return {va / sum, vb / sum, vc / sum};
}

/// Measures how far a simplified surface is from the vertices that it was made of: the simplifier's own error is
/// an average, and knows nothing of what is seen. Finds the nearest triangles by a grid.
class Deviation {
public:
    struct Result {
        f32 shape = 0.f;
        f32 shading = 0.f;
    };

    Deviation(std::span<const Vertex> vertices, std::span<const f32> attributes) : vertices_(vertices), attributes_(attributes) {}

    Result measure(std::span<const u32> from, std::span<const u32> to) {
        glm::vec3 lo(std::numeric_limits<f32>::max()), hi(-lo);
        for (const u32 v : from) {
            lo = glm::min(lo, vertices_[v].position);
            hi = glm::max(hi, vertices_[v].position);
        }
        const glm::vec3 extent = hi - lo;
        low_ = lo;
        cell_ = std::max(std::max({extent.x, extent.y, extent.z}) / static_cast<f32>(kCells), 1e-20f);
        size_ = glm::ivec3(glm::min(extent / cell_, glm::vec3(kCells - 1))) + 1;
        // Triangles by the cells that their boxes touch: counted, then filled in.
        starts_.assign(usize(size_.x) * usize(size_.y) * usize(size_.z) + 1, 0);
        const auto each = [&](auto&& f) {
            for (u32 t = 0; t + 2 < to.size(); t += 3) {
                const glm::vec3 &a = at(to[t]), &b = at(to[t + 1]), &c = at(to[t + 2]);
                const glm::ivec3 first = cellOf(glm::min(glm::min(a, b), c)), last = cellOf(glm::max(glm::max(a, b), c));
                for (int z = first.z; z <= last.z; ++z)
                    for (int y = first.y; y <= last.y; ++y)
                        for (int x = first.x; x <= last.x; ++x) f(index(x, y, z), t);
            }
        };
        each([&](usize cell, u32) { ++starts_[cell + 1]; });
        for (usize i = 1; i < starts_.size(); ++i) starts_[i] += starts_[i - 1];
        triangles_.resize(starts_.back());
        next_.assign(starts_.begin(), starts_.end() - 1);
        each([&](usize cell, u32 t) { triangles_[next_[cell]++] = t; });

        corners_.assign(from.begin(), from.end());
        std::sort(corners_.begin(), corners_.end());
        corners_.erase(std::unique(corners_.begin(), corners_.end()), corners_.end());
        Result r;
        shading_.clear();
        for (const u32 v : corners_) {
            const Result one = nearest(v, to);
            r.shape = std::max(r.shape, one.shape);
            shading_.push_back(one.shading);
        }
        // Not the worst one, which would keep two thousand triangles for a speck.
        const auto most = shading_.begin() + static_cast<std::ptrdiff_t>(static_cast<f32>(shading_.size() - 1) * kShadingShare);
        std::nth_element(shading_.begin(), most, shading_.end());
        r.shading = std::max(r.shape, *most);
        return r;
    }

private:
    static constexpr int kCells = 24;

    const glm::vec3& at(u32 v) const { return vertices_[v].position; }
    glm::ivec3 cellOf(const glm::vec3& p) const { return glm::clamp(glm::ivec3((p - low_) / cell_), glm::ivec3(0), size_ - 1); }
    usize index(int x, int y, int z) const { return (usize(z) * usize(size_.y) + usize(y)) * usize(size_.x) + usize(x); }

    Result nearest(u32 v, std::span<const u32> to) const {
        const glm::vec3 p = at(v);
        const glm::ivec3 center = cellOf(p);
        f32 best = std::numeric_limits<f32>::max(), shading = best;
        const auto visit = [&](u32 t) {
            const u32 a = to[t], b = to[t + 1], c = to[t + 2];
            const glm::vec3 w = nearestOn(p, at(a), at(b), at(c));
            const f32 d = glm::distance(p, w.x * at(a) + w.y * at(b) + w.z * at(c));
            if (d > best * 1.001f + 1e-7f) return;
            // Triangles that meet here are all as near: the one that shades it best counts.
            const auto attribute = [&](usize k) {
                return w.x * attributes_[a * kAttributes + k] + w.y * attributes_[b * kAttributes + k] + w.z * attributes_[c * kAttributes + k];
            };
            const f32* own = &attributes_[v * kAttributes];
            const glm::vec3 n(attribute(0), attribute(1), attribute(2));
            const f32 length = glm::length(n), turned = length > 0.f ? glm::distance(n / length, glm::vec3(own[0], own[1], own[2])) : 0.f;
            const f32 size = std::sqrt(glm::length(glm::cross(at(b) - at(a), at(c) - at(a))));
            const f32 slide = glm::distance(glm::vec2(attribute(3), attribute(4)), glm::vec2(own[3], own[4]));
            const f32 s = std::max({d, slide, turned * size});
            shading = d < best * 0.999f - 1e-7f ? s : std::min(shading, s);
            best = std::min(best, d);
        };
        for (int r = 0; r <= kCells; ++r) {
            const glm::ivec3 first = glm::max(center - r, glm::ivec3(0)), last = glm::min(center + r, size_ - 1);
            for (int z = first.z; z <= last.z; ++z) {
                for (int y = first.y; y <= last.y; ++y) {
                    for (int x = first.x; x <= last.x; ++x) {
                        const glm::ivec3 off = glm::abs(glm::ivec3(x, y, z) - center);
                        if (std::max({off.x, off.y, off.z}) != r) continue; // seen before
                        const usize cell = index(x, y, z);
                        for (u32 i = starts_[cell]; i < starts_[cell + 1]; ++i) visit(triangles_[i]);
                    }
                }
            }
            if (best <= static_cast<f32>(r) * cell_) break; // everything nearer was seen
        }
        return {best, shading};
    }

    std::span<const Vertex> vertices_;
    std::span<const f32> attributes_;
    glm::vec3 low_{0.f};
    f32 cell_ = 1.f;
    glm::ivec3 size_{1};
    std::vector<u32> starts_, next_, triangles_, corners_;
    std::vector<f32> shading_;
};

MeshClusters build(std::span<const Vertex> vertices, std::span<const u32> indices, bool detailLevels) {
    MeshClusters out;
    const Positions points = positionsOf(vertices);
    if (indices.size() / 3 < kMinClusteredTriangles || indices.size() % 3 != 0) return out;
    if (std::any_of(indices.begin(), indices.end(), [&](u32 i) { return i >= points.count; })) return out;

    constexpr f32 kNever = std::numeric_limits<f32>::max();
    out.groups = {{}, {.error = kNever, .shadingError = kNever}};
    Level level;
    split(points, indices, 0, level);
    if (level.clusters.size() < 4 || level.indices.size() != indices.size()) return {};

    std::vector<u32> samePosition;
    std::vector<f32> attributes;
    std::vector<u8> locks;
    if (detailLevels) {
        samePosition.resize(points.count);
        meshopt_generatePositionRemap(samePosition.data(), &points[0].x, points.count, points.stride);
        attributes = attributesOf(vertices, indices);
    }
    Deviation deviation(vertices, attributes);
    while (true) {
        Level next;
        std::vector<u32> starts{0, static_cast<u32>(level.clusters.size())};
        if (detailLevels && level.clusters.size() > 1 && out.levels.size() + 1 < kMaxClusterLevels) {
            starts = partition(points, samePosition, level);
            // Vertices that two groups share stay, so that groups of different levels fit together. Vertices at
            // one position count as one. The last group to touch it, + 1; locked once there are two.
            constexpr u32 kShared = ~0u;
            std::vector<u32> owner(points.count, 0);
            const auto forEach = [&](u32 group, auto&& f) {
                for (u32 c = starts[group]; c < starts[group + 1]; ++c) {
                    const MeshCluster& cluster = level.clusters[c];
                    for (u32 i = 0; i < cluster.indexCount; ++i) f(level.indices[cluster.firstIndex + i]);
                }
            };
            for (u32 g = 0; g + 1 < starts.size(); ++g) {
                forEach(g, [&](u32 v) {
                    u32& o = owner[samePosition[v]];
                    if (o != g + 1) o = o == 0 ? g + 1 : kShared;
                });
            }
            locks.resize(points.count);
            for (usize v = 0; v < points.count; ++v) {
                locks[v] = owner[samePosition[v]] == kShared ? meshopt_SimplifyVertex_Lock : 0;
                // Where a mirrored texture begins, the bitangent turns round.
                if (vertices[v].tangent.w * vertices[samePosition[v]].tangent.w < 0.f) locks[v] |= meshopt_SimplifyVertex_Protect;
            }
            std::vector<u32> triangles, simple;
            for (u32 g = 0; g + 1 < starts.size(); ++g) {
                triangles.clear();
                forEach(g, [&](u32 v) { triangles.push_back(v); });
                f64 edges = 0;
                for (usize i = 0; i < triangles.size(); i += 3) {
                    const glm::vec3 &a = points[triangles[i]], &b = points[triangles[i + 1]], &c = points[triangles[i + 2]];
                    edges += std::sqrt(glm::length(glm::cross(b - a, c - a)));
                }
                const f32 n = kNormalWeight * static_cast<f32>(edges / static_cast<f64>(triangles.size() / 3));
                const f32 weights[kAttributes] = {n, n, n, 1.f, 1.f};
                simple.resize(triangles.size());
                simple.resize(meshopt_simplifyWithAttributes(
                    simple.data(), triangles.data(), triangles.size(), &points[0].x, points.count, points.stride, attributes.data(),
                    kAttributes * sizeof(f32), weights, kAttributes, locks.data(), triangles.size() / 6 * 3, kNever,
                    meshopt_SimplifySparse | meshopt_SimplifyErrorAbsolute | meshopt_SimplifyPermissive |
                        meshopt_SimplifyLockBorder, // no gaps to the meshes beside it
                    nullptr));
                if (simple.empty() || simple.size() * 20 > triangles.size() * 17) continue; // stuck
                const std::span<MeshCluster> from = std::span(level.clusters).subspan(starts[g], starts[g + 1] - starts[g]);
                MeshClusterGroup group = around(from, out.groups);
                // Never 0, which only original triangles have.
                const Deviation::Result off = deviation.measure(triangles, simple);
                group.error = std::max(group.error + off.shape, 1e-7f * group.radius + std::numeric_limits<f32>::min());
                group.shadingError = std::max(group.shadingError + off.shading, group.error);
                for (MeshCluster& c : from) c.coarser = static_cast<u32>(out.groups.size());
                split(points, simple, static_cast<u32>(out.groups.size()), next);
                out.groups.push_back(group);
            }
        }
        MeshClusterLevel l{static_cast<u32>(out.clusters.size()), static_cast<u32>(level.clusters.size()), kNever, 0.f, kNever, 0.f};
        for (MeshCluster c : level.clusters) {
            const auto first = level.indices.begin() + c.firstIndex;
            c.firstIndex = static_cast<u32>(out.indices.size());
            out.indices.insert(out.indices.end(), first, first + c.indexCount);
            l.minError = std::min(l.minError, out.groups[c.group].error);
            l.maxError = std::max(l.maxError, out.groups[c.coarser].error);
            l.minShadingError = std::min(l.minShadingError, out.groups[c.group].shadingError);
            l.maxShadingError = std::max(l.maxShadingError, out.groups[c.coarser].shadingError);
            out.clusters.push_back(c);
        }
        out.levels.push_back(l);
        if (next.clusters.empty()) break;
        level = std::move(next);
    }
    out.source = fingerprint(points, indices);
    return out;
}

} // namespace

bool MeshClusters::matches(std::span<const Vertex> vertices, std::span<const u32> meshIndices) const {
    return !levels.empty() && source == fingerprint(positionsOf(vertices), meshIndices);
}

MeshClusters buildMeshClusters(std::span<const Vertex> vertices, std::span<const u32> indices, bool detailLevels) {
    return build(vertices, indices, detailLevels);
}

} // namespace iroha
