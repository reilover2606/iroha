// Preparing meshes to be worn: a coarser copy to simulate, and a skin from the body.

#include "iroha/scene/garment.hpp"

#include "physics/cloth_body.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <queue>
#include <tuple>
#include <utility>

namespace iroha {

bool copySkin(MeshData& garment, const MeshData& body) {
    if (body.skin.size() != body.vertices.size() || body.skin.empty()) return false;
    std::vector<glm::vec3> at;
    for (const Vertex& v : body.vertices) at.push_back(v.position);
    // Its own points, one per vertex: the skin of seams is the same on both sides.
    ClothBodyData surface;
    if (!surface.build(at, body.indices)) return false;
    surface.prepare();
    std::vector<u32> vertexOf(at.size());
    for (u32 v = 0; v < at.size(); ++v) vertexOf[surface.pointOf(v)] = v;
    garment.skin.clear();
    u32 hint = ~0u;
    for (const Vertex& v : garment.vertices) {
        ClothBodyData::Hit hit;
        SkinVertex out;
        if (surface.closest(0, v.position, 1e6f, hint, hit)) {
            hint = hit.triangle;
            std::map<u16, f32> sum;
            const std::array<u32, 3> corner = surface.corners(hit.triangle);
            for (int c = 0; c < 3; ++c) {
                const SkinVertex& s = body.skin[vertexOf[corner[static_cast<usize>(c)]]];
                for (int k = 0; k < 4; ++k) {
                    if (s.weights[k] > 0.f) sum[s.joints[k]] += s.weights[k] * hit.part[c];
                }
            }
            std::vector<std::pair<f32, u16>> order;
            for (const auto& [joint, weight] : sum) order.emplace_back(-weight, joint);
            std::ranges::sort(order);
            f32 all = 0.f;
            for (usize k = 0; k < std::min<usize>(order.size(), 4); ++k) all -= order[k].first;
            for (usize k = 0; k < std::min<usize>(order.size(), 4) && all > 0.f; ++k) {
                out.joints[static_cast<int>(k)] = order[k].second;
                out.weights[static_cast<int>(k)] = -order[k].first / all;
            }
        }
        garment.skin.push_back(out);
    }
    return true;
}

ClothPattern coarserCloth(const MeshData& mesh, u32 count, std::span<const f32> loose) {
    // Vertices at one place are one: seams of the texture stay closed.
    std::map<std::tuple<f32, f32, f32>, u32> places;
    std::vector<u32> pointOf, vertexOf;
    std::vector<bool> sewn;
    for (u32 v = 0; v < mesh.vertices.size(); ++v) {
        const glm::vec3 p = mesh.vertices[v].position + 0.f;
        const auto [it, fresh] = places.try_emplace({p.x, p.y, p.z}, static_cast<u32>(vertexOf.size()));
        if (fresh) {
            vertexOf.push_back(v);
            sewn.push_back(false);
        }
        pointOf.push_back(it->second);
        if (v < loose.size() && loose[v] <= 0.f) sewn[it->second] = true;
    }
    const auto at = [&](u32 p) { return mesh.vertices[vertexOf[p]].position; };
    std::vector<std::array<u32, 3>> faces;
    std::vector<std::vector<u32>> around(vertexOf.size()); // faces of each point
    for (usize i = 0; i + 2 < mesh.indices.size(); i += 3) {
        const std::array<u32, 3> f{pointOf[mesh.indices[i]], pointOf[mesh.indices[i + 1]], pointOf[mesh.indices[i + 2]]};
        if (f[0] == f[1] || f[1] == f[2] || f[0] == f[2]) continue;
        for (const u32 p : f) around[p].push_back(static_cast<u32>(faces.size()));
        faces.push_back(f);
    }
    std::vector<bool> gone(faces.size(), false), used(vertexOf.size(), false);
    u32 left = 0;
    for (usize p = 0; p < around.size(); ++p) {
        used[p] = !around[p].empty();
        left += used[p] ? 1u : 0u;
    }
    const auto has = [&](u32 f, u32 p) { return faces[f][0] == p || faces[f][1] == p || faces[f][2] == p; };
    const auto shared = [&](u32 a, u32 b) {
        return std::ranges::count_if(around[a], [&](u32 f) { return !gone[f] && has(f, b); });
    };
    const auto neighbors = [&](u32 a) {
        std::vector<u32> out;
        for (const u32 f : around[a]) {
            if (gone[f]) continue;
            for (const u32 p : faces[f]) {
                if (p != a && std::ranges::find(out, p) == out.end()) out.push_back(p);
            }
        }
        return out;
    };
    const auto border = [&](u32 a) { return std::ranges::any_of(neighbors(a), [&](u32 b) { return shared(a, b) == 1; }); };
    // The shortest edge goes first, whatever that does to the shape: cloth needs even triangles, not few.
    struct Edge {
        f32 length;
        u32 from, to; ///< `from` moves onto `to`
        bool operator<(const Edge& o) const { return std::tie(length, from, to) > std::tie(o.length, o.from, o.to); }
    };
    std::priority_queue<Edge> edges;
    const auto push = [&](u32 a, u32 b) { edges.push({glm::distance(at(a), at(b)), a, b}); };
    for (u32 a = 0; a < around.size(); ++a) {
        for (const u32 b : neighbors(a)) push(a, b);
    }
    // Slivers go in any case: threads next to nothing long shake, and stretch to many times that.
    f32 sum = 0.f;
    usize measured = 0;
    for (const auto& f : faces) {
        for (usize k = 0; k < 3; ++k) {
            sum += glm::distance(at(f[k]), at(f[(k + 1) % 3]));
            ++measured;
        }
    }
    const f32 sliver = measured > 0 ? 0.25f * sum / static_cast<f32>(measured) : 0.f;
    while (left > 4 && !edges.empty()) {
        const Edge e = edges.top();
        if (left <= count && e.length >= sliver) break;
        edges.pop();
        const u32 a = e.from, b = e.to;
        if (!used[a] || !used[b]) continue;
        const auto both = shared(a, b);
        if (both == 0) continue;
        if (sewn[a] && !sewn[b]) continue;       // what is sewn on stays so
        if (border(a) && both != 1) continue;    // along its edge only
        std::vector<u32> na = neighbors(a), nb = neighbors(b), common;
        std::ranges::sort(na);
        std::ranges::sort(nb);
        std::ranges::set_intersection(na, nb, std::back_inserter(common));
        if (common.size() != static_cast<usize>(both)) continue; // it would fold onto itself
        bool turns = false;
        for (const u32 f : around[a]) {
            if (gone[f] || has(f, b)) continue;
            std::array<glm::vec3, 3> was, is;
            for (usize k = 0; k < 3; ++k) {
                was[k] = at(faces[f][k]);
                is[k] = faces[f][k] == a ? at(b) : was[k];
            }
            const glm::vec3 n = glm::cross(was[1] - was[0], was[2] - was[0]), m = glm::cross(is[1] - is[0], is[2] - is[0]);
            turns = turns || glm::dot(n, m) <= 0.2f * glm::length(n) * glm::length(m);
        }
        if (turns) continue;
        for (const u32 f : around[a]) {
            if (gone[f]) continue;
            if (has(f, b)) {
                gone[f] = true;
                continue;
            }
            for (u32& p : faces[f]) p = p == a ? b : p;
            around[b].push_back(f);
        }
        std::erase_if(around[b], [&](u32 f) { return gone[f]; });
        around[a].clear();
        used[a] = false;
        --left;
        for (const u32 n : neighbors(b)) {
            push(b, n);
            push(n, b);
        }
    }
    ClothPattern out;
    std::vector<u32> place(vertexOf.size(), ~0u);
    for (usize f = 0; f < faces.size(); ++f) {
        if (gone[f]) continue;
        for (const u32 p : faces[f]) {
            if (place[p] == ~0u) {
                place[p] = static_cast<u32>(out.vertices.size());
                out.vertices.push_back(vertexOf[p]);
            }
            out.indices.push_back(place[p]);
        }
    }
    return out;
}

} // namespace iroha
