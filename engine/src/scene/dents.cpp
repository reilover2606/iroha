#include "dents.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <unordered_map>
#include <utility>

namespace iroha {

namespace {

constexpr usize kMostVertices = 60000;

f32 hash(i32 x, i32 y, i32 z) {
    u32 h = static_cast<u32>(x) * 73856093u ^ static_cast<u32>(y) * 19349663u ^ static_cast<u32>(z) * 83492791u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return static_cast<f32>((h ^ (h >> 16)) & 0xFFFFu) / 65535.f;
}

/// Smooth, 0 to 1: the same for vertices at the same place.
f32 noise(const glm::vec3& p) {
    const glm::vec3 cell = glm::floor(p), f = p - cell, u = f * f * (3.f - 2.f * f);
    const i32 x = static_cast<i32>(cell.x), y = static_cast<i32>(cell.y), z = static_cast<i32>(cell.z);
    f32 plane[2];
    for (int k = 0; k < 2; ++k) {
        const f32 a = glm::mix(hash(x, y, z + k), hash(x + 1, y, z + k), u.x), b = glm::mix(hash(x, y + 1, z + k), hash(x + 1, y + 1, z + k), u.x);
        plane[k] = glm::mix(a, b, u.y);
    }
    return glm::mix(plane[0], plane[1], u.z);
}

Vertex middle(const Vertex& a, const Vertex& b) {
    Vertex m;
    m.position = 0.5f * (a.position + b.position);
    const glm::vec3 n = a.normal + b.normal;
    m.normal = glm::dot(n, n) > 1e-8f ? glm::normalize(n) : a.normal;
    const glm::vec3 t = glm::vec3(a.tangent) + glm::vec3(b.tangent);
    m.tangent = glm::vec4(glm::dot(t, t) > 1e-8f ? glm::normalize(t) : glm::vec3(a.tangent), a.tangent.w);
    m.uv = 0.5f * (a.uv + b.uv);
    return m;
}

std::vector<glm::vec3> facing(const DentMesh& m, const std::vector<Vertex>& at) {
    std::vector<glm::vec3> out(m.flat.size(), glm::vec3(0.f));
    for (usize k = 0; k + 2 < m.indices.size(); k += 3) {
        const u32 a = m.indices[k], b = m.indices[k + 1], c = m.indices[k + 2];
        const glm::vec3 n = glm::cross(at[b].position - at[a].position, at[c].position - at[a].position);
        for (const u32 v : {a, b, c}) out[m.group[v]] += n;
    }
    return out;
}

glm::vec3 unit(const glm::vec3& v) {
    const f32 l = glm::length(v);
    return l > 1e-12f ? v / l : glm::vec3(0.f);
}

} // namespace

DentMesh makeDentMesh(const MeshData& mesh, const glm::mat4& toMeters, f32 detail) {
    DentMesh out;
    out.rest = mesh.vertices;
    out.indices = mesh.indices;
    const glm::mat3 size(toMeters);
    const f32 most = std::max(detail, 0.01f);
    for (int pass = 0; pass < 8; ++pass) {
        std::unordered_map<u64, u32> halves;
        std::vector<u32> next;
        next.reserve(out.indices.size());
        const auto half = [&](u32 a, u32 b) {
            const u64 key = static_cast<u64>(std::min(a, b)) << 32 | std::max(a, b);
            const auto [it, fresh] = halves.try_emplace(key, static_cast<u32>(out.rest.size()));
            if (fresh) out.rest.push_back(middle(out.rest[std::min(a, b)], out.rest[std::max(a, b)]));
            return it->second;
        };
        const auto isLong = [&](u32 a, u32 b) { return glm::length(size * (out.rest[a].position - out.rest[b].position)) > most; };
        for (usize k = 0; k + 2 < out.indices.size(); k += 3) {
            std::array<u32, 3> t{out.indices[k], out.indices[k + 1], out.indices[k + 2]};
            // Whether an edge is halved depends on nothing but the edge, so its two triangles agree and no gap opens.
            std::array<bool, 3> cut{isLong(t[0], t[1]), isLong(t[1], t[2]), isLong(t[2], t[0])};
            const int count = static_cast<int>(cut[0]) + static_cast<int>(cut[1]) + static_cast<int>(cut[2]);
            const auto add = [&](u32 a, u32 b, u32 c) { next.insert(next.end(), {a, b, c}); };
            if (count == 0 || out.rest.size() > kMostVertices) {
                if (count != 0) return makeDentMesh(mesh, toMeters, 1.5f * most); // too many: coarser
                add(t[0], t[1], t[2]);
                continue;
            }
            if (count == 3) {
                const u32 a = half(t[0], t[1]), b = half(t[1], t[2]), c = half(t[2], t[0]);
                add(t[0], a, c);
                add(a, t[1], b);
                add(c, b, t[2]);
                add(a, b, c);
                continue;
            }
            // Turn it until edge 0 is cut, and with two, edges 0 and 1.
            while (!(cut[0] && (count == 1 || cut[1]))) {
                std::rotate(t.begin(), t.begin() + 1, t.end());
                std::rotate(cut.begin(), cut.begin() + 1, cut.end());
            }
            const u32 a = half(t[0], t[1]);
            if (count == 1) {
                add(t[0], a, t[2]);
                add(a, t[1], t[2]);
            } else {
                const u32 b = half(t[1], t[2]);
                add(a, t[1], b);
                add(t[0], a, b);
                add(t[0], b, t[2]);
            }
        }
        const bool same = next.size() == out.indices.size();
        out.indices = std::move(next);
        if (same) break;
    }
    out.vertices = out.rest;

    std::map<std::array<i32, 6>, u32> places;
    for (const Vertex& v : out.rest) {
        std::array<i32, 6> key;
        for (int k = 0; k < 3; ++k) {
            key[static_cast<usize>(k)] = static_cast<i32>(std::lround(std::clamp(v.position[k], -1e5f, 1e5f) * 1e4f));
            key[static_cast<usize>(k) + 3] = static_cast<i32>(std::lround(v.normal[k] * 50.f));
        }
        out.group.push_back(places.try_emplace(key, static_cast<u32>(places.size())).first->second);
    }
    out.flat.resize(places.size());
    out.flat = facing(out, out.rest);
    return out;
}

bool dent(DentMesh& mesh, const glm::mat4& toMeters, const Dent& d) {
    if (!(d.depth > 1e-4f) || !(d.radius > 1e-4f)) return false;
    const glm::mat4 back = glm::inverse(toMeters);
    bool moved = false;
    for (usize k = 0; k < mesh.vertices.size(); ++k) {
        const glm::vec3 p(toMeters * glm::vec4(mesh.vertices[k].position, 1.f)), from = p - d.at;
        const f32 along = glm::dot(from, d.into);
        const glm::vec3 aside = from - d.into * along;
        const f32 r = glm::length(aside) / d.radius;
        if (r >= 1.f) continue;
        const glm::vec3 rest(toMeters * glm::vec4(mesh.rest[k].position, 1.f));
        const f32 w = (1.f - r * r) * (1.f - r * r);
        const f32 crumple = noise(rest * 9.f + 40.f) * 0.65f + noise(rest * 23.f + 40.f) * 0.35f;
        // What lies deeper is pushed less, until nothing moves.
        const f32 push = std::min(d.depth * w * (0.65f + 0.7f * crumple) - 0.55f * std::max(along, 0.f), 1.2f * d.depth);
        if (push <= 1e-4f) continue;
        glm::vec3 to = p + d.into * push;
        // And squeezed out to the sides.
        to += (glm::vec3(noise(rest * 11.f + 7.f), noise(rest * 11.f + 71.f), noise(rest * 11.f + 131.f)) - 0.5f) * (0.35f * push);
        glm::vec3 all = to - rest;
        if (const f32 way = glm::length(all); way > d.most) all *= d.most / way;
        mesh.vertices[k].position = glm::vec3(back * glm::vec4(rest + all, 1.f));
        moved = true;
    }
    if (!moved) return false;
    // Normals turn as the triangles did; where nothing moved they stay as they were modelled.
    const std::vector<glm::vec3> now = facing(mesh, mesh.vertices);
    mesh.positions.resize(mesh.vertices.size());
    mesh.normals.resize(mesh.vertices.size());
    mesh.tangents.resize(mesh.vertices.size());
    for (usize k = 0; k < mesh.vertices.size(); ++k) {
        Vertex& v = mesh.vertices[k];
        const Vertex& was = mesh.rest[k];
        const glm::vec3 change = unit(now[mesh.group[k]]) - unit(mesh.flat[mesh.group[k]]);
        const glm::vec3 n = was.normal + change;
        v.normal = glm::dot(n, n) > 1e-4f ? glm::normalize(n) : unit(now[mesh.group[k]]);
        glm::vec3 t = glm::vec3(was.tangent) - v.normal * glm::dot(glm::vec3(was.tangent), v.normal);
        if (glm::dot(t, t) > 1e-6f) v.tangent = glm::vec4(glm::normalize(t), was.tangent.w);
        mesh.positions[k] = v.position;
        mesh.normals[k] = v.normal;
        mesh.tangents[k] = v.tangent;
    }
    return true;
}

} // namespace iroha
