#include "ruins.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sandbox {

using namespace iroha;

namespace {

f32 hash(f32 a, f32 b, f32 c) {
    const f32 s = std::sin(a * 127.1f + b * 311.7f + c * 74.7f) * 43758.547f;
    return s - std::floor(s);
}

f32 smoothNoise(glm::vec2 p, f32 seed) {
    const glm::vec2 i = glm::floor(p), f = p - i, u = f * f * (3.f - 2.f * f);
    const f32 a = glm::mix(hash(i.x, i.y, seed), hash(i.x + 1.f, i.y, seed), u.x);
    const f32 b = glm::mix(hash(i.x, i.y + 1.f, seed), hash(i.x + 1.f, i.y + 1.f, seed), u.x);
    return glm::mix(a, b, u.y) * 2.f - 1.f;
}

f32 fractal(glm::vec2 p, f32 seed) { return smoothNoise(p, seed) * 0.6f + smoothNoise(p * 2.3f, seed + 7.f) * 0.3f + smoothNoise(p * 5.1f, seed + 13.f) * 0.1f; }

/// How far the bricks stand out at a point of the wall.
f32 relief(glm::vec2 p, f32 seed) {
    constexpr glm::vec2 kBrick{0.8f, 0.4f};
    const f32 row = std::floor(p.y / kBrick.y);
    const f32 x = p.x / kBrick.x + (std::fmod(std::abs(row), 2.f) < 0.5f ? 0.f : 0.5f);
    const f32 column = std::floor(x);
    const glm::vec2 in = glm::vec2(x - column, p.y / kBrick.y - row) * kBrick;
    const f32 edge = std::min(std::min(in.x, kBrick.x - in.x), std::min(in.y, kBrick.y - in.y));
    const f32 brick = 0.03f * hash(row, column, seed);
    return glm::smoothstep(0.f, 0.045f, edge) * (0.05f + brick) + 0.02f * fractal(p * 3.f, seed);
}

} // namespace

MeshData ruinedWall(const glm::vec3& size, f32 step, f32 seed) {
    const glm::uvec3 n = glm::max(glm::uvec3(glm::ceil(size / step)), glm::uvec3(2));
    MeshData mesh;
    mesh.name = "ruined wall";
    // Points of the box's surface, found again by their place in the grid: closed at the edges.
    std::map<std::tuple<u32, u32, u32>, u32> seams;
    auto vertex = [&](const glm::uvec3& g) {
        const bool inner = (g.x > 0 && g.x < n.x) + (g.y > 0 && g.y < n.y) + (g.z > 0 && g.z < n.z) > 1;
        const auto key = std::tuple(g.x, g.y, g.z);
        if (!inner)
            if (const auto it = seams.find(key); it != seams.end()) return it->second;
        const glm::vec3 t = glm::vec3(g) / glm::vec3(n);
        const f32 x = (t.x - 0.5f) * size.x;
        // The top is broken off, deeper in some places.
        const f32 broken = std::max(0.f, 0.5f + fractal({x * 0.35f, 3.f}, seed)) * 1.4f + 0.12f * fractal({x * 3.f, 9.f}, seed);
        const f32 height = std::max(size.y - broken, 0.3f * size.y);
        const f32 y = t.y * height;
        const f32 out = relief({x, y}, seed) + 0.05f * fractal({x * 0.8f, y * 0.8f}, seed + 3.f);
        Vertex v;
        v.position = {x + (t.x - 0.5f) * 0.1f * fractal({y * 4.f, t.z * 3.f}, seed), y, (t.z * 2.f - 1.f) * (0.5f * size.z + out)};
        v.uv = {x, y};
        v.tangent = {1.f, 0.f, 0.f, 1.f};
        const u32 index = static_cast<u32>(mesh.vertices.size());
        mesh.vertices.push_back(v);
        if (!inner) seams.emplace(key, index);
        return index;
    };
    // One face: `at` gives the grid point of (i, j), counter-clockwise seen from outside.
    auto face = [&](u32 a, u32 b, auto&& at) {
        std::vector<u32> points;
        points.reserve(usize(a + 1) * (b + 1));
        for (u32 j = 0; j <= b; ++j)
            for (u32 i = 0; i <= a; ++i) points.push_back(vertex(at(i, j)));
        for (u32 j = 0; j < b; ++j) {
            for (u32 i = 0; i < a; ++i) {
                const u32 p = points[usize(j) * (a + 1) + i], q = points[usize(j) * (a + 1) + i + 1];
                const u32 r = points[usize(j + 1) * (a + 1) + i], s = points[usize(j + 1) * (a + 1) + i + 1];
                for (const u32 k : {p, q, s, p, s, r}) mesh.indices.push_back(k);
            }
        }
    };
    face(n.x, n.y, [&](u32 i, u32 j) { return glm::uvec3(i, j, n.z); });
    face(n.x, n.y, [&](u32 i, u32 j) { return glm::uvec3(n.x - i, j, 0); });
    face(n.z, n.y, [&](u32 i, u32 j) { return glm::uvec3(n.x, j, n.z - i); });
    face(n.z, n.y, [&](u32 i, u32 j) { return glm::uvec3(0, j, i); });
    face(n.x, n.z, [&](u32 i, u32 j) { return glm::uvec3(i, n.y, n.z - j); });
    face(n.x, n.z, [&](u32 i, u32 j) { return glm::uvec3(i, 0, j); });

    for (Vertex& v : mesh.vertices) v.normal = glm::vec3(0.f);
    for (usize i = 0; i < mesh.indices.size(); i += 3) {
        Vertex &a = mesh.vertices[mesh.indices[i]], &b = mesh.vertices[mesh.indices[i + 1]], &c = mesh.vertices[mesh.indices[i + 2]];
        const glm::vec3 normal = glm::cross(b.position - a.position, c.position - a.position);
        a.normal += normal;
        b.normal += normal;
        c.normal += normal;
    }
    for (Vertex& v : mesh.vertices) {
        const f32 length = glm::length(v.normal);
        v.normal = length > 0.f ? v.normal / length : glm::vec3(0.f, 1.f, 0.f);
        mesh.bounds.expand(v.position);
    }
    return mesh;
}

Ruins::Ruins(Scene& scene, const glm::vec3& origin, f32 step) : origin_(origin) {
    GpuScene& gpu = scene.gpu();
    std::array<MeshHandle, 3> walls;
    for (usize i = 0; i < walls.size(); ++i) {
        const MeshData mesh = ruinedWall({i == 2 ? 2.f : 16.f, i == 2 ? 9.f : 7.f, i == 2 ? 2.f : 0.9f}, step, 1.f + static_cast<f32>(i) * 5.f);
        auto made = gpu.createMesh(mesh.vertices, mesh.indices, mesh.name);
        if (!made) {
            log::error("Ruins: {}", made.error().message);
            return;
        }
        walls[i] = *made;
        triangles_ += mesh.indices.size() / 3 * (i == 0 ? 3 : i == 1 ? 3 : 4);
    }
    auto material = [&](Material m) {
        m.metallicFactor = 0.f;
        m.roughnessFactor = 0.9f;
        return gpu.createMaterial(m).value_or(MaterialHandle{});
    };
    const MaterialHandle sand = material({.name = "sandstone", .baseColorFactor = {0.55f, 0.36f, 0.2f, 1.f}});
    // The other ways a mesh can be drawn, for the test: masked, double-sided, moving in the wind.
    const MaterialHandle masked = material({.name = "masked stone", .baseColorFactor = {0.5f, 0.4f, 0.3f, 1.f}, .alphaMode = AlphaMode::Mask});
    const MaterialHandle doubled = material({.name = "double-sided stone", .baseColorFactor = {0.6f, 0.42f, 0.3f, 1.f}, .doubleSided = true});
    const MaterialHandle swaying = material({.name = "swaying stone", .baseColorFactor = {0.4f, 0.4f, 0.3f, 1.f}, .windBend = 0.02f});

    const Entity ruins = scene.createEntity("ruins", kNullEntity, Transform{.position = origin});
    auto place = [&](MeshHandle mesh, MaterialHandle m, glm::vec3 at, f32 degrees, glm::vec3 scale = glm::vec3(1.f)) {
        const Entity e = scene.createEntity("ruined wall", ruins,
                                            Transform{.position = at, .rotation = glm::angleAxis(glm::radians(degrees), glm::vec3(0.f, 1.f, 0.f)), .scale = scale});
        scene.setMesh(e, mesh, m);
    };
    // A court with an opening, and a wall across it.
    place(walls[0], sand, {0.f, 0.f, -8.f}, 0.f);
    place(walls[1], sand, {-8.f, 0.f, 0.f}, 90.f);
    place(walls[1], masked, {8.f, 0.f, 0.f}, -90.f);
    place(walls[0], doubled, {-3.f, 0.f, 8.f}, 180.f, {0.6f, 1.f, 1.f});
    place(walls[0], sand, {2.f, 0.f, 2.f}, 30.f, {0.4f, 0.5f, 0.8f});
    place(walls[1], sand, {0.f, 0.f, -14.f}, 0.f, {-1.f, 0.8f, 1.f}); // mirrored
    place(walls[2], sand, {-8.f, 0.f, -8.f}, 0.f);
    place(walls[2], doubled, {8.f, 0.f, -8.f}, 90.f);
    place(walls[2], swaying, {-8.f, 0.f, 8.f}, 180.f);
    place(walls[2], sand, {5.f, 0.f, 5.f}, 45.f, {0.4f, 0.4f, 0.4f});

    const std::array<glm::vec3, 4> c{glm::vec3(-20.f, 0.f, 20.f), glm::vec3(20.f, 0.f, 20.f), glm::vec3(20.f, 0.f, -20.f), glm::vec3(-20.f, 0.f, -20.f)};
    std::vector<Vertex> ground;
    for (const glm::vec3& p : c) ground.push_back({.position = p, .normal = {0.f, 1.f, 0.f}, .uv = {p.x, p.z}});
    const std::array<u32, 6> quad{0, 1, 2, 0, 2, 3};
    if (const auto floor = gpu.createMesh(ground, quad, "ruins ground")) place(*floor, sand, glm::vec3(0.f), 0.f);
    valid_ = true;
}

glm::mat4 Ruins::pose(u32 index) const {
    const f32 t = static_cast<f32>(index);
    glm::vec3 eye, to;
    if (index < 8) { // along a wall, looking into a corner
        eye = {-6.f + t, 1.7f, -4.f};
        to = {-8.f + 1.5f * t, 2.5f, -8.f};
    } else if (index < 14) { // out through the opening and round it
        eye = {6.f, 1.7f, 4.f + 1.5f * (t - 8.f)};
        to = {-2.f, 2.f, 0.f};
    } else if (index < 18) { // cuts
        const f32 a = t * 2.4f;
        eye = {13.f * std::cos(a), 1.f + t * 0.3f, 13.f * std::sin(a)};
        to = {0.f, 2.f, 0.f};
    } else { // over the walls
        eye = {-12.f + 3.f * (t - 18.f), 11.f, 14.f};
        to = {0.f, 0.f, -2.f};
    }
    return glm::inverse(glm::lookAt(origin_ + eye, origin_ + to, glm::vec3(0.f, 1.f, 0.f)));
}

u32 testMeshClusters(GpuScene& gpu) {
    u32 failed = 0;
    const auto check = [&](bool ok, const char* what) {
        if (ok) return;
        ++failed;
        log::error("Cluster test: {}", what);
    };
    MeshData wall = ruinedWall({4.f, 3.f, 0.5f}, 0.08f, 4.f);
    const MeshClusters clusters = buildMeshClusters(wall.vertices, wall.indices);
    check(clusters.clusters.size() * 128 >= wall.indices.size() / 3 && clusters.levels[0].clusterCount * 32 <= wall.indices.size() / 3, "all triangles are in clusters");
    const auto sorted = [](const std::vector<u32>& indices) {
        std::vector<std::array<u32, 3>> t;
        for (usize i = 0; i + 2 < indices.size(); i += 3) {
            std::array<u32, 3> a{indices[i], indices[i + 1], indices[i + 2]};
            std::rotate(a.begin(), std::min_element(a.begin(), a.end()), a.end()); // the winding stays
            t.push_back(a);
        }
        std::sort(t.begin(), t.end());
        return t;
    };
    // What is drawn where errors up to `detail` go unseen.
    const auto drawn = [&](f32 detail) {
        std::vector<u32> out;
        for (const MeshCluster& c : clusters.clusters) {
            if (clusters.groups[c.group].error > detail || clusters.groups[c.coarser].error <= detail) continue;
            out.insert(out.end(), clusters.indices.begin() + c.firstIndex, clusters.indices.begin() + c.firstIndex + c.indexCount);
        }
        return out;
    };
    check(sorted(drawn(0.f)) == sorted(wall.indices), "the same triangles, the same way round");
    // Each edge has a triangle on either side, or as many as the mesh has there.
    const auto openEdges = [&](const std::vector<u32>& indices) {
        std::map<std::pair<u32, u32>, int> edges;
        for (usize i = 0; i < indices.size(); i += 3) {
            for (u32 k = 0; k < 3; ++k) {
                const u32 a = indices[i + k], b = indices[i + (k + 1) % 3];
                edges[std::minmax(a, b)] += a < b ? 1 : -1;
            }
        }
        return std::count_if(edges.begin(), edges.end(), [](const auto& e) { return e.second != 0; });
    };
    usize before = wall.indices.size();
    bool closed = openEdges(wall.indices) == 0, fewer = true;
    for (const f32 detail : {0.002f, 0.01f, 0.05f, 0.2f}) {
        const std::vector<u32> indices = drawn(detail);
        closed = closed && openEdges(indices) == 0;
        fewer = fewer && !indices.empty() && indices.size() <= before;
        before = indices.size();
    }
    check(closed, "levels fit together without gaps");
    check(fewer && before * 10 < wall.indices.size(), "farther away, fewer triangles");
    check(buildMeshClusters(wall.vertices, wall.indices, false).levels.size() == 1, "detail levels can be left out");
    bool inside = true, joined = true, facing = true;
    u32 next = 0, cones = 0;
    for (const MeshCluster& c : clusters.clusters) {
        joined = joined && c.firstIndex == next && c.indexCount > 0 && c.indexCount <= 3 * 128;
        next += c.indexCount;
        cones += c.coneCutoff < 1.f ? 1 : 0;
        // From where the cone says that it faces away, every triangle does.
        const glm::vec3 eye = c.center - c.coneAxis * (c.radius / std::max(1.f - c.coneCutoff, 1e-3f) + 1.f);
        for (u32 i = c.firstIndex; i < c.firstIndex + c.indexCount; i += 3) {
            const glm::vec3 a = wall.vertices[clusters.indices[i]].position, b = wall.vertices[clusters.indices[i + 1]].position,
                            d = wall.vertices[clusters.indices[i + 2]].position;
            for (const glm::vec3& p : {a, b, d}) inside = inside && glm::distance(p, c.center) <= c.radius;
            const glm::vec3 n = glm::cross(b - a, d - a);
            if (c.coneCutoff < 1.f) facing = facing && glm::dot(n, a - eye) >= -1e-4f * glm::length(n) * glm::length(a - eye);
        }
    }
    check(joined && next == clusters.indices.size(), "clusters follow one another");
    check(inside, "bounding spheres hold their triangles");
    check(cones > 0 && facing, "cones hold the normals");
    check(clusters.matches(wall.vertices, wall.indices), "clusters know their mesh");
    check(buildMeshClusters(std::span(wall.vertices).first(3), std::span(wall.indices).first(3)).empty(), "a triangle stays whole");

    const auto settled = [&] { return gpu.stats().clustersPending; };
    const u32 pending = settled(), split = gpu.stats().clusteredMeshes;
    const u64 indicesBefore = gpu.stats().indicesUsed;
    const auto own = gpu.createMesh(wall.vertices, wall.indices, "own clusters", {}, {}, &clusters);
    check(own && gpu.stats().clusteredMeshes == split + 1 && settled() == pending, "clusters made beforehand are used at once");
    check(gpu.stats().indicesUsed == indicesBefore + clusters.indices.size(), "a mesh's triangles are kept once");
    const MeshClusters none;
    const auto whole = gpu.createMesh(wall.vertices, wall.indices, "whole", {}, {}, &none);
    check(whole && settled() == pending, "empty clusters: whole");
    wall.vertices[10].position.y += 0.5f;
    check(!clusters.matches(wall.vertices, wall.indices), "a moved vertex is noticed");
    const auto outdated = gpu.createMesh(wall.vertices, wall.indices, "outdated clusters", {}, {}, &clusters);
    check(outdated && gpu.stats().clusteredMeshes == split + 1 && settled() == pending + 1, "outdated clusters are made anew");
    for (const auto& m : {own, whole, outdated})
        if (m) gpu.destroyMesh(*m); // the last while it is split
    check(gpu.stats().clusteredMeshes == split, "gone");
    return failed;
}

} // namespace sandbox
