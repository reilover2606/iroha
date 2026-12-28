#include "mannequin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>

using namespace iroha;

namespace sandbox {

namespace {

constexpr f32 kPi = glm::pi<f32>();
using M = Mannequin;

struct Bone {
    const char* name;
    i32 parent;
    glm::vec3 at; ///< in the model, arms a little away from the body
};
const std::array<Bone, M::JointCount> kBones{{
    {"hips", -1, {0.f, 0.95f, 0.f}},
    {"spine", M::Hips, {0.f, 1.08f, 0.f}},
    {"chest", M::Spine, {0.f, 1.25f, 0.f}},
    {"neck", M::Chest, {0.f, 1.47f, 0.01f}},
    {"head", M::Neck, {0.f, 1.56f, 0.f}},
    {"arm.L", M::Chest, {-0.18f, 1.41f, 0.01f}},
    {"forearm.L", M::ArmL, {-0.36f, 1.21f, 0.01f}},
    {"hand.L", M::ForearmL, {-0.52f, 1.03f, -0.01f}},
    {"arm.R", M::Chest, {0.18f, 1.41f, 0.01f}},
    {"forearm.R", M::ArmR, {0.36f, 1.21f, 0.01f}},
    {"hand.R", M::ForearmR, {0.52f, 1.03f, -0.01f}},
    {"thigh.L", M::Hips, {-0.095f, 0.91f, 0.f}},
    {"shin.L", M::ThighL, {-0.105f, 0.50f, -0.01f}},
    {"foot.L", M::ShinL, {-0.11f, 0.09f, 0.02f}},
    {"thigh.R", M::Hips, {0.095f, 0.91f, 0.f}},
    {"shin.R", M::ThighR, {0.105f, 0.50f, -0.01f}},
    {"foot.R", M::ShinR, {0.11f, 0.09f, 0.02f}},
}};

struct Part {
    u32 joint;
    glm::vec3 a, b;
    f32 ra, rb;
    glm::vec3 flat{1.f}; ///< squeezed along the axes
};
const std::array<Part, 22> kParts{{
    {M::Hips, {-0.06f, 0.95f, 0.01f}, {0.06f, 0.95f, 0.01f}, 0.125f, 0.125f, {1.f, 1.f, 1.15f}},
    {M::Spine, {-0.03f, 1.10f, 0.f}, {0.03f, 1.10f, 0.f}, 0.115f, 0.115f, {1.f, 1.f, 1.2f}},
    {M::Chest, {-0.07f, 1.30f, 0.01f}, {0.07f, 1.30f, 0.01f}, 0.125f, 0.125f, {1.f, 1.f, 1.15f}},
    {M::Chest, {-0.12f, 1.42f, 0.02f}, {0.12f, 1.42f, 0.02f}, 0.065f, 0.065f},
    {M::Neck, {0.f, 1.44f, 0.01f}, {0.f, 1.58f, 0.f}, 0.055f, 0.052f},
    {M::Head, {0.f, 1.61f, -0.005f}, {0.f, 1.67f, 0.f}, 0.08f, 0.09f},
    {M::ArmL, {-0.18f, 1.41f, 0.01f}, {-0.36f, 1.21f, 0.01f}, 0.058f, 0.042f},
    {M::ForearmL, {-0.36f, 1.21f, 0.01f}, {-0.52f, 1.03f, -0.01f}, 0.042f, 0.028f},
    {M::HandL, {-0.53f, 1.02f, -0.01f}, {-0.58f, 0.95f, -0.02f}, 0.034f, 0.022f},
    {M::ArmR, {0.18f, 1.41f, 0.01f}, {0.36f, 1.21f, 0.01f}, 0.058f, 0.042f},
    {M::ForearmR, {0.36f, 1.21f, 0.01f}, {0.52f, 1.03f, -0.01f}, 0.042f, 0.028f},
    {M::HandR, {0.53f, 1.02f, -0.01f}, {0.58f, 0.95f, -0.02f}, 0.034f, 0.022f},
    {M::ThighL, {-0.095f, 0.88f, 0.f}, {-0.105f, 0.50f, -0.01f}, 0.092f, 0.058f},
    {M::ShinL, {-0.105f, 0.50f, -0.01f}, {-0.108f, 0.36f, 0.015f}, 0.056f, 0.057f},
    {M::ShinL, {-0.108f, 0.36f, 0.015f}, {-0.11f, 0.09f, 0.02f}, 0.056f, 0.036f},
    {M::FootL, {-0.11f, 0.05f, 0.03f}, {-0.115f, 0.03f, -0.13f}, 0.042f, 0.032f},
    {M::ThighR, {0.095f, 0.88f, 0.f}, {0.105f, 0.50f, -0.01f}, 0.092f, 0.058f},
    {M::ShinR, {0.105f, 0.50f, -0.01f}, {0.108f, 0.36f, 0.015f}, 0.056f, 0.057f},
    {M::ShinR, {0.108f, 0.36f, 0.015f}, {0.11f, 0.09f, 0.02f}, 0.056f, 0.036f},
    {M::FootR, {0.11f, 0.05f, 0.03f}, {0.115f, 0.03f, -0.13f}, 0.042f, 0.032f},
    {M::Hips, {-0.06f, 0.90f, 0.06f}, {0.06f, 0.90f, 0.06f}, 0.09f, 0.09f},
    {M::Chest, {-0.07f, 1.32f, -0.06f}, {0.07f, 1.32f, -0.06f}, 0.075f, 0.075f},
}};

f32 toPart(const Part& c, const glm::vec3& p) {
    const glm::vec3 a = c.a * c.flat, q = p * c.flat, d = c.b * c.flat - a;
    const f32 t = std::clamp(glm::dot(q - a, d) / glm::dot(d, d), 0.f, 1.f);
    return (glm::length(q - a - d * t) - glm::mix(c.ra, c.rb, t)) / std::max({c.flat.x, c.flat.y, c.flat.z});
}

/// Distance to the skin, smoothly joined.
f32 toBody(const glm::vec3& p, f32 soft = 0.025f) {
    f32 sum = 0.f;
    for (const Part& c : kParts) sum += std::exp(-toPart(c, p) / soft);
    return -soft * std::log(std::max(sum, 1e-30f));
}

/// The surface where `field` is 0 (Gibson's surface nets), outward.
template <class Field>
MeshData surfaceOf(const Field& field, const glm::vec3& low, const glm::vec3& high, f32 cell) {
    const glm::ivec3 n = glm::ivec3((high - low) / cell) + 2;
    const auto index = [&](const glm::ivec3& k) { return static_cast<usize>((k.z * n.y + k.y) * n.x + k.x); };
    const auto place = [&](const glm::ivec3& k) { return low + glm::vec3(k) * cell; };
    std::vector<f32> value(static_cast<usize>(n.x * n.y * n.z));
    for (int z = 0; z < n.z; ++z)
        for (int y = 0; y < n.y; ++y)
            for (int x = 0; x < n.x; ++x) value[index({x, y, z})] = field(place({x, y, z}));
    MeshData out;
    std::vector<u32> vertex(value.size(), ~0u);
    for (int z = 0; z + 1 < n.z; ++z) {
        for (int y = 0; y + 1 < n.y; ++y) {
            for (int x = 0; x + 1 < n.x; ++x) {
                glm::vec3 sum(0.f);
                int crossings = 0;
                for (int a = 0; a < 8; ++a) {
                    for (int axis = 0; axis < 3; ++axis) {
                        if (a >> axis & 1) continue;
                        const int b = a | 1 << axis;
                        const glm::ivec3 ka = glm::ivec3(x, y, z) + glm::ivec3(a & 1, a >> 1 & 1, a >> 2 & 1), kb = glm::ivec3(x, y, z) + glm::ivec3(b & 1, b >> 1 & 1, b >> 2 & 1);
                        const f32 va = value[index(ka)], vb = value[index(kb)];
                        if ((va < 0.f) == (vb < 0.f)) continue;
                        sum += glm::mix(place(ka), place(kb), va / (va - vb));
                        ++crossings;
                    }
                }
                if (crossings == 0) continue;
                Vertex v;
                v.position = sum / static_cast<f32>(crossings);
                const f32 e = 0.5f * cell;
                const glm::vec3 g(field(v.position + glm::vec3(e, 0.f, 0.f)) - field(v.position - glm::vec3(e, 0.f, 0.f)),
                                  field(v.position + glm::vec3(0.f, e, 0.f)) - field(v.position - glm::vec3(0.f, e, 0.f)),
                                  field(v.position + glm::vec3(0.f, 0.f, e)) - field(v.position - glm::vec3(0.f, 0.f, e)));
                v.normal = glm::length(g) > 1e-12f ? glm::normalize(g) : glm::vec3(0.f, 1.f, 0.f);
                v.uv = {std::atan2(v.position.x, v.position.z) / kPi, -v.position.y};
                vertex[index({x, y, z})] = static_cast<u32>(out.vertices.size());
                out.vertices.push_back(v);
            }
        }
    }
    for (int z = 1; z + 1 < n.z; ++z) {
        for (int y = 1; y + 1 < n.y; ++y) {
            for (int x = 1; x + 1 < n.x; ++x) {
                const glm::ivec3 k(x, y, z);
                for (int axis = 0; axis < 3; ++axis) {
                    glm::ivec3 step(0), u(0), w(0);
                    step[axis] = 1;
                    u[(axis + 1) % 3] = 1;
                    w[(axis + 2) % 3] = 1;
                    const bool in = value[index(k)] < 0.f;
                    if (in == (value[index(k + step)] < 0.f)) continue;
                    std::array<u32, 4> q{vertex[index(k - u - w)], vertex[index(k - w)], vertex[index(k)], vertex[index(k - u)]};
                    if (!in) std::swap(q[1], q[3]);
                    for (const u32 i : {q[0], q[1], q[2], q[0], q[2], q[3]}) out.indices.push_back(i);
                }
            }
        }
    }
    return out;
}

/// Without the triangles that have a corner where `keep` says no, and the vertices that nothing uses.
template <class Keep>
void trim(MeshData& mesh, const Keep& keep) {
    std::vector<u32> place(mesh.vertices.size(), ~0u), indices;
    std::vector<Vertex> vertices;
    for (usize i = 0; i < mesh.indices.size(); i += 3) {
        if (!keep(mesh.vertices[mesh.indices[i]].position) || !keep(mesh.vertices[mesh.indices[i + 1]].position) || !keep(mesh.vertices[mesh.indices[i + 2]].position)) continue;
        for (usize k = 0; k < 3; ++k) {
            const u32 v = mesh.indices[i + k];
            if (place[v] == ~0u) {
                place[v] = static_cast<u32>(vertices.size());
                vertices.push_back(mesh.vertices[v]);
            }
            indices.push_back(place[v]);
        }
    }
    mesh.vertices = std::move(vertices);
    mesh.indices = std::move(indices);
}

void bound(MeshData& mesh) {
    mesh.bounds = {};
    for (const Vertex& v : mesh.vertices) mesh.bounds.expand(v.position);
    assets::generateTangents(mesh.vertices, mesh.indices);
}

glm::quat turn(f32 x, f32 y = 0.f, f32 z = 0.f) { return glm::angleAxis(y, glm::vec3(0.f, 1.f, 0.f)) * glm::angleAxis(x, glm::vec3(1.f, 0.f, 0.f)) * glm::angleAxis(z, glm::vec3(0.f, 0.f, 1.f)); }

} // namespace

Mannequin Mannequin::make(f32 cell) {
    Mannequin m;
    m.model.name = "mannequin";
    SkinData skin;
    skin.name = "mannequin";
    for (u32 j = 0; j < JointCount; ++j) {
        const Bone& b = kBones[j];
        NodeData n;
        n.name = b.name;
        n.parent = b.parent;
        n.local[3] = glm::vec4(b.parent >= 0 ? b.at - kBones[static_cast<usize>(b.parent)].at : b.at, 1.f);
        n.world[3] = glm::vec4(b.at, 1.f);
        n.inScene = true;
        if (b.parent >= 0) m.model.nodes[static_cast<usize>(b.parent)].children.push_back(j);
        m.model.nodes.push_back(std::move(n));
        skin.joints.push_back(j);
        glm::mat4 inverse(1.f);
        inverse[3] = glm::vec4(-b.at, 1.f);
        skin.inverseBindMatrices.push_back(inverse);
    }
    m.model.skins.push_back(std::move(skin));
    m.model.roots.push_back(Hips);

    MeshData body = surfaceOf([](const glm::vec3& p) { return toBody(p); }, {-0.66f, -0.05f, -0.24f}, {0.66f, 1.82f, 0.26f}, cell);
    body.name = "body";
    for (const Vertex& v : body.vertices) {
        std::array<f32, JointCount> weight{};
        for (const Part& c : kParts) weight[c.joint] = std::max(weight[c.joint], std::exp(-std::max(toPart(c, v.position), 0.f) / 0.018f));
        // Inside each other near a joint, both count: by how far it is from the middle of each.
        SkinVertex s;
        f32 sum = 0.f;
        for (int k = 0; k < 4; ++k) {
            const auto most = std::ranges::max_element(weight);
            s.joints[k] = static_cast<u16>(most - weight.begin());
            s.weights[k] = *most;
            sum += *most;
            *most = 0.f;
        }
        s.weights /= sum;
        body.skin.push_back(s);
    }
    MorphTarget belly{.name = "belly"};
    for (const Vertex& v : body.vertices) {
        const glm::vec3 d = (v.position - glm::vec3(0.f, 1.08f, -0.09f)) / glm::vec3(0.17f, 0.15f, 0.12f);
        belly.positions.push_back((glm::vec3(v.normal.x * 0.5f, 0.f, std::min(v.normal.z, 0.f))) * (0.12f * std::exp(-glm::dot(d, d))));
    }
    body.morphTargets.push_back(std::move(belly));

    MeshData shirt = surfaceOf([](const glm::vec3& p) { return toBody(p, 0.014f) - 0.02f; }, {-0.62f, 0.7f, -0.28f}, {0.62f, 1.7f, 0.3f}, 0.9f * cell);
    shirt.name = "shirt";
    trim(shirt, [](const glm::vec3& p) {
        const Part& on = *std::ranges::min_element(kParts, {}, [&](const Part& c) { return toPart(c, p); });
        if (on.joint == ArmL || on.joint == ArmR) return glm::dot(p - on.a, on.b - on.a) < 0.62f * glm::dot(on.b - on.a, on.b - on.a);
        const bool trunk = on.joint == Hips || on.joint == Spine || on.joint == Chest || on.joint == ThighL || on.joint == ThighR;
        return trunk && p.y > 0.9f && (p.y < 1.46f || glm::length(glm::vec2(p.x, p.z - 0.01f)) > 0.09f);
    });
    MeshData skirt;
    skirt.name = "skirt";
    constexpr u32 kAround = 56, kDown = 22;
    for (u32 y = 0; y <= kDown; ++y) {
        for (u32 x = 0; x < kAround; ++x) {
            const f32 t = static_cast<f32>(y) / kDown, a = 2.f * kPi * static_cast<f32>(x) / kAround;
            const glm::vec3 out(std::sin(a), 0.f, std::cos(a));
            const f32 height = 1.04f - 0.56f * t;
            f32 r = 0.05f; // at the waist it fits
            while (toBody(glm::vec3(0.f, height, 0.01f) + out * r) < 0.014f && r < 0.5f) r += 0.002f;
            const f32 wide = 0.165f + 0.2f * t;
            Vertex v;
            v.position = glm::vec3(0.f, height, 0.01f) + out * (y == 0 ? r : std::max(r, wide * std::min(1.f, 0.85f + t)));
            v.normal = glm::normalize(out + glm::vec3(0.f, 0.35f, 0.f));
            v.uv = {static_cast<f32>(x) / kAround * 4.f, t * 2.f};
            skirt.vertices.push_back(v);
        }
    }
    for (u32 y = 0; y < kDown; ++y) {
        for (u32 x = 0; x < kAround; ++x) {
            const u32 a = y * kAround + x, b = y * kAround + (x + 1) % kAround, c = a + kAround, d = b + kAround;
            const std::array<u32, 6> quad = (x + y) % 2 == 0 ? std::array<u32, 6>{a, c, d, a, d, b} : std::array<u32, 6>{a, c, b, b, c, d};
            skirt.indices.insert(skirt.indices.end(), quad.begin(), quad.end());
        }
    }
    MeshData cape = clothSheet({0.36f, 1.05f}, {22, 48});
    cape.name = "cape";
    for (Vertex& v : cape.vertices) {
        const f32 t = -v.position.y / 1.05f, x = v.position.x * (1.f + 1.0f * t);
        f32 z = 0.f;
        const f32 height = 1.455f + v.position.y;
        while (toBody({x, height, z}) < 0.03f && z < 0.5f) z += 0.002f;
        v.position = {x, height, std::max(z, 0.1f + 0.12f * t)};
    }

    for (MeshData* mesh : {&body, &shirt, &skirt, &cape}) bound(*mesh);
    for (MeshData* mesh : {&shirt, &skirt, &cape}) (void)copySkin(*mesh, body);
    for (MeshData* mesh : {&body, &shirt, &skirt, &cape}) {
        NodeData n;
        n.name = mesh->name;
        n.skin = 0;
        n.inScene = true;
        n.meshes.push_back(static_cast<u32>(m.model.meshes.size()));
        mesh->material = static_cast<i32>(m.model.materials.size());
        MaterialData material;
        material.name = mesh->name;
        material.metallicFactor = 0.f;
        material.roughnessFactor = mesh == &body ? 0.55f : 0.85f;
        material.doubleSided = mesh != &body;
        material.baseColorFactor = mesh == &body ? glm::vec4(0.62f, 0.44f, 0.34f, 1.f) : mesh == &shirt ? glm::vec4(0.75f, 0.73f, 0.66f, 1.f) : mesh == &skirt ? glm::vec4(0.09f, 0.16f, 0.38f, 1.f) : glm::vec4(0.45f, 0.05f, 0.07f, 1.f);
        if (mesh != &body) {
            material.sheenColorFactor = glm::vec3(0.12f);
            material.sheenRoughnessFactor = 0.5f;
        }
        m.model.materials.push_back(std::move(material));
        for (const Vertex& v : mesh->vertices) m.model.bounds.expand(v.position);
        m.model.meshes.push_back(std::move(*mesh));
        m.model.roots.push_back(static_cast<u32>(m.model.nodes.size()));
        m.model.nodes.push_back(std::move(n));
    }
    return m;
}

std::vector<f32> Mannequin::loose(const MeshData& mesh, Mesh kind) {
    std::vector<f32> out;
    for (const Vertex& v : mesh.vertices) {
        switch (kind) {
        case Skirt: out.push_back(v.position.y > 1.035f ? 0.f : (1.035f - v.position.y) * 1.2f); break;
        case Cape: out.push_back(v.position.y > 1.45f ? 0.f : (1.46f - v.position.y) * 1.5f); break;
        default: out.push_back(0.04f + 0.4f * std::max(1.4f - v.position.y, 0.f)); break;
        }
    }
    return out;
}

Pose act(Act what, f32 time) {
    Pose p;
    for (u32 j = 0; j < M::JointCount; ++j) p.joints[j].position = kBones[j].parent >= 0 ? kBones[j].at - kBones[static_cast<usize>(kBones[j].parent)].at : kBones[j].at;
    const auto set = [&](u32 j, const glm::quat& q) { p.joints[j].rotation = q; };
    // Arms hang down: they are modelled 45 degrees away.
    const f32 down = glm::radians(30.f);
    const auto arms = [&](f32 left, f32 right, f32 bend) {
        set(M::ArmL, turn(left) * turn(0.f, 0.f, down));
        set(M::ArmR, turn(right) * turn(0.f, 0.f, -down));
        set(M::ForearmL, turn(bend));
        set(M::ForearmR, turn(bend));
    };
    const auto stride = [&](f32 rate, f32 swing, f32 knee, f32 lean, f32 bend) {
        const f32 a = 2.f * kPi * rate * time;
        const f32 s = std::sin(a);
        set(M::ThighL, turn(swing * s));
        set(M::ThighR, turn(-swing * s));
        set(M::ShinL, turn(-knee * std::max(std::cos(a), 0.f) - 0.08f));
        set(M::ShinR, turn(-knee * std::max(-std::cos(a), 0.f) - 0.08f));
        set(M::Hips, turn(0.f, 0.12f * s));
        set(M::Chest, turn(-lean, -0.24f * s));
        p.joints[M::Hips].position.y += 0.025f * std::cos(2.f * a) - 0.02f;
        arms(-swing * s, swing * s, bend);
    };
    const f32 breath = std::sin(2.f * kPi * 0.25f * time);
    const f32 in = std::min(time, 1.f), ease = in * in * (3.f - 2.f * in);
    arms(0.f, 0.f, 0.15f);
    set(M::Spine, turn(0.01f * breath));
    switch (what) {
    case Act::Walk: stride(0.9f, 0.45f, 0.75f, 0.03f, 0.3f); break;
    case Act::Run: stride(1.4f, 0.8f, 1.5f, 0.2f, 1.4f); break;
    case Act::Spin: {
        const f32 a = 4.f * std::max(time - 0.5f, 0.f);
        set(M::Hips, turn(0.f, std::fmod(a, 2.f * kPi)));
        set(M::ArmL, turn(0.f, 0.f, -0.5f));
        set(M::ArmR, turn(0.f, 0.f, 0.5f));
        break;
    }
    case Act::Bend: {
        const f32 b = 0.5f - 0.5f * std::cos(2.f * kPi * 0.25f * time);
        set(M::Spine, turn(-0.6f * b));
        set(M::Chest, turn(-0.5f * b));
        arms(1.2f * b, 1.2f * b, 0.2f);
        break;
    }
    case Act::Wave: {
        const f32 b = 0.5f - 0.5f * std::cos(2.f * kPi * 0.4f * time);
        set(M::ArmL, turn(0.f, 0.f, glm::mix(down, -1.75f, b)));
        set(M::ArmR, turn(0.f, 0.f, glm::mix(-down, 1.75f, b)));
        break;
    }
    case Act::Sit:
        set(M::ThighL, turn(1.45f * ease));
        set(M::ThighR, turn(1.45f * ease));
        set(M::ShinL, turn(-1.45f * ease));
        set(M::ShinR, turn(-1.45f * ease));
        arms(0.6f * ease, 0.6f * ease, 0.5f);
        p.joints[M::Hips].position.y -= 0.42f * ease;
        break;
    default: break;
    }
    return p;
}

std::vector<glm::mat4> skinMatrices(const Mannequin& m, const Pose& pose, const glm::mat4& root) {
    std::array<glm::mat4, M::JointCount> world;
    std::vector<glm::mat4> out;
    for (usize j = 0; j < M::JointCount; ++j) {
        const i32 parent = kBones[j].parent;
        world[j] = (parent >= 0 ? world[static_cast<usize>(parent)] : root) * pose.joints[j].matrix();
        out.push_back(world[j] * m.model.skins[0].inverseBindMatrices[j]);
    }
    return out;
}

void skinned(const MeshData& mesh, const std::vector<glm::mat4>& joints, std::vector<glm::vec3>& out) {
    out.resize(mesh.vertices.size());
    for (usize v = 0; v < out.size(); ++v) {
        const glm::vec4 p(mesh.vertices[v].position, 1.f);
        glm::vec3 sum(0.f);
        for (int k = 0; k < 4; ++k) sum += glm::vec3(joints[mesh.skin[v].joints[k]] * p) * mesh.skin[v].weights[k];
        out[v] = sum;
    }
}

} // namespace sandbox
