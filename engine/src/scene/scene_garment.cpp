// Scene: entities with a Garment, and the surfaces they lie on.

#include "iroha/core/log.hpp"
#include "iroha/physics/physics.hpp"
#include "iroha/scene/scene.hpp"

#include "physics/cloth_body.hpp"
#include "physics_tags.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace iroha {

namespace {

constexpr f32 kChange = 0.25f; ///< s in which cloth becomes skin

/// The mesh with its morph targets.
std::vector<glm::vec3> morphed(const MeshData& mesh, const std::vector<f32>& weights) {
    std::vector<glm::vec3> out;
    out.reserve(mesh.vertices.size());
    for (const Vertex& v : mesh.vertices) out.push_back(v.position);
    for (usize t = 0; t < mesh.morphTargets.size(); ++t) {
        const MorphTarget& m = mesh.morphTargets[t];
        const f32 w = t < weights.size() ? weights[t] : 0.f;
        if (w == 0.f) continue;
        for (usize k = 0; k < m.positions.size(); ++k) {
            const usize v = m.vertices.empty() ? k : m.vertices[k];
            if (v < out.size()) out[v] += m.positions[k] * w;
        }
    }
    return out;
}

void posed(const MeshData& mesh, const std::vector<f32>& weights, const std::vector<glm::mat4>& joints, const glm::mat4& world, std::vector<glm::vec3>& out) {
    out = morphed(mesh, weights);
    if (mesh.skin.size() != out.size() || joints.empty()) {
        for (glm::vec3& p : out) p = glm::vec3(world * glm::vec4(p, 1.f));
        return;
    }
    for (usize v = 0; v < out.size(); ++v) {
        const SkinVertex& s = mesh.skin[v];
        const glm::vec4 p(out[v], 1.f);
        glm::vec3 sum(0.f);
        f32 all = 0.f;
        for (int k = 0; k < 4; ++k) {
            const f32 w = s.weights[k];
            if (w <= 0.f) continue;
            all += w;
            const usize j = std::min<usize>(s.joints[k], joints.size() - 1);
            sum += glm::vec3(joints[j] * p) * w;
        }
        out[v] = all > 0.f ? sum : glm::vec3(world * p);
    }
}

/// Normals at the vertices of a cloth.
std::vector<glm::vec3> smoothNormals(const std::vector<glm::vec3>& at, const std::vector<u32>& indices) {
    std::vector<glm::vec3> out(at.size(), glm::vec3(0.f));
    for (usize i = 0; i + 2 < indices.size(); i += 3) {
        const glm::vec3 n = glm::cross(at[indices[i + 1]] - at[indices[i]], at[indices[i + 2]] - at[indices[i]]);
        for (usize k = 0; k < 3; ++k) out[indices[i + k]] += n;
    }
    for (glm::vec3& n : out) {
        const f32 length = glm::length(n);
        n = length > 1e-20f ? n / length : glm::vec3(0.f, 1.f, 0.f);
    }
    return out;
}

/// Axes on a triangle: its first edge, its normal, and across.
glm::mat3 axesOf(const glm::vec3& edge, const glm::vec3& normal) {
    glm::vec3 x = edge - normal * glm::dot(edge, normal);
    const f32 length = glm::length(x);
    x = length > 1e-12f ? x / length : glm::normalize(glm::cross(normal, std::abs(normal.x) < 0.9f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 0.f, 1.f)));
    return {x, normal, glm::cross(normal, x)};
}

struct Place {
    glm::vec3 position;
    glm::mat3 shading, flat;
};

/// Where the cloth takes what it carries.
Place placeOf(const Garment::Carried& c, const std::vector<glm::vec3>& at, const std::vector<glm::vec3>& normals) {
    const glm::vec3 p = at[c.on.x], q = at[c.on.y], r = at[c.on.z];
    glm::vec3 up = normals[c.on.x] * c.part.x + normals[c.on.y] * c.part.y + normals[c.on.z] * c.part.z;
    glm::vec3 face = glm::cross(q - p, r - p);
    const f32 size = glm::length(face), length = glm::length(up);
    face = size > 1e-20f ? face / size : glm::vec3(0.f, 1.f, 0.f);
    up = length > 1e-6f ? up / length : face;
    return {p * c.part.x + q * c.part.y + r * c.part.z + up * c.height, axesOf(q - p, up), axesOf(q - p, face)};
}

std::shared_ptr<const Garment::Pattern> cut(const MeshData& mesh, const GarmentDesc& desc) {
    auto out = std::make_shared<Garment::Pattern>();
    out->loose = desc.loose;
    if (out->loose.size() != mesh.vertices.size()) {
        out->loose.clear();
        for (const Vertex& v : mesh.vertices) out->loose.push_back(desc.looseAt ? desc.looseAt(v) : 0.3f);
    }
    // Even without a limit: vertices at one place become one, slivers go, and none without triangles remain.
    const ClothPattern coarse = coarserCloth(mesh, desc.vertices > 0 ? desc.vertices : ~0u, out->loose);
    out->source = coarse.vertices;
    out->indices = coarse.indices;
    if (out->indices.empty()) return out;

    std::vector<glm::vec3> at;
    for (const u32 v : out->source) at.push_back(mesh.vertices[v].position);
    const std::vector<glm::vec3> normals = smoothNormals(at, out->indices);
    ClothBodyData surface;
    if (!surface.build(at, out->indices)) return out;
    surface.prepare();
    u32 hint = ~0u;
    for (const Vertex& v : mesh.vertices) {
        Garment::Carried c;
        ClothBodyData::Hit hit;
        if (surface.closest(0, v.position, 1e6f, hint, hit)) hint = hit.triangle;
        const std::array<u32, 3> corner = surface.corners(hit.triangle);
        c.on = {corner[0], corner[1], corner[2]};
        const glm::vec3 p = at[c.on.x], q = at[c.on.y] - p, r = at[c.on.z] - p, to = v.position - p;
        c.part = hit.part;
        // Beyond the edge of a coarser cloth, but no farther than half a triangle.
        const f32 qq = glm::dot(q, q), qr = glm::dot(q, r), rr = glm::dot(r, r), det = qq * rr - qr * qr;
        if (det > 1e-20f) {
            const f32 y = (rr * glm::dot(to, q) - qr * glm::dot(to, r)) / det, z = (qq * glm::dot(to, r) - qr * glm::dot(to, q)) / det;
            const glm::vec3 part(1.f - y - z, y, z);
            if (std::min({part.x, part.y, part.z}) > -0.5f) c.part = part;
        }
        const glm::vec3 up = normals[c.on.x] * c.part.x + normals[c.on.y] * c.part.y + normals[c.on.z] * c.part.z;
        const glm::vec3 base = at[c.on.x] * c.part.x + at[c.on.y] * c.part.y + at[c.on.z] * c.part.z;
        c.height = glm::length(up) > 1e-6f ? glm::dot(v.position - base, glm::normalize(up)) : 0.f;
        const Place now = placeOf(c, at, normals);
        c.rest = glm::transpose(now.flat) * (v.position - now.position);
        c.normal = glm::transpose(now.shading) * v.normal;
        c.tangent = glm::transpose(now.shading) * glm::vec3(v.tangent);
        out->carried.push_back(c);
    }
    return out;
}

} // namespace

void Scene::onGarmentDestroyed(entt::registry& r, Entity e) {
    Garment& g = r.get<Garment>(e);
    if (physics_) physics_->destroyCloth(g.cloth);
    if (physics_) physics_->destroyClothBody(g.body);
    if (g.instance.valid()) gpu_.releaseVertices(g.instance);
}

void Scene::onClothSurfaceDestroyed(entt::registry& r, Entity e) {
    if (physics_) physics_->destroyClothBody(r.get<ClothSurface>(e).body);
}

void Scene::setClothSurface(Entity entity, std::shared_ptr<const MeshData> mesh) {
    if (!valid(entity)) return;
    registry_.remove<ClothSurface>(entity);
    if (mesh) registry_.emplace<ClothSurface>(entity, ClothSurface{.mesh = std::move(mesh)});
}

void Scene::setGarment(Entity entity, std::shared_ptr<const MeshData> mesh, GarmentDesc desc) {
    if (!valid(entity)) return;
    registry_.remove<Garment>(entity);
    if (!mesh) return;
    Garment g{.mesh = std::move(mesh), .desc = std::move(desc)};
    g.pattern = cut(*g.mesh, g.desc);
    registry_.emplace<Garment>(entity, std::move(g));
}

void Scene::removeGarment(Entity entity) {
    if (valid(entity)) registry_.remove<Garment>(entity);
}

u32 Scene::dress(Entity root, const ModelData& model, std::string_view garment, std::span<const std::string_view> bodies, const GarmentDesc& desc) {
    if (!valid(root)) return 0;
    // As instantiate names them.
    const auto entitiesOf = [&](std::string_view name) {
        std::vector<std::pair<Entity, u32>> out;
        for (const NodeData& node : model.nodes) {
            if (node.name != name) continue;
            for (usize k = 0; k < node.meshes.size(); ++k) {
                const std::string wanted = k == 0 ? node.name : node.name + "#" + std::to_string(k);
                std::vector<Entity> stack{root};
                while (!stack.empty()) {
                    const Entity e = stack.back();
                    stack.pop_back();
                    if (this->name(e) == wanted && registry_.all_of<MeshRenderer>(e)) {
                        out.emplace_back(e, node.meshes[k]);
                        break;
                    }
                    const auto& below = children(e);
                    stack.insert(stack.end(), below.begin(), below.end());
                }
            }
        }
        if (out.empty()) log::error("Scene: dress: '{}' has no mesh '{}'", this->name(root), name);
        return out;
    };
    const auto copy = [&](u32 mesh) {
        auto out = std::make_shared<MeshData>();
        const MeshData& from = model.meshes[mesh];
        out->name = from.name;
        out->vertices = from.vertices;
        out->indices = from.indices;
        out->skin = from.skin;
        out->morphTargets = from.morphTargets;
        return out;
    };
    GarmentDesc how = desc;
    for (const std::string_view b : bodies) {
        for (const auto& [e, mesh] : entitiesOf(b)) {
            if (!registry_.any_of<ClothSurface, Garment>(e)) setClothSurface(e, copy(mesh));
            how.on.push_back(e);
        }
    }
    u32 count = 0;
    for (const auto& [e, mesh] : entitiesOf(garment)) {
        setGarment(e, copy(mesh), how);
        ++count;
    }
    return count;
}

ClothHandle Scene::garmentCloth(Entity entity) const {
    const Garment* g = valid(entity) ? registry_.try_get<Garment>(entity) : nullptr;
    return g ? g->cloth : ClothHandle{};
}

/// The joints of an entity's skin in the world, as poseSkins has them.
std::vector<glm::mat4> Scene::jointsOf(Entity e) const {
    std::vector<glm::mat4> out;
    const Skin* skin = registry_.try_get<Skin>(e);
    if (!skin) return out;
    out.assign(skin->joints.size(), registry_.get<WorldTransform>(e).matrix);
    for (usize j = 0; j < out.size(); ++j) {
        const Entity joint = skin->joints[j];
        if (!registry_.valid(joint) || !registry_.all_of<WorldTransform>(joint)) continue;
        out[j] = registry_.get<WorldTransform>(joint).matrix * (j < skin->inverseBindMatrices.size() ? skin->inverseBindMatrices[j] : glm::mat4(1.f));
    }
    return out;
}

std::vector<ClothBodyHandle> Scene::bodiesUnder(const Garment& g) const {
    std::vector<ClothBodyHandle> out;
    for (const Entity on : g.desc.on) {
        if (!valid(on)) continue;
        if (const ClothSurface* s = registry_.try_get<ClothSurface>(on); s && s->body.valid()) out.push_back(s->body);
        if (const Garment* s = registry_.try_get<Garment>(on); s && s->body.valid()) out.push_back(s->body);
    }
    return out;
}

/// Cloth for a garment, as large as the character is now, where the skin has it (or where it was, from there).
void Scene::makeGarment(Entity e, Garment& g, std::vector<glm::vec3> start) {
    const Garment::Pattern& p = *g.pattern;
    const std::vector<glm::vec3> rest = morphed(*g.mesh, g.weights);
    ClothDesc desc = g.desc.cloth;
    desc.vertices.clear();
    desc.loose.clear();
    desc.start = std::move(start);
    for (const u32 v : p.source) {
        desc.vertices.push_back(rest[v]);
        desc.loose.push_back(p.loose[v] <= 0.f ? 0.f : p.loose[v] * g.scale);
    }
    desc.indices = p.indices;
    desc.scale = glm::vec3(g.scale);
    desc.pins.clear();
    desc.pressure = 0.f;
    desc.alone = true;
    desc.userData = toUserData(e);
    desc.bodies = bodiesUnder(g);
    const auto made = physics_->createCloth(desc);
    if (!made) {
        g.failed = true;
        log::error("Scene: no garment for '{}': {}", name(e), made.error().message);
        return;
    }
    g.cloth = *made;
    // It goes through the bodies of its wearer: capsules and ragdoll parts are not as slim.
    for (Entity up = e; up != kNullEntity; up = registry_.get<Hierarchy>(up).parent) {
        if (const RigidBody* rb = registry_.try_get<RigidBody>(up)) physics_->setCollide(g.cloth, rb->body, false);
        for (const BodyHandle b : ragdollBodies(up)) physics_->setCollide(g.cloth, b, false);
    }
    if (const Skin* skin = registry_.try_get<Skin>(e)) {
        for (const Entity joint : skin->joints) {
            if (const RigidBody* rb = valid(joint) ? registry_.try_get<RigidBody>(joint) : nullptr) physics_->setCollide(g.cloth, rb->body, false);
        }
    }
}

void Scene::stepGarments(f32 dt, u32 steps) {
    updateTransforms();
    for (u32 k = 0; k < steps; ++k) wearGarments(dt);
}

/// Bring clothes to the pose of now, `dt` seconds later than the last time.
void Scene::wearGarments(f32 dt) {
    if (!physics_ || registry_.view<Garment>().empty()) return;
    askWind();
    dt = std::min(dt, 0.1f); // after a pause, not all of it
    const glm::vec3 eye = valid(activeCamera_) ? glm::vec3(registry_.get<WorldTransform>(activeCamera_).matrix[3]) : glm::vec3(0.f);

    // Which are cloth now.
    struct Worn {
        Entity entity = kNullEntity;
        Garment* garment = nullptr;
        std::vector<glm::mat4> joints;
        std::vector<f32> weights;
        glm::mat4 world{1.f};
        u32 layer = 0;
        bool beneath = false; ///< something lies on it
    };
    std::vector<Worn> all;
    std::vector<Entity> surfaces;
    for (auto [e, g, mr] : registry_.view<Garment, MeshRenderer>().each()) {
        if (g.failed || !g.pattern || g.pattern->carried.empty()) continue;
        const glm::mat4& world = registry_.get<WorldTransform>(e).matrix;
        const std::vector<glm::mat4> joints = jointsOf(e);
        bool wanted = g.active && mr.visible;
        if (wanted && g.desc.range > 0.f && valid(activeCamera_)) {
            // In the world, whatever node it hangs on.
            const glm::vec3 at = joints.empty() ? glm::vec3(world[3]) : glm::vec3(joints[0] * glm::vec4(g.mesh->vertices[0].position, 1.f));
            wanted = glm::distance(at, eye) < g.desc.range * (g.cloth.valid() ? 1.1f : 1.f);
        }
        if (!wanted) {
            g.shown = mr.visible ? std::max(g.shown - std::max(dt, 1e-3f) / kChange, 0.f) : 0.f;
            if (g.shown <= 0.f) {
                if (g.cloth.valid()) physics_->destroyCloth(g.cloth);
                physics_->destroyClothBody(g.body); // as skin, it is not in the way
                g.body = {};
                if (g.instance.valid()) gpu_.releaseVertices(g.instance);
                g.cloth = {};
                g.instance = {};
                g.stepped.clear();
                continue;
            }
        }
        std::vector<f32> weights;
        if (const MorphWeights* mw = registry_.try_get<MorphWeights>(e)) weights = mw->weights;
        if (wanted) g.shown = g.cloth.valid() ? std::min(g.shown + dt / kChange, 1.f) : 1.f; // it starts where the skin is
        all.push_back({e, &g, joints, std::move(weights), world});
    }
    if (all.empty()) return;
    // From the inside out: what lies on others comes after them.
    u32 layers = 1;
    const usize clothed = all.size();
    for (usize k = 0; k < clothed; ++k) {
        for (const Entity on : all[k].garment->desc.on) {
            if (!valid(on)) continue;
            if (registry_.all_of<ClothSurface>(on) && std::ranges::find(surfaces, on) == surfaces.end()) surfaces.push_back(on);
        }
    }
    for (bool again = true; again && layers < 16;) {
        again = false;
        for (Worn& w : all) {
            for (const Entity on : w.garment->desc.on) {
                const auto under = std::ranges::find(all, on, &Worn::entity);
                if (under == all.end() || under->entity == w.entity) continue;
                under->beneath = true;
                if (w.layer > under->layer || under->layer >= 15) continue;
                w.layer = under->layer + 1;
                layers = std::max(layers, w.layer + 1);
                again = true;
            }
        }
    }

    // Where the skins are.
    struct Surface {
        ClothSurface* surface = nullptr;
        std::vector<glm::mat4> joints;
        std::vector<f32> weights;
        glm::mat4 world{1.f};
    };
    std::vector<Surface> bodies;
    for (const Entity e : surfaces) {
        Surface s{&registry_.get<ClothSurface>(e), jointsOf(e), {}, registry_.get<WorldTransform>(e).matrix};
        if (const MorphWeights* mw = registry_.try_get<MorphWeights>(e)) s.weights = mw->weights;
        if (!s.surface->failed) bodies.push_back(std::move(s));
    }
    const u32 bodyCount = static_cast<u32>(bodies.size());
    physics_->parallel(bodyCount + static_cast<u32>(all.size()), [&](u32 k) {
        if (k < bodyCount) {
            const Surface& s = bodies[k];
            posed(*s.surface->mesh, s.weights, s.joints, s.world, s.surface->posed);
        } else {
            const Worn& w = all[k - bodyCount];
            posed(*w.garment->mesh, w.weights, w.joints, w.world, w.garment->skinned);
        }
    });
    if (dt > 0.f) {
        for (const Surface& s : bodies) {
            if (physics_->valid(s.surface->body)) {
                physics_->moveClothBody(s.surface->body, s.surface->posed);
                continue;
            }
            const auto made = physics_->createClothBody(s.surface->posed, s.surface->mesh->indices);
            if (made) {
                s.surface->body = *made;
            } else {
                s.surface->failed = true;
                log::error("Scene: clothes cannot lie on '{}': {}", s.surface->mesh->name, made.error().message);
            }
        }
    }

    std::vector<ClothHandle> cloths;
    std::vector<glm::vec3> to;
    const auto wear = [&](const Worn& w) {
        Garment& g = *w.garment;
        if (dt <= 0.f && g.cloth.valid()) return;
        const std::vector<u32>& source = g.pattern->source;
        to.clear();
        for (const u32 v : source) to.push_back(g.skinned[v]);
        const glm::mat4 frame = w.joints.empty() ? w.world : w.joints[0];
        const f32 size = std::cbrt(std::abs(glm::determinant(glm::mat3(frame))));
        const bool recut = g.cloth.valid() && (g.weights != w.weights || std::abs(size / g.scale - 1.f) > 0.01f);
        if (!physics_->valid(g.cloth) || recut) {
            std::vector<glm::vec3> start = to;
            if (recut && g.stepped.size() == g.skinned.size()) { // as it hangs, on the new shape
                std::vector<glm::vec3> was(source.size());
                physics_->clothVertices(g.cloth, was);
                for (usize k = 0; k < start.size(); ++k) start[k] += (was[k] - g.stepped[source[k]]) * (size / g.scale);
            }
            physics_->destroyCloth(g.cloth);
            g.cloth = {};
            g.weights = w.weights;
            g.scale = size;
            makeGarment(w.entity, g, std::move(start));
            if (g.failed) return;
        }
        physics_->setClothBodies(g.cloth, bodiesUnder(g));
        physics_->setClothTargets(g.cloth, to);
        g.stepped = g.skinned;
        cloths.push_back(g.cloth);
    };
    for (u32 layer = 0; layer < layers; ++layer) {
        cloths.clear();
        for (const Worn& w : all) {
            if (w.layer == layer) wear(w);
        }
        if (!(dt > 0.f)) continue;
        physics_->stepCloths(cloths, dt);
        for (const Worn& w : all) {
            Garment& g = *w.garment;
            if (w.layer != layer || !w.beneath || !physics_->valid(g.cloth)) continue;
            to.resize(g.pattern->source.size());
            physics_->clothVertices(g.cloth, to);
            if (physics_->valid(g.body)) {
                physics_->moveClothBody(g.body, to);
            } else if (const auto made = physics_->createClothBody(to, g.pattern->indices)) {
                g.body = *made;
            }
        }
    }

    physics_->parallel(static_cast<u32>(all.size()), [&](u32 k) {
        const Worn& w = all[k];
        Garment& g = *w.garment;
        if (g.failed || !physics_->valid(g.cloth)) return;
        const Garment::Pattern& p = *g.pattern;
        std::vector<glm::vec3> at(p.source.size());
        physics_->clothVertices(g.cloth, at);
        // The pose may have gone on while the time stood still.
        for (usize s = 0; s < at.size(); ++s) at[s] += g.skinned[p.source[s]] - g.stepped[p.source[s]];
        const std::vector<glm::vec3> normals = smoothNormals(at, p.indices);
        const glm::mat4 toEntity = glm::inverse(w.world);
        const glm::mat3 turn = glm::transpose(glm::mat3(w.world)); // of normals into the entity
        const glm::mat3 linear(toEntity);
        g.drawn = g.mesh->vertices;
        for (usize v = 0; v < g.drawn.size(); ++v) {
            const Garment::Carried& c = p.carried[v];
            const Place place = placeOf(c, at, normals);
            glm::vec3 x = place.position + place.flat * (c.rest * g.scale);
            // What is sewn on fits the skin exactly, also where a coarser cloth cuts corners.
            const f32 own = g.shown * std::clamp(p.loose[v] / 0.01f, 0.f, 1.f);
            if (own < 1.f) x = g.skinned[v] + (x - g.skinned[v]) * own;
            Vertex& out = g.drawn[v];
            out.position = glm::vec3(toEntity * glm::vec4(x, 1.f));
            out.normal = glm::normalize(turn * (place.shading * c.normal));
            const glm::vec3 t = linear * (place.shading * c.tangent);
            const f32 length = glm::length(t);
            out.tangent = glm::vec4(length > 1e-12f ? t / length : glm::vec3(1.f, 0.f, 0.f), out.tangent.w);
        }
    });
    for (const Worn& w : all) {
        Garment& g = *w.garment;
        const InstanceHandle instance = registry_.get<MeshRenderer>(w.entity).instance;
        if (g.failed || !instance.valid()) continue;
        if (gpu_.overrideVertices(instance, g.drawn)) g.instance = instance;
    }
}

} // namespace iroha
