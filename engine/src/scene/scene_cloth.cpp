// Scene: entities with a Cloth.

#include "iroha/core/log.hpp"
#include "iroha/physics/physics.hpp"
#include "iroha/scene/scene.hpp"

#include "physics_tags.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace iroha {

namespace {

/// Along the texture's u, on the cloth as it is now.
void tangentsOf(const Cloth& c, const std::vector<glm::vec3>& at, const std::vector<glm::vec3>& normals, std::vector<glm::vec4>& out) {
    std::vector<glm::vec3> along(at.size(), glm::vec3(0.f)), across(at.size(), glm::vec3(0.f));
    const std::vector<u32>& indices = c.desc.indices;
    for (usize t = 0; t + 2 < indices.size(); t += 3) {
        const u32 i = indices[t], j = indices[t + 1], k = indices[t + 2];
        const glm::vec2 u = c.uvs[j] - c.uvs[i], v = c.uvs[k] - c.uvs[i];
        const f32 area = u.x * v.y - v.x * u.y;
        if (std::abs(area) < 1e-12f) continue;
        const glm::vec3 p = at[j] - at[i], q = at[k] - at[i];
        const glm::vec3 a = (p * v.y - q * u.y) / area, b = (q * u.x - p * v.x) / area;
        for (const u32 n : {i, j, k}) {
            along[n] += a;
            across[n] += b;
        }
    }
    out.resize(at.size());
    for (usize n = 0; n < at.size(); ++n) {
        const glm::vec3 t = along[n] - normals[n] * glm::dot(normals[n], along[n]);
        const f32 length = glm::length(t);
        if (!(length > 1e-12f)) {
            const glm::vec3 other = std::abs(normals[n].x) < 0.9f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 0.f, 1.f);
            out[n] = glm::vec4(glm::normalize(glm::cross(normals[n], other)), 1.f);
            continue;
        }
        out[n] = glm::vec4(t / length, glm::dot(glm::cross(normals[n], t), across[n]) < 0.f ? -1.f : 1.f);
    }
}

} // namespace

void Scene::onClothDestroyed(entt::registry& r, Entity e) {
    const Cloth& c = r.get<Cloth>(e);
    if (physics_) physics_->destroyCloth(c.cloth);
    if (c.ownMesh.valid()) gpu_.destroyMesh(c.ownMesh);
}

void Scene::setCloth(Entity entity, const ClothDesc& desc, std::vector<ClothTie> ties) {
    if (!valid(entity)) return;
    removeCloth(entity);
    registry_.emplace<Cloth>(entity, Cloth{.desc = desc, .ties = std::move(ties)});
}

void Scene::removeCloth(Entity entity) {
    if (valid(entity)) registry_.remove<Cloth>(entity);
}

Entity Scene::createCloth(std::string_view name, const MeshData& mesh, ClothDesc desc, MaterialHandle material, const Transform& transform, Entity parentEntity,
                          std::vector<ClothTie> ties) {
    const Entity e = createEntity(name, parentEntity, transform);
    ClothDesc shape = ClothDesc::of(mesh);
    desc.vertices = std::move(shape.vertices);
    desc.indices = std::move(shape.indices);
    Cloth cloth{.desc = std::move(desc), .ties = std::move(ties)};
    for (const Vertex& v : mesh.vertices) cloth.uvs.push_back(v.uv);
    const auto drawn = gpu_.createDynamicMesh(mesh.vertices, mesh.indices, name);
    if (drawn) {
        cloth.ownMesh = *drawn;
        setMesh(e, *drawn, material);
    } else {
        log::error("Scene: cloth '{}' stays invisible: {}", name, drawn.error().message);
    }
    registry_.emplace<Cloth>(e, std::move(cloth));
    return e;
}

ClothHandle Scene::cloth(Entity entity) const {
    const Cloth* c = valid(entity) ? registry_.try_get<Cloth>(entity) : nullptr;
    return c ? c->cloth : ClothHandle{};
}

Entity Scene::entityOf(ClothHandle handle) const {
    if (!physics_ || !physics_->valid(handle)) return kNullEntity;
    const u64 data = physics_->userData(handle);
    if ((data & ~u64{0xFFFFFFFFu}) != kEntityBit) return kNullEntity;
    const Entity e = static_cast<Entity>(static_cast<u32>(data));
    return cloth(e) == handle ? e : kNullEntity;
}

/// The body that `e` goes with: its own, or that of an entity above it.
BodyHandle Scene::bodyAbove(Entity e) const {
    for (; e != kNullEntity; e = registry_.get<Hierarchy>(e).parent) {
        const RigidBody* rb = registry_.try_get<RigidBody>(e);
        if (rb && physics_->valid(rb->body)) return rb->body;
        if (registry_.all_of<CharacterController>(e)) break;
    }
    return {};
}

void Scene::makeCloth(Entity e, Cloth& c) {
    const glm::mat4& world = registry_.get<WorldTransform>(e).matrix;
    ClothDesc desc = c.desc;
    glm::vec3 scale;
    const BodyPose pose = bodyPose(e, scale);
    desc.position = pose.position;
    desc.rotation = pose.rotation;
    desc.scale = scale;
    desc.userData = toUserData(e);
    c.follows.clear();
    // Held by a body where there is one, or else it goes with the entity.
    const auto hold = [&](u32 vertex, Entity by, BodyHandle body, f32 breakForce) {
        if (!body.valid() && c.pulls) body = bodyAbove(by);
        if (!body.valid() && vertex < desc.vertices.size()) {
            const glm::vec3 at(world * glm::vec4(desc.vertices[vertex], 1.f));
            c.follows.push_back({vertex, by, glm::vec3(glm::inverse(worldMatrix(by)) * glm::vec4(at, 1.f))});
        }
        desc.pins.push_back({vertex, body, breakForce});
    };
    desc.pins.clear();
    for (const ClothPin& p : c.desc.pins) hold(p.vertex, e, p.body, p.breakForce);
    for (const ClothTie& t : c.ties) {
        if (valid(t.entity)) hold(t.vertex, t.entity, {}, t.breakForce);
    }
    const auto made = physics_->createCloth(desc);
    if (made) {
        c.cloth = *made;
        c.synced = pose;
        c.resting = false;
    } else {
        c.failed = true;
        log::error("Scene: no cloth for '{}': {}", name(e), made.error().message);
    }
}

void Scene::syncCloths(f32 dt) {
    bool any = false;
    for (auto [e, c] : registry_.view<Cloth>().each()) {
        any = true;
        if (!physics_->valid(c.cloth)) {
            if (!c.failed) makeCloth(e, c);
            continue;
        }
        glm::vec3 scale;
        const BodyPose pose = bodyPose(e, scale);
        if (pose.position != c.synced.position || pose.rotation != c.synced.rotation) {
            // Put somewhere else, not carried there: the cloth comes along as it is, or it would be torn across the world.
            const f32 way = glm::distance(pose.position, c.synced.position);
            const glm::quat turn = glm::normalize(pose.rotation * glm::inverse(c.synced.rotation));
            const bool loose = physics_->state(c.cloth).pins == 0;
            if (loose || way > 100.f * dt || std::abs(turn.w) < 0.85f) physics_->moveCloth(c.cloth, pose.position - c.synced.position, turn, c.synced.position);
            c.synced = pose;
            c.resting = false;
        }
        for (const Cloth::Follow& f : c.follows) {
            if (valid(f.entity)) physics_->movePin(c.cloth, f.vertex, glm::vec3(registry_.get<WorldTransform>(f.entity).matrix * glm::vec4(f.at, 1.f)));
        }
    }
    if (any) return askWind();
    if (!clothWind_ || !registry_.view<Garment>().empty()) return;
    clothWind_ = false;
    physics_->setWind({});
}

void Scene::askWind() {
    if (clothWind_) return;
    clothWind_ = true;
    physics_->setWind([this](const glm::vec3& at) {
        if (settings.windField) return settings.windField(at);
        const WindSample w = windAt(settings.wind, {at.x, at.z}, static_cast<f32>(physicsTime_));
        return glm::vec3(w.direction.x, 0.f, w.direction.y) * (settings.wind.speed * w.gust);
    });
}

void Scene::drawCloths() {
    if (!physics_) return;
    std::vector<glm::vec3> positions, normals;
    std::vector<glm::vec4> tangents;
    for (auto [e, c, mr] : registry_.view<Cloth, MeshRenderer>().each()) {
        if (!mr.instance.valid() || !physics_->valid(c.cloth)) continue;
        const glm::mat4& world = registry_.get<WorldTransform>(e).matrix;
        if (c.instance != mr.instance || c.drawnFrom != world) c.resting = false; // another mesh, or it moved under the cloth
        if (!mr.visible || c.resting) continue;
        c.resting = !physics_->state(c.cloth).active;
        c.instance = mr.instance;
        c.drawnFrom = world;
        positions.resize(physics_->vertexCount(c.cloth));
        normals.resize(positions.size());
        physics_->clothVertices(c.cloth, positions, normals, physicsAlpha_);
        const glm::mat4 toEntity = glm::inverse(world);
        const glm::mat3 turn = glm::transpose(glm::mat3(world));
        for (glm::vec3& p : positions) p = glm::vec3(toEntity * glm::vec4(p, 1.f));
        for (glm::vec3& n : normals) n = glm::normalize(turn * n);
        tangents.clear();
        if (c.uvs.size() == positions.size()) tangentsOf(c, positions, normals, tangents);
        gpu_.setVertices(mr.instance, positions, normals, tangents);
    }
}

} // namespace iroha
