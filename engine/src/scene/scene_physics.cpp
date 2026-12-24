// Scene: entities with a RigidBody or a CharacterController, and the Physics.

#include "iroha/core/log.hpp"
#include "iroha/physics/physics.hpp"
#include "iroha/scene/scene.hpp"

#include "physics_tags.hpp"

#include <glm/gtc/quaternion.hpp>

#include <cmath>
#include <optional>
#include <vector>

namespace iroha {

namespace {

constexpr u64 kEntityBit = u64{1} << 32; // so that entity 0 differs from "none"
u64 toUserData(Entity e) { return kEntityBit | entt::to_integral(e); }

bool sameTurn(const glm::quat& a, const glm::quat& b) { return a == b || std::abs(glm::dot(a, b)) > 0.9999999f; }
bool samePlace(const glm::vec3& a, const glm::vec3& b) { return a == b || glm::distance(a, b) < 1e-4f; }

/// The shape of last resort: a box around the mesh.
std::optional<PhysicsShape> meshBox(const GpuScene& gpu, const entt::registry& r, Entity e) {
    const MeshRenderer* mr = r.try_get<MeshRenderer>(e);
    const auto bounds = mr ? gpu.meshBounds(mr->mesh) : std::nullopt;
    if (!bounds || bounds->empty()) return std::nullopt;
    return PhysicsShape::box(glm::max(0.5f * bounds->extent(), glm::vec3(1e-3f)), bounds->center());
}

} // namespace

void Scene::setPhysics(Physics* physics) {
    if (physics == physics_) return;
    for (auto [e, rb] : registry_.view<RigidBody>().each()) {
        if (physics_) physics_->destroyBody(rb.body);
        rb.body = {};
        rb.failed = false;
        registry_.emplace_or_replace<BodyMoved>(e);
    }
    for (auto [e, c] : registry_.view<CharacterController>().each()) {
        if (physics_) physics_->destroyCharacter(c.character);
        c.character = {};
        c.failed = false;
    }
    registry_.clear<BodySettling>();
    physics_ = physics;
}

void Scene::onRigidBodyDestroyed(entt::registry& r, Entity e) {
    if (physics_) physics_->destroyBody(r.get<RigidBody>(e).body);
    r.remove<BodyMoved, BodySettling>(e);
}

void Scene::onCharacterDestroyed(entt::registry& r, Entity e) {
    if (physics_) physics_->destroyCharacter(r.get<CharacterController>(e).character);
}

void Scene::setRigidBody(Entity entity, const BodyDesc& desc) {
    if (!valid(entity)) return;
    removeRigidBody(entity);
    registry_.emplace<RigidBody>(entity, RigidBody{.desc = desc});
    registry_.emplace_or_replace<BodyMoved>(entity);
}

void Scene::removeRigidBody(Entity entity) {
    if (valid(entity)) registry_.remove<RigidBody>(entity);
}

void Scene::setCharacter(Entity entity, const CharacterDesc& desc) {
    if (!valid(entity)) return;
    removeCharacter(entity);
    registry_.emplace<CharacterController>(entity, CharacterController{.desc = desc});
}

void Scene::removeCharacter(Entity entity) {
    if (valid(entity)) registry_.remove<CharacterController>(entity);
}

CharacterInput* Scene::characterInput(Entity entity) {
    CharacterController* c = valid(entity) ? registry_.try_get<CharacterController>(entity) : nullptr;
    return c ? &c->input : nullptr;
}

BodyHandle Scene::body(Entity entity) const {
    if (!valid(entity)) return {};
    if (const RigidBody* rb = registry_.try_get<RigidBody>(entity)) return rb->body;
    const CharacterController* c = registry_.try_get<CharacterController>(entity);
    return c && physics_ ? physics_->state(c->character).body : BodyHandle{};
}

Entity Scene::entityOf(BodyHandle handle) const {
    if (!physics_ || !physics_->valid(handle)) return kNullEntity;
    const u64 data = physics_->userData(handle);
    if ((data & ~u64{0xFFFFFFFFu}) != kEntityBit) return kNullEntity;
    const Entity e = static_cast<Entity>(static_cast<u32>(data));
    return valid(e) && body(e) == handle ? e : kNullEntity;
}

/// Where the entity is, and its scale along its own axes. Exact for roots: what applyPhysics
/// writes comes back the same.
BodyPose Scene::bodyPose(Entity e, glm::vec3& scale) const {
    const Transform& t = registry_.get<Transform>(e);
    scale = t.scale;
    const Entity p = registry_.get<Hierarchy>(e).parent;
    if (p == kNullEntity) return {t.position, t.rotation};
    glm::quat rotation = t.rotation;
    for (Entity up = p; up != kNullEntity; up = registry_.get<Hierarchy>(up).parent) {
        const Transform& ut = registry_.get<Transform>(up);
        rotation = ut.rotation * rotation;
        scale *= ut.scale;
    }
    return {glm::vec3(registry_.get<WorldTransform>(e).matrix[3]), glm::normalize(rotation)};
}

/// Move an entity in the world without touching its scale.
void Scene::placeInWorld(Entity e, const BodyPose& pose, bool rotate) {
    const Entity p = registry_.get<Hierarchy>(e).parent;
    glm::vec3 position = pose.position;
    glm::quat rotation = pose.rotation;
    if (p != kNullEntity) {
        glm::vec3 scale;
        position = glm::vec3(glm::inverse(worldMatrix(p)) * glm::vec4(position, 1.f));
        rotation = glm::normalize(glm::inverse(bodyPose(p, scale).rotation) * rotation);
    }
    registry_.patch<Transform>(e, [&](Transform& t) {
        t.position = position;
        if (rotate) t.rotation = rotation;
    });
}

void Scene::syncRigidBody(Entity e, f32 dt) {
    RigidBody& rb = registry_.get<RigidBody>(e);
    glm::vec3 scale;
    const BodyPose pose = bodyPose(e, scale);
    if (!physics_->valid(rb.body)) {
        if (rb.failed) return;
        BodyDesc desc = rb.desc;
        desc.position = pose.position;
        desc.rotation = pose.rotation;
        desc.scale = scale;
        desc.userData = toUserData(e);
        if (desc.shapes.empty()) {
            if (const auto box = meshBox(gpu_, registry_, e)) desc.shapes = {*box};
        }
        const auto body = physics_->createBody(desc);
        rb.synced = pose;
        rb.syncedScale = scale;
        if (body) {
            rb.body = *body;
        } else {
            rb.failed = true;
            log::error("Scene: no body for '{}': {}", name(e), body.error().message);
        }
        return;
    }
    if (scale != rb.syncedScale) {
        const glm::vec3 change = glm::abs(scale - rb.syncedScale);
        if (std::max({change.x, change.y, change.z}) > 1e-5f * glm::length(scale)) {
            physics_->setScale(rb.body, scale);
            rb.syncedScale = scale;
        }
    }
    if (samePlace(pose.position, rb.synced.position) && sameTurn(pose.rotation, rb.synced.rotation)) return;
    rb.synced = pose;
    if (physics_->type(rb.body) == BodyType::Kinematic && dt > 0.f) {
        physics_->moveTo(rb.body, pose);
        registry_.remove<BodySettling>(e); // the entity is ahead of the body, not behind
    } else {
        physics_->setPose(rb.body, pose);
        registry_.remove<BodySettling>(e);
    }
}

void Scene::stepPhysics(f32 dt) {
    if (!physics_ || !(dt > 0.f)) return;
    updateTransforms();
    const auto changed = registry_.view<BodyMoved>();
    const std::vector<Entity> list(changed.begin(), changed.end());
    for (const Entity e : list) {
        if (registry_.all_of<RigidBody>(e)) syncRigidBody(e, dt);
    }
    registry_.clear<BodyMoved>();
    for (auto [e, c] : registry_.view<CharacterController>().each()) {
        const glm::vec3 position(registry_.get<WorldTransform>(e).matrix[3]);
        if (!physics_->valid(c.character)) {
            if (c.failed) continue;
            CharacterDesc desc = c.desc;
            desc.position = position;
            desc.userData = toUserData(e);
            const auto made = physics_->createCharacter(desc);
            if (!made) {
                c.failed = true;
                log::error("Scene: no character for '{}': {}", name(e), made.error().message);
                continue;
            }
            c.character = *made;
        } else if (!samePlace(position, c.synced)) {
            physics_->setPosition(c.character, position);
        }
        c.synced = position;
        physics_->setInput(c.character, c.input);
        c.input.jump = 0.f;
    }

    physics_->step(dt);
    for (const BodyHandle h : physics_->moved()) {
        const Entity e = entityOf(h);
        if (e == kNullEntity) continue;
        const RigidBody& rb = registry_.get<RigidBody>(e);
        // A Kinematic body that went where the entity already is needs nothing.
        const BodyPose now = physics_->pose(h);
        if (physics_->type(h) == BodyType::Kinematic && samePlace(now.position, rb.synced.position) && sameTurn(now.rotation, rb.synced.rotation)) continue;
        registry_.emplace_or_replace<BodySettling>(e);
    }
}

void Scene::applyPhysics(f32 alpha) {
    if (!physics_) return;
    const auto settling = registry_.view<BodySettling>();
    const std::vector<Entity> list(settling.begin(), settling.end());
    for (const Entity e : list) {
        RigidBody& rb = registry_.get<RigidBody>(e);
        const BodyPose now = physics_->pose(rb.body), drawn = physics_->pose(rb.body, alpha), before = physics_->pose(rb.body, 0.f);
        placeInWorld(e, drawn, true);
        rb.synced = drawn;
        if (before.position == now.position && before.rotation == now.rotation) registry_.remove<BodySettling>(e);
    }
    for (auto [e, c] : registry_.view<CharacterController>().each()) {
        if (!physics_->valid(c.character)) continue;
        const glm::vec3 position = physics_->state(c.character, alpha).position;
        if (position != c.synced) placeInWorld(e, {position, {1.f, 0.f, 0.f, 0.f}}, false);
        c.synced = position;
    }
}

} // namespace iroha
