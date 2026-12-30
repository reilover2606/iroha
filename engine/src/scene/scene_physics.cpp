// Scene: entities with a RigidBody, a CharacterController or a Vehicle, and the Physics.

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
    forgetRailCars();
    for (const CollisionGeometryHandle h : trackShapes_) {
        if (physics_) physics_->destroyGeometry(h);
    }
    trackShapes_.clear();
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
    for (auto [e, ragdoll] : registry_.view<Ragdoll>().each()) {
        recover(e, 0.f);
        dropRagdollBodies(ragdoll);
        ragdoll.failed = false;
    }
    for (auto [e, v] : registry_.view<Vehicle>().each()) {
        v.vehicle = {}; // gone with its body
        v.failed = false;
    }
    for (auto [e, d] : registry_.view<Damage>().each()) {
        d.watched = {};
        d.told = {};
    }
    for (auto [e, c] : registry_.view<Cloth>().each()) {
        if (physics_) physics_->destroyCloth(c.cloth);
        c.cloth = {};
        c.failed = false;
    }
    for (auto [e, g] : registry_.view<Garment>().each()) {
        if (physics_) physics_->destroyCloth(g.cloth);
        if (physics_) physics_->destroyClothBody(g.body);
        g.body = {};
        if (g.instance.valid()) gpu_.releaseVertices(g.instance);
        g.cloth = {};
        g.instance = {};
        g.stepped.clear();
        g.failed = false;
    }
    for (auto [e, s] : registry_.view<ClothSurface>().each()) {
        if (physics_) physics_->destroyClothBody(s.body);
        s.body = {};
        s.failed = false;
    }
    if (physics_ && clothWind_) physics_->setWind({});
    clothWind_ = false;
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

void Scene::onVehicleDestroyed(entt::registry& r, Entity e) {
    if (physics_) physics_->destroyVehicle(r.get<Vehicle>(e).vehicle);
}

void Scene::setVehicle(Entity entity, const VehicleDesc& desc, std::vector<Entity> wheels) {
    if (!valid(entity)) return;
    removeVehicle(entity);
    registry_.emplace<Vehicle>(entity, Vehicle{.desc = desc, .wheels = std::move(wheels)});
}

void Scene::removeVehicle(Entity entity) {
    Vehicle* v = valid(entity) ? registry_.try_get<Vehicle>(entity) : nullptr;
    if (!v) return;
    for (usize k = 0; k < v->rest.size(); ++k) {
        const Entity w = v->wheels[k];
        if (!valid(w)) continue;
        const glm::mat4 above = matrixBelow(entity, parent(w));
        registry_.patch<Transform>(w, [&](Transform& t) {
            t.position = glm::vec3(glm::inverse(above) * glm::vec4(v->rest[k].position, 1.f));
            t.rotation = v->rest[k].rotation;
        });
    }
    registry_.remove<Vehicle>(entity);
}

VehicleInput* Scene::vehicleInput(Entity entity) {
    Vehicle* v = valid(entity) ? registry_.try_get<Vehicle>(entity) : nullptr;
    return v ? &v->input : nullptr;
}

VehicleHandle Scene::vehicle(Entity entity) const {
    const Vehicle* v = valid(entity) ? registry_.try_get<Vehicle>(entity) : nullptr;
    return v ? v->vehicle : VehicleHandle{};
}

/// From the space of `e` to that of an entity above it.
glm::mat4 Scene::matrixBelow(Entity ancestor, Entity e) const {
    glm::mat4 m(1.f);
    for (; e != ancestor && e != kNullEntity; e = registry_.get<Hierarchy>(e).parent) m = registry_.get<Transform>(e).matrix() * m;
    return m;
}

WheelDesc Scene::measureWheel(Entity vehicle, Entity wheel) const {
    WheelDesc out;
    if (!valid(vehicle) || !valid(wheel)) return out;
    Aabb box;
    std::vector<Entity> all{wheel};
    for (usize k = 0; k < all.size(); ++k) {
        const Entity e = all[k];
        for (const Entity c : children(e)) all.push_back(c);
        const MeshRenderer* mr = registry_.try_get<MeshRenderer>(e);
        const auto bounds = mr ? gpu_.meshBounds(mr->mesh) : std::nullopt;
        if (!bounds || bounds->empty()) continue;
        const glm::mat4 m = matrixBelow(vehicle, e);
        for (int c = 0; c < 8; ++c) {
            const glm::vec3 corner(c & 1 ? bounds->max.x : bounds->min.x, c & 2 ? bounds->max.y : bounds->min.y, c & 4 ? bounds->max.z : bounds->min.z);
            box.expand(glm::vec3(m * glm::vec4(corner, 1.f)));
        }
    }
    if (box.empty()) {
        out.position = glm::vec3(matrixBelow(vehicle, wheel)[3]);
        return out;
    }
    const glm::vec3 size = box.extent();
    out.position = box.center();
    out.radius = 0.5f * size.y;
    out.width = std::min(size.x, size.z);
    return out;
}

/// Before a step, once the bodies are there.
void Scene::syncVehicles() {
    for (auto [e, v] : registry_.view<Vehicle>().each()) {
        if (!physics_->valid(v.vehicle)) {
            if (v.failed) continue;
            const RigidBody* rb = registry_.try_get<RigidBody>(e);
            if (rb && !physics_->valid(rb->body)) continue; // not yet, or it has failed itself
            const auto made = physics_->createVehicle(rb ? rb->body : BodyHandle{}, v.desc);
            if (!made) {
                v.failed = true;
                log::error("Scene: no vehicle for '{}': {}", name(e), made.error().message);
                continue;
            }
            v.vehicle = *made;
            if (v.rest.empty()) { // else a second body: the wheels have turned since
                v.wheels.resize(std::min(v.wheels.size(), v.desc.wheels.size()));
                for (Entity& w : v.wheels) {
                    bool below = false;
                    if (valid(w)) {
                        for (Entity up = parent(w); up != kNullEntity && !below; up = parent(up)) below = up == e;
                    }
                    if (!below) {
                        if (w != kNullEntity) log::warn("Scene: a wheel of '{}' is not an entity below it", name(e));
                        w = kNullEntity;
                    }
                    v.rest.push_back(below ? BodyPose{glm::vec3(matrixBelow(e, w)[3]), registry_.get<Transform>(w).rotation} : BodyPose{});
                }
                v.drawn.clear();
                for (usize k = 0; k < v.rest.size(); ++k) v.drawn.push_back({v.desc.wheels[k].position, {1.f, 0.f, 0.f, 0.f}});
            }
        }
        physics_->setInput(v.vehicle, v.input);
    }
}

/// Steer, roll and spring the wheels' entities about the wheels' centers.
void Scene::poseWheels(f32 alpha) {
    for (auto [e, v] : registry_.view<Vehicle>().each()) {
        if (!physics_->valid(v.vehicle)) continue;
        const glm::vec3 scale = registry_.get<RigidBody>(e).syncedScale;
        for (usize k = 0; k < v.rest.size(); ++k) {
            const Entity w = v.wheels[k];
            if (w == kNullEntity || !valid(w)) continue;
            const BodyPose now = physics_->wheel(v.vehicle, static_cast<u32>(k), alpha).pose;
            if (now.position == v.drawn[k].position && now.rotation == v.drawn[k].rotation) continue;
            v.drawn[k] = now;
            const BodyPose& rest = v.rest[k];
            const glm::vec3 position = now.position / scale + now.rotation * (rest.position - v.desc.wheels[k].position);
            const Entity up = parent(w);
            glm::quat turned(1.f, 0.f, 0.f, 0.f); // of the entities between
            for (Entity p = up; p != e; p = parent(p)) turned = registry_.get<Transform>(p).rotation * turned;
            const glm::mat4 above = matrixBelow(e, up);
            registry_.patch<Transform>(w, [&](Transform& t) {
                t.position = up == e ? position : glm::vec3(glm::inverse(above) * glm::vec4(position, 1.f));
                t.rotation = glm::normalize(glm::inverse(turned) * now.rotation * turned * rest.rotation);
            });
        }
    }
}

BodyHandle Scene::body(Entity entity) const {
    if (!valid(entity)) return {};
    if (const RigidBody* rb = registry_.try_get<RigidBody>(entity)) return rb->body;
    if (!physics_) return {};
    const CharacterController* c = registry_.try_get<CharacterController>(entity);
    if (c && physics_->valid(c->character)) return physics_->state(c->character).body;
    return ragdollBody(entity);
}

Entity Scene::entityOf(BodyHandle handle) const {
    if (!physics_ || !physics_->valid(handle)) return kNullEntity;
    const u64 data = physics_->userData(handle);
    if ((data & ~u64{0xFFFFFFFFu}) != kEntityBit) return kNullEntity;
    const Entity e = static_cast<Entity>(static_cast<u32>(data));
    if (!valid(e)) return kNullEntity;
    return body(e) == handle || boneOf(handle) != kNullEntity ? e : kNullEntity;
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
    for (const CollisionGeometryHandle h : trackShapes_) physics_->destroyGeometry(h); // the bodies have them now
    trackShapes_.clear();
    syncVehicles();
    readyDamage();
    syncRagdolls();
    for (auto [e, c] : registry_.view<CharacterController>().each()) {
        const glm::vec3 position(registry_.get<WorldTransform>(e).matrix[3]);
        if (!physics_->valid(c.character)) {
            if (c.failed || wholeLimp(e)) continue;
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

    syncCloths(dt);
    stepRailway(dt);

    physics_->step(dt);
    physicsTime_ += dt;
    physicsStep_ = dt;
    takeDamage(dt);
    settleRagdolls(dt);
    for (const BodyHandle h : physics_->moved()) {
        const Entity e = entityOf(h);
        if (e == kNullEntity) continue;
        const RigidBody* solid = registry_.try_get<RigidBody>(e);
        if (!solid || solid->body != h) continue; // a part of a ragdoll
        const RigidBody& rb = *solid;
        // A Kinematic body that went where the entity already is needs nothing.
        const BodyPose now = physics_->pose(h);
        if (physics_->type(h) == BodyType::Kinematic && samePlace(now.position, rb.synced.position) && sameTurn(now.rotation, rb.synced.rotation)) continue;
        registry_.emplace_or_replace<BodySettling>(e);
    }
}

void Scene::applyPhysics(f32 alpha) {
    if (!physics_) return;
    physicsAlpha_ = std::clamp(alpha, 0.f, 1.f);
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
    poseWheels(alpha);
    poseRailCars(alpha);
    poseRagdolls();
}

} // namespace iroha
