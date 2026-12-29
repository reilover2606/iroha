// Scene: what crashes do to entities with a Damage.

#include "dents.hpp"
#include "iroha/core/log.hpp"
#include "iroha/physics/physics.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/render/ground_effects.hpp"
#include "iroha/scene/components.hpp"
#include "iroha/scene/scene.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/quaternion.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>

namespace iroha {

namespace {

constexpr f32 kDentPerSpeed = 0.034f; ///< meters per m/s against a wall: half a meter at 55 km/h

f32 smooth(f32 a, f32 b, f32 x) {
    const f32 t = std::clamp((x - a) / (b - a), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

glm::mat4 pose(const glm::vec3& at, const glm::quat& turn) { return glm::translate(glm::mat4(1.f), at) * glm::mat4_cast(turn); }

} // namespace

void Scene::setDamage(Entity entity, DamageDesc desc) {
    if (!valid(entity)) return;
    removeDamage(entity);
    registry_.emplace<Damage>(entity, Damage{.desc = std::move(desc)});
}

void Scene::removeDamage(Entity entity) {
    if (!valid(entity) || !registry_.all_of<Damage>(entity)) return;
    repair(entity);
    registry_.remove<Damage>(entity);
}

const Damage* Scene::damage(Entity entity) const { return valid(entity) ? registry_.try_get<Damage>(entity) : nullptr; }

void Scene::setDentable(Entity entity, std::shared_ptr<const MeshData> mesh) {
    if (!valid(entity)) return;
    undent(entity);
    registry_.remove<Dentable>(entity);
    if (mesh) registry_.emplace<Dentable>(entity, Dentable{.mesh = std::move(mesh)});
}

u32 Scene::setDentable(Entity root, const ModelData& model) {
    if (!valid(root)) return 0;
    std::vector<std::shared_ptr<const MeshData>> copies(model.meshes.size());
    u32 count = 0;
    for (const NodeData& node : model.nodes) {
        for (usize k = 0; k < node.meshes.size(); ++k) {
            const u32 index = node.meshes[k];
            const MeshData& from = model.meshes[index];
            if (!from.skin.empty() || !from.morphTargets.empty()) continue;
            const std::string wanted = k == 0 ? node.name : node.name + "#" + std::to_string(k); // as instantiate names them
            std::vector<Entity> stack{root};
            while (!stack.empty()) {
                const Entity e = stack.back();
                stack.pop_back();
                if (name(e) == wanted && registry_.all_of<MeshRenderer>(e) && !registry_.all_of<Dentable>(e)) {
                    if (!copies[index]) {
                        auto copy = std::make_shared<MeshData>();
                        copy->name = from.name;
                        copy->vertices = from.vertices;
                        copy->indices = from.indices;
                        copies[index] = std::move(copy);
                    }
                    setDentable(e, copies[index]);
                    ++count;
                    break;
                }
                const auto& below = children(e);
                stack.insert(stack.end(), below.begin(), below.end());
            }
        }
    }
    return count;
}

void Scene::onDamageDestroyed(entt::registry& r, Entity e) {
    if (physics_) physics_->watchBlows(r.get<Damage>(e).watched, false);
}

void Scene::onDentableDestroyed(entt::registry& r, Entity e) { gpu_.destroyMesh(r.get<Dentable>(e).own); }

/// Draw the mesh as it was.
void Scene::undent(Entity e) {
    Dentable* d = registry_.try_get<Dentable>(e);
    if (!d || !d->own.valid()) return;
    if (const MeshRenderer* m = registry_.try_get<MeshRenderer>(e); m && m->mesh == d->own)
        registry_.patch<MeshRenderer>(e, [&](MeshRenderer& r) { r.mesh = d->whole; });
    gpu_.destroyMesh(d->own);
    d->own = {};
    d->dented.reset();
    d->changed = false;
}

/// The box around all meshes of `e` and below it, seen from a space that `to` leads to from that of `e`.
bool Scene::boxBelow(Entity e, const glm::mat4& to, glm::vec3& low, glm::vec3& high) const {
    low = glm::vec3(1e30f);
    high = glm::vec3(-1e30f);
    std::vector<std::pair<Entity, glm::mat4>> stack{{e, to}};
    while (!stack.empty()) {
        const auto [at, m] = stack.back();
        stack.pop_back();
        for (const Entity c : children(at)) stack.emplace_back(c, m * registry_.get<Transform>(c).matrix());
        const MeshRenderer* mesh = registry_.try_get<MeshRenderer>(at);
        const std::optional<Aabb> box = mesh ? gpu_.meshBounds(mesh->mesh) : std::nullopt;
        if (!box) continue;
        for (int k = 0; k < 8; ++k) {
            const glm::vec3 p(m * glm::vec4(k & 1 ? box->max.x : box->min.x, k & 2 ? box->max.y : box->min.y, k & 4 ? box->max.z : box->min.z, 1.f));
            low = glm::min(low, p);
            high = glm::max(high, p);
        }
    }
    return high.x >= low.x;
}

void Scene::forgetDamage() {
    damageEvents_.erase(damageEvents_.begin(), damageEvents_.begin() + static_cast<std::ptrdiff_t>(damageSeen_));
    damageStep_ -= std::min(damageStep_, damageSeen_);
    damageStepEnd_ -= std::min(damageStepEnd_, damageSeen_);
    damageSeen_ = 0;
}

/// Before a step, once the bodies and vehicles are there.
void Scene::readyDamage() {
    forgetDamage();
    for (auto [e, d] : registry_.view<Damage>().each()) {
        const RigidBody* rb = registry_.try_get<RigidBody>(e);
        const BodyHandle body = rb ? rb->body : BodyHandle{};
        if (!physics_->valid(body)) continue;
        const Vehicle* v = registry_.try_get<Vehicle>(e);
        if (!d.ready) {
            d.ready = true;
            const glm::mat4 meters = glm::scale(glm::mat4(1.f), rb->syncedScale);
            const auto remember = [&](Entity part) {
                Damage::Part p;
                if (part == kNullEntity || !valid(part)) {
                    p.lost = p.gone = true;
                    return p;
                }
                const Transform& t = registry_.get<Transform>(part);
                p.parent = parent(part);
                p.position = t.position;
                p.rotation = t.rotation;
                p.scale = t.scale;
                p.rest = meters * matrixBelow(e, part);
                return p;
            };
            for (const DamagePart& p : d.desc.parts) d.parts.push_back(remember(p.entity));
            if (v) {
                for (usize k = 0; k < v->desc.wheels.size(); ++k) {
                    const Entity w = k < v->wheels.size() ? v->wheels[k] : kNullEntity;
                    d.wheelEntities.push_back(w);
                    d.wheels.push_back(remember(w));
                    d.wheels.back().lost = d.wheels.back().gone = false; // it is there, shown or not
                }
                d.condition.wheels.resize(v->desc.wheels.size());
            }
        }
        if (body != d.watched) {
            d.watched = body;
            physics_->watchBlows(body, true);
            d.velocity = physics_->velocity(body);
        }
        if (v && physics_->valid(v->vehicle) && v->vehicle != d.told) {
            d.told = v->vehicle;
            physics_->setCondition(d.told, d.condition);
        }
    }
}

/// In the entity's space in meters.
glm::vec3 Scene::enginePlace(Entity e) const {
    const Damage& d = registry_.get<Damage>(e);
    const RigidBody& rb = registry_.get<RigidBody>(e);
    const Vehicle* v = registry_.try_get<Vehicle>(e);
    if (d.desc.engine != glm::vec3(0.f) || !v) return d.desc.engine * rb.syncedScale;
    f32 front = 0.f, height = 0.f;
    for (const PhysicsShape& s : rb.desc.shapes) {
        front = std::max(front, glm::dot(s.position, v->desc.forward) + std::abs(glm::dot(s.halfExtents, v->desc.forward)));
        height = height == 0.f ? s.position.y : std::min(height, s.position.y);
    }
    return (v->desc.forward * (0.7f * front) + glm::vec3(0.f, height, 0.f)) * rb.syncedScale;
}

/// It falls off as a body of its own.
void Scene::loseDamagePart(Entity e, Entity part, Damage::Part& state, const BodyDesc& desc) {
    state.lost = true;
    if (part == kNullEntity || !valid(part)) return;
    const BodyHandle from = registry_.get<RigidBody>(e).body;
    const BodyPose now = physics_->pose(from);
    glm::vec3 scale;
    (void)bodyPose(e, scale);
    const glm::mat4 world = pose(now.position, now.rotation) * glm::scale(glm::mat4(1.f), scale) * matrixBelow(e, part);
    setParent(part, kNullEntity);
    setWorldMatrix(part, world);
    BodyDesc body = desc;
    body.type = BodyType::Dynamic;
    if (body.shapes.empty()) {
        glm::vec3 low, high;
        if (!boxBelow(part, glm::mat4(1.f), low, high)) return;
        const glm::vec3 size = glm::max(glm::abs(registry_.get<Transform>(part).scale), glm::vec3(1e-4f));
        body.shapes = {PhysicsShape::box(glm::max(0.5f * (high - low), 0.015f / size), 0.5f * (low + high))};
    }
    body.velocity = physics_->velocityAt(from, glm::vec3(world[3]));
    body.angularVelocity = physics_->angularVelocity(from);
    setRigidBody(part, body);
    syncRigidBody(part, 0.f);
    physics_->setCollide(registry_.get<RigidBody>(part).body, from, false); // it begins inside
}

void Scene::hitDamage(Entity entity, const glm::vec3& point, const glm::vec3& into, f32 depth, f32 radius) {
    if (!physics_ || !damage(entity) || !damage(entity)->ready || !(depth > 0.f) || glm::length(into) < 1e-4f) return;
    const BodyPose at = physics_->pose(body(entity));
    const glm::quat back = glm::inverse(at.rotation);
    strikeDamage(entity, back * (point - at.position), back * glm::normalize(into), depth, std::max(radius, 0.05f), StepSurface::Stone);
}

/// `at` and `into` in the entity's space in meters.
void Scene::strikeDamage(Entity e, const glm::vec3& at, const glm::vec3& into, f32 depth, f32 radius, StepSurface surface) {
    Damage& d = registry_.get<Damage>(e);
    const RigidBody rb = registry_.get<RigidBody>(e); // a copy: parts that fall off get some, too
    const BodyPose now = physics_->pose(rb.body);
    const glm::mat4 meters = glm::scale(glm::mat4(1.f), rb.syncedScale);
    const f32 reach = std::max(0.22f, 1.1f * radius) + 1.3f * depth;
    d.taken += depth;
    const auto tell = [&](DamageEvent::Kind kind, Entity part, const glm::vec3& where, f32 strength) {
        const glm::vec3 p = now.position + now.rotation * where;
        damageEvents_.push_back({.kind = kind, .entity = e, .part = part, .position = p, .normal = now.rotation * into, .velocity = physics_->velocityAt(rb.body, p),
                                 .strength = strength, .surface = surface});
    };
    tell(DamageEvent::Kind::Blow, kNullEntity, at, depth);
    /// How near a box is, 1 = it is hit, 0 = out of reach.
    const auto nearness = [&](const glm::vec3& low, const glm::vec3& high) {
        return 1.f - smooth(0.15f * reach, reach, glm::distance(at, glm::clamp(at, low, high)));
    };

    // -- The surface.
    std::vector<Entity> wheels = d.wheelEntities;
    std::vector<Entity> stack{e};
    while (!stack.empty()) {
        const Entity part = stack.back();
        stack.pop_back();
        if (std::ranges::find(wheels, part) != wheels.end()) continue;
        const auto glass = std::ranges::find_if(d.desc.parts, [&](const DamagePart& p) { return p.kind == DamagePartKind::Glass && p.entity == part; });
        if (glass != d.desc.parts.end()) continue;
        for (const Entity c : children(part)) stack.push_back(c);
        Dentable* bends = registry_.try_get<Dentable>(part);
        const MeshRenderer* mesh = registry_.try_get<MeshRenderer>(part);
        if (!bends || !mesh || !bends->mesh) continue;
        const glm::mat4 to = meters * matrixBelow(e, part);
        const std::optional<Aabb> box = gpu_.meshBounds(mesh->mesh);
        if (!box) continue;
        glm::vec3 low(1e30f), high(-1e30f);
        for (int k = 0; k < 8; ++k) {
            const glm::vec3 p(to * glm::vec4(k & 1 ? box->max.x : box->min.x, k & 2 ? box->max.y : box->min.y, k & 4 ? box->max.z : box->min.z, 1.f));
            low = glm::min(low, p);
            high = glm::max(high, p);
        }
        if (glm::distance(at, glm::clamp(at, low, high)) > reach) continue;
        if (!bends->dented) {
            bends->dented = std::make_shared<DentMesh>(makeDentMesh(*bends->mesh, to, d.desc.detail));
            const auto own = gpu_.createDynamicMesh(bends->dented->rest, bends->dented->indices, "dented " + bends->mesh->name);
            if (!own) {
                log::error("Scene: '{}' cannot be dented: {}", name(part), own.error().message);
                bends->mesh = nullptr;
                continue;
            }
            bends->own = *own;
            bends->whole = mesh->mesh;
            registry_.patch<MeshRenderer>(part, [&](MeshRenderer& m) { m.mesh = bends->own; });
        }
        bends->changed |= dent(*bends->dented, to, {.at = at, .into = into, .depth = depth, .radius = reach, .most = d.desc.maxDent});
    }

    // -- What is attached.
    for (usize k = 0; k < d.parts.size(); ++k) {
        Damage::Part& p = d.parts[k];
        const DamagePart& how = d.desc.parts[k];
        if (p.lost || !valid(how.entity)) continue;
        glm::vec3 low, high;
        if (!boxBelow(how.entity, meters * matrixBelow(e, how.entity), low, high)) continue;
        const f32 hit = depth * nearness(low, high) / std::max(how.toughness, 1e-3f);
        if (hit <= 0.f) continue;
        const glm::vec3 middle = 0.5f * (low + high);
        if (how.kind == DamagePartKind::Glass) {
            p.taken += hit / 0.05f;
            if (p.taken < 1.f) continue;
            p.lost = p.gone = true;
            for (std::vector<Entity> all{how.entity}; !all.empty();) {
                const Entity x = all.back();
                all.pop_back();
                for (const Entity c : children(x)) all.push_back(c);
                if (registry_.all_of<MeshRenderer>(x)) registry_.patch<MeshRenderer>(x, [](MeshRenderer& m) { m.visible = false; });
            }
            tell(DamageEvent::Kind::GlassBroke, how.entity, middle, glm::distance(low, high));
            continue;
        }
        p.taken += hit / 0.22f;
        if (p.taken >= 1.f) {
            tell(DamageEvent::Kind::PartLost, how.entity, middle, depth);
            loseDamagePart(e, how.entity, p, {.mass = std::max(how.mass, 0.1f), .friction = 0.4f, .surface = StepSurface::Metal});
        } else if (p.taken >= 0.5f && !p.loose) {
            p.loose = true;
            tell(DamageEvent::Kind::PartLoose, how.entity, middle, depth);
        }
    }
    if (VehicleLights* lights = vehicleLights(e)) {
        for (u32 k = 0; k < lights->lamps.size(); ++k) {
            VehicleLamp& lamp = lights->lamps[k];
            if (lamp.broken) continue;
            glm::vec3 low = lamp.position * rb.syncedScale, high = low;
            if (lamp.entity != kNullEntity) {
                if (!valid(lamp.entity) || !boxBelow(lamp.entity, meters * matrixBelow(e, lamp.entity), low, high)) continue;
            }
            if (depth * nearness(low, high) < 0.05f) continue;
            lamp.broken = true;
            d.brokenLamps.push_back(k);
            tell(DamageEvent::Kind::LampBroke, lamp.entity, 0.5f * (low + high), 0.2f);
        }
    }

    // -- What makes it go.
    Vehicle* v = registry_.try_get<Vehicle>(e);
    if (!v) return;
    const VehicleCondition before = d.condition;
    bool changed = false;
    for (usize k = 0; d.desc.wheels && k < d.wheels.size(); ++k) {
        Damage::Part& p = d.wheels[k];
        const WheelDesc& w = v->desc.wheels[k];
        if (p.lost) continue;
        const glm::vec3 hub = w.position * rb.syncedScale;
        const f32 tire = w.radius * rb.syncedScale.y;
        const f32 hit = depth * (1.f - smooth(1.1f * tire, 1.1f * tire + reach, glm::distance(at, hub)));
        if (hit <= 0.f) continue;
        p.taken += hit / 0.45f;
        changed = true;
        WheelCondition& c = d.condition.wheels[k];
        const Entity shown = d.wheelEntities[k];
        // Pushed at from ahead it turns outward, from behind inward: the far end gives way.
        const f32 right = glm::dot(hub, glm::cross(v->desc.forward, glm::vec3(0.f, 1.f, 0.f))) > 0.f ? 1.f : -1.f;
        const bool ahead = glm::dot(at - hub, v->desc.forward) > 0.f;
        if (p.taken >= 0.25f) {
            if (c.bent == 0.f) tell(DamageEvent::Kind::WheelBent, shown, hub, depth);
            c.bent = right * (ahead ? 1.f : -1.f) * std::min(0.35f * (p.taken - 0.2f), 0.3f);
        }
        if (p.taken >= 0.6f && c.air > 0.f) {
            c.air = 0.f;
            tell(DamageEvent::Kind::TireBurst, shown, hub, depth);
        }
        if (p.taken >= 1.f) {
            c.lost = true;
            tell(DamageEvent::Kind::WheelLost, shown, hub, depth);
            if (k < v->wheels.size()) v->wheels[k] = kNullEntity;
            BodyDesc body{.mass = std::max(w.mass, 1.f), .friction = 0.8f, .surface = StepSurface::Dirt};
            if (shown != kNullEntity && valid(shown)) {
                // Round, about what is its axle in its own space.
                const glm::mat3 turn(matrixBelow(e, shown));
                const f32 size = std::max(glm::length(turn[0]), 1e-4f);
                PhysicsShape round = PhysicsShape::cylinder(w.radius / size, 0.5f * w.width / size);
                round.rotation = glm::rotation(glm::vec3(0.f, 1.f, 0.f), glm::normalize(glm::transpose(turn) * glm::cross(v->desc.forward, glm::vec3(0.f, 1.f, 0.f))));
                body.shapes = {round};
            }
            loseDamagePart(e, shown, p, body);
            v = registry_.try_get<Vehicle>(e);
        }
    }
    if (d.desc.engineRadius > 0.f) {
        const glm::vec3 engine = enginePlace(e);
        const f32 hit = depth * (1.f - smooth(0.3f * d.desc.engineRadius, d.desc.engineRadius + 0.5f * reach, glm::distance(at, engine)));
        if (hit > 0.f) {
            d.engineTaken += hit;
            const f32 power = 1.f - smooth(0.12f, 0.9f, d.engineTaken);
            d.condition.engine = power < 0.08f ? 0.f : power;
            changed = true;
            if (d.condition.engine == 0.f && before.engine > 0.f) tell(DamageEvent::Kind::EngineDied, kNullEntity, engine, 1.f);
        }
    }
    if (changed && physics_->valid(v->vehicle)) physics_->setCondition(v->vehicle, d.condition);
}

/// After a step.
void Scene::takeDamage(f32 dt) {
    struct Struck {
        Entity entity;
        Blow blow;
    };
    std::vector<Struck> blows;
    for (const Blow& i : physics_->blows()) {
        const Entity e = entityOf(i.body);
        if (e != kNullEntity && registry_.all_of<Damage, RigidBody>(e)) blows.push_back({e, i});
    }
    for (const auto& [e, i] : blows) {
        const Damage& d = registry_.get<Damage>(e);
        const BodyPose then = physics_->pose(i.body, 0.f); // the places are of the step's beginning
        const glm::quat back = glm::inverse(then.rotation);
        const f32 body = std::max(physics_->mass(i.body), 1.f);
        // A light thing gives way: only what it takes to stop it counts.
        const f32 felt = i.speed * std::sqrt(std::min(i.mass / body, 1.f));
        const f32 depth = std::min(kDentPerSpeed * (felt - d.desc.yield) / std::max(d.desc.toughness, 1e-3f), 1.f);
        if (depth > 0.004f) {
            strikeDamage(e, back * (i.position - then.position), back * i.normal, depth, i.radius, i.surface);
        } else if (const f32 slides = glm::length(i.slide); slides > 1.5f) {
            damageEvents_.push_back({.kind = DamageEvent::Kind::Scrape, .entity = e, .position = i.position, .normal = i.normal, .velocity = i.slide,
                                     .strength = slides, .surface = i.surface});
        }
    }

    // Loose parts swing by what the body does; those that fell off long ago go.
    std::vector<std::pair<Entity, usize>> torn;
    for (auto [e, d] : registry_.view<Damage>().each()) {
        const RigidBody* rb = registry_.try_get<RigidBody>(e);
        if (!d.ready || !rb || !physics_->valid(rb->body)) continue;
        const glm::vec3 velocity = physics_->velocity(rb->body), gained = (velocity - d.velocity) / dt;
        d.velocity = velocity;
        for (std::vector<Damage::Part>* list : {&d.parts, &d.wheels}) {
            for (usize k = 0; k < list->size(); ++k) {
                Damage::Part& p = (*list)[k];
                if (!p.lost || p.gone || d.desc.lostLife <= 0.f) continue;
                p.lostFor += dt;
                if (p.lostFor < d.desc.lostLife) continue;
                p.gone = true;
                const Entity part = list == &d.parts ? d.desc.parts[k].entity : d.wheelEntities[k];
                if (!valid(part)) continue;
                removeRigidBody(part);
                std::vector<Entity> all{part};
                for (usize n = 0; n < all.size(); ++n) {
                    for (const Entity c : children(all[n])) all.push_back(c);
                    if (registry_.all_of<MeshRenderer>(all[n])) registry_.patch<MeshRenderer>(all[n], [](MeshRenderer& m) { m.visible = false; });
                }
            }
        }
        const glm::quat turn = physics_->pose(rb->body).rotation;
        const glm::vec3 pull = glm::inverse(turn) * (physics_->gravity() - glm::clamp(gained, glm::vec3(-60.f), glm::vec3(60.f)) - 0.02f * glm::length(velocity) * velocity);
        for (usize k = 0; k < d.parts.size(); ++k) {
            Damage::Part& p = d.parts[k];
            const DamagePart& how = d.desc.parts[k];
            if (!p.loose || p.lost || !valid(how.entity) || glm::length(how.axis) < 1e-4f || how.opens <= 0.f) continue;
            const glm::vec3 axis = glm::normalize(how.axis);
            glm::vec3 low, high;
            if (!boxBelow(how.entity, p.rest, low, high)) continue;
            glm::vec3 arm = 0.5f * (low + high) - how.hinge;
            arm -= axis * glm::dot(arm, axis);
            const f32 length2 = std::max(glm::dot(arm, arm), 1e-3f);
            const f32 before = p.angle;
            const glm::vec3 out = glm::angleAxis(p.angle, axis) * arm;
            p.spin += dt * 0.75f * glm::dot(axis, glm::cross(out, pull)) / length2;
            p.spin *= std::exp(-1.2f * dt);
            p.angle += p.spin * dt;
            if (p.angle < 0.f || p.angle > how.opens) {
                p.angle = std::clamp(p.angle, 0.f, how.opens);
                p.taken += 0.004f * std::max(std::abs(p.spin) - 4.f, 0.f); // it bangs until it has had enough
                p.spin *= -0.3f;
                if (std::abs(p.spin) < 0.2f) p.spin = 0.f;
            }
            if (p.taken >= 1.f) torn.emplace_back(e, k);
            if (std::abs(p.angle - before) < 1e-5f) continue;
            const glm::mat4 swung = glm::translate(glm::mat4(1.f), how.hinge) * glm::mat4_cast(glm::angleAxis(p.angle, axis)) * glm::translate(glm::mat4(1.f), -how.hinge) * p.rest;
            const Entity up = parent(how.entity);
            const glm::mat4 above = glm::scale(glm::mat4(1.f), rb->syncedScale) * (up == e || up == kNullEntity ? glm::mat4(1.f) : matrixBelow(e, up));
            setTransform(how.entity, Transform::fromMatrix(glm::inverse(above) * swung));
        }
    }
    for (const auto& [e, k] : torn) {
        Damage& d = registry_.get<Damage>(e);
        const Entity part = d.desc.parts[k].entity;
        damageEvents_.push_back({.kind = DamageEvent::Kind::PartLost, .entity = e, .part = part, .position = worldPosition(part),
                                 .velocity = physics_->velocity(registry_.get<RigidBody>(e).body)});
        loseDamagePart(e, part, d.parts[k], {.mass = std::max(d.desc.parts[k].mass, 0.1f), .friction = 0.4f, .surface = StepSurface::Metal});
    }
    damageStep_ = damageStepEnd_;
    damageStepEnd_ = damageEvents_.size();
}

void Scene::repair(Entity entity) {
    if (!valid(entity) || !registry_.all_of<Damage>(entity)) return;
    const Damage was = registry_.get<Damage>(entity);
    const auto back = [&](Entity part, const Damage::Part& p) {
        if (part == kNullEntity || !valid(part) || !(p.lost || p.loose)) return;
        if (p.lost) {
            removeRigidBody(part);
            if (valid(p.parent)) setParent(part, p.parent);
            std::vector<Entity> all{part};
            for (usize n = 0; n < all.size(); ++n) {
                for (const Entity c : children(all[n])) all.push_back(c);
                if (p.gone && registry_.all_of<MeshRenderer>(all[n])) registry_.patch<MeshRenderer>(all[n], [](MeshRenderer& m) { m.visible = true; });
            }
        }
        setTransform(part, {.position = p.position, .rotation = p.rotation, .scale = p.scale});
    };
    for (usize k = 0; k < was.parts.size(); ++k) back(was.desc.parts[k].entity, was.parts[k]);
    for (usize k = 0; k < was.wheels.size(); ++k) back(was.wheelEntities[k], was.wheels[k]);
    if (Vehicle* v = registry_.try_get<Vehicle>(entity)) {
        for (usize k = 0; k < was.wheels.size() && k < v->wheels.size(); ++k) {
            if (!was.wheels[k].lost) continue;
            v->wheels[k] = was.wheelEntities[k];
            v->drawn[k] = {v->desc.wheels[k].position, {1.f, 0.f, 0.f, 0.f}};
        }
        if (physics_) physics_->setCondition(v->vehicle, {});
    }
    if (VehicleLights* lights = vehicleLights(entity)) {
        for (const u32 k : was.brokenLamps) {
            if (k < lights->lamps.size()) lights->lamps[k].broken = false;
        }
    }
    std::vector<Entity> stack{entity};
    while (!stack.empty()) {
        const Entity e = stack.back();
        stack.pop_back();
        for (const Entity c : children(e)) stack.push_back(c);
        undent(e);
    }
    Damage& d = registry_.get<Damage>(entity);
    d = Damage{.desc = was.desc};
    d.condition.wheels.resize(was.condition.wheels.size());
    d.watched = was.watched;
    d.velocity = was.velocity;
}

void Scene::showDamage(GroundEffects& effects, f32 dt) const {
    using Kind = DamageEvent::Kind;
    for (const DamageEvent& e : damageEvents_) {
        const bool hard = e.surface == StepSurface::Stone || e.surface == StepSurface::Metal || e.surface == StepSurface::Gravel;
        GroundPuff p{.kind = PuffKind::Stones, .position = e.position, .velocity = 0.6f * e.velocity, .spread = 2.5f, .radius = 0.022f}; // bits as large as that
        switch (e.kind) {
        case Kind::Blow:
            if (hard) {
                p.kind = PuffKind::Sparks;
                p.color = {1.f, 0.6f, 0.25f};
                p.count = std::min(300.f * e.strength, 80.f);
                p.spread = 4.f;
                p.radius = 0.014f;
                effects.puff(p);
                p.kind = PuffKind::Stones;
                p.spread = 2.5f;
                p.radius = 0.022f;
            }
            p.color = glm::vec3(0.12f);
            p.count = std::min(120.f * e.strength, 40.f);
            break;
        case Kind::Scrape: // about one a step for each place
            if (!hard) continue;
            p.kind = PuffKind::Sparks;
            p.color = {1.f, 0.6f, 0.25f};
            p.velocity = 0.7f * e.velocity + 1.5f * e.normal;
            p.spread = 1.5f;
            p.count = std::min(0.5f * e.strength, 6.f);
            p.radius = 0.012f;
            break;
        case Kind::GlassBroke:
            p.color = glm::vec3(0.75f, 0.85f, 0.85f);
            p.count = std::clamp(90.f * e.strength, 20.f, 160.f);
            p.radius = 0.018f;
            p.spread = 1.5f + e.strength;
            break;
        case Kind::LampBroke:
            p.color = glm::vec3(0.75f, 0.85f, 0.85f);
            p.count = 18.f;
            break;
        case Kind::PartLoose:
        case Kind::PartLost:
        case Kind::WheelLost:
            p.color = glm::vec3(0.08f);
            p.count = 14.f;
            break;
        case Kind::TireBurst:
            p.kind = PuffKind::Dust;
            p.color = glm::vec3(0.5f);
            p.count = 12.f;
            p.radius = 0.15f;
            break;
        case Kind::EngineDied:
            p.kind = PuffKind::Smoke;
            p.color = glm::vec3(0.85f);
            p.count = 40.f;
            p.radius = 0.35f;
            break;
        case Kind::WheelBent: continue;
        }
        effects.puff(p);
    }
    // White steam at first, then dark smoke.
    if (!physics_ || dt <= 0.f) return;
    for (const auto [e, d] : registry_.view<Damage>().each()) {
        const RigidBody* rb = registry_.try_get<RigidBody>(e);
        if (d.condition.engine > 0.75f || !rb || !physics_->valid(rb->body)) continue;
        const f32 bad = 1.f - d.condition.engine;
        const BodyPose at = physics_->pose(rb->body);
        const glm::vec3 place = at.position + at.rotation * (enginePlace(e) + glm::vec3(0.f, 0.25f, 0.f)), way = physics_->velocityAt(rb->body, place);
        effects.puff({.kind = PuffKind::Smoke, .position = place, .path = way * dt, .velocity = 0.3f * way + glm::vec3(0.f, 0.9f, 0.f), .spread = 0.35f, .radius = 0.25f,
                      .color = glm::mix(glm::vec3(0.8f), glm::vec3(0.06f), smooth(0.5f, 1.f, bad)), .opacity = 0.15f + 0.3f * bad, .count = (4.f + 22.f * bad) * dt, .duration = dt});
    }
}

/// Once the meshes' instances are there.
void Scene::drawDents() {
    for (auto [e, d, m] : registry_.view<Dentable, MeshRenderer>().each()) {
        if (!d.changed || !m.instance.valid() || m.mesh != d.own) continue;
        d.changed = false;
        gpu_.setVertices(m.instance, d.dented->positions, d.dented->normals, d.dented->tangents);
    }
}

} // namespace iroha
