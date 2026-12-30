// Scene: cars on rails, tracks and switches.

#include "iroha/core/log.hpp"
#include "iroha/physics/railway.hpp"
#include "iroha/scene/rail.hpp"
#include "iroha/scene/scene.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>

namespace iroha {

void Scene::setRailway(Railway* railway) {
    if (railway == railway_) return;
    forgetRailCars();
    railway_ = railway;
}

/// The cars leave the railway, and come back where they were with the next stepPhysics.
void Scene::forgetRailCars() {
    for (auto [e, c] : registry_.view<RailCar>().each()) {
        if (railway_ && railway_->valid(c.car)) {
            const RailCarState s = railway_->state(c.car);
            if (!s.derailed) c.place = s.place;
            railway_->removeCar(c.car);
        }
        c.car = {};
        c.failed = false;
    }
}

void Scene::onRailCarDestroyed(entt::registry& r, Entity e) {
    if (railway_) railway_->removeCar(r.get<RailCar>(e).car);
}

void Scene::onOwnMeshDestroyed(entt::registry& r, Entity e) { gpu_.destroyMesh(r.get<OwnMesh>(e).mesh); }

void Scene::setRailCar(Entity entity, const RailCarDesc& desc, const RailPosition& place, RailCarParts parts) {
    if (!valid(entity)) return;
    removeRailCar(entity);
    registry_.emplace<RailCar>(entity, RailCar{.desc = desc, .input = {}, .place = place, .parts = std::move(parts)});
}

void Scene::removeRailCar(Entity entity) {
    if (valid(entity)) registry_.remove<RailCar>(entity);
}

RailInput* Scene::railInput(Entity entity) {
    RailCar* c = valid(entity) ? registry_.try_get<RailCar>(entity) : nullptr;
    return c ? &c->input : nullptr;
}

RailCarHandle Scene::railCar(Entity entity) const {
    const RailCar* c = valid(entity) ? registry_.try_get<RailCar>(entity) : nullptr;
    return c ? c->car : RailCarHandle{};
}

Entity Scene::entityOf(RailCarHandle car) const {
    if (!car.valid()) return kNullEntity;
    for (auto [e, c] : registry_.view<RailCar>().each()) {
        if (c.car == car) return e;
    }
    return kNullEntity;
}

RailCarDesc Scene::measureRailCar(Entity car, std::span<const Entity> wheels, const glm::vec3& forward) const {
    RailCarDesc d;
    d.forward = forward;
    glm::vec3 low, high;
    if (!valid(car) || !boxBelow(car, glm::mat4(1.f), low, high)) return d;
    const auto along = [&](const glm::vec3& p) { return glm::dot(p, forward); };
    const f32 a = along(low), b = along(high);
    d.length = std::abs(b - a);
    d.middle = 0.5f * (a + b);
    d.width = glm::dot(glm::abs(glm::cross(forward, glm::vec3(0.f, 1.f, 0.f))), high - low);
    d.rail = low.y;
    std::vector<f32> at;
    for (const Entity w : wheels) {
        if (!valid(w)) continue;
        const WheelDesc seen = measureWheel(car, w);
        d.rail = at.empty() ? seen.position.y - seen.radius : std::min(d.rail, seen.position.y - seen.radius);
        d.wheelRadius = at.empty() ? seen.radius : std::max(d.wheelRadius, seen.radius);
        at.push_back(along(seen.position));
    }
    d.centerHeight = std::max(0.42f * (high.y - d.rail), 0.1f);
    if (at.empty()) {
        d.bogies = {d.middle + 0.35f * d.length, d.middle - 0.35f * d.length};
        return d;
    }
    // Axles that are close together share a bogie.
    std::sort(at.begin(), at.end(), std::greater<>());
    d.bogies.clear();
    for (usize k = 0; k < at.size();) {
        usize last = k;
        while (last + 1 < at.size() && at[last] - at[last + 1] < 3.3f * 2.f * d.wheelRadius && at[k] - at[last + 1] < 0.3f * d.length) ++last;
        d.bogies.push_back(0.5f * (at[k] + at[last]));
        k = last + 1;
    }
    return d;
}

/// How its bogies and wheels stand at rest.
void Scene::readyRailCar(Entity e, RailCar& c) {
    if (c.ready) return;
    c.ready = true;
    const auto below = [&](Entity& w, const char* what) {
        bool found = false;
        if (valid(w)) {
            for (Entity up = parent(w); up != kNullEntity && !found; up = parent(up)) found = up == e;
        }
        if (!found && w != kNullEntity) log::warn("Scene: a {} of '{}' is not an entity below it", what, name(e));
        if (!found) w = kNullEntity;
        return found;
    };
    c.parts.bogies.resize(std::min(c.parts.bogies.size(), c.desc.bogies.size()));
    for (Entity& b : c.parts.bogies) c.bogies.push_back(below(b, "bogie") ? BodyPose{glm::vec3(matrixBelow(e, b)[3]), registry_.get<Transform>(b).rotation} : BodyPose{});
    const glm::vec3 across = glm::cross(c.desc.forward, glm::vec3(0.f, 1.f, 0.f));
    for (Entity& w : c.parts.wheels) {
        RailCar::Wheel o;
        if (below(w, "wheel")) {
            const Transform& t = registry_.get<Transform>(w);
            const glm::mat4 back = glm::inverse(matrixBelow(e, parent(w)));
            o.pivot = glm::vec3(back * glm::vec4(measureWheel(e, w).position, 1.f));
            o.axis = glm::normalize(glm::vec3(back * glm::vec4(across, 0.f)));
            o.rest = {t.position, t.rotation};
        }
        c.wheels.push_back(o);
    }
}

/// Before a step, once the bodies are there; then the trains go on.
void Scene::stepRailway(f32 dt) {
    if (!railway_) return;
    for (auto [e, c] : registry_.view<RailCar>().each()) {
        if (!railway_->valid(c.car)) {
            if (c.failed) continue;
            const RigidBody* rb = registry_.try_get<RigidBody>(e);
            if (rb && !physics_->valid(rb->body)) continue; // not yet, or it has failed itself
            readyRailCar(e, c);
            const auto made = railway_->addCar(c.desc, c.place, rb ? rb->body : BodyHandle{});
            if (!made) {
                c.failed = true;
                log::error("Scene: no rail car for '{}': {}", name(e), made.error().message);
                continue;
            }
            c.car = *made;
        }
        railway_->setInput(c.car, c.input);
    }
    railway_->step(dt);

    for (auto [e, b] : registry_.view<RailBlade>().each()) {
        if (!railway_->valid(b.rail)) continue;
        const f32 want = std::find(b.closed.begin(), b.closed.end(), railway_->branch(b.rail)) != b.closed.end() ? 0.f : 1.f;
        if (b.at == want) continue;
        const f32 most = dt / std::max(b.seconds, 1e-3f);
        b.at = b.at < 0.f ? want : b.at + std::clamp(want - b.at, -most, most);
        const f32 turned = b.open * b.at * b.at * (3.f - 2.f * b.at);
        setRotation(e, glm::angleAxis(turned, b.up));
    }
}

void Scene::poseRailCars(f32 alpha) {
    if (!railway_) return;
    for (auto [e, c] : registry_.view<RailCar>().each()) {
        if (!railway_->valid(c.car)) continue;
        if (!registry_.all_of<RigidBody>(e)) placeInWorld(e, railway_->pose(c.car, alpha), true);
        const RailCarState s = railway_->state(c.car);
        if (!s.derailed) {
            glm::vec3 scale;
            (void)bodyPose(e, scale);
            for (usize k = 0; k < c.parts.bogies.size(); ++k) {
                const Entity b = c.parts.bogies[k];
                if (b == kNullEntity || !valid(b)) continue;
                const BodyPose now = railway_->bogie(c.car, static_cast<u32>(k), alpha);
                const glm::vec3 pivot = c.desc.forward * c.desc.bogies[k] + glm::vec3(0.f, c.desc.rail, 0.f);
                const glm::vec3 position = (now.position + now.rotation * (c.bogies[k].position * scale - pivot)) / scale;
                const Entity up = parent(b);
                glm::quat turned(1.f, 0.f, 0.f, 0.f);
                for (Entity p = up; p != e; p = parent(p)) turned = registry_.get<Transform>(p).rotation * turned;
                const glm::mat4 above = matrixBelow(e, up);
                registry_.patch<Transform>(b, [&](Transform& t) {
                    t.position = up == e ? position : glm::vec3(glm::inverse(above) * glm::vec4(position, 1.f));
                    t.rotation = glm::normalize(glm::inverse(turned) * now.rotation * turned * c.bogies[k].rotation);
                });
            }
        }
        const f32 angle = railway_->wheelAngle(c.car, alpha);
        if (angle == c.drawnAngle) continue;
        c.drawnAngle = angle;
        for (usize k = 0; k < c.wheels.size(); ++k) {
            const Entity w = c.parts.wheels[k];
            if (w == kNullEntity || !valid(w)) continue;
            const RailCar::Wheel& wheel = c.wheels[k];
            const glm::quat rolled = glm::angleAxis(-angle, wheel.axis);
            registry_.patch<Transform>(w, [&](Transform& t) {
                t.position = wheel.pivot + rolled * (wheel.rest.position - wheel.pivot);
                t.rotation = glm::normalize(rolled * wheel.rest.rotation);
            });
        }
    }
}

Entity Scene::createTrack(std::string_view name, TrackHandle track, const RailTrackLook& look, Entity parentEntity) {
    if (!railway_ || !railway_->valid(track)) return kNullEntity;
    const Entity root = createEntity(name, parentEntity);
    TrackMeshes made = buildTrackMeshes(*railway_, track, look.mesh);
    const auto show = [&](const MeshData& mesh, MaterialHandle material, const glm::vec3& at, bool shadow) {
        if (mesh.indices.empty()) return kNullEntity;
        const Entity e = createEntity(mesh.name, root, {.position = at});
        const auto own = gpu_.createMesh(mesh.vertices, mesh.indices, mesh.name);
        if (!own) {
            log::error("Scene: a piece of track '{}' stays invisible: {}", name, own.error().message);
            return e;
        }
        registry_.emplace<OwnMesh>(e, OwnMesh{*own});
        setMesh(e, *own, material);
        if (!shadow) registry_.patch<MeshRenderer>(e, [](MeshRenderer& r) { r.castShadows = false; });
        return e;
    };
    for (const TrackPiece& p : made.pieces) {
        (void)show(p.rails, look.rails, p.position, true);
        (void)show(p.sleepers, look.sleepers, p.position, true);
        const Entity bed = show(p.bed, look.bed, p.position, true);
        if (!look.solid || !physics_ || bed == kNullEntity) continue;
        const auto shape = physics_->createMesh(p.bed);
        if (!shape) {
            log::error("Scene: a piece of track '{}' is not solid: {}", name, shape.error().message);
            continue;
        }
        // The body keeps the shape; the handle must live until it is made.
        BodyDesc body{.shapes = {PhysicsShape::of(*shape)}};
        body.surface = look.surface;
        setRigidBody(bed, body);
        trackShapes_.push_back(*shape);
    }
    for (TrackBlade& b : made.blades) {
        const Entity e = show(b.mesh, look.rails, b.position, true);
        if (e == kNullEntity) continue;
        std::vector<u32> closed = std::move(b.also);
        closed.push_back(b.branch);
        registry_.emplace<RailBlade>(e, RailBlade{.rail = b.rail, .closed = std::move(closed), .up = b.up, .open = b.open});
    }
    return root;
}

} // namespace iroha
