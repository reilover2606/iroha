// Scene: the lamps of vehicles.

#include "iroha/physics/physics.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/scene/components.hpp"
#include "iroha/scene/scene.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

namespace iroha {

namespace {

constexpr f32 kDim = 0.12f; ///< a tail lamp that does not brake

struct Usual {
    glm::vec3 color;
    f32 glow, intensity, inner, outer; ///< radians
};

Usual usual(VehicleLampKind kind) {
    switch (kind) {
        case VehicleLampKind::Head: return {{1.f, 0.93f, 0.82f}, 14.f, 4000.f, 0.06f, 0.5f};
        case VehicleLampKind::Tail: return {{1.f, 0.03f, 0.02f}, 5.f, 12.f, 0.3f, 1.2f};
        case VehicleLampKind::Reverse: return {{1.f, 0.97f, 0.92f}, 6.f, 60.f, 0.3f, 1.1f};
        default: return {{1.f, 0.36f, 0.02f}, 5.f, 15.f, 0.3f, 1.3f};
    }
}

glm::vec3 colorOf(const VehicleLamp& l) { return l.color.x < 0.f ? usual(l.kind).color : l.color; }

} // namespace

void Scene::setVehicleLights(Entity vehicle, std::vector<VehicleLamp> lamps) {
    if (!valid(vehicle)) return;
    removeVehicleLights(vehicle);
    registry_.emplace<VehicleLights>(vehicle, VehicleLights{.lamps = std::move(lamps)});
}

void Scene::removeVehicleLights(Entity vehicle) {
    VehicleLights* l = vehicleLights(vehicle);
    if (!l) return;
    for (const VehicleLights::Glowing& g : l->glowing) {
        const MeshRenderer* m = valid(g.entity) ? registry_.try_get<MeshRenderer>(g.entity) : nullptr;
        if (m && (m->material == g.dim || m->material == g.lit)) registry_.patch<MeshRenderer>(g.entity, [&](MeshRenderer& r) { r.material = g.off; });
    }
    const std::vector<Entity> beams = l->beams;
    registry_.remove<VehicleLights>(vehicle);
    for (const Entity b : beams) {
        if (b != kNullEntity && valid(b)) destroyEntity(b);
    }
}

VehicleLights* Scene::vehicleLights(Entity vehicle) { return valid(vehicle) ? registry_.try_get<VehicleLights>(vehicle) : nullptr; }

/// The materials are the scene's own; the beams go with the entities they hang from.
void Scene::onVehicleLightsDestroyed(entt::registry& r, Entity e) {
    for (const VehicleLights::Glowing& g : r.get<VehicleLights>(e).glowing) {
        gpu_.destroyMaterial(g.dim);
        gpu_.destroyMaterial(g.lit);
    }
}

void Scene::makeVehicleLights(Entity e, VehicleLights& l) {
    l.made = true;
    l.levels.assign(l.lamps.size(), 0.f);
    const Vehicle* v = registry_.try_get<Vehicle>(e);
    const glm::mat4 body = worldMatrix(e);
    const glm::vec3 up = glm::normalize(glm::vec3(body[1])), forward = glm::normalize(glm::mat3(body) * (v ? v->desc.forward : glm::vec3(0.f, 0.f, -1.f)));
    std::vector<Entity> beams(l.lamps.size(), kNullEntity);
    std::vector<VehicleLights::Glowing> glowing;
    const std::vector<VehicleLamp> lamps = l.lamps; // making entities may move the component
    for (usize k = 0; k < lamps.size(); ++k) {
        const VehicleLamp& lamp = lamps[k];
        const Usual as = usual(lamp.kind);
        const glm::vec3 color = colorOf(lamp);
        glm::vec3 low(1e30f), high(-1e30f);
        std::vector<Entity> all;
        if (lamp.entity != kNullEntity && valid(lamp.entity)) all.push_back(lamp.entity);
        for (usize n = 0; n < all.size(); ++n) {
            for (const Entity c : children(all[n])) all.push_back(c);
            const MeshRenderer* m = registry_.try_get<MeshRenderer>(all[n]);
            if (!m) continue;
            const std::optional<Aabb> bounds = gpu_.meshBounds(m->mesh);
            if (!bounds) continue;
            const Aabb& box = *bounds;
            const glm::mat4 world = worldMatrix(all[n]);
            for (int c = 0; c < 8; ++c) {
                const glm::vec3 p(world * glm::vec4(c & 1 ? box.max.x : box.min.x, c & 2 ? box.max.y : box.min.y, c & 4 ? box.max.z : box.min.z, 1.f));
                low = glm::min(low, p);
                high = glm::max(high, p);
            }
            Material look = gpu_.material(m->material) ? *gpu_.material(m->material) : Material{};
            VehicleLights::Glowing g{.entity = all[n], .off = m->material, .dim = {}, .lit = {}, .lamp = static_cast<u32>(k)};
            look.emissiveTexture = look.baseColorTexture; // the pattern of its glass, if it has one
            look.emissiveFactor = color;
            const f32 glow = lamp.glow < 0.f ? as.glow : lamp.glow;
            look.emissiveStrength = glow;
            if (const auto made = gpu_.createMaterial(look)) g.lit = *made;
            look.emissiveStrength = kDim * glow;
            if (const auto made = gpu_.createMaterial(look)) g.dim = *made;
            glowing.push_back(g);
        }
        const f32 candela = lamp.intensity < 0.f ? as.intensity : lamp.intensity;
        if (candela <= 0.f) continue;
        const bool seen = high.x >= low.x;
        const glm::vec3 at = seen ? 0.5f * (low + high) : lamp.entity != kNullEntity && valid(lamp.entity) ? worldPosition(lamp.entity) : glm::vec3(body * glm::vec4(lamp.position, 1.f));
        const bool front = lamp.kind == VehicleLampKind::Head ||
                           (lamp.kind != VehicleLampKind::Tail && lamp.kind != VehicleLampKind::Reverse && glm::dot(at - glm::vec3(body[3]), forward) > 0.f);
        const glm::vec3 ahead = glm::normalize((front ? forward : -forward) - up * (lamp.kind == VehicleLampKind::Head ? 0.035f : 0.12f));
        const glm::vec3 side = glm::normalize(glm::cross(ahead, up));
        // In front of its own glass, which would shade it.
        const glm::vec3 from = at + ahead * (seen ? 0.5f * glm::dot(glm::abs(ahead), high - low) + 0.03f : 0.f);
        const Entity beam = createLight("beam", {.type = LightType::Spot, .color = color, .intensity = 0.f, .innerConeAngle = as.inner, .outerConeAngle = as.outer,
                                                 .castShadows = lamp.castShadows},
                                        {}, lamp.entity != kNullEntity && valid(lamp.entity) ? lamp.entity : e);
        setWorldMatrix(beam, glm::mat4(glm::vec4(side, 0.f), glm::vec4(glm::cross(side, ahead), 0.f), glm::vec4(-ahead, 0.f), glm::vec4(from, 1.f)));
        beams[k] = beam;
    }
    VehicleLights& now = registry_.get<VehicleLights>(e);
    now.beams = std::move(beams);
    now.glowing = std::move(glowing);
}

void Scene::lightVehicles() {
    std::vector<Entity> fresh;
    for (auto [e, l] : registry_.view<VehicleLights>().each()) {
        if (!l.made) fresh.push_back(e);
    }
    for (const Entity e : fresh) makeVehicleLights(e, registry_.get<VehicleLights>(e));
    const bool blink = std::fmod(drawnTime(), 0.7) < 0.38;
    for (auto [e, l] : registry_.view<VehicleLights>().each()) {
        const Vehicle* v = registry_.try_get<Vehicle>(e);
        const bool drives = v && physics_ && physics_->valid(v->vehicle);
        const VehicleState s = drives ? physics_->state(v->vehicle) : VehicleState{};
        // The brake that holds a parked vehicle is not one the driver steps on.
        const bool brakes = drives && s.brake > 0.05f && (v->input.brake > 0.f || std::abs(s.speed) > 0.5f);
        l.levels.resize(l.lamps.size(), 0.f);
        for (usize k = 0; k < l.lamps.size(); ++k) {
            const VehicleLamp& lamp = l.lamps[k];
            f32 level = 0.f;
            switch (lamp.kind) {
                case VehicleLampKind::Head: level = l.on ? (l.highBeam ? 2.f : 1.f) : 0.f; break;
                case VehicleLampKind::Tail: level = brakes ? 1.f : l.on ? kDim : 0.f; break;
                case VehicleLampKind::Reverse: level = drives && s.gear < 0 ? 1.f : 0.f; break;
                case VehicleLampKind::Left:
                    level = blink && (l.indicator == VehicleIndicator::Left || l.indicator == VehicleIndicator::Hazard) ? 1.f : 0.f;
                    break;
                case VehicleLampKind::Right:
                    level = blink && (l.indicator == VehicleIndicator::Right || l.indicator == VehicleIndicator::Hazard) ? 1.f : 0.f;
                    break;
            }
            if (lamp.broken) level = 0.f;
            if (level == l.levels[k]) continue;
            l.levels[k] = level;
            const f32 candela = lamp.intensity < 0.f ? usual(lamp.kind).intensity : lamp.intensity;
            if (k < l.beams.size() && l.beams[k] != kNullEntity && valid(l.beams[k]))
                registry_.patch<Light>(l.beams[k], [&](Light& light) { light.intensity = candela * level; });
            for (const VehicleLights::Glowing& g : l.glowing) {
                if (g.lamp != k || !valid(g.entity)) continue;
                const MeshRenderer* m = registry_.try_get<MeshRenderer>(g.entity);
                if (!m || (m->material != g.off && m->material != g.dim && m->material != g.lit)) continue; // it has another by now
                registry_.patch<MeshRenderer>(g.entity, [&](MeshRenderer& r) { r.material = level <= 0.f ? g.off : level < 0.5f ? g.dim : g.lit; });
            }
        }
    }
}

} // namespace iroha
