#include "iroha/physics/water_physics.hpp"

#include "iroha/render/ocean.hpp"
#include "iroha/render/shallow_water.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

namespace iroha {

namespace {

constexpr usize kMostBodies = 64; // of a ShallowWater

/// The body as the water sees it: one ball, box or capsule.
WaterBody describe(const Physics& physics, BodyHandle body) {
    const Aabb box = physics.localBounds(body);
    const BodyPose pose = physics.pose(body);
    const glm::vec3 half = 0.5f * box.extent();
    WaterBody out;
    out.shape = WaterBodyShape::Box;
    out.halfExtents = half;
    out.velocity = physics.velocity(body);
    out.transform = glm::translate(glm::mat4(1.f), pose.position) * glm::mat4_cast(pose.rotation) * glm::translate(glm::mat4(1.f), box.center());
    const auto shapes = physics.shapes(body);
    const bool walker = physics.characterOf(body).valid();
    if (!walker && (shapes.size() != 1 || std::abs(shapes[0].rotation.w) < 0.99999f)) return out;
    const PhysicsShapeType type = walker ? PhysicsShapeType::Capsule : shapes[0].type;
    if (type == PhysicsShapeType::Ball) {
        out.shape = WaterBodyShape::Ball;
    } else if (type == PhysicsShapeType::Capsule || (type == PhysicsShapeType::Cylinder && half.y > 1.5f * half.x)) {
        out.shape = WaterBodyShape::Capsule;
        out.halfExtents = {half.x, std::max(half.y - half.x, 0.f), 0.f};
    }
    return out;
}

u64 keyOf(BodyHandle h) { return static_cast<u64>(h.generation) << 32 | h.index; }

} // namespace

struct WaterPhysics::Impl {
    struct Swimmer {
        BodyHandle body;
        u32 id = 0;          ///< in the ShallowWater
        f32 surface = 0.f;   ///< where the water was when it last mattered
        f32 depth = 0.f;
        glm::vec3 current{0.f};
        bool seen = false;
    };
    using Swimmers = std::unordered_map<u64, Swimmer>;
    Physics& physics;
    std::unordered_map<const ShallowWater*, Swimmers> waters;
    std::unordered_map<u64, Swimmer> atSea;
};

WaterPhysics::WaterPhysics(Physics& physics) : impl_(std::make_unique<Impl>(physics)) {}
WaterPhysics::~WaterPhysics() = default;

void WaterPhysics::couple(ShallowWater& water, const glm::mat4& transform, f32 dt) {
    Physics& physics = impl_->physics;
    auto& swimmers = impl_->waters[&water];
    for (auto& [key, s] : swimmers) s.seen = false;

    // Everything that moves over the domain.
    const glm::vec2 half = 0.5f * water.size();
    Aabb domain = Aabb{{-half.x, 0.f, -half.y}, {half.x, 0.f, half.y}}.transformed(transform);
    domain.min.y -= 1000.f;
    domain.max.y += 1000.f;
    struct Candidate {
        BodyHandle body;
        f32 bottom;
        bool known;
    };
    std::vector<Candidate> candidates;
    for (const BodyHandle h : physics.bodiesIn(domain)) {
        if (physics.type(h) == BodyType::Static) continue;
        candidates.push_back({h, physics.bounds(h).min.y, swimmers.contains(keyOf(h))});
    }
    if (candidates.size() > kMostBodies) {
        // The lowest; who is in already stays unless another is clearly lower.
        std::ranges::sort(candidates, {}, [](const Candidate& c) { return c.bottom - (c.known ? 0.5f : 0.f); });
        candidates.resize(kMostBodies);
        std::erase_if(swimmers, [&](auto& s) {
            const bool stays = std::ranges::any_of(candidates, [&](const Candidate& c) { return c.body == s.second.body; });
            if (!stays) water.removeBody(s.second.id);
            return !stays;
        });
    }

    for (const Candidate& c : candidates) {
        const WaterBody body = describe(physics, c.body);
        const auto [it, added] = swimmers.try_emplace(keyOf(c.body));
        Impl::Swimmer& s = it->second;
        s.seen = true;
        if (added) {
            s.body = c.body;
            s.id = water.addBody(body);
            continue;
        }
        water.updateBody(s.id, body);
        const WaterBodyState w = water.body(s.id);
        s.depth = 0.f;
        s.current = w.valid && w.wet ? w.flow : glm::vec3(0.f);
        if (!w.valid || !w.wet) continue;
        s.depth = std::max(w.surface - c.bottom, 0.f);
        if (physics.type(c.body) != BodyType::Dynamic) continue;
        if (!physics.active(c.body)) { // asleep: until the water rises, falls or begins to flow
            const f32 flow = glm::length(w.flow);
            if (std::abs(w.surface - s.surface) < 0.02f && (s.depth <= 0.f || flow < 0.15f)) continue;
            physics.wake(c.body);
        }
        s.surface = w.surface;
        // The state is a few frames old, so only the water is taken from it, not the force.
        const glm::vec3 center(body.transform[3]);
        physics.applyBuoyancy(c.body,
                              {.point = {center.x, w.surface, center.z},
                               .velocity = w.flow,
                               .density = settings.density,
                               .linearDrag = settings.linearDrag,
                               .angularDrag = settings.angularDrag},
                              dt);
    }
    std::erase_if(swimmers, [&](auto& s) {
        if (!s.second.seen) water.removeBody(s.second.id);
        return !s.second.seen;
    });
}

void WaterPhysics::couple(const Ocean& ocean, f32 dt) {
    Physics& physics = impl_->physics;
    impl_->atSea.clear();
    const f32 level = ocean.level();
    constexpr f32 kFar = 1e5f;
    for (const BodyHandle h : physics.bodiesIn({{-kFar, -kFar, -kFar}, {kFar, level, kFar}})) {
        if (physics.type(h) == BodyType::Static) continue;
        const glm::vec3 center = physics.centerOfMass(h);
        if (const auto shore = ocean.shoreAt({center.x, center.z}); shore && !shore->reached) continue; // a dry basin
        Impl::Swimmer& s = impl_->atSea[keyOf(h)];
        s.body = h;
        s.depth = std::max(level - physics.bounds(h).min.y, 0.f);
        if (physics.type(h) != BodyType::Dynamic || !physics.active(h)) continue;
        physics.applyBuoyancy(h,
                              {.point = {center.x, level, center.z},
                               .density = settings.density,
                               .linearDrag = settings.linearDrag,
                               .angularDrag = settings.angularDrag},
                              dt);
    }
}

void WaterPhysics::release(ShallowWater& water) {
    const auto it = impl_->waters.find(&water);
    if (it == impl_->waters.end()) return;
    for (const auto& [key, s] : it->second) water.removeBody(s.id);
    impl_->waters.erase(it);
}

f32 WaterPhysics::depth(BodyHandle body) const {
    f32 deepest = 0.f;
    for (const auto& [water, swimmers] : impl_->waters) {
        if (const auto it = swimmers.find(keyOf(body)); it != swimmers.end()) deepest = std::max(deepest, it->second.depth);
    }
    if (const auto it = impl_->atSea.find(keyOf(body)); it != impl_->atSea.end()) deepest = std::max(deepest, it->second.depth);
    return deepest;
}

glm::vec3 WaterPhysics::current(BodyHandle body) const {
    for (const auto& [water, swimmers] : impl_->waters) {
        if (const auto it = swimmers.find(keyOf(body)); it != swimmers.end() && it->second.depth > 0.f) return it->second.current;
    }
    return glm::vec3(0.f);
}

u32 WaterPhysics::bodyCount() const {
    usize n = 0;
    for (const auto& [water, swimmers] : impl_->waters) n += swimmers.size();
    return static_cast<u32>(n);
}

} // namespace iroha
