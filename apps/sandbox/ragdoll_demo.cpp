#include "ragdoll_demo.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace sandbox {

using namespace iroha;

namespace {

constexpr f32 kTop = 2.f;    // m, of the stairs
constexpr int kSteps = 10;
constexpr f32 kTread = 0.32f;
constexpr usize kMostThrown = 24;
const glm::vec3 kGun(0.f, 1.6f, 7.5f);

} // namespace

RagdollDemo::RagdollDemo(Scene& scene, MeshHandle box, MeshHandle ball, ModelHandle robot, const glm::vec3& origin)
    : scene_(scene), box_(box), ball_(ball), origin_(origin) {
    stone_ = paint("stage stone", {0.36f, 0.36f, 0.34f}, 0.85f);
    wood_ = paint("stage wood", {0.55f, 0.4f, 0.22f}, 0.6f);
    steel_ = paint("stage steel", {0.55f, 0.56f, 0.58f}, 0.35f, 1.f);
    rubber_ = paint("stage rubber", {0.7f, 0.08f, 0.06f}, 0.45f);
    fixed(stone_, StepSurface::Stone, {0.f, -0.25f, 0.f}, {22.f, 0.5f, 18.f});
    // Stairs up from the front to a landing, and down again at its side.
    for (int k = 0; k < kSteps; ++k) {
        const f32 h = kTop * static_cast<f32>(k + 1) / static_cast<f32>(kSteps + 1), along = kTread * static_cast<f32>(k);
        fixed(stone_, StepSurface::Stone, {-7.f, 0.5f * h, -1.5f - along}, {2.4f, h, kTread});
        fixed(stone_, StepSurface::Stone, {-1.f - along, 0.5f * h, -6.1f}, {kTread, h, 2.4f});
    }
    const f32 back = 1.5f + kTread * (static_cast<f32>(kSteps) - 0.5f), side = 1.f + kTread * (static_cast<f32>(kSteps) - 0.5f);
    fixed(wood_, StepSurface::Wood, {0.5f * (-8.2f - side), kTop - 0.1f, 0.5f * (-back - 7.3f)}, {8.2f - side, 0.2f, 7.3f - back});
    // A bar to hang from.
    for (const f32 x : {4.6f, 7.4f}) fixed(steel_, StepSurface::Metal, {x, 1.4f, -4.f}, {0.12f, 2.8f, 0.12f});
    fixed(steel_, StepSurface::Metal, {6.f, 2.76f, -4.f}, {2.9f, 0.08f, 0.08f});

    const auto person = [&](const glm::vec3& at, f32 yaw) {
        const Entity e = scene_.instantiate(robot, Transform{.position = origin_ + at, .rotation = glm::angleAxis(yaw, glm::vec3(0.f, 1.f, 0.f))});
        scene_.setRagdoll(e);
        return e;
    };
    const auto walker = [&](std::vector<glm::vec3> round, bool stairs) {
        Walker w{.entity = person(round[0], 0.f), .round = std::move(round), .next = 1, .stairs = stairs};
        scene_.setCharacter(w.entity, {.radius = 0.28f, .height = 1.7f});
        walkers_.push_back(std::move(w));
    };
    walker({{-3.f, 0.f, 3.f}, {3.f, 0.f, 3.f}, {3.f, 0.f, 0.f}, {-3.f, 0.f, 0.f}}, false);
    walker({{3.f, 0.f, -1.f}, {-2.f, 0.f, -2.f}, {-2.f, 0.f, 1.5f}, {4.f, 0.f, 1.5f}}, false);
    walker({{-7.f, 0.f, 1.5f}, {-7.f, kTop, -6.1f}, {-4.7f, kTop, -6.1f}, {1.5f, 0.f, -6.1f}, {2.f, 0.f, -3.5f}, {-4.f, 0.f, 0.f}}, true);
    hanging_ = person({6.f, 0.95f, -4.f}, 0.f);
    numb_ = person({6.f, 0.f, 1.f}, -0.6f);
    scene_.playAnimation(numb_, "wave");
}

MaterialHandle RagdollDemo::paint(std::string_view name, const glm::vec3& color, f32 roughness, f32 metallic) {
    auto m = scene_.gpu().createMaterial({.name = std::string(name), .baseColorFactor = glm::vec4(color, 1.f), .metallicFactor = metallic, .roughnessFactor = roughness});
    return m ? *m : MaterialHandle{};
}

void RagdollDemo::fixed(MaterialHandle material, StepSurface surface, const glm::vec3& at, const glm::vec3& size) {
    const Entity e = scene_.createEntity("stage", kNullEntity, Transform{.position = origin_ + at, .scale = size});
    scene_.setMesh(e, box_, material);
    scene_.setRigidBody(e, {.friction = 0.7f, .surface = surface});
}

/// The arms up to the bar, then limp, with a joint for each hand.
void RagdollDemo::hang() {
    hung_ = true;
    Physics& p = *scene_.physics();
    std::vector<Entity> all{hanging_}, hands;
    for (usize k = 0; k < all.size(); ++k) {
        for (const Entity c : scene_.children(all[k])) all.push_back(c);
        const std::string_view name = scene_.name(all[k]);
        if (name.starts_with("arm")) scene_.setRotation(all[k], glm::angleAxis(glm::radians(name.ends_with("L") ? 178.f : -178.f), glm::vec3(0.f, 0.f, 1.f)));
        if (name.starts_with("forearm")) hands.push_back(all[k]);
    }
    if (!scene_.goLimp(hanging_)) return;
    for (const Entity hand : hands) {
        const BodyHandle b = scene_.ragdollBody(hanging_, scene_.name(hand));
        const glm::vec3 grip = p.pose(b).position + p.pose(b).rotation * glm::vec3(0.f, -0.27f, 0.f);
        (void)p.createJoint({.type = JointType::Point, .a = b, .anchor = grip});
    }
    p.addImpulse(scene_.ragdollBody(hanging_), {4.f, 0.f, 25.f});
    (void)scene_.goLimp(numb_, {.bone = "arm.R"});
}

void RagdollDemo::fall(Walker& w, const glm::vec3& push) {
    if (scene_.ragdollState(w.entity).whole) return;
    ++falls_;
    w.down = 0.f;
    (void)scene_.goLimp(w.entity, {.muscles = muscles_, .velocity = push});
}

void RagdollDemo::knockAll() {
    for (Walker& w : walkers_) {
        fall(w, {0.f, 1.f, 0.f});
        scene_.physics()->addImpulse(scene_.ragdollBody(w.entity, "head"), {60.f * std::sin(7.f * time_ + w.yaw), 20.f, 60.f * std::cos(7.f * time_ + w.yaw)});
    }
}

void RagdollDemo::shoot(const glm::vec3& from, const glm::vec3& velocity) {
    if (thrown_.size() >= kMostThrown) {
        scene_.destroyEntity(thrown_.front());
        thrown_.erase(thrown_.begin());
    }
    const Entity e = scene_.createEntity("stage ball", kNullEntity, Transform{.position = from, .scale = glm::vec3(0.16f)});
    scene_.setMesh(e, ball_, rubber_);
    scene_.setRigidBody(e, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(1.f)}, .velocity = velocity, .mass = 7.f, .bounce = 0.4f,
                            .angularDamping = 0.6f, .continuous = true, .surface = StepSurface::Dirt});
    thrown_.push_back(e);
}

void RagdollDemo::beforeStep(f32 dt) {
    time_ += dt;
    if (shoots_ && time_ > nextShot_) {
        nextShot_ = time_ + 3.5f;
        const Walker& w = walkers_[target_++ % 2];
        const glm::vec3 to = scene_.worldPosition(w.entity) + glm::vec3(0.f, 1.2f, 0.f), from = origin_ + kGun;
        if (!scene_.ragdollState(w.entity).limp) { // where it will be, and above, for the way down
            const CharacterInput* in = scene_.characterInput(w.entity);
            const f32 flight = glm::distance(to, from) / 13.f;
            shoot(from, (to + (in ? in->velocity : glm::vec3(0.f)) * flight - from) / flight + glm::vec3(0.f, 0.5f * 9.81f * flight, 0.f));
        }
    }
    for (Walker& w : walkers_) {
        CharacterInput* in = scene_.characterInput(w.entity);
        const RagdollState s = scene_.ragdollState(w.entity);
        if (s.whole) {
            w.down += dt;
            if ((s.still > 0.8f || w.down > 9.f) && scene_.recover(w.entity, 0.9f)) {
                ++rises_;
                w.yaw = std::atan2(s.facing.x, s.facing.z);
                w.clip = {};
                w.legTime = 0.f;
            }
        }
        const glm::vec3 to = origin_ + w.round[w.next] - scene_.worldPosition(w.entity);
        const f32 distance = glm::length(glm::vec2(to.x, to.z));
        w.legTime += dt;
        if (!s.whole && (distance < 0.3f || w.legTime > 14.f)) {
            w.next = (w.next + 1) % w.round.size();
            w.legTime = 0.f;
        }
        // The first step down, taken for level ground.
        if (w.stairs && w.next == 3 && !s.limp && to.x < 5.5f && to.x > 4.5f && scene_.worldPosition(w.entity).y > origin_.y + kTop - 0.3f) fall(w, {1.2f, 0.4f, 0.f});
        if (in) in->velocity = s.whole || s.recovering || distance < 0.05f ? glm::vec3(0.f) : glm::vec3(to.x, 0.f, to.z) * (1.4f / distance);
    }
}

void RagdollDemo::afterStep(f32 dt) {
    Physics& p = *scene_.physics();
    if (!hung_) hang();
    for (const Contact& c : p.contacts()) {
        if (!c.began || c.speed < 3.f) continue;
        for (const auto& [ball, other] : {std::pair{c.a, c.b}, std::pair{c.b, c.a}}) {
            if (std::ranges::find(thrown_, scene_.entityOf(ball)) == thrown_.end()) continue;
            const auto w = std::ranges::find(walkers_, scene_.entityOf(other), &Walker::entity);
            if (w == walkers_.end() || scene_.ragdollState(w->entity).whole) continue;
            // It met the capsule: the part of the body that is closest gets the blow.
            const glm::vec3 blow = glm::normalize(scene_.worldPosition(w->entity) + glm::vec3(0.f, 1.f, 0.f) - (origin_ + kGun)) * std::min(6.f * c.speed, 90.f);
            fall(*w, {});
            BodyHandle nearest;
            f32 least = 1e9f;
            for (const BodyHandle b : scene_.ragdollBodies(w->entity)) {
                if (const f32 d = glm::distance(p.centerOfMass(b), c.position); d < least) least = d, nearest = b;
            }
            p.addImpulse(nearest, blow, c.position);
        }
    }
    for (Walker& w : walkers_) {
        const auto* c = scene_.registry().try_get<CharacterController>(w.entity);
        const bool walks = c && p.valid(c->character) && glm::length(c->input.velocity) > 0.1f;
        if (walks) {
            w.yaw += std::remainder(std::atan2(c->input.velocity.x, c->input.velocity.z) - w.yaw, glm::two_pi<f32>()) * (1.f - std::exp(-8.f * dt));
            scene_.setRotation(w.entity, glm::angleAxis(w.yaw, glm::vec3(0.f, 1.f, 0.f)));
        }
        const std::string_view clip = walks ? "walk" : "idle";
        if (clip != w.clip && scene_.playAnimation(w.entity, clip, {.fade = 0.25f, .matchPhase = true})) w.clip = clip;
    }
}

void RagdollDemo::update(Input& input, const glm::mat4& camera) {
    if (input.wasKeyPressed(Key::V)) shoot(glm::vec3(camera[3]) - 0.5f * glm::vec3(camera[2]), -14.f * glm::normalize(glm::vec3(camera[2])));
    if (input.wasKeyPressed(Key::K)) knockAll();
}

void RagdollDemo::gui(const glm::mat4& camera) {
    ImGui::TextWrapped("V: throw a ball, K: knock them down. %u falls, %u up again", falls_, rises_);
    if (ImGui::Button("ball")) shoot(glm::vec3(camera[3]) - 0.5f * glm::vec3(camera[2]), -14.f * glm::normalize(glm::vec3(camera[2])));
    ImGui::SameLine();
    if (ImGui::Button("knock down")) knockAll();
    ImGui::SameLine();
    ImGui::Checkbox("the gun shoots", &shoots_);
    if (ImGui::SliderFloat("muscles", &muscles_, 0.f, 1.5f, "%.2f")) {
        for (const Walker& w : walkers_) scene_.registry().get<Ragdoll>(w.entity).muscles = muscles_;
    }
}

void RagdollDemo::report() const {
    const PhysicsStats s = scene_.physics()->stats();
    log::info("Ragdolls: {:.1f} s, {} falls, {} up again, {} bodies ({} moving), {:.2f} ms a step", time_, falls_, rises_, s.bodies, s.active, s.stepMs);
}

} // namespace sandbox
