#include "physics_demo.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace sandbox {

using namespace iroha;

namespace {

constexpr f32 kDeck = 1.5f; // m high
constexpr usize kMostThrown = 40;

/// Where the robot goes on its own: from the door to the stairs, over the deck, down the ramp.
constexpr std::array<glm::vec3, 9> kRound = {{{0.f, 0.f, 5.f},
                                              {0.f, 0.f, 0.f},
                                              {-3.f, 0.f, 1.f},
                                              {-6.f, 0.f, 3.f},
                                              {-10.3f, 0.f, 3.f},
                                              {-10.3f, 0.f, 6.5f},
                                              {-3.2f, 0.f, 6.5f},
                                              {-1.f, 0.f, 7.5f},
                                              {0.f, 0.f, 7.f}}};

} // namespace

PhysicsDemo::PhysicsDemo(Scene& scene, MeshHandle box, MeshHandle ball, ModelHandle robot, const glm::vec3& origin)
    : scene_(scene), box_(box), ball_(ball), origin_(origin) {
    wood_ = paint("crate wood", {0.42f, 0.26f, 0.12f}, 0.7f);
    plank_ = paint("plank", {0.55f, 0.4f, 0.22f}, 0.6f);
    brick_ = paint("brick", {0.45f, 0.14f, 0.09f}, 0.85f);
    stone_ = paint("yard stone", {0.36f, 0.36f, 0.34f}, 0.85f);
    steel_ = paint("steel", {0.55f, 0.56f, 0.58f}, 0.35f, 1.f);
    rubber_ = paint("rubber", {0.7f, 0.08f, 0.06f}, 0.45f);
    dark_ = paint("pad", {0.05f, 0.07f, 0.09f}, 0.4f);
    lit_ = paint("pad lit", {0.05f, 0.9f, 0.35f}, 0.4f);

    const auto turn = [](const glm::vec3& axis, f32 degrees) { return glm::angleAxis(glm::radians(degrees), axis); };
    const auto fixed = [&](std::string_view name, MaterialHandle m, StepSurface surface, const glm::vec3& at, const glm::vec3& size,
                           const glm::quat& rotation = {1.f, 0.f, 0.f, 0.f}) {
        return solid(name, box_, m, {.position = at, .rotation = rotation, .scale = size}, {.friction = 0.7f, .surface = surface});
    };
    const auto loose = [&](std::string_view name, MaterialHandle m, StepSurface surface, f32 density, const glm::vec3& at, const glm::vec3& size,
                           const glm::quat& rotation = {1.f, 0.f, 0.f, 0.f}) {
        return solid(name, box_, m, {.position = at, .rotation = rotation, .scale = size},
                     {.type = BodyType::Dynamic, .density = density, .friction = 0.6f, .bounce = 0.05f, .surface = surface});
    };

    fixed("yard", stone_, StepSurface::Stone, {0.f, -0.25f, 0.f}, {28.f, 0.5f, 24.f});

    // A pyramid of crates, and a wall of bricks for the wrecking ball.
    for (int row = 0; row < 5; ++row) {
        for (int k = 0; k < 5 - row; ++k) {
            loose("crate", wood_, StepSurface::Wood, 300.f, {-8.f + 0.62f * (static_cast<f32>(k) + 0.5f * static_cast<f32>(row)), 0.3f + 0.6f * static_cast<f32>(row), -6.f},
                  glm::vec3(0.6f));
        }
    }
    for (int row = 0; row < 9; ++row) {
        const int count = row % 2 ? 6 : 7;
        for (int k = 0; k < count; ++k) {
            loose("brick", brick_, StepSurface::Stone, 1800.f,
                  {4.f + 0.502f * (static_cast<f32>(k) - 0.5f * static_cast<f32>(count - 1)), 0.12f + 0.24f * static_cast<f32>(row), -4.5f}, {0.5f, 0.24f, 0.24f});
        }
    }
    // The ball hangs from a beam on a chain, drawn back.
    fixed("post", steel_, StepSurface::Metal, {1.f, 2.75f, -3.f}, {0.2f, 5.5f, 0.2f});
    fixed("post", steel_, StepSurface::Metal, {7.f, 2.75f, -3.f}, {0.2f, 5.5f, 0.2f});
    fixed("beam", steel_, StepSurface::Metal, {4.f, 5.6f, -3.f}, {6.2f, 0.2f, 0.2f});
    hook_ = {4.f, 5.5f, -3.f};
    const glm::vec3 down = glm::normalize(glm::vec3(0.f, -0.45f, 1.f));
    constexpr int kLinks = 8;
    constexpr f32 kLink = 0.46f;
    const glm::quat along = glm::quat(glm::vec3(0.f, -1.f, 0.f), down);
    for (int k = 0; k < kLinks; ++k) {
        chain_.push_back(loose("link", steel_, StepSurface::Metal, 7800.f, hook_ + down * (kLink * (static_cast<f32>(k) + 0.5f)), {0.07f, kLink - 0.02f, 0.07f},
                               along * turn({0.f, 1.f, 0.f}, 90.f * static_cast<f32>(k % 2))));
    }
    chain_.push_back(solid("wrecking ball", ball_, steel_, {.position = hook_ + down * (kLink * kLinks + 0.4f), .scale = glm::vec3(0.4f)},
                           {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(1.f)}, .mass = 400.f, .surface = StepSurface::Metal}));

    // A wall with a door that falls shut.
    fixed("wall", plank_, StepSurface::Wood, {-1.6f, 1.2f, 2.5f}, {2.f, 2.4f, 0.15f});
    fixed("wall", plank_, StepSurface::Wood, {1.6f, 1.2f, 2.5f}, {2.f, 2.4f, 0.15f});
    doorPost_ = fixed("lintel", plank_, StepSurface::Wood, {0.f, 2.5f, 2.5f}, {5.2f, 0.2f, 0.15f});
    door_ = loose("door", wood_, StepSurface::Wood, 400.f, {0.f, 1.18f, 2.5f}, {1.16f, 2.3f, 0.06f});

    // Stairs, a deck and a ramp.
    for (int k = 0; k < 6; ++k) {
        const f32 h = kDeck * static_cast<f32>(k + 1) / 7.f;
        fixed("stair", stone_, StepSurface::Stone, {-7.15f - 0.3f * static_cast<f32>(k), 0.5f * h, 3.f}, {0.3f, h, 1.8f});
    }
    fixed("deck", plank_, StepSurface::Wood, {-10.3f, kDeck - 0.1f, 4.8f}, {2.8f, 0.2f, 5.4f});
    for (const glm::vec2 at : {glm::vec2(-11.5f, 2.3f), glm::vec2(-9.1f, 7.3f), glm::vec2(-11.5f, 7.3f)})
        fixed("deck post", plank_, StepSurface::Wood, {at.x, 0.5f * (kDeck - 0.2f), at.y}, {0.2f, kDeck - 0.2f, 0.2f});
    const f32 slope = std::atan2(kDeck, 5.f), length = std::hypot(kDeck, 5.f);
    fixed("ramp", plank_, StepSurface::Wood, {-6.4f - 0.05f * std::sin(slope), 0.5f * kDeck - 0.05f * std::cos(slope), 6.5f}, {length, 0.1f, 1.8f},
          turn({0.f, 0.f, 1.f}, -glm::degrees(slope)));

    // A seesaw, a lift, balls that bounce more and less, a pad that notices who is on it.
    seesawFoot_ = fixed("seesaw foot", stone_, StepSurface::Stone, {8.f, 0.2f, 1.5f}, {0.3f, 0.4f, 0.8f});
    seesaw_ = loose("seesaw", plank_, StepSurface::Wood, 400.f, {8.f, 0.47f, 1.5f}, {4.f, 0.08f, 0.7f});
    loose("weight", steel_, StepSurface::Metal, 1500.f, {9.6f, 3.f, 1.5f}, glm::vec3(0.4f));
    loose("crate", wood_, StepSurface::Wood, 200.f, {6.5f, 0.75f, 1.5f}, glm::vec3(0.4f));
    lift_ = solid("lift", box_, steel_, {.position = {10.f, 0.1f, 6.f}, .scale = {2.f, 0.2f, 2.f}}, {.type = BodyType::Kinematic, .friction = 0.8f, .surface = StepSurface::Metal});
    loose("crate", wood_, StepSurface::Wood, 300.f, {10.f, 0.5f, 6.f}, glm::vec3(0.6f));
    for (int k = 0; k < 4; ++k) {
        const f32 r = 0.14f + 0.05f * static_cast<f32>(k);
        solid("ball", ball_, rubber_, {.position = {4.f + 0.9f * static_cast<f32>(k), 2.f + 0.5f * static_cast<f32>(k), 7.5f}, .scale = glm::vec3(r)},
              {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(1.f)}, .density = 150.f, .bounce = 0.85f - 0.2f * static_cast<f32>(k), .surface = StepSurface::Dirt});
    }
    pad_ = scene_.createEntity("pad", kNullEntity, Transform{.position = origin_ + glm::vec3(-3.f, 0.01f, 1.f), .scale = {1.2f, 0.02f, 1.2f}});
    scene_.setMesh(pad_, box_, dark_);
    scene_.setRigidBody(pad_, {.shapes = {PhysicsShape::box({0.5f, 50.f, 0.5f}, {0.f, 50.f, 0.f})}, .sensor = true}); // 2 m high

    robot_ = scene_.instantiate(robot, Transform{.position = origin_ + kRound.back()});
    scene_.setCharacter(robot_, {.radius = 0.28f, .height = 1.7f});
}

MaterialHandle PhysicsDemo::paint(std::string_view name, const glm::vec3& color, f32 roughness, f32 metallic) {
    auto m = scene_.gpu().createMaterial({.name = std::string(name), .baseColorFactor = glm::vec4(color, 1.f), .metallicFactor = metallic, .roughnessFactor = roughness});
    return m ? *m : MaterialHandle{};
}

Entity PhysicsDemo::solid(std::string_view name, MeshHandle mesh, MaterialHandle material, const Transform& at, BodyDesc desc) {
    Transform t = at;
    t.position += origin_;
    const Entity e = scene_.createEntity(name, kNullEntity, t);
    scene_.setMesh(e, mesh, material);
    scene_.setRigidBody(e, desc); // no shapes: a box around the mesh
    things_.push_back({e, t, std::move(desc)});
    return e;
}

/// Once the bodies exist, i.e. after the first step.
void PhysicsDemo::makeJoints() {
    Physics& p = *scene_.physics();
    const auto join = [&](const JointDesc& desc) {
        const auto j = p.createJoint(desc);
        if (!j) log::error("--physics: {}", j.error().message);
        return j.value_or(JointHandle{});
    };
    doorHinge_ = join({.type = JointType::Hinge, .a = scene_.body(door_), .b = scene_.body(doorPost_), .anchor = origin_ + glm::vec3(-0.59f, 1.2f, 2.5f),
                       .axis = {0.f, 1.f, 0.f}, .min = -1.9f, .max = 1.9f, .springFrequency = 4.f});
    p.setMotorTarget(doorHinge_, 0.f, 25.f, 0.35f, 0.8f); // weak enough to push open
    (void)join({.type = JointType::Hinge, .a = scene_.body(seesaw_), .b = scene_.body(seesawFoot_), .anchor = origin_ + glm::vec3(8.f, 0.42f, 1.5f),
                .axis = {0.f, 0.f, 1.f}, .min = -0.5f, .max = 0.5f, .collide = false});
    BodyHandle above;
    glm::vec3 at = origin_ + hook_;
    for (const Entity link : chain_) {
        const BodyHandle body = scene_.body(link);
        (void)join({.type = JointType::Point, .a = body, .b = above, .anchor = at});
        above = body;
        if (link != chain_.back()) at += scene_.transform(link).rotation * glm::vec3(0.f, -0.46f, 0.f);
    }
    jointed_ = true;
}

void PhysicsDemo::beforeStep(f32 dt) {
    if (!jointed_ && scene_.body(door_).valid()) makeJoints();
    time_ += dt;
    // Up to 2.5 m and down again, waiting at both ends.
    const f32 phase = std::fmod(time_, 10.f);
    const f32 up = phase < 5.f ? glm::smoothstep(1.f, 4.f, phase) : 1.f - glm::smoothstep(6.f, 9.f, phase);
    scene_.setPosition(lift_, origin_ + glm::vec3(10.f, 0.1f + 2.4f * up, 6.f));
    if (auto_) steer(dt);
    if (CharacterInput* in = scene_.characterInput(robot_)) in->velocity = wanted_;
}

/// From one point of its round to the next.
void PhysicsDemo::steer(f32 dt) {
    const glm::vec3 to = origin_ + kRound[waypoint_] - scene_.transform(robot_).position;
    const f32 distance = glm::length(glm::vec2(to.x, to.z));
    legTime_ += dt;
    if (distance < 0.3f || legTime_ > 12.f) { // or something is in the way
        waypoint_ = (waypoint_ + 1) % kRound.size();
        laps_ += waypoint_ == 0 ? 1 : 0;
        legTime_ = 0.f;
    }
    wanted_ = distance > 0.05f ? glm::vec3(to.x, 0.f, to.z) * (1.5f / distance) : glm::vec3(0.f);
}

void PhysicsDemo::afterStep(f32 dt) {
    Physics& p = *scene_.physics();
    const BodyHandle pad = scene_.body(pad_);
    bool changed = false;
    for (const Contact& c : p.contacts()) {
        if (c.a == pad || c.b == pad) {
            changed = true;
            padVisits_ += c.began ? 1 : 0;
        } else if (c.began && !c.sensor && c.speed > 1.f) {
            ++knocks_;
        }
    }
    if (changed) scene_.setMesh(pad_, box_, p.touching(pad).empty() ? dark_ : lit_);
    // It turns to where it goes, and moves its legs as fast.
    const auto* c = scene_.registry().try_get<CharacterController>(robot_);
    if (!c || !p.valid(c->character)) return;
    const CharacterState s = p.state(c->character);
    if (glm::length(wanted_) > 0.1f) {
        const f32 target = std::atan2(wanted_.x, wanted_.z);
        yaw_ += std::remainder(target - yaw_, glm::two_pi<f32>()) * (1.f - std::exp(-10.f * dt));
        scene_.setRotation(robot_, glm::angleAxis(yaw_, glm::vec3(0.f, 1.f, 0.f)));
    }
    const glm::vec3 own = s.velocity - s.groundVelocity;
    const f32 speed = glm::length(glm::vec2(own.x, own.z));
    const std::string_view clip = speed < 0.2f ? "idle" : speed < 2.5f ? "walk" : "run";
    if (clip != clip_ && scene_.playAnimation(robot_, clip, {.fade = 0.2f, .matchPhase = true})) clip_ = clip;
}

void PhysicsDemo::update(Input& input, const glm::mat4& camera) {
    glm::vec2 keys(0.f);
    if (input.isKeyDown(Key::Up)) keys.y += 1.f;
    if (input.isKeyDown(Key::Down)) keys.y -= 1.f;
    if (input.isKeyDown(Key::Right)) keys.x += 1.f;
    if (input.isKeyDown(Key::Left)) keys.x -= 1.f;
    const bool jump = input.wasKeyPressed(Key::Space);
    if (keys != glm::vec2(0.f) || jump) auto_ = false;
    if (!auto_) {
        // As the camera sees it.
        const glm::vec3 right = glm::normalize(glm::vec3(camera[0].x, 0.f, camera[0].z) + glm::vec3(1e-6f, 0.f, 0.f));
        const glm::vec3 ahead(right.z, 0.f, -right.x);
        const f32 speed = input.isKeyDown(Key::RightShift) ? 4.f : 1.6f;
        wanted_ = keys != glm::vec2(0.f) ? glm::normalize(right * keys.x + ahead * keys.y) * speed : glm::vec3(0.f);
        CharacterInput* in = scene_.characterInput(robot_);
        if (in && jump) in->jump = 4.5f;
        const auto* c = scene_.registry().try_get<CharacterController>(robot_);
        if (c && scene_.physics()->valid(c->character) && input.wasKeyPressed(Key::X)) {
            const bool ducked = scene_.physics()->state(c->character).height < 1.5f;
            (void)scene_.physics()->setHeight(c->character, ducked ? 1.7f : 0.9f);
        }
    }
    if (input.wasKeyPressed(Key::B)) shoot(camera);
}

void PhysicsDemo::shoot(const glm::mat4& camera) {
    if (thrown_.size() >= kMostThrown) {
        scene_.destroyEntity(thrown_.front());
        thrown_.erase(thrown_.begin());
    }
    const glm::vec3 ahead = -glm::normalize(glm::vec3(camera[2]));
    const Entity e = scene_.createEntity("thrown ball", kNullEntity, Transform{.position = glm::vec3(camera[3]) + 0.5f * ahead, .scale = glm::vec3(0.15f)});
    scene_.setMesh(e, ball_, rubber_);
    scene_.setRigidBody(e, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(1.f)}, .velocity = 14.f * ahead, .mass = 6.f, .bounce = 0.4f,
                            .continuous = true, .surface = StepSurface::Dirt});
    thrown_.push_back(e);
}

void PhysicsDemo::reset() {
    for (const Entity e : thrown_) scene_.destroyEntity(e);
    thrown_.clear();
    for (const Thing& t : things_) {
        if (t.desc.type != BodyType::Dynamic || !scene_.valid(t.entity)) continue;
        scene_.setTransform(t.entity, t.start);
        scene_.setRigidBody(t.entity, t.desc); // a new body, at rest; its joints go with the old one
    }
    jointed_ = false;
    scene_.setPosition(robot_, origin_ + kRound.back());
    waypoint_ = 0;
    legTime_ = 0.f;
    auto_ = true;
}

void PhysicsDemo::walk(WorldSounds& sounds) const {
    const auto* c = scene_.registry().try_get<CharacterController>(robot_);
    if (!c || !scene_.physics()->valid(c->character)) return;
    const CharacterState s = scene_.physics()->state(c->character);
    sounds.walk(1, {.position = s.position, .surface = s.surface, .onGround = s.onGround});
}

void PhysicsDemo::report() const {
    const PhysicsStats s = scene_.physics()->stats();
    const glm::vec3 at = scene_.transform(robot_).position - origin_;
    log::info("Physics: {:.1f} s, {} bodies ({} moving), {} joints, {} touching pairs, {} knocks, {} visits to the pad; the robot is at {:.1f}, {:.2f}, {:.1f}, {} rounds; {:.2f} ms",
              time_, s.bodies, s.active, s.joints, s.touching, knocks_, padVisits_, at.x, at.y, at.z, laps_, s.stepMs);
}

void PhysicsDemo::gui(const glm::mat4& camera) {
    Physics& p = *scene_.physics();
    const PhysicsStats s = p.stats();
    ImGui::Text("%u bodies, %u moving, %u pairs, %u joints: %.2f ms", s.bodies, s.active, s.touching, s.joints, static_cast<f64>(s.stepMs));
    ImGui::TextWrapped("Arrows: walk (right Shift: run), Space: jump, X: duck, B: throw a ball");
    if (ImGui::Button("throw a ball")) shoot(camera);
    ImGui::SameLine();
    if (ImGui::Button("start over")) reset();
    ImGui::SameLine();
    if (ImGui::Button("blast")) {
        // From the middle of what the camera looks at.
        const glm::vec3 from(camera[3]), ahead = -glm::normalize(glm::vec3(camera[2]));
        const auto hit = p.raycast(from, ahead, 60.f);
        const glm::vec3 middle = (hit ? hit->position : from + 10.f * ahead) - glm::vec3(0.f, 0.5f, 0.f);
        for (const BodyHandle b : p.overlap(PhysicsShape::ball(4.f), {.position = middle})) {
            if (p.type(b) != BodyType::Dynamic) continue;
            const glm::vec3 away = p.centerOfMass(b) - middle;
            const f32 far_ = std::max(glm::length(away), 0.3f);
            p.addImpulse(b, away / far_ * std::min(p.mass(b), 200.f) * 9.f / (1.f + 0.4f * far_ * far_));
        }
    }
    ImGui::Checkbox("the robot walks on its own", &auto_);
    f32 gravity = -p.gravity().y;
    if (ImGui::SliderFloat("gravity (m/s²)", &gravity, 0.f, 20.f, "%.1f")) {
        p.setGravity({0.f, -gravity, 0.f});
        for (const Thing& t : things_) p.wake(scene_.body(t.entity));
    }
    ImGui::Checkbox("outlines of what collides", &outlines_);
    if (!outlines_) return;
    std::vector<PhysicsLine> lines;
    p.debugLines(lines, glm::vec3(camera[3]), 30.f, 20000);
    const ImVec2 size = ImGui::GetIO().DisplaySize;
    const SceneView view = scene_.view(size.x / std::max(size.y, 1.f));
    const glm::mat4 toClip = view.proj * view.view;
    ImDrawList* draw = ImGui::GetBackgroundDrawList();
    for (const PhysicsLine& l : lines) {
        glm::vec4 a = toClip * glm::vec4(l.a, 1.f), b = toClip * glm::vec4(l.b, 1.f);
        constexpr f32 kInFront = 0.05f;
        if (a.w < kInFront && b.w < kInFront) continue;
        if (a.w < kInFront) a = glm::mix(a, b, (kInFront - a.w) / (b.w - a.w));
        if (b.w < kInFront) b = glm::mix(b, a, (kInFront - b.w) / (a.w - b.w));
        const auto pixel = [&](const glm::vec4& c) { return ImVec2((c.x / c.w * 0.5f + 0.5f) * size.x, (c.y / c.w * 0.5f + 0.5f) * size.y); };
        draw->AddLine(pixel(a), pixel(b), ImGui::GetColorU32(ImVec4(l.color.r, l.color.g, l.color.b, 0.7f)));
    }
}

} // namespace sandbox
