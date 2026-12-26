#include "cloth_demo.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace sandbox {

using namespace iroha;

namespace {

constexpr usize kMostThrown = 12;
constexpr f32 kDoor = -1.f;                     // z of the curtain
const glm::vec3 kCartStart(-8.f, 0.31f, -6.5f); // it sails toward +X
const glm::quat kLaid = glm::angleAxis(-glm::half_pi<f32>(), glm::vec3(1.f, 0.f, 0.f)); // a sheet, facing up

} // namespace

ClothDemo::ClothDemo(Scene& scene, MeshHandle box, MeshHandle ball, ModelHandle robot, const glm::vec3& origin)
    : scene_(scene), box_(box), ball_(ball), origin_(origin) {
    stone_ = paint("cloth stone", {0.4f, 0.4f, 0.38f}, 0.85f);
    wood_ = paint("cloth wood", {0.42f, 0.28f, 0.15f}, 0.6f);
    steel_ = paint("cloth steel", {0.55f, 0.56f, 0.58f}, 0.4f);
    rubber_ = paint("cloth ball", {0.75f, 0.3f, 0.05f}, 0.4f);
    fixed(stone_, {0.f, -0.25f, 0.f}, {24.f, 0.5f, 18.f});

    // A flag of 3 x 2 m.
    fixed(steel_, {-7.f, 3.5f, -3.f}, {0.08f, 7.f, 0.08f});
    ClothDesc d{.fabric = ClothFabric::nylon()};
    for (u32 row = 0; row <= 20; ++row) d.pins.push_back({row * 31});
    flag_ = hang("flag", {3.f, 2.f}, {30, 20}, d, {0.7f, 0.03f, 0.04f}, {.position = {-5.45f, 6.9f, -3.f}});

    // Washing: pegged at four places, which a gale tears off.
    for (const f32 x : {-9.f, -4.f}) fixed(wood_, {x, 1.1f, 2.5f}, {0.1f, 2.2f, 0.1f});
    fixed(steel_, {-6.5f, 2.15f, 2.5f}, {5.f, 0.015f, 0.015f});
    const std::vector<glm::vec3> colors{{0.75f, 0.73f, 0.68f}, {0.12f, 0.3f, 0.55f}, {0.8f, 0.6f, 0.12f}};
    for (usize k = 0; k < colors.size(); ++k) {
        d = ClothDesc{.fabric = ClothFabric::cotton(), .wind = 0.5f}; // near the ground
        for (const u32 peg : {0u, 7u, 14u, 21u}) d.pins.push_back({.vertex = peg, .breakForce = 40.f});
        (void)hang("washing", {1.3f, 1.1f + 0.2f * static_cast<f32>(k % 2)}, {21, 20}, d, colors[k], {.position = {-8.1f + 1.55f * static_cast<f32>(k), 2.13f, 2.5f}});
    }

    // A curtain in a doorway.
    for (const f32 x : {-1.15f, 1.15f}) fixed(wood_, {x, 1.3f, kDoor}, {0.15f, 2.6f, 0.3f});
    fixed(wood_, {0.f, 2.65f, kDoor}, {2.45f, 0.15f, 0.3f});
    d = ClothDesc{.fabric = ClothFabric::cotton(), .iterations = 14, .wind = 0.3f};
    MeshData curtain = clothSheet({3.f, 2.4f}, {60, 48});
    for (u32 k = 0; k <= 60; k += 3) d.pins.push_back({k});
    for (Vertex& v : curtain.vertices) { // gathered on its rail: 3 m of cloth on 2 m
        const f32 u = v.uv.x * 20.f * glm::pi<f32>();
        v.position = {v.position.x * 0.667f, v.position.y, 0.056f * std::sin(u)};
    }
    cloths_.push_back(scene_.createCloth("curtain", curtain, d, paint("curtain", {0.35f, 0.05f, 0.1f}, 0.9f, {0.2f, 0.06f, 0.08f}),
                                         {.position = origin_ + glm::vec3(0.f, 2.55f, kDoor)}));

    // A laid table; the cloth lies on itself at the corners.
    const Entity top = scene_.createEntity("table", kNullEntity, Transform{.position = origin_ + glm::vec3(4.f, 0.72f, 2.5f), .scale = {1.6f, 0.06f, 1.f}});
    scene_.setMesh(top, box_, wood_);
    // Only its vertices touch things: a little larger for them, or the edges would show between two of them.
    scene_.setRigidBody(top, {.shapes = {PhysicsShape::box(0.5f + glm::vec3(0.02f / 1.6f, 0.01f / 0.06f, 0.02f))}, .friction = 0.7f});
    for (const f32 x : {-0.7f, 0.7f}) {
        for (const f32 z : {-0.4f, 0.4f}) fixed(wood_, {4.f + x, 0.35f, 2.5f + z}, {0.07f, 0.7f, 0.07f});
    }
    d = ClothDesc{.fabric = ClothFabric::cotton(), .thickness = 0.012f, .selfCollision = true, .wind = 0.f};
    (void)hang("tablecloth", {2.3f, 1.7f}, {46, 34}, d, {0.85f, 0.84f, 0.8f}, {.position = {4.f, 0.8f, 1.65f}, .rotation = kLaid});

    // Silk over a ball.
    const Entity globe = scene_.createEntity("globe", kNullEntity, Transform{.position = origin_ + glm::vec3(7.5f, 0.7f, 2.5f), .scale = glm::vec3(0.6f)});
    scene_.setMesh(globe, ball_, steel_);
    scene_.setRigidBody(globe, {.shapes = {PhysicsShape::ball(1.f)}, .friction = 0.6f});
    d = ClothDesc{.fabric = ClothFabric::silk(), .iterations = 16, .wind = 0.2f};
    (void)hang("silk", {2.2f, 2.2f}, {50, 50}, d, {0.1f, 0.35f, 0.3f}, {.position = {7.5f, 1.6f, 1.4f}, .rotation = kLaid});

    // A hammock between two posts, with a ball of 10 kg in it.
    for (const f32 x : {4.6f, 8.4f}) fixed(wood_, {x, 0.8f, -2.f}, {0.14f, 1.6f, 0.14f});
    d = ClothDesc{.fabric = ClothFabric::canvas(), .iterations = 40, .wind = 0.3f};
    for (u32 row = 0; row <= 16; ++row) {
        d.pins.push_back({row * 49});
        d.pins.push_back({row * 49 + 48});
    }
    MeshData hammock = clothSheet({4.2f, 1.2f}, {48, 16});
    for (Vertex& v : hammock.vertices) { // longer than the way, gathered at the ends, and shorter at its sides, or the ball would roll off
        const f32 u = 2.f * v.uv.x - 1.f, t = 2.f * v.uv.y - 1.f, end = u * u * u * u;
        v.position = {1.8f * u, (u * u - 1.f) * (0.6f - 0.35f * t * t), 0.6f * t * (1.f - 0.7f * end)};
    }
    cloths_.push_back(scene_.createCloth("hammock", hammock, d, paint("hammock", {0.6f, 0.45f, 0.25f}, 0.9f), {.position = origin_ + glm::vec3(6.5f, 1.45f, -2.f)}));
    const Entity guest = scene_.createEntity("guest", kNullEntity, Transform{.position = origin_ + glm::vec3(6.5f, 1.4f, -2.f), .scale = glm::vec3(0.22f)});
    scene_.setMesh(guest, ball_, rubber_);
    scene_.setRigidBody(guest, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(1.f)}, .mass = 10.f, .angularDamping = 0.5f});

    // A cart under sail: the pins find the cart's body, and pull it.
    fixed(steel_, {0.f, 0.02f, -6.5f}, {19.f, 0.04f, 1.4f});
    cart_ = scene_.createEntity("cart", kNullEntity, Transform{.position = origin_ + kCartStart});
    const Entity hull = scene_.createEntity("hull", cart_, Transform{.scale = {1.6f, 0.3f, 1.f}});
    scene_.setMesh(hull, box_, wood_);
    const Entity mast = scene_.createEntity("mast", cart_, Transform{.position = {0.f, 1.5f, 0.f}, .scale = {0.07f, 3.f, 0.07f}});
    scene_.setMesh(mast, box_, wood_);
    for (const f32 y : {0.55f, 2.95f}) {
        const Entity yard = scene_.createEntity("yard", cart_, Transform{.position = {0.f, y, 0.f}, .scale = {0.05f, 0.05f, 2.1f}});
        scene_.setMesh(yard, box_, wood_);
    }
    scene_.setRigidBody(cart_, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({0.8f, 0.15f, 0.5f})}, .mass = 60.f, .friction = 0.f, .linearDamping = 0.15f, .lockRotation = true});
    d = ClothDesc{.fabric = ClothFabric::canvas()};
    for (u32 k = 0; k <= 20; ++k) {
        d.pins.push_back({k});
        if (k % 5 == 0) d.pins.push_back({24 * 21 + k});
    }
    MeshData sail = clothSheet({2.f, 2.6f}, {20, 24});
    for (Vertex& v : sail.vertices) v.position = {0.3f * std::sin(glm::pi<f32>() * v.uv.y), -2.4f * v.uv.y, -v.position.x}; // longer than the way between the yards
    cloths_.push_back(scene_.createCloth("sail", sail, d, paint("sail", {0.8f, 0.76f, 0.66f}, 0.9f), {.position = {0.04f, 2.95f, 0.f}}, cart_));

    // Someone who walks through the curtain, with a scarf in the hand.
    walker_ = scene_.instantiate(robot, Transform{.position = origin_ + glm::vec3(0.f, 0.f, 2.5f)});
    scene_.setCharacter(walker_, {.radius = 0.28f, .height = 1.7f});
    std::vector<Entity> all{walker_};
    for (usize k = 0; k < all.size(); ++k) {
        for (const Entity c : scene_.children(all[k])) all.push_back(c);
        if (scene_.name(all[k]) != "forearm.L") continue;
        const Entity hand = scene_.createEntity("hand", all[k], Transform{.position = {0.f, -0.3f, 0.f}});
        (void)hang("scarf", {0.25f, 1.f}, {5, 20}, {.fabric = ClothFabric::silk()}, {0.8f, 0.5f, 0.05f},
                   {.position = scene_.worldPosition(hand) - origin_}, kNullEntity, {{.vertex = 2, .entity = hand}, {.vertex = 3, .entity = hand}});
        break;
    }
}

MaterialHandle ClothDemo::paint(std::string_view name, const glm::vec3& color, f32 roughness, const glm::vec3& sheen) {
    auto m = scene_.gpu().createMaterial({.name = std::string(name), .baseColorFactor = glm::vec4(color, 1.f), .metallicFactor = 0.f, .roughnessFactor = roughness,
                                          .doubleSided = true, .sheenColor = sheen, .sheenRoughness = 0.6f});
    return m ? *m : MaterialHandle{};
}

Entity ClothDemo::fixed(MaterialHandle material, const glm::vec3& at, const glm::vec3& size) {
    const Entity e = scene_.createEntity("cloth stage", kNullEntity, Transform{.position = origin_ + at, .scale = size});
    scene_.setMesh(e, box_, material);
    scene_.setRigidBody(e, {.friction = 0.7f});
    return e;
}

Entity ClothDemo::hang(std::string_view name, const glm::vec2& size, const glm::uvec2& cells, ClothDesc desc, const glm::vec3& color, const Transform& at, Entity parent,
                       std::vector<ClothTie> ties) {
    Transform t = at;
    if (parent == kNullEntity) t.position += origin_;
    cloths_.push_back(scene_.createCloth(name, clothSheet(size, cells), std::move(desc), paint(name, color, 0.85f, 0.15f * color), t, parent, std::move(ties)));
    return cloths_.back();
}

void ClothDemo::shoot(const glm::vec3& from, const glm::vec3& velocity) {
    if (thrown_.size() >= kMostThrown) {
        scene_.destroyEntity(thrown_.front());
        thrown_.erase(thrown_.begin());
    }
    const Entity e = scene_.createEntity("cloth ball", kNullEntity, Transform{.position = from, .scale = glm::vec3(0.12f)});
    scene_.setMesh(e, ball_, rubber_);
    scene_.setRigidBody(e, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(1.f)}, .velocity = velocity, .mass = 0.5f, .bounce = 0.4f, .angularDamping = 0.6f});
    thrown_.push_back(e);
}

void ClothDemo::beforeStep(f32 dt) {
    const glm::vec3 at = scene_.worldPosition(walker_) - origin_;
    if (at.z < kDoor - 2.5f) way_ = 1.f;
    if (at.z > kDoor + 3.5f) way_ = -1.f;
    if (CharacterInput* in = scene_.characterInput(walker_)) in->velocity = {std::clamp(-at.x, -0.3f, 0.3f), 0.f, 1.2f * way_};
    yaw_ += std::remainder((way_ > 0.f ? 0.f : glm::pi<f32>()) - yaw_, glm::two_pi<f32>()) * (1.f - std::exp(-6.f * dt));
    scene_.setRotation(walker_, glm::angleAxis(yaw_, glm::vec3(0.f, 1.f, 0.f)));
    if (clip_ != "walk" && scene_.playAnimation(walker_, "walk")) clip_ = "walk";

    // At the end of its rails the cart starts again, sail and all.
    const f32 x = scene_.worldPosition(cart_).x - origin_.x;
    furthest_ = std::max(furthest_, x);
    if (x > 8.f) {
        ++trips_;
        scene_.setPosition(cart_, origin_ + kCartStart);
        scene_.physics()->setVelocity(scene_.body(cart_), glm::vec3(0.f));
    }
}

void ClothDemo::afterStep(f32) {}

void ClothDemo::update(Input& input, const glm::mat4& camera) {
    if (input.wasKeyPressed(Key::V)) shoot(glm::vec3(camera[3]) - 0.5f * glm::vec3(camera[2]), -10.f * glm::normalize(glm::vec3(camera[2])));
}

void ClothDemo::gui(const glm::mat4& camera) {
    Physics& p = *scene_.physics();
    if (ImGui::Button("throw a ball (V)")) shoot(glm::vec3(camera[3]) - 0.5f * glm::vec3(camera[2]), -10.f * glm::normalize(glm::vec3(camera[2])));
    ImGui::SameLine();
    if (ImGui::Button("let the flag go")) {
        for (u32 v = 0; v < p.vertexCount(scene_.cloth(flag_)); ++v) p.unpin(scene_.cloth(flag_), v);
    }
    ImGui::SliderFloat("wind, m/s##cloth", &scene_.settings.wind.speed, 0.f, 25.f);
    for (const Entity e : cloths_) {
        const ClothState s = p.state(scene_.cloth(e));
        ImGui::Text("%-10s %5u vertices, %2u pins, %4u touch, %4.1f %% stretched, %s", scene_.name(e).c_str(), s.vertices, s.pins, s.touching, static_cast<double>(100.f * s.stretch),
                    s.active ? "moves" : "sleeps");
    }
    ImGui::Text("all of physics: %.2f ms a step", static_cast<double>(p.stats().stepMs));
}

void ClothDemo::report() const {
    const Physics& p = *scene_.physics();
    for (const Entity e : cloths_) {
        const ClothState s = p.state(scene_.cloth(e));
        log::info("Cloth: {}: {} vertices, {} pins, {} touch, stretched {:.1f} %, {:.2f} m/s, {}", scene_.name(e), s.vertices, s.pins, s.touching, 100.f * s.stretch, s.speed,
                  s.active ? "awake" : "asleep");
    }
    log::info("Cloth: {} cloths, {} vertices awake, {:.2f} ms a step; the cart made {} trips and {:.1f} m", p.stats().cloths, p.stats().clothVertices, p.stats().stepMs, trips_,
              furthest_ - kCartStart.x);
}

} // namespace sandbox
