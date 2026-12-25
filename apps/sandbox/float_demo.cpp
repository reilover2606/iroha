#include "float_demo.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/trigonometric.hpp>
#include <imgui.h>

#include <string>
#include <utility>

namespace sandbox {

using namespace iroha;

FloatDemo::FloatDemo(Scene& scene, MeshHandle box, MeshHandle ball, const glm::vec3& center) : scene_(scene), center_(center) {
    const MaterialHandle wood = paint("floating crate", {0.42f, 0.26f, 0.12f}, 0.7f);
    const MaterialHandle plank = paint("floating plank", {0.55f, 0.4f, 0.22f}, 0.6f);
    const MaterialHandle hull = paint("hull", {0.07f, 0.16f, 0.3f}, 0.35f);
    const MaterialHandle white = paint("boat white", {0.8f, 0.8f, 0.76f}, 0.4f);
    const MaterialHandle glass = paint("boat glass", {0.03f, 0.05f, 0.06f}, 0.1f);
    const MaterialHandle red = paint("buoy", {0.75f, 0.09f, 0.04f}, 0.4f);

    // A boat, bow toward -Z: solid to the physics, light, with its weight low down.
    {
        const Entity e = thing("boat", {.position = {0.f, 0.3f, 0.f}, .rotation = glm::angleAxis(glm::radians(35.f), glm::vec3(0.f, 1.f, 0.f))},
                               {.type = BodyType::Dynamic,
                                .shapes = {PhysicsShape::box({1.1f, 0.6f, 2.6f}), PhysicsShape::box({0.6f, 0.6f, 0.6f}, {0.f, 0.f, -3.1f}),
                                           PhysicsShape::box({0.8f, 0.7f, 0.9f}, {0.f, 1.3f, 0.4f})},
                                .mass = 5500.f,
                                .massOffset = {0.f, -0.45f, 0.f},
                                .friction = 0.3f,
                                .surface = StepSurface::Wood});
        part(e, box, hull, {0.f, -0.15f, 0.f}, {2.2f, 0.9f, 5.2f});
        part(e, box, hull, {0.f, -0.15f, -2.6f}, {1.55f, 0.9f, 1.55f}, 45.f);
        part(e, box, white, {0.f, 0.4f, 0.f}, {2.3f, 0.2f, 5.3f});
        part(e, box, white, {0.f, 0.4f, -2.65f}, {1.65f, 0.2f, 1.65f}, 45.f);
        part(e, box, white, {0.f, 1.05f, 0.4f}, {1.6f, 1.1f, 1.8f});
        part(e, box, glass, {0.f, 1.5f, 0.4f}, {1.64f, 0.5f, 1.84f});
        part(e, box, white, {0.f, 1.85f, 0.4f}, {1.8f, 0.2f, 2.f});
        part(e, box, plank, {0.f, 2.6f, 0.9f}, {0.08f, 1.5f, 0.08f});
        part(e, box, red, {0.f, 3.2f, 1.2f}, {0.03f, 0.3f, 0.55f});
    }
    // A raft of logs, with a crate on it that may slide off.
    {
        const Entity e = thing("raft", {.position = {7.f, 0.1f, -3.f}},
                               {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({1.5f, 0.2f, 2.f})}, .density = 450.f, .friction = 0.8f, .surface = StepSurface::Wood});
        for (int k = 0; k < 6; ++k) part(e, box, k % 2 ? wood : plank, {-1.25f + 0.5f * static_cast<f32>(k), 0.f, 0.f}, {0.46f, 0.36f, 4.f});
        for (f32 z : {-1.4f, 1.4f}) part(e, box, plank, {0.f, 0.18f, z}, {3.f, 0.04f, 0.3f});
    }
    const auto crate = [&](const glm::vec3& at, const glm::vec3& size, f32 density) {
        const Entity e = thing("crate", {.position = at},
                               {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(0.5f * size)}, .density = density, .friction = 0.7f, .surface = StepSurface::Wood});
        part(e, box, wood, {0.f, 0.f, 0.f}, size);
        part(e, box, plank, {0.f, 0.f, 0.f}, size * glm::vec3(1.02f, 1.02f, 0.2f));
    };
    crate({7.f, 0.65f, -3.f}, glm::vec3(0.7f), 300.f);
    crate({-5.f, 0.5f, -4.f}, glm::vec3(1.f), 350.f);
    crate({-6.5f, 0.5f, 3.f}, glm::vec3(0.8f), 500.f);
    crate({3.5f, 0.5f, 6.f}, glm::vec3(1.2f), 250.f);
    crate({-1.5f, 0.5f, -8.f}, glm::vec3(0.6f), 700.f);
    crate({4.f, 0.5f, -9.f}, {2.4f, 0.3f, 0.5f}, 500.f);
    for (const glm::vec3& at : {glm::vec3(-9.f, 0.4f, -1.f), glm::vec3(0.f, 0.4f, 9.f), glm::vec3(10.f, 0.4f, 3.f)}) {
        const Entity e = thing("buoy", {.position = at},
                               {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.45f)}, .density = 300.f, .massOffset = {0.f, -0.25f, 0.f}, .surface = StepSurface::Metal});
        part(e, ball, red, glm::vec3(0.f), glm::vec3(0.45f));
        part(e, box, white, {0.f, 0.65f, 0.f}, {0.08f, 0.6f, 0.08f});
    }
}

FloatDemo::~FloatDemo() {
    for (const Thing& t : things_) {
        if (scene_.valid(t.entity)) scene_.destroyEntity(t.entity);
    }
    for (const MaterialHandle m : paints_) scene_.gpu().destroyMaterial(m);
}

MaterialHandle FloatDemo::paint(std::string_view name, const glm::vec3& color, f32 roughness, f32 metallic) {
    auto m = scene_.gpu().createMaterial({.name = std::string(name), .baseColorFactor = glm::vec4(color, 1.f), .metallicFactor = metallic, .roughnessFactor = roughness});
    if (m) paints_.push_back(*m);
    return m.value_or(MaterialHandle{});
}

Entity FloatDemo::thing(std::string_view name, const Transform& at, BodyDesc desc) {
    Transform t = at;
    t.position += center_;
    const Entity e = scene_.createEntity(name, kNullEntity, t);
    scene_.setRigidBody(e, desc);
    things_.push_back({e, name, t, std::move(desc)});
    return e;
}

void FloatDemo::part(Entity of, MeshHandle mesh, MaterialHandle material, const glm::vec3& at, const glm::vec3& size, f32 turn) {
    const Entity e = scene_.createEntity("part", of, {.position = at, .rotation = glm::angleAxis(glm::radians(turn), glm::vec3(0.f, 1.f, 0.f)), .scale = size});
    scene_.setMesh(e, mesh, material);
}

void FloatDemo::reset() {
    for (const Thing& t : things_) {
        if (!scene_.valid(t.entity)) continue;
        scene_.setTransform(t.entity, t.start);
        scene_.setRigidBody(t.entity, t.desc);
    }
}

std::vector<Entity> FloatDemo::things() const {
    std::vector<Entity> out;
    for (const Thing& t : things_) out.push_back(t.entity);
    return out;
}

void FloatDemo::gui(const Ocean& ocean, const WaterPhysics& water) {
    if (ImGui::Button("put back")) reset();
    for (const Thing& t : things_) {
        const BodyHandle b = scene_.body(t.entity);
        if (!scene_.physics()->valid(b)) continue;
        const glm::vec3 at = scene_.physics()->pose(b).position;
        ImGui::Text("%s: %+.2f m, water %+.2f m, %.2f m deep", t.name.data(), at.y - ocean.level(), ocean.surfaceAt({at.x, at.z}).height - ocean.level(),
                    water.depth(b));
    }
}

void FloatDemo::report(const Ocean& ocean, const WaterPhysics& water) const {
    for (const Thing& t : things_) {
        const BodyHandle b = scene_.body(t.entity);
        if (!scene_.physics()->valid(b)) continue;
        const glm::vec3 at = scene_.physics()->pose(b).position, moved = at - t.start.position;
        log::info("Afloat: {} at {:+.2f} m, the water there {:+.2f} m, {:.2f} m deep, {:.1f} m from its start", t.name, at.y - ocean.level(),
                  ocean.surfaceAt({at.x, at.z}).height - ocean.level(), water.depth(b), glm::length(glm::vec2(moved.x, moved.z)));
    }
}

} // namespace sandbox
