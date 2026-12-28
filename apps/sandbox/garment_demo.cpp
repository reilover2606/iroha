#include "garment_demo.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>

namespace sandbox {

using namespace iroha;

GarmentDemo::GarmentDemo(Scene& scene, MeshHandle box, const glm::vec3& origin) : scene_(scene), origin_(origin), look_(Mannequin::make()) {
    const auto paint = [&](const char* name, const glm::vec3& color) {
        const auto m = scene_.gpu().createMaterial({.name = name, .baseColorFactor = glm::vec4(color, 1.f), .metallicFactor = 0.f, .roughnessFactor = 0.8f});
        return m ? *m : MaterialHandle{};
    };
    const auto solid = [&](MaterialHandle material, const glm::vec3& at, const glm::vec3& size) {
        const Entity e = scene_.createEntity("clothes stage", kNullEntity, Transform{.position = origin_ + at, .scale = size});
        scene_.setMesh(e, box, material);
        scene_.setRigidBody(e, {.friction = 0.7f});
    };
    solid(paint("clothes stage", {0.36f, 0.35f, 0.33f}), {0.f, -0.25f, 0.f}, {14.f, 0.5f, 10.f});
    solid(paint("clothes bench", {0.42f, 0.28f, 0.15f}), {4.2f, 0.215f, 0.72f}, {1.4f, 0.43f, 0.5f});

    const auto model = scene_.gpu().uploadModel(look_.model);
    if (!model) {
        log::error("Clothes: {}", model.error().message);
        return;
    }
    model_ = *model;
    const f32 half = glm::pi<f32>(); // they face the camera at +Z
    add(Act::Stand, {-1.4f, 0.f, 1.6f}, half);
    add(Act::Spin, {1.4f, 0.f, 1.6f}, half);
    add(Act::Walk, {0.f, 0.f, -0.6f}, 0.f);
    add(Act::Run, {0.f, 0.f, -1.2f}, 0.f);
    add(Act::Bend, {-3.2f, 0.f, 0.6f}, half - 1.2f);
    add(Act::Wave, {-4.8f, 0.f, 0.6f}, half);
    add(Act::Sit, {4.2f, 0.f, 0.6f}, half);
}

GarmentDemo::~GarmentDemo() {
    for (const Person& p : people_) scene_.destroyEntity(p.root);
    if (model_.valid()) scene_.gpu().destroyModel(model_);
}

void GarmentDemo::add(Act what, const glm::vec3& at, f32 yaw) {
    Person p{.what = what, .at = at, .yaw = yaw};
    p.root = scene_.instantiate(model_);
    const auto find = [&](std::string_view name) {
        for (const Entity e : scene_.children(p.root)) {
            if (scene_.name(e) == name) return e;
        }
        return kNullEntity;
    };
    p.body = find("body");
    p.joints.resize(Mannequin::JointCount, kNullEntity);
    std::vector<Entity> all{p.root};
    for (usize k = 0; k < all.size(); ++k) {
        for (const Entity c : scene_.children(all[k])) all.push_back(c);
        for (u32 j = 0; j < Mannequin::JointCount; ++j) {
            if (scene_.name(all[k]) == look_.model.nodes[j].name) p.joints[j] = all[k];
        }
    }
    pose(p);
    // From the inside out.
    const auto wear = [&](Mannequin::Mesh mesh, const ClothFabric& fabric, std::initializer_list<std::string_view> over) {
        const MeshData& cut = look_.model.meshes[mesh];
        scene_.dress(p.root, look_.model, cut.name, over, {.cloth = {.fabric = fabric, .thickness = 0.008f, .iterations = 15}, .loose = Mannequin::loose(cut, mesh), .range = 40.f});
        p.clothes.push_back(find(cut.name));
    };
    wear(Mannequin::Shirt, ClothFabric::jersey(), {"body"});
    wear(Mannequin::Skirt, ClothFabric::cotton(), {"body", "shirt"});
    wear(Mannequin::Cape, ClothFabric::wool(), {"body", "shirt"});
    people_.push_back(std::move(p));
}

void GarmentDemo::pose(Person& p) {
    const Act what = act_ >= 0 ? static_cast<Act>(act_) : p.what;
    Transform root{.position = origin_ + p.at, .rotation = glm::angleAxis(p.yaw, glm::vec3(0.f, 1.f, 0.f))};
    if (what == p.what && (what == Act::Walk || what == Act::Run)) { // round in circles
        const f32 radius = what == Act::Walk ? 1.7f : 3.9f, speed = what == Act::Walk ? 1.3f : 3.6f;
        const f32 a = p.time * speed / radius;
        root.position += glm::vec3(std::cos(a) * radius * 1.f, 0.f, std::sin(a) * radius * (what == Act::Run ? 0.85f : 0.5f));
        const glm::vec3 way(-std::sin(a), 0.f, std::cos(a) * (what == Act::Run ? 0.85f : 0.5f));
        root.rotation = glm::angleAxis(std::atan2(-way.x, -way.z), glm::vec3(0.f, 1.f, 0.f));
    }
    scene_.setTransform(p.root, root);
    const Pose now = act(what, p.time);
    for (u32 j = 0; j < Mannequin::JointCount; ++j) scene_.setTransform(p.joints[j], now.joints[j]);
    scene_.setMorphWeights(p.body, {belly_});
}

void GarmentDemo::update(f32 dt) {
    for (Person& p : people_) {
        if (moving_) p.time += dt;
        pose(p);
        for (const Entity e : p.clothes) scene_.registry().get<Garment>(e).active = cloth_;
    }
}

void GarmentDemo::gui() {
    ImGui::Checkbox("they move", &moving_);
    ImGui::Checkbox("cloth (else skinned)", &cloth_);
    ImGui::SliderFloat("belly", &belly_, 0.f, 1.5f);
    ImGui::Combo("all of them", &act_, "stand\0walk\0run\0spin\0bend\0wave\0sit\0");
    if (ImGui::Button("each their own")) act_ = -1;
}

void GarmentDemo::report() const {
    const Physics* physics = scene_.physics();
    if (!physics) return;
    f32 stretch = 0.f;
    u32 clothes = 0, vertices = 0;
    for (const Person& p : people_) {
        for (const Entity e : p.clothes) {
            const ClothHandle c = scene_.garmentCloth(e);
            if (!physics->valid(c)) continue;
            const ClothState s = physics->state(c);
            ++clothes;
            vertices += s.vertices;
            stretch = std::max(stretch, s.stretch);
        }
    }
    log::info("Clothes: {} people in {} garments of {} vertices, stretched {:.0f} % at most", people_.size(), clothes, vertices, stretch * 100.f);
}

} // namespace sandbox
