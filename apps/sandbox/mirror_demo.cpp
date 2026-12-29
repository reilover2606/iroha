#include "mirror_demo.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <string>

using namespace iroha;

namespace sandbox {

MirrorDemo::MirrorDemo(Scene& scene, MeshHandle box, MeshHandle ball, const glm::vec3& origin)
    : scene_(scene), origin_(origin), look_(Mannequin::make()) {
    room_ = scene_.createEntity("mirror room", kNullEntity, Transform{.position = origin_});
    log::info("Mirrors: the room is at {:.2f}, {:.2f}, {:.2f}", origin_.x, origin_.y, origin_.z);
    GpuScene& gpu = scene_.gpu();
    const auto paint = [&](const char* name, const glm::vec3& color, f32 metallic, f32 roughness, const glm::vec3& emissive = glm::vec3(0.f)) {
        const auto m = gpu.createMaterial({.name = name, .baseColorFactor = glm::vec4(color, 1.f), .metallicFactor = metallic,
                                           .roughnessFactor = roughness, .emissiveFactor = emissive});
        return m ? *m : MaterialHandle{};
    };
    const auto put = [&](const char* name, MeshHandle mesh, MaterialHandle material, const glm::vec3& at, const glm::vec3& size) {
        const Entity e = scene_.createEntity(name, room_, Transform{.position = at, .scale = size});
        scene_.setMesh(e, mesh, material);
        return e;
    };
    // Tiles and letters: a mirror swaps left and right, so the picture has an F on it.
    constexpr u32 kSize = 256;
    ImageData tiles, letter;
    for (ImageData* image : {&tiles, &letter}) {
        image->width = image->height = kSize;
        image->pixels.resize(usize{kSize} * kSize * 4);
    }
    for (u32 y = 0; y < kSize; ++y) {
        for (u32 x = 0; x < kSize; ++x) {
            const usize at = (usize{y} * kSize + x) * 4;
            const bool dark = ((x / 32) + (y / 32)) % 2 == 0, joint = x % 32 < 2 || y % 32 < 2;
            const u8 tile = joint ? u8{40} : dark ? u8{70} : u8{190};
            const u32 u = x / 32, v = y / 32;
            const bool ink = u == 2 && v >= 1 && v <= 6; // the stem
            const bool bars = (v == 1 && u >= 2 && u <= 5) || (v == 3 && u >= 2 && u <= 4);
            for (usize c = 0; c < 3; ++c) {
                tiles.pixels[at + c] = tile;
                letter.pixels[at + c] = ink || bars ? (c == 0 ? u8{180} : u8{30}) : u8{225};
            }
            tiles.pixels[at + 3] = letter.pixels[at + 3] = 255;
        }
    }
    const auto textured = [&](const char* name, const ImageData& image, f32 roughness) {
        Material m{.name = name, .metallicFactor = 0.f, .roughnessFactor = roughness};
        if (const auto t = gpu.createTexture(image, true)) m.baseColorTexture = {.texture = *t};
        const auto made = gpu.createMaterial(m);
        return made ? *made : MaterialHandle{};
    };
    const MaterialHandle plaster = paint("mirror room wall", {0.55f, 0.5f, 0.42f}, 0.f, 0.85f);
    const MaterialHandle blue = paint("mirror room blue wall", {0.1f, 0.2f, 0.45f}, 0.f, 0.8f);
    const MaterialHandle white = paint("mirror room ceiling", glm::vec3(0.75f), 0.f, 0.9f);
    const MaterialHandle silver = paint("mirror glass", glm::vec3(0.95f), 1.f, 0.f);
    const MaterialHandle wood = paint("mirror frame", {0.3f, 0.16f, 0.07f}, 0.f, 0.5f);

    // 8 x 3 x 6 m inside. The +x wall has a window for the sun.
    put("mirror room floor", box, textured("mirror room tiles", tiles, 0.07f), {0.f, -0.1f, 0.f}, {8.4f, 0.2f, 6.4f});
    put("mirror room ceiling", box, white, {0.f, 3.1f, 0.f}, {8.4f, 0.2f, 6.4f});
    wall_.push_back(put("mirror room wall -z", box, plaster, {0.f, 1.5f, -3.1f}, {8.4f, 3.f, 0.2f}));
    put("mirror room wall +z", box, blue, {0.f, 1.5f, 3.1f}, {8.4f, 3.f, 0.2f});
    put("mirror room wall -x", box, plaster, {-4.1f, 1.5f, 0.f}, {0.2f, 3.f, 6.f});
    put("mirror room sill", box, plaster, {4.1f, 0.4f, 0.f}, {0.2f, 0.8f, 6.f});
    put("mirror room lintel", box, plaster, {4.1f, 2.7f, 0.f}, {0.2f, 0.6f, 6.f});
    for (const f32 z : {-2.1f, 2.1f}) put("mirror room pier", box, plaster, {4.1f, 1.6f, z}, {0.2f, 1.6f, 1.8f});
    // The big mirror, and one that faces it.
    mirrors_.push_back(put("big mirror", box, silver, {0.f, 1.45f, kMirrorZ - 0.01f}, {4.f, 2.3f, 0.02f}));
    wall_.push_back(mirrors_.back());
    for (const f32 y : {0.27f, 2.63f}) wall_.push_back(put("mirror frame", box, wood, {0.f, y, -2.97f}, {4.16f, 0.08f, 0.06f}));
    for (const f32 x : {-2.04f, 2.04f}) wall_.push_back(put("mirror frame", box, wood, {x, 1.45f, -2.97f}, {0.08f, 2.44f, 0.06f}));
    mirrors_.push_back(put("facing mirror", box, silver, {1.9f, 1.5f, 2.99f}, {1.6f, 1.8f, 0.02f}));
    put("letter", box, textured("mirror room letter", letter, 0.7f), {-1.6f, 1.6f, 2.98f}, {1.1f, 1.1f, 0.04f});
    // Metals: smooth, satin, brushed.
    put("chrome ball", ball, paint("chrome", glm::vec3(0.9f), 1.f, 0.04f), {-2.6f, 0.4f, -1.6f}, glm::vec3(0.4f));
    put("satin ball", ball, paint("satin gold", {1.f, 0.78f, 0.34f}, 1.f, 0.22f), {-3.2f, 0.35f, -0.4f}, glm::vec3(0.35f));
    put("brushed box", box, paint("brushed copper", {0.95f, 0.64f, 0.54f}, 1.f, 0.35f), {2.9f, 0.4f, -1.9f}, glm::vec3(0.8f));
    put("red box", box, paint("red paint", {0.6f, 0.05f, 0.04f}, 0.f, 0.4f), {3.f, 0.3f, 1.9f}, glm::vec3(0.6f));
    // Lamps: one in view of the mirror, one behind the viewer.
    const std::array<glm::vec3, 2> lamps{{{-2.4f, 2.5f, -0.6f}, {2.2f, 2.4f, 1.6f}}};
    for (const glm::vec3& at : lamps) {
        put("lamp", ball, paint("lamp glass", glm::vec3(0.f), 0.f, 1.f, {40.f, 30.f, 18.f}), at, glm::vec3(0.07f));
        scene_.createLight("mirror room lamp", Light{.type = LightType::Point, .color = {1.f, 0.8f, 0.55f}, .intensity = 2200.f, .range = 12.f, .castShadows = true, .sourceRadius = 0.f},
                           Transform{.position = at + glm::vec3(0.f, -0.12f, 0.f)}, room_);
    }

    const auto model = gpu.uploadModel(look_.model);
    if (!model) {
        log::error("Mirrors: {}", model.error().message);
        return;
    }
    model_ = *model;
    walker_ = add();
    viewer_ = add();
    // Only the mirrors show the viewer; its clothes come along.
    for (const Entity e : scene_.children(viewer_.root)) {
        if (scene_.registry().all_of<MeshRenderer>(e)) scene_.patch<MeshRenderer>(e, [](MeshRenderer& r) { r.visibleToCamera = false; });
    }
    update(0.f, view());
}

MirrorDemo::~MirrorDemo() {
    for (const Person* p : {&walker_, &viewer_}) {
        if (scene_.valid(p->root)) scene_.destroyEntity(p->root);
    }
    if (model_.valid()) scene_.gpu().destroyModel(model_);
    if (scene_.valid(room_)) scene_.destroyEntity(room_);
}

MirrorDemo::Person MirrorDemo::add() {
    Person p;
    p.root = scene_.instantiate(model_);
    std::vector<Entity> all{p.root};
    for (usize k = 0; k < all.size(); ++k) {
        for (const Entity c : scene_.children(all[k])) all.push_back(c);
        const std::string_view name = scene_.name(all[k]);
        // Skirt and cape need the cloth simulation to stay outside each other.
        if (name == "cape") scene_.patch<MeshRenderer>(all[k], [](MeshRenderer& r) { r.visible = false; });
        for (usize j = 0; j < p.joints.size(); ++j) {
            if (name == look_.model.nodes[j].name) p.joints[j] = all[k];
        }
    }
    return p;
}

void MirrorDemo::pose(const Person& p, Act what, f32 time, const Transform& root) {
    if (!scene_.valid(p.root)) return;
    scene_.setTransform(p.root, root);
    const Pose now = act(what, time);
    for (usize j = 0; j < p.joints.size(); ++j) scene_.setTransform(p.joints[j], now.joints[j]);
}

glm::mat4 MirrorDemo::view() const {
    const glm::vec3 eye = origin_ + glm::vec3(0.9f, 1.62f, 1.7f), target = origin_ + glm::vec3(-0.5f, 1.25f, kMirrorZ);
    return glm::inverse(glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f)));
}

glm::vec4 MirrorDemo::mirrorOnScreen(const glm::mat4& projection) const {
    const glm::mat4 toClip = projection * glm::inverse(view());
    const auto at = [&](f32 x, f32 y) {
        const glm::vec4 c = toClip * glm::vec4(origin_ + glm::vec3(x, y, kMirrorZ), 1.f);
        return glm::vec2(c) / c.w * 0.5f + 0.5f; // y down
    };
    const glm::vec2 a = at(-1.98f, 2.57f), b = at(1.98f, 2.57f), c = at(-1.98f, 0.33f), d = at(1.98f, 0.33f);
    return glm::clamp(glm::vec4(std::max(a.x, c.x), std::max(a.y, b.y), std::min(b.x, d.x), std::min(c.y, d.y)), 0.f, 1.f);
}

glm::mat4 MirrorDemo::behindMirror() {
    for (const Entity e : wall_) scene_.patch<MeshRenderer>(e, [](MeshRenderer& r) { r.visibleToCamera = false; });
    for (const Entity e : scene_.children(viewer_.root)) {
        if (scene_.registry().all_of<MeshRenderer>(e)) scene_.patch<MeshRenderer>(e, [](MeshRenderer& r) { r.visibleToCamera = true; });
    }
    behind_ = true;
    const glm::mat4 seen = view();
    const f32 plane = 2.f * (origin_.z + kMirrorZ);
    glm::vec3 eye(seen[3]), ahead(-seen[2]);
    eye.z = plane - eye.z;
    ahead.z = -ahead.z;
    return glm::inverse(glm::lookAt(eye, eye + ahead, glm::vec3(0.f, 1.f, 0.f)));
}

void MirrorDemo::update(f32 dt, const glm::mat4& camera) {
    const glm::mat4 eye = behind_ ? view() : camera;
    time_ += dt;
    const glm::vec3 up(0.f, 1.f, 0.f);
    const f32 a = time_ * 0.75f;
    pose(walker_, Act::Walk, time_,
         {.position = origin_ + glm::vec3(-1.2f + 1.1f * std::cos(a), 0.f, -0.7f + 0.8f * std::sin(a)),
          .rotation = glm::angleAxis(std::atan2(1.1f * std::sin(a), -0.8f * std::cos(a)), up)});
    // The viewer stands under the camera, a little behind the eyes, while it is in the room.
    const glm::vec3 at = glm::vec3(eye[3]) - origin_, ahead = -glm::vec3(eye[2]);
    const bool inside = std::abs(at.x) < 4.f && std::abs(at.z) < 3.f && at.y > 0.f && at.y < 3.f;
    if (scene_.valid(viewer_.root) && inside != viewerShown_) {
        for (const Entity e : scene_.children(viewer_.root)) {
            if (scene_.registry().all_of<MeshRenderer>(e) && scene_.name(e) != "cape") scene_.patch<MeshRenderer>(e, [&](MeshRenderer& r) { r.visible = inside; });
        }
        viewerShown_ = inside;
    }
    if (inside) {
        const f32 yaw = std::atan2(-ahead.x, -ahead.z);
        const glm::vec3 back(std::sin(yaw), 0.f, std::cos(yaw));
        pose(viewer_, Act::Wave, time_, {.position = origin_ + glm::vec3(at.x, 0.f, at.z) + back * 0.12f, .rotation = glm::angleAxis(yaw, up)});
    }
}

void MirrorDemo::showMirrors(bool shown) {
    for (const Entity e : mirrors_) scene_.patch<MeshRenderer>(e, [&](MeshRenderer& r) { r.visible = shown; });
}

void MirrorDemo::gui() {
    ImGui::SeparatorText("Mirrors");
    bool shown = scene_.registry().get<MeshRenderer>(mirrors_.front()).visible;
    if (ImGui::Checkbox("mirrors on the walls", &shown)) showMirrors(shown);
}

} // namespace sandbox
