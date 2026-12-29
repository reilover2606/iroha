#include "vehicle_demo.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace sandbox {

using namespace iroha;

namespace {

constexpr f32 kStraight = 32.f; // m, half the length of the straights between the bends
constexpr f32 kCarLane = 24.f, kBikeLane = 31.f, kTruckLane = 17.f;

/// Around X, radius and width 1.
MeshHandle makeDrum(GpuScene& gpu) {
    constexpr u32 kAround = 40;
    std::vector<Vertex> vertices;
    std::vector<u32> indices;
    for (u32 i = 0; i <= kAround; ++i) {
        const f32 u = static_cast<f32>(i) / kAround, a = u * glm::two_pi<f32>();
        const glm::vec3 out(0.f, std::cos(a), std::sin(a));
        for (const f32 x : {-0.5f, 0.5f}) {
            vertices.push_back({.position = out + glm::vec3(x, 0.f, 0.f), .normal = out, .tangent = {1.f, 0.f, 0.f, 1.f}, .uv = {x + 0.5f, u}});
        }
        if (i == kAround) break;
        const u32 k = 2 * i;
        for (const u32 t : {k, k + 1, k + 2, k + 1, k + 3, k + 2}) indices.push_back(t);
    }
    for (const f32 x : {-0.5f, 0.5f}) {
        const u32 middle = static_cast<u32>(vertices.size());
        const glm::vec3 n(x > 0.f ? 1.f : -1.f, 0.f, 0.f);
        vertices.push_back({.position = {x, 0.f, 0.f}, .normal = n, .tangent = {0.f, 1.f, 0.f, 1.f}, .uv = {0.5f, 0.5f}});
        for (u32 i = 0; i < kAround; ++i) {
            const f32 a = static_cast<f32>(i) / kAround * glm::two_pi<f32>();
            vertices.push_back({.position = {x, std::cos(a), std::sin(a)}, .normal = n, .tangent = {0.f, 1.f, 0.f, 1.f}, .uv = 0.5f + 0.5f * glm::vec2(std::cos(a), std::sin(a))});
            const u32 here = middle + 1 + i, next = middle + 1 + (i + 1) % kAround;
            indices.push_back(middle);
            indices.push_back(x > 0.f ? here : next);
            indices.push_back(x > 0.f ? next : here);
        }
    }
    return gpu.createMesh(vertices, indices, "drum").value_or(MeshHandle{});
}

/// What the sandbox's box mesh is, to dent it.
std::shared_ptr<const MeshData> makeBoxData() {
    auto m = std::make_shared<MeshData>();
    m->name = "box";
    const glm::vec3 axes[3] = {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
    for (usize a = 0; a < 3; ++a) {
        for (const f32 sign : {1.f, -1.f}) {
            const glm::vec3 n = axes[a] * sign, t = axes[(a + 1) % 3] * sign, b = glm::cross(n, t);
            const u32 base = static_cast<u32>(m->vertices.size());
            for (int k = 0; k < 4; ++k) {
                const glm::vec2 st((k & 1) ? 1.f : -1.f, (k & 2) ? 1.f : -1.f);
                m->vertices.push_back({.position = 0.5f * (n + st.x * t + st.y * b), .normal = n, .tangent = glm::vec4(t, 1.f), .uv = st * 0.5f + 0.5f});
            }
            for (const u32 i : {0u, 1u, 3u, 0u, 3u, 2u}) m->indices.push_back(base + i);
        }
    }
    return m;
}

glm::quat turn(const glm::vec3& axis, f32 degrees) { return glm::angleAxis(glm::radians(degrees), axis); }

} // namespace

VehicleDemo::VehicleDemo(Scene& scene, MeshHandle box, ModelHandle robot, const glm::vec3& origin)
    : scene_(scene), box_(box), drum_(makeDrum(scene.gpu())), boxData_(makeBoxData()), origin_(origin), robot_(robot) {
    asphalt_ = paint("asphalt", {0.09f, 0.09f, 0.095f}, 0.9f);
    line_ = paint("road paint", {0.75f, 0.73f, 0.66f}, 0.7f);
    gravel_ = paint("gravel", {0.33f, 0.28f, 0.21f}, 1.f);
    snow_ = paint("snow", {0.85f, 0.88f, 0.92f}, 0.8f);
    dirt_ = paint("dirt", {0.3f, 0.21f, 0.13f}, 1.f);
    wood_ = paint("crate wood", {0.42f, 0.26f, 0.12f}, 0.7f);
    red_ = paint("car paint", {0.55f, 0.03f, 0.02f}, 0.25f, 0.1f);
    blue_ = paint("truck paint", {0.03f, 0.13f, 0.42f}, 0.35f, 0.1f);
    white_ = paint("trailer paint", {0.7f, 0.7f, 0.68f}, 0.5f);
    dark_ = paint("chassis", {0.03f, 0.03f, 0.035f}, 0.6f);
    glass_ = paint("windows", {0.02f, 0.03f, 0.04f}, 0.08f);
    steel_ = paint("rims", {0.6f, 0.61f, 0.63f}, 0.3f, 1.f);
    rubber_ = paint("tires", {0.02f, 0.02f, 0.02f}, 0.85f);
    tail_ = paint("tail lights", {0.25f, 0.01f, 0.01f}, 0.4f);
    amber_ = paint("indicators", {0.35f, 0.14f, 0.02f}, 0.4f);

    // The course: two straights and two bends, in three lanes.
    fixed("course", asphalt_, StepSurface::Stone, {0.f, -0.5f, 0.f}, {2.f * (kStraight + kBikeLane + 8.f), 1.f, 2.f * (kBikeLane + 8.f)});
    for (const f32 between : {0.5f * (kTruckLane + kCarLane), 0.5f * (kCarLane + kBikeLane)}) {
        const f32 length = 4.f * kStraight + glm::two_pi<f32>() * between;
        const int dashes = static_cast<int>(length / 6.f);
        for (int k = 0; k < dashes; ++k) {
            const auto [at, ahead] = lane(between, length * static_cast<f32>(k) / static_cast<f32>(dashes));
            const Entity e = scene_.createEntity("dash", kNullEntity, Transform{.position = at + glm::vec3(0.f, 0.006f, 0.f),
                                                                               .rotation = glm::angleAxis(std::atan2(-ahead.x, -ahead.z), glm::vec3(0.f, 1.f, 0.f)),
                                                                               .scale = {0.15f, 0.012f, 2.5f}});
            scene_.setMesh(e, box_, line_);
        }
    }
    // Loose ground across the far straight.
    fixed("gravel", gravel_, StepSurface::Gravel, {20.f, 0.f, -kCarLane}, {14.f, 0.03f, 20.f});
    fixed("snow", snow_, StepSurface::Snow, {-20.f, 0.f, -kCarLane}, {14.f, 0.03f, 20.f});
    fixed("dirt", dirt_, StepSurface::Dirt, {21.f, 0.f, kCarLane}, {14.f, 0.03f, 20.f});
    // A jump on the near one, for the car; crates in its way on the far one, and a bump for the truck.
    const f32 slope = glm::degrees(std::atan2(0.9f, 8.f));
    fixed("ramp", wood_, StepSurface::Wood, {-6.f, 0.4f, kCarLane}, {8.05f, 0.1f, 4.5f}, turn({0.f, 0.f, 1.f}, slope));
    fixed("ramp", wood_, StepSurface::Wood, {4.5f, 0.4f, kCarLane}, {8.05f, 0.1f, 4.5f}, turn({0.f, 0.f, 1.f}, -slope));
    for (int row = 0; row < 4; ++row) {
        for (int k = 0; k < 4 - row; ++k) {
            loose("crate", wood_, StepSurface::Wood, 60.f,
                  {0.f, 0.3f + 0.602f * static_cast<f32>(row), -kCarLane + 0.65f * (static_cast<f32>(k) - 0.5f * static_cast<f32>(3 - row))}, glm::vec3(0.6f));
        }
    }
    for (const f32 x : {-4.f, 4.f}) fixed("bump", line_, StepSurface::Stone, {x, 0.f, kTruckLane}, {0.5f, 0.12f, 4.f});

    // For the car to go into, off the lanes.
    fixed("concrete block", white_, StepSurface::Stone, {8.f, 0.75f, 1.2f}, {1.f, 1.5f, 3.f});

    makeCar();
    makeBike();
    makeTruck();
}

MaterialHandle VehicleDemo::paint(std::string_view name, const glm::vec3& color, f32 roughness, f32 metallic) {
    auto m = scene_.gpu().createMaterial({.name = std::string(name), .baseColorFactor = glm::vec4(color, 1.f), .metallicFactor = metallic, .roughnessFactor = roughness});
    return m ? *m : MaterialHandle{};
}

Entity VehicleDemo::part(Entity parent, MaterialHandle material, const glm::vec3& at, const glm::vec3& size, const glm::quat& rotation) {
    const Entity e = scene_.createEntity("part", parent, Transform{.position = at, .rotation = rotation, .scale = size});
    scene_.setMesh(e, box_, material);
    scene_.setDentable(e, boxData_);
    return e;
}

DamagePart& VehicleDemo::weak(Driver& d, Entity entity, DamagePartKind kind) { return d.damage.parts.emplace_back(DamagePart{.entity = entity, .kind = kind}); }

void VehicleDemo::fixed(std::string_view name, MaterialHandle material, StepSurface surface, const glm::vec3& at, const glm::vec3& size, const glm::quat& rotation) {
    const Entity e = scene_.createEntity(name, kNullEntity, Transform{.position = origin_ + at, .rotation = rotation, .scale = size});
    scene_.setMesh(e, box_, material);
    scene_.setRigidBody(e, {.surface = surface}); // no shapes: a box around the mesh
}

void VehicleDemo::loose(std::string_view name, MaterialHandle material, StepSurface surface, f32 density, const glm::vec3& at, const glm::vec3& size) {
    const Transform t{.position = origin_ + at, .scale = size};
    const Entity e = scene_.createEntity(name, kNullEntity, t);
    scene_.setMesh(e, box_, material);
    const BodyDesc desc{.type = BodyType::Dynamic, .density = density, .surface = surface};
    scene_.setRigidBody(e, desc);
    things_.push_back({e, t, desc});
}

/// The wheel and what shows it: an entity at its center, with a tire and a rim below.
void VehicleDemo::addWheel(Driver& d, const WheelDesc& wheel) {
    const Entity e = scene_.createEntity("wheel", d.entity, Transform{.position = wheel.position});
    const f32 r = wheel.radius;
    const Entity tire = scene_.createEntity("tire", e, Transform{.scale = {wheel.width, r, r}});
    scene_.setMesh(tire, drum_, rubber_);
    const Entity rim = scene_.createEntity("rim", e, Transform{.scale = {wheel.width + 0.02f, 0.66f * r, 0.66f * r}});
    scene_.setMesh(rim, drum_, dark_);
    for (int k = 0; k < 3; ++k) part(e, steel_, glm::vec3(0.f), {wheel.width + 0.04f, 1.3f * r, 0.13f * r}, turn({1.f, 0.f, 0.f}, 60.f * static_cast<f32>(k)));
    // Measured from what is seen, as one would for a model from a file.
    WheelDesc w = wheel;
    const WheelDesc seen = scene_.measureWheel(d.entity, e);
    w.position = seen.position;
    w.radius = seen.radius;
    d.desc.wheels.push_back(w);
    d.wheels.push_back(e);
}

void VehicleDemo::place(Driver& d) {
    d.desc.surfaceSink = VehicleDesc::softGround();
    scene_.repair(d.entity);
    scene_.setTransform(d.entity, d.start);
    scene_.setRigidBody(d.entity, d.body);
    scene_.setVehicle(d.entity, d.desc, d.wheels);
    if (!scene_.vehicleLights(d.entity)) scene_.setVehicleLights(d.entity, d.lamps);
    if (!scene_.damage(d.entity)) scene_.setDamage(d.entity, d.damage);
}

void VehicleDemo::lamp(Driver& d, VehicleLampKind kind, const glm::vec3& at, const glm::vec3& size) {
    const MaterialHandle glass = kind == VehicleLampKind::Tail ? tail_ : kind == VehicleLampKind::Left || kind == VehicleLampKind::Right ? amber_ : line_;
    d.lamps.push_back({.kind = kind, .entity = part(d.entity, glass, at, size), .castShadows = kind == VehicleLampKind::Head && d.name == "car"});
}

void VehicleDemo::lights(bool on) {
    for (const Driver* d : {&drivers_[0], &drivers_[1], &drivers_[2], &trailer_}) {
        VehicleLights* l = scene_.vehicleLights(d->entity);
        if (!l) continue;
        l->on = on;
        l->indicator = on ? VehicleIndicator::Left : VehicleIndicator::Off; // round and round it goes
    }
}

void VehicleDemo::makeCar() {
    Driver& d = drivers_[0];
    d = {.name = "car", .lane = kCarLane, .straight = 14.f, .bend = 11.f, .distance = 6.f};
    // Ahead is -Z; the lanes begin toward +X.
    d.start = {.position = lane(d.lane, 2.f).first, .rotation = turn({0.f, 1.f, 0.f}, -90.f)};
    d.entity = scene_.createEntity("car", kNullEntity, d.start);
    part(d.entity, red_, {0.f, 0.62f, 0.f}, {1.62f, 0.4f, 3.9f});
    part(d.entity, dark_, {0.f, 0.4f, 0.f}, {1.35f, 0.2f, 3.9f});
    part(d.entity, dark_, {0.f, 1.02f, 0.35f}, {1.3f, 0.4f, 1.6f}); // what is behind the windows
    part(d.entity, red_, {0.f, 1.25f, 0.35f}, {1.44f, 0.05f, 1.7f});
    const auto hang = [&](Entity e, f32 toughness, f32 mass, const glm::vec3& hinge, const glm::vec3& axis, f32 opens) {
        DamagePart& p = weak(d, e);
        p.toughness = toughness;
        p.mass = mass;
        p.hinge = hinge;
        p.axis = axis;
        p.opens = opens;
    };
    hang(part(d.entity, red_, {0.f, 0.84f, -1.3f}, {1.56f, 0.05f, 1.25f}), 2.2f, 18.f, {0.f, 0.84f, -0.68f}, {1.f, 0.f, 0.f}, 1.2f); // hood
    hang(part(d.entity, red_, {0.f, 0.84f, 1.6f}, {1.56f, 0.05f, 0.68f}), 1.6f, 15.f, {0.f, 0.84f, 1.26f}, {-1.f, 0.f, 0.f}, 1.2f);   // trunk lid
    hang(part(d.entity, dark_, {0.f, 0.48f, -2.02f}, {1.7f, 0.2f, 0.16f}), 1.3f, 9.f, {0.8f, 0.48f, -2.02f}, {0.f, 0.f, 1.f}, 0.22f);
    hang(part(d.entity, dark_, {0.f, 0.48f, 2.02f}, {1.7f, 0.2f, 0.16f}), 1.3f, 9.f, {0.8f, 0.48f, 2.02f}, {0.f, 0.f, 1.f}, 0.22f);
    for (const f32 x : {-1.f, 1.f}) {
        const Entity door = part(d.entity, red_, {0.83f * x, 0.63f, 0.2f}, {0.05f, 0.42f, 1.2f});
        hang(door, 1.2f, 22.f, {0.83f * x, 0.63f, -0.4f}, {0.f, x, 0.f}, 1.1f);
        hang(part(d.entity, dark_, {0.92f * x, 0.9f, -0.42f}, {0.18f, 0.1f, 0.06f}), 0.4f, 1.f, {}, {}, 0.f); // mirror
        weak(d, part(d.entity, glass_, {0.69f * x, 1.03f, 0.35f}, {0.04f, 0.38f, 1.62f}), DamagePartKind::Glass);
    }
    weak(d, part(d.entity, glass_, {0.f, 1.04f, -0.6f}, {1.38f, 0.04f, 0.56f}, turn({1.f, 0.f, 0.f}, -45.f)), DamagePartKind::Glass);
    weak(d, part(d.entity, glass_, {0.f, 1.04f, 1.24f}, {1.38f, 0.04f, 0.44f}, turn({1.f, 0.f, 0.f}, 65.f)), DamagePartKind::Glass);
    for (const f32 x : {-0.62f, 0.62f}) {
        lamp(d, VehicleLampKind::Head, {x, 0.69f, -1.96f}, {0.32f, 0.14f, 0.04f});
        lamp(d, VehicleLampKind::Tail, {x, 0.7f, 1.96f}, {0.36f, 0.12f, 0.04f});
        lamp(d, VehicleLampKind::Reverse, {0.6f * x, 0.7f, 1.96f}, {0.1f, 0.1f, 0.04f});
        for (const f32 z : {-1.95f, 1.95f}) lamp(d, x < 0.f ? VehicleLampKind::Left : VehicleLampKind::Right, {1.25f * x, 0.68f, z}, {0.08f, 0.13f, 0.06f});
    }
    d.body = {.type = BodyType::Dynamic,
              .shapes = {PhysicsShape::box({0.85f, 0.26f, 2.1f}, {0.f, 0.6f, 0.f}), PhysicsShape::box({0.7f, 0.2f, 0.95f}, {0.f, 1.05f, 0.3f})},
              .mass = 1200.f, .massOffset = {0.f, -0.2f, 0.f}, .friction = 0.3f, .surface = StepSurface::Metal};
    d.desc.antiRoll = 0.5f;
    for (const f32 z : {-1.32f, 1.3f}) {
        for (const f32 x : {-0.78f, 0.78f}) {
            const bool front = z < 0.f;
            addWheel(d, {.position = {x, 0.34f, z}, .radius = 0.34f, .width = 0.22f, .drive = front ? 0.f : 1.f, .steer = front ? 0.6f : 0.f, .handBrake = front ? 0.f : 1.f});
        }
    }
    place(d);
}

void VehicleDemo::makeBike() {
    Driver& d = drivers_[1];
    d = {.name = "motorcycle", .lane = kBikeLane, .straight = 17.f, .bend = 13.f, .distance = 4.5f};
    d.start = {.position = lane(d.lane, 2.f).first, .rotation = turn({0.f, 1.f, 0.f}, -90.f)};
    d.entity = scene_.createEntity("motorcycle", kNullEntity, d.start);
    part(d.entity, dark_, {0.f, 0.5f, 0.02f}, {0.26f, 0.36f, 0.5f});
    part(d.entity, blue_, {0.f, 0.84f, -0.2f}, {0.26f, 0.24f, 0.55f}, turn({1.f, 0.f, 0.f}, 8.f));
    part(d.entity, dark_, {0.f, 0.83f, 0.42f}, {0.22f, 0.1f, 0.7f});
    part(d.entity, steel_, {0.f, 0.68f, -0.58f}, {0.12f, 0.75f, 0.06f}, turn({1.f, 0.f, 0.f}, 24.f));
    part(d.entity, dark_, {0.f, 1.03f, -0.42f}, {0.68f, 0.04f, 0.04f});
    seatRider();
    lamp(d, VehicleLampKind::Head, {0.f, 0.9f, -0.62f}, {0.15f, 0.15f, 0.05f});
    lamp(d, VehicleLampKind::Tail, {0.f, 0.84f, 0.78f}, {0.16f, 0.07f, 0.03f});
    d.body = {.type = BodyType::Dynamic,
              .shapes = {PhysicsShape::box({0.16f, 0.26f, 0.6f}, {0.f, 0.68f, 0.05f}), PhysicsShape::ball(0.24f, {0.f, 1.3f, 0.1f})},
              .mass = 260.f, .massOffset = {0.f, -0.2f, 0.f}, .friction = 0.3f, .surface = StepSurface::Metal};
    d.desc.leans = true;
    d.desc.torque = 75.f;
    d.desc.idleRpm = 1200.f;
    d.desc.maxRpm = 9500.f;
    d.desc.gears = {2.7f, 1.8f, 1.35f, 1.1f, 0.95f};
    d.desc.drag = 0.3f;
    addWheel(d, {.position = {0.f, 0.31f, -0.74f}, .radius = 0.31f, .width = 0.1f, .steer = 0.52f, .springFrequency = 2.f, .suspension = {0.f, -1.f, -0.45f}, .mass = 8.f});
    addWheel(d, {.position = {0.f, 0.31f, 0.7f}, .radius = 0.31f, .width = 0.14f, .drive = 1.f, .handBrake = 1.f, .springFrequency = 2.f, .mass = 10.f});
    place(d);
}

/// On the saddle, hands on the bars.
void VehicleDemo::seatRider() {
    const Entity bike = drivers_[1].entity;
    if (rider_ == kNullEntity) {
        rider_ = scene_.instantiate(robot_);
        if (!scene_.valid(rider_)) return;
        scene_.setRagdoll(rider_);
    }
    scene_.recover(rider_, 0.f);
    scene_.setParent(rider_, bike);
    scene_.setTransform(rider_, {.position = {0.f, 0.1f, 0.34f}, .rotation = turn({0.f, 1.f, 0.f}, 180.f)});
    std::vector<Entity> all{rider_};
    for (usize k = 0; k < all.size(); ++k) {
        for (const Entity c : scene_.children(all[k])) all.push_back(c);
        const std::string_view name = scene_.name(all[k]);
        const f32 out = name.ends_with("L") ? 1.f : -1.f;
        const auto bend = [&](f32 forward, f32 outward = 0.f) { scene_.setRotation(all[k], turn({1.f, 0.f, 0.f}, -forward) * turn({0.f, 0.f, 1.f}, out * outward)); };
        if (name == "spine") bend(-42.f);
        else if (name == "neck") bend(34.f);
        else if (name.starts_with("arm")) bend(92.f, 3.f);
        else if (name.starts_with("forearm")) bend(8.f);
        else if (name.starts_with("thigh")) bend(58.f, 9.f);
        else if (name.starts_with("shin")) bend(-82.f);
    }
    riding_ = true;
}

void VehicleDemo::throwRider() {
    if (!riding_) return;
    riding_ = false;
    ++thrown_;
    (void)scene_.goLimp(rider_, {.muscles = 0.15f, .off = drivers_[1].entity});
    const glm::mat4 there = scene_.worldMatrix(rider_);
    scene_.setParent(rider_, kNullEntity);
    scene_.setWorldMatrix(rider_, there);
}

void VehicleDemo::makeTruck() {
    Driver& d = drivers_[2];
    d = {.name = "truck", .lane = kTruckLane, .straight = 11.f, .bend = 7.5f, .distance = 13.f};
    d.start = {.position = lane(d.lane, 4.f).first, .rotation = turn({0.f, 1.f, 0.f}, -90.f)};
    d.entity = scene_.createEntity("truck", kNullEntity, d.start);
    part(d.entity, blue_, {0.f, 1.75f, -2.1f}, {2.3f, 1.9f, 1.7f});
    weak(d, part(d.entity, glass_, {0.f, 2.15f, -2.96f}, {2.05f, 0.75f, 0.06f}), DamagePartKind::Glass);
    d.damage.toughness = 1.5f;
    part(d.entity, dark_, {0.f, 0.8f, 0.f}, {1.f, 0.26f, 5.9f});
    part(d.entity, white_, {0.f, 1.75f, 1.05f}, {2.3f, 1.6f, 4.1f});
    for (const f32 x : {-0.9f, 0.9f}) {
        lamp(d, VehicleLampKind::Head, {x, 0.95f, -2.97f}, {0.3f, 0.2f, 0.04f});
        lamp(d, VehicleLampKind::Tail, {x, 0.85f, 3.12f}, {0.3f, 0.14f, 0.04f});
    }
    d.body = {.type = BodyType::Dynamic,
              .shapes = {PhysicsShape::box({1.15f, 0.95f, 0.85f}, {0.f, 1.75f, -2.1f}), PhysicsShape::box({1.15f, 0.95f, 2.05f}, {0.f, 1.6f, 1.05f})},
              .mass = 7000.f, .massOffset = {0.f, -0.7f, 0.f}, .friction = 0.3f, .surface = StepSurface::Metal};
    d.desc.torque = 1100.f;
    d.desc.idleRpm = 600.f;
    d.desc.maxRpm = 2600.f;
    d.desc.gears = {6.5f, 4.2f, 2.9f, 2.f, 1.4f, 1.f};
    d.desc.reverseGear = 6.f;
    d.desc.finalDrive = 4.1f;
    d.desc.brake = 7.f;
    d.desc.drag = 3.f;
    d.desc.antiRoll = 0.8f;
    d.desc.steerTime = 0.6f;
    for (const f32 z : {-2.f, 1.2f, 2.25f}) {
        for (const f32 x : {-0.98f, 0.98f}) {
            const bool front = z < 0.f;
            addWheel(d, {.position = {x, 0.5f, z}, .radius = 0.5f, .width = front ? 0.3f : 0.42f, .drive = front ? 0.f : 1.f, .steer = front ? 0.65f : 0.f,
                         .handBrake = front ? 0.f : 1.f, .springFrequency = 1.9f, .springDamping = 0.6f, .mass = 70.f});
        }
    }
    place(d);

    // The trailer rolls on wheels nobody drives; a joint pulls it.
    Driver& t = trailer_;
    t = {.name = "trailer"};
    t.start = {.position = d.start.position - glm::vec3(7.1f, 0.f, 0.f), .rotation = d.start.rotation};
    t.entity = scene_.createEntity("trailer", kNullEntity, t.start);
    part(t.entity, white_, {0.f, 1.65f, 0.f}, {2.3f, 1.8f, 5.f});
    part(t.entity, dark_, {0.f, 0.68f, 0.f}, {1.f, 0.16f, 5.f});
    part(t.entity, dark_, {0.f, 0.65f, -3.f}, {0.14f, 0.12f, 1.6f});
    for (const f32 x : {-0.9f, 0.9f}) lamp(t, VehicleLampKind::Tail, {x, 0.9f, 2.52f}, {0.3f, 0.14f, 0.04f});
    t.body = {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({1.15f, 0.95f, 2.5f}, {0.f, 1.6f, 0.f})}, .mass = 3000.f, .massOffset = {0.f, -0.7f, 0.f},
              .friction = 0.3f, .surface = StepSurface::Metal};
    t.desc.brake = 6.f;
    t.desc.antiRoll = 0.8f;
    t.desc.drag = 1.f;
    t.desc.hold = false; // the truck holds it
    for (const f32 z : {-0.6f, 0.6f}) {
        for (const f32 x : {-0.98f, 0.98f}) addWheel(t, {.position = {x, 0.45f, z}, .radius = 0.45f, .width = 0.3f, .springFrequency = 1.9f, .springDamping = 0.6f, .mass = 50.f});
    }
    place(t);
}

/// Once both bodies are there.
void VehicleDemo::hitch() {
    Physics& p = *scene_.physics();
    const BodyHandle a = scene_.body(drivers_[2].entity), b = scene_.body(trailer_.entity);
    if (p.valid(hitch_) || !a.valid() || !b.valid()) return;
    const glm::vec3 at = trailer_.start.position + trailer_.start.rotation * glm::vec3(0.f, 0.65f, -3.8f);
    if (const auto j = p.createJoint({.type = JointType::Point, .a = a, .b = b, .anchor = at})) hitch_ = *j;
    else log::error("--vehicles: {}", j.error().message);
}

/// The place on a lane `along` meters from its start, and the way ahead there.
std::pair<glm::vec3, glm::vec3> VehicleDemo::lane(f32 radius, f32 along) const {
    const f32 bend = glm::pi<f32>() * radius, straight = 2.f * kStraight, round = 2.f * (bend + straight);
    f32 s = std::fmod(along, round);
    if (s < 0.f) s += round;
    const f32 side = s >= straight + bend ? -1.f : 1.f; // the second half mirrors the first
    if (side < 0.f) s -= straight + bend;
    glm::vec3 at, ahead;
    if (s < straight) {
        at = {s - kStraight, 0.f, radius};
        ahead = {1.f, 0.f, 0.f};
    } else {
        const f32 a = (s - straight) / radius;
        at = {kStraight + radius * std::sin(a), 0.f, radius * std::cos(a)};
        ahead = {std::cos(a), 0.f, -std::sin(a)};
    }
    return {origin_ + side * at, side * ahead};
}

/// Look some way ahead on the lane, and steer there.
VehicleInput VehicleDemo::follow(const Driver& d) const {
    const Transform& t = scene_.transform(d.entity);
    const glm::vec3 at = t.position - origin_;
    // How far along it is.
    const f32 bend = glm::pi<f32>() * d.lane, straight = 2.f * kStraight;
    f32 along;
    if (std::abs(at.x) <= kStraight) {
        along = at.z > 0.f ? at.x + kStraight : straight + bend + kStraight - at.x;
    } else {
        const f32 a = at.x > 0.f ? std::atan2(at.x - kStraight, at.z) : std::atan2(-(at.x + kStraight), -at.z);
        along = straight + d.lane * a + (at.x > 0.f ? 0.f : straight + bend);
    }
    const VehicleState s = scene_.physics()->state(scene_.vehicle(d.entity));
    f32 base = 0.f, lock = 0.f;
    for (const WheelDesc& w : d.desc.wheels) {
        base = std::max(base, std::abs(w.position.z - d.desc.wheels.front().position.z));
        lock = std::max(lock, w.steer);
    }
    const glm::vec3 to = glm::inverse(t.rotation) * (lane(d.lane, along + 2.f + base + 0.45f * std::max(s.speed, 0.f)).first - t.position);
    const f32 curve = 2.f * to.x / std::max(to.x * to.x + to.z * to.z, 1.f);
    // Slow down before the bends.
    const auto speedAt = [&](f32 l) { return std::abs(lane(d.lane, l).second.z) > 0.01f ? d.bend : d.straight; };
    const f32 wanted = std::min(speedAt(along), speedAt(along + 1.2f * std::max(s.speed, 0.f)));
    VehicleInput in{.steer = std::clamp(std::atan(curve * base) / lock, -1.f, 1.f)};
    if (s.speed < wanted) in.throttle = std::clamp(0.5f * (wanted - s.speed) + 0.1f, 0.f, 1.f);
    else in.brake = std::clamp(0.25f * (s.speed - wanted - 0.5f), 0.f, 0.6f);
    return in;
}

void VehicleDemo::beforeStep(f32 dt) {
    time_ += dt;
    if (const BodyHandle b = scene_.body(drivers_[0].entity); crashIn_ > 0.f && b.valid()) {
        crashIn_ = 0.f;
        // Ahead of it is only the left half of the car's way.
        scene_.physics()->setPose(b, {.position = origin_ + glm::vec3(-6.f, 0.02f, 0.f), .rotation = turn({0.f, 1.f, 0.f}, -90.f)});
        scene_.physics()->setVelocity(b, {crashSpeed_, 0.f, 0.f});
        scene_.physics()->setAngularVelocity(b, glm::vec3(0.f));
    }
    if (const BodyHandle b = scene_.body(drivers_[1].entity); b.valid()) bikeVelocity_ = scene_.physics()->velocity(b);
    hitch();
    for (usize k = 0; k < drivers_.size(); ++k) {
        const Driver& d = drivers_[k];
        if (!scene_.vehicle(d.entity).valid()) continue;
        if (VehicleInput* in = scene_.vehicleInput(d.entity)) *in = manual_[k] ? (watched_ == k ? input_ : VehicleInput{}) : drifting_ && k == 0 ? VehicleInput{.throttle = 1.f, .steer = 1.f} : follow(d);
    }
    // The trailer brakes with the truck.
    if (VehicleInput* in = scene_.vehicleInput(trailer_.entity); in && scene_.vehicle(drivers_[2].entity).valid())
        in->brake = scene_.physics()->state(scene_.vehicle(drivers_[2].entity)).brake;
}

void VehicleDemo::afterStep(f32 dt) {
    const Physics& p = *scene_.physics();
    // A blow or a fall throws the rider off, who goes on as fast as before it.
    if (const BodyHandle b = scene_.body(drivers_[1].entity); riding_ && b.valid()) {
        const glm::vec3 change = (p.velocity(b) - bikeVelocity_) * glm::vec3(1.f, 0.f, 1.f);
        if (glm::length(change) > 3.5f || (p.pose(b).rotation * glm::vec3(0.f, 1.f, 0.f)).y < 0.35f) throwRider();
    }
    for (usize k = 0; k < drivers_.size() + 1; ++k) {
        Driver& d = k < drivers_.size() ? drivers_[k] : trailer_;
        const VehicleHandle v = scene_.vehicle(d.entity);
        if (!p.valid(v)) return;
        const VehicleState s = p.state(v);
        d.fastest = std::max(d.fastest, std::abs(s.speed));
        d.covered += std::abs(s.speed) * dt;
        d.air += s.wheelsOnGround == 0 ? dt : 0.f;
    }
}

void VehicleDemo::update(Input& input) {
    if (input.wasKeyPressed(Key::C)) {
        watched_ = (watched_ + 1) % (kFree + 1);
        view_.reset();
    }
    if (watched_ == kFree) return;
    const auto down = [&](Key k) { return input.isKeyDown(k) ? 1.f : 0.f; };
    input_ = {.throttle = down(Key::Up) - down(Key::Down), .steer = down(Key::Right) - down(Key::Left), .handBrake = down(Key::Space)};
    if (input_.throttle != 0.f || input_.steer != 0.f || input_.handBrake != 0.f) manual_[watched_] = true;
    if (input.wasKeyPressed(Key::T)) throwRider();
    if (input.wasKeyPressed(Key::R)) {
        if (watched_ == 1) seatRider();
        // Back on its wheels, where it is.
        const Driver& d = drivers_[watched_];
        const glm::vec3 ahead = scene_.transform(d.entity).rotation * glm::vec3(0.f, 0.f, -1.f);
        scene_.patch<Transform>(d.entity, [&](Transform& t) {
            t.position.y = origin_.y + 0.3f;
            t.rotation = glm::angleAxis(std::atan2(-ahead.x, -ahead.z), glm::vec3(0.f, 1.f, 0.f));
        });
        if (const BodyHandle b = scene_.body(d.entity); b.valid()) {
            scene_.physics()->setVelocity(b, glm::vec3(0.f));
            scene_.physics()->setAngularVelocity(b, glm::vec3(0.f));
        }
    }
}

std::optional<VehicleDemo::View> VehicleDemo::chase(f32 dt) {
    if (watched_ == kFree) return std::nullopt;
    const Driver& d = drivers_[watched_];
    const Transform& t = scene_.transform(d.entity);
    glm::vec3 ahead = t.rotation * glm::vec3(0.f, 0.f, -1.f);
    ahead.y = 0.f;
    if (glm::length(ahead) < 0.1f) ahead = {1.f, 0.f, 0.f};
    ahead = glm::normalize(ahead);
    const glm::vec3 target = t.position + glm::vec3(0.f, 0.16f * d.distance + 0.4f, 0.f);
    const glm::vec3 eye = target - ahead * d.distance + glm::vec3(0.f, 0.28f * d.distance, 0.f);
    if (!view_) view_ = View{eye, target};
    // Its direction follows, its distance does not lag.
    const glm::vec3 now = glm::mix(glm::normalize(view_->eye - view_->target), glm::normalize(eye - target), 1.f - std::exp(-4.f * dt));
    view_ = View{target + glm::normalize(now) * glm::distance(eye, target), target};
    return view_;
}

void VehicleDemo::reset() {
    if (Physics* p = scene_.physics()) p->destroyJoint(hitch_);
    hitch_ = {};
    for (Driver& d : drivers_) place(d);
    place(trailer_);
    seatRider();
    for (const Thing& t : things_) {
        scene_.setTransform(t.entity, t.start);
        scene_.setRigidBody(t.entity, t.desc);
    }
    manual_ = {};
    view_.reset();
}

void VehicleDemo::samples(GroundEffects& effects) {
    static constexpr std::pair<StepSurface, glm::vec3> kSheets[] = {
        {StepSurface::Grass, {0.12f, 0.2f, 0.06f}}, {StepSurface::Dirt, {0.3f, 0.21f, 0.13f}},   {StepSurface::Sand, {0.62f, 0.5f, 0.34f}},
        {StepSurface::Gravel, {0.4f, 0.36f, 0.3f}}, {StepSurface::Stone, {0.16f, 0.16f, 0.17f}}, {StepSurface::Snow, {0.85f, 0.88f, 0.92f}}};
    u64 id = 1000;
    f32 x = -7.5f;
    for (const auto& [surface, color] : kSheets) {
        const glm::vec3 at{x, 0.02f, 0.f};
        fixed("sample", paint("sample", color, 0.95f), surface, at, {2.9f, 0.04f, 7.f});
        const GroundLook& look = effects.settings.looks[static_cast<usize>(surface)];
        for (int band = 0; band < 3; ++band, ++id) {
            TrackLook what = band == 1 ? look.skid : look.track;
            if (band == 1) what.depth += look.track.depth;
            if (band == 2) what = {.color = {0.3f, 0.21f, 0.13f}, .cover = 0.7f, .tread = 1.f}; // mud from elsewhere
            for (int k = 0; k <= 60; ++k) {
                const f32 s = static_cast<f32>(k) / 60.f, bend = 0.25f * std::sin(5.f * s);
                const glm::vec3 p = origin_ + at + glm::vec3(-0.9f + 0.85f * static_cast<f32>(band) + bend, 0.02f, 3.2f - 6.4f * s);
                effects.track(id, {.position = p, .across = 0.11f * glm::normalize(glm::vec3(1.f, 0.f, 0.2f * std::cos(5.f * s))),
                                   .strength = band == 2 ? 1.f - s : 1.f, .look = what});
            }
            effects.endTrack(id);
        }
        x += 3.f;
    }
}

void VehicleDemo::crash(f32 speed) {
    crashSpeed_ = speed;
    crashIn_ = 1.f;
    drifting_ = false;
    manual_[0] = true;
    watched_ = 0;
    input_ = {};
    scene_.repair(drivers_[0].entity);
}

void VehicleDemo::drift() {
    drifting_ = true;
    VehicleDesc& e = drivers_[0].desc;
    e.antiSpin = e.antiSkid = e.steerAssist = false;
    e.torque = 800.f;
    scene_.setVehicle(drivers_[0].entity, e, drivers_[0].wheels);
}

void VehicleDemo::sound(WorldSounds& sounds, f32 alpha) const {
    const Physics& p = *scene_.physics();
    for (usize k = 0; k < drivers_.size(); ++k) sounds.drive(static_cast<u32>(k), p, scene_.vehicle(drivers_[k].entity), alpha);
}

void VehicleDemo::report() const {
    for (const Driver* d : {&drivers_[0], &drivers_[1], &drivers_[2], &trailer_}) {
        const glm::vec3 up = scene_.transform(d->entity).rotation * glm::vec3(0.f, 1.f, 0.f);
        log::info("Vehicles: the {} covered {:.0f} m, up to {:.1f} m/s, {:.2f} s in the air, {}, {:.2f} m of dents", d->name, d->covered, d->fastest, d->air, up.y > 0.5f ? "upright" : "FALLEN OVER",
                  scene_.damage(d->entity) ? scene_.damage(d->entity)->taken : 0.f);
    }
    log::info("Vehicles: the trailer is {}; {:.2f} ms a step", scene_.physics()->valid(hitch_) ? "hitched" : "LOOSE", scene_.physics()->stats().stepMs);
}

void VehicleDemo::gui() {
    bool on = scene_.vehicleLights(drivers_[0].entity)->on;
    if (ImGui::Checkbox("lights", &on)) lights(on);
    ImGui::TextWrapped("Arrows: drive, Space: hand brake, R: back on the wheels, C: the next one, T: throw the rider off the motorcycle");
    static constexpr const char* kNames[] = {"car", "motorcycle", "truck", "free camera"};
    int shown = static_cast<int>(watched_);
    if (ImGui::Combo("look at", &shown, kNames, IM_ARRAYSIZE(kNames))) {
        watched_ = static_cast<usize>(shown);
        view_.reset();
    }
    if (ImGui::Button("start over##vehicles")) reset();
    ImGui::SameLine();
    if (ImGui::Button("crash the car")) crash(crashSpeed_);
    ImGui::SameLine();
    if (ImGui::Button("repair all")) {
        for (const Driver& d : drivers_) scene_.repair(d.entity);
        scene_.repair(trailer_.entity);
    }
    ImGui::SliderFloat("crash at (m/s)", &crashSpeed_, 3.f, 35.f, "%.0f");
    const Physics& p = *scene_.physics();
    for (usize k = 0; k < drivers_.size(); ++k) {
        Driver& d = drivers_[k];
        const VehicleHandle v = scene_.vehicle(d.entity);
        if (!p.valid(v)) continue;
        ImGui::PushID(static_cast<int>(k));
        const VehicleState s = p.state(v);
        ImGui::Text("%s: %3.0f km/h, %4.0f rpm, gear %d, slides %.1f m/s", kNames[k], static_cast<f64>(s.speed * 3.6f), static_cast<f64>(s.rpm), s.gear, static_cast<f64>(s.slide));
        ImGui::SameLine();
        bool alone = !manual_[k];
        if (ImGui::Checkbox("drives itself", &alone)) manual_[k] = !alone;
        if (const Damage* broken = scene_.damage(d.entity); broken && broken->taken > 0.f) {
            const auto lost = std::ranges::count_if(broken->parts, [](const Damage::Part& q) { return q.lost; });
            const auto flat = std::ranges::count_if(broken->condition.wheels, [](const WheelCondition& w) { return w.air < 0.5f; });
            ImGui::Text("  engine %.0f %%, %d parts lost, %d tires flat", static_cast<f64>(100.f * broken->condition.engine), static_cast<int>(lost), static_cast<int>(flat));
        }
        if (watched_ == k && ImGui::TreeNode("help and tuning")) {
            VehicleDesc& e = d.desc;
            bool changed = ImGui::Checkbox("steering assistant", &e.steerAssist);
            changed |= ImGui::Checkbox("anti-lock brakes", &e.antiLock);
            changed |= ImGui::Checkbox("traction control", &e.antiSpin);
            changed |= ImGui::Checkbox("stability control", &e.antiSkid);
            changed |= ImGui::SliderFloat("torque (N·m)", &e.torque, 20.f, 3000.f, "%.0f", ImGuiSliderFlags_Logarithmic);
            changed |= ImGui::SliderFloat("anti-roll", &e.antiRoll, 0.f, 1.5f);
            f32 grip = e.wheels[0].grip, spring = e.wheels[0].springFrequency;
            if (ImGui::SliderFloat("grip", &grip, 0.2f, 2.f)) {
                for (WheelDesc& w : e.wheels) w.grip = grip;
                changed = true;
            }
            if (ImGui::SliderFloat("springs (Hz)", &spring, 0.8f, 4.f)) {
                for (WheelDesc& w : e.wheels) w.springFrequency = spring;
                changed = true;
            }
            if (changed) scene_.setVehicle(d.entity, e, d.wheels);
            ImGui::TreePop();
        }
        ImGui::PopID();
    }
}

} // namespace sandbox
