#include "rail_demo.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace sandbox {

using namespace iroha;

namespace {

constexpr f32 kStraight = 290.f, kRadius = 75.f;
constexpr f32 kRail = 0.72f; // of the rails' tops over the grass
constexpr std::array<const char*, 8> kEvents{"coupled", "uncoupled", "couplers broken", "bumps", "collisions", "derailed", "obstacles hit", "switches forced"};

/// Around X, radius and width 1.
MeshHandle makeDrum(GpuScene& gpu) {
    constexpr u32 kAround = 32;
    std::vector<Vertex> vertices;
    std::vector<u32> indices;
    for (u32 i = 0; i <= kAround; ++i) {
        const f32 u = static_cast<f32>(i) / kAround, a = u * glm::two_pi<f32>();
        const glm::vec3 out(0.f, std::cos(a), std::sin(a));
        for (const f32 x : {-0.5f, 0.5f}) vertices.push_back({.position = out + glm::vec3(x, 0.f, 0.f), .normal = out, .tangent = {1.f, 0.f, 0.f, 1.f}, .uv = {x + 0.5f, u}});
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

const glm::quat kAlong = glm::angleAxis(glm::half_pi<f32>(), glm::vec3(0.f, 1.f, 0.f)); // a drum that lies along the car

} // namespace

RailDemo::RailDemo(Scene& scene, MeshHandle box, const glm::vec3& origin) : scene_(scene), box_(box), drum_(makeDrum(scene.gpu())), origin_(origin) {
    grass_ = paint("meadow", {0.13f, 0.2f, 0.06f}, 1.f);
    ballast_ = paint("ballast", {0.24f, 0.22f, 0.2f}, 1.f);
    wood_ = paint("sleepers", {0.13f, 0.09f, 0.06f}, 0.9f);
    rust_ = paint("rails", {0.36f, 0.31f, 0.28f}, 0.35f, 0.85f);
    steel_ = paint("wheels", {0.4f, 0.4f, 0.42f}, 0.4f, 0.9f);
    dark_ = paint("bogies", {0.03f, 0.03f, 0.033f}, 0.7f);
    red_ = paint("train red", {0.45f, 0.03f, 0.025f}, 0.3f, 0.05f);
    cream_ = paint("train cream", {0.72f, 0.66f, 0.5f}, 0.35f, 0.05f);
    green_ = paint("freight green", {0.08f, 0.18f, 0.1f}, 0.55f);
    glass_ = paint("train windows", {0.02f, 0.03f, 0.04f}, 0.06f);
    yellow_ = paint("shunter yellow", {0.75f, 0.42f, 0.02f}, 0.4f, 0.05f);
    tank_ = paint("tank", {0.55f, 0.56f, 0.58f}, 0.25f, 0.9f);
    concrete_ = paint("platform", {0.42f, 0.41f, 0.38f}, 0.9f);
    railway_ = Railway::create(scene_.physics());
    scene_.setRailway(railway_.get());
    lay();
    makeLoco();
    for (u32 k = 0; k < 4; ++k) makeCoach(k);
    shunter_ = cars_.size();
    makeShunter();
    for (u32 k = 0; k < 3; ++k) makeFreight(k);
    put();
}

RailDemo::~RailDemo() { scene_.setRailway(nullptr); }

MaterialHandle RailDemo::paint(std::string_view name, const glm::vec3& color, f32 roughness, f32 metallic) {
    auto m = scene_.gpu().createMaterial({.name = std::string(name), .baseColorFactor = glm::vec4(color, 1.f), .metallicFactor = metallic, .roughnessFactor = roughness});
    return m ? *m : MaterialHandle{};
}

Entity RailDemo::part(Entity parent, MaterialHandle material, const glm::vec3& at, const glm::vec3& size, const glm::quat& rotation) {
    const Entity e = scene_.createEntity("part", parent, Transform{.position = at, .rotation = rotation, .scale = size});
    scene_.setMesh(e, box_, material);
    return e;
}

Entity RailDemo::drum(Entity parent, MaterialHandle material, const glm::vec3& at, const glm::vec3& size, const glm::quat& rotation) {
    const Entity e = scene_.createEntity("drum", parent, Transform{.position = at, .rotation = rotation, .scale = size});
    scene_.setMesh(e, drum_, material);
    return e;
}

void RailDemo::fixed(std::string_view name, MaterialHandle material, StepSurface surface, const glm::vec3& at, const glm::vec3& size) {
    const Entity e = scene_.createEntity(name, kNullEntity, Transform{.position = origin_ + at, .scale = size});
    scene_.setMesh(e, box_, material);
    scene_.setRigidBody(e, {.surface = surface});
}

void RailDemo::lay() {
    fixed("meadow", grass_, StepSurface::Grass, {0.f, -0.5f, 0.f}, {kStraight + 2.f * kRadius + 130.f, 1.f, 2.f * kRadius + 130.f});

    // The oval begins toward +X on the near side, and is cut where the siding leaves it and comes back.
    Railway& r = *railway_;
    const f32 z = kRadius + 6.f;
    RailPath oval(origin_ + glm::vec3(-0.5f * kStraight, kRail, z), -glm::half_pi<f32>());
    oval.ease(25.f).straight(kStraight).turn(kRadius, glm::pi<f32>()).straight(kStraight).turn(kRadius, glm::pi<f32>());
    const f32 leaves = 30.f;
    RailPath side(origin_ + glm::vec3(-0.5f * kStraight + leaves, kRail, z), -glm::half_pi<f32>());
    side.ease(10.f).turn(140.f, -0.21f).turn(140.f, 0.21f).straight(74.f).turn(140.f, 0.21f).turn(140.f, -0.21f);
    const f32 along = side.position().x - (origin_.x - 0.5f * kStraight + leaves);

    main_ = *r.addTrack({.name = "main", .points = oval.points(), .loop = true, .cantSpeed = 16.f});
    main_ = *r.split(main_, leaves);
    round_ = *r.split(main_, along);
    siding_ = *r.addTrack({.name = "siding", .points = side.points(), .startDirection = glm::vec3(1.f, 0.f, 0.f), .endDirection = glm::vec3(1.f, 0.f, 0.f), .roughness = 2.f});
    const std::array west{TrackTip{main_, false}, TrackTip{siding_, false}}, east{TrackTip{main_, true}, TrackTip{siding_, true}};
    const auto a = r.addSwitch({round_, true}, west, "west"), b = r.addSwitch({round_, false}, east, "east");
    if (!a || !b) log::error("--trains: {}", !a ? a.error().message : b.error().message);
    switches_ = {a.value_or(SwitchHandle{}), b.value_or(SwitchHandle{})};

    const RailTrackLook look{.rails = rust_, .sleepers = wood_, .bed = ballast_, .mesh = {.bedDepth = 0.6f}};
    (void)scene_.createTrack("main track", main_, look);
    (void)scene_.createTrack("round track", round_, look);
    (void)scene_.createTrack("siding", siding_, look);

    // On the inner side, 1.75 m from the middle of the track.
    fixed("platform", concrete_, StepSurface::Stone, {10.f, 0.5f * (kRail + 0.55f), z - 1.75f - 2.f}, {130.f, kRail + 0.55f, 4.f});
    for (int k = 0; k < 9; ++k) {
        const f32 x = -45.f + 13.f * static_cast<f32>(k);
        part(kNullEntity, dark_, origin_ + glm::vec3(x, 2.9f, z - 4.6f), {0.16f, 3.3f, 0.16f});
    }
    part(kNullEntity, green_, origin_ + glm::vec3(7.f, 4.6f, z - 4.3f), {112.f, 0.16f, 3.4f});
}

RailDemo::Car& RailDemo::make(std::string_view name, TrackHandle track, f32 distance) {
    Car& c = cars_.emplace_back();
    c.name = name;
    c.start = {track, distance, true};
    c.entity = scene_.createEntity(name);
    return c;
}

/// An entity at the pivot, on the rails, and its axles below it.
void RailDemo::bogie(Car& c, f32 along, u32 axles, f32 radius) {
    const Entity b = scene_.createEntity("bogie", c.entity, Transform{.position = {0.f, 0.f, -along}});
    const f32 apart = 2.6f * radius, half = 0.5f * apart * static_cast<f32>(axles - 1);
    for (const f32 x : {-1.02f, 1.02f}) part(b, dark_, {x, radius + 0.08f, 0.f}, {0.14f, 0.3f, 2.f * half + 1.f});
    part(b, dark_, {0.f, radius + 0.12f, 0.f}, {1.9f, 0.26f, 0.5f});
    for (u32 k = 0; k < axles; ++k) {
        const Entity axle = scene_.createEntity("axle", b, Transform{.position = {0.f, radius, -half + apart * static_cast<f32>(k)}});
        drum(axle, dark_, glm::vec3(0.f), {1.5f, 0.09f, 0.09f});
        for (const f32 x : {-0.753f, 0.753f}) {
            drum(axle, steel_, {x, 0.f, 0.f}, {0.13f, radius, radius});
            drum(axle, dark_, {x, 0.f, 0.f}, {0.14f, 0.78f * radius, 0.78f * radius});
            part(axle, steel_, {x, 0.f, 0.f}, {0.145f, 1.5f * radius, 0.1f}); // spokes, to see it roll
            part(axle, steel_, {x, 0.f, 0.f}, {0.145f, 0.1f, 1.5f * radius});
        }
        c.parts.wheels.push_back(axle);
    }
    c.parts.bogies.push_back(b);
}

void RailDemo::finish(Car& c, f32 length, f32 mass, const glm::vec3& low, const glm::vec3& high) {
    // Couplers, and what one would do for a model from a file.
    for (const f32 z : {-1.f, 1.f}) {
        part(c.entity, dark_, {0.f, 0.95f, z * (0.5f * length - 0.3f)}, {0.22f, 0.24f, 0.6f});
        for (const f32 x : {-0.85f, 0.85f}) drum(c.entity, dark_, {x, 1.05f, z * (0.5f * length - 0.04f)}, {0.08f, 0.22f, 0.22f}, kAlong);
    }
    const RailCarDesc seen = scene_.measureRailCar(c.entity, c.parts.wheels);
    c.desc.length = length;
    c.desc.width = seen.width;
    c.desc.rail = seen.rail;
    c.desc.bogies = seen.bogies;
    c.desc.wheelRadius = seen.wheelRadius;
    c.desc.centerHeight = seen.centerHeight;
    c.desc.mass = mass;
    c.body = {.type = BodyType::Kinematic, .shapes = {PhysicsShape::box(0.5f * (high - low), 0.5f * (low + high))}, .mass = mass, .friction = 0.4f, .surface = StepSurface::Metal};
}

void RailDemo::makeLoco() {
    Car& c = make("locomotive", main_, 150.f);
    const Entity e = c.entity;
    constexpr f32 kLength = 18.f;
    part(e, dark_, {0.f, 1.2f, 0.f}, {2.5f, 0.35f, 17.f});
    part(e, dark_, {0.f, 0.75f, 0.f}, {2.2f, 0.65f, 5.f});               // tank
    part(e, red_, {0.f, 2.35f, 0.f}, {2.75f, 2.f, 15.2f});
    part(e, cream_, {0.f, 2.25f, 0.f}, {2.78f, 0.35f, 15.25f});           // band
    part(e, dark_, {0.f, 3.5f, 0.f}, {2.4f, 0.32f, 14.8f});               // roof
    for (const f32 z : {-4.f, 0.f, 4.f}) drum(e, dark_, {0.f, 3.72f, z}, {0.12f, 0.75f, 0.75f}, glm::angleAxis(glm::half_pi<f32>(), glm::vec3(0.f, 0.f, 1.f))); // fans
    for (const f32 s : {-1.f, 1.f}) {
        // Noses: a slanted window over a low front.
        part(e, red_, {0.f, 1.95f, s * 7.95f}, {2.6f, 1.2f, 0.9f});
        part(e, glass_, {0.f, 2.98f, s * 7.75f}, {2.35f, 0.95f, 0.08f}, glm::angleAxis(-s * 0.3f, glm::vec3(1.f, 0.f, 0.f)));
        for (const f32 x : {-0.95f, 0.95f}) part(e, cream_, {x, 1.75f, s * 8.41f}, {0.3f, 0.3f, 0.04f});
        part(e, yellow_, {0.f, 1.5f, s * 8.42f}, {2.4f, 0.12f, 0.04f});
        for (const f32 x : {-1.385f, 1.385f}) part(e, glass_, {x, 2.85f, s * 6.6f}, {0.03f, 0.7f, 0.9f});
        for (int k = 0; k < 4; ++k) part(e, dark_, {s * 1.385f, 2.8f, -3.6f + 2.4f * static_cast<f32>(k)}, {0.03f, 0.75f, 1.6f}); // grilles
    }
    bogie(c, 5.4f, 3, 0.52f);
    bogie(c, -5.4f, 3, 0.52f);
    c.desc.power = 2.2e6f;
    c.desc.force = 2.4e5f;
    c.desc.maxSpeed = 40.f;
    finish(c, kLength, 84000.f, {-1.4f, 0.4f, -8.6f}, {1.4f, 3.75f, 8.6f});
}

void RailDemo::makeCoach(u32 number) {
    constexpr f32 kLength = 23.f;
    Car& c = make("coach " + std::to_string(number + 1), main_, 150.f - 0.5f * (18.f + kLength) - kLength * static_cast<f32>(number));
    const Entity e = c.entity;
    part(e, dark_, {0.f, 1.05f, 0.f}, {2.5f, 0.3f, 22.2f});
    part(e, dark_, {0.f, 0.8f, 1.f}, {2.2f, 0.5f, 6.f});
    part(e, red_, {0.f, 1.65f, 0.f}, {2.85f, 1.f, 22.4f});
    part(e, glass_, {0.f, 2.55f, 0.f}, {2.79f, 0.85f, 22.2f});
    part(e, cream_, {0.f, 3.2f, 0.f}, {2.85f, 0.5f, 22.4f});
    drum(e, dark_, {0.f, 3.2f, 0.f}, {22.35f, 0.72f, 1.36f}, kAlong * glm::angleAxis(0.f, glm::vec3(1.f, 0.f, 0.f)));
    // Posts between the windows, and doors at the ends.
    for (int k = 0; k <= 10; ++k) {
        const f32 z = -8.5f + 1.7f * static_cast<f32>(k);
        part(e, cream_, {0.f, 2.55f, z}, {2.85f, 0.9f, 0.3f});
    }
    for (const f32 z : {-10.f, 10.f}) {
        part(e, cream_, {0.f, 2.55f, z + (z > 0.f ? 0.95f : -0.95f)}, {2.85f, 0.9f, 0.55f});
        part(e, dark_, {0.f, 2.1f, z}, {2.87f, 2.f, 1.f});
        part(e, glass_, {0.f, 2.6f, z}, {2.89f, 0.7f, 0.6f});
    }
    for (const f32 z : {-11.35f, 11.35f}) part(e, dark_, {0.f, 2.1f, z}, {1.3f, 2.1f, 0.3f}); // gangways
    bogie(c, 8.2f, 2, 0.46f);
    bogie(c, -8.2f, 2, 0.46f);
    finish(c, kLength, 42000.f, {-1.42f, 0.5f, -11.2f}, {1.42f, 3.9f, 11.2f});
}

void RailDemo::makeShunter() {
    Car& c = make("shunter", siding_, 60.f);
    const Entity e = c.entity;
    constexpr f32 kLength = 9.5f;
    part(e, dark_, {0.f, 1.15f, 0.f}, {2.5f, 0.4f, 9.f});
    part(e, yellow_, {0.f, 1.95f, -1.4f}, {1.7f, 1.2f, 5.4f});
    part(e, yellow_, {0.f, 2.15f, 2.6f}, {2.5f, 1.6f, 2.2f});
    part(e, glass_, {0.f, 3.2f, 2.6f}, {2.44f, 0.6f, 2.14f});
    for (const f32 x : {-1.2f, 1.2f}) {
        for (const f32 z : {1.55f, 3.65f}) part(e, yellow_, {x, 3.2f, z}, {0.12f, 0.6f, 0.12f});
    }
    part(e, dark_, {0.f, 3.56f, 2.6f}, {2.7f, 0.12f, 2.5f});
    drum(e, dark_, {0.f, 2.8f, -2.4f}, {0.7f, 0.14f, 0.14f}, glm::angleAxis(glm::half_pi<f32>(), glm::vec3(0.f, 0.f, 1.f)));
    for (int k = 0; k < 5; ++k) part(e, dark_, {0.f, 2.f, -3.4f + 0.6f * static_cast<f32>(k)}, {1.74f, 0.7f, 0.3f});
    // Two axles in the frame, no bogies.
    for (const f32 z : {-2.4f, 2.4f}) bogie(c, -z, 1, 0.5f);
    c.desc.power = 4e5f;
    c.desc.force = 1.1e5f;
    c.desc.maxSpeed = 14.f;
    c.desc.throttleTime = 1.5f;
    finish(c, kLength, 44000.f, {-1.25f, 0.5f, -4.5f}, {1.25f, 3.6f, 4.5f});
}

void RailDemo::makeFreight(u32 number) {
    constexpr f32 kLength = 13.f;
    Car& c = make(number == 0 ? "tank car" : number == 1 ? "gondola" : "boxcar", siding_, 84.f + (kLength + (number > 0 ? 0.6f : 0.f)) * static_cast<f32>(number));
    const Entity e = c.entity;
    part(e, dark_, {0.f, 1.15f, 0.f}, {2.4f, 0.28f, 12.2f});
    if (number == 0) {
        drum(e, tank_, {0.f, 2.55f, 0.f}, {11.f, 1.25f, 1.25f}, kAlong);
        drum(e, dark_, {0.f, 3.85f, 0.f}, {0.3f, 0.35f, 0.35f}, glm::angleAxis(glm::half_pi<f32>(), glm::vec3(0.f, 0.f, 1.f)));
        for (const f32 z : {-3.8f, 3.8f}) part(e, dark_, {0.f, 1.5f, z}, {2.3f, 0.6f, 0.4f});
    } else if (number == 1) {
        for (const f32 x : {-1.32f, 1.32f}) {
            part(e, green_, {x, 1.95f, 0.f}, {0.08f, 1.3f, 12.f});
            for (int k = 0; k <= 8; ++k) part(e, green_, {1.05f * x, 1.95f, -5.8f + 1.45f * static_cast<f32>(k)}, {0.1f, 1.3f, 0.14f});
        }
        for (const f32 z : {-5.96f, 5.96f}) part(e, green_, {0.f, 1.95f, z}, {2.7f, 1.3f, 0.08f});
        for (int k = 0; k < 5; ++k) part(e, wood_, {-1.f + 0.5f * static_cast<f32>(k), 2.f + 0.13f * static_cast<f32>(k % 2), 0.f}, {0.46f, 1.4f, 11.f});
    } else {
        part(e, red_, {0.f, 2.55f, 0.f}, {2.75f, 2.5f, 12.f});
        part(e, dark_, {0.f, 3.85f, 0.f}, {2.6f, 0.14f, 12.1f});
        for (const f32 x : {-1.4f, 1.4f}) part(e, cream_, {x, 2.5f, 0.f}, {0.06f, 2.2f, 2.8f});
    }
    bogie(c, 4.2f, 2, 0.44f);
    bogie(c, -4.2f, 2, 0.44f);
    c.desc.slack = 0.06f;
    finish(c, kLength, 24000.f + 12000.f * static_cast<f32>(number), {-1.37f, 0.5f, -6.1f}, {1.37f, number == 1 ? 2.6f : 3.85f, 6.1f});
}

void RailDemo::put() {
    for (const Car& c : cars_) {
        scene_.setRigidBody(c.entity, c.body);
        scene_.setRailCar(c.entity, c.desc, c.start, c.parts);
    }
    coupled_ = false;
    passed_ = waits_ = 0.f;
}

void RailDemo::reset() {
    put();
    manual_ = {};
    input_ = {};
    stops_ = true;
    speed_ = 13.f;
    throwSwitches(0);
}

void RailDemo::rush(f32 speed) {
    speed_ = speed;
    stops_ = false;
}

void RailDemo::throwSwitches(u32 branch) {
    for (const SwitchHandle s : switches_) (void)railway_->setSwitch(s, branch);
}

/// To the platform and on, as a driver would.
RailInput RailDemo::automatic(f32 dt) {
    RailInput in{.on = true, .speed = speed_};
    const RailCarState s = railway_->state(scene_.railCar(cars_[0].entity));
    if (s.derailed) return {};
    if (!stops_) return in;
    // Where the locomotive stops: near the far end of the main track.
    const f32 stop = 150.f, all = railway_->length(main_) + railway_->length(round_);
    if (waits_ > 0.f) {
        waits_ -= dt;
        in.speed = 0.f;
        if (waits_ <= 0.f) passed_ = 40.f;
        return in;
    }
    if (passed_ > 0.f) { // on its way out
        passed_ -= std::abs(s.speed) * dt;
        return in;
    }
    f32 left = 1000.f;
    if (s.place.track == main_) left = stop - s.place.distance;
    else if (s.place.track == round_) left = railway_->length(round_) - s.place.distance + stop;
    if (left < -5.f) left += all;
    if (left < 1.f) {
        waits_ = 10.f;
        ++stopped_;
        in.speed = 0.f;
        return in;
    }
    in.speed = std::min(speed_, std::sqrt(2.f * 0.45f * std::max(left - 0.4f, 0.f)) + 0.15f);
    return in;
}

void RailDemo::beforeStep(f32 dt) {
    time_ += dt;
    Railway& r = *railway_;
    if (!coupled_ && r.valid(scene_.railCar(cars_.back().entity))) {
        coupled_ = true;
        for (usize k = 0; k + 1 < shunter_; ++k) (void)r.couple(scene_.railCar(cars_[k].entity), false, 2.f);
    }
    if (RailInput* in = scene_.railInput(cars_[0].entity)) *in = manual_[0] ? input_[0] : automatic(dt);
    if (RailInput* in = scene_.railInput(cars_[shunter_].entity)) *in = manual_[1] ? input_[1] : RailInput{};
}

void RailDemo::skip(f32 seconds) {
    constexpr f32 kStep = 1.f / 60.f;
    for (; seconds > 0.f; seconds -= kStep) {
        beforeStep(kStep);
        scene_.stepPhysics(kStep);
        afterStep();
    }
}

void RailDemo::afterStep() {
    for (const RailEvent& e : railway_->events()) ++heard_[static_cast<usize>(e.kind)];
    const RailCarState s = railway_->state(scene_.railCar(cars_[0].entity));
    if (s.derailed) return;
    fastest_ = std::max(fastest_, std::abs(s.speed));
    side_ = std::max(side_, std::abs(s.side));
}

void RailDemo::update(Input& input) {
    if (input.wasKeyPressed(Key::C)) watched_ = (watched_ + 1) % (kFree + 1);
    if (watched_ == kFree) return;
    if (input.wasKeyPressed(Key::V)) throwSwitches(1u - railway_->branch(switches_[0]));
    const usize who = watched_ == 3 ? 1 : 0;
    const auto down = [&](Key k) { return input.isKeyDown(k); };
    if (down(Key::Up) || down(Key::Down) || down(Key::Space) || down(Key::X)) manual_[who] = true;
    if (!manual_[who]) return;
    input_[who] = {.on = true, .throttle = (down(Key::Up) ? 1.f : 0.f) - (down(Key::Down) ? 1.f : 0.f), .brake = down(Key::Space) ? 1.f : 0.f, .emergency = down(Key::X)};
}

std::optional<RailDemo::View> RailDemo::look() const {
    if (watched_ >= kFree) return std::nullopt;
    const auto at = [&](usize car, const glm::vec3& p) {
        const Transform& t = scene_.transform(cars_[car].entity);
        return t.position + t.rotation * p;
    };
    if (watched_ == 0) return View{at(0, {11.f, 4.5f, -15.f}), at(0, {0.f, 1.8f, 5.f})};
    if (watched_ == 1) return View{at(0, {0.5f, 3.f, -8.4f}), at(0, {0.5f, 2.6f, -30.f})};
    if (watched_ == 2) return View{origin_ + glm::vec3(62.f, kRail + 2.4f, kRadius + 1.5f), at(0, {0.f, 2.f, 0.f})};
    return View{at(shunter_, {9.f, 5.f, 11.f}), at(shunter_, {0.f, 1.5f, -4.f})};
}

void RailDemo::gui() {
    Railway& r = *railway_;
    static constexpr const char* kViews[] = {"beside the train", "in its cab", "on the platform", "the shunter", "free"};
    ImGui::Text("camera (C): %s", kViews[watched_]);
    for (const usize k : {usize{0}, shunter_}) {
        const RailCarHandle h = scene_.railCar(cars_[k].entity);
        const RailCarState s = r.state(h);
        ImGui::Text("%s: %.0f km/h, %zu cars, %.0f kN, brake %.2f, %.1f m/s² aside%s", cars_[k].name.c_str(), static_cast<double>(s.speed * 3.6f), r.train(h).size(),
                    static_cast<double>(s.force / 1000.f), static_cast<double>(s.brake), static_cast<double>(s.side), s.derailed ? ", DERAILED" : "");
    }
    ImGui::TextUnformatted("up, down: pull; Space: brake; X: emergency; V: switches");
    if (ImGui::Button("back to the timetable")) manual_ = {};
    ImGui::SliderFloat("speed (m/s)", &speed_, 2.f, 35.f);
    ImGui::Checkbox("stops at the platform", &stops_);
    int branch = static_cast<int>(r.branch(switches_[0]));
    if (ImGui::Combo("switches", &branch, "main track\0siding\0")) throwSwitches(static_cast<u32>(branch));
    if (ImGui::Button("uncouple the last coach")) (void)r.uncouple(scene_.railCar(cars_[shunter_ - 1].entity), true);
    ImGui::SameLine();
    if (ImGui::Button("drop the shunter's cars")) (void)r.uncouple(scene_.railCar(cars_[shunter_].entity), true);
    ImGui::SameLine();
    if (ImGui::Button("start again##trains")) reset();
    ImGui::SliderFloat("grip of the rails", &r.settings.adhesion, 0.02f, 0.4f);
    ImGui::Checkbox("no slipping", &r.settings.antiSlip);
    ImGui::SameLine();
    ImGui::Checkbox("trains can derail", &r.settings.derail);
}

void RailDemo::report() const {
    std::string all;
    for (usize k = 0; k < heard_.size(); ++k) {
        if (heard_[k] > 0) all += ", " + std::to_string(heard_[k]) + " " + kEvents[k];
    }
    log::info("--trains: {:.1f} s, up to {:.1f} m/s, {:.2f} m/s² aside{}", time_, fastest_, side_, all);
}

} // namespace sandbox
