#include "physics_test.hpp"

#include <iroha/iroha.hpp>

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

namespace sandbox {

using namespace iroha;

namespace {

constexpr f32 kStep = 1.f / 60.f;
constexpr f32 kNan = std::numeric_limits<f32>::quiet_NaN();

struct Checks {
    int done = 0, failed = 0;
    void operator()(bool ok, std::string_view what, f32 value = 0.f) {
        ++done;
        if (ok) return;
        ++failed;
        log::error("physics test: {} ({})", what, value);
    }
    bool good(bool ok, std::string_view what) {
        (*this)(ok, what);
        return ok;
    }
};

std::unique_ptr<Physics> makeWorld(i32 threads = 2) {
    auto p = Physics::create({.threads = threads});
    if (!p) {
        log::error("physics test: {}", p.error().message);
        return nullptr;
    }
    return std::move(*p);
}

BodyHandle put(Physics& p, const BodyDesc& desc) {
    const auto b = p.createBody(desc);
    if (!b) log::error("physics test: {}", b.error().message);
    return b ? *b : BodyHandle{};
}

BodyHandle floorOf(Physics& p, StepSurface surface = StepSurface::Stone) {
    return put(p, {.shapes = {PhysicsShape::box({50.f, 0.5f, 50.f})}, .position = {0.f, -0.5f, 0.f}, .surface = surface});
}

BodyHandle crate(Physics& p, const glm::vec3& at, f32 half = 0.5f) {
    return put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(glm::vec3(half))}, .position = at, .surface = StepSurface::Wood});
}

void run(Physics& p, f32 seconds) {
    for (int k = 0; k < static_cast<int>(std::lround(seconds / kStep)); ++k) p.step(kStep);
}

glm::quat about(const glm::vec3& axis, f32 degrees) { return glm::angleAxis(glm::radians(degrees), axis); }

void testBodies(Checks& check) {
    auto world = makeWorld();
    if (!world) return check(false, "a world can be made");
    Physics& p = *world;
    const BodyHandle ball = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.5f)}, .position = {0.f, 100.f, 0.f}, .linearDamping = 0.f});
    run(p, 1.f);
    const f32 fallen = 100.f - p.pose(ball).position.y;
    check(std::abs(fallen - 4.905f) < 0.1f, "a ball falls 4.9 m in the first second", fallen);
    check(std::abs(p.velocity(ball).y + 9.81f) < 0.05f, "and is then 9.8 m/s fast", p.velocity(ball).y);
    check(std::abs(p.mass(ball) - 500.f * 0.523599f) < 1.f, "its mass is volume x density", p.mass(ball));
    const f32 half = p.pose(ball, 0.5f).position.y;
    check(std::abs(half - 0.5f * (p.pose(ball, 0.f).position.y + p.pose(ball).position.y)) < 1e-4f, "poses between two steps", half);

    // A tower stands and falls asleep.
    floorOf(p);
    std::vector<BodyHandle> tower;
    for (int k = 0; k < 10; ++k) tower.push_back(crate(p, {10.f, 0.5f + static_cast<f32>(k), 0.f}));
    int woken = 0, ends = 0;
    for (int k = 0; k < 300; ++k) {
        p.step(kStep);
        for (const Contact& c : p.contacts()) ends += c.began || c.a == ball || c.b == ball ? 0 : 1;
    }
    const glm::vec3 top = p.pose(tower.back()).position;
    check(glm::distance(top, glm::vec3(10.f, 9.5f, 0.f)) < 0.1f, "a tower of ten crates stands", top.y);
    for (const BodyHandle b : tower) woken += p.active(b) ? 1 : 0;
    check(woken == 0, "and sleeps", static_cast<f32>(woken));
    check(ends == 0, "sleeping on something is still touching it", static_cast<f32>(ends));
    check(p.touching(tower[0], tower[1]) && !p.touching(tower[0], tower[2]), "touching() while asleep");
    check(p.touching(tower[4]).size() == 2, "touching(body) lists both neighbors", static_cast<f32>(p.touching(tower[4]).size()));
    p.destroyBody(tower[0]);
    check(!p.valid(tower[0]), "a destroyed body is no longer valid");
    int gone = 0;
    for (int k = 0; k < 120; ++k) {
        p.step(kStep);
        for (const Contact& c : p.contacts()) gone += !c.began && (c.a == tower[0] || c.b == tower[0]) ? 1 : 0;
    }
    check(gone == 2, "what it touched is told that it is gone", static_cast<f32>(gone));
    check(p.pose(tower[1]).position.y < 0.7f, "taking the lowest crate brings the tower down", p.pose(tower[1]).position.y);
    const BodyHandle reused = crate(p, {-10.f, 5.f, 0.f});
    check(!p.valid(tower[0]) && p.valid(reused), "a reused place has another handle");

    // Slopes and friction.
    for (const f32 degrees : {20.f, 40.f}) {
        const glm::quat tilt = about({0.f, 0.f, 1.f}, degrees);
        const glm::vec3 at(-30.f, 30.f + degrees, 0.f);
        put(p, {.shapes = {PhysicsShape::box({5.f, 0.5f, 5.f})}, .position = at, .rotation = tilt});
        const glm::vec3 start = at + tilt * glm::vec3(0.f, 1.01f, 0.f);
        const BodyHandle b = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(glm::vec3(0.5f))}, .position = start, .rotation = tilt});
        run(p, 1.f);
        const f32 way = glm::distance(p.pose(b).position, start);
        if (degrees < 30.f) check(way < 0.05f, "friction 0.5 holds on 20 degrees", way);
        else check(way > 0.8f && way < 1.7f, "and slides on 40 degrees", way); // g (sin - 0.5 cos) / 2 = 1.27 m
    }

    // Bounce, forces, impulses.
    const BodyHandle rubber = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.2f)}, .position = {20.f, 2.2f, 0.f}, .bounce = 0.8f});
    f32 lowest = 9.f, back = 0.f;
    for (int k = 0; k < 90; ++k) {
        p.step(kStep);
        const f32 y = p.pose(rubber).position.y;
        if (y < lowest) lowest = y, back = 0.f;
        back = std::max(back, y);
    }
    check(back > 1.2f && back < 1.7f, "a ball with bounce 0.8 comes back to 0.64 of its height", back); // 0.2 + 2 x 0.64
    const BodyHandle pushed = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.5f)}, .position = {0.f, 50.f, 20.f}, .mass = 10.f, .linearDamping = 0.f, .gravityFactor = 0.f});
    p.addImpulse(pushed, {20.f, 0.f, 0.f});
    p.step(kStep);
    check(std::abs(p.velocity(pushed).x - 2.f) < 1e-3f, "20 N s move 10 kg at 2 m/s", p.velocity(pushed).x);
    for (int k = 0; k < 60; ++k) {
        p.addForce(pushed, {0.f, 0.f, 30.f});
        p.step(kStep);
    }
    check(std::abs(p.velocity(pushed).z - 3.f) < 0.01f, "30 N for a second: 3 m/s", p.velocity(pushed).z);
    p.addImpulse(pushed, {0.f, 5.f, 0.f}, p.centerOfMass(pushed) + glm::vec3(0.5f, 0.f, 0.f));
    p.step(kStep);
    check(p.angularVelocity(pushed).z > 0.5f, "a knock off center turns it", p.angularVelocity(pushed).z);
    p.setPose(pushed, {{0.f, 60.f, 0.f}, {1.f, 0.f, 0.f, 0.f}});
    check(p.pose(pushed, 0.f).position.y == 60.f, "setPose puts it there at once");
    p.setScale(pushed, glm::vec3(2.f));
    check(std::abs(p.localBounds(pushed).max.x - 1.f) < 0.01f && std::abs(p.mass(pushed) - 10.f) < 0.01f, "scaled twice as large", p.localBounds(pushed).max.x);
    p.setType(pushed, BodyType::Kinematic);
    p.setVelocity(pushed, {1.f, 0.f, 0.f});
    const f32 from = p.pose(pushed).position.x;
    run(p, 1.f);
    check(std::abs(p.pose(pushed).position.x - from - 1.f) < 0.02f, "a kinematic body goes on at its velocity", p.pose(pushed).position.x - from);

    // Thin wall, fast ball.
    put(p, {.shapes = {PhysicsShape::box({0.02f, 5.f, 5.f})}, .position = {5.f, 80.f, -30.f}});
    const BodyHandle bullet = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.05f)}, .position = {0.f, 80.f, -30.f}, .velocity = {200.f, 0.f, 0.f}, .continuous = true});
    run(p, 0.2f);
    check(p.pose(bullet).position.x < 5.f, "a continuous body does not pass a thin wall", p.pose(bullet).position.x);

    const auto locked = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({0.2f, 1.f, 0.2f})}, .position = {30.f, 1.2f, 0.f}, .angularVelocity = {0.f, 0.f, 3.f}, .lockRotation = true});
    run(p, 1.f);
    check(std::abs(p.pose(locked).rotation.w) > 0.99999f, "a body with locked rotation stays upright", p.pose(locked).rotation.w);

    // What must be refused.
    check(!p.createBody({}), "a body without shapes is refused");
    check(!p.createBody({.shapes = {PhysicsShape::ball(-1.f)}}), "a negative radius is refused");
    check(!p.createBody({.shapes = {PhysicsShape::ball(1.f)}, .position = {kNan, 0.f, 0.f}}), "a position that is not a number is refused");
    check(!p.createBody({.shapes = {PhysicsShape::of({})}}), "a shape without geometry is refused");
    check(!p.createHull(std::array{glm::vec3(0.f), glm::vec3(1.f)}), "a hull of two points is refused");
    check(!p.createMesh(std::array{glm::vec3(0.f), glm::vec3(1.f, 0.f, 0.f), glm::vec3(0.f, 0.f, 1.f)}, std::array{0u, 1u, 3u}), "an index out of range is refused");
    p.setVelocity(ball, glm::vec3(kNan));
    p.addForce({}, glm::vec3(1.f));
    p.destroyBody({});
    p.step(0.f);
    p.step(kStep);
    check(std::isfinite(p.pose(ball).position.y), "bad values are ignored");
}

void testGeometry(Checks& check) {
    auto world = makeWorld();
    if (!world) return;
    Physics& p = *world;
    // Two halves of a floor, wood and metal, facing up.
    const std::vector<glm::vec3> v = {{-5.f, 0.f, -5.f}, {0.f, 0.f, -5.f}, {5.f, 0.f, -5.f}, {-5.f, 0.f, 5.f}, {0.f, 0.f, 5.f}, {5.f, 0.f, 5.f}};
    const std::vector<u32> t = {0, 3, 1, 1, 3, 4, 1, 4, 2, 2, 4, 5};
    const std::vector<StepSurface> of = {StepSurface::Wood, StepSurface::Wood, StepSurface::Metal, StepSurface::Metal};
    const auto mesh = p.createMesh(v, t, of);
    check(mesh.has_value(), "a triangle mesh");
    if (!mesh) return;
    const BodyHandle plate = put(p, {.shapes = {PhysicsShape::of(*mesh)}, .position = {0.f, 2.f, 0.f}});
    p.destroyGeometry(*mesh); // the body keeps it
    check(!p.createBody({.shapes = {PhysicsShape::of(*mesh)}}), "destroyed geometry makes no new bodies");
    const auto wood = p.raycast({-2.f, 10.f, 0.5f}, {0.f, -2.f, 0.f}, 100.f), metal = p.raycast({2.f, 10.f, 0.5f}, {0.f, -1.f, 0.f}, 100.f);
    check(wood && wood->body == plate && std::abs(wood->distance - 8.f) < 1e-3f && std::abs(wood->position.y - 2.f) < 1e-3f, "a ray hits it", wood ? wood->distance : -1.f);
    check(wood && wood->surface == StepSurface::Wood && metal && metal->surface == StepSurface::Metal, "each triangle has its surface");
    check(wood && wood->normal.y > 0.999f, "the normal faces the ray", wood ? wood->normal.y : 0.f);
    const auto below = p.raycast({-2.f, 0.f, 0.5f}, {0.f, 1.f, 0.f}, 100.f);
    check(below && below->normal.y < -0.999f, "from behind, too", below ? below->normal.y : 0.f);
    check(!p.raycast({-2.f, 10.f, 0.5f}, {0.f, -1.f, 0.f}, 7.9f), "but not beyond its length");
    check(!p.raycast({-2.f, 10.f, 0.5f}, {0.f, -1.f, 0.f}, 100.f, {.ignore = plate}), "nor what it is to ignore");
    const auto ball = p.sweep(PhysicsShape::ball(0.5f), {{0.f, 10.f, 0.f}, {1.f, 0.f, 0.f, 0.f}}, {0.f, -1.f, 0.f}, 100.f);
    check(ball && std::abs(ball->distance - 7.5f) < 0.01f && ball->normal.y > 0.99f, "a swept ball stops at its radius", ball ? ball->distance : -1.f);

    // A hull: an octahedron falls and lands on the metal half.
    const auto hull = p.createHull(std::array{glm::vec3(0.5f, 0.f, 0.f), glm::vec3(-0.5f, 0.f, 0.f), glm::vec3(0.f, 0.5f, 0.f),
                                              glm::vec3(0.f, -0.5f, 0.f), glm::vec3(0.f, 0.f, 0.5f), glm::vec3(0.f, 0.f, -0.5f)});
    check(hull.has_value(), "a hull");
    if (!hull) return;
    const BodyHandle stone = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::of(*hull)}, .position = {2.5f, 4.f, 0.f}, .scale = {1.f, 2.f, 1.f}});
    check(std::abs(p.volume(stone) - 2.f / 6.f) < 0.02f, "scaled to twice its volume", p.volume(stone)); // octahedron: (4/3) r³ = 1/6
    Contact hit;
    for (int k = 0; k < 90; ++k) {
        p.step(kStep);
        for (const Contact& c : p.contacts())
            if (c.began && hit.speed == 0.f) hit = c;
    }
    const bool plateFirst = hit.a == plate;
    check((plateFirst ? hit.surfaceA : hit.surfaceB) == StepSurface::Metal, "a contact knows the triangle's surface");
    check(hit.speed > 3.5f && hit.speed < 5.5f, "and how hard they met", hit.speed); // from 1 m: 4.4 m/s
    check(std::abs(hit.mass - p.mass(stone)) < 1.f, "and the weight behind it", hit.mass);
    check((plateFirst ? hit.normal.y : -hit.normal.y) > 0.9f, "its normal points from a to b", hit.normal.y);

    // Terrain: a hill with a hole in it.
    constexpr u32 kX = 33, kZ = 21;
    std::vector<f32> heights(kX * kZ);
    const auto hill = [](f32 x, f32 z) { return 0.3f * x + 2.f * std::cos(0.2f * z); };
    for (u32 z = 0; z < kZ; ++z)
        for (u32 x = 0; x < kX; ++x) heights[z * kX + x] = hill(static_cast<f32>(x) - 16.f, 2.f * (static_cast<f32>(z) - 10.f));
    heights[5 * kX + 8] = kNan;
    std::vector<StepSurface> ground((kX - 1) * (kZ - 1), StepSurface::Grass);
    ground[10 * (kX - 1) + 20] = StepSurface::Snow;
    const auto field = p.createHeightField({.heights = heights, .size = {kX, kZ}, .spacing = {1.f, 2.f}, .surfaces = ground});
    check(field.has_value(), "a height field");
    if (!field) return;
    const BodyHandle terrain = put(p, {.shapes = {PhysicsShape::of(*field)}, .position = {100.f, 0.f, 0.f}});
    f32 worst = 0.f;
    for (f32 x = -15.f; x < 16.f; x += 1.f) {
        for (f32 z = -8.f; z < 19.f; z += 2.f) {
            const auto r = p.raycast({100.f + x, 50.f, z}, {0.f, -1.f, 0.f}, 100.f);
            if (z > -8.f || x > -4.f) worst = std::max(worst, r ? std::abs(r->position.y - hill(x, z)) : 99.f);
        }
    }
    check(worst < 0.01f, "rays find the terrain where it is", worst);
    check(!p.raycast({100.f - 8.f, 50.f, -10.f}, {0.f, -1.f, 0.f}, 100.f), "and its hole");
    check(!p.raycast({100.f, 50.f, 25.f}, {0.f, -1.f, 0.f}, 100.f), "and nothing past its edge");
    const auto snow = p.raycast({100.f + 4.5f, 50.f, 1.f}, {0.f, -1.f, 0.f}, 100.f);
    check(snow && snow->surface == StepSurface::Snow, "each square has its surface");
    check(!p.createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::of(*field)}}), "terrain cannot fall");
    const BodyHandle b = crate(p, {103.f, 8.f, 0.f}, 0.25f);
    run(p, 3.f);
    check(p.pose(b).position.y > hill(p.pose(b).position.x - 100.f, p.pose(b).position.z), "a crate lies on it", p.pose(b).position.y);

    // Several shapes: a table whose top is heavier than its foot stands.
    floorOf(p);
    PhysicsShape top = PhysicsShape::cylinder(0.6f, 0.03f, {0.f, 0.77f, 0.f});
    const BodyHandle table = put(p, {.type = BodyType::Dynamic, .shapes = {top, PhysicsShape::box({0.3f, 0.02f, 0.3f}, {0.f, 0.02f, 0.f}), PhysicsShape::cylinder(0.05f, 0.35f, {0.f, 0.39f, 0.f})}, .position = {0.f, 0.05f, 20.f}});
    run(p, 2.f);
    check(std::abs(p.pose(table).position.y) < 0.02f && std::abs(p.pose(table).rotation.w) > 0.999f, "a table of three parts stands", p.pose(table).position.y);
    check(p.overlap(PhysicsShape::ball(0.2f), {{0.f, 0.6f, 20.f}, {1.f, 0.f, 0.f, 0.f}}).size() == 1, "overlap finds the table's top");
    check(p.overlap(PhysicsShape::ball(0.15f), {{0.4f, 0.4f, 20.f}, {1.f, 0.f, 0.f, 0.f}}).empty(), "but not the air below it");
    check(p.bodiesIn({{0.3f, 0.3f, 19.9f}, {0.5f, 0.5f, 20.1f}}).size() == 1, "bodiesIn goes by its bounds");

    std::vector<PhysicsLine> lines;
    p.debugLines(lines, {0.f, 0.f, 20.f}, 2.f, 1000);
    check(lines.size() > 100 && lines.size() <= 1000, "debug lines", static_cast<f32>(lines.size()));
    (void)terrain;
}

void testContacts(Checks& check) {
    auto world = makeWorld();
    if (!world) return;
    Physics& p = *world;
    floorOf(p);
    const BodyHandle zone = put(p, {.shapes = {PhysicsShape::box(glm::vec3(1.f))}, .position = {0.f, 1.f, 0.f}, .sensor = true});
    const BodyHandle b = crate(p, {0.f, 0.3f, 0.f}, 0.25f);
    int entered = 0, left = 0;
    const auto count = [&](f32 seconds) {
        entered = left = 0;
        for (int k = 0; k < static_cast<int>(seconds / kStep); ++k) {
            p.step(kStep);
            for (const Contact& c : p.contacts()) {
                if (!c.sensor || (c.a != zone && c.b != zone)) continue;
                (c.began ? entered : left) += 1;
            }
        }
    };
    count(5.f);
    check(entered == 1 && left == 0 && !p.active(b), "a sensor notices a crate once, also while it sleeps", static_cast<f32>(entered * 10 + left));
    check(p.touching(zone).size() == 1 && p.touching(zone)[0] == b, "touching(sensor)");
    p.addImpulse(b, {0.f, p.mass(b) * 1.f, 0.f}); // wakes in the zone
    count(1.f);
    check(entered == 0 && left == 0, "waking is not entering", static_cast<f32>(entered * 10 + left));
    p.setVelocity(b, {8.f, 2.f, 0.f});
    count(1.5f);
    check(entered == 0 && left == 1, "and when it leaves", static_cast<f32>(entered * 10 + left));
    p.setPose(b, {{0.f, 0.3f, 0.f}, {1.f, 0.f, 0.f, 0.f}});
    count(0.2f);
    check(entered == 1, "and is put back", static_cast<f32>(entered));
    p.destroyBody(b);
    count(0.2f);
    check(left == 1, "and is gone", static_cast<f32>(left));

    // Layers.
    const BodyHandle table = put(p, {.shapes = {PhysicsShape::box({2.f, 0.1f, 2.f})}, .position = {10.f, 3.f, 0.f}, .layer = 3});
    p.setLayersCollide(3, 4, false);
    const BodyHandle ghost = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.2f)}, .position = {10.f, 4.f, 0.f}, .layer = 4});
    const BodyHandle solid = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.2f)}, .position = {11.f, 4.f, 0.f}, .layer = 5});
    run(p, 2.f);
    check(p.pose(ghost).position.y < 0.5f && p.pose(solid).position.y > 3.f, "layers decide who collides", p.pose(ghost).position.y);
    check(!p.raycast({10.f, 5.f, 0.f}, {0.f, -1.f, 0.f}, 1.95f, {.layers = ~(1u << 3)}), "and what a ray hits");
    check(p.raycast({10.f, 5.f, 0.f}, {0.f, -1.f, 0.f}, 1.95f).has_value(), "with all layers it hits");
    p.destroyBody(table);
    run(p, 1.f);
    check(p.pose(solid).position.y < 0.5f, "what stood on a destroyed body falls", p.pose(solid).position.y);

    const auto blocked = soundOcclusion(p);
    put(p, {.shapes = {PhysicsShape::box({0.1f, 3.f, 3.f})}, .position = {-20.f, 3.f, 0.f}});
    check(blocked({-25.f, 2.f, 0.f}, {-15.f, 2.f, 0.f}) == 1.f, "a wall muffles a sound");
    check(blocked({-25.f, 2.f, 20.f}, {-15.f, 2.f, 20.f}) == 0.f, "the air does not");
    const f32 edge = blocked({-25.f, 2.f, 3.f}, {-15.f, 2.f, 3.f});
    check(edge > 0.f && edge < 1.f, "its edge does in part", edge);
}

void testJoints(Checks& check) {
    auto world = makeWorld();
    if (!world) return;
    Physics& p = *world;
    // A pendulum: 2 m on a point of the world.
    const BodyHandle bob = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.1f)}, .position = {2.f, 10.f, 0.f}, .linearDamping = 0.f, .angularDamping = 0.f});
    const auto swing = p.createJoint({.type = JointType::Point, .a = bob, .anchor = {0.f, 10.f, 0.f}});
    check(swing.has_value(), "a point joint");
    f32 lowest = 99.f, off = 0.f;
    for (int k = 0; k < 120; ++k) {
        p.step(kStep);
        lowest = std::min(lowest, p.pose(bob).position.y);
        off = std::max(off, std::abs(glm::distance(p.pose(bob).position, glm::vec3(0.f, 10.f, 0.f)) - 2.f));
    }
    check(off < 0.02f && std::abs(lowest - 8.f) < 0.03f, "a pendulum keeps its length", off);

    // A door on a post: opens to its limit, no farther; its motor closes it.
    const BodyHandle post = put(p, {.shapes = {PhysicsShape::box({0.1f, 1.f, 0.1f})}, .position = {10.f, 1.f, 0.f}});
    const BodyHandle door = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({0.5f, 1.f, 0.03f})}, .position = {10.55f, 1.05f, 0.f}, .mass = 20.f});
    const auto hinge = p.createJoint({.type = JointType::Hinge, .a = door, .b = post, .anchor = {10.05f, 1.f, 0.f}, .axis = {0.f, 1.f, 0.f}, .min = 0.f, .max = 1.5f});
    check(hinge.has_value(), "a hinge");
    if (!hinge) return;
    p.setAngularVelocity(door, {0.f, 3.f, 0.f});
    f32 widest = 0.f;
    for (int k = 0; k < 120; ++k) {
        p.step(kStep);
        widest = std::max(widest, p.jointValue(*hinge));
    }
    check(widest > 1.4f && widest < 1.6f, "a door opens to its limit", widest);
    p.setMotorTarget(*hinge, 0.f, 200.f);
    run(p, 3.f);
    check(std::abs(p.jointValue(*hinge)) < 0.05f, "its motor shuts it", p.jointValue(*hinge));
    check(p.touching(door).empty(), "it does not collide with its post");
    p.setMotorSpeed(*hinge, 0.5f, 200.f);
    run(p, 1.f);
    check(std::abs(p.jointValue(*hinge) - 0.5f) < 0.07f, "a motor turns at its speed", p.jointValue(*hinge));

    // A slider with a motor against gravity.
    const BodyHandle lift = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({1.f, 0.1f, 1.f})}, .position = {20.f, 5.f, 0.f}, .mass = 100.f});
    const auto rail = p.createJoint({.type = JointType::Slider, .a = lift, .anchor = {20.f, 5.f, 0.f}, .axis = {0.f, 1.f, 0.f}, .min = -1.f, .max = 3.f});
    if (!rail) return check(false, "a slider");
    run(p, 2.f);
    check(std::abs(p.jointValue(*rail) + 1.f) < 0.05f, "a slider falls to its end", p.jointValue(*rail));
    p.setMotorSpeed(*rail, 1.f, 5000.f);
    run(p, 2.f);
    check(std::abs(p.jointValue(*rail) - 1.f) < 0.1f, "and its motor lifts it", p.jointValue(*rail));
    check(std::abs(p.pose(lift).rotation.w) > 0.9999f, "without turning", p.pose(lift).rotation.w);

    // A rope: slack until it is taut. It breaks under too much weight.
    const BodyHandle hung = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.2f)}, .position = {30.f, 9.f, 0.f}, .mass = 50.f});
    const auto rope = p.createJoint({.type = JointType::Distance, .a = hung, .anchor = {30.f, 9.f, 0.f}, .anchorB = glm::vec3(30.f, 10.f, 0.f), .min = 0.f, .max = 3.f, .breakForce = 30000.f});
    if (!rope) return check(false, "a rope");
    run(p, 3.f);
    check(std::abs(p.pose(hung).position.y - 7.f) < 0.05f && std::abs(p.jointValue(*rope) - 3.f) < 0.05f, "a rope holds at its length", p.pose(hung).position.y);
    p.addForce(hung, {0.f, -60000.f, 0.f});
    p.step(kStep);
    p.addForce(hung, {0.f, -60000.f, 0.f});
    p.step(kStep);
    check(!p.valid(*rope), "and breaks when pulled too hard");
    run(p, 1.f);
    check(p.pose(hung).position.y < 4.f, "then it falls", p.pose(hung).position.y);

    // Fixed and cone.
    const BodyHandle x = crate(p, {40.f, 20.f, 0.f}), y = crate(p, {41.f, 20.f, 0.f});
    const auto glue = p.createJoint({.type = JointType::Fixed, .a = x, .b = y, .anchor = {40.5f, 20.f, 0.f}});
    p.setAngularVelocity(x, {0.f, 0.f, 4.f});
    run(p, 1.f);
    check(glue && std::abs(glm::distance(p.pose(x).position, p.pose(y).position) - 1.f) < 0.02f && std::abs(glm::dot(p.pose(x).rotation, p.pose(y).rotation)) > 0.999f, "glued bodies stay together");
    const BodyHandle arm = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::capsule(0.1f, 0.4f)}, .position = {50.f, 20.6f, 0.f}});
    const auto cone = p.createJoint({.type = JointType::Cone, .a = arm, .anchor = {50.f, 20.f, 0.f}, .axis = {0.f, 1.f, 0.f}, .coneAngle = glm::radians(30.f)});
    p.addImpulse(arm, {5.f, 0.f, 0.f});
    f32 most = 0.f;
    for (int k = 0; k < 120; ++k) {
        p.step(kStep);
        most = std::max(most, glm::degrees(std::acos(std::clamp((p.pose(arm).rotation * glm::vec3(0.f, 1.f, 0.f)).y, -1.f, 1.f))));
    }
    check(cone && most > 25.f && most < 34.f, "a cone joint swings only so far", most);

    p.destroyBody(post);
    check(!p.valid(*hinge) && p.valid(*rail), "a joint goes with its body");
    p.destroyJoint(*rail);
    run(p, 1.f);
    check(p.pose(lift).position.y < 5.5f, "without its joint the lift falls", p.pose(lift).position.y);
    check(!p.createJoint({.a = bob, .b = bob}), "a body is not joined to itself");
    check(!p.createJoint({.a = floorOf(p)}), "nor the ground to the world");
}

/// What ragdolls are made of: muscles, and bodies that ignore each other.
void testMuscles(Checks& check) {
    const auto world = makeWorld();
    if (!world) return check(false, "a world");
    Physics& p = *world;
    const BodyHandle hook = put(p, {.shapes = {PhysicsShape::ball(0.05f)}, .position = {0.f, 5.f, 0.f}});
    const BodyHandle arm = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::capsule(0.05f, 0.25f, {0.f, -0.35f, 0.f})}, .position = {0.f, 5.f, 0.f}, .mass = 2.f});
    const auto joint = p.createJoint({.type = JointType::Cone, .a = arm, .b = hook, .anchor = {0.f, 5.f, 0.f}, .axis = {0.f, 1.f, 0.f}, .min = -1.f, .max = 1.f, .coneAngle = 2.f});
    if (!joint) return check(false, "a cone joint");
    const auto off = [&](const glm::quat& want) { return 2.f * std::acos(std::min(std::abs(glm::dot(p.pose(arm).rotation, want)), 1.f)); };
    const glm::quat out = glm::angleAxis(1.4f, glm::vec3(0.f, 0.f, 1.f)) * glm::angleAxis(0.6f, glm::vec3(0.f, 1.f, 0.f));
    p.setMotorTarget(*joint, out, 40.f);
    run(p, 2.f);
    check(off(out) < 0.06f, "a muscle holds an arm out, turned", off(out));
    p.setMotorTarget(*joint, out, 1.f);
    run(p, 3.f);
    check(off(out) > 0.5f, "a weak one does not", off(out));
    p.setMotorTarget(*joint, {kNan, 0.f, 0.f, 0.f}, 40.f);
    p.setMotorTarget(*joint, glm::angleAxis(1.f, glm::vec3(1.f, 0.f, 0.f)), 40.f);
    run(p, 2.f);
    p.motorOff(*joint);
    run(p, 0.05f);
    check(p.active(arm), "without one it falls");
    run(p, 0.4f);
    check(p.pose(arm).rotation.w > 0.9f, "back down", p.pose(arm).rotation.w);

    floorOf(p);
    const BodyHandle a = crate(p, {10.f, 0.5f, 0.f}), b = crate(p, {10.f, 2.f, 0.f});
    p.setCollide(a, b, false);
    p.setCollide(a, b, false);
    run(p, 1.5f);
    check(std::abs(p.pose(b).position.y - 0.5f) < 0.05f, "one falls through the other, onto the floor", p.pose(b).position.y);
    const auto in = p.overlap(a), without = p.overlap(a, {.ignoreAlso = {b}});
    check(std::ranges::find(in, b) != in.end() && std::ranges::find(in, a) == in.end(), "in which it stands, as asked");
    check(std::ranges::find(without, b) == without.end(), "or not asked");
    check(p.bodiesIn({glm::vec3(9.f, 0.1f, -1.f), glm::vec3(11.f, 1.f, 1.f)}, {.ignoreAlso = {a, b}}).empty(), "nor in a box");
    p.setCollide(a, b, true);
    run(p, 1.f);
    check(glm::distance(p.pose(a).position, p.pose(b).position) > 0.9f, "until they collide again");
    p.setCollide(a, b, false);
    p.destroyBody(a);
    const BodyHandle c = crate(p, {10.f, 5.f, 0.f});
    p.setPose(b, {.position = {10.f, 0.5f, 0.f}});
    run(p, 2.f);
    check(p.pose(c).position.y > 1.4f, "a new body in the place of one that went does collide", p.pose(c).position.y);
    p.setCollide(b, b, false);
    p.setCollide(b, {}, false);

    const BodyHandle front = crate(p, {20.f, 1.f, 0.f}), behind = crate(p, {20.f, 1.f, -3.f});
    const auto hit = p.raycast({20.f, 1.f, 5.f}, {0.f, 0.f, -1.f}, 20.f, {.ignoreAlso = {front}});
    check(hit && hit->body == behind, "a ray past several");

    const auto walker = p.createCharacter({.position = {30.f, 0.f, 0.f}});
    const BodyHandle post = put(p, {.shapes = {PhysicsShape::box({0.2f, 2.f, 2.f})}, .position = {32.f, 1.f, 0.f}});
    if (!check.good(walker.has_value(), "a walker")) return;
    p.setInput(*walker, {.velocity = {2.f, 0.f, 0.f}});
    run(p, 2.f);
    check(p.state(*walker).position.x < 31.9f, "a character stops at a post", p.state(*walker).position.x);
    p.setCollide(p.state(*walker).body, post, false);
    run(p, 1.5f);
    check(p.state(*walker).position.x > 32.5f, "and passes one it does not collide with", p.state(*walker).position.x);
    p.destroyCharacter(*walker);
    p.destroyBody(post);
}

void testCharacter(Checks& check) {
    auto world = makeWorld();
    if (!world) return;
    Physics& p = *world;
    const BodyHandle ground = floorOf(p, StepSurface::Grass);
    const auto made = p.createCharacter({.position = {0.f, 0.2f, 0.f}});
    check(made.has_value(), "a character");
    if (!made) return;
    const CharacterHandle c = *made;
    run(p, 0.5f);
    CharacterState s = p.state(c);
    check(s.onGround && std::abs(s.position.y) < 0.04f && s.ground == ground && s.surface == StepSurface::Grass, "it stands on the grass", s.position.y);
    const auto walkTo = [&](const glm::vec3& from, const glm::vec3& velocity, f32 seconds) {
        p.setPosition(c, from);
        p.setInput(c, {});
        run(p, 0.2f);
        p.setInput(c, {.velocity = velocity});
        run(p, seconds);
        return p.state(c);
    };
    s = walkTo({0.f, 0.02f, 0.f}, {0.f, 0.f, 4.f}, 2.f);
    check(std::abs(s.position.z - 8.f) < 0.4f && std::abs(s.velocity.z - 4.f) < 0.05f, "it walks 4 m/s", s.position.z);
    p.setInput(c, {});
    run(p, 0.3f);
    check(glm::length(p.state(c).velocity) < 0.05f, "and stops", glm::length(p.state(c).velocity));

    // Stairs: 25 cm steps are climbed, 60 cm is a wall.
    for (int k = 0; k < 6; ++k) {
        const f32 h = 0.125f * static_cast<f32>(k + 1);
        put(p, {.shapes = {PhysicsShape::box({0.2f, h, 1.f})}, .position = {12.f + 0.4f * static_cast<f32>(k), h, 0.f}});
    }
    put(p, {.shapes = {PhysicsShape::box({2.f, 0.75f, 1.f})}, .position = {16.2f, 0.75f, 0.f}});
    s = walkTo({10.f, 0.02f, 0.f}, {2.f, 0.f, 0.f}, 3.f);
    check(s.position.y > 1.45f && s.position.x > 14.5f, "it climbs stairs", s.position.y);
    f32 highest = 0.f;
    p.setInput(c, {.velocity = {-2.f, 0.f, 0.f}});
    for (int k = 0; k < 150; ++k) {
        p.step(kStep);
        highest = std::max(highest, p.state(c).velocity.y);
    }
    check(p.state(c).position.y < 0.05f && highest < 0.5f, "and walks down again", p.state(c).position.y);
    put(p, {.shapes = {PhysicsShape::box({1.f, 0.3f, 1.f})}, .position = {3.f, 0.3f, 10.f}});
    s = walkTo({0.f, 0.02f, 10.f}, {3.f, 0.f, 0.f}, 2.f);
    check(s.position.y < 0.05f && s.position.x < 1.75f, "60 cm is too high", s.position.x);
    check(glm::length(s.velocity) < 0.1f, "there it stands still", glm::length(s.velocity));
    s = walkTo({0.f, 0.02f, 10.f}, {3.f, 0.f, 3.f}, 1.f);
    check(s.position.z > 11.3f, "but slides along a wall", s.position.z);

    // Slopes.
    for (const f32 degrees : {40.f, 60.f}) {
        const f32 z = degrees;
        put(p, {.shapes = {PhysicsShape::box({6.f, 0.5f, 2.f})}, .position = {4.f, 0.f, -z}, .rotation = about({0.f, 0.f, 1.f}, degrees)});
        s = walkTo({-3.f, 0.02f, -z}, {3.f, 0.f, 0.f}, 3.f);
        if (degrees < 50.f) check(s.position.y > 1.4f && s.onGround && std::abs(glm::length(s.velocity) - 3.f) < 0.15f, "it walks up 40 degrees, no slower", glm::length(s.velocity));
        else check(s.position.y < 1.f, "but not 60", s.position.y);
    }

    // Jumps.
    p.setPosition(c, {0.f, 0.02f, 0.f});
    p.setInput(c, {});
    run(p, 0.2f);
    p.setInput(c, {.jump = 4.43f}); // sqrt(2 g h) for 1 m
    f32 peak = 0.f;
    int air = 0, jumps = 0;
    bool was = true;
    for (int k = 0; k < 120; ++k) {
        p.step(kStep);
        const CharacterState now = p.state(c);
        peak = std::max(peak, now.position.y);
        air += now.onGround ? 0 : 1;
        jumps += was && !now.onGround ? 1 : 0;
        was = now.onGround;
    }
    check(std::abs(peak - 1.f) < 0.12f, "it jumps a meter high", peak);
    check(jumps == 1 && air > 45 && air < 62, "once, for 0.9 seconds", static_cast<f32>(air));
    p.setInput(c, {.velocity = {4.f, 0.f, 0.f}});
    run(p, 0.5f);
    const f32 before = p.state(c).position.x;
    p.setInput(c, {.velocity = {4.f, 0.f, 0.f}, .jump = 4.43f});
    run(p, 0.5f);
    check(p.state(c).position.x - before > 1.8f, "and keeps its speed in the air", p.state(c).position.x - before);

    // Crouching under a table.
    put(p, {.shapes = {PhysicsShape::box({1.f, 0.1f, 1.f})}, .position = {-10.f, 1.3f, 0.f}});
    p.setPosition(c, {-12.f, 0.02f, 0.f});
    p.setInput(c, {});
    p.step(kStep);
    check(p.setHeight(c, 1.f), "it crouches");
    s = walkTo({-12.f, 0.02f, 0.f}, {2.f, 0.f, 0.f}, 1.f);
    check(std::abs(s.position.x + 10.f) < 0.3f && s.height == 1.f, "walks under a table", s.position.x);
    check(!p.setHeight(c, 1.8f) && p.state(c).height == 1.f, "and cannot stand up there");
    p.setInput(c, {.velocity = {2.f, 0.f, 0.f}});
    run(p, 1.f);
    check(p.setHeight(c, 1.8f), "but can beside it");

    // A platform carries it, sideways and up.
    const BodyHandle platform = put(p, {.type = BodyType::Kinematic, .shapes = {PhysicsShape::box({1.5f, 0.1f, 1.5f})}, .position = {0.f, 0.1f, 30.f}});
    p.setPosition(c, {0.f, 0.22f, 30.f});
    p.setInput(c, {});
    run(p, 0.2f);
    for (int k = 1; k <= 120; ++k) {
        const f32 t = static_cast<f32>(k) * kStep;
        p.moveTo(platform, {{1.5f * t, 0.1f + t, 30.f}, {1.f, 0.f, 0.f, 0.f}});
        p.step(kStep);
    }
    s = p.state(c);
    check(std::abs(s.position.x - 3.f) < 0.15f && std::abs(s.position.y - 2.2f) < 0.1f && s.onGround, "a lift carries it along", s.position.x);
    check(std::abs(p.pose(platform).position.x - 3.f) < 1e-3f, "and is where it was told to be", p.pose(platform).position.x);
    run(p, 0.5f);
    check(std::abs(p.pose(platform).position.x - 3.f) < 1e-3f, "and stays there", p.pose(platform).position.x);

    // It pushes a crate, is noticed by a sensor and hit by rays.
    const BodyHandle light = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(glm::vec3(0.4f))}, .position = {2.f, 0.4f, -10.f}, .mass = 20.f});
    const BodyHandle zone = put(p, {.shapes = {PhysicsShape::box(glm::vec3(0.5f))}, .position = {0.f, 0.5f, -10.f}, .sensor = true});
    p.setPosition(c, {-2.f, 0.02f, -10.f});
    p.setInput(c, {.velocity = {1.5f, 0.f, 0.f}});
    int in = 0, out = 0;
    for (int k = 0; k < 240; ++k) {
        p.step(kStep);
        for (const Contact& e : p.contacts()) {
            if (e.a != zone && e.b != zone) continue;
            const BodyHandle who = e.a == zone ? e.b : e.a;
            if (p.characterOf(who) == c) (e.began ? in : out) += 1;
        }
    }
    check(p.pose(light).position.x > 2.8f, "it pushes a crate along", p.pose(light).position.x);
    check(in == 1 && out == 1, "a sensor sees it come and go", static_cast<f32>(in * 10 + out));
    s = p.state(c);
    const auto seen = p.raycast(s.position + glm::vec3(0.f, 1.f, 5.f), {0.f, 0.f, -1.f}, 10.f);
    check(seen && seen->body == s.body && p.characterOf(seen->body) == c, "a ray hits it");
    check(!p.raycast(s.position + glm::vec3(0.f, 1.f, 5.f), {0.f, 0.f, -1.f}, 10.f, {.ignore = s.body}), "unless told to ignore it");

    // Hit: by balls, which bounce off, and by something heavy, which does not.
    for (const f32 speed : {4.f, 13.f, 40.f}) {
        for (const bool heavy : {false, true}) {
            p.setPosition(c, {0.f, 0.02f, 40.f});
            p.setInput(c, {});
            run(p, 0.5f);
            const BodyHandle ball = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.2f)}, .position = {0.f, 1.f, 42.f}, .velocity = {0.f, 1.f, -speed},
                                            .mass = heavy ? 900.f : 5.f, .gravityFactor = 0.f, .continuous = speed > 20.f});
            int began = 0, ended = 0;
            Contact hit;
            for (int k = 0; k < 90; ++k) {
                p.step(kStep);
                for (const Contact& e : p.contacts()) {
                    if (e.a != ball && e.b != ball) continue;
                    if (e.began && began++ == 0) hit = e;
                    ended += !e.began;
                }
            }
            check(began >= 1 && began <= 2 && p.characterOf(hit.a == ball ? hit.b : hit.a) == c, heavy ? "a heavy ball reports whom it hit" : "a ball reports whom it hit", speed);
            check(std::abs(hit.speed - speed) < 0.2f * speed && std::abs(hit.position.z - 40.25f) < 0.3f, "how fast, and where", hit.speed);
            check(ended == began && !p.touching(ball, p.state(c).body), "and that it is over", static_cast<f32>(ended));
            const f32 z = p.state(c).position.z;
            if (heavy) check(p.velocity(ball).z < -0.8f * speed && z < 39.8f, speed > 20.f ? "the heavy one pushes on, fast" : "the heavy one pushes on", p.velocity(ball).z);
            else check(p.pose(ball).position.z > 40.4f && std::abs(z - 40.f) < 0.3f, "the light one bounces off", z);
            p.destroyBody(ball);
        }
    }

    // Swimming, being thrown, a second one in the way.
    p.setPosition(c, {0.f, 10.f, 60.f});
    p.setInput(c, {.velocity = {0.f, 1.f, 0.f}, .floating = true});
    run(p, 1.f);
    check(p.state(c).position.y > 10.5f, "floating, it goes up", p.state(c).position.y);
    p.setPosition(c, {0.f, 0.02f, 40.f});
    p.setInput(c, {});
    run(p, 0.5f);
    p.setVelocity(c, {0.f, 6.f, 3.f});
    f32 thrown = 0.f;
    for (int k = 0; k < 60; ++k) {
        p.step(kStep);
        thrown = std::max(thrown, p.state(c).position.y);
    }
    check(thrown > 1.5f, "it can be thrown", thrown);
    const auto other = p.createCharacter({.position = {2.f, 0.02f, 45.f}});
    s = walkTo({0.f, 0.02f, 45.f}, {3.f, 0.f, 0.f}, 1.5f);
    check(other && s.position.x < 1.5f, "two characters do not walk through each other", s.position.x);
    const BodyHandle its = s.body;
    p.destroyCharacter(c);
    p.step(kStep);
    check(!p.valid(c) && !p.valid(its) && p.stats().characters == 1, "a destroyed character is gone");
    check(!p.createCharacter({.radius = 1.f, .height = 1.f}), "one lower than wide is refused");
}

void testBuoyancy(Checks& check) {
    auto world = makeWorld();
    if (!world) return;
    Physics& p = *world;
    const BodyHandle wood = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({0.5f, 0.2f, 0.5f})}, .position = {0.f, 1.f, 0.f}, .density = 600.f});
    const BodyHandle stone = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.3f)}, .position = {3.f, 1.f, 0.f}, .density = 2500.f});
    // A pole weighted at one end floats upright.
    const auto tilted = about({0.f, 0.f, 1.f}, 60.f);
    const BodyHandle buoy = put(p, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::capsule(0.1f, 0.5f), PhysicsShape::ball(0.25f, {0.f, -0.6f, 0.f})}, .position = {6.f, 0.f, 0.f}, .rotation = tilted, .density = 500.f});
    for (int k = 0; k < 600; ++k) {
        const FluidPlane water{.point = {0.f, 0.f, 0.f}, .velocity = {0.f, 0.f, 0.5f}};
        for (const BodyHandle b : {wood, stone, buoy}) (void)p.applyBuoyancy(b, water, kStep);
        p.step(kStep);
    }
    // 600 kg/m³: 0.24 of its 0.4 m are under water.
    check(std::abs(p.pose(wood).position.y + 0.04f) < 0.02f, "wood floats 60 % under water", p.pose(wood).position.y);
    check(std::abs((p.pose(wood).rotation * glm::vec3(0.f, 1.f, 0.f)).y) > 0.99f, "and flat");
    check(std::abs(p.velocity(wood).z - 0.5f) < 0.1f, "and drifts with the current", p.velocity(wood).z);
    check(p.pose(stone).position.y < -5.f, "stone sinks", p.pose(stone).position.y);
    check((p.pose(buoy).rotation * glm::vec3(0.f, 1.f, 0.f)).y < 0.5f || p.pose(buoy).position.y < 0.5f, "a buoy settles", p.pose(buoy).position.y);
    check(!p.applyBuoyancy(wood, {.point = {0.f, -50.f, 0.f}}, kStep), "nothing in the dry");
}

/// The same world twice gives the same result, whatever the number of threads.
void testRepeat(Checks& check) {
    std::vector<BodyPose> first;
    for (const i32 threads : {0, 3}) {
        auto world = makeWorld(threads);
        if (!world) return;
        Physics& p = *world;
        floorOf(p);
        std::vector<BodyHandle> all;
        for (int k = 0; k < 200; ++k) {
            const f32 a = 0.37f * static_cast<f32>(k);
            all.push_back(put(p, {.type = BodyType::Dynamic,
                                  .shapes = {k % 3 ? PhysicsShape::box({0.2f, 0.3f, 0.25f}) : PhysicsShape::ball(0.25f)},
                                  .position = {std::cos(a), 1.f + 0.2f * static_cast<f32>(k), std::sin(a)}}));
        }
        run(p, 4.f);
        std::vector<BodyPose> now;
        for (const BodyHandle b : all) now.push_back(p.pose(b));
        if (first.empty()) {
            first = now;
            continue;
        }
        bool same = true;
        for (usize k = 0; k < now.size(); ++k) same = same && now[k].position == first[k].position && now[k].rotation == first[k].rotation;
        check(same, "one thread or four: the same heap");
        f32 deepest = 0.f;
        for (const BodyPose& b : now) deepest = std::min(deepest, b.position.y);
        check(deepest >= 0.f, "and nothing fell through the floor", deepest);
    }
    // Speed, for the log only.
    auto world = makeWorld(-1);
    if (!world) return;
    floorOf(*world);
    for (int k = 0; k < 2000; ++k) crate(*world, {1.1f * static_cast<f32>(k % 20) - 11.f, 0.5f + 1.05f * static_cast<f32>(k / 400), 1.1f * static_cast<f32>(k / 20 % 20) - 11.f});
    f32 slowest = 0.f, sum = 0.f;
    for (int k = 0; k < 60; ++k) {
        world->step(kStep);
        slowest = std::max(slowest, world->stats().stepMs);
        sum += world->stats().stepMs;
    }
    log::info("physics test: 2000 crates in contact take {:.2f} ms a step (slowest {:.2f} ms)", sum / 60.f, slowest);
}

} // namespace

int testPhysics() {
    Checks check;
    testBodies(check);
    testGeometry(check);
    testContacts(check);
    testJoints(check);
    testMuscles(check);
    testCharacter(check);
    testBuoyancy(check);
    testRepeat(check);
    log::info("physics test: {} of {} checks passed", check.done - check.failed, check.done);
    return check.failed;
}

} // namespace sandbox
