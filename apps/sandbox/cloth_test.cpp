#include "cloth_test.hpp"

#include <glm/common.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/vector_relational.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string_view>
#include <tuple>
#include <vector>

namespace sandbox {

using namespace iroha;

namespace {

constexpr f32 kStep = 1.f / 60.f;
constexpr f32 kGravity = 9.81f;

struct Checks {
    int done = 0, failed = 0;
    void operator()(bool ok, std::string_view what, f32 value = 0.f) {
        ++done;
        if (ok) return;
        ++failed;
        log::error("cloth test: {} ({})", what, value);
    }
};

std::unique_ptr<Physics> makeWorld(i32 threads = 2) {
    auto p = Physics::create({.threads = threads});
    if (!p) {
        log::error("cloth test: {}", p.error().message);
        return nullptr;
    }
    return std::move(*p);
}

void run(Physics& p, f32 seconds) {
    for (int k = 0; k < static_cast<int>(std::lround(seconds / kStep)); ++k) p.step(kStep);
}

ClothHandle hang(Physics& p, const ClothDesc& desc) {
    const auto c = p.createCloth(desc);
    if (!c) log::error("cloth test: {}", c.error().message);
    return c ? *c : ClothHandle{};
}

std::vector<glm::vec3> read(const Physics& p, ClothHandle c, f32 alpha = 1.f) {
    std::vector<glm::vec3> out(p.vertexCount(c));
    p.clothVertices(c, out, {}, alpha);
    return out;
}

bool finite(const std::vector<glm::vec3>& v) {
    return std::ranges::all_of(v, [](const glm::vec3& p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); });
}

void pinRow(ClothDesc& d, u32 columns, BodyHandle body = {}, f32 breakForce = std::numeric_limits<f32>::infinity()) {
    for (u32 k = 0; k <= columns; ++k) d.pins.push_back({k, body, breakForce});
}

const glm::quat kFlat = glm::angleAxis(-glm::half_pi<f32>(), glm::vec3(1.f, 0.f, 0.f)); // sheet to the ground, facing up

void testRefused(Checks& check) {
    const auto world = makeWorld();
    if (!world) return check(false, "a world");
    ClothDesc good = ClothDesc::sheet({1.f, 1.f}, {4, 4});
    check(good.vertices.size() == 25 && good.indices.size() == 96, "a sheet's size");
    ClothDesc bad;
    check(!world->createCloth(bad), "no triangles refused");
    bad = good;
    bad.indices[3] = 99;
    check(!world->createCloth(bad), "bad index refused");
    bad = good;
    bad.fabric.weight = 0.f;
    check(!world->createCloth(bad), "no weight refused");
    bad = good;
    bad.vertices[3].x = std::numeric_limits<f32>::quiet_NaN();
    check(!world->createCloth(bad), "NaN refused");
    bad = good;
    bad.pins = {{99}};
    check(!world->createCloth(bad), "bad pin refused");
    bad = good;
    bad.scale = glm::vec3(0.f);
    check(!world->createCloth(bad), "no area refused");
    const ClothHandle c = hang(*world, good);
    check(world->valid(c) && world->stats().cloths == 1 && world->stats().bodies == 0, "made");
    world->destroyCloth(c);
    check(!world->valid(c) && world->stats().cloths == 0 && world->vertexCount(c) == 0, "destroyed");
    world->step(kStep);
}

/// Hangs without sagging, comes to rest, and its pins carry what it weighs.
void testHanging(Checks& check) {
    const auto world = makeWorld();
    if (!world) return check(false, "a world");
    for (const u32 cells : {10u, 40u}) {
        ClothDesc d = ClothDesc::sheet({1.f, 2.f}, {cells, 2 * cells});
        d.position = {0.f, 3.f, 0.f};
        pinRow(d, cells);
        const ClothHandle c = hang(*world, d);
        run(*world, 4.f);
        const auto v = read(*world, c);
        f32 low = 10.f, pull = 0.f;
        for (const glm::vec3& p : v) low = std::min(low, p.y);
        check(!world->state(c).active || world->state(c).speed < 0.05f, "comes to rest", world->state(c).speed);
        run(*world, 4.f);
        check(!world->state(c).active, "sleeps in still air", world->state(c).speed);
        const ClothState s = world->state(c);
        log::info("Cloth test: a sheet of {} vertices hangs {:.3f} m long, stretched {:.1f} %", s.vertices, 3.f - low, 100.f * s.stretch);
        check(finite(v) && std::abs(3.f - low - 2.f) < 0.05f, "hangs at its length", 3.f - low);
        check(s.pins == cells + 1, "its pins hold");
        // Pins that could tear off know what they carry.
        for (u32 k = 0; k <= cells; ++k) world->pin(c, {k, {}, 50.f});
        world->setClothIterations(c, cells);
        run(*world, 4.f);
        for (u32 k = 0; k <= cells; ++k) pull += world->pinForce(c, k).y;
        log::info("Cloth test: it pulls with {:.2f} N, stretched {:.1f} %", -pull, 100.f * world->state(c).stretch);
        check(std::abs(-pull - 0.3f * kGravity) < 0.1f * 0.3f * kGravity, "the pins carry its weight", -pull);
        world->destroyCloth(c);
    }
}

/// Falls like a sheet, not like a stone, and lies on what is below.
void testDraping(Checks& check) {
    const auto world = makeWorld();
    if (!world) return check(false, "a world");
    (void)*world->createBody({.shapes = {PhysicsShape::box({20.f, 0.5f, 20.f})}, .position = {0.f, -0.5f, 0.f}});
    (void)*world->createBody({.shapes = {PhysicsShape::ball(0.5f)}, .position = {0.f, 1.f, 0.f}});
    ClothDesc d = ClothDesc::sheet({2.f, 2.f}, {40, 40});
    d.position = {0.f, 2.5f, -1.f};
    d.rotation = kFlat;
    d.fabric = ClothFabric::silk();
    const ClothHandle c = hang(*world, d);
    run(*world, 0.5f);
    const f32 fell = 2.5f - world->state(c).center.y;
    check(fell > 0.15f && fell < 0.6f, "air holds it back", fell); // a stone falls 1.2 m
    run(*world, 5.f);
    const auto v = read(*world, c);
    f32 deepest = 1.f, lowest = 1.f, over = 0.f;
    for (const glm::vec3& p : v) {
        const f32 away = glm::distance(p, glm::vec3(0.f, 1.f, 0.f)) - 0.5f;
        deepest = std::min(deepest, away);
        lowest = std::min(lowest, p.y);
        if (away < 0.03f) over += 1.f / static_cast<f32>(v.size());
    }
    log::info("Cloth test: silk on a ball: {:.0f} % of it lies on it, {:.1f} mm off at the least; the hem is at {:.2f} m; {} vertices touch", 100.f * over,
              1000.f * deepest, lowest, world->state(c).touching);
    check(finite(v) && deepest > -0.002f, "nothing inside the ball", deepest);
    check(over > 0.1f, "it lies on the ball", over);
    check(lowest > -0.01f && lowest < 0.4f, "the hem hangs down", lowest);
    // A ball that is taken away.
    const auto hit = world->raycast({0.f, 3.f, 0.f}, {0.f, -1.f, 0.f}, 5.f, {.cloth = true});
    check(hit && hit->cloth == c && !hit->body.valid() && std::abs(hit->position.y - 1.5f) < 0.03f, "a ray finds the cloth", hit ? hit->position.y : -1.f);
    check(hit && glm::distance(v[hit->vertex], hit->position) < 0.05f, "and the vertex there");
    const auto through = world->raycast({0.f, 3.f, 0.f}, {0.f, -1.f, 0.f}, 5.f);
    check(through && through->body.valid() && !through->cloth.valid(), "other rays pass through it");
    check(world->bodiesIn({{-5.f, -5.f, -5.f}, {5.f, 5.f, 5.f}}).size() == 2, "it is no body");
}

/// A flag stands out in the wind and waves.
void testWind(Checks& check) {
    const auto world = makeWorld();
    if (!world) return check(false, "a world");
    ClothDesc d = ClothDesc::sheet({3.f, 2.f}, {30, 20});
    d.fabric = ClothFabric::nylon();
    d.position = {1.5f, 6.f, 0.f};
    for (u32 row = 0; row <= 20; ++row) d.pins.push_back({row * 31});
    const ClothHandle c = hang(*world, d);
    const u32 corner = 30, middle = 10 * 31 + 30;
    run(*world, 3.f);
    const f32 still = read(*world, c)[corner].x;
    f32 last = 0.f;
    for (const f32 speed : {3.f, 10.f, 30.f}) {
        world->setWind([speed](const glm::vec3&) { return glm::vec3(speed, 0.f, 0.3f); });
        run(*world, 4.f);
        f32 out = 0.f, low = 9.f, high = -9.f, moves = 0.f, stretch = 0.f;
        for (int k = 0; k < 120; ++k) {
            world->step(kStep);
            const auto v = read(*world, c);
            out += v[middle].x / 120.f;
            low = std::min(low, v[middle].z);
            high = std::max(high, v[middle].z);
            const ClothState s = world->state(c);
            moves += s.speed / 120.f;
            stretch = std::max(stretch, s.stretch);
        }
        log::info("Cloth test: in wind of {:.0f} m/s the flag reaches {:.2f} m, waves by {:.2f} m at {:.1f} m/s, stretched {:.0f} %", speed, out, high - low, moves, 100.f * stretch);
        check(out > last - 0.1f, "stronger wind, further out", out);
        check(stretch < 0.25f && finite(read(*world, c)), "it keeps its shape", stretch);
        if (speed == 10.f) check(out > 2.f && high - low > 0.05f && moves > 0.3f, "it waves", high - low);
        last = out;
    }
    check(still < 1.f, "without wind it hangs", still);
    world->setClothWind(c, 0.f);
    run(*world, 4.f);
    check(read(*world, c)[corner].x < 1.f, "sheltered, it hangs again", read(*world, c)[corner].x);
}

/// Cloth pulls what holds it, holds what hangs on it, and tears off.
void testPins(Checks& check) {
    const auto world = makeWorld();
    if (!world) return check(false, "a world");
    // A sail of 4 m² on a sled without friction: half ρ v² 1.28 x 4 m² = 307 N at 10 m/s, less as it bellies out and speeds up.
    (void)*world->createBody({.shapes = {PhysicsShape::box({200.f, 0.5f, 20.f})}, .position = {0.f, -0.5f, 0.f}, .friction = 0.f});
    const BodyHandle sled = *world->createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({2.f, 0.2f, 2.f})}, .position = {0.f, 0.21f, 0.f}, .mass = 500.f, .friction = 0.f, .lockRotation = true});
    ClothDesc d = ClothDesc::sheet({2.f, 2.f}, {16, 16});
    d.fabric = ClothFabric::canvas();
    d.position = {0.f, 3.f, 0.f};
    d.rotation = glm::angleAxis(glm::half_pi<f32>(), glm::vec3(0.f, 1.f, 0.f)); // across the wind
    pinRow(d, 16, sled);
    for (u32 k = 0; k <= 16; ++k) d.pins.push_back({16 * 17 + k, sled});
    const ClothHandle sail = hang(*world, d);
    run(*world, 1.f);
    check(glm::length(world->velocity(sled)) < 0.05f, "no wind, no way", glm::length(world->velocity(sled)));
    world->setWind([](const glm::vec3&) { return glm::vec3(10.f, 0.f, 0.f); });
    run(*world, 2.f);
    const glm::vec3 v = world->velocity(sled);
    log::info("Cloth test: a sail of 4 m² brings 500 kg to {:.2f} m/s in 2 s of wind", v.x);
    check(v.x > 0.5f && v.x < 1.3f && std::abs(v.z) < 0.1f, "the sail pulls", v.x);
    world->destroyBody(sled);
    world->step(kStep);
    check(world->state(sail).pins == 0, "its body gone, a sail is free");
    world->destroyCloth(sail);
    world->setWind({});

    // 20 kg on a strip of canvas.
    d = ClothDesc::sheet({0.5f, 1.f}, {8, 16});
    d.fabric = ClothFabric::canvas();
    d.position = {0.f, 5.f, 0.f};
    d.iterations = 80; // little cloth, much weight
    pinRow(d, 8, {}, 5000.f);
    const BodyHandle weight = *world->createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({0.3f, 0.1f, 0.1f})}, .position = {0.f, 3.9f, 0.f}, .mass = 20.f});
    for (u32 k = 0; k <= 8; ++k) d.pins.push_back({16 * 9 + k, weight});
    const ClothHandle strip = hang(*world, d);
    run(*world, 4.f);
    f32 pull = 0.f, below = 0.f;
    for (u32 k = 0; k <= 8; ++k) {
        pull -= world->pinForce(strip, k).y;
        below += world->pinForce(strip, 16 * 9 + k).y;
    }
    const f32 y = world->pose(weight).position.y;
    log::info("Cloth test: 20 kg on canvas hang {:.0f} mm lower and pull with {:.0f} N above and {:.0f} N below", 1000.f * (3.9f - y), pull, below);
    check(std::abs(y - 3.9f) < 0.03f && glm::length(world->velocity(weight)) < 0.1f, "it holds the weight", y);
    check(std::abs(below - 20.f * kGravity) < 0.1f * 20.f * kGravity, "the weight feels the cloth", below);
    check(std::abs(pull - 20.1f * kGravity) < 0.15f * 20.f * kGravity, "and so do the pins above", pull);
    // Twice that is too much for pins that hold 30 N each.
    for (u32 k = 0; k <= 8; ++k) world->pin(strip, {k, {}, 30.f});
    run(*world, 0.5f);
    check(world->state(strip).pins == 18, "270 N of pins hold 200 N", static_cast<f32>(world->state(strip).pins));
    world->addImpulse(weight, {0.f, -60.f, 0.f});
    run(*world, 1.f);
    check(world->state(strip).pins == 9 && world->pose(weight).position.y < 2.f, "a knock tears them off", static_cast<f32>(world->state(strip).pins));
    check(finite(read(*world, strip)), "in one piece");

    // By hand.
    d = ClothDesc::sheet({1.f, 1.f}, {10, 10});
    d.position = {0.f, 2.f, 3.f};
    const ClothHandle c = hang(*world, d);
    world->pin(c, {0});
    check(world->pinned(c, 0) && !world->pinned(c, 1), "pinned");
    for (int k = 1; k <= 60; ++k) {
        world->movePin(c, 0, glm::vec3(-0.5f, 2.f, 3.f) + glm::vec3(0.05f, 0.05f, 0.f) * static_cast<f32>(k));
        world->step(kStep);
    }
    check(glm::distance(read(*world, c)[0], glm::vec3(2.5f, 5.f, 3.f)) < 1e-3f, "a pin goes where it is taken", read(*world, c)[0].x);
    check(world->state(c).center.y > 3.7f, "and the cloth with it", world->state(c).center.y);
    world->unpin(c, 0);
    world->moveCloth(c, {100.f, 0.f, 0.f});
    check(world->state(c).center.x > 95.f && glm::distance(read(*world, c, 0.f)[0], glm::vec3(102.5f, 5.f, 3.f)) < 1e-3f, "moved at once", world->state(c).center.x);
    run(*world, 1.f);
    check(world->state(c).center.y < 4.f && world->state(c).center.x > 95.f, "let go, it falls there", world->state(c).center.y);
}

/// Someone walks through a curtain, and a car over a carpet.
void testOthers(Checks& check) {
    const auto world = makeWorld();
    if (!world) return check(false, "a world");
    (void)*world->createBody({.shapes = {PhysicsShape::box({40.f, 0.5f, 40.f})}, .position = {0.f, -0.5f, 0.f}});
    ClothDesc d = ClothDesc::sheet({2.f, 2.4f}, {24, 28});
    d.position = {0.f, 2.5f, 0.f};
    pinRow(d, 24);
    const ClothHandle curtain = hang(*world, d);
    const CharacterHandle someone = *world->createCharacter({.position = {0.f, 0.f, 2.f}});
    run(*world, 0.5f);
    world->setInput(someone, {.velocity = {0.f, 0.f, -1.5f}});
    f32 pushed = 0.f;
    for (int k = 0; k < 150; ++k) {
        world->step(kStep);
        for (const glm::vec3& p : read(*world, curtain)) pushed = std::min(pushed, p.z);
    }
    const f32 z = world->state(someone).position.z;
    log::info("Cloth test: someone gets to {:.2f} m through a curtain and pushes it by {:.2f} m", z, -pushed);
    check(z < -1.5f, "a curtain does not stop anyone", z);
    check(pushed < -0.3f, "but makes way", pushed);
    run(*world, 6.f);
    f32 off = 0.f;
    for (const glm::vec3& p : read(*world, curtain)) off = std::max(off, std::abs(p.z));
    check(off < 0.4f, "and falls back", off);

    // A ball thrown into it.
    const BodyHandle ball = *world->createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.15f)}, .position = {0.f, 1.3f, 1.f}, .velocity = {0.f, 1.f, -5.f}, .mass = 0.3f});
    f32 deepest = 0.f;
    for (int k = 0; k < 60; ++k) {
        world->step(kStep);
        deepest = std::min(deepest, world->pose(ball).position.z);
    }
    check(deepest > -1.6f && world->velocity(ball).z > -2.f, "a curtain catches a ball", deepest);
    world->setCollide(curtain, ball, false);
    world->setPose(ball, {{0.f, 1.3f, 1.f}});
    world->setVelocity(ball, {0.f, 1.f, -5.f});
    run(*world, 0.5f);
    check(world->pose(ball).position.z < -1.2f, "unless told otherwise", world->pose(ball).position.z);
}

/// How many edges go through a triangle elsewhere in the same mesh.
u32 crossings(const std::vector<glm::vec3>& v, const std::vector<u32>& indices) {
    u32 out = 0;
    for (usize e = 0; e < indices.size(); ++e) {
        const u32 p = indices[e], q = indices[e % 3 == 2 ? e - 2 : e + 1];
        if (p > q) continue; // each once, from one side
        const glm::vec3 from = v[p], way = v[q] - v[p], low = glm::min(from, v[q]), high = glm::max(from, v[q]);
        for (usize t = 0; t < indices.size(); t += 3) {
            const u32 i = indices[t], j = indices[t + 1], k = indices[t + 2];
            if (p == i || p == j || p == k || q == i || q == j || q == k) continue;
            const glm::vec3 a = v[i], b = v[j], c = v[k];
            if (glm::any(glm::lessThan(glm::max(a, glm::max(b, c)), low)) || glm::any(glm::greaterThan(glm::min(a, glm::min(b, c)), high))) continue;
            const glm::vec3 n = glm::cross(way, c - a);
            const f32 det = glm::dot(b - a, n);
            if (std::abs(det) < 1e-12f) continue;
            const glm::vec3 s = from - a, r = glm::cross(s, b - a);
            const f32 u = glm::dot(s, n) / det, w = glm::dot(way, r) / det, x = glm::dot(c - a, r) / det;
            if (u >= 0.f && w >= 0.f && u + w <= 1.f && x >= 0.f && x <= 1.f) ++out;
        }
    }
    return out;
}

/// Folds lie on each other.
void testSelf(Checks& check) {
    std::array<f32, 2> through{};
    std::array<f32, 2> ms{};
    for (const bool self : {false, true}) {
        const auto world = makeWorld();
        if (!world) return check(false, "a world");
        (void)*world->createBody({.shapes = {PhysicsShape::box({20.f, 0.5f, 20.f})}, .position = {0.f, -0.5f, 0.f}});
        // A strip let down onto the floor piles up.
        ClothDesc d = ClothDesc::sheet({0.3f, 2.f}, {12, 80});
        d.position = {0.f, 2.05f, 0.f};
        d.fabric = ClothFabric::wool();
        d.selfCollision = self;
        d.rotation = glm::angleAxis(0.02f, glm::vec3(1.f, 0.f, 0.f));
        const ClothHandle c = hang(*world, d);
        const auto start = std::chrono::steady_clock::now();
        run(*world, 4.f);
        ms[self ? 1 : 0] = std::chrono::duration<f32, std::milli>(std::chrono::steady_clock::now() - start).count() / 240.f;
        const auto v = read(*world, c);
        through[self ? 1 : 0] = static_cast<f32>(crossings(v, d.indices));
        // One thread or another stays taut in a tangle: 0.05 to 0.2 of its length with self-collision, 0.4 without.
        check(finite(v) && world->state(c).stretch < (self ? 0.35f : 0.8f), "a pile keeps together", world->state(c).stretch);
        f32 rest = 4.f; // as an editor does it
        for (; rest < 25.f && world->state(c).active; rest += 0.1f) world->stepCloth(c, kStep, 6);
        check(!world->state(c).active, "and comes to rest", world->state(c).speed);
        log::info("Cloth test: a pile lies still after {:.1f} s{}", rest, self ? " with self-collision" : "");
    }
    log::info("Cloth test: in a pile {} edges go through the cloth, {} with self-collision; a step takes {:.2f} and {:.2f} ms", through[0], through[1], ms[0], ms[1]);
    check(through[1] < 0.05f * through[0], "its folds keep apart", through[1]);
}

/// A closed mesh with air in it.
void testBalloon(Checks& check) {
    const auto world = makeWorld();
    if (!world) return check(false, "a world");
    (void)*world->createBody({.shapes = {PhysicsShape::box({20.f, 0.5f, 20.f})}, .position = {0.f, -0.5f, 0.f}});
    // An octahedron, divided.
    std::vector<glm::vec3> tri;
    for (const auto& [x, y, z] : {std::tuple{1.f, 1.f, 1.f}, {-1.f, 1.f, 1.f}, {1.f, -1.f, 1.f}, {1.f, 1.f, -1.f}, {-1.f, -1.f, 1.f}, {-1.f, 1.f, -1.f}, {1.f, -1.f, -1.f}, {-1.f, -1.f, -1.f}}) {
        const bool out = x * y * z > 0.f;
        tri.insert(tri.end(), {{x, 0.f, 0.f}, out ? glm::vec3(0.f, y, 0.f) : glm::vec3(0.f, 0.f, z), out ? glm::vec3(0.f, 0.f, z) : glm::vec3(0.f, y, 0.f)});
    }
    for (int level = 0; level < 3; ++level) {
        std::vector<glm::vec3> finer;
        for (usize k = 0; k < tri.size(); k += 3) {
            const glm::vec3 a = tri[k], b = tri[k + 1], c = tri[k + 2], ab = glm::normalize(a + b), bc = glm::normalize(b + c), ca = glm::normalize(c + a);
            finer.insert(finer.end(), {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca});
        }
        tri = std::move(finer);
    }
    ClothDesc d;
    d.vertices = tri;
    for (glm::vec3& v : d.vertices) v = glm::round(v * 4096.f) / 4096.f; // the same place from both sides
    for (u32 k = 0; k < tri.size(); ++k) d.indices.push_back(k);
    d.scale = glm::vec3(0.4f);
    d.position = {0.f, 1.f, 0.f};
    d.fabric = ClothFabric::rubber();
    std::array<f32, 2> height{};
    for (const bool full : {false, true}) {
        d.pressure = full ? 200.f : 0.f;
        const ClothHandle c = hang(*world, d);
        check(world->state(c).vertices == 258, "a ball's seams are closed", static_cast<f32>(world->state(c).vertices));
        run(*world, 5.f);
        Aabb box;
        for (const glm::vec3& p : read(*world, c)) box.expand(p);
        height[full ? 1 : 0] = box.extent().y;
        world->destroyCloth(c);
    }
    log::info("Cloth test: a balloon of 0.8 m is {:.2f} m high without air and {:.2f} m with", height[0], height[1]);
    check(height[1] > 0.7f && height[0] < 0.5f * height[1], "air keeps it round", height[1]);
}

/// The same again gives the same, however many threads there are, and an editor can step it alone.
void testRepeat(Checks& check) {
    std::vector<std::vector<glm::vec3>> ends;
    for (const i32 threads : {0, 3, 3}) {
        const auto world = makeWorld(threads);
        if (!world) return check(false, "a world");
        (void)*world->createBody({.shapes = {PhysicsShape::ball(0.5f)}, .position = {0.f, 1.f, 0.f}});
        world->setWind([](const glm::vec3& p) { return glm::vec3(3.f + p.x, 0.f, p.y); });
        std::vector<ClothHandle> all;
        for (int k = 0; k < 4; ++k) {
            ClothDesc d = ClothDesc::sheet({1.f, 1.f}, {20, 20});
            d.position = {0.3f * static_cast<f32>(k), 2.f + 0.2f * static_cast<f32>(k), -0.5f};
            d.rotation = kFlat;
            d.selfCollision = k % 2 == 1;
            all.push_back(hang(*world, d));
        }
        run(*world, 1.f);
        ends.emplace_back();
        for (const ClothHandle c : all) {
            const auto v = read(*world, c);
            ends.back().insert(ends.back().end(), v.begin(), v.end());
        }
    }
    check(ends[0] == ends[1] && ends[1] == ends[2], "the same every time");

    const auto world = makeWorld();
    if (!world) return check(false, "a world");
    (void)*world->createBody({.shapes = {PhysicsShape::ball(0.5f)}, .position = {0.f, 1.f, 0.f}});
    const BodyHandle crate = *world->createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(glm::vec3(0.1f))}, .position = {5.f, 5.f, 0.f}});
    ClothDesc d = ClothDesc::sheet({1.5f, 1.5f}, {60, 60});
    d.position = {0.f, 1.6f, -0.75f};
    d.rotation = kFlat;
    d.iterations = 40;
    d.selfCollision = true;
    const ClothHandle c = hang(*world, d);
    const auto start = std::chrono::steady_clock::now();
    world->stepCloth(c, 1.f / 120.f, 240);
    const f32 ms = std::chrono::duration<f32, std::milli>(std::chrono::steady_clock::now() - start).count() / 240.f;
    const auto v = read(*world, c);
    f32 deepest = 1.f, low = 9.f;
    for (const glm::vec3& p : v) {
        deepest = std::min(deepest, glm::distance(p, glm::vec3(0.f, 1.f, 0.f)) - 0.5f);
        low = std::min(low, p.y);
    }
    const ClothState s = world->state(c);
    log::info("Cloth test: 2 s in an editor: {} vertices, 40 iterations at 120 Hz, {:.2f} ms a step; stretched {:.1f} %, {:.1f} mm off the ball", s.vertices, ms, 100.f * s.stretch, 1000.f * deepest);
    check(world->pose(crate).position.y == 5.f, "the world stands still", world->pose(crate).position.y);
    check(finite(v) && low < 1.2f && deepest > -0.002f && s.stretch < 0.1f, "settled over the ball", low);
    const auto hit = world->raycast({0.f, 3.f, 0.f}, {0.f, -1.f, 0.f}, 5.f, {.cloth = true});
    check(hit && hit->cloth == c, "rays find it there");
}

void testSpeed(Checks& check) {
    const auto world = makeWorld(-1);
    if (!world) return check(false, "a world");
    world->setWind([](const glm::vec3&) { return glm::vec3(8.f, 0.f, 1.f); });
    for (int k = 0; k < 20; ++k) {
        ClothDesc d = ClothDesc::sheet({1.5f, 1.f}, {30, 20});
        d.position = {0.f, 3.f, static_cast<f32>(k)};
        for (u32 row = 0; row <= 20; ++row) d.pins.push_back({row * 31});
        (void)hang(*world, d);
    }
    run(*world, 1.f);
    f32 ms = 0.f;
    for (int k = 0; k < 60; ++k) {
        world->step(kStep);
        ms += world->stats().stepMs / 60.f;
    }
    log::info("Cloth test: 20 flags of 651 vertices take {:.2f} ms a step", ms);
    check(world->stats().clothVertices == 20 * 651, "all awake", static_cast<f32>(world->stats().clothVertices));
}

/// A ball of 10 kg lies in a hammock of 1 kg.
void testLoad(Checks& check) {
    for (const bool self : {false, true}) {
        const auto world = makeWorld();
        if (!world) return check(false, "a world");
        MeshData mesh = clothSheet({4.2f, 1.2f}, {48, 16});
        for (Vertex& v : mesh.vertices) { // its sides are shorter than its middle, or the ball would roll off
            const f32 u = 2.f * v.uv.x - 1.f, t = 2.f * v.uv.y - 1.f, end = u * u * u * u;
            v.position = {1.8f * u, (u * u - 1.f) * (0.6f - 0.35f * t * t), 0.6f * t * (1.f - 0.7f * end)};
        }
        ClothDesc d = ClothDesc::of(mesh);
        d.position = {0.f, 2.f, 0.f};
        d.fabric = ClothFabric::canvas();
        d.iterations = 40;
        d.selfCollision = self;
        for (u32 row = 0; row <= 16; ++row) {
            d.pins.push_back({row * 49});
            d.pins.push_back({row * 49 + 48});
        }
        const ClothHandle c = hang(*world, d);
        const BodyHandle ball = *world->createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.22f)}, .position = {0.1f, 1.8f, 0.05f}, .mass = 10.f, .angularDamping = 0.5f});
        run(*world, 5.f);
        const glm::vec3 at = world->pose(ball).position;
        log::info("Cloth test: 10 kg lie in a hammock at {:.2f}, {:.2f}, {:.2f} m, {:.1f} % stretch{}", at.x, at.y, at.z, 100.f * world->state(c).stretch, self ? ", with self-collision" : "");
        check(at.y > 1.35f && at.y < 1.75f && std::abs(at.z) < 0.2f, "a hammock holds a ball", at.y);
        check(world->state(c).touching > 5, "which it touches", static_cast<f32>(world->state(c).touching));
    }
}

} // namespace

int testCloth() {
    Checks check;
    testRefused(check);
    testHanging(check);
    testDraping(check);
    testWind(check);
    testPins(check);
    testOthers(check);
    testLoad(check);
    testSelf(check);
    testBalloon(check);
    testRepeat(check);
    testSpeed(check);
    if (check.failed == 0) log::info("Cloth test: all {} checks passed", check.done);
    else log::error("Cloth test: {} of {} checks failed", check.failed, check.done);
    return check.failed;
}

int testSceneCloth(Scene& scene) {
    Checks check;
    const auto world = makeWorld();
    if (!world) return 1;
    GpuScene& gpu = scene.gpu();
    Physics* const before = scene.physics();
    const SceneSettings settings = scene.settings;
    scene.settings.windField = [](const glm::vec3&) { return glm::vec3(0.f); };
    scene.setPhysics(world.get());
    const usize entities = scene.entityCount();
    const auto step = [&](f32 seconds) {
        for (int k = 0; k < static_cast<int>(std::lround(seconds / kStep)); ++k) scene.stepPhysics(kStep);
        scene.applyPhysics();
        scene.update();
    };
    const glm::vec3 o(400.f, 50.f, 0.f);

    // A banner on a post that turns and moves.
    const Entity post = scene.createEntity("post", kNullEntity, Transform{.position = o});
    ClothDesc d;
    for (u32 k = 0; k <= 10; ++k) d.pins.push_back({k});
    const Entity banner = scene.createCloth("banner", clothSheet({1.f, 1.f}, {10, 10}), d, {}, {.position = {0.f, 2.f, 0.f}}, post);
    check(!scene.cloth(banner).valid(), "made by the first step");
    step(kStep);
    const ClothHandle c = scene.cloth(banner);
    check(world->valid(c) && scene.entityOf(c) == banner && world->state(c).pins == 11, "an entity with cloth");
    step(2.f);
    const InstanceHandle drawn = scene.registry().get<MeshRenderer>(banner).instance;
    const auto bounds = gpu.instanceBounds(drawn);
    check(bounds && glm::distance(glm::vec3(*bounds), glm::vec3(0.f, -0.5f, 0.f)) < 0.02f && std::abs(bounds->w - 0.707f) < 0.02f, "drawn where it hangs", bounds ? bounds->y : 0.f);
    scene.setRotation(post, glm::angleAxis(glm::half_pi<f32>(), glm::vec3(0.f, 1.f, 0.f)));
    step(3.f);
    std::vector<glm::vec3> at(world->vertexCount(c));
    world->clothVertices(c, at);
    check(glm::distance(at[0], o + glm::vec3(0.f, 2.f, 0.5f)) < 1e-3f && std::abs(at[120].x - o.x) < 0.05f, "it turns with the post", at[0].z);
    scene.setPosition(post, o + glm::vec3(100.f, 0.f, 0.f));
    scene.stepPhysics(kStep);
    check(world->state(c).stretch < 0.05f && world->state(c).center.x > o.x + 99.f, "put elsewhere in one piece", world->state(c).stretch);
    step(3.f);
    check(!world->state(c).active, "and sleeps there", world->state(c).speed);
    const auto resting = gpu.instanceBounds(drawn);
    scene.setScale(post, glm::vec3(2.f));
    scene.update(); // the cloth stays as large as it is, so within the larger entity it is drawn smaller
    const auto scaled = gpu.instanceBounds(drawn);
    check(resting && scaled && std::abs(scaled->w - 0.5f * resting->w) < 0.02f, "drawn as it is under any entity", scaled ? scaled->w : 0.f);

    // A sail finds the body above it, and a tie the body of another entity.
    const Entity hull = scene.createEntity("hull", kNullEntity, Transform{.position = o + glm::vec3(0.f, 0.f, 20.f)});
    scene.setRigidBody(hull, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(glm::vec3(0.5f))}, .mass = 10.f, .gravityFactor = 0.f});
    const Entity mast = scene.createEntity("mast", hull);
    const Entity sail = scene.createCloth("sail", clothSheet({1.f, 1.f}, {10, 10}), d, {}, {.position = {0.f, 2.f, 0.f}}, mast);
    const Entity bob = scene.createEntity("bob", kNullEntity, Transform{.position = o + glm::vec3(0.f, -0.5f, 40.f)});
    scene.setRigidBody(bob, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.1f)}, .mass = 0.5f});
    d.pins = {{0}, {10}};
    const Entity rag = scene.createCloth("rag", clothSheet({0.4f, 0.4f}, {10, 10}), d, {}, {.position = o + glm::vec3(0.f, 0.f, 40.f)}, kNullEntity, {{.vertex = 115, .entity = bob}});
    scene.settings.windField = [z = o.z + 20.f](const glm::vec3& p) { return std::abs(p.z - z) < 5.f ? glm::vec3(0.f, 0.f, 8.f) : glm::vec3(0.f); };
    step(1.f);
    check(scene.worldPosition(hull).z > o.z + 20.05f, "a sail pulls the body above it", scene.worldPosition(hull).z - o.z);
    check(world->pinned(scene.cloth(rag), 115) && scene.worldPosition(bob).y > o.y - 0.6f, "a rag holds what is tied to it", scene.worldPosition(bob).y - o.y);

    // Vertices by hand.
    const MeshData sheet = clothSheet({1.f, 1.f}, {1, 1});
    const auto mesh = gpu.createDynamicMesh(sheet.vertices, sheet.indices, "dynamic");
    const auto instance = mesh ? gpu.addInstance(*mesh, {}, glm::mat4(1.f)) : Expected<InstanceHandle>(Unexpected(mesh.error()));
    check(instance.has_value(), "a dynamic mesh");
    if (instance) {
        const std::array<glm::vec3, 4> corners{glm::vec3(0.f), {4.f, 0.f, 0.f}, {0.f, 0.f, 3.f}, {4.f, 0.f, 3.f}};
        check(!gpu.setVertices(*instance, std::span(corners).first(3)), "as many as it has");
        check(gpu.setVertices(*instance, corners), "set");
        const auto sphere = gpu.instanceBounds(*instance);
        check(sphere && std::abs(sphere->w - 2.5f) < 1e-3f, "and its bounds follow", sphere ? sphere->w : 0.f);
        gpu.destroyMesh(*mesh);
    }

    for (const Entity e : {rag, bob, post, hull}) scene.destroyEntity(e);
    check(world->stats().cloths == 0 && !world->valid(c) && !gpu.meshBounds(MeshHandle{}), "gone with their entities");
    (void)sail;
    check(scene.entityCount() == entities, "nothing is left over");
    scene.setPhysics(before);
    scene.settings = settings;
    if (check.failed == 0) log::info("Cloth in a scene: all {} checks passed", check.done);
    return check.failed;
}

} // namespace sandbox
