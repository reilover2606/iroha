#include "garment_test.hpp"

#include "mannequin.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace sandbox {

using namespace iroha;

namespace {

struct Checks {
    int done = 0, failed = 0;
    void operator()(bool ok, std::string_view what, f32 value = 0.f) {
        ++done;
        if (ok) return;
        ++failed;
        log::error("clothes test: {} ({})", what, value);
    }
};

constexpr std::array<const char*, static_cast<usize>(Act::Count)> kActs{"stands", "walks", "runs", "spins", "bends", "waves", "sits"};

/// How far points are inside a body, by the closest of its vertices and the way that one faces.
class Inside {
public:
    Inside(const MeshData& mesh, const std::vector<glm::vec3>& at) : at_(at), normals_(at.size(), glm::vec3(0.f)) {
        for (usize i = 0; i < mesh.indices.size(); i += 3) {
            const u32 a = mesh.indices[i], b = mesh.indices[i + 1], c = mesh.indices[i + 2];
            const glm::vec3 n = glm::cross(at[b] - at[a], at[c] - at[a]);
            for (const u32 k : {a, b, c}) normals_[k] += n;
        }
        for (u32 v = 0; v < at.size(); ++v) cells_[key(at[v])].push_back(v);
    }
    /// 0 outside or far from it.
    [[nodiscard]] f32 depth(const glm::vec3& p) const {
        f32 best = kCell * kCell;
        i32 closest = -1;
        const std::array<int, 3> k = key(p);
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    const auto it = cells_.find({k[0] + x, k[1] + y, k[2] + z});
                    if (it == cells_.end()) continue;
                    for (const u32 v : it->second) {
                        const glm::vec3 d = p - at_[v];
                        const f32 square = glm::dot(d, d);
                        if (square < best) {
                            best = square;
                            closest = static_cast<i32>(v);
                        }
                    }
                }
        if (closest < 0) return 0.f;
        const usize v = static_cast<usize>(closest);
        return std::max(-glm::dot(p - at_[v], glm::normalize(normals_[v])), 0.f);
    }

private:
    static constexpr f32 kCell = 0.05f;
    static std::array<int, 3> key(const glm::vec3& p) { return {static_cast<int>(std::floor(p.x / kCell)), static_cast<int>(std::floor(p.y / kCell)), static_cast<int>(std::floor(p.z / kCell))}; }
    const std::vector<glm::vec3>& at_;
    std::vector<glm::vec3> normals_;
    std::map<std::array<int, 3>, std::vector<u32>> cells_;
};

/// How well clothes sat, over some frames.
struct Fit {
    f32 deepest = 0.f;
    usize inside = 0, seen = 0;
    /// `belongs`: where the skin has each vertex. Where the body itself goes through itself there, in an armpit, nothing is outside.
    void look(const MeshData& body, const std::vector<glm::vec3>& skin, const std::vector<glm::vec3>& at, const std::vector<glm::vec3>& belongs) {
        const Inside in(body, skin);
        for (usize v = 0; v < at.size(); ++v) {
            const f32 d = in.depth(at[v]);
            if (d > 0.003f && in.depth(belongs[v]) > 0.003f) continue;
            deepest = std::max(deepest, d);
            inside += d > 0.003f ? 1 : 0;
            ++seen;
        }
    }
    [[nodiscard]] f32 share() const { return seen > 0 ? 100.f * static_cast<f32>(inside) / static_cast<f32>(seen) : 100.f; }
};

/// A mannequin and one of its clothes, stepped as Scene does it, without one.
struct Fitting {
    const Mannequin& m;
    Physics& world;
    const MeshData& body;
    MeshData mesh; ///< what is simulated of it
    std::vector<f32> loose;
    ClothBodyHandle skin;
    ClothHandle cloth;
    std::vector<glm::vec3> skinAt, to, at;
    f32 ms = 0.f;

    Fitting(const Mannequin& man, Physics& physics, Mannequin::Mesh kind, ClothDesc how, const Pose& pose, const glm::mat4& root = glm::mat4(1.f), u32 count = ~0u)
        : m(man), world(physics), body(man.model.meshes[Mannequin::Body]), mesh(cut(man.model.meshes[kind], kind, count)), loose(Mannequin::loose(mesh, kind)) {
        const auto joints = skinMatrices(m, pose, root);
        skinned(body, joints, skinAt);
        skinned(mesh, joints, to);
        const auto made = world.createClothBody(skinAt, body.indices);
        if (made) skin = *made;
        const ClothDesc shape = ClothDesc::of(mesh);
        how.vertices = shape.vertices;
        how.indices = shape.indices;
        how.loose = loose;
        how.start = to;
        how.alone = true;
        how.bodies = {skin};
        const auto c = world.createCloth(how);
        if (c) cloth = *c;
        else log::error("clothes test: {}", c.error().message);
        at = to;
    }
    ~Fitting() {
        world.destroyCloth(cloth);
        world.destroyClothBody(skin);
    }
    Fitting(const Fitting&) = delete;
    Fitting& operator=(const Fitting&) = delete;

    static MeshData cut(const MeshData& whole, Mannequin::Mesh kind, u32 count) {
        const ClothPattern p = coarserCloth(whole, count, Mannequin::loose(whole, kind));
        MeshData out;
        for (const u32 v : p.vertices) {
            out.vertices.push_back(whole.vertices[v]);
            out.skin.push_back(whole.skin[v]);
        }
        out.indices = p.indices;
        return out;
    }

    void step(const Pose& pose, f32 dt, const glm::mat4& root = glm::mat4(1.f)) {
        const auto joints = skinMatrices(m, pose, root);
        skinned(body, joints, skinAt);
        skinned(mesh, joints, to);
        const auto start = std::chrono::steady_clock::now();
        world.moveClothBody(skin, skinAt);
        world.setClothTargets(cloth, to);
        world.stepCloths({&cloth, 1}, dt);
        ms += std::chrono::duration<f32, std::milli>(std::chrono::steady_clock::now() - start).count();
        world.clothVertices(cloth, at);
    }
    [[nodiscard]] f32 strayed() const { ///< beyond what `loose` allows
        f32 most = 0.f;
        for (usize v = 0; v < at.size(); ++v) most = std::max(most, glm::distance(at[v], to[v]) - loose[v]);
        return most;
    }
};

ClothDesc fabricFor(Mannequin::Mesh kind) {
    ClothDesc d;
    d.fabric = kind == Mannequin::Shirt ? ClothFabric::jersey() : kind == Mannequin::Skirt ? ClothFabric::cotton() : ClothFabric::wool();
    d.thickness = 0.008f;
    d.iterations = 15;
    return d;
}

void testAct(Checks& check, const Mannequin& m, Mannequin::Mesh kind, Act what) {
    const auto world = std::move(*Physics::create({.threads = 1}));
    {
        {
            Fitting f(m, *world, kind, fabricFor(kind), act(what, 0.f));
            f32 strayed = 0.f, stretch = 0.f, shake = 0.f;
            Fit fit;
            std::vector<glm::vec3> before, last;
            constexpr int kFrames = 180;
            for (int k = 1; k <= kFrames; ++k) {
                last = before;
                before = f.at;
                f.step(act(what, static_cast<f32>(k) / 60.f), 1.f / 60.f);
                strayed = std::max(strayed, f.strayed());
                if (k > 30 && !last.empty()) {
                    f32 sum = 0.f;
                    for (usize v = 0; v < f.at.size(); ++v) sum += glm::length(f.at[v] - 2.f * before[v] + last[v]);
                    shake = std::max(shake, sum / static_cast<f32>(f.at.size()));
                }
                if (k % 15 != 0) continue;
                fit.look(f.body, f.skinAt, f.at, f.to);
                stretch = std::max(stretch, world->state(f.cloth).stretch);
            }
            const f32 share = fit.share();
            log::info("Clothes test: the {} of one who {}: {:.2f} % inside, {:.1f} mm at most; {:.0f} mm too far, stretched {:.0f} %, shakes {:.1f} mm; {} vertices {:.2f} ms", m.model.meshes[kind].name, kActs[static_cast<usize>(what)],
                      share, fit.deepest * 1000.f, strayed * 1000.f, stretch * 100.f, shake * 1000.f, f.at.size(), f.ms / kFrames);
            check(share < 1.5f, "clothes stay outside", share);
            check(strayed < 0.012f, "clothes stay as close as they may", strayed);
            check(stretch < 2.f, "clothes keep their size", stretch);
        }
    }
}

/// Someone who runs round in a circle of `radius` at `speed`, `rate` frames per second.
void testRounds(Checks& check, const Mannequin& m, Mannequin::Mesh kind, f32 rate) {
    const auto world = std::move(*Physics::create({.threads = 1}));
    {
        constexpr f32 kRadius = 3.9f, kSpeed = 3.6f;
        const auto root = [&](f32 t) {
            const f32 a = (t < 1.f ? 0.5f * t * t : t - 0.5f) * kSpeed / kRadius; // gets going within a second
            glm::mat4 r = glm::mat4_cast(glm::angleAxis(glm::pi<f32>() - a, glm::vec3(0.f, 1.f, 0.f)));
            r[3] = glm::vec4(std::cos(a) * kRadius, 0.f, std::sin(a) * kRadius, 1.f);
            return r;
        };
        Fitting f(m, *world, kind, fabricFor(kind), act(Act::Run, 0.f), root(0.f));
        f32 strayed = 0.f, stretch = 0.f;
        Fit fit;
        const int frames = static_cast<int>(3.f * rate);
        for (int k = 1; k <= frames; ++k) {
            const f32 t = static_cast<f32>(k) / rate;
            f.step(act(Act::Run, t), 1.f / rate, root(t));
            strayed = std::max(strayed, f.strayed());
            if (k % std::max(frames / 12, 1) != 0) continue;
            fit.look(f.body, f.skinAt, f.at, f.to);
            stretch = std::max(stretch, world->state(f.cloth).stretch);
        }
        const f32 share = fit.share();
        log::info("Clothes test: the {} of a runner at {} frames per second: {:.2f} % inside, {:.1f} mm at most; {:.0f} mm too far, stretched {:.0f} %; {:.2f} ms a frame", m.model.meshes[kind].name, rate, share,
                  fit.deepest * 1000.f, strayed * 1000.f, stretch * 100.f, f.ms / static_cast<f32>(frames));
        check(share < (rate < 20.f ? 5.f : 1.5f), "clothes stay outside", share);
        check(strayed < 0.012f, "clothes stay as close as they may", strayed);
        check(stretch < 2.f, "clothes keep their size", stretch);
    }
}

/// What an editor does: the same pose, finely, until it is at rest; then another body.
void testEditor(Checks& check, const Mannequin& m, Mannequin::Mesh kind) {
    const auto world = std::move(*Physics::create({.threads = 1}));
    ClothDesc fine = fabricFor(kind);
    fine.iterations = 40;
    fine.selfCollision = true;
    const Pose pose = act(Act::Stand, 0.f);
    Fitting f(m, *world, kind, fine, pose);
    int frames = 0;
    std::vector<glm::vec3> before;
    f32 moved = 1.f;
    for (; frames < 360 && moved > 2e-4f; ++frames) {
        before = f.at;
        f.step(pose, 1.f / 60.f);
        moved = 0.f;
        for (usize v = 0; v < before.size(); ++v) moved += glm::distance(before[v], f.at[v]) / static_cast<f32>(before.size());
    }
    Fit fit;
    fit.look(f.body, f.skinAt, f.at, f.to);
    const ClothState s = world->state(f.cloth);
    log::info("Clothes test: the {} in an editor lies still after {:.1f} s ({:.0f} ms a frame): {:.2f} % inside, stretched {:.0f} %", m.model.meshes[kind].name, static_cast<f32>(frames) / 60.f,
              f.ms / static_cast<f32>(frames), fit.share(), s.stretch * 100.f);
    check(moved <= 1e-3f, "clothes come to rest", moved);
    check(fit.share() < 0.5f, "clothes at rest are outside", fit.share());

    // A belly grows beneath it within a second.
    const auto joints = skinMatrices(m, pose, glm::mat4(1.f));
    MeshData fat = f.body;
    std::vector<glm::vec3> skin;
    for (int k = 1; k <= 90; ++k) {
        const f32 w = std::min(static_cast<f32>(k) / 60.f, 1.f);
        const MorphTarget& t = f.body.morphTargets[0];
        for (usize i = 0; i < t.positions.size(); ++i) {
            const usize v = t.vertices.empty() ? i : t.vertices[i];
            fat.vertices[v].position = f.body.vertices[v].position + t.positions[i] * w;
        }
        skinned(fat, joints, skin);
        world->moveClothBody(f.skin, skin);
        world->stepCloths({&f.cloth, 1}, 1.f / 60.f);
    }
    world->clothVertices(f.cloth, f.at);
    const Inside in(fat, skin);
    usize inside = 0;
    for (const glm::vec3& p : f.at) inside += in.depth(p) > 0.003f ? 1 : 0;
    const f32 share = 100.f * static_cast<f32>(inside) / static_cast<f32>(f.at.size());
    log::info("Clothes test: the {} over a belly: {:.2f} % inside", m.model.meshes[kind].name, share);
    check(share < 5.f, "clothes go round a belly", share);
}

/// Put somewhere else, and `inertia`.
void testCarried(Checks& check, const Mannequin& m) {
    const auto world = std::move(*Physics::create({.threads = 1}));
    const Pose pose = act(Act::Stand, 0.f);
    const auto place = [](const glm::vec3& at, f32 yaw) { return glm::translate(glm::mat4(1.f), at) * glm::mat4_cast(glm::angleAxis(yaw, glm::vec3(0.f, 1.f, 0.f))); };
    {
        Fitting f(m, *world, Mannequin::Cape, fabricFor(Mannequin::Cape), pose);
        for (int k = 0; k < 60; ++k) f.step(pose, 1.f / 60.f);
        const auto was = f.at;
        const glm::mat4 there = place({30.f, 5.f, -12.f}, 2.f);
        f.step(pose, 1.f / 60.f, there);
        f32 off = 0.f;
        for (usize v = 0; v < was.size(); ++v) off = std::max(off, glm::distance(f.at[v], glm::vec3(there * glm::vec4(was[v], 1.f))));
        check(off < 0.05f, "a cape goes along when its wearer is put somewhere else", off);
        for (int k = 0; k < 30; ++k) f.step(pose, 1.f / 60.f, there);
        const f32 speed = world->state(f.cloth).speed;
        check(speed < 0.3f, "and hangs there quietly", speed);
    }
    std::array<f32, 3> behind{};
    for (int n = 0; n < 3; ++n) {
        ClothDesc d = fabricFor(Mannequin::Cape);
        d.inertia = static_cast<f32>(n) * 0.5f;
        Fitting f(m, *world, Mannequin::Cape, d, pose);
        glm::mat4 at(1.f);
        for (int k = 1; k <= 90; ++k) {
            const f32 t = static_cast<f32>(k) / 60.f;
            at = place({0.f, 0.f, -3.f * t}, 0.f); // forward
            f.step(pose, 1.f / 60.f, at);
        }
        for (usize v = 0; v < f.at.size(); ++v) behind[static_cast<usize>(n)] += (f.at[v].z - f.to[v].z) / static_cast<f32>(f.at.size());
    }
    log::info("Clothes test: a cape trails {:.0f}, {:.0f} and {:.0f} mm behind with inertia 0, 0.5 and 1", behind[0] * 1000.f, behind[1] * 1000.f, behind[2] * 1000.f);
    check(behind[2] > behind[1] && behind[1] > behind[0] && behind[2] - behind[0] > 0.03f, "inertia decides how far a cape trails", behind[2] - behind[0]);
}

/// Clothes on clothes, coarser ones, a chair, and the same on any number of threads.
void testLayers(Checks& check, const Mannequin& m) {
    const auto world = std::move(*Physics::create({.threads = 1}));
    Fitting skirt(m, *world, Mannequin::Skirt, fabricFor(Mannequin::Skirt), act(Act::Walk, 0.f));
    const auto over = world->createClothBody(skirt.at, skirt.mesh.indices);
    check(over.has_value(), "cloth can be what other cloth lies on");
    if (!over) return;
    Fitting cape(m, *world, Mannequin::Cape, fabricFor(Mannequin::Cape), act(Act::Walk, 0.f));
    const std::array<ClothBodyHandle, 2> both{cape.skin, *over};
    world->setClothBodies(cape.cloth, both);
    Fit fit;
    for (int k = 1; k <= 120; ++k) {
        const Pose p = act(Act::Walk, static_cast<f32>(k) / 60.f);
        skirt.step(p, 1.f / 60.f);
        world->moveClothBody(*over, skirt.at);
        cape.step(p, 1.f / 60.f);
        if (k % 10 == 0) fit.look(cape.body, cape.skinAt, cape.at, cape.to);
    }
    check(fit.share() < 1.f, "a cape over a skirt stays outside", fit.share());
    world->destroyClothBody(*over);
    cape.step(act(Act::Walk, 2.f), 1.f / 60.f); // which is gone
    check(std::isfinite(cape.at[0].x), "what it lay on may go");
}

void testCoarse(Checks& check, const Mannequin& m) {
    const auto world = std::move(*Physics::create({.threads = 1}));
    for (const Mannequin::Mesh kind : {Mannequin::Shirt, Mannequin::Skirt, Mannequin::Cape}) {
        Fitting f(m, *world, kind, fabricFor(kind), act(Act::Walk, 0.f), glm::mat4(1.f), 400);
        Fit fit;
        for (int k = 1; k <= 120; ++k) {
            f.step(act(Act::Walk, static_cast<f32>(k) / 60.f), 1.f / 60.f);
            if (k % 10 == 0) fit.look(f.body, f.skinAt, f.at, f.to);
        }
        log::info("Clothes test: the {} of {} vertices: {:.2f} % inside, {:.2f} ms a frame", m.model.meshes[kind].name, f.at.size(), fit.share(), f.ms / 120.f);
        check(f.at.size() <= 410 && f.at.size() > 200, "a coarser cut has as many vertices as asked for", static_cast<f32>(f.at.size()));
        check(fit.share() < 1.5f, "coarse clothes stay outside", fit.share());
    }
}

void testThreads(Checks& check, const Mannequin& m) {
    std::array<std::vector<glm::vec3>, 2> ends;
    for (u32 n = 0; n < 2; ++n) {
        const auto world = std::move(*Physics::create({.threads = n == 0 ? 1 : 4}));
        Fitting a(m, *world, Mannequin::Cape, fabricFor(Mannequin::Cape), act(Act::Run, 0.f));
        Fitting b(m, *world, Mannequin::Skirt, fabricFor(Mannequin::Skirt), act(Act::Run, 0.f));
        const std::array<ClothHandle, 2> both{a.cloth, b.cloth};
        for (int k = 1; k <= 40; ++k) {
            const auto joints = skinMatrices(m, act(Act::Run, static_cast<f32>(k) / 60.f), glm::mat4(1.f));
            for (Fitting* f : {&a, &b}) {
                skinned(f->body, joints, f->skinAt);
                skinned(f->mesh, joints, f->to);
                world->moveClothBody(f->skin, f->skinAt);
                world->setClothTargets(f->cloth, f->to);
            }
            world->stepCloths(both, 1.f / 60.f);
        }
        world->clothVertices(a.cloth, a.at);
        ends[n] = a.at;
    }
    f32 off = 0.f;
    for (usize v = 0; v < ends[0].size(); ++v) off = std::max(off, glm::distance(ends[0][v], ends[1][v]));
    check(off == 0.f, "any number of threads gives the same", off);
}

void testInput(Checks& check, const Mannequin& m) {
    const auto world = std::move(*Physics::create({.threads = 1}));
    const MeshData& body = m.model.meshes[Mannequin::Body];
    const std::array<glm::vec3, 3> corner{glm::vec3(0.f), glm::vec3(1.f, 0.f, 0.f), glm::vec3(0.f, 1.f, 0.f)};
    const std::array<u32, 3> good{0, 1, 2}, bad{0, 1, 7};
    check(!world->createClothBody({}, {}), "a surface needs triangles");
    check(!world->createClothBody(corner, bad), "a surface needs indices in range");
    const auto one = world->createClothBody(corner, good);
    check(one && world->valid(*one), "a triangle is a surface");
    if (!one) return;
    world->moveClothBody(*one, {});
    world->destroyClothBody(*one);
    world->destroyClothBody(*one);
    check(!world->valid(*one), "a destroyed surface is not valid");

    ClothDesc d = ClothDesc::sheet({1.f, 1.f}, {4, 4});
    d.alone = true;
    d.loose = {0.f, 1.f};
    check(!world->createCloth(d), "`loose` has one value for each vertex");
    d.loose.clear();
    d.start.resize(3);
    check(!world->createCloth(d), "`start` has one value for each vertex");
    d.start.clear();
    d.bodies = {*one}; // gone
    const auto c = world->createCloth(d);
    check(c.has_value(), "cloth may name a surface that is gone");
    if (c) {
        world->stepCloths({&*c, 1}, 1.f / 60.f);
        const f32 before = world->state(*c).center.y;
        for (int k = 0; k < 30; ++k) world->step(1.f / 60.f);
        check(world->state(*c).center.y == before, "Physics::step leaves clothes alone");
        for (int k = 0; k < 30; ++k) world->stepCloths({&*c, 1}, 1.f / 60.f);
        check(world->state(*c).center.y < before - 0.3f, "stepCloths does not");
    }

    MeshData naked = m.model.meshes[Mannequin::Cape];
    naked.skin.clear();
    check(copySkin(naked, body) && naked.skin.size() == naked.vertices.size(), "a garment takes the skin of a body");
    f32 most = 0.f, least = 2.f;
    for (const SkinVertex& s : naked.skin) {
        const f32 sum = s.weights[0] + s.weights[1] + s.weights[2] + s.weights[3];
        most = std::max(most, sum);
        least = std::min(least, sum);
    }
    check(most < 1.01f && least > 0.99f, "its weights add up to 1", least);
    MeshData skinless = body;
    skinless.skin.clear();
    check(!copySkin(naked, skinless), "but not of one without");
}

} // namespace

int testClothes() {
    Checks check;
    const auto start = std::chrono::steady_clock::now();
    const Mannequin m = Mannequin::make();
    log::info("Clothes test: a mannequin of {} vertices, made in {:.1f} s", m.model.meshes[0].vertices.size(), std::chrono::duration<f32>(std::chrono::steady_clock::now() - start).count());
    // Each in a world of its own: on as many threads as there are, longest first.
    std::vector<std::function<void(Checks&)>> jobs;
    const std::array<Mannequin::Mesh, 3> all{Mannequin::Shirt, Mannequin::Skirt, Mannequin::Cape};
    for (const Mannequin::Mesh kind : all) {
        jobs.emplace_back([&m, kind](Checks& c) { testEditor(c, m, kind); });
        for (const f32 rate : {144.f, 30.f, 8.f}) jobs.emplace_back([&m, kind, rate](Checks& c) { testRounds(c, m, kind, rate); });
    }
    for (const Mannequin::Mesh kind : all) {
        for (u32 a = 0; a < static_cast<u32>(Act::Count); ++a) jobs.emplace_back([&m, kind, a](Checks& c) { testAct(c, m, kind, static_cast<Act>(a)); });
    }
    for (const auto test : {testCarried, testLayers, testCoarse, testThreads, testInput}) jobs.emplace_back([&m, test](Checks& c) { test(c, m); });
    std::vector<Checks> results(jobs.size());
    std::atomic<usize> next{0};
    std::vector<std::thread> threads;
    for (u32 t = 0; t < std::clamp(std::thread::hardware_concurrency(), 1u, 8u); ++t) {
        threads.emplace_back([&] {
            for (usize k = next++; k < jobs.size(); k = next++) jobs[k](results[k]);
        });
    }
    for (std::thread& t : threads) t.join();
    for (const Checks& c : results) {
        check.done += c.done;
        check.failed += c.failed;
    }
    if (check.failed == 0) log::info("Clothes test: all {} checks passed", check.done);
    else log::error("Clothes test: {} of {} checks failed", check.failed, check.done);
    return check.failed;
}

int testSceneClothes(Scene& scene) {
    Checks check;
    auto made = Physics::create();
    if (!made) return 1;
    std::unique_ptr<Physics> world = std::move(*made);
    GpuScene& gpu = scene.gpu();
    Physics* const before = scene.physics();
    const SceneSettings settings = scene.settings;
    const Entity camera = scene.activeCamera();
    const usize entities = scene.entityCount();
    scene.settings.windField = [](const glm::vec3&) { return glm::vec3(0.f); };
    scene.setPhysics(world.get());
    const glm::vec3 o(-400.f, 50.f, 0.f);

    const Mannequin m = Mannequin::make(0.03f);
    const auto model = gpu.uploadModel(m.model);
    check(model.has_value(), "a mannequin is a model");
    if (!model) return check.failed;
    const Entity root = scene.instantiate(*model);
    scene.setTransform(root, Transform{.position = o});
    std::vector<Entity> joints(Mannequin::JointCount, kNullEntity);
    Entity body = kNullEntity, shirt = kNullEntity, cape = kNullEntity, skirt = kNullEntity;
    std::vector<Entity> all{root};
    for (usize k = 0; k < all.size(); ++k) {
        for (const Entity c : scene.children(all[k])) all.push_back(c);
        const std::string name(scene.name(all[k]));
        for (u32 j = 0; j < Mannequin::JointCount; ++j) {
            if (m.model.nodes[j].name == name) joints[j] = all[k];
        }
        if (name == "body") body = all[k];
        if (name == "shirt") shirt = all[k];
        if (name == "skirt") skirt = all[k];
        if (name == "cape") cape = all[k];
    }
    f32 time = 0.f;
    const auto pose = [&](Act what) {
        const Pose p = act(what, time);
        for (u32 j = 0; j < Mannequin::JointCount; ++j) scene.setTransform(joints[j], p.joints[j]);
    };
    const auto go = [&](Act what, int frames) {
        for (int k = 0; k < frames; ++k) {
            time += 1.f / 60.f;
            pose(what);
            scene.stepPhysics(1.f / 60.f);
            scene.applyPhysics();
            scene.update();
        }
    };
    // Of what is drawn of a garment, in the world.
    const auto bounds = [&](Entity e) {
        const auto b = gpu.instanceBounds(scene.registry().get<MeshRenderer>(e).instance);
        return b ? *b : Sphere(0.f);
    };
    const auto dress = [&](Mannequin::Mesh kind, std::initializer_list<std::string_view> over, f32 range = 0.f) {
        const MeshData& mesh = m.model.meshes[kind];
        GarmentDesc d{.cloth = fabricFor(kind), .loose = Mannequin::loose(mesh, kind), .range = range};
        d.cloth.iterations = 8;
        return scene.dress(root, m.model, mesh.name, over, d);
    };

    pose(Act::Stand);
    scene.update();
    check(scene.dress(root, m.model, "hat", {"body"}) == 0, "there is no hat");
    check(dress(Mannequin::Shirt, {"body"}) == 1 && dress(Mannequin::Skirt, {"body", "shirt"}) == 1 && dress(Mannequin::Cape, {"body", "shirt"}) == 1, "dressed");
    check(scene.registry().all_of<ClothSurface>(body) && !scene.registry().all_of<ClothSurface>(shirt), "the body is what they lie on, the shirt a garment");
    const Sphere skinnedCape = bounds(cape);
    go(Act::Stand, 1);
    const ClothHandle c = scene.garmentCloth(cape);
    check(world->valid(c) && world->valid(scene.garmentCloth(shirt)) && world->valid(scene.garmentCloth(skirt)), "cloth once time goes on");
    check(world->stats().cloths == 3, "three of them", static_cast<f32>(world->stats().cloths));
    go(Act::Walk, 60);
    std::vector<glm::vec3> at(world->vertexCount(c));
    world->clothVertices(c, at);
    glm::vec3 middle(0.f);
    for (const glm::vec3& p : at) middle += p / static_cast<f32>(at.size());
    check(glm::distance(middle, o + glm::vec3(0.f, 1.f, 0.2f)) < 0.6f, "a cape hangs on its wearer", glm::distance(middle, o));
    // What is drawn is the cloth.
    const auto drawnAt = [&](Entity e) {
        std::vector<glm::vec3> out;
        const glm::mat4 w = scene.worldMatrix(e);
        for (const Vertex& v : scene.registry().get<Garment>(e).drawn) out.push_back(glm::vec3(w * glm::vec4(v.position, 1.f)));
        return out;
    };
    const auto off = [&](Entity e) { // the drawn vertices from the simulated ones
        const Garment& g = scene.registry().get<Garment>(e);
        const auto drawn = drawnAt(e);
        std::vector<glm::vec3> cloth(world->vertexCount(g.cloth));
        world->clothVertices(g.cloth, cloth);
        f32 most = 0.f;
        for (usize s = 0; s < g.pattern->source.size(); ++s) most = std::max(most, glm::distance(drawn[g.pattern->source[s]], cloth[s]));
        return most;
    };
    for (const Entity e : {shirt, skirt, cape}) check(off(e) < 0.012f, "it is drawn where it is", off(e));
    bool unit = true;
    for (const Vertex& v : scene.registry().get<Garment>(cape).drawn) unit = unit && std::abs(glm::length(v.normal) - 1.f) < 1e-3f && std::isfinite(v.tangent.x);
    check(unit, "with normals and tangents");
    const Sphere hanging = bounds(cape);
    check(hanging.w > 0.2f && glm::distance(glm::vec3(hanging), glm::vec3(skinnedCape)) < 1.f, "and has bounds", hanging.w);

    // Time stands still: clothes follow the pose, and nothing is stepped.
    const auto still = drawnAt(cape);
    scene.setPosition(root, o + glm::vec3(1.f, 0.f, 0.f));
    scene.update();
    const auto moved = drawnAt(cape);
    f32 wrong = 0.f;
    for (usize v = 0; v < moved.size(); ++v) wrong = std::max(wrong, std::abs(glm::distance(moved[v], still[v]) - 1.f));
    check(wrong < 1e-3f, "a paused character can be moved", wrong);
    // Put elsewhere.
    scene.setPosition(root, o + glm::vec3(80.f, 0.f, 0.f));
    go(Act::Walk, 2);
    check(world->state(c).stretch < 1.f && std::abs(world->state(c).center.x - o.x - 80.f) < 1.f, "clothes go along to another place", world->state(c).stretch);
    // A belly, and another size.
    scene.setMorphWeights(body, {1.f});
    scene.update();
    go(Act::Stand, 60);
    f32 jolt = 0.f;
    for (int k = 1; k <= 25; ++k) { // it grows
        scene.setScale(root, glm::vec3(1.f + 0.02f * static_cast<f32>(k)));
        go(Act::Stand, 1);
        jolt = std::max(jolt, world->state(scene.garmentCloth(cape)).speed);
    }
    check(jolt < 1.5f, "and they stay calm while it grows", jolt);
    go(Act::Stand, 30);
    const ClothHandle larger = scene.garmentCloth(skirt);
    check(world->valid(larger) && !world->valid(c), "a larger character gets larger clothes");
    check(off(cape) < 0.012f * 1.5f && bounds(cape).w > 0.6f * hanging.w, "drawn as large as they are", bounds(cape).w);
    scene.setScale(root, glm::vec3(1.f));
    // An editor: no world steps.
    const f32 speed = [&] {
        pose(Act::Stand);
        scene.stepGarments(1.f / 60.f, 240);
        scene.update();
        return world->state(scene.garmentCloth(cape)).speed;
    }();
    check(speed < 0.2f, "stepGarments lets them hang", speed);

    // Skinned again: within a moment, without cloth.
    scene.registry().get<Garment>(cape).active = false;
    go(Act::Stand, 5);
    check(world->valid(scene.garmentCloth(cape)), "it changes over");
    go(Act::Stand, 20);
    check(!scene.garmentCloth(cape).valid() && !scene.registry().get<Garment>(cape).instance.valid(), "inactive clothes are skinned");
    scene.registry().get<Garment>(cape).active = true;
    go(Act::Stand, 1);
    check(world->valid(scene.garmentCloth(cape)), "and cloth again");
    const Entity eye = scene.createEntity("eye", kNullEntity, Transform{.position = scene.worldPosition(root) + glm::vec3(0.f, 1.f, 30.f)});
    scene.registry().emplace<Camera>(eye);
    scene.setActiveCamera(eye);
    dress(Mannequin::Cape, {"body"}, 10.f);
    go(Act::Stand, 2);
    check(!scene.garmentCloth(cape).valid(), "far away it is skinned");
    scene.setPosition(eye, scene.worldPosition(root) + glm::vec3(0.f, 1.f, 5.f));
    go(Act::Stand, 2);
    check(world->valid(scene.garmentCloth(cape)), "close by it is cloth");

    // What they lie on goes, the shirt first.
    scene.removeGarment(shirt);
    go(Act::Walk, 3);
    check(world->valid(scene.garmentCloth(skirt)) && !scene.garmentCloth(shirt).valid(), "a shirt comes off");
    scene.destroyEntity(body);
    go(Act::Walk, 3);
    check(world->valid(scene.garmentCloth(skirt)) && std::isfinite(world->state(scene.garmentCloth(skirt)).center.y), "clothes outlast the body");
    // Another world, and none.
    scene.setPhysics(nullptr);
    pose(Act::Walk);
    scene.update();
    check(!scene.garmentCloth(skirt).valid(), "without physics they are skinned");
    scene.setPhysics(world.get());
    go(Act::Walk, 2);
    check(world->valid(scene.garmentCloth(skirt)), "with it again, cloth");
    scene.destroyEntity(root);
    scene.destroyEntity(eye);
    check(world->stats().cloths == 0, "gone with their entities", static_cast<f32>(world->stats().cloths));
    check(scene.entityCount() == entities, "nothing is left over");
    gpu.destroyModel(*model);
    if (scene.valid(camera)) scene.setActiveCamera(camera);
    scene.setPhysics(before);
    scene.settings = settings;
    if (check.failed == 0) log::info("Clothes in a scene: all {} checks passed", check.done);
    else log::error("Clothes in a scene: {} of {} checks failed", check.failed, check.done);
    return check.failed;
}

} // namespace sandbox
