#include "ragdoll_test.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sandbox {

using namespace iroha;

namespace {

constexpr f32 kStep = 1.f / 60.f;

struct Checks {
    int done = 0, failed = 0;
    bool operator()(bool ok, std::string_view what, f32 value = 0.f) {
        ++done;
        if (ok) return true;
        ++failed;
        log::error("ragdoll test: {} ({})", what, value);
        return false;
    }
};

struct World {
    Scene& scene;
    Physics& p;
    ModelHandle robot;
    glm::vec3 o; ///< clear of everything

    /// As an application does it, a frame per step.
    void run(f32 seconds) {
        for (int k = 0; k < static_cast<int>(std::lround(seconds / kStep)); ++k) {
            scene.stepPhysics(kStep);
            scene.applyPhysics();
            scene.animate(kStep);
            scene.update();
        }
    }
    Entity spawn(const glm::vec3& at, std::string_view clip = "idle", f32 yaw = 0.f, const glm::vec3& scale = glm::vec3(1.f)) {
        const Entity e = scene.instantiate(robot, Transform{.position = o + at, .rotation = glm::angleAxis(yaw, glm::vec3(0.f, 1.f, 0.f)), .scale = scale});
        if (!clip.empty()) scene.playAnimation(e, clip);
        return e;
    }
    Entity bone(Entity root, std::string_view name) const {
        std::vector<Entity> all{root};
        for (usize k = 0; k < all.size(); ++k) {
            if (scene.name(all[k]) == name) return all[k];
            for (const Entity c : scene.children(all[k])) all.push_back(c);
        }
        return kNullEntity;
    }
    glm::vec3 at(Entity root, std::string_view name) const { return scene.worldPosition(bone(root, name)) - o; }
    glm::quat turn(Entity root, std::string_view name) const { return glm::normalize(glm::quat_cast(glm::mat3(scene.worldMatrix(bone(root, name))))); }
};

f32 between(const glm::quat& a, const glm::quat& b) { return 2.f * std::acos(std::min(std::abs(glm::dot(glm::normalize(a), glm::normalize(b))), 1.f)); }

void testMeasure(Checks& check, World& w) {
    const Entity e = w.spawn({0.f, 0.f, 0.f});
    const RagdollDesc d = w.scene.measureRagdoll(e, {.mass = 70.f});
    f32 mass = 0.f;
    for (const RagdollPart& p : d.parts) {
        mass += p.mass;
        const PhysicsShape& s = p.shapes[0];
        log::info("ragdoll test: {:10} on {:10} {} {:5.2f} kg, {} {:.3f} {:.3f} {:.3f}", p.bone, p.parent, p.joint == RagdollJoint::Hinge ? "hinge" : "ball ", p.mass,
                  s.type == PhysicsShapeType::Box ? "box" : s.type == PhysicsShapeType::Capsule ? "capsule" : "ball", s.halfExtents.x, s.halfExtents.y, s.halfExtents.z);
    }
    const auto part = [&](std::string_view name) {
        const auto it = std::ranges::find(d.parts, name, &RagdollPart::bone);
        return it == d.parts.end() ? nullptr : &*it;
    };
    check(d.parts.size() == 11 || d.parts.size() == 10, "a part for each bone", static_cast<f32>(d.parts.size()));
    check(!d.parts.empty() && d.parts[0].bone == "hips" && d.parts[0].parent.empty(), "from the hips");
    check(std::abs(mass - 70.f) < 1.f, "with the mass asked for", mass);
    for (const std::string_view s : {"L", "R"}) {
        const RagdollPart* shin = part("shin." + std::string(s));
        const RagdollPart* arm = part("forearm." + std::string(s));
        if (!check(shin && arm, "arms and legs")) continue;
        check(shin->joint == RagdollJoint::Hinge && arm->joint == RagdollJoint::Hinge && shin->parent == "thigh." + std::string(s), "knees and elbows bend one way");
        check(shin->axis.x > 0.99f, "a knee bends backward", shin->axis.x);
        check(arm->axis.x < -0.99f, "an elbow forward", arm->axis.x);
    }
    check(w.scene.measureRagdoll(kNullEntity).parts.empty() && w.scene.measureRagdoll(w.scene.createEntity("nothing")).parts.empty(), "nothing has no bones");
    RagdollDesc wrong = d;
    wrong.parts[2].parent = "nowhere";
    check(!w.scene.setRagdoll(e, wrong), "parts must hang together");
    wrong = d;
    wrong.parts[1].bone = "nowhere";
    check(!w.scene.setRagdoll(e, wrong), "and exist");
    check(!w.scene.goLimp(e) && !w.scene.recover(e), "without a ragdoll nothing goes limp");
    check(w.scene.setRagdoll(e, d) && w.scene.setRagdoll(e), "set twice");
    w.scene.destroyEntity(e);
}

void testFall(Checks& check, World& w) {
    Scene& s = w.scene;
    Physics& p = w.p;
    const Entity e = w.spawn({0.f, 0.f, 0.f});
    s.setCharacter(e, {.radius = 0.28f, .height = 1.7f});
    s.setRagdoll(e);
    w.run(kStep);
    const u32 before = p.stats().bodies;
    w.run(0.5f);
    check(p.stats().bodies == before, "while it stands it has no bodies but its character's");
    check(s.goLimp(e), "it goes limp");
    const RagdollState first = s.ragdollState(e);
    check(first.limp && first.whole && first.upright && first.facing.z > 0.9f, "all of it, standing");
    check(!p.valid(s.registry().get<CharacterController>(e).character), "its capsule is gone");
    check(p.valid(s.ragdollBody(e)) && s.body(e) == s.ragdollBody(e) && p.valid(s.ragdollBody(e, "head")) && !s.ragdollBody(e, "tail").valid(), "its bones have bodies");
    check(s.entityOf(s.ragdollBody(e, "head")) == e && s.boneOf(s.ragdollBody(e, "head")) == w.bone(e, "neck"), "which know whose they are");
    f32 fastest = 0.f, stretched = 0.f, apart = 0.f;
    const f32 thigh = glm::distance(w.at(e, "thigh.L"), w.at(e, "shin.L"));
    const std::vector<BodyHandle> parts = s.ragdollBodies(e);
    for (int k = 0; k < 360; ++k) {
        w.run(kStep);
        for (const BodyHandle b : parts) fastest = std::max(fastest, glm::length(p.velocity(b)));
        stretched = std::max(stretched, std::abs(glm::distance(w.at(e, "thigh.L"), w.at(e, "shin.L")) - thigh));
        apart = std::max(apart, glm::distance(p.pose(s.ragdollBody(e, "shin.L")).position - w.o, w.at(e, "shin.L")));
    }
    check(fastest > 1.5f && fastest < 8.f, "it falls, and does not burst", fastest);
    check(stretched < 1e-4f, "its limbs keep their length", stretched);
    check(apart < 0.03f, "and are drawn where their bodies are", apart);
    const RagdollState lying = s.ragdollState(e);
    log::info("ragdoll test: hips at {:.2f} m, head at {:.2f} m, still for {:.1f} s, face {}", lying.position.y, w.at(e, "head").y, lying.still, lying.faceUp ? "up" : "down");
    check(lying.position.y < 0.35f && w.at(e, "head").y < 0.4f && !lying.upright, "it lies there", lying.position.y);
    check(lying.still > 0.5f, "at rest", lying.still);
    check(std::abs(s.worldPosition(e).y) < 0.02f && glm::distance(glm::vec2(s.worldPosition(e).x, s.worldPosition(e).z), glm::vec2(lying.position.x, lying.position.z)) < 0.02f,
          "the entity is on the floor below the hips", s.worldPosition(e).y);

    // Up again.
    const glm::vec3 hips = w.at(e, "hips"), head = w.at(e, "head"), hand = w.at(e, "forearm.L");
    check(s.recover(e, 0.8f) && !s.recover(e), "it recovers, once");
    s.update();
    const f32 jump = std::max({glm::distance(hips, w.at(e, "hips")), glm::distance(head, w.at(e, "head")), glm::distance(hand, w.at(e, "forearm.L"))});
    check(jump < 0.01f, "from where it lay", jump);
    f32 most = 0.f;
    glm::vec3 last = w.at(e, "head");
    for (int k = 0; k < 70; ++k) {
        w.run(kStep);
        most = std::max(most, glm::distance(last, w.at(e, "head")));
        last = w.at(e, "head");
    }
    check(most < 0.08f, "smoothly", most);
    const Entity twin = w.spawn({5.f, 0.f, 0.f});
    s.registry().get<Animator>(twin).states = s.registry().get<Animator>(e).states;
    const RagdollState up = s.ragdollState(e);
    check(!up.limp && !up.recovering && up.upright && last.y > 1.2f, "and stands", last.y);
    w.run(0.2f);
    check(glm::dot(s.ragdollState(e).facing, lying.facing) > 0.95f, "facing as announced", glm::dot(s.ragdollState(e).facing, lying.facing));
    check(p.valid(s.registry().get<CharacterController>(e).character) && p.stats().bodies == before, "with a capsule, and no other bodies");
    s.characterInput(e)->velocity = {1.5f, 0.f, 0.f};
    const f32 x = s.worldPosition(e).x;
    w.run(1.f);
    check(s.worldPosition(e).x > x + 1.f, "and walks", s.worldPosition(e).x - x);

    s.goLimp(e);
    w.run(0.2f);
    s.destroyEntity(e);
    s.destroyEntity(twin);
    w.run(kStep);
    check(p.stats().bodies <= before, "destroyed while limp, its bodies go too", static_cast<f32>(p.stats().bodies));
}

void testSpeed(Checks& check, World& w) {
    Scene& s = w.scene;
    Physics& p = w.p;
    // Moved by the application: it falls as fast.
    const Entity e = w.spawn({-4.f, 1.f, 0.f}, "run");
    s.setRagdoll(e);
    for (int k = 0; k < 30; ++k) {
        s.setPosition(e, w.o + glm::vec3(-4.f + 5.f * kStep * static_cast<f32>(k), 1.f, 0.f));
        w.run(kStep);
    }
    s.goLimp(e, {.velocity = {0.f, 2.f, 0.f}});
    const glm::vec3 v = p.velocity(s.ragdollBody(e));
    check(std::abs(v.x - 5.f) < 0.8f && std::abs(v.y - 2.f) < 1.f, "it goes on as fast as it was", v.x);
    p.addImpulse(s.ragdollBody(e, "head"), {0.f, 0.f, 60.f});
    w.run(0.1f);
    check(p.velocity(s.ragdollBody(e, "head")).z > 1.f, "a hit on the head", p.velocity(s.ragdollBody(e, "head")).z);
    // From one ragdoll to another scale, turned, below a parent.
    const Entity cart = s.createEntity("cart", kNullEntity, Transform{.position = w.o + glm::vec3(3.f, 0.5f, 3.f), .rotation = glm::angleAxis(1.f, glm::vec3(0.f, 1.f, 0.f)), .scale = glm::vec3(0.5f)});
    const Entity child = w.spawn({}, "idle");
    s.setParent(child, cart);
    s.setTransform(child, Transform{});
    s.setRagdoll(child);
    w.run(0.1f);
    const glm::quat hips = w.turn(child, "hips");
    s.goLimp(child);
    w.run(kStep);
    check(between(hips, w.turn(child, "hips")) < 0.05f, "below a turned, scaled parent it starts as it stood", between(hips, w.turn(child, "hips")));
    w.run(3.f);
    const f32 off = glm::distance(p.pose(s.ragdollBody(child, "forearm.R")).position - w.o, w.at(child, "forearm.R"));
    check(off < 0.03f && w.at(child, "head").y < 0.3f, "and falls, half as large", off);
    // Another entity's body, left without a bump.
    const Entity seat = s.createEntity("seat", kNullEntity, Transform{.position = w.o + glm::vec3(-6.f, 0.5f, 5.f)});
    s.setRigidBody(seat, {.shapes = {PhysicsShape::box(glm::vec3(0.5f))}});
    const Entity rider = w.spawn({-6.f, 0.4f, 5.f});
    s.setRagdoll(rider);
    w.run(0.1f);
    s.goLimp(rider, {.off = seat});
    f32 fastest = 0.f;
    for (int k = 0; k < 20; ++k) {
        w.run(kStep);
        fastest = std::max(fastest, glm::length(p.velocity(s.ragdollBody(rider))));
    }
    check(fastest < 4.f, "in the middle of what it leaves", fastest);
    for (const Entity x : {e, cart, seat, rider}) s.destroyEntity(x);
}

void testMuscles(Checks& check, World& w) {
    Scene& s = w.scene;
    // Hung up by the hips: what its muscles do shows in its limbs.
    const auto error = [&](Entity e, Entity like) {
        f32 worst = 0.f;
        for (const std::string_view name : {"spine", "arm.L", "arm.R", "forearm.L", "thigh.R", "shin.R"}) {
            worst = std::max(worst, between(s.transform(w.bone(e, name)).rotation, s.transform(w.bone(like, name)).rotation));
        }
        return worst;
    };
    const Entity twin = w.spawn({3.f, 0.f, -4.f}, "wave");
    f32 errors[2] = {};
    for (int k = 0; k < 2; ++k) {
        const Entity e = w.spawn({static_cast<f32>(-3 * k), 1.5f, -4.f}, "wave");
        s.registry().get<Animator>(e).states = s.registry().get<Animator>(twin).states;
        s.setRagdoll(e);
        w.run(0.1f);
        s.goLimp(e, {.muscles = k == 0 ? 1.f : 0.f});
        const auto hook = w.p.createBody({.shapes = {PhysicsShape::ball(0.01f)}, .position = w.p.pose(s.ragdollBody(e)).position});
        (void)w.p.createJoint({.type = JointType::Fixed, .a = s.ragdollBody(e), .b = *hook, .anchor = w.p.pose(*hook).position});
        w.run(1.5f);
        errors[k] = error(e, twin);
        if (k == 0) {
            s.registry().get<Ragdoll>(e).muscles = 0.f;
            w.run(1.5f);
            check(error(e, twin) > 0.5f, "until they let go", error(e, twin));
        }
        w.p.destroyBody(*hook);
        s.destroyEntity(e);
    }
    log::info("ragdoll test: off the animation by {:.2f} rad with muscles, {:.2f} without", errors[0], errors[1]);
    check(errors[0] < 0.35f, "with muscles it follows the animation", errors[0]);
    check(errors[1] > 0.5f, "and without it hangs", errors[1]);
    s.destroyEntity(twin);
}

void testPart(Checks& check, World& w) {
    Scene& s = w.scene;
    Physics& p = w.p;
    const Entity e = w.spawn({0.f, 0.f, 4.f}, "wave"), twin = w.spawn({2.f, 0.f, 4.f}, "wave");
    s.registry().get<Animator>(twin).states = s.registry().get<Animator>(e).states;
    s.setCharacter(e, {});
    s.setRagdoll(e);
    w.run(0.2f);
    const char* waving = between(s.transform(w.bone(e, "arm.L")).rotation, glm::quat(1.f, 0.f, 0.f, 0.f)) > between(s.transform(w.bone(e, "arm.R")).rotation, glm::quat(1.f, 0.f, 0.f, 0.f)) ? "L" : "R";
    const std::string arm = std::string("arm.") + waving, lower = std::string("forearm.") + waving;
    check(!s.goLimp(e, {.bone = "tail"}), "no such bone");
    check(s.goLimp(e, {.bone = arm}), "one arm");
    const RagdollState state = s.ragdollState(e);
    check(state.limp && !state.whole && p.valid(s.registry().get<CharacterController>(e).character), "only that, it still stands");
    s.characterInput(e)->velocity = {0.f, 0.f, -1.f};
    w.run(2.f);
    check(std::abs(w.at(e, "head").y - w.at(twin, "head").y) < 0.02f && s.worldPosition(e).z < w.o.z + 2.6f, "it walks on", s.worldPosition(e).z - w.o.z);
    s.characterInput(e)->velocity = {};
    w.run(3.f);
    const f32 hang = w.at(e, lower).y - w.at(e, arm).y;
    check(hang < -0.2f, "the arm hangs", hang);
    check(glm::distance(p.pose(s.ragdollBody(e, "head")).position - w.o, w.at(e, "neck")) < 0.05f, "the other bodies follow the animation");
    check(s.recover(e, 0.3f), "back");
    w.run(0.5f);
    s.registry().get<Animator>(e).states = s.registry().get<Animator>(twin).states;
    w.run(kStep * 2.f);
    f32 worst = 0.f;
    for (const std::string& name : {arm, lower, std::string("head")}) worst = std::max(worst, between(s.transform(w.bone(e, name)).rotation, s.transform(w.bone(twin, name)).rotation));
    check(worst < 0.01f, "it waves again as if nothing had been", worst);
    // First the arm, then all.
    s.goLimp(e, {.bone = arm});
    w.run(0.2f);
    check(s.goLimp(e) && s.ragdollState(e).whole, "then all of it");
    w.run(1.5f);
    check(s.ragdollState(e).position.y < 0.5f + w.o.y, "falls", s.ragdollState(e).position.y);
    s.removeRagdoll(e);
    s.registry().get<Animator>(e).states = s.registry().get<Animator>(twin).states;
    w.run(0.1f);
    check(w.at(e, "head").y > 1.2f, "without its ragdoll it stands at once", w.at(e, "head").y);
    s.destroyEntity(e);
    s.destroyEntity(twin);
}

void testSolid(Checks& check, World& w) {
    Scene& s = w.scene;
    Physics& p = w.p;
    const Entity e = w.spawn({0.f, 0.f, 0.f});
    s.setCharacter(e, {});
    s.setRagdoll(e, {.layer = 3, .solid = true});
    w.run(0.3f);
    const glm::vec3 head = s.worldPosition(w.bone(e, "head")) + glm::vec3(0.f, 0.1f, 0.f);
    const auto hit = p.raycast(head + glm::vec3(0.f, 0.f, 4.f), {0.f, 0.f, -1.f}, 8.f, {.layers = 1u << 3});
    check(hit && s.entityOf(hit->body) == e && s.boneOf(hit->body) == w.bone(e, "neck"), "a ray finds the head");
    s.characterInput(e)->velocity = {1.f, 0.f, 0.f};
    w.run(1.f);
    check(s.worldPosition(e).x > w.o.x + 0.8f, "its bones are not in its own way", s.worldPosition(e).x - w.o.x);
    check(glm::distance(p.pose(s.ragdollBody(e, "head")).position, s.worldPosition(w.bone(e, "neck"))) < 0.05f, "and go along");
    s.goLimp(e);
    w.run(2.f);
    s.recover(e, 0.2f);
    w.run(0.5f);
    check(p.valid(s.ragdollBody(e, "head")) && p.type(s.ragdollBody(e, "head")) == BodyType::Kinematic, "after a fall as well");
    // The Physics is taken away while limp.
    s.goLimp(e);
    w.run(0.3f);
    s.setPhysics(nullptr);
    s.update();
    check(!s.goLimp(e) && !s.ragdollState(e).limp, "without a Physics it does not fall");
    s.setPhysics(&p);
    w.run(0.2f);
    check(s.goLimp(e), "with one it does again");
    // A model taken apart.
    s.destroyEntity(w.bone(e, "arm.L"));
    w.run(0.2f);
    check(!s.goLimp(e), "not one that has lost an arm");
    s.destroyEntity(e);
}

/// A heap, thrown about: nothing may burst, sink or come apart.
void testHeap(Checks& check, World& w) {
    Scene& s = w.scene;
    Physics& p = w.p;
    std::vector<Entity> all;
    for (int k = 0; k < 8; ++k) {
        const char* clips[] = {"idle", "walk", "run", "wave"};
        const f32 x = static_cast<f32>(k);
        const Entity e = w.spawn({0.3f * std::sin(2.f * x), 1.f + 1.6f * x, 0.3f * std::cos(3.f * x)}, clips[k % 4], 1.3f * x);
        s.setRagdoll(e);
        all.push_back(e);
    }
    w.run(0.2f);
    for (const Entity e : all) s.goLimp(e, {.velocity = {0.f, -4.f, 0.f}});
    f32 fastest = 0.f, deepest = 0.f, apart = 0.f, last = 0.f, ms = 0.f;
    for (int k = 0; k < 480; ++k) {
        w.run(kStep);
        ms += p.stats().stepMs / 480.f;
        last = 0.f;
        for (const Entity e : all) {
            for (const BodyHandle b : s.ragdollBodies(e)) {
                fastest = std::max(fastest, glm::length(p.velocity(b)));
                deepest = std::min(deepest, p.centerOfMass(b).y - w.o.y);
                last = std::max(last, glm::distance(p.pose(b).position, s.worldPosition(s.boneOf(b))));
            }
        }
        apart = std::max(apart, last);
    }
    f32 stillest = 1e9f;
    for (const Entity e : all) stillest = std::min(stillest, s.ragdollState(e).still);
    log::info("ragdoll test: a heap of 8: up to {:.1f} m/s, joints off by {:.3f} m at most and {:.3f} m at the end, all still for {:.1f} s, {:.2f} ms a step", fastest, apart, last, stillest, ms);
    check(fastest < 25.f, "a heap does not burst", fastest);
    check(deepest > -0.05f, "nor sink", deepest);
    check(apart < 0.25f, "nor come apart as they hit the floor", apart);
    check(last < 0.03f, "or later", last);
    check(stillest > 0.f, "and comes to rest", stillest);
    for (const Entity e : all) s.destroyEntity(e);
}

} // namespace

int testRagdolls(Scene& scene, ModelHandle robot) {
    Checks check;
    auto made = Physics::create({.threads = 1});
    if (!check(made.has_value(), "physics")) return 1;
    World w{scene, **made, robot, {600.f, 0.f, 500.f}};
    scene.setPhysics(made->get());
    const Entity floor = scene.createEntity("floor", kNullEntity, Transform{.position = w.o - glm::vec3(0.f, 0.5f, 0.f)});
    scene.setRigidBody(floor, {.shapes = {PhysicsShape::box({20.f, 0.5f, 20.f})}});
    testMeasure(check, w);
    testFall(check, w);
    testSpeed(check, w);
    testMuscles(check, w);
    testPart(check, w);
    testSolid(check, w);
    testHeap(check, w);
    scene.destroyEntity(floor);
    scene.setPhysics(nullptr);
    log::info("ragdoll test: {} of {} checks passed", check.done - check.failed, check.done);
    return check.failed;
}

} // namespace sandbox
