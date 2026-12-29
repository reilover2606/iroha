#include "vehicle_test.hpp"

#include <iroha/iroha.hpp>

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace sandbox {

using namespace iroha;

namespace {

constexpr f32 kStep = 1.f / 60.f;
constexpr f32 kNan = std::numeric_limits<f32>::quiet_NaN();

/// Of size 1.
MeshData boxData() {
    MeshData m;
    m.name = "box";
    const glm::vec3 axes[3] = {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
    for (usize a = 0; a < 3; ++a) {
        for (const f32 sign : {1.f, -1.f}) {
            const glm::vec3 n = axes[a] * sign, t = axes[(a + 1) % 3] * sign, b = glm::cross(n, t);
            const u32 base = static_cast<u32>(m.vertices.size());
            for (int k = 0; k < 4; ++k) {
                const glm::vec2 st((k & 1) ? 1.f : -1.f, (k & 2) ? 1.f : -1.f);
                m.vertices.push_back({.position = 0.5f * (n + st.x * t + st.y * b), .normal = n, .tangent = glm::vec4(t, 1.f), .uv = st * 0.5f + 0.5f});
            }
            for (const u32 i : {0u, 1u, 3u, 0u, 3u, 2u}) m.indices.push_back(base + i);
        }
    }
    return m;
}

struct Checks {
    int done = 0, failed = 0;
    void operator()(bool ok, std::string_view what, f32 value = 0.f) {
        ++done;
        if (ok) return;
        ++failed;
        log::error("vehicle test: {} ({})", what, value);
    }
};

VehicleDesc carDesc() {
    VehicleDesc d;
    for (const f32 z : {-1.3f, 1.3f}) {
        for (const f32 x : {-0.8f, 0.8f}) {
            const bool front = z < 0.f;
            d.wheels.push_back({.position = {x, 0.35f, z}, .radius = 0.35f, .drive = front ? 0.f : 1.f, .steer = front ? 0.6f : 0.f, .handBrake = front ? 0.f : 1.f});
        }
    }
    return d;
}

BodyDesc carBody() {
    return {.type = BodyType::Dynamic,
            .shapes = {PhysicsShape::box({0.85f, 0.3f, 2.f}, {0.f, 0.65f, 0.f}), PhysicsShape::box({0.7f, 0.25f, 0.9f}, {0.f, 1.2f, 0.2f})},
            .mass = 1200.f, .massOffset = {0.f, -0.25f, 0.f}};
}

/// A car on a wide floor, which may slope upward ahead.
struct Course {
    std::unique_ptr<Physics> p;
    BodyHandle floor, body;
    VehicleHandle v;

    explicit Course(const VehicleDesc& desc = carDesc(), const BodyDesc& chassis = carBody(), StepSurface surface = StepSurface::Stone, f32 degrees = 0.f, i32 threads = 0) {
        auto made = Physics::create({.threads = threads});
        if (!made) {
            log::error("vehicle test: {}", made.error().message);
            return;
        }
        p = std::move(*made);
        const glm::quat tilt = glm::angleAxis(glm::radians(degrees), glm::vec3(1.f, 0.f, 0.f));
        floor = p->createBody({.shapes = {PhysicsShape::box({500.f, 0.5f, 500.f}, {0.f, -0.5f, 0.f})}, .rotation = tilt, .surface = surface}).value_or(BodyHandle{});
        BodyDesc b = chassis;
        b.rotation = tilt;
        body = p->createBody(b).value_or(BodyHandle{});
        const auto vehicle = p->createVehicle(body, desc);
        if (!vehicle) log::error("vehicle test: {}", vehicle.error().message);
        v = vehicle.value_or(VehicleHandle{});
    }
    void run(f32 seconds, const VehicleInput& in = {}) {
        p->setInput(v, in);
        for (int k = 0; k < static_cast<int>(std::lround(seconds / kStep)); ++k) p->step(kStep);
    }
    /// Reach a speed, and keep it for some time.
    void hold(f32 speed, f32 seconds, f32 steer) {
        for (int k = 0; k < static_cast<int>(std::lround(seconds / kStep)); ++k) run(kStep, {.throttle = std::clamp(0.5f * (speed - state().speed), 0.f, 1.f), .steer = steer});
    }
    void reach(f32 speed) {
        for (int k = 0; k < 1500 && state().speed < speed; ++k) run(kStep, {.throttle = 1.f});
    }
    [[nodiscard]] VehicleState state() const { return p->state(v); }
    [[nodiscard]] glm::vec3 at() const { return p->pose(body).position; }
    [[nodiscard]] glm::vec3 axis(const glm::vec3& a) const { return p->pose(body).rotation * a; }
    [[nodiscard]] f32 upright() const { return axis({0.f, 1.f, 0.f}).y; }
    /// Radians, to the right.
    [[nodiscard]] f32 heading() const {
        const glm::vec3 f = axis({0.f, 0.f, -1.f});
        return std::atan2(f.x, -f.z);
    }
};

void testStanding(Checks& check) {
    Course c;
    check(c.v.valid() && c.p->valid(c.v) && c.p->stats().vehicles == 1, "a car");
    if (!c.v.valid()) return;
    check(c.p->bodyOf(c.v) == c.body && c.p->vehicleOf(c.body) == c.v && !c.p->vehicleOf(c.floor).valid(), "the car of a body and back");
    check(c.p->wheelCount(c.v) == 4 && c.p->description(c.v) && c.p->description(c.v)->wheels.size() == 4, "its wheels");
    c.run(1.f);
    check(std::abs(c.at().y) < 0.01f, "it stands as it was modelled", c.at().y);
    check(c.state().wheelsOnGround == 4 && c.state().gear == 0 && std::abs(c.state().rpm - 900.f) < 60.f, "on four wheels, idling", c.state().rpm);
    f32 load = 0.f;
    bool still = true;
    for (u32 k = 0; k < 4; ++k) {
        const WheelState w = c.p->wheel(c.v, k);
        load += w.load;
        still = still && glm::distance(w.pose.position, carDesc().wheels[k].position) < 0.012f && std::abs(w.pose.rotation.w) > 0.9999f && w.ground == c.floor && w.surface == StepSurface::Stone;
    }
    check(still, "the wheels where the model has them");
    check(std::abs(load / (1200.f * 9.81f) - 1.f) < 0.05f, "they carry its weight", load);
    c.run(3.f);
    check(c.p->stats().active == 0, "then it sleeps");
    c.run(0.5f, {.throttle = 1.f});
    check(c.p->stats().active == 1 && c.state().speed > 0.3f, "and wakes when somebody drives", c.state().speed);

    // With its center of mass elsewhere, and larger.
    BodyDesc b = carBody();
    b.massOffset = {0.f, -0.25f, -0.5f};
    Course nose(carDesc(), b);
    nose.run(2.f);
    check(std::abs(nose.at().y) < 0.012f && nose.axis({0.f, 0.f, -1.f}).y > -0.01f, "heavy at the front it stands level all the same", nose.at().y);
    check(nose.p->wheel(nose.v, 0).load > 1.8f * nose.p->wheel(nose.v, 2).load, "with more on the front wheels", nose.p->wheel(nose.v, 0).load);
    c.run(3.f, {.brake = 1.f});
    c.p->setPose(c.body, {.position = {0.f, 1.f, 0.f}});
    c.p->setScale(c.body, glm::vec3(2.f));
    check(c.p->valid(c.v), "a vehicle keeps its handle when it grows");
    c.run(3.f);
    check(std::abs(c.at().y) < 0.03f && c.state().wheelsOnGround == 4 && std::abs(c.p->wheel(c.v, 0).pose.position.y - 0.7f) < 0.03f, "twice as large it stands on larger wheels", c.at().y);
}

void testDriving(Checks& check) {
    {
        Course c;
        c.run(0.5f);
        c.run(5.f, {.throttle = 1.f});
        const VehicleState s = c.state();
        check(s.speed > 12.f && s.speed < 25.f, "5 s of full throttle", s.speed);
        check(c.at().z < -25.f && std::abs(c.at().x) < 0.3f && std::abs(c.heading()) < 0.01f, "straight ahead", c.at().x);
        check(s.gear >= 2 && s.rpm > 1500.f && s.rpm < 6600.f && s.slide < 1.5f, "in a higher gear", static_cast<f32>(s.gear));
        const WheelState w = c.p->wheel(c.v, 0);
        check(std::abs(w.spin * 0.35f - s.speed) < 0.3f, "the wheels roll as fast as it goes", w.spin);
        const glm::quat a = c.p->wheel(c.v, 0, 0.f).pose.rotation, b = c.p->wheel(c.v, 0, 1.f).pose.rotation, half = c.p->wheel(c.v, 0, 0.5f).pose.rotation;
        const glm::quat step = b * glm::inverse(a);
        check(step.x < 0.f, "ahead", step.x);
        check(std::abs(std::abs(glm::dot(half, glm::slerp(a, b, 0.5f))) - 1.f) < 1e-3f, "smoothly between steps");
        const f32 fast = c.state().speed, from = c.at().z;
        int steps = 0;
        c.p->setInput(c.v, {.brake = 1.f});
        for (; steps < 600 && c.state().speed > 0.2f; ++steps) c.p->step(kStep);
        const f32 slowing = fast / (static_cast<f32>(steps) * kStep);
        check(slowing > 6.f && slowing < 9.5f, "it brakes with 6 to 9.5 m/s²", slowing);
        check(std::abs(c.heading()) < 0.02f && from - c.at().z > 5.f, "straight", c.heading());
        c.run(3.f, {.throttle = -1.f});
        check(c.state().speed < -3.f && c.state().gear == -1, "and drives back", c.state().speed);
        c.run(0.5f, {.throttle = 1.f});
        check(c.state().brake > 0.9f || c.state().speed > -1.f, "full ahead brakes first");
        c.run(2.f, {.brake = 1.f});
        check(std::abs(c.state().speed) < 0.05f, "stopped", c.state().speed);
    }
    {
        Course c;
        c.run(0.5f);
        c.run(2.f, {.throttle = 1.f, .gear = 0});
        check(std::abs(c.state().speed) < 0.1f && c.state().rpm > 3000.f, "in neutral only the engine turns", c.state().rpm);
        c.run(2.f, {.throttle = 1.f, .gear = 1});
        const f32 first = c.state().rpm;
        check(c.state().gear == 1 && c.state().speed > 3.f, "first gear", c.state().speed);
        c.run(0.1f, {.throttle = 1.f, .gear = 2});
        check(c.state().shifting, "a shift takes its time");
        c.run(0.9f, {.throttle = 1.f, .gear = 2});
        check(c.state().gear == 2 && c.state().rpm < first && !c.state().shifting, "second gear", c.state().rpm);
        c.run(4.f, {.brake = 1.f, .gear = 2});
        check(std::abs(c.state().speed) < 0.05f && c.state().gear == 2, "it stops with a gear in, and the engine does not push", c.state().speed);
        c.run(2.f, {.throttle = 1.f, .gear = -1});
        check(c.state().speed < -2.f, "reverse", c.state().speed);
    }
    {
        VehicleDesc d = carDesc();
        d.forward = {0.f, 0.f, 1.f};
        for (WheelDesc& w : d.wheels) {
            std::swap(w.drive, w.handBrake); // now steers at the back
            w.steer = -w.steer;
        }
        Course c(d);
        c.run(3.f, {.throttle = 1.f});
        check(c.at().z > 5.f && c.state().speed > 5.f, "forward may be +Z", c.at().z);
        c.run(1.f, {.throttle = 0.2f, .steer = 0.5f});
        check(c.at().x < -0.2f, "where right is -X", c.at().x);
    }
}

void testTurning(Checks& check) {
    for (const f32 speed : {8.f, 15.f, 25.f}) {
        for (const f32 side : {1.f, -1.f}) {
            Course c;
            c.run(0.3f);
            c.reach(speed);
            c.hold(speed, 1.5f, side);
            const f32 yaw = -c.p->angularVelocity(c.body).y * side, across = yaw * c.state().speed;
            check(across > 6.f && across < 11.f, "a corner as tight as the tires hold", across);
            c.hold(speed, 3.f, side);
            check(-c.p->angularVelocity(c.body).y * side > 0.f && c.upright() > 0.98f && c.state().speed > 0.6f * speed, "without spinning or falling over", c.state().speed);
            const glm::vec3 v = c.p->velocity(c.body);
            check(std::abs(glm::dot(v, c.axis({1.f, 0.f, 0.f}))) < 0.25f * glm::length(v), "looking where it goes", glm::dot(v, c.axis({1.f, 0.f, 0.f})));
        }
    }
    {
        // Slowly, the wheels turn about one point.
        Course c;
        c.run(0.3f);
        c.hold(2.f, 3.f, 1.f);
        const f32 left = c.p->wheel(c.v, 0).steer, right = c.p->wheel(c.v, 1).steer;
        check(right > left && left > 0.3f, "the inner wheel turns further", right - left);
        check(std::abs(1.f / std::tan(left) - 1.f / std::tan(right) - 1.6f / 2.6f) < 0.02f, "about one point", 1.f / std::tan(left) - 1.f / std::tan(right));
        const f32 radius = c.state().speed / -c.p->angularVelocity(c.body).y;
        check(std::abs(radius - 2.6f / std::tan(0.6f)) < 1.f, "in a circle as the angle gives it", radius);
        check(c.p->wheel(c.v, 2).steer == 0.f, "the rear wheels do not steer");
    }
    {
        Course c;
        c.run(0.3f);
        c.reach(12.f);
        const f32 before = c.heading();
        c.run(1.f, {.steer = 1.f, .handBrake = 1.f});
        check(std::abs(c.p->wheel(c.v, 2).spin) < 1.f && c.state().slide > 3.f, "the hand brake locks the rear", c.p->wheel(c.v, 2).spin);
        check(std::abs(std::remainder(c.heading() - before, 6.2831853f)) > 1.f, "and turns it round", c.heading());
    }
    {
        VehicleDesc d = carDesc();
        d.antiSpin = d.antiSkid = d.antiLock = d.steerAssist = false;
        d.torque = 600.f;
        d.brake = 20.f;
        Course raw(d);
        raw.run(0.3f);
        raw.run(1.f, {.throttle = 1.f});
        check(raw.state().slide > 3.f, "without help its wheels spin", raw.state().slide);
        Course helped;
        helped.run(0.3f);
        helped.run(1.f, {.throttle = 1.f});
        check(helped.state().slide < 1.f && helped.state().speed > 0.75f * raw.state().speed, "with help they do not", helped.state().slide);
        raw.run(1.f, {.throttle = 1.f});
        raw.run(0.4f, {.brake = 1.f});
        check(std::abs(raw.p->wheel(raw.v, 0).spin * 0.35f) < 0.5f * raw.state().speed, "and lock when it brakes", raw.p->wheel(raw.v, 0).spin);
    }
    {
        f32 roll[2]{};
        for (int k = 0; k < 2; ++k) {
            VehicleDesc d = carDesc();
            d.antiRoll = k ? 1.f : 0.f;
            Course c(d);
            c.run(0.3f);
            c.reach(12.f);
            c.hold(12.f, 1.5f, 0.5f);
            roll[k] = std::asin(c.axis({1.f, 0.f, 0.f}).y); // leans to the left, outward
        }
        check(roll[0] > 0.02f && roll[1] < 0.6f * roll[0] && roll[1] > 0.f, "anti-roll bars keep it level", roll[1]);
    }
}

void testGround(Checks& check) {
    for (const f32 degrees : {10.f, 20.f}) {
        Course c(carDesc(), carBody(), StepSurface::Stone, degrees);
        c.run(6.f);
        check(glm::length(c.at()) < 0.12f && std::abs(c.state().speed) < 0.02f, "parked on a slope", glm::length(c.at()));
        c.run(4.f, {.throttle = 1.f});
        check(c.at().y > 1.5f && c.state().speed > 2.f, "it climbs", c.at().y);
        c.run(4.f, {.gear = 0});
        check(c.state().speed < 3.f, "and in neutral it comes back", c.state().speed);
    }
    f32 stops[3]{};
    int k = 0;
    for (const StepSurface s : {StepSurface::Stone, StepSurface::Gravel, StepSurface::Snow}) {
        Course c(carDesc(), carBody(), s);
        c.run(0.3f);
        c.p->setVelocity(c.body, {0.f, 0.f, -15.f});
        c.run(0.2f);
        const f32 from = c.at().z;
        c.run(12.f, {.brake = 1.f});
        stops[k++] = from - c.at().z;
        check(c.p->wheel(c.v, 0).surface == s, "the wheels tell what is under them");
        check(std::abs(c.state().speed) < 0.1f && c.upright() > 0.99f, "stopped", c.state().speed);
    }
    {
        // Soft ground: it sinks in, stands lower, and is slower; back on the road, all is as before.
        VehicleDesc soft = carDesc();
        soft.surfaceSink = VehicleDesc::softGround();
        const f32 deep = soft.surfaceSink[static_cast<usize>(StepSurface::Snow)];
        Course hard(carDesc(), carBody(), StepSurface::Snow), c(soft, carBody(), StepSurface::Snow), road(soft);
        for (Course* w : {&hard, &c, &road}) w->run(2.f);
        check(std::abs(c.p->wheel(c.v, 0).sink - deep) < 0.2f * deep, "a wheel sinks into snow", c.p->wheel(c.v, 0).sink);
        check(std::abs(c.at().y + deep) < 0.02f && c.state().wheelsOnGround == 4, "and the car with it", c.at().y);
        check(hard.p->wheel(hard.v, 0).sink == 0.f && road.p->wheel(road.v, 0).sink == 0.f && std::abs(road.at().y) < 0.01f, "not into what is hard", road.at().y);
        for (Course* w : {&hard, &c}) w->run(6.f, {.throttle = 1.f});
        check(c.state().speed > 2.f && c.state().speed < 0.9f * hard.state().speed, "deep snow is hard to drive in", c.state().speed);
        check(c.p->vehicles().size() == 1 && c.p->vehicles()[0] == c.v, "the list of vehicles");
        c.p->destroyVehicle(c.v);
        check(c.p->vehicles().empty(), "is empty without one");
        VehicleDesc bad = carDesc();
        bad.surfaceSink[0] = -1.f;
        check(!road.p->createVehicle(road.body, bad).has_value(), "no wheel sinks upward");
    }
    check(stops[0] < 20.f && stops[1] > 1.15f * stops[0] && stops[2] > 2.f * stops[0], "it brakes longer on gravel, longest on snow", stops[2]);
    {
        // Over a jump: the wheels hang, it lands on them.
        Course c;
        const glm::quat up = glm::angleAxis(glm::radians(10.f), glm::vec3(1.f, 0.f, 0.f));
        (void)c.p->createBody({.shapes = {PhysicsShape::box({3.f, 0.1f, 4.f})}, .position = {0.f, 0.6f, -80.f}, .rotation = up, .surface = StepSurface::Wood});
        c.run(0.3f);
        c.reach(16.f);
        f32 air = 0.f, hang = 0.f, highest = 0.f;
        bool wood = false;
        for (int n = 0; n < 240; ++n) {
            c.run(kStep, {.throttle = 0.3f});
            air += c.state().wheelsOnGround == 0 ? kStep : 0.f;
            highest = std::max(highest, c.at().y);
            wood = wood || c.p->wheel(c.v, 0).surface == StepSurface::Wood;
            if (c.state().wheelsOnGround == 0) hang = std::max(hang, 0.35f - c.p->wheel(c.v, 0).pose.position.y);
        }
        check(wood && air > 0.3f && highest > 1.f, "a jump", air);
        check(hang > 0.05f && hang < 0.125f, "its wheels hang down as far as they may", hang);
        check(c.state().wheelsOnGround == 4 && c.upright() > 0.99f && std::abs(c.at().y) < 0.08f, "it lands on its wheels", c.upright());
    }
    {
        // Things in the way, sensors, someone on foot.
        Course c;
        const BodyHandle sensor = c.p->createBody({.shapes = {PhysicsShape::box({3.f, 0.3f, 1.f})}, .position = {0.f, 0.3f, -10.f}, .sensor = true}).value_or(BodyHandle{});
        const BodyHandle crate = c.p->createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(glm::vec3(0.4f))}, .position = {0.f, 0.4f, -25.f}, .mass = 40.f}).value_or(BodyHandle{});
        const CharacterHandle someone = c.p->createCharacter({.position = {0.f, 0.f, -45.f}}).value_or(CharacterHandle{});
        c.run(0.3f);
        f32 highest = 0.f;
        bool seen = false, hit = false;
        for (int n = 0; n < 480; ++n) {
            c.run(kStep, {.throttle = 0.6f});
            if (c.at().z > -20.f) highest = std::max(highest, c.at().y);
            seen = seen || c.p->touching(sensor, c.body);
            hit = hit || c.p->touching(crate, c.body);
        }
        check(seen && highest < 0.03f, "a sensor sees the car, and the wheels do not see it", highest);
        check(hit && c.p->pose(crate).position.z < -30.f, "it pushes a crate", c.p->pose(crate).position.z);
        check(c.p->state(someone).position.z < -46.f && c.state().speed > 5.f, "and someone on foot, without stopping", c.p->state(someone).position.z);
    }
    {
        // A trailer: a vehicle without an engine on a joint.
        Course c;
        VehicleDesc t;
        for (const f32 x : {-0.8f, 0.8f}) t.wheels.push_back({.position = {x, 0.35f, 0.f}});
        t.hold = false;
        const BodyHandle box = c.p->createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({0.8f, 0.4f, 1.2f}, {0.f, 0.9f, 0.f})}, .position = {0.f, 0.f, 4.f}, .mass = 400.f}).value_or(BodyHandle{});
        const auto trailer = c.p->createVehicle(box, t);
        const auto joint = c.p->createJoint({.type = JointType::Point, .a = c.body, .b = box, .anchor = {0.f, 0.6f, 2.3f}});
        check(trailer.has_value() && joint.has_value(), "a trailer");
        c.run(5.f, {.throttle = 1.f});
        c.hold(8.f, 2.f, 0.6f);
        const glm::vec3 behind = c.p->pose(box).position - c.at();
        check(c.p->valid(*joint) && glm::length(behind) > 2.5f && glm::length(behind) < 4.5f && c.p->pose(box).rotation.w * 0.f == 0.f, "it follows", glm::length(behind));
        check((c.p->pose(box).rotation * glm::vec3(0.f, 1.f, 0.f)).y > 0.97f && c.state().speed > 5.f, "upright, round a corner", c.state().speed);
    }
}

void testBroken(Checks& check) {
    Course c;
    check(c.p->condition(c.v).wheels.size() == 4 && c.p->condition(c.v).engine == 1.f && c.p->condition({}).wheels.empty(), "a new car is whole");
    c.run(5.f, {.throttle = 1.f});
    const f32 whole = c.state().speed;
    const auto drive = [&](const VehicleCondition& broken, f32 seconds, const VehicleInput& in) {
        Course b;
        b.p->setCondition(b.v, broken);
        b.run(seconds, in);
        return b;
    };
    {
        const Course weak = drive({.engine = 0.4f}, 5.f, {.throttle = 1.f});
        check(weak.state().speed < 0.75f * whole && weak.state().speed > 3.f, "a weak engine", weak.state().speed);
        const Course dead = drive({.engine = 0.f}, 3.f, {.throttle = 1.f});
        check(std::abs(dead.state().speed) < 0.1f, "a dead one", dead.state().speed);
        const Course bent = drive({.wheels = {{.bent = 0.1f}}}, 4.f, {.throttle = 0.6f});
        check(bent.at().x > 1.f && bent.heading() > 0.1f, "a bent wheel pulls to its side", bent.at().x);
        check(bent.p->wheel(bent.v, 0).pose.rotation != bent.p->wheel(bent.v, 1).pose.rotation, "and is seen to be bent");
        const Course other = drive({.wheels = {{}, {}, {.bent = 0.1f}}}, 4.f, {.throttle = 0.6f});
        check(other.heading() < -0.05f, "a rear wheel turns the car the other way", other.heading());
    }
    {
        Course flat;
        flat.run(1.f);
        flat.p->setCondition(flat.v, {.wheels = {{.air = 0.f}, {}, {.air = 0.f}}});
        flat.run(1.5f);
        check(flat.axis({1.f, 0.f, 0.f}).y > 0.015f && flat.state().wheelsOnGround == 4, "it leans to its flat tires", flat.axis({1.f, 0.f, 0.f}).y);
        flat.run(5.f, {.throttle = 1.f});
        check(flat.state().speed < 0.95f * whole && flat.state().speed > 3.f, "and is slower on them", flat.state().speed);
        flat.p->setCondition(flat.v, {});
        flat.run(6.f, {.brake = 1.f});
        check(std::abs(flat.axis({1.f, 0.f, 0.f}).y) < 0.004f, "mended it stands straight", flat.axis({1.f, 0.f, 0.f}).y);
    }
    {
        Course lost;
        lost.run(1.f);
        lost.p->setCondition(lost.v, {.engine = kNan, .wheels = {{.air = kNan, .bent = kNan, .lost = true}, {}, {}, {}, {}, {}}});
        check(lost.p->condition(lost.v).wheels.size() == 4 && lost.p->condition(lost.v).engine == 1.f && lost.p->condition(lost.v).wheels[0].bent == 0.f, "nonsense put right");
        lost.run(2.f);
        const glm::vec3 corner = lost.at() + lost.axis({-0.85f, 0.35f, -2.f});
        check(corner.y < 0.14f && corner.y > -0.03f && lost.upright() > 0.95f, "without a wheel that corner sinks", corner.y);
        lost.run(4.f, {.throttle = 1.f});
        check(lost.at().z < -2.f && lost.upright() > 0.9f && std::isfinite(lost.at().x), "it still drags itself along", lost.at().z);
        lost.v = lost.p->createVehicle(lost.body, carDesc()).value_or(VehicleHandle{});
        check(!lost.p->condition(lost.v).wheels[0].lost, "a new description, a new car");
    }

    // Blows.
    Course hit;
    const BodyHandle wall = hit.p->createBody({.shapes = {PhysicsShape::box({5.f, 1.f, 0.5f})}, .position = {0.f, 1.f, -20.f}}).value_or(BodyHandle{});
    hit.p->watchBlows(hit.body, true);
    hit.p->setVelocity(hit.body, {0.f, 0.f, -15.f});
    f32 speed = 0.f, mass = 0.f, into = 0.f;
    int count = 0;
    for (int k = 0; k < 120; ++k) {
        hit.p->step(kStep);
        for (const Blow& b : hit.p->blows()) {
            ++count;
            if (b.body != hit.body || b.other != wall || b.speed <= speed) continue;
            speed = b.speed;
            mass = b.mass;
            into = b.normal.z;
        }
    }
    check(speed > 12.f && speed < 16.f && into > 0.95f && mass > 800.f && mass < 1250.f, "a blow by a wall", speed);
    check(count < 80 && hit.p->blows().empty(), "not once it stands there", static_cast<f32>(count));
    hit.p->watchBlows(hit.body, false);
    hit.p->setVelocity(hit.body, {0.f, 0.f, 12.f});
    hit.p->setVelocity(hit.body, {0.f, 0.f, -12.f});
    hit.run(0.5f);
    check(hit.p->blows().empty(), "nobody watches");
}

void testLeaning(Checks& check) {
    VehicleDesc d;
    d.leans = true;
    d.torque = 70.f;
    d.maxRpm = 9000.f;
    d.drag = 0.3f;
    d.wheels = {{.position = {0.f, 0.31f, -0.75f}, .radius = 0.31f, .width = 0.1f, .steer = 0.52f, .springFrequency = 2.f, .suspension = {0.f, -1.f, -0.45f}, .mass = 8.f},
                {.position = {0.f, 0.31f, 0.7f}, .radius = 0.31f, .width = 0.12f, .drive = 1.f, .handBrake = 1.f, .springFrequency = 2.f, .mass = 10.f}};
    const BodyDesc b{.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({0.2f, 0.3f, 0.55f}, {0.f, 0.75f, 0.f})}, .mass = 240.f, .massOffset = {0.f, -0.2f, 0.f}};
    for (const f32 speed : {4.f, 9.f, 16.f, 25.f}) {
        Course c(d, b);
        c.run(1.f);
        check(c.upright() > 0.999f && c.state().wheelsOnGround == 2, "a motorcycle stands", c.upright());
        c.reach(speed);
        check(c.upright() > 0.999f && std::abs(c.heading()) < 0.03f, "drives straight", c.heading());
        for (const f32 side : {1.f, -1.f}) {
            c.hold(speed, 3.5f, side);
            const f32 lean = -std::asin(c.axis({1.f, 0.f, 0.f}).y) * side, yaw = -c.p->angularVelocity(c.body).y * side;
            check(lean > 0.25f && lean < 0.85f && yaw > 0.f, "leans into the corner", lean);
            // As far as the corner asks for.
            const f32 needed = std::atan(yaw * c.state().speed / 9.81f);
            check(std::abs(lean - needed) < 0.25f, "about as far as it must", lean - needed);
        }
        const f32 before = c.heading();
        c.run(5.f, {.brake = 1.f});
        check(std::abs(c.state().speed) < 0.2f && c.upright() > 0.99f, "and stops upright out of it", c.state().speed);
        check(std::abs(std::remainder(c.heading() - before, 6.2831853f)) < 1.5f, "without spinning", c.heading() - before);
    }
}

void testLife(Checks& check) {
    Course c;
    Physics& p = *c.p;
    const auto refused = [&](BodyHandle b, const VehicleDesc& d, std::string_view what) {
        const auto v = p.createVehicle(b, d);
        check(!v && v.error().code == ErrorCode::InvalidArgument, what);
    };
    const VehicleDesc good = carDesc();
    refused({}, good, "no body");
    refused(c.floor, good, "a static body");
    const VehicleHandle old = c.v;
    c.v = p.createVehicle(c.body, good).value_or(VehicleHandle{});
    check(p.valid(c.v) && !p.valid(old) && p.stats().vehicles == 1, "another vehicle of the same body");
    const BodyHandle other = p.createBody([] {
        BodyDesc d = carBody();
        d.position = {10.f, 0.f, 0.f};
        return d;
    }()).value_or(BodyHandle{});
    refused(other, {}, "no wheels");
    const auto wrong = [&](auto&& change, std::string_view what) {
        VehicleDesc d = good;
        change(d);
        refused(other, d, what);
    };
    wrong([](VehicleDesc& d) { d.wheels[0].radius = 0.f; }, "a wheel without a radius");
    wrong([](VehicleDesc& d) { d.wheels[1].position.x = kNan; }, "a wheel nowhere");
    wrong([](VehicleDesc& d) { d.wheels[2].suspension = {0.f, 1.f, 0.f}; }, "a wheel that springs upward");
    wrong([](VehicleDesc& d) { d.wheels[2].springFrequency = 0.f; }, "no spring");
    wrong([](VehicleDesc& d) { d.gears.clear(); }, "no gears");
    wrong([](VehicleDesc& d) { d.gears[1] = -1.f; }, "a gear below 0");
    wrong([](VehicleDesc& d) { d.forward = {0.f, 1.f, 0.f}; }, "forward is up");
    wrong([](VehicleDesc& d) { d.maxRpm = 100.f; }, "an engine that stops below idling");
    wrong([](VehicleDesc& d) { d.torque = kNan; }, "no number for the torque");
    check(p.stats().vehicles == 1, "none of them was made");

    c.run(1.f, {.throttle = 1.f});
    p.setInput(c.v, {.throttle = kNan, .steer = kNan, .brake = kNan, .handBrake = kNan});
    p.step(kStep);
    check(std::isfinite(c.at().x) && std::isfinite(c.state().speed), "a driver of nonsense does no harm", c.at().x);

    // Carried for a while, then on its own again.
    p.setType(c.body, BodyType::Kinematic);
    p.moveTo(c.body, {.position = {0.f, 2.f, 0.f}});
    c.run(1.f, {.throttle = 1.f});
    check(p.valid(c.v) && std::abs(c.at().y - 2.f) < 0.01f && c.state().wheelsOnGround == 0, "carried", c.at().y);
    p.setType(c.body, BodyType::Dynamic);
    c.run(2.f);
    check(c.state().wheelsOnGround == 4 && std::abs(c.at().y) < 0.03f, "and put down", c.at().y);
    c.run(1.f, {.throttle = 1.f});
    check(c.state().speed > 2.f, "it drives as before", c.state().speed);

    p.destroyVehicle(c.v);
    check(!p.valid(c.v) && p.valid(c.body) && !p.vehicleOf(c.body).valid() && p.stats().vehicles == 0, "without wheels");
    check(p.wheelCount(c.v) == 0 && p.state(c.v).rpm == 0.f && !p.description(c.v) && !p.bodyOf(c.v).valid(), "a dead handle");
    p.setInput(c.v, {.throttle = 1.f});
    p.destroyVehicle(c.v);
    for (int k = 0; k < 120; ++k) p.step(kStep);
    check(c.at().y < -0.2f, "it lies on its belly", c.at().y);
    const auto again = p.createVehicle(other, good);
    check(again.has_value() && !p.valid(c.v), "another in its place");
    p.destroyBody(other);
    check(again && !p.valid(*again) && p.stats().vehicles == 0, "gone with its body");
    p.step(kStep);

    // The same drive twice, whatever the threads.
    glm::vec3 ends[2];
    for (int k = 0; k < 2; ++k) {
        Course r(carDesc(), carBody(), StepSurface::Stone, 0.f, k ? 3 : 0);
        for (int n = 0; n < 8; ++n) (void)r.p->createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(glm::vec3(0.3f))}, .position = {0.f, 0.3f + 0.6f * static_cast<f32>(n), -20.f}});
        r.run(3.f, {.throttle = 1.f});
        r.run(3.f, {.throttle = 0.5f, .steer = 0.4f});
        ends[k] = r.at();
    }
    check(ends[0] == ends[1], "the same drive twice, whatever the threads", glm::distance(ends[0], ends[1]));

    // Speed, for the log only.
    auto many = Physics::create();
    if (!many) return;
    (void)(*many)->createBody({.shapes = {PhysicsShape::box({200.f, 0.5f, 200.f}, {0.f, -0.5f, 0.f})}});
    for (int k = 0; k < 100; ++k) {
        BodyDesc b = carBody();
        b.position = {5.f * static_cast<f32>(k % 10), 0.f, 8.f * static_cast<f32>(k / 10)};
        const auto body = (*many)->createBody(b);
        const auto v = body ? (*many)->createVehicle(*body, good) : Expected<VehicleHandle>(Unexpected(body.error()));
        if (v) (*many)->setInput(*v, {.throttle = 0.5f, .steer = 0.1f});
    }
    f32 sum = 0.f;
    for (int k = 0; k < 120; ++k) {
        (*many)->step(kStep);
        sum += (*many)->stats().stepMs;
    }
    log::info("vehicle test: 100 cars take {:.2f} ms a step", sum / 120.f);
}

} // namespace

int testVehicleEffects(Renderer& renderer, GpuScene& gpu, MeshHandle box) {
    Checks check;
    auto made = GroundEffects::create(renderer, {.maxTrackPoints = 400, .maxPuffs = 500});
    check(made.has_value() && !GroundEffects::create(renderer, {.maxTrackPoints = 1}).has_value(), "ground effects");
    auto physics = Physics::create({.threads = 0});
    if (!made || !physics) return check.failed + 1;
    GroundEffects& fx = **made;
    Physics& p = **physics;
    Scene scene(gpu);
    scene.setPhysics(&p);
    const auto ground = [&](StepSurface surface, f32 z) {
        const Entity e = scene.createEntity("ground", kNullEntity, Transform{.position = {0.f, -0.5f, z}});
        scene.setRigidBody(e, {.shapes = {PhysicsShape::box({50.f, 0.5f, 20.f})}, .surface = surface});
    };
    ground(StepSurface::Stone, 0.f);
    ground(StepSurface::Dirt, -40.f);
    const Entity car = scene.createEntity("car", kNullEntity, Transform{.position = {0.f, 0.f, 10.f}});
    const MaterialHandle glass = gpu.createMaterial({.name = "glass"}).value_or(MaterialHandle{});
    const auto lamp = [&](f32 x, f32 z) {
        const Entity e = scene.createEntity("lamp", car, Transform{.position = {x, 0.7f, z}, .scale = {0.3f, 0.1f, 0.05f}});
        scene.setMesh(e, box, glass);
        return e;
    };
    const Entity head = lamp(0.f, -2.1f), tail = lamp(0.f, 2.1f), left = lamp(-0.6f, 2.1f), back = lamp(0.6f, 2.1f);
    scene.setRigidBody(car, carBody());
    VehicleDesc desc = carDesc();
    desc.antiLock = false;
    scene.setVehicle(car, desc);
    scene.setVehicleLights(car, {{.kind = VehicleLampKind::Head, .entity = head}, {.kind = VehicleLampKind::Tail, .entity = tail},
                                 {.kind = VehicleLampKind::Left, .entity = left}, {.kind = VehicleLampKind::Reverse, .entity = back, .intensity = 0.f}});
    const auto run = [&](f32 seconds, const VehicleInput& in) {
        *scene.vehicleInput(car) = in;
        for (int k = 0; k < static_cast<int>(std::lround(seconds / kStep)); ++k) {
            scene.stepPhysics(kStep);
            scene.applyPhysics(1.f);
            fx.from(p, 1.f, kStep);
        }
        scene.update();
    };
    const auto look = [&](Entity e) { return scene.registry().get<MeshRenderer>(e).material; };
    const auto strength = [&](Entity e) { return gpu.material(look(e))->emissiveStrength * gpu.material(look(e))->emissiveFactor.x; };
    const auto beams = [&](Entity e) {
        f32 sum = 0.f;
        for (const Entity c : scene.children(e)) {
            if (const Light* l = scene.registry().try_get<Light>(c)) sum += l->intensity;
        }
        return sum;
    };
    run(0.5f, {});
    check(look(head) == glass && look(tail) == glass && beams(head) == 0.f, "dark lamps");
    check(fx.stats().trackPoints == 0 && fx.stats().puffs == 0, "a parked car leaves nothing on stone");
    scene.vehicleLights(car)->on = true;
    run(1.6f, {.throttle = 1.f});
    const f32 dim = strength(tail), low = beams(head);
    check(low > 1000.f && look(head) != glass && dim > 0.f, "lights on", low);
    check(beams(back) == 0.f && look(back) == glass, "not the reverse lamp");
    scene.vehicleLights(car)->highBeam = true;
    run(0.02f, {.brake = 1.f});
    check(strength(tail) > 4.f * dim && beams(head) > 1.5f * low, "brake lights, and the high beam", strength(tail));
    for (const Entity c : scene.children(head)) {
        const glm::vec3 way = -glm::normalize(glm::vec3(scene.worldMatrix(c)[2]));
        check(way.z < -0.99f && way.y < 0.f, "it shines ahead and a little down", way.y);
    }
    scene.vehicleLights(car)->indicator = VehicleIndicator::Left;
    int changes = 0;
    bool was = false;
    for (int k = 0; k < 84; ++k) { // 1.4 s
        run(kStep, {.brake = 1.f});
        const bool lit = look(left) != glass;
        changes += lit != was ? 1 : 0;
        was = lit;
    }
    check(changes >= 3 && changes <= 5, "an indicator blinks", static_cast<f32>(changes));
    check(fx.stats().trackPoints >= 6 && fx.stats().puffs > 0, "locked wheels leave marks and smoke", static_cast<f32>(fx.stats().trackPoints));
    scene.vehicleLights(car)->lamps[0].broken = true;
    run(1.f, {.throttle = -1.f});
    check(look(head) == glass && beams(head) == 0.f && look(back) != glass, "a broken lamp stays dark, and backward the reverse lamp is lit");
    const u32 before = fx.stats().trackPoints;
    run(1.f, {.throttle = 1.f});
    fx.clear();
    check(before > 0 && fx.stats().trackPoints == 0, "swept");
    run(7.f, {.throttle = 1.f});
    check(p.wheel(scene.vehicle(car), 0).surface == StepSurface::Dirt, "it is on the dirt by now", scene.transform(car).position.z);
    check(fx.stats().trackPoints > 40 && fx.stats().puffs > 0, "and leaves tracks and dust", static_cast<f32>(fx.stats().trackPoints));

    // By hand, past the end of the ring.
    fx.clear();
    for (int k = 0; k < 1500; ++k) fx.track(7, {.position = {0.5f * static_cast<f32>(k), 0.f, 100.f}, .across = {0.f, 0.f, 0.1f}, .look = {.darken = 0.5f}});
    fx.track(7, {.position = glm::vec3(kNan)});
    fx.track(7, {.position = {0.f, 0.f, 0.f}, .normal = {1.f, 0.f, 0.f}, .across = {1.f, 0.f, 0.f}});
    check(fx.stats().trackPoints == 400, "the oldest points make room", static_cast<f32>(fx.stats().trackPoints));
    for (int k = 0; k < 40; ++k) fx.puff({.kind = static_cast<PuffKind>(k % 6), .count = 30.f});
    fx.puff({.position = glm::vec3(kNan)});
    check(fx.stats().puffs > 400 && fx.stats().puffs <= 500, "and the oldest puffs", static_cast<f32>(fx.stats().puffs));

    const usize materials = gpu.materials().size();
    scene.removeVehicleLights(car);
    check(look(head) == glass && look(tail) == glass && scene.children(head).empty() && !scene.vehicleLights(car) && gpu.materials().size() == materials - 8,
          "the lamps as they were", static_cast<f32>(materials - gpu.materials().size()));
    scene.setPhysics(nullptr);
    gpu.destroyMaterial(glass);
    log::info("vehicle effects: {} of {} checks passed", check.done - check.failed, check.done);
    return check.failed;
}

int testVehicleDamage(Renderer& renderer, GpuScene& gpu) {
    Checks check;
    auto physics = Physics::create({.threads = 0});
    auto effects = GroundEffects::create(renderer, {.maxTrackPoints = 100, .maxPuffs = 4000});
    const MeshData plain = boxData();
    const auto shape = gpu.createMesh(plain.vertices, plain.indices, "box");
    if (!physics || !effects || !shape) return 1;
    const auto mesh = std::make_shared<const MeshData>(plain);
    const usize meshes = gpu.stats().meshes;
    Physics& p = **physics;
    {
        Scene scene(gpu);
        scene.setPhysics(&p);
        const auto solid = [&](const glm::vec3& at, const glm::vec3& half) {
            const Entity e = scene.createEntity("solid", kNullEntity, Transform{.position = at});
            scene.setRigidBody(e, {.shapes = {PhysicsShape::box(half)}});
            return e;
        };
        solid({0.f, -0.5f, 0.f}, {100.f, 0.5f, 100.f});
        const Entity wall = solid({0.f, 1.f, -10.f}, {6.f, 1.f, 0.5f});
        const Entity car = scene.createEntity("car", kNullEntity, Transform{});
        const auto part = [&](std::string_view name, const glm::vec3& at, const glm::vec3& size, bool bends = true) {
            const Entity e = scene.createEntity(name, car, Transform{.position = at, .scale = size});
            scene.setMesh(e, *shape);
            if (bends) scene.setDentable(e, mesh);
            return e;
        };
        const Entity body = part("body", {0.f, 0.65f, 0.f}, {1.7f, 0.6f, 3.9f}), bumper = part("bumper", {0.f, 0.5f, -2.f}, {1.7f, 0.2f, 0.1f}),
                     hood = part("hood", {0.f, 0.97f, -1.4f}, {1.5f, 0.04f, 1.f}), trunk = part("trunk", {0.f, 0.97f, 1.5f}, {1.5f, 0.04f, 0.8f}),
                     pane = part("pane", {0.f, 1.2f, -0.7f}, {1.4f, 0.4f, 0.04f}, false), back = part("back", {0.f, 1.2f, 1.1f}, {1.4f, 0.4f, 0.04f}, false),
                     lamp = part("lamp", {-0.6f, 0.75f, -1.97f}, {0.3f, 0.1f, 0.04f}, false);
        VehicleDesc desc = carDesc();
        std::vector<Entity> wheels;
        for (const WheelDesc& w : desc.wheels) wheels.push_back(part("wheel", w.position, {w.width, 2.f * w.radius, 2.f * w.radius}, false));
        scene.setRigidBody(car, carBody());
        scene.setVehicle(car, desc, wheels);
        scene.setVehicleLights(car, {{.kind = VehicleLampKind::Head, .entity = lamp}});
        DamageDesc how{.parts = {{.entity = bumper}, {.entity = hood, .toughness = 2.5f, .hinge = {0.f, 0.97f, -0.9f}, .axis = {1.f, 0.f, 0.f}},
                                 {.entity = trunk}, {.entity = pane, .kind = DamagePartKind::Glass}, {.entity = back, .kind = DamagePartKind::Glass}}};
        scene.setDamage(car, how);
        std::array<int, 10> seen{};
        const auto run = [&](f32 seconds, const VehicleInput& in = {}) {
            *scene.vehicleInput(car) = in;
            for (int k = 0; k < static_cast<int>(std::lround(seconds / kStep)); ++k) {
                scene.stepPhysics(kStep);
                scene.applyPhysics(1.f);
                for (const DamageEvent& e : scene.stepDamageEvents()) ++seen[static_cast<usize>(e.kind)];
                if (k % 2 == 0) {
                    scene.update();
                    scene.showDamage(**effects, 2.f * kStep);
                }
            }
        };
        const auto count = [&](DamageEvent::Kind k) { return seen[static_cast<usize>(k)]; };
        const auto drawn = [&](Entity e) { return scene.registry().get<MeshRenderer>(e); };
        using Kind = DamageEvent::Kind;
        run(1.f);
        check(scene.damage(car) && scene.damage(car)->taken == 0.f && scene.damageEvents().empty() && drawn(body).mesh == *shape, "a parked car stays whole");

        // Into the wall at 50 km/h.
        const auto crash = [&](f32 speed) {
            p.setVelocity(scene.body(car), {0.f, 0.f, -speed});
            run(1.2f);
        };
        crash(14.f);
        const Damage& d = *scene.damage(car);
        check(d.taken > 0.2f && count(Kind::Blow) >= 1, "a crash", d.taken);
        check(drawn(body).mesh != *shape && drawn(trunk).mesh == *shape && scene.registry().get<Dentable>(body).dented, "it dents the front, not the trunk lid");
        const DentMesh& bent = *scene.registry().get<Dentable>(body).dented;
        f32 front = 0.f, rear = 0.f, wrong = 0.f, most = 0.f;
        bool sound = true;
        for (usize k = 0; k < bent.vertices.size(); ++k) {
            const glm::vec3 moved = (bent.vertices[k].position - bent.rest[k].position) * glm::vec3(1.7f, 0.6f, 3.9f);
            (bent.rest[k].position.z < -0.49f ? front : bent.rest[k].position.z > 0.f ? rear : wrong) = std::max(bent.rest[k].position.z < -0.49f ? front : bent.rest[k].position.z > 0.f ? rear : wrong, moved.z);
            most = std::max(most, glm::length(moved));
            sound = sound && std::isfinite(moved.x) && std::abs(glm::length(bent.vertices[k].normal) - 1.f) < 1e-3f;
        }
        check(front > 0.15f && rear == 0.f && most < 0.3501f && sound, "pushed in at the front only, and no more than allowed", front);
        check(bent.vertices.size() > 1000 && bent.vertices.size() < 60000, "finely enough", static_cast<f32>(bent.vertices.size()));
        std::map<std::array<i32, 3>, glm::vec3> places;
        bool closed = true;
        for (usize k = 0; k < bent.vertices.size(); ++k) {
            const glm::vec3& at = bent.rest[k].position;
            const auto [it, fresh] = places.try_emplace({static_cast<i32>(std::lround(at.x * 1e4f)), static_cast<i32>(std::lround(at.y * 1e4f)), static_cast<i32>(std::lround(at.z * 1e4f))}, bent.vertices[k].position);
            closed = closed && (fresh || glm::distance(it->second, bent.vertices[k].position) < 1e-3f);
        }
        check(closed, "without tearing at the edges");
        check(d.parts[0].lost && scene.parent(bumper) == kNullEntity && scene.body(bumper).valid() && count(Kind::PartLost) >= 1, "the bumper is off");
        check(p.pose(scene.body(bumper)).position.y < 0.6f && p.pose(scene.body(bumper)).position.y > -0.1f, "and lies on the ground", p.pose(scene.body(bumper)).position.y);
        check(d.parts[1].loose && !d.parts[1].lost && count(Kind::PartLoose) >= 1, "the hood is loose", d.parts[1].taken);
        check(!d.parts[2].loose && !d.parts[4].lost && drawn(back).visible, "the rear is as it was");
        check(scene.vehicleLights(car)->lamps[0].broken && count(Kind::LampBroke) == 1, "a lamp broke");
        check(d.condition.engine < 0.9f && p.condition(scene.vehicle(car)).engine == d.condition.engine, "and the engine is weaker", d.condition.engine);
        check((**effects).stats().puffs > 20, "with sparks and bits", static_cast<f32>((**effects).stats().puffs));
        const f32 once = d.taken;
        run(1.f);
        check(d.taken == once && scene.damageEvents().empty(), "standing at the wall does no more");

        // By hand, at the windscreen, and a front wheel until it is gone.
        scene.hitDamage(car, glm::vec3(scene.worldMatrix(pane)[3]), scene.transform(car).rotation * glm::vec3(0.f, 0.f, 1.f), 0.1f);
        check(d.parts[3].lost && !drawn(pane).visible && scene.damageEvents().size() >= 2, "glass breaks");
        run(kStep);
        check(count(Kind::GlassBroke) == 1, "and is told with the next step");
        const auto kick = [&] { scene.hitDamage(car, scene.transform(car).position + scene.transform(car).rotation * glm::vec3(-0.9f, 0.35f, -1.3f), scene.transform(car).rotation * glm::vec3(1.f, 0.f, 0.f), 0.15f); };
        kick();
        check(d.condition.wheels[0].bent != 0.f && d.condition.wheels[3].bent == 0.f && !d.condition.wheels[0].lost, "a bent wheel", d.condition.wheels[0].bent);
        for (int k = 0; k < 4; ++k) kick();
        run(1.f);
        check(count(Kind::WheelBent) >= 1 && count(Kind::TireBurst) >= 1 && count(Kind::WheelLost) == 1 && d.condition.wheels[0].lost && scene.body(wheels[0]).valid(), "bent, burst, lost");
        check(p.condition(scene.vehicle(car)).wheels[0].lost && scene.registry().get<Vehicle>(car).wheels[0] == kNullEntity, "physics knows");
        check(scene.transform(wheels[0]).position.y > 0.05f && scene.transform(wheels[0]).position.y < 0.5f, "the wheel lies there", scene.transform(wheels[0]).position.y);
        for (int k = 0; k < 8; ++k) scene.hitDamage(car, scene.transform(car).position + scene.transform(car).rotation * glm::vec3(0.f, 0.7f, -1.6f), scene.transform(car).rotation * glm::vec3(0.f, 0.f, 1.f), 0.3f);
        run(0.1f, {.throttle = 1.f});
        check(d.condition.engine == 0.f && count(Kind::EngineDied) == 1, "a dead engine", d.condition.engine);

        // A new body and vehicle keep the damage; repair() undoes it.
        scene.setVehicle(car, desc, {kNullEntity, wheels[1], wheels[2], wheels[3]});
        run(0.1f);
        check(p.condition(scene.vehicle(car)).wheels[0].lost, "made anew it is as broken");
        scene.repair(car);
        scene.update();
        check(drawn(body).mesh == *shape && drawn(pane).visible && scene.parent(bumper) == car && !scene.body(bumper).valid() && !scene.vehicleLights(car)->lamps[0].broken, "repaired");
        check(glm::distance(scene.transform(bumper).position, glm::vec3(0.f, 0.5f, -2.f)) < 1e-4f && scene.transform(hood).position == glm::vec3(0.f, 0.97f, -1.4f), "all parts in place");
        check(scene.parent(wheels[0]) == car && scene.registry().get<Vehicle>(car).wheels[0] == wheels[0] && scene.damage(car)->taken == 0.f && scene.damage(car)->condition.wheels.size() == 4, "and all wheels");
        run(0.5f);
        check(p.condition(scene.vehicle(car)).engine == 1.f && gpu.stats().meshes == meshes, "as new", static_cast<f32>(gpu.stats().meshes));

        // What fell off goes after a while; and the ends of everything.
        how.lostLife = 0.5f;
        scene.setDamage(car, how);
        p.setPose(scene.body(car), {.position = {0.f, 0.05f, 0.f}});
        crash(16.f);
        check(scene.damage(car)->parts[0].gone && !drawn(bumper).visible && !scene.body(bumper).valid(), "the bumper is cleared away");
        scene.removeDamage(car);
        check(!scene.damage(car) && drawn(bumper).visible && drawn(body).mesh == *shape, "no damage any more");
        scene.setDamage(car, how);
        p.setPose(scene.body(car), {.position = {0.f, 0.05f, 0.f}});
        crash(14.f);
        scene.destroyEntity(car);
        scene.setDamage(wall);
        scene.setDamage(kNullEntity);
        scene.update();
        scene.stepPhysics(kStep);
        check(gpu.stats().meshes == meshes, "a destroyed car takes its dents along", static_cast<f32>(gpu.stats().meshes));

        // A thing that is no vehicle.
        const Entity can = scene.createEntity("can", kNullEntity, Transform{.position = {20.f, 6.f, 0.f}, .scale = glm::vec3(0.8f)});
        scene.setMesh(can, *shape);
        scene.setDentable(can, mesh);
        scene.setRigidBody(can, {.type = BodyType::Dynamic, .mass = 20.f});
        scene.setDamage(can, {.yield = 1.f});
        for (int k = 0; k < 120; ++k) scene.stepPhysics(kStep);
        check(scene.damage(can)->taken > 0.05f && scene.registry().get<Dentable>(can).dented, "a can that fell", scene.damage(can)->taken);
        scene.setPhysics(nullptr);
        scene.repair(can);
        check(drawn(can).mesh == *shape, "repaired without a world");
    }
    gpu.destroyMesh(*shape);
    log::info("vehicle damage: {} of {} checks passed", check.done - check.failed, check.done);
    return check.failed;
}

int testVehicles() {
    Checks check;
    testStanding(check);
    testDriving(check);
    testTurning(check);
    testGround(check);
    testBroken(check);
    testLeaning(check);
    testLife(check);
    log::info("vehicle test: {} of {} checks passed", check.done - check.failed, check.done);
    return check.failed;
}

} // namespace sandbox
