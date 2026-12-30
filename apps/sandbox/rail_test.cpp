#include "rail_test.hpp"

#include "rail_demo.hpp"

#include <iroha/iroha.hpp>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace sandbox {

using namespace iroha;

namespace {

constexpr f32 kStep = 1.f / 60.f;
constexpr f32 kNan = std::numeric_limits<f32>::quiet_NaN();
constexpr f32 kPi = glm::pi<f32>();

struct Checks {
    int done = 0, failed = 0;
    void operator()(bool ok, std::string_view what, f32 value = 0.f) {
        ++done;
        if (ok) return;
        ++failed;
        log::error("rail test: {} ({})", what, value);
    }
};

RailCarDesc loco() {
    RailCarDesc d;
    d.length = 18.f;
    d.mass = 80000.f;
    d.power = 2.5e6f;
    d.force = 2.2e5f;
    d.maxSpeed = 45.f;
    d.throttleTime = 1.f;
    return d;
}

TrackDesc line(f32 length, const glm::vec3& from = glm::vec3(0.f)) {
    TrackDesc d;
    d.points = {from, from + glm::vec3(0.f, 0.f, -0.5f * length), from + glm::vec3(0.f, 0.f, -length)};
    return d;
}

std::vector<glm::vec3> oval(f32 straight, f32 radius) {
    RailPath p;
    p.straight(straight).turn(radius, kPi).straight(straight).turn(radius, kPi);
    return p.points();
}

/// Rails, with or without bodies.
struct Yard {
    std::unique_ptr<Physics> p;
    std::unique_ptr<Railway> r;
    std::vector<RailEvent> heard;

    explicit Yard(bool bodies) {
        if (bodies) p = std::move(*Physics::create({.threads = 0}));
        r = Railway::create(p.get());
    }
    RailCarHandle car(const RailCarDesc& d, TrackHandle t, f32 at, bool ahead = true) {
        BodyHandle body;
        if (p) body = *p->createBody({.type = BodyType::Kinematic, .shapes = {PhysicsShape::box({1.4f, 1.6f, 0.48f * d.length}, {0.f, 2.2f, 0.f})}, .mass = d.mass});
        return *r->addCar(d, {t, at, ahead}, body);
    }
    void run(f32 seconds) {
        for (int k = 0; k < static_cast<int>(std::round(seconds / kStep)); ++k) {
            r->step(kStep);
            heard.insert(heard.end(), r->events().begin(), r->events().end());
            if (p) p->step(kStep);
        }
    }
    /// Lets go of its brakes, and off it goes.
    void roll(RailCarHandle c, f32 speed) {
        r->setInput(c, {.on = true});
        r->setSpeed(c, 0.f);
        run(2.5f);
        r->setSpeed(c, speed);
    }
    [[nodiscard]] int count(RailEventKind kind) const {
        return static_cast<int>(std::count_if(heard.begin(), heard.end(), [&](const RailEvent& e) { return e.kind == kind; }));
    }
    [[nodiscard]] f32 speed(RailCarHandle c) const { return r->state(c).speed; }
    [[nodiscard]] glm::vec3 at(RailCarHandle c) const { return r->pose(c).position; }
};

void tracks(Checks& check) {
    Yard y(false);
    Railway& r = *y.r;
    check(!r.addTrack({}), "a track without points is refused");
    check(!r.addTrack({.points = {glm::vec3(0.f), glm::vec3(0.f)}}), "one of a single place, too");
    check(!r.addTrack({.points = {glm::vec3(0.f), glm::vec3(kNan)}}), "and one through nowhere");
    check(!r.addTrack({.points = {glm::vec3(0.f), glm::vec3(5.f)}, .loop = true}), "and a loop of two points");
    const TrackHandle a = *r.addTrack(line(100.f));
    check(std::abs(r.length(a) - 100.f) < 1e-3f, "a straight is as long as it is", r.length(a));
    check(glm::distance(r.sample(a, 30.f).position, glm::vec3(0.f, 0.f, -30.f)) < 1e-3f, "places on it");
    check(glm::length(r.sample(a, 30.f).curvature) < 1e-5f, "it is straight");

    // A half circle, with its easing as in real tracks.
    RailPath path;
    path.straight(50.f).ease(20.f).turn(100.f, 0.5f * kPi);
    check(std::abs(path.heading() - 0.5f * kPi) < 1e-3f, "a turn turns by what it should", path.heading());
    const TrackHandle c = *r.addTrack({.points = path.points()});
    f32 worst = 0.f, jump = 0.f, before = 0.f;
    for (f32 s = 75.f; s < 180.f; s += 1.f) worst = std::max(worst, std::abs(glm::length(r.sample(c, s).curvature) - 0.01f));
    for (f32 s = 0.f; s < r.length(c); s += 0.5f) {
        const f32 k = glm::length(r.sample(c, s).curvature);
        jump = std::max(jump, std::abs(k - before));
        before = k;
    }
    check(worst < 5e-4f, "the curve is round", worst);
    check(jump < 1e-3f, "and nobody is thrown aside at its beginning", jump);
    const glm::vec3 left = r.sample(c, 120.f).curvature;
    check(left.x < 0.f, "above 0 is a turn to the left", left.x);

    RailPath hill;
    hill.grade(0.03f).straight(400.f);
    check(std::abs(hill.position().y - 12.f) < 0.5f, "a grade climbs", hill.position().y);

    TrackDesc d{.points = oval(100.f, 80.f), .loop = true, .cantSpeed = 15.f};
    const TrackHandle o = *r.addTrack(d);
    check(std::abs(r.length(o) - (200.f + 2.f * (kPi * 80.f + 20.f))) < 1.f, "an oval closes", r.length(o));
    check(glm::distance(r.sample(o, 0.f).position, r.sample(o, r.length(o) - 0.01f).position) < 0.1f, "at its beginning");
    check(glm::distance(r.sample(o, -5.f).position, r.sample(o, r.length(o) - 5.f).position) < 1e-3f, "and goes round and round");
    const TrackSample bank = r.sample(o, 230.f);
    const f32 lean = glm::dot(bank.up, glm::normalize(bank.curvature));
    check(lean > 0.095f && lean < 0.105f, "it is banked into its curves, up to the most", lean);
    check(r.sample(o, 40.f).up.y > 0.9999f, "and not on its straights");

    const auto close = r.nearest({3.f, 0.f, -30.f});
    check(close && close->track == a && std::abs(close->distance - 30.f) < 0.05f, "the nearest place", close ? close->distance : -1.f);
    check(!r.nearest({0.f, 50.f, 0.f}), "nothing near");

    // An upright loop: no track of a train, but of a roller coaster.
    TrackDesc looping;
    for (int k = 0; k <= 24; ++k) {
        const f32 u = static_cast<f32>(k) / 24.f * glm::two_pi<f32>();
        looping.points.push_back({0.2f * static_cast<f32>(k), 8.f - 8.f * std::cos(u), -8.f * std::sin(u)});
        looping.ups.push_back({0.f, std::cos(u), std::sin(u)});
    }
    const TrackHandle l = *r.addTrack(looping);
    check(r.sample(l, 0.5f * r.length(l)).up.y < -0.99f, "upside down at the top", r.sample(l, 0.5f * r.length(l)).up.y);
    r.removeTrack(l);
    check(!r.valid(l) && r.length(l) == 0.f && r.tracks().size() == 3, "gone");
    check(r.addTrack(line(10.f))->index == l.index && !r.valid(l), "an old handle stays invalid");
}

void joints(Checks& check) {
    Yard y(false);
    Railway& r = *y.r;
    const TrackHandle a = *r.addTrack(line(100.f)), b = *r.addTrack(line(100.f, {0.f, 0.f, -100.f})), far_ = *r.addTrack(line(100.f, {9.f, 0.f, -100.f}));
    check(r.connect({a, true}, {b, false}), "two tracks in line are connected");
    check(!r.connect({a, true}, {far_, false}), "not two that lie apart");
    check(!r.connect({a, true}, {a, true}), "nor an end with itself");
    check(!r.connect({a, false}, {b, false}), "nor their other ends");
    RailPosition p = r.along({a, 90.f, true}, 25.f);
    check(p.track == b && std::abs(p.distance - 15.f) < 1e-3f && p.ahead, "over the joint", p.distance);
    p = r.along({b, 15.f, true}, -25.f);
    check(p.track == a && std::abs(p.distance - 90.f) < 1e-3f && p.ahead, "and back", p.distance);
    p = r.along({b, 15.f, false}, 25.f);
    check(p.track == a && !p.ahead, "the other way round");
    p = r.along({b, 50.f, true}, 500.f);
    check(p.track == b && p.distance == 100.f, "to the end of the line", p.distance);

    // A switch in the middle of a track.
    const auto second = r.split(b, 40.f);
    check(second && std::abs(r.length(b) - 40.f) < 1e-3f && std::abs(r.length(*second) - 60.f) < 1e-3f, "a track cut in two");
    p = r.along({a, 90.f, true}, 60.f);
    check(p.track == *second && std::abs(p.distance - 10.f) < 1e-3f, "stays connected", p.distance);
    RailPath side(r.position({b, true}), 0.f);
    side.turn(150.f, -0.3f).straight(30.f);
    const TrackHandle branch = *r.addTrack({.name = "siding", .points = side.points(), .startDirection = r.direction({b, true})});
    const std::array tips{TrackTip{*second, false}, TrackTip{branch, false}};
    const auto s = r.addSwitch({b, true}, tips, "yard");
    check(s && r.branches(*s).size() == 2 && r.stem(*s) == TrackTip{b, true}, "a switch");
    check(!r.addSwitch({b, true}, std::span(tips).first(1)), "one with one branch is none");
    check(r.findSwitch("yard") == *s && r.findTrack("siding") == branch && !r.findSwitch("nowhere").valid(), "found by name");
    check(r.along({b, 30.f, true}, 20.f).track == *second, "straight on");
    check(r.setSwitch(*s, 1) && r.branch(*s) == 1 && r.along({b, 30.f, true}, 20.f).track == branch, "or to the side");
    check(!r.setSwitch(*s, 2) && r.branch(*s) == 1, "there is no third way");
    check(r.along({*second, 10.f, false}, 20.f).track == b, "from the branch it is not set to, all the same");

    RailCarDesc little{.length = 10.f, .bogies = {3.f, -3.f}, .mass = 20000.f};
    const RailCarHandle car = y.car(little, b, 37.f);
    check(r.occupied(*s) && !r.setSwitch(*s, 0), "no one moves a switch under a car");
    y.roll(car, 5.f);
    y.run(4.f);
    check(r.state(car).place.track == branch && !r.occupied(*s) && r.setSwitch(*s, 0), "the car went to the side");
    r.setSpeed(car, -5.f);
    y.run(6.f);
    check(r.state(car).place.track == b && r.branch(*s) == 1 && y.count(RailEventKind::SwitchForced) == 1, "and pushed the switch over on its way back");
    r.removeSwitch(*s);
    check(r.along({b, 30.f, true}, 20.f).track == b && !r.valid(*s), "without the switch the line ends");

    // A loop that is cut has a place for a switch, and is still a loop.
    const TrackHandle o = *r.addTrack({.points = oval(60.f, 60.f), .loop = true});
    const f32 round = r.length(o);
    const glm::vec3 there = r.sample(o, 100.f).position;
    check(r.split(o, 100.f).value_or(TrackHandle{}) == o && glm::distance(r.sample(o, 0.f).position, there) < 1e-3f && std::abs(r.length(o) - round) < 1e-3f, "a loop is opened");
    p = r.along({o, round - 5.f, true}, 10.f);
    check(p.track == o && std::abs(p.distance - 5.f) < 0.01f, "and goes on around", p.distance);
}

void driving(Checks& check) {
    Yard y(false);
    Railway& r = *y.r;
    const TrackHandle t = *r.addTrack(line(6000.f));
    const RailCarHandle l = y.car(loco(), t, 500.f);
    std::vector<RailCarHandle> cars;
    for (int k = 0; k < 8; ++k) {
        cars.push_back(y.car({.mass = 45000.f}, t, 480.f - 20.05f * static_cast<f32>(k)));
        check(r.couple(k == 0 ? l : cars[static_cast<usize>(k) - 1], false, 3.f), "coupled", static_cast<f32>(k));
    }
    check(r.train(l).size() == 9 && r.train(l).front() == l && r.train(cars[7]).back() == cars[7], "a train of nine");
    const glm::vec3 a = y.at(l), b = y.at(cars[0]);
    check(std::abs(glm::distance(a, b) - 19.f) < 0.01f, "coupler to coupler", glm::distance(a, b));
    y.run(1.f);
    check(glm::distance(y.at(l), a) < 1e-4f, "it stands until someone drives");
    r.setInput(l, {.on = true, .throttle = 1.f});
    y.run(5.f);
    // 220 kN for 440 t: half a meter per second and second.
    const f32 v5 = y.speed(l);
    check(v5 > 1.3f && v5 < 2.6f, "it pulls away as its weight allows", v5);
    y.run(15.f);
    const RailCarState s = r.state(l);
    check(s.speed > 7.f && s.speed < 10.f, "after 20 seconds", s.speed);
    check(std::abs(s.speed - y.speed(cars[7])) < 0.05f, "all of it is as fast", y.speed(cars[7]));
    check(s.pullRear > 1e5f && r.state(cars[6]).pullRear < 0.3f * s.pullRear && r.state(cars[6]).pullRear > 0.f, "the first coupler pulls the most", s.pullRear);
    check(std::abs(s.acceleration - 0.45f) < 0.12f, "its acceleration", s.acceleration);
    y.run(120.f);
    check(y.speed(l) < 45.f && y.speed(l) > 25.f, "power limits it when it is fast", y.speed(l));
    const f32 fast = y.speed(l), from = -y.at(l).z;
    r.setInput(l, {.on = true, .brake = 1.f});
    f32 lag = 0.f;
    y.run(0.5f);
    lag = r.state(cars[0]).brake - r.state(cars[7]).brake;
    check(lag > 0.05f, "the brakes come on from the front to the rear", lag);
    for (int k = 0; k < 200 && y.speed(l) > 0.f; ++k) y.run(0.5f);
    const f32 way = -y.at(l).z - from, best = fast * fast / 2.f;
    check(y.speed(l) == 0.f && way > 0.9f * best && way < 1.25f * best + 2.5f * fast, "it stops within its braking distance", way / best);
    const glm::vec3 stands = y.at(l);
    y.run(5.f);
    check(glm::distance(stands, y.at(l)) < 1e-4f, "and stands there");

    // The driver that keeps a speed by itself.
    r.setInput(l, {.on = true, .speed = -8.f});
    y.run(60.f);
    check(std::abs(y.speed(l) + 8.f) < 0.3f, "backwards at a given speed", y.speed(l));
    r.setInput(l, {.on = true, .speed = 0.f});
    y.run(30.f);
    check(y.speed(l) == 0.f, "and to a stop", y.speed(l));

    // Uncoupled in motion.
    r.setInput(l, {.on = true, .speed = 6.f});
    y.run(40.f);
    check(r.uncouple(cars[3], false, false), "uncoupled");
    check(!r.uncouple(cars[3], false), "once");
    check(r.train(l).size() == 5 && r.train(cars[4]).size() == 4, "two trains now");
    r.setInput(l, {.on = true, .throttle = 1.f});
    y.run(8.f);
    check(y.speed(cars[4]) > 4.5f && y.speed(l) > y.speed(cars[4]) + 1.f, "what is let go rolls on", y.speed(cars[4]));
    check(y.count(RailEventKind::CouplerBroke) == 0, "nothing broke");
    r.setInput(l, {});
    y.run(20.f);
    check(y.speed(l) > 3.f, "a train that its driver left while it rolled rolls on", y.speed(l));

    // Turned around: a car that faces the other way.
    Yard z(false);
    const TrackHandle u = *z.r->addTrack(line(2000.f));
    const RailCarHandle one = z.car(loco(), u, 500.f), two = z.car(loco(), u, 481.9f, false);
    check(z.r->couple(one, false) && z.r->state(two).rear == one && z.r->state(one).rear == two, "back to back");
    z.r->setInput(one, {.on = true, .throttle = 1.f});
    z.run(10.f);
    check(std::abs(z.speed(one) + z.speed(two)) < 0.05f && z.speed(one) > 5.f, "both engines pull the same way", z.speed(one));
    z.r->setInput(one, {});
    z.r->setInput(two, {.on = true, .throttle = 1.f});
    z.run(15.f);
    check(z.speed(two) > 1.f && z.r->driver(one) == two, "and back from the other cab", z.speed(two));
}

void grades(Checks& check) {
    Yard y(false);
    Railway& r = *y.r;
    TrackDesc hill;
    hill.points = {{0.f, 0.f, 0.f}, {0.f, 40.f, -1000.f}, {0.f, 80.f, -2000.f}}; // 4 %
    const TrackHandle t = *r.addTrack(hill);
    const RailCarHandle c = y.car({.mass = 40000.f}, t, 1000.f);
    y.run(5.f);
    check(y.speed(c) == 0.f, "its brakes hold a car on a slope");
    r.setInput(c, {.on = true});
    y.run(12.f);
    // 9.81 * (0.04 - 0.0015) = 0.38
    check(y.speed(c) < -2.5f && y.speed(c) > -4.6f, "and without them it runs down", y.speed(c));
    r.setInput(c, {.on = true, .brake = 0.6f});
    y.run(20.f);
    check(y.speed(c) == 0.f, "until they are put on again", y.speed(c));

    // Grip: 80 t can pull with 235 kN on dry rails, and hardly 63 on icy ones.
    const RailCarHandle l = y.car(loco(), t, 1500.f);
    r.setInput(l, {.on = true, .throttle = 1.f});
    y.run(6.f);
    check(y.speed(l) > 5.f, "up the hill", y.speed(l));
    r.settings.adhesion = 0.03f;
    r.setSpeed(l, 1.f);
    y.run(20.f);
    check(y.speed(l) < 0.f, "not on ice", y.speed(l));
    r.settings.antiSlip = false;
    r.settings.adhesion = 0.15f;
    r.setInput(l, {.on = true, .throttle = 1.f});
    f32 slip = 0.f;
    for (int k = 0; k < 20; ++k) {
        y.run(0.5f);
        slip = std::max(slip, r.state(l).slip);
    }
    check(slip > 2.f, "its wheels spin", slip);
    r.setInput(l, {.on = true, .throttle = 0.5f, .sand = true});
    y.run(3.f);
    check(r.state(l).slip < slip, "sand helps", r.state(l).slip);
    r.settings.adhesion = 0.05f;
    r.setSpeed(l, 15.f);
    r.setInput(l, {.on = true, .brake = 1.f});
    y.run(3.f);
    check(r.state(l).slip < -3.f, "and they lock", r.state(l).slip);
}

void meetings(Checks& check) {
    Yard y(true);
    Railway& r = *y.r;
    const TrackHandle t = *r.addTrack(line(400.f));
    const RailCarDesc car{.length = 14.f, .bogies = {4.5f, -4.5f}, .mass = 30000.f};
    const RailCarHandle a = y.car(car, t, 100.f), b = y.car(car, t, 140.f), c = y.car(car, t, 200.f);
    y.roll(a, 2.f);
    y.run(20.f);
    check(y.count(RailEventKind::Coupled) == 1 && r.state(a).front == b && r.state(b).rear == a, "a car that rolls up couples");
    check(std::abs(glm::distance(y.at(a), y.at(b)) - 14.f) < 0.1f, "at its length", glm::distance(y.at(a), y.at(b)));
    check(y.speed(a) < 1.1f, "and shares its speed", y.speed(a));

    // Too fast to couple, not fast enough to derail.
    y.roll(a, 5.f);
    f32 pushed = 0.f;
    for (int k = 0; k < 20; ++k) {
        y.run(0.5f);
        pushed = std::max(pushed, -y.at(c).z - 200.f);
    }
    check(y.count(RailEventKind::Bumped) >= 1 && !r.state(b).front.valid(), "a harder one only pushes");
    check(pushed > 0.2f, "the braked car", pushed);
    check(-y.at(c).z - (-y.at(b).z) > 13.8f, "they do not go through each other", y.at(b).z - y.at(c).z);
    check(y.count(RailEventKind::Derailed) == 0, "all on the rails");
    r.setInput(b, {});
    r.setInput(a, {.on = true, .brake = 1.f});
    y.run(8.f);
    check(r.state(b).front == c && r.uncouple(b, true), "once they have slowed down, they couple");
    check(r.couple(b, true, 40.f) && r.train(a).size() == 3, "coupled by hand");

    // Buffers.
    y.roll(a, 3.f);
    y.run(110.f);
    check(-y.at(c).z < 393.2f && -y.at(c).z > 370.f, "the buffers stop the train", -y.at(c).z);
    check(std::abs(y.speed(a)) < 0.6f && y.count(RailEventKind::Derailed) == 0, "gently", y.speed(a));
    r.setInput(a, {.on = true, .brake = 1.f});
    y.run(3.f);
    check(r.place(a, {t, 150.f}) && r.train(a).size() == 1 && r.train(b).size() == 2, "one put elsewhere");
    y.roll(a, 15.f);
    y.run(25.f);
    check(y.count(RailEventKind::Collided) >= 1 && r.state(a).derailed && r.state(b).derailed, "a crash derails them");
    check(y.p->type(r.bodyOf(a)) == BodyType::Dynamic, "as loose bodies");
    check(r.place(a, {t, 50.f}) && !r.state(a).derailed && y.p->type(r.bodyOf(a)) == BodyType::Kinematic, "and back on the rails");

    // A coupler that breaks.
    Yard z(false);
    const TrackHandle u = *z.r->addTrack(line(3000.f));
    RailCarDesc weak{.mass = 60000.f};
    weak.strength = 1e5f;
    const RailCarHandle l = z.car(loco(), u, 300.f), w = z.car(weak, u, 281.f), last = z.car(weak, u, 261.f);
    check(z.r->couple(l, false) && z.r->couple(w, false), "coupled");
    z.r->addForce(last, -9e5f);
    z.r->setInput(l, {.on = true, .throttle = 1.f});
    z.run(1.f);
    check(z.count(RailEventKind::CouplerBroke) >= 1, "too much for a weak coupler");
    check(z.r->state(l).brake > 0.2f && z.r->state(last).brake > 0.2f, "both parts brake by themselves");
    z.run(30.f);
    check(z.speed(l) == 0.f || z.r->state(l).throttle > 0.f, "until the driver goes on");

    // Two at a switch, from the side.
    Yard s(true);
    const TrackHandle stem = *s.r->addTrack(line(60.f)), ahead = *s.r->addTrack(line(200.f, {0.f, 0.f, -60.f}));
    RailPath path({0.f, 0.f, -60.f}, 0.f);
    path.turn(200.f, -0.3f).straight(60.f);
    const TrackHandle side = *s.r->addTrack({.points = path.points(), .startDirection = glm::vec3(0.f, 0.f, -1.f)});
    const std::array tips{TrackTip{ahead, false}, TrackTip{side, false}};
    const SwitchHandle sw = *s.r->addSwitch({stem, true}, tips);
    (void)s.r->setSwitch(sw, 0);
    const RailCarHandle still = s.car(car, ahead, 14.f), coming = s.car(car, side, 70.f, false);
    s.roll(coming, 8.f);
    s.run(12.f);
    check(s.count(RailEventKind::Collided) >= 1 && s.r->state(coming).derailed && s.r->state(still).derailed, "a car that stands too close to a switch is hit");
}

void leaving(Checks& check) {
    Yard y(true);
    Railway& r = *y.r;
    (void)y.p->createBody({.shapes = {PhysicsShape::box({400.f, 0.5f, 400.f})}, .position = {0.f, -0.5f, 0.f}});
    RailPath path;
    path.straight(100.f).turn(120.f, kPi).straight(100.f);
    const TrackHandle t = *r.addTrack({.points = path.points(), .cantSpeed = 15.f});
    const RailCarDesc car{.length = 14.f, .bogies = {4.5f, -4.5f}, .mass = 30000.f};
    const RailCarHandle a = y.car(car, t, 40.f);
    y.roll(a, 15.f);
    f32 side = 0.f;
    for (int k = 0; k < 80; ++k) {
        y.run(0.25f);
        side = std::max(side, std::abs(r.state(a).side));
    }
    check(!r.state(a).derailed && side < 1.3f, "banked for its speed, a passenger is hardly pushed", side);
    check(r.place(a, {t, 40.f}), "again");
    y.roll(a, 32.f); // 8.5 m/s² aside
    y.run(8.f);
    check(r.state(a).derailed && y.count(RailEventKind::Derailed) == 1, "far too fast, it leaves the track");
    const glm::vec3 lies = y.at(a);
    const auto near_ = r.nearest(lies, 200.f);
    check(near_ && glm::distance(r.sample(t, near_->distance).position, lies) > 4.f, "outward", near_ ? glm::distance(r.sample(t, near_->distance).position, lies) : 0.f);
    check(lies.y > -2.5f && lies.y < 5.f, "and lies on the ground", lies.y);

    // What cannot leave: a roller coaster.
    TrackDesc drop;
    for (int k = 0; k <= 20; ++k) drop.points.push_back({0.f, 30.f - 1.2f * static_cast<f32>(k), -2.f * static_cast<f32>(k)});
    const f32 low = drop.points.back().y, z = drop.points.back().z;
    drop.ups.assign(drop.points.size(), {0.f, 1.f, 0.f});
    for (int k = 1; k <= 24; ++k) {
        const f32 u = static_cast<f32>(k) / 24.f * glm::two_pi<f32>();
        drop.points.push_back({0.15f * static_cast<f32>(k), low + 6.f - 6.f * std::cos(u), z - 6.f - 6.f * std::sin(u)});
        drop.ups.push_back({0.f, std::cos(u), std::sin(u)});
    }
    for (int k = 1; k <= 20; ++k) {
        drop.points.push_back({3.6f, low, z - 6.f - 4.f * static_cast<f32>(k)});
        drop.ups.push_back({0.f, 1.f, 0.f});
    }
    for (glm::vec3& p : drop.points) p.x += 100.f;
    const TrackHandle c = *r.addTrack(drop);
    RailCarDesc cart{.length = 2.f, .bogies = {0.6f, -0.6f}, .wheelRadius = 0.1f, .mass = 800.f, .drag = 0.2f, .clamped = true};
    const RailCarHandle k = y.car(cart, c, 2.f);
    r.settings.derail = true;
    y.roll(k, 0.f);
    check(r.place(k, {c, 2.f}), "up again");
    r.setInput(k, {.on = true});
    f32 lowest = 1.f, fastest = 0.f;
    for (int n = 0; n < 540; ++n) {
        y.run(kStep);
        lowest = std::min(lowest, (r.pose(k).rotation * glm::vec3(0.f, 1.f, 0.f)).y);
        fastest = std::max(fastest, y.speed(k));
    }
    check(!r.state(k).derailed && lowest < -0.9f && fastest > 19.f && fastest < 23.f, "through a loop, head down", lowest);
    check(r.state(k).place.distance > 100.f, "and out of it", r.state(k).place.distance);

    // Off the end of open rails.
    TrackDesc stub = line(60.f, {-150.f, 0.f, 0.f});
    stub.stop = TrackStop::Open;
    const TrackHandle end = *r.addTrack(stub);
    const RailCarHandle e = y.car(car, end, 20.f);
    y.roll(e, 6.f);
    y.run(8.f);
    check(r.state(e).derailed && y.at(e).z < -53.f, "off the end of open rails", y.at(e).z);
    const RailCarHandle gone = y.car(car, t, 60.f);
    r.removeTrack(t);
    check(r.state(gone).derailed, "without rails");
    r.removeCar(gone);
    check(!r.valid(gone) && r.state(gone).speed == 0.f, "and gone");
}

void solid(Checks& check) {
    Yard y(true);
    Railway& r = *y.r;
    Physics& p = *y.p;
    (void)p.createBody({.shapes = {PhysicsShape::box({400.f, 0.5f, 400.f})}, .position = {0.f, -0.5f, 0.f}});
    const TrackHandle t = *r.addTrack({.points = oval(120.f, 90.f), .loop = true, .cantSpeed = 12.f});
    // A flat car with someone and a crate on it, once around.
    const RailCarDesc flat{.length = 14.f, .bogies = {4.5f, -4.5f}, .mass = 30000.f, .sway = 0.3f};
    const BodyHandle deck = *p.createBody({.type = BodyType::Kinematic, .shapes = {PhysicsShape::box({1.4f, 0.1f, 7.f}, {0.f, 1.1f, 0.f})}, .friction = 0.8f});
    const RailCarHandle a = *r.addCar(flat, {t, 40.f}, deck);
    check(!r.addCar(flat, {t, 40.f}, deck), "one body, one car");
    check(r.carOf(deck) == a && r.bodyOf(a) == deck, "the car of a body");
    const glm::vec3 at = r.pose(a).position;
    const BodyHandle crate = *p.createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(glm::vec3(0.4f))}, .position = at + glm::vec3(0.f, 1.65f, 3.f), .friction = 0.8f});
    const CharacterHandle who = *p.createCharacter({.position = at + glm::vec3(0.f, 1.25f, -2.f)});
    r.setInput(a, {.on = true});
    y.run(1.f);
    f32 worst = 0.f, slid = 0.f;
    const f32 round = r.length(t);
    f32 went = 0.f;
    RailCarDesc copy = flat;
    copy.power = 1e6f;
    for (int k = 0; k < 60 * 80; ++k) {
        const f32 v = y.speed(a);
        r.addForce(a, 30000.f * std::clamp(12.f - v, -1.f, 1.f));
        y.run(kStep);
        went += y.speed(a) * kStep;
        const BodyPose now = r.pose(a);
        const auto local = [&](const glm::vec3& q) { return glm::conjugate(now.rotation) * (q - now.position); };
        const glm::vec3 person = local(p.state(who).position), box = local(p.pose(crate).position);
        worst = std::max(worst, glm::length(glm::vec2(person.x, person.z + 2.f)));
        slid = std::max(slid, glm::length(glm::vec2(box.x, box.z - 3.f)));
    }
    check(went > round, "once around", went / round);
    check(worst < 0.1f, "a passenger stays where they stand", worst);
    check(slid < 0.1f, "and so does the freight", slid);
    check(p.state(who).position.y > 0.8f, "on the deck", p.state(who).position.y);

    // A car on the crossing.
    const RailCarHandle l = y.car(loco(), t, 200.f);
    y.roll(l, 15.f);
    const TrackSample ahead = r.sample(t, 240.f);
    const BodyHandle parked = *p.createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({2.f, 0.7f, 0.9f})}, .position = ahead.position + glm::vec3(0.f, 0.9f, 0.f), .mass = 1500.f});
    y.run(3.f);
    const glm::vec3 now = p.pose(parked).position;
    check(glm::distance(now, ahead.position) > 5.f, "a locomotive pushes a parked car aside", glm::distance(now, ahead.position));
    check(y.count(RailEventKind::Obstacle) >= 1, "and hears of it");
    check(!r.state(l).derailed && y.speed(l) > 12.f && y.speed(l) < 14.95f, "it hardly feels it", y.speed(l));
}

void looks(Checks& check) {
    Yard y(false);
    Railway& r = *y.r;
    const TrackHandle stem = *r.addTrack(line(60.f)), ahead = *r.addTrack(line(200.f, {0.f, 0.f, -60.f}));
    RailPath path({0.f, 0.f, -60.f}, 0.f);
    path.turn(200.f, -0.3f).straight(60.f);
    const TrackHandle side = *r.addTrack({.points = path.points(), .startDirection = glm::vec3(0.f, 0.f, -1.f)});
    const std::array tips{TrackTip{ahead, false}, TrackTip{side, false}};
    (void)r.addSwitch({stem, true}, tips);
    const TrackMeshes plain = buildTrackMeshes(r, stem), straight = buildTrackMeshes(r, ahead), curved = buildTrackMeshes(r, side);
    check(plain.pieces.size() == 2 && plain.blades.empty(), "60 m in two pieces, without blades", static_cast<f32>(plain.pieces.size()));
    // The branch goes to the right: the right rail of the straight one and the left one of the other move.
    check(straight.blades.size() == 1 && curved.blades.size() == 1, "each branch has one blade", static_cast<f32>(straight.blades.size() + curved.blades.size()));
    if (straight.blades.empty() || curved.blades.empty()) return;
    check(straight.blades[0].position.x > 0.7f && curved.blades[0].position.x < 0.f + 0.7f, "on the inner sides", straight.blades[0].position.x);
    check(straight.blades[0].open < 0.f && curved.blades[0].open > 0.f, "that opens inward", straight.blades[0].open);
    bool whole = true, faces = true;
    f32 top = -1.f, wide = 0.f;
    for (const TrackMeshes* m : {&plain, &straight, &curved}) {
        for (const TrackPiece& piece : m->pieces) {
            for (const MeshData* d : {&piece.rails, &piece.sleepers, &piece.bed}) {
                for (const Vertex& v : d->vertices) {
                    whole &= std::isfinite(v.position.x + v.normal.x + v.tangent.x + v.uv.x) && std::abs(glm::length(v.normal) - 1.f) < 1e-3f && std::abs(glm::dot(v.normal, glm::vec3(v.tangent))) < 1e-2f;
                }
                for (usize k = 0; k + 2 < d->indices.size(); k += 3) {
                    const Vertex &a = d->vertices[d->indices[k]], &b = d->vertices[d->indices[k + 1]], &c = d->vertices[d->indices[k + 2]];
                    const glm::vec3 n = glm::cross(b.position - a.position, c.position - a.position);
                    if (glm::length(n) > 1e-7f && glm::dot(n, a.normal) < 0.f) faces = false;
                }
            }
            for (const Vertex& v : piece.rails.vertices) top = std::max(top, v.position.y + piece.position.y);
            if (m == &plain) wide = std::max(wide, piece.sleepers.bounds.max.x);
        }
    }
    check(whole, "whole vertices");
    check(faces, "triangles look where their normals do");
    check(std::abs(top) < 1e-3f, "the tops of the rails are where the track is", top);
    check(std::abs(wide - 1.3f) < 1e-2f, "sleepers", wide);
}

void many(Checks& check) {
    // 200 cars in 10 trains: how long a step takes, and nobody comes off.
    Yard y(true);
    Railway& r = *y.r;
    std::vector<RailCarHandle> locos;
    for (int k = 0; k < 10; ++k) {
        TrackDesc d{.points = oval(400.f, 150.f), .loop = true, .cantSpeed = 20.f};
        for (glm::vec3& p : d.points) p.x += 320.f * static_cast<f32>(k);
        const TrackHandle t = *r.addTrack(d);
        locos.push_back(y.car(loco(), t, 430.f));
        RailCarHandle before = locos.back();
        for (int c = 0; c < 19; ++c) {
            const RailCarHandle next = y.car({.mass = 50000.f, .slack = 0.08f}, t, 410.f - 20.05f * static_cast<f32>(c));
            check(r.couple(before, false, 5.f), "coupled");
            before = next;
        }
        r.setInput(locos.back(), {.on = true, .speed = 18.f});
    }
    y.run(60.f);
    const auto from = std::chrono::steady_clock::now();
    for (int k = 0; k < 60; ++k) r.step(kStep);
    const f32 ms = std::chrono::duration<f32, std::milli>(std::chrono::steady_clock::now() - from).count() / 60.f;
    log::info("rail test: 200 cars in 10 trains take {:.2f} ms a step", ms);
    bool on = true;
    f32 slowest = 100.f;
    for (const RailCarHandle l : locos) {
        on &= r.train(l).size() == 20 && !r.state(l).derailed;
        slowest = std::min(slowest, y.speed(l));
    }
    check(on, "ten trains of twenty stay together");
    check(slowest > 10.f && slowest < 18.5f, "at speed", slowest);
}

} // namespace

int testRailway() {
    Checks check;
    tracks(check);
    joints(check);
    driving(check);
    grades(check);
    meetings(check);
    leaving(check);
    solid(check);
    looks(check);
    many(check);
    log::info("rail test: {} of {} checks passed", check.done - check.failed, check.done);
    return check.failed;
}

int testRailScene(GpuScene& gpu, MeshHandle box) {
    Checks check;
    auto physics = std::move(*Physics::create({.threads = 0}));
    auto railway = Railway::create(physics.get());
    const usize meshes = gpu.stats().meshes;
    {
        Scene scene(gpu);
        scene.setPhysics(physics.get());
        scene.setRailway(railway.get());
        const TrackHandle stem = *railway->addTrack(line(80.f)), ahead = *railway->addTrack(line(200.f, {0.f, 0.f, -80.f}));
        RailPath path({0.f, 0.f, -80.f}, 0.f);
        path.turn(150.f, 0.6f).straight(60.f);
        const TrackHandle side = *railway->addTrack({.points = path.points(), .startDirection = glm::vec3(0.f, 0.f, -1.f)});
        const std::array tips{TrackTip{ahead, false}, TrackTip{side, false}};
        const SwitchHandle points = *railway->addSwitch({stem, true}, tips);
        std::vector<Entity> shown;
        for (const TrackHandle t : {stem, ahead, side}) shown.push_back(scene.createTrack("track", t));
        check(scene.createTrack("none", {}) == kNullEntity, "no track, nothing to show");
        std::vector<Entity> blades;
        for (const Entity root : shown) {
            for (const Entity e : scene.children(root)) {
                if (scene.registry().all_of<RailBlade>(e)) blades.push_back(e);
            }
        }
        check(blades.size() == 2 && gpu.stats().meshes > meshes + 6, "pieces of track and two blades", static_cast<f32>(blades.size()));

        // A car: the body 20 m long, two bogies with two axles each.
        const Entity car = scene.createEntity("car");
        const Entity body = scene.createEntity("body", car, {.position = {0.f, 2.4f, 0.f}, .scale = {2.8f, 2.6f, 20.f}});
        scene.setMesh(body, box);
        std::vector<Entity> bogies, axles;
        for (const f32 z : {-7.f, 7.f}) {
            const Entity b = scene.createEntity("bogie", car, {.position = {0.f, 0.5f, z}});
            bogies.push_back(b);
            for (const f32 at : {-1.2f, 1.2f}) {
                const Entity w = scene.createEntity("axle", b, {.position = {0.f, -0.04f, at}, .scale = {1.5f, 0.92f, 0.92f}});
                scene.setMesh(w, box);
                axles.push_back(w);
            }
        }
        RailCarDesc d = scene.measureRailCar(car, axles);
        check(std::abs(d.length - 20.f) < 0.01f && std::abs(d.width - 2.8f) < 0.01f && std::abs(d.rail) < 0.01f && std::abs(d.wheelRadius - 0.46f) < 0.01f, "measured", d.length);
        check(d.bogies.size() == 2 && std::abs(d.bogies[0] - 7.f) < 0.01f && std::abs(d.bogies[1] + 7.f) < 0.01f, "with two bogies", static_cast<f32>(d.bogies.size()));
        d.sway = 0.f;
        scene.setRigidBody(car, {.type = BodyType::Kinematic, .shapes = {PhysicsShape::box({1.4f, 1.3f, 10.f}, {0.f, 2.4f, 0.f})}});
        scene.setRailCar(car, d, {stem, 40.f}, {.bogies = bogies, .wheels = axles});
        // One that is only seen.
        const Entity ghost = scene.createEntity("ghost");
        scene.setRailCar(ghost, {.length = 8.f, .bogies = {2.f, -2.f}}, {ahead, 150.f});
        scene.stepPhysics(kStep);
        scene.applyPhysics(1.f);
        scene.update();
        check(railway->valid(scene.railCar(car)) && scene.entityOf(scene.railCar(car)) == car, "it is on the rails");
        check(glm::distance(scene.worldPosition(car), glm::vec3(0.f, 0.f, -40.f)) < 0.01f, "where it was put", scene.worldPosition(car).z);
        check(glm::distance(scene.worldPosition(ghost), glm::vec3(0.f, 0.f, -230.f)) < 0.01f, "so is the one without a body", scene.worldPosition(ghost).z);
        const glm::quat first = scene.transform(axles[0]).rotation;

        check(railway->setSwitch(points, 1), "to the side");
        const glm::quat closed = scene.transform(blades[0]).rotation;
        for (int k = 0; k < 60; ++k) scene.stepPhysics(kStep);
        const glm::quat moved = glm::conjugate(closed) * scene.transform(blades[0]).rotation;
        check(std::abs(moved.y) > 0.003f, "the blades move", moved.y);
        scene.railInput(car)->on = true;
        railway->setInput(scene.railCar(car), {.on = true});
        railway->setSpeed(scene.railCar(car), 10.f);
        f32 turned = 0.f, apart = 0.f;
        for (int k = 0; k < 480; ++k) {
            scene.stepPhysics(kStep);
            scene.applyPhysics(1.f);
            for (usize b = 0; b < 2; ++b) {
                turned = std::max(turned, 2.f * std::acos(std::min(std::abs(scene.transform(bogies[b]).rotation.w), 1.f)));
                // Each bogie stands on its own piece of the rails.
                const auto on = railway->nearest(scene.worldPosition(bogies[b]), 5.f);
                if (on) apart = std::max(apart, std::abs(glm::distance(railway->sample(on->track, on->distance).position, scene.worldPosition(bogies[b])) - 0.5f));
            }
        }
        check(railway->state(scene.railCar(car)).place.track == side, "it took the branch");
        check(turned > 0.03f && turned < 0.08f, "its bogies turn in the curve", turned);
        check(apart < 0.02f, "and stay on the rails", apart);
        check(std::abs(glm::dot(first, scene.transform(axles[0]).rotation)) < 0.9999f, "its wheels roll");
        check(glm::distance(physics->pose(scene.body(car)).position, scene.worldPosition(car)) < 0.02f, "body and entity go together");

        railway->derail(scene.railCar(car));
        const f32 from = scene.worldPosition(car).y;
        for (int k = 0; k < 60; ++k) {
            scene.stepPhysics(kStep);
            scene.applyPhysics(1.f);
        }
        check(scene.worldPosition(car).y < from - 0.2f, "off the rails it falls", scene.worldPosition(car).y);
        scene.removeRailCar(ghost);
        check(railway->cars().size() == 1, "taken off");
        scene.destroyEntity(car);
        check(railway->cars().empty(), "gone with its entity");
        for (const Entity root : shown) scene.destroyEntity(root);
        check(railway->tracks().size() == 3, "tracks stay when they are no longer shown");
        const Entity later = scene.createEntity("later");
        scene.setRailCar(later, {.length = 8.f, .bogies = {2.f, -2.f}}, {stem, 40.f});
        scene.stepPhysics(kStep);
        scene.setRailway(nullptr);
        check(railway->cars().empty(), "without the railway");
        scene.setRailway(railway.get());
        scene.stepPhysics(kStep);
        check(railway->cars().size() == 1, "and back");
        (void)scene.createTrack("until the end", stem);
    }
    check(railway->cars().empty() && gpu.stats().meshes == meshes, "nothing is left of the scene", static_cast<f32>(gpu.stats().meshes));
    // The demo, for some minutes.
    for (const int way : {0, 1, 2}) {
        Scene scene(gpu);
        auto world = std::move(*Physics::create({.threads = 0}));
        scene.setPhysics(world.get());
        {
            RailDemo demo(scene, box, glm::vec3(0.f));
            if (way == 1) demo.rush(34.f);
            if (way == 2) {
                demo.rush(18.f);
                demo.wreck();
                scene.setDamage(demo.locomotive(), {});
                demo.skip(10.f);
                check(scene.damage(demo.locomotive())->taken == 0.f, "driving does it no harm", scene.damage(demo.locomotive())->taken);
            }
            demo.skip(way == 0 ? 170.f : way == 1 ? 60.f : 75.f);
            demo.report();
            const RailCarState s = demo.train();
            if (way == 0) {
                check(demo.stops() == 2, "the train stops at its platform, each time around", static_cast<f32>(demo.stops()));
                check(!s.derailed && demo.count(RailEventKind::Collided) == 0 && demo.count(RailEventKind::CouplerBroke) == 0, "and nothing goes wrong");
            } else if (way == 1) {
                check(demo.count(RailEventKind::Derailed) >= 1, "in too much of a hurry, it leaves the curve");
            } else {
                check(demo.count(RailEventKind::Collided) >= 1 && demo.count(RailEventKind::Derailed) >= 2, "sent to the siding, it hits what stands there", static_cast<f32>(demo.count(RailEventKind::Derailed)));
                check(scene.damage(demo.locomotive())->taken > 0.05f, "which leaves dents", scene.damage(demo.locomotive())->taken);
                log::info("rail scene test: {:.2f} m of dents", scene.damage(demo.locomotive())->taken);
            }
        }
        scene.setPhysics(nullptr);
    }
    log::info("rail scene test: {} of {} checks passed", check.done - check.failed, check.done);
    return check.failed;
}

} // namespace sandbox
