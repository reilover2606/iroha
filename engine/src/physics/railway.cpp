#include "iroha/physics/railway.hpp"

#include "iroha/core/log.hpp"

#include "rail_track.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace iroha {

namespace {

constexpr u32 kNone = ~0u;
constexpr u32 kSubsteps = 4;
constexpr f64 kStiff = 1.2e7;   // N/m of a coupler and its buffers
constexpr f64 kDamping = 0.45;  // of critical
constexpr f32 kStill = 0.05f;   // m/s: friction holds what is slower
constexpr f32 kApart = 0.05f;   // m between uncoupled cars that no longer touch
constexpr f64 kLook = 3.0;      // m that the ends of trains look ahead for others
constexpr f32 kHinge = 0.6f;    // m over the rails about which bodies lean

template <class T>
struct Slots {
    struct Slot {
        T value;
        u32 generation = 1;
        bool used = false;
    };
    std::vector<Slot> all;
    std::vector<u32> free;

    template <class Handle>
    Handle add(T value) {
        u32 k = static_cast<u32>(all.size());
        if (free.empty()) {
            all.emplace_back();
        } else {
            k = free.back();
            free.pop_back();
        }
        all[k].value = std::move(value);
        all[k].used = true;
        return Handle{k, all[k].generation};
    }
    template <class Handle>
    [[nodiscard]] bool has(const Handle& h) const {
        return h.index < all.size() && all[h.index].used && all[h.index].generation == h.generation;
    }
    void remove(u32 k) {
        all[k].used = false;
        ++all[k].generation;
        all[k].value = T{};
        free.push_back(k);
    }
    template <class Handle>
    [[nodiscard]] Handle handle(u32 k) const {
        return k < all.size() && all[k].used ? Handle{k, all[k].generation} : Handle{};
    }
    [[nodiscard]] T& operator[](u32 k) { return all[k].value; }
    [[nodiscard]] const T& operator[](u32 k) const { return all[k].value; }
};

/// Where the rails lead at one end of a track.
struct Joint {
    u32 track = kNone; ///< another one's end ...
    bool end = false;
    u32 rail = kNone;  ///< ... or a switch
    i32 branch = -1;   ///< of the switch; -1 = its stem
};

struct Track {
    TrackDesc desc;
    RailTable table;
    std::array<Joint, 2> joints; ///< at the start and the end
    glm::vec3 low{0.f}, high{0.f};
};

struct Switch {
    std::string name;
    TrackTip stem;
    std::vector<TrackTip> branches;
    u32 set = 0;
    bool occupied = false;
};

/// A place, and which way one looks from it.
struct Spot {
    u32 track = kNone;
    f64 s = 0.0;
    bool ahead = true;
};

struct Pose {
    glm::vec3 position{0.f};
    glm::quat rotation{1.f, 0.f, 0.f, 0.f};
};

struct Chain;

struct Car {
    RailCarDesc desc;
    RailInput input;
    BodyHandle body;
    Spot at;
    Chain* chain = nullptr;  ///< null: off the rails
    bool facing = true;      ///< the way its chain goes
    std::array<bool, 2> apart{true, true}; ///< front, rear: may couple by itself

    f64 v = 0.0;             ///< the way it faces
    f32 acceleration = 0.f;
    f32 push = 0.f;          ///< N, addForce
    f32 knock = 0.f;         ///< m/s, by obstacles
    f32 pipe = 1.f;          ///< what the brake line asks for here ...
    f32 brake = 1.f;         ///< ... and how hard the brakes press
    f32 throttle = 0.f;      ///< with its sign, the way it faces
    f32 force = 0.f;
    f32 slip = 0.f;
    std::array<f32, 2> pull{0.f, 0.f};
    f32 grade = 0.f, side = 0.f, bend = 0.f;
    f32 crest = 9.81f;       ///< m/s² that press it on the rails
    std::array<f64, 2> angle{0.0, 0.0}; ///< of the wheels: before the last step, and now

    f32 lean = 0.f, leanSpeed = 0.f, bounce = 0.f, bounceSpeed = 0.f;
    std::array<Pose, 2> pose;
    std::array<std::vector<Pose>, 2> bogies;
};

struct Link {
    f64 gap = 0.0; ///< m more than the cars' lengths
    bool coupled = true;
    f64 pull = 0.0;
};

struct Chain {
    std::vector<u32> cars; ///< front to rear
    std::vector<Link> links;
    u32 driver = kNone;
    f32 hold = 1.f;        ///< brakes while nobody drives
    bool emergency = false;
    bool sand = false;
    std::array<f64, 2> room{kLook, kLook}; ///< of rails ahead of its front and behind its rear
};

glm::mat3 frame(const glm::vec3& direction, const glm::vec3& up) { return {glm::cross(direction, up), up, direction}; }

Pose mix(const Pose& a, const Pose& b, f32 t) { return {glm::mix(a.position, b.position, t), glm::slerp(a.rotation, b.rotation, t)}; }

BodyPose asBody(const Pose& p) { return {p.position, p.rotation}; }

} // namespace

struct Railway::Impl {
    Physics* physics = nullptr;
    const RailwaySettings* settings = nullptr;
    Slots<Track> tracks;
    Slots<Switch> switches;
    Slots<Car> cars;
    std::vector<std::unique_ptr<Chain>> chains;
    std::unordered_map<u32, u32> bodies; ///< index of the body -> car
    std::vector<RailEvent> events;
    usize told = 0;

    [[nodiscard]] glm::vec3 gravity() const { return physics ? physics->gravity() : settings->gravity; }

    // -- The network --------------------------------------------------------------------

    /// Over the end of a track. False at a dead end.
    bool cross(Spot& p, bool force, std::vector<u32>* crossed) {
        const bool end = p.ahead;
        const Joint& j = tracks[p.track].joints[end ? 1 : 0];
        if (tracks[p.track].desc.loop) {
            p.s = end ? 0.0 : tracks[p.track].table.length;
            return true;
        }
        u32 track = j.track;
        bool enter = j.end;
        if (j.rail != kNone) {
            Switch& w = switches[j.rail];
            const u32 mine = j.branch < 0 ? w.set : static_cast<u32>(j.branch);
            if (force && !w.occupied && mine != w.set) {
                w.set = mine;
                events.push_back({.kind = RailEventKind::SwitchForced, .car = {}, .other = {}, .rail = switches.handle<SwitchHandle>(j.rail), .body = {}});
            }
            if (crossed && mine == w.set) crossed->push_back(j.rail);
            const TrackTip to = j.branch < 0 ? w.branches[w.set] : w.stem;
            track = to.track.index;
            enter = to.end;
        }
        if (track == kNone) return false;
        p.track = track;
        p.s = enter ? tracks[track].table.length : 0.0;
        p.ahead = !enter;
        return true;
    }

    /// Go on by `distance`, below 0 backwards. Returns what is left of it at a dead end, where it stops.
    f64 walk(Spot& p, f64 distance, bool force = false, std::vector<u32>* crossed = nullptr) {
        const bool back = distance < 0.0;
        if (back) p.ahead = !p.ahead;
        f64 left = std::abs(distance);
        for (u32 guard = 0; left > 0.0 && guard < 10000; ++guard) {
            const f64 room = p.ahead ? tracks[p.track].table.length - p.s : p.s;
            if (left <= room) {
                p.s += p.ahead ? left : -left;
                left = 0.0;
                break;
            }
            left -= room;
            p.s = p.ahead ? tracks[p.track].table.length : 0.0;
            if (!cross(p, force, crossed)) break;
        }
        if (back) p.ahead = !p.ahead;
        return left;
    }

    /// The rails at a place, seen the way the spot looks.
    [[nodiscard]] TrackSample look(const Spot& p, f64 beyond = 0.0) const {
        TrackSample o = tracks[p.track].table.at(p.s + (p.ahead ? beyond : -beyond));
        if (!p.ahead) o.direction = -o.direction;
        return o;
    }

    [[nodiscard]] TrackSample ahead(const Car& c, f64 distance) {
        Spot p = c.at;
        const f64 left = walk(p, distance);
        TrackSample o = look(p);
        if (left > 0.0) o.position += o.direction * static_cast<f32>(distance < 0.0 ? -left : left);
        return o;
    }

    [[nodiscard]] Joint* joint(const TrackTip& tip) { return tracks.has(tip.track) ? &tracks[tip.track.index].joints[tip.end ? 1 : 0] : nullptr; }

    void loosen(const TrackTip& tip) {
        Joint* j = joint(tip);
        if (!j) return;
        if (j->rail != kNone) {
            dropSwitch(j->rail);
        } else if (j->track != kNone) {
            Joint& other = tracks[j->track].joints[j->end ? 1 : 0];
            other = {};
            *j = {};
        }
    }

    void dropSwitch(u32 k) {
        const Switch w = switches[k];
        if (Joint* j = joint(w.stem)) *j = {};
        for (const TrackTip& b : w.branches) {
            if (Joint* j = joint(b)) *j = {};
        }
        switches.remove(k);
    }

    [[nodiscard]] TrackSample tip(const TrackTip& t) const {
        const RailTable& table = tracks[t.track.index].table;
        TrackSample o = table.at(t.end ? table.length : 0.0);
        if (!t.end) o.direction = -o.direction;
        return o;
    }

    [[nodiscard]] bool fits(const TrackTip& a, const TrackTip& b) const {
        if (!tracks.has(a.track) || !tracks.has(b.track) || a == b) return false;
        if (tracks[a.track.index].desc.loop || tracks[b.track.index].desc.loop) return false;
        const TrackSample x = tip(a), y = tip(b);
        return glm::distance(x.position, y.position) < 0.5f && glm::dot(x.direction, y.direction) < -0.985f;
    }

    // -- Trains -------------------------------------------------------------------------

    [[nodiscard]] static usize placeOf(const Chain& c, u32 car) { return static_cast<usize>(std::find(c.cars.begin(), c.cars.end(), car) - c.cars.begin()); }

    void reverse(Chain& c) {
        std::reverse(c.cars.begin(), c.cars.end());
        std::reverse(c.links.begin(), c.links.end());
        std::swap(c.room[0], c.room[1]);
        for (const u32 k : c.cars) cars[k].facing = !cars[k].facing;
    }

    void forget(const Chain* c) {
        std::erase_if(chains, [&](const std::unique_ptr<Chain>& p) { return p.get() == c; });
    }

    Chain& alone(u32 car) {
        Chain& c = *chains.emplace_back(std::make_unique<Chain>());
        c.cars.push_back(car);
        cars[car].chain = &c;
        cars[car].facing = true;
        return c;
    }

    /// `b` is appended behind `a`: its cars become a's.
    void append(Chain& a, Chain& b, const Link& link) {
        a.links.push_back(link);
        a.links.insert(a.links.end(), b.links.begin(), b.links.end());
        for (const u32 k : b.cars) cars[k].chain = &a;
        a.cars.insert(a.cars.end(), b.cars.begin(), b.cars.end());
        if (a.driver == kNone) a.driver = b.driver;
        a.hold = std::max(a.hold, b.hold);
        a.room[1] = b.room[1];
        forget(&b);
    }

    /// Cut before car number `at` of the chain. Returns the rear part.
    Chain& cut(Chain& a, usize at) {
        Chain& b = *chains.emplace_back(std::make_unique<Chain>());
        b.cars.assign(a.cars.begin() + static_cast<std::ptrdiff_t>(at), a.cars.end());
        b.links.assign(a.links.begin() + static_cast<std::ptrdiff_t>(at), a.links.end());
        a.cars.resize(at);
        a.links.resize(at - 1);
        for (const u32 k : b.cars) cars[k].chain = &b;
        b.hold = a.hold;
        b.emergency = a.emergency;
        b.room[1] = a.room[1];
        a.room[1] = kLook;
        if (a.driver != kNone && cars[a.driver].chain == &b) std::swap(a.driver, b.driver);
        const Car &last = cars[a.cars.back()], &first = cars[b.cars.front()];
        const f32 line = std::max(last.pipe, first.pipe);
        if (a.driver == kNone) a.hold = std::max(a.hold, line);
        if (b.driver == kNone) b.hold = std::max(b.hold, line);
        return b;
    }

    /// Out of its train, off the rails.
    void takeOut(u32 car, bool emergency) {
        Car& c = cars[car];
        Chain* chain = c.chain;
        if (!chain) return;
        const usize k = placeOf(*chain, car);
        if (k + 1 < chain->cars.size()) {
            Chain& rear = cut(*chain, k + 1);
            rear.emergency |= emergency;
        }
        if (k > 0) {
            chain->emergency |= emergency;
            chain = &cut(*chain, k);
        }
        forget(chain);
        c.chain = nullptr;
    }

    void tell(RailEventKind kind, u32 car, u32 other, const glm::vec3& at, f32 speed) {
        RailEvent e;
        e.kind = kind;
        e.car = cars.handle<RailCarHandle>(car);
        e.other = cars.handle<RailCarHandle>(other);
        e.position = at;
        e.speed = speed;
        events.push_back(e);
    }

    [[nodiscard]] bool mayDerail(const Car& c) const {
        return settings->derail && !c.desc.clamped && physics && physics->valid(c.body);
    }

    void derail(u32 car) {
        Car& c = cars[car];
        if (!c.chain) return;
        const TrackSample here = ahead(c, 0.0);
        const f32 v = static_cast<f32>(c.v);
        takeOut(car, true);
        tell(RailEventKind::Derailed, car, kNone, c.pose[1].position, std::abs(v));
        c.force = 0.f;
        c.throttle = 0.f;
        c.pull = {0.f, 0.f};
        if (!physics || !physics->valid(c.body)) {
            c.v = 0.0;
            return;
        }
        physics->setType(c.body, BodyType::Dynamic);
        physics->setVelocity(c.body, here.direction * v);
        // It goes on as it was turning, and leans over its outer rail.
        physics->setAngularVelocity(c.body, glm::cross(here.direction, here.curvature) * v - here.direction * std::clamp(0.12f * c.side, -1.f, 1.f));
    }

    // -- One step -----------------------------------------------------------------------

    void hearBlows() {
        if (!physics) return;
        for (const Blow& b : physics->blows()) {
            const auto it = bodies.find(b.body.index);
            if (it == bodies.end() || !(cars[it->second].body == b.body)) continue;
            Car& c = cars[it->second];
            if (!c.chain || b.speed <= 0.f) continue;
            const glm::vec3 forward = c.pose[1].rotation * c.desc.forward;
            const f32 taken = glm::dot(b.normal, forward) * b.impulse() / c.desc.mass;
            c.knock += taken;
            // Its own kind, off the rails, is heavy; most else is only pushed aside.
            if (b.speed > 1.f) {
                RailEvent e;
                e.kind = RailEventKind::Obstacle;
                e.car = cars.handle<RailCarHandle>(it->second);
                e.body = b.other;
                e.position = b.position;
                e.speed = b.speed;
                events.push_back(e);
            }
        }
    }

    [[nodiscard]] f32 grip(const Car& c, bool sand) const {
        const f32 mu = sand ? std::max(settings->adhesion, std::min(settings->adhesion + 0.12f, 0.3f)) : settings->adhesion;
        return std::max(mu, 0.f) * c.desc.mass * std::max(c.crest, 0.f);
    }

    /// What the engines and brakes of a train do in this step.
    void command(Chain& t, f32 dt) {
        if (t.driver != kNone && !cars[t.driver].input.on) {
            t.hold = std::max(cars[t.driver].pipe, 0.f); // as he left it
            if (std::abs(cars[t.driver].v) < 0.5) t.hold = 1.f;
            t.driver = kNone;
        }
        for (usize k = 0; k < t.cars.size() && t.driver == kNone; ++k) {
            if (cars[t.cars[k]].input.on) t.driver = t.cars[k];
        }
        f32 throttle = 0.f, line = t.hold, own = 0.f; // throttle: along the chain
        bool sand = false;
        if (t.driver != kNone) {
            const Car& d = cars[t.driver];
            const f32 way = d.facing ? 1.f : -1.f;
            const RailInput& in = d.input;
            throttle = std::clamp(in.throttle, -1.f, 1.f) * way;
            line = std::clamp(in.brake, 0.f, 1.f);
            own = std::clamp(in.engineBrake, 0.f, 1.f);
            sand = in.sand;
            const bool wants = std::abs(in.throttle) > 0.f || (in.speed && *in.speed != 0.f);
            if (in.emergency) t.emergency = true;
            else if (t.emergency && std::abs(d.v) < 0.1 && wants) t.emergency = false;
            if (in.speed && !t.emergency) {
                // How much it takes to gain that speed, over what the slope and the air take.
                f32 mass = 0.f, against = 0.f, most = 0.f, brakes = 0.f;
                const f32 v = static_cast<f32>(d.v) * way, want = *in.speed * way, g = glm::length(gravity());
                for (const u32 k : t.cars) {
                    const Car& c = cars[k];
                    const f32 dir = c.facing ? 1.f : -1.f;
                    mass += c.desc.mass;
                    against += c.desc.mass * g * c.grade * dir + (c.desc.drag * v * std::abs(v)) + std::copysign(c.desc.rolling * c.desc.mass * g, want);
                    if (c.desc.force > 0.f) most += std::min(c.desc.force, c.desc.power > 0.f ? c.desc.power / std::max(std::abs(v), 0.1f) : c.desc.force);
                    brakes += c.desc.brake * c.desc.mass;
                }
                const f32 need = mass * std::clamp(0.6f * (want - v), -0.8f, 0.8f) + against;
                const bool stops = want == 0.f;
                const f32 going = std::abs(v) > 0.1f ? std::copysign(1.f, v) : std::copysign(1.f, stops ? 1.f : want);
                if (!stops && need * going >= 0.f && most > 0.f) throttle = std::clamp(need / most, -1.f, 1.f);
                else if (stops && std::abs(v) < 0.3f) line = 1.f;
                else line = std::max(line, std::clamp(-need * going / std::max(brakes, 1.f), 0.f, 1.f));
            }
        }
        if (t.emergency) {
            throttle = 0.f;
            line = 1.3f;
        }
        // The brake line, from the driver outward.
        const usize n = t.cars.size(), from = t.driver == kNone ? 0 : placeOf(t, t.driver);
        const auto pass = [&](usize at, f32 value) {
            Car& c = cars[t.cars[at]];
            const f32 share = t.driver == kNone || t.emergency || !(c.desc.brakeDelay > 0.f) ? 1.f : 1.f - std::exp(-dt / c.desc.brakeDelay);
            c.pipe += (value - c.pipe) * share;
        };
        cars[t.cars[from]].pipe = line;
        for (usize k = from + 1; k < n; ++k) pass(k, cars[t.cars[k - 1]].pipe);
        for (usize k = from; k-- > 0;) pass(k, cars[t.cars[k + 1]].pipe);

        for (const u32 k : t.cars) {
            Car& c = cars[k];
            const f32 dir = c.facing ? 1.f : -1.f;
            const bool engine = c.desc.force > 0.f;
            const f32 target = std::max(c.pipe, engine ? own : 0.f), rate = dt / std::max(c.desc.brakeTime, 0.01f);
            c.brake += std::clamp(target - c.brake, -rate, rate);
            const f32 asked = engine ? throttle * dir : 0.f, turn = dt / std::max(c.desc.throttleTime, 0.01f);
            // Letting go is quicker than pulling away.
            const f32 quick = std::abs(asked) < std::abs(c.throttle) || asked * c.throttle < 0.f ? 3.f * turn : turn;
            c.throttle += std::clamp(asked - c.throttle, -quick, quick);
        }
        t.sand = sand;
    }

    struct Work { ///< of the solver, along the chain
        std::vector<f64> v, before, ahead, friction, a, b, c, d;
    } work;

    void solve(Chain& t, f32 dt) {
        const usize n = t.cars.size();
        Work& w = work;
        w.v.resize(n);
        w.ahead.resize(n);
        w.friction.resize(n);
        w.a.resize(n);
        w.b.resize(n);
        w.c.resize(n);
        w.d.resize(n);
        const f64 g = glm::length(gravity());
        const f64 h = static_cast<f64>(dt) / kSubsteps;
        for (usize k = 0; k < n; ++k) {
            Car& c = cars[t.cars[k]];
            const f32 dir = c.facing ? 1.f : -1.f;
            c.v += c.knock;
            c.knock = 0.f;
            w.v[k] = c.v * dir;
        }
        w.before = w.v;
        for (u32 sub = 0; sub < kSubsteps; ++sub) {
            // What pushes each car, and what only holds it back.
            for (usize k = 0; k < n; ++k) {
                Car& c = cars[t.cars[k]];
                const RailCarDesc& d = c.desc;
                const f32 dir = c.facing ? 1.f : -1.f, m = d.mass;
                const f32 v = static_cast<f32>(w.v[k]) * dir, speed = std::abs(v), limit = grip(c, t.sand);
                f32 drive = 0.f;
                if (d.force > 0.f && c.throttle != 0.f) {
                    f32 most = d.force;
                    if (d.power > 0.f) most = std::min(most, d.power / std::max(speed, 0.1f));
                    if (v * c.throttle > 0.f) most *= std::clamp((d.maxSpeed - speed) / std::max(0.03f * d.maxSpeed, 0.1f), 0.f, 1.f);
                    drive = most * c.throttle;
                }
                f32 brake = d.brake * m * std::max(c.brake, 0.f);
                const f32 holds = std::max(limit * std::clamp(d.driven, 0.f, 1.f), 0.f);
                if (settings->antiSlip) {
                    drive = std::clamp(drive, -holds, holds);
                    brake = std::min(brake, limit);
                    c.slip = 0.f;
                } else if (std::abs(drive) > (c.slip * drive > 0.f ? 0.75f * holds : holds)) {
                    const f32 way = std::copysign(1.f, drive);
                    c.slip = way * std::min(std::max(c.slip * way, 0.f) + static_cast<f32>(h) * (std::abs(drive) - 0.7f * holds) / (0.1f * m), 15.f);
                    drive = way * 0.7f * holds;
                } else if (brake > (c.slip * v < 0.f ? 0.75f * limit : limit) && speed > 0.3f) {
                    c.slip = -std::copysign(std::min(std::abs(c.slip) + static_cast<f32>(h) * 12.f, speed), v); // up to locked
                    brake = 0.7f * limit;
                } else {
                    c.slip -= std::copysign(std::min(std::abs(c.slip), static_cast<f32>(h) * 15.f), c.slip);
                }
                c.force = drive;
                w.ahead[k] = static_cast<f64>((drive + c.push) * dir) - static_cast<f64>(m) * g * static_cast<f64>(c.grade * dir) -
                             static_cast<f64>(d.drag) * w.v[k] * std::abs(w.v[k]);
                // Tight curves scrub the flanges.
                w.friction[k] = static_cast<f64>(brake + m * static_cast<f32>(g) * (d.rolling + 0.3f * std::min(std::abs(c.bend), 0.05f)));
            }
            const auto reduced = [&](usize k) {
                const f64 x = cars[t.cars[k]].desc.mass, y = cars[t.cars[k + 1]].desc.mass;
                return x * y / (x + y);
            };
            // Coupled cars whose friction holds all of them stay where they are.
            const auto stop = [&](usize at) { return t.room[at] < 0.0 ? kStiff * t.room[at] : 0.0; }; // the buffers push back
            for (usize k = 0; k < n; ++k) {
                f64 pushed = k == 0 ? stop(0) : 0.0, held = 0.0;
                bool slow = true;
                usize last = k;
                for (;; ++last) {
                    pushed += w.ahead[last];
                    held += w.friction[last];
                    slow &= std::abs(w.v[last]) < static_cast<f64>(kStill);
                    if (last + 1 >= n || !t.links[last].coupled) break;
                }
                if (last + 1 == n) pushed -= stop(1);
                if (k > 0) pushed += std::max(-t.links[k - 1].gap, 0.0) * -kStiff;
                if (last + 1 < n) pushed -= std::max(-t.links[last].gap, 0.0) * -kStiff;
                const bool rests = slow && std::abs(pushed) <= held;
                for (usize j = k; j <= last; ++j) {
                    const f64 m = cars[t.cars[j]].desc.mass;
                    if (rests) {
                        w.a[j] = w.c[j] = w.d[j] = 0.0;
                        w.b[j] = 1.0;
                        w.v[j] = 0.0;
                        w.friction[j] = -1.0; // a mark: it rests
                    } else {
                        w.a[j] = w.c[j] = 0.0;
                        w.b[j] = m + h * w.friction[j] / std::max(std::abs(w.v[j]), static_cast<f64>(kStill));
                        w.d[j] = m * w.v[j] + h * w.ahead[j];
                    }
                }
                k = last;
            }
            // Couplers and buffers as springs, solved together: no train is too long or too heavy for it.
            struct Spring {
                f64 rest, k, c;
            };
            const auto spring = [&](usize k) {
                const Link& l = t.links[k];
                const f64 next = l.gap + h * (w.v[k] - w.v[k + 1]);
                const f64 slack = 0.5 * static_cast<f64>(cars[t.cars[k]].desc.slack + cars[t.cars[k + 1]].desc.slack);
                const f64 damp = 2.0 * kDamping * std::sqrt(kStiff * reduced(k));
                if (l.coupled && next > slack) return Spring{slack, kStiff, damp};
                if (next < 0.0) return Spring{0.0, kStiff, damp};
                return Spring{0.0, 0.0, 0.0};
            };
            for (usize k = 0; k + 1 < n; ++k) {
                const Spring s = spring(k);
                if (s.k == 0.0) continue;
                const f64 both = h * s.c + h * h * s.k, now = h * s.k * (t.links[k].gap - s.rest);
                if (w.friction[k] >= 0.0) {
                    w.b[k] += both;
                    w.c[k] -= both;
                    w.d[k] -= now;
                }
                if (w.friction[k + 1] >= 0.0) {
                    w.b[k + 1] += both;
                    w.a[k + 1] -= both;
                    w.d[k + 1] += now;
                }
            }
            const auto buffers = [&](usize at, usize k, f64 way) {
                if (w.friction[k] < 0.0 || t.room[at] - h * way * w.v[k] >= 0.0) return;
                const f64 damp = 2.0 * std::sqrt(kStiff * static_cast<f64>(cars[t.cars[k]].desc.mass));
                w.b[k] += h * damp + h * h * kStiff;
                w.d[k] += h * way * kStiff * t.room[at];
            };
            buffers(0, 0, 1.0);
            buffers(1, n - 1, -1.0);
            std::vector<f64>& v = w.v;
            for (usize k = 1; k < n; ++k) {
                const f64 f = w.a[k] / w.b[k - 1];
                w.b[k] -= f * w.c[k - 1];
                w.d[k] -= f * w.d[k - 1];
            }
            // The springs as they were found, before the speeds change.
            std::vector<f64>& old = w.ahead;
            old = v;
            v[n - 1] = w.d[n - 1] / w.b[n - 1];
            for (usize k = n - 1; k-- > 0;) v[k] = (w.d[k] - w.c[k] * v[k + 1]) / w.b[k];
            std::swap(v, old);
            for (usize k = 0; k + 1 < n; ++k) {
                const Spring s = spring(k);
                Link& l = t.links[k];
                const f64 apart = old[k] - old[k + 1];
                l.pull = s.k * (l.gap + h * apart - s.rest) + s.c * apart;
                l.gap += h * apart;
            }
            std::swap(v, old);
            t.room[0] -= h * v[0];
            t.room[1] += h * v[n - 1];
            for (usize k = 0; k < n; ++k) {
                Car& c = cars[t.cars[k]];
                const f64 dir = c.facing ? 1.0 : -1.0;
                const f64 left = walk(c.at, h * v[k] * dir);
                if (left > 0.0) v[k] = 0.0; // the end of the rails, right under it
                c.v = v[k] * dir;
                c.angle[1] += h * (c.v + static_cast<f64>(c.slip)) / static_cast<f64>(std::max(c.desc.wheelRadius, 0.01f));
            }
        }
        for (usize k = 0; k < n; ++k) {
            Car& c = cars[t.cars[k]];
            const f32 dir = c.facing ? 1.f : -1.f;
            c.acceleration = static_cast<f32>(w.v[k] - w.before[k]) * dir / dt;
            c.push = 0.f;
            const f32 front = k > 0 ? static_cast<f32>(t.links[k - 1].pull) : 0.f, rear = k + 1 < n ? static_cast<f32>(t.links[k].pull) : 0.f;
            c.pull = c.facing ? std::array{front, rear} : std::array{rear, front};
        }
    }

    /// The face of the first or last car of a chain, looking away from it.
    struct Face {
        Chain* chain = nullptr;
        bool front = true;
        u32 car = kNone;
        Spot at;
    };

    [[nodiscard]] Face face(Chain& t, bool front) {
        Face f{&t, front, front ? t.cars.front() : t.cars.back(), {}};
        const Car& c = cars[f.car];
        f.at = c.at;
        const bool ahead = c.facing == front; // the way the car faces
        walk(f.at, (ahead ? 0.5 : -0.5) * static_cast<f64>(c.desc.length));
        if (!ahead) f.at.ahead = !f.at.ahead;
        return f;
    }

    /// Another train's face that looks at this one, from 2 m behind it to `reach` before it.
    [[nodiscard]] std::optional<std::pair<usize, f64>> meet(const Face& f, const std::vector<Face>& all, f64 reach) {
        Spot p = f.at;
        constexpr f64 kBack = 2.0;
        f64 done = -(kBack - walk(p, -kBack));
        std::optional<std::pair<usize, f64>> best;
        for (u32 guard = 0; guard < 1000; ++guard) {
            const f64 length = tracks[p.track].table.length;
            const f64 room = p.ahead ? length - p.s : p.s, far_ = std::min(room, reach - done);
            for (usize k = 0; k < all.size(); ++k) {
                const Face& o = all[k];
                if (o.chain == f.chain || o.at.track != p.track || o.at.ahead == p.ahead) continue;
                const f64 way = p.ahead ? o.at.s - p.s : p.s - o.at.s;
                if (way < 0.0 || way > far_) continue;
                if (!best || done + way < best->second) best = std::pair{k, done + way};
            }
            done += far_;
            if (best || done >= reach) break;
            p.s = p.ahead ? length : 0.0;
            if (!cross(p, false, nullptr)) break;
        }
        return best;
    }

    [[nodiscard]] glm::vec3 pointOf(const Face& f) const { return look(f.at).position; }

    /// Trains that have come together become one chain, coupled or only touching.
    void meetOthers(f32 dt) {
        for (u32 round = 0; round < 64; ++round) {
            std::vector<Face> all;
            for (const auto& t : chains) {
                all.push_back(face(*t, true));
                all.push_back(face(*t, false));
            }
            bool joined = false;
            for (usize k = 0; k < all.size() && !joined; ++k) {
                const Face f = all[k];
                const Car& mine = cars[f.car];
                const f64 out = (mine.facing == f.front ? 1.0 : -1.0) * mine.v;
                const auto found = meet(f, all, 0.6);
                bool& apart = cars[f.car].apart[mine.facing == f.front ? 0 : 1];
                if (!found) {
                    apart = true;
                    continue;
                }
                const Face o = all[found->first];
                const f64 gap = found->second;
                const Car& other = cars[o.car];
                const f64 speed = out + (other.facing == o.front ? 1.0 : -1.0) * other.v; // at which they close
                if (gap > std::max(speed, 0.0) * static_cast<f64>(dt) || (gap > 0.0 && speed <= 0.0)) continue;
                const bool ready = apart && cars[o.car].apart[other.facing == o.front ? 0 : 1];
                const f32 met = static_cast<f32>(speed);
                const u32 a = f.car, b = o.car;
                const glm::vec3 at = pointOf(f);
                if (!f.front) {
                    if (!o.front) reverse(*o.chain);
                } else {
                    reverse(*f.chain);
                    if (!o.front) reverse(*o.chain);
                }
                const bool couples = ready && mine.desc.autoCouple && other.desc.autoCouple && met <= settings->coupleSpeed;
                append(*f.chain, *o.chain, {.gap = gap, .coupled = couples});
                joined = true;
                if (met > settings->crashSpeed) {
                    tell(RailEventKind::Collided, a, b, at, met);
                    for (const u32 c : {a, b}) {
                        if (mayDerail(cars[c])) derail(c);
                    }
                } else if (couples) {
                    tell(RailEventKind::Coupled, a, b, at, met);
                } else if (met > 0.1f) {
                    tell(RailEventKind::Bumped, a, b, at, met);
                }
            }
            if (!joined) break;
        }
    }

    /// What comes apart: broken couplers, and cars that only touched.
    void part() {
        for (usize k = 0; k < chains.size(); ++k) {
            Chain& t = *chains[k];
            for (usize j = 0; j < t.links.size(); ++j) {
                const Link l = t.links[j];
                const u32 a = t.cars[j], b = t.cars[j + 1];
                const bool broke = l.coupled && l.pull > static_cast<f64>(std::min(cars[a].desc.strength, cars[b].desc.strength));
                if (!broke && !(!l.coupled && l.gap > static_cast<f64>(kApart))) continue;
                Chain& rear = cut(t, j + 1); // which gets its turn, too
                if (!broke) break;
                t.emergency = rear.emergency = true;
                for (const u32 c : {a, b}) cars[c].apart = {false, false};
                tell(RailEventKind::CouplerBroke, a, b, 0.5f * (cars[a].pose[1].position + cars[b].pose[1].position), std::abs(static_cast<f32>(cars[a].v)));
                break;
            }
        }
    }

    /// The end of the line, for each end of a train.
    void ends() {
        std::vector<u32> off;
        for (const auto& t : chains) {
            for (const bool front : {true, false}) {
                const Face f = face(*t, front);
                const Car& c = cars[f.car];
                // Its face stops at the end, so how far it is beyond shows only in what is left of the way.
                Spot p = c.at;
                const f64 half = 0.5 * static_cast<f64>(c.desc.length), sign = c.facing == front ? 1.0 : -1.0;
                const f64 left = walk(p, sign * (half + kLook));
                const bool open = tracks[p.track].desc.stop == TrackStop::Open && mayDerail(c);
                const f64 room = kLook - left, before = std::exchange(t->room[front ? 0 : 1], open ? kLook : room);
                if (left <= 0.0 || room > 0.0) continue;
                const f32 out = static_cast<f32>(sign * c.v);
                if (open ? out > 0.05f : out > settings->bufferSpeed) {
                    if (!open && before > 0.0) tell(RailEventKind::Collided, f.car, kNone, pointOf(f), out);
                    if (mayDerail(c)) off.push_back(f.car);
                } else if (before > 0.0 && out > 0.1f) {
                    tell(RailEventKind::Bumped, f.car, kNone, pointOf(f), out);
                }
            }
        }
        for (const u32 k : off) derail(k);
    }

    /// Which switches trains stand on. Those that come from another branch push them over.
    void occupy() {
        for (auto& s : switches.all) s.value.occupied = false;
        std::vector<u32> crossed;
        // First those that were set right, then the others.
        for (const bool force : {false, true}) {
            for (u32 k = 0; k < cars.all.size(); ++k) {
                Car& c = cars[k];
                if (!cars.all[k].used || !c.chain) continue;
                for (const f64 way : {0.5, -0.5}) {
                    Spot p = c.at;
                    const usize before = events.size();
                    walk(p, way * static_cast<f64>(c.desc.length), force, &crossed);
                    for (usize e = before; e < events.size(); ++e) {
                        events[e].car = cars.handle<RailCarHandle>(k);
                        events[e].position = tip(switches[events[e].rail.index].stem).position;
                        events[e].speed = std::abs(static_cast<f32>(c.v));
                    }
                }
                for (const u32 s : crossed) switches[s].occupied = true;
                crossed.clear();
            }
        }
    }

    /// The car on its rails: its body, its bogies, how it leans, and what it feels.
    void settle(Car& c, f32 dt, bool start) {
        const RailCarDesc& d = c.desc;
        const f32 first = d.bogies.front(), last = d.bogies.back();
        const TrackSample here = ahead(c, static_cast<f64>(-d.middle));
        glm::vec3 position = here.position, forward = here.direction, up = here.up;
        std::vector<TrackSample> stands;
        for (const f32 b : d.bogies) stands.push_back(ahead(c, static_cast<f64>(b - d.middle)));
        if (first - last > 0.2f) {
            const TrackSample &f = stands.front(), &r = stands.back();
            const glm::vec3 way = f.position - r.position;
            forward = glm::normalize(way);
            up = glm::mix(r.up, f.up, 0.5f);
            up = glm::normalize(up - forward * glm::dot(up, forward));
            position = r.position + way * (-last / (first - last));
        } else {
            position = stands.front().position - forward * first;
        }
        const f32 v = static_cast<f32>(c.v);
        const glm::vec3 right = glm::cross(forward, up), g = gravity();
        const glm::vec3 felt = v * v * here.curvature - g; // what holds a passenger in the seat
        const f32 weight = glm::length(g);
        c.side = -glm::dot(felt, right);
        c.crest = glm::dot(felt, up);
        const glm::vec3 down = weight > 0.f ? g / weight : glm::vec3(0.f, -1.f, 0.f);
        c.grade = -glm::dot(forward, down);
        c.bend = glm::length(here.curvature);
        if (c.bend < 1e-5f) c.bend = 0.f;

        // Springs: it leans out of the curve, and rocks by the unevenness of the track.
        const f32 rough = tracks[c.at.track].desc.roughness * std::min(std::abs(v) / 15.f, 1.5f), s = static_cast<f32>(c.at.s);
        const f32 rock = rough * 0.004f * (std::sin(0.41f * s) + 0.7f * std::sin(0.23f * s + 1.7f) + 0.5f * std::sin(0.97f * s + 0.4f));
        const f32 hop = rough * 0.004f * (std::sin(0.53f * s + 0.9f) + 0.6f * std::sin(1.13f * s));
        const f32 wanted = std::clamp(d.sway * (0.02f * -c.side + rock), -0.12f, 0.12f);
        const f32 omega = glm::two_pi<f32>() * std::max(d.swayFrequency, 0.05f);
        if (start) {
            c.lean = wanted;
            c.leanSpeed = c.bounce = c.bounceSpeed = 0.f;
        } else {
            constexpr u32 kParts = 4;
            const f32 h = dt / kParts;
            for (u32 k = 0; k < kParts; ++k) {
                c.leanSpeed = (c.leanSpeed + h * omega * omega * (wanted - c.lean)) / (1.f + 2.f * 0.25f * omega * h + omega * omega * h * h);
                c.lean += h * c.leanSpeed;
                const f32 fast = 1.4f * omega;
                c.bounceSpeed = (c.bounceSpeed + h * fast * fast * (d.sway * hop - c.bounce)) / (1.f + 2.f * 0.25f * fast * h + fast * fast * h * h);
                c.bounce += h * c.bounceSpeed;
            }
        }
        const f32 banked = d.tilt > 0.f ? std::clamp(-std::atan2(c.side, std::max(c.crest, 0.1f)), -d.tilt, d.tilt) : 0.f;
        // Above 0 leans to the right: into the curve by tilting, out of it on its springs.
        const f32 roll = banked * std::min(std::abs(v) / 15.f, 1.f) - c.lean;
        const glm::quat leaned = glm::angleAxis(roll, forward);
        const glm::vec3 hinge = position + up * kHinge;
        const glm::vec3 low = hinge - leaned * (up * (kHinge + d.rail)) + up * c.bounce;

        const glm::mat3 local = frame(d.forward, {0.f, 1.f, 0.f});
        const glm::quat rotation = glm::normalize(leaned * glm::quat_cast(frame(forward, up) * glm::transpose(local)));
        c.pose[1] = {low, rotation};
        c.bogies[1].resize(stands.size());
        const glm::quat back = glm::conjugate(rotation);
        for (usize k = 0; k < stands.size(); ++k) {
            const TrackSample& at = stands[k];
            c.bogies[1][k] = {back * (at.position - low), glm::normalize(back * glm::quat_cast(frame(at.direction, at.up) * glm::transpose(local)))};
        }
        if (start) {
            c.pose[0] = c.pose[1];
            c.bogies[0] = c.bogies[1];
            c.angle[0] = c.angle[1];
        }
    }

    void overturn() {
        std::vector<u32> off;
        for (u32 k = 0; k < cars.all.size(); ++k) {
            const Car& c = cars[k];
            if (!cars.all[k].used || !c.chain || !mayDerail(c)) continue;
            const f32 gauge = tracks[c.at.track].desc.gauge;
            // It tips over the outer rail, or takes off.
            if (std::abs(c.side) * c.desc.centerHeight > std::max(c.crest, 0.f) * 0.5f * gauge || std::abs(c.knock) > settings->derailBlow) off.push_back(k);
        }
        for (const u32 k : off) derail(k);
    }

    /// Trains on different tracks that come too close: crossings, and switches that were set wrong.
    void sideswipe() {
        struct Box {
            u32 car;
            glm::vec3 center, forward;
            f32 reach;
        };
        std::vector<Box> boxes;
        for (u32 k = 0; k < cars.all.size(); ++k) {
            const Car& c = cars[k];
            if (!cars.all[k].used || !c.chain) continue;
            const glm::vec3 forward = c.pose[1].rotation * c.desc.forward;
            boxes.push_back({k, c.pose[1].position + forward * c.desc.middle, forward, 0.5f * c.desc.length});
        }
        std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.center.x - a.reach < b.center.x - b.reach; });
        std::vector<std::pair<u32, u32>> hits;
        for (usize i = 0; i < boxes.size(); ++i) {
            const Box& a = boxes[i];
            for (usize j = i + 1; j < boxes.size() && boxes[j].center.x - boxes[j].reach < a.center.x + a.reach; ++j) {
                const Box& b = boxes[j];
                const Car &x = cars[a.car], &y = cars[b.car];
                const glm::vec3 way = b.center - a.center;
                if (x.chain == y.chain || std::abs(way.y) > 3.f || std::abs(way.z) > a.reach + b.reach) continue;
                if (std::abs(x.v) < 0.2 && std::abs(y.v) < 0.2) continue;
                // Boxes on the ground, a little smaller than the cars: those that follow each other do not count.
                const auto flat = [](glm::vec3 d) { return glm::normalize(glm::vec2(d.x, d.z)); };
                const glm::vec2 fa = flat(a.forward), fb = flat(b.forward), w(way.x, way.z);
                const f32 la = 0.46f * x.desc.length, lb = 0.46f * y.desc.length, wa = 0.45f * x.desc.width, wb = 0.45f * y.desc.width;
                const auto clear = [&](const glm::vec2& axis) {
                    const auto half = [&](const glm::vec2& f, f32 l, f32 s) { return l * std::abs(glm::dot(f, axis)) + s * std::abs(glm::dot(glm::vec2(-f.y, f.x), axis)); };
                    return std::abs(glm::dot(w, axis)) > half(fa, la, wa) + half(fb, lb, wb);
                };
                if (clear(fa) || clear(fb) || clear({-fa.y, fa.x}) || clear({-fb.y, fb.x})) continue;
                hits.push_back({a.car, b.car});
            }
        }
        for (const auto& [a, b] : hits) {
            Car &x = cars[a], &y = cars[b];
            if (!x.chain || !y.chain || x.chain == y.chain) continue;
            const glm::vec3 vx = x.pose[1].rotation * x.desc.forward * static_cast<f32>(x.v), vy = y.pose[1].rotation * y.desc.forward * static_cast<f32>(y.v);
            const f32 speed = glm::distance(vx, vy);
            tell(RailEventKind::Collided, a, b, 0.5f * (x.pose[1].position + y.pose[1].position), speed);
            const bool gone = speed > 2.f && (mayDerail(x) || mayDerail(y));
            for (const u32 k : {a, b}) {
                if (gone && mayDerail(cars[k])) derail(k);
                else if (cars[k].chain) halt(*cars[k].chain);
            }
        }
    }

    void halt(Chain& t) {
        for (const u32 k : t.cars) cars[k].v = 0.0;
        t.emergency = true;
    }

    void step(f32 dt) {
        events.erase(events.begin(), events.begin() + static_cast<std::ptrdiff_t>(told));
        hearBlows();
        for (u32 k = 0; k < cars.all.size(); ++k) {
            Car& c = cars[k];
            if (!cars.all[k].used) continue;
            c.pose[0] = c.pose[1];
            c.bogies[0] = c.bogies[1];
            c.angle[0] = c.angle[1];
        }
        overturn();
        for (const auto& t : chains) command(*t, dt);
        for (const auto& t : chains) solve(*t, dt);
        occupy();
        part();
        ends();
        meetOthers(dt);
        for (u32 k = 0; k < cars.all.size(); ++k) {
            Car& c = cars[k];
            if (!cars.all[k].used || !c.chain) continue;
            settle(c, dt, false);
        }
        sideswipe();
        for (u32 k = 0; k < cars.all.size(); ++k) {
            Car& c = cars[k];
            if (!cars.all[k].used) continue;
            if (c.chain) {
                if (physics) physics->moveTo(c.body, asBody(c.pose[1]));
            } else if (physics && physics->valid(c.body)) {
                const BodyPose p = physics->pose(c.body);
                c.pose[1] = {p.position, p.rotation};
                c.v = glm::dot(physics->velocity(c.body), p.rotation * c.desc.forward);
            }
        }
        told = events.size();
    }

    [[nodiscard]] Car* car(RailCarHandle h) { return cars.has(h) ? &cars[h.index] : nullptr; }

    /// Where a body or its drawing goes at once.
    void put(Car& c) {
        settle(c, 0.f, true);
        if (physics && physics->valid(c.body)) physics->setPose(c.body, asBody(c.pose[1]));
    }

    [[nodiscard]] bool spot(const RailPosition& p, Spot& o) const {
        if (!tracks.has(p.track) || !std::isfinite(p.distance)) return false;
        const f64 length = tracks[p.track.index].table.length;
        f64 s = p.distance;
        if (tracks[p.track.index].desc.loop) s = std::fmod(std::fmod(s, length) + length, length);
        o = {p.track.index, std::clamp(s, 0.0, length), p.ahead};
        return true;
    }

    /// A new or lifted car, on its own.
    void start(u32 k, const Spot& at) {
        Car& c = cars[k];
        c.at = at;
        c.v = 0.0;
        c.knock = c.push = c.throttle = c.force = c.slip = c.acceleration = 0.f;
        c.pipe = c.brake = 1.f;
        c.pull = {0.f, 0.f};
        c.apart = {true, true};
        // Not beyond the end of the rails.
        for (const f64 way : {0.5, -0.5}) {
            Spot p = c.at;
            const f64 left = walk(p, way * static_cast<f64>(c.desc.length));
            if (left > 0.0) walk(c.at, way > 0.0 ? -left : left);
        }
        alone(k);
        put(c);
    }
};

std::unique_ptr<Railway> Railway::create(Physics* physics) {
    auto impl = std::make_unique<Impl>();
    impl->physics = physics;
    return std::unique_ptr<Railway>(new Railway(std::move(impl)));
}

Railway::Railway(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) { impl_->settings = &settings; }

Railway::~Railway() = default;

// -- Tracks -----------------------------------------------------------------------------------

namespace {
void measure(Track& t) {
    t.low = glm::vec3(1e30f);
    t.high = glm::vec3(-1e30f);
    for (const TrackSample& s : t.table.samples) {
        t.low = glm::min(t.low, s.position);
        t.high = glm::max(t.high, s.position);
    }
}
} // namespace

Expected<TrackHandle> Railway::addTrack(const TrackDesc& desc) {
    auto table = layTrack(desc);
    if (!table) return tl::unexpected(table.error());
    Track t;
    t.desc = desc;
    t.table = std::move(*table);
    measure(t);
    return impl_->tracks.add<TrackHandle>(std::move(t));
}

void Railway::removeTrack(TrackHandle track) {
    Impl& d = *impl_;
    if (!d.tracks.has(track)) return;
    const f64 length = d.tracks[track.index].table.length;
    for (u32 k = 0; k < d.cars.all.size(); ++k) {
        const Car& c = d.cars[k];
        if (!d.cars.all[k].used || !c.chain) continue;
        bool on = c.at.track == track.index;
        for (const f64 way : {0.5, -0.5}) {
            Spot p = c.at;
            d.walk(p, way * static_cast<f64>(c.desc.length));
            on |= p.track == track.index || (length < static_cast<f64>(c.desc.length) && on);
        }
        if (on) d.derail(k);
    }
    d.loosen({track, false});
    d.loosen({track, true});
    d.tracks.remove(track.index);
}

bool Railway::valid(TrackHandle track) const { return impl_->tracks.has(track); }
f32 Railway::length(TrackHandle track) const { return valid(track) ? static_cast<f32>(impl_->tracks[track.index].table.length) : 0.f; }
const TrackDesc* Railway::description(TrackHandle track) const { return valid(track) ? &impl_->tracks[track.index].desc : nullptr; }

TrackHandle Railway::findTrack(std::string_view name) const {
    for (const TrackHandle t : tracks()) {
        if (impl_->tracks[t.index].desc.name == name) return t;
    }
    return {};
}

std::vector<TrackHandle> Railway::tracks() const {
    std::vector<TrackHandle> o;
    for (u32 k = 0; k < impl_->tracks.all.size(); ++k) {
        if (impl_->tracks.all[k].used) o.push_back(impl_->tracks.handle<TrackHandle>(k));
    }
    return o;
}

TrackSample Railway::sample(TrackHandle track, f32 distance) const {
    if (!valid(track)) return {};
    const Track& t = impl_->tracks[track.index];
    const f64 length = t.table.length;
    return t.table.at(t.desc.loop ? std::fmod(std::fmod(static_cast<f64>(distance), length) + length, length) : static_cast<f64>(distance));
}

glm::vec3 Railway::position(const TrackTip& tip) const { return valid(tip.track) ? impl_->tip(tip).position : glm::vec3(0.f); }
glm::vec3 Railway::direction(const TrackTip& tip) const { return valid(tip.track) ? impl_->tip(tip).direction : glm::vec3(0.f, 0.f, -1.f); }

std::optional<RailPosition> Railway::nearest(const glm::vec3& point, f32 reach) const {
    std::optional<RailPosition> best;
    f32 least = reach;
    for (const TrackHandle h : tracks()) {
        const Track& t = impl_->tracks[h.index];
        if (glm::distance(point, glm::clamp(point, t.low, t.high)) > least) continue;
        const std::vector<TrackSample>& all = t.table.samples;
        for (usize k = 0; k + 1 < all.size(); ++k) {
            const glm::vec3 way = all[k + 1].position - all[k].position;
            const f32 u = std::clamp(glm::dot(point - all[k].position, way) / std::max(glm::dot(way, way), 1e-9f), 0.f, 1.f);
            const f32 far_ = glm::distance(point, all[k].position + way * u);
            if (far_ > least || (best && far_ == least)) continue;
            least = far_;
            best = RailPosition{h, static_cast<f32>(t.table.step * (static_cast<f64>(k) + static_cast<f64>(u))), true};
        }
    }
    return best;
}

RailPosition Railway::along(const RailPosition& from, f32 distance) const {
    Spot p;
    if (!impl_->spot(from, p)) return from;
    impl_->walk(p, distance);
    return {impl_->tracks.handle<TrackHandle>(p.track), static_cast<f32>(p.s), p.ahead};
}

bool Railway::connect(const TrackTip& a, const TrackTip& b) {
    Impl& d = *impl_;
    if (!d.fits(a, b)) return false;
    d.loosen(a);
    d.loosen(b);
    *d.joint(a) = {.track = b.track.index, .end = b.end};
    *d.joint(b) = {.track = a.track.index, .end = a.end};
    return true;
}

void Railway::disconnect(const TrackTip& tip) { impl_->loosen(tip); }

Expected<TrackHandle> Railway::split(TrackHandle track, f32 at) {
    Impl& d = *impl_;
    if (!d.tracks.has(track)) return makeError(ErrorCode::InvalidArgument, "there is no such track");
    const f64 length = d.tracks[track.index].table.length;
    const f64 s = at;
    if (!(s > 1.0) || !(s < length - 1.0)) return makeError(ErrorCode::InvalidArgument, "a track of {:.1f} m cannot be cut at {:.1f} m", length, at);
    const RailTable whole = d.tracks[track.index].table;
    if (d.tracks[track.index].desc.loop) {
        Track& t = d.tracks[track.index];
        RailTable turned;
        turned.length = length;
        turned.step = whole.step;
        const usize pieces = whole.samples.size() - 1;
        for (usize k = 0; k <= pieces; ++k) turned.samples.push_back(whole.at(std::fmod(s + whole.step * static_cast<f64>(k), length)));
        turned.samples.back() = turned.samples.front();
        t.table = std::move(turned);
        t.desc.loop = false;
        t.joints[0] = {.track = track.index, .end = true};
        t.joints[1] = {.track = track.index, .end = false};
        for (auto& c : d.cars.all) {
            if (c.used && c.value.chain && c.value.at.track == track.index) c.value.at.s = std::fmod(c.value.at.s - s + length, length);
        }
        return track;
    }
    Track second;
    second.desc = d.tracks[track.index].desc;
    if (!second.desc.name.empty()) second.desc.name += " 2";
    second.table = whole.part(s, length);
    measure(second);
    const TrackHandle made = d.tracks.add<TrackHandle>(std::move(second));
    Track& t = d.tracks[track.index];
    t.table = whole.part(0.0, s);
    measure(t);
    // What was at its end now hangs on the second part.
    const Joint j = t.joints[1];
    Joint& far_ = d.tracks[made.index].joints[1];
    far_ = j;
    if (j.rail != kNone) {
        Switch& w = d.switches[j.rail];
        (j.branch < 0 ? w.stem : w.branches[static_cast<usize>(j.branch)]) = {made, true};
    } else if (j.track == track.index && j.end) {
        far_ = {}; // onto itself: cannot be
    } else if (j.track != kNone) {
        d.tracks[j.track].joints[j.end ? 1 : 0] = {.track = made.index, .end = true};
    }
    t.joints[1] = {.track = made.index, .end = false};
    d.tracks[made.index].joints[0] = {.track = track.index, .end = true};
    for (auto& c : d.cars.all) {
        if (!c.used || !c.value.chain || c.value.at.track != track.index || c.value.at.s <= s) continue;
        c.value.at.track = made.index;
        c.value.at.s -= s;
    }
    return made;
}

Expected<SwitchHandle> Railway::addSwitch(const TrackTip& stem, std::span<const TrackTip> branches, std::string_view name) {
    Impl& d = *impl_;
    if (branches.size() < 2) return makeError(ErrorCode::InvalidArgument, "a switch needs two branches or more");
    for (usize k = 0; k < branches.size(); ++k) {
        if (!d.fits(stem, branches[k])) return makeError(ErrorCode::InvalidArgument, "branch {} does not lie at the stem of the switch, or not in line with it", k);
        for (usize j = 0; j < k; ++j) {
            if (branches[j] == branches[k]) return makeError(ErrorCode::InvalidArgument, "branch {} of the switch is there twice", k);
        }
    }
    d.loosen(stem);
    for (const TrackTip& b : branches) d.loosen(b);
    Switch w;
    w.name = name;
    w.stem = stem;
    w.branches.assign(branches.begin(), branches.end());
    const SwitchHandle h = d.switches.add<SwitchHandle>(std::move(w));
    *d.joint(stem) = {.track = kNone, .end = false, .rail = h.index, .branch = -1};
    for (usize k = 0; k < branches.size(); ++k) *d.joint(branches[k]) = {.track = kNone, .end = false, .rail = h.index, .branch = static_cast<i32>(k)};
    d.occupy();
    return h;
}

void Railway::removeSwitch(SwitchHandle rail) {
    if (impl_->switches.has(rail)) impl_->dropSwitch(rail.index);
}

bool Railway::valid(SwitchHandle rail) const { return impl_->switches.has(rail); }

bool Railway::setSwitch(SwitchHandle rail, u32 branch) {
    if (!valid(rail)) return false;
    Switch& w = impl_->switches[rail.index];
    if (branch >= w.branches.size()) return false;
    if (w.set == branch) return true;
    if (w.occupied) return false;
    w.set = branch;
    return true;
}

u32 Railway::branch(SwitchHandle rail) const { return valid(rail) ? impl_->switches[rail.index].set : 0; }
bool Railway::occupied(SwitchHandle rail) const { return valid(rail) && impl_->switches[rail.index].occupied; }
TrackTip Railway::stem(SwitchHandle rail) const { return valid(rail) ? impl_->switches[rail.index].stem : TrackTip{}; }
std::span<const TrackTip> Railway::branches(SwitchHandle rail) const {
    if (!valid(rail)) return {};
    return impl_->switches[rail.index].branches;
}

SwitchHandle Railway::findSwitch(std::string_view name) const {
    for (const SwitchHandle s : switches()) {
        if (impl_->switches[s.index].name == name) return s;
    }
    return {};
}

std::vector<SwitchHandle> Railway::switches() const {
    std::vector<SwitchHandle> o;
    for (u32 k = 0; k < impl_->switches.all.size(); ++k) {
        if (impl_->switches.all[k].used) o.push_back(impl_->switches.handle<SwitchHandle>(k));
    }
    return o;
}

// -- Cars -------------------------------------------------------------------------------------

Expected<RailCarHandle> Railway::addCar(const RailCarDesc& desc, const RailPosition& place, BodyHandle body) {
    Impl& d = *impl_;
    Spot at;
    if (!d.spot(place, at)) return makeError(ErrorCode::InvalidArgument, "the car's place is on no track");
    if (!(desc.length > 0.1f) || !(desc.mass > 0.f) || desc.bogies.empty()) return makeError(ErrorCode::InvalidArgument, "a car needs a length, a mass and a bogie");
    for (usize k = 0; k + 1 < desc.bogies.size(); ++k) {
        if (desc.bogies[k] <= desc.bogies[k + 1]) return makeError(ErrorCode::InvalidArgument, "the bogies of a car go from front to rear");
    }
    if (std::abs(glm::length(desc.forward) - 1.f) > 1e-3f || std::abs(desc.forward.y) > 1e-3f) {
        return makeError(ErrorCode::InvalidArgument, "the forward of a car lies level and has length 1");
    }
    if (body.valid()) {
        if (!d.physics || !d.physics->valid(body)) return makeError(ErrorCode::InvalidArgument, "the car's body is not valid");
        if (d.physics->type(body) != BodyType::Kinematic) return makeError(ErrorCode::InvalidArgument, "the body of a car must be Kinematic");
        if (carOf(body).valid()) return makeError(ErrorCode::InvalidArgument, "the body belongs to another car");
        d.physics->watchBlows(body, true);
    }
    Car c;
    c.desc = desc;
    c.body = body;
    const RailCarHandle h = d.cars.add<RailCarHandle>(std::move(c));
    if (body.valid()) d.bodies[body.index] = h.index;
    d.start(h.index, at);
    d.occupy();
    return h;
}

void Railway::removeCar(RailCarHandle car) {
    Impl& d = *impl_;
    if (!d.cars.has(car)) return;
    d.takeOut(car.index, false);
    const BodyHandle body = d.cars[car.index].body;
    if (body.valid()) {
        const auto it = d.bodies.find(body.index);
        if (it != d.bodies.end() && it->second == car.index) d.bodies.erase(it);
        if (d.physics && d.physics->valid(body)) d.physics->watchBlows(body, false);
    }
    d.cars.remove(car.index);
    d.occupy();
}

bool Railway::valid(RailCarHandle car) const { return impl_->cars.has(car); }
const RailCarDesc* Railway::description(RailCarHandle car) const { return valid(car) ? &impl_->cars[car.index].desc : nullptr; }

std::vector<RailCarHandle> Railway::cars() const {
    std::vector<RailCarHandle> o;
    for (u32 k = 0; k < impl_->cars.all.size(); ++k) {
        if (impl_->cars.all[k].used) o.push_back(impl_->cars.handle<RailCarHandle>(k));
    }
    return o;
}

BodyHandle Railway::bodyOf(RailCarHandle car) const { return valid(car) ? impl_->cars[car.index].body : BodyHandle{}; }

RailCarHandle Railway::carOf(BodyHandle body) const {
    const auto it = impl_->bodies.find(body.index);
    if (it == impl_->bodies.end() || !(impl_->cars[it->second].body == body)) return {};
    return impl_->cars.handle<RailCarHandle>(it->second);
}

bool Railway::place(RailCarHandle car, const RailPosition& place) {
    Impl& d = *impl_;
    Spot at;
    if (!d.cars.has(car) || !d.spot(place, at)) return false;
    d.takeOut(car.index, false);
    const Car& c = d.cars[car.index];
    if (d.physics && d.physics->valid(c.body)) d.physics->setType(c.body, BodyType::Kinematic);
    d.start(car.index, at);
    d.occupy();
    return true;
}

void Railway::setMass(RailCarHandle car, f32 mass) {
    if (valid(car) && mass > 0.f && std::isfinite(mass)) impl_->cars[car.index].desc.mass = mass;
}

void Railway::addForce(RailCarHandle car, f32 force) {
    if (valid(car) && std::isfinite(force)) impl_->cars[car.index].push += force;
}

void Railway::setSpeed(RailCarHandle car, f32 speed) {
    Car* c = impl_->car(car);
    if (!c || !c->chain || !std::isfinite(speed)) return;
    for (const u32 k : c->chain->cars) {
        Car& o = impl_->cars[k];
        o.v = static_cast<f64>(o.facing == c->facing ? speed : -speed);
    }
}

void Railway::derail(RailCarHandle car) {
    if (valid(car)) impl_->derail(car.index);
}

void Railway::setInput(RailCarHandle car, const RailInput& input) {
    if (valid(car)) impl_->cars[car.index].input = input;
}

RailInput Railway::input(RailCarHandle car) const { return valid(car) ? impl_->cars[car.index].input : RailInput{}; }

RailCarState Railway::state(RailCarHandle car) const {
    RailCarState o;
    const Car* c = impl_->car(car);
    if (!c) return o;
    o.speed = static_cast<f32>(c->v);
    o.wheelAngle = static_cast<f32>(std::fmod(c->angle[1], glm::two_pi<f64>()));
    o.derailed = !c->chain;
    if (!c->chain) return o;
    o.place = {impl_->tracks.handle<TrackHandle>(c->at.track), static_cast<f32>(c->at.s), c->at.ahead};
    o.acceleration = c->acceleration;
    o.throttle = std::abs(c->throttle);
    o.force = c->force;
    o.brake = c->brake;
    o.slip = c->slip;
    o.side = c->side;
    o.grade = c->grade;
    o.radius = c->bend > 1e-5f ? 1.f / c->bend : 0.f;
    o.pullFront = c->pull[0];
    o.pullRear = c->pull[1];
    const Chain& t = *c->chain;
    const usize k = Impl::placeOf(t, car.index);
    const RailCarHandle before = k > 0 && t.links[k - 1].coupled ? impl_->cars.handle<RailCarHandle>(t.cars[k - 1]) : RailCarHandle{};
    const RailCarHandle after = k + 1 < t.cars.size() && t.links[k].coupled ? impl_->cars.handle<RailCarHandle>(t.cars[k + 1]) : RailCarHandle{};
    o.front = c->facing ? before : after;
    o.rear = c->facing ? after : before;
    return o;
}

BodyPose Railway::pose(RailCarHandle car, f32 alpha) const {
    const Car* c = impl_->car(car);
    if (!c) return {};
    if (!c->chain && impl_->physics && impl_->physics->valid(c->body)) return impl_->physics->pose(c->body, alpha);
    return asBody(mix(c->pose[0], c->pose[1], std::clamp(alpha, 0.f, 1.f)));
}

BodyPose Railway::bogie(RailCarHandle car, u32 index, f32 alpha) const {
    const Car* c = impl_->car(car);
    if (!c || index >= c->bogies[1].size()) return {};
    return asBody(mix(c->bogies[0][index], c->bogies[1][index], std::clamp(alpha, 0.f, 1.f)));
}

f32 Railway::wheelAngle(RailCarHandle car, f32 alpha) const {
    const Car* c = impl_->car(car);
    if (!c) return 0.f;
    return static_cast<f32>(std::fmod(c->angle[0] + (c->angle[1] - c->angle[0]) * static_cast<f64>(alpha), glm::two_pi<f64>()));
}

// -- Trains -----------------------------------------------------------------------------------

std::vector<RailCarHandle> Railway::train(RailCarHandle car) const {
    const Car* c = impl_->car(car);
    if (!c) return {};
    if (!c->chain) return {car};
    const Chain& t = *c->chain;
    usize first = Impl::placeOf(t, car.index), last = first;
    while (first > 0 && t.links[first - 1].coupled) --first;
    while (last + 1 < t.cars.size() && t.links[last].coupled) ++last;
    std::vector<RailCarHandle> o;
    for (usize k = first; k <= last; ++k) o.push_back(impl_->cars.handle<RailCarHandle>(t.cars[k]));
    if (!c->facing) std::reverse(o.begin(), o.end());
    return o;
}

RailCarHandle Railway::driver(RailCarHandle car) const {
    const Car* c = impl_->car(car);
    return c && c->chain && c->chain->driver != kNone ? impl_->cars.handle<RailCarHandle>(c->chain->driver) : RailCarHandle{};
}

bool Railway::couple(RailCarHandle car, bool front, f32 reach) {
    Impl& d = *impl_;
    Car* c = d.car(car);
    if (!c || !c->chain) return false;
    Chain& t = *c->chain;
    const bool ahead = c->facing == front;
    const usize k = Impl::placeOf(t, car.index);
    if (ahead ? k > 0 : k + 1 < t.cars.size()) { // it touches one
        Link& l = t.links[ahead ? k - 1 : k];
        if (l.coupled) return false;
        l.coupled = true;
        d.tell(RailEventKind::Coupled, car.index, t.cars[ahead ? k - 1 : k + 1], c->pose[1].position, 0.f);
        return true;
    }
    std::vector<Impl::Face> all;
    for (const auto& o : d.chains) {
        all.push_back(d.face(*o, true));
        all.push_back(d.face(*o, false));
    }
    const Impl::Face mine = d.face(t, ahead);
    const auto found = d.meet(mine, all, static_cast<f64>(std::max(reach, 0.f)));
    if (!found) return false;
    const Impl::Face other = all[found->first];
    const glm::vec3 at = d.pointOf(mine);
    // The other train moves up to it.
    for (const u32 o : other.chain->cars) {
        Car& x = d.cars[o];
        d.walk(x.at, (x.facing == other.front ? 1.0 : -1.0) * found->second);
        d.put(x);
    }
    if (ahead) d.reverse(t);
    if (!other.front) d.reverse(*other.chain);
    d.append(t, *other.chain, {.gap = 0.0, .coupled = true});
    d.tell(RailEventKind::Coupled, car.index, other.car, at, 0.f);
    d.occupy();
    return true;
}

bool Railway::uncouple(RailCarHandle car, bool front, bool brake) {
    Impl& d = *impl_;
    Car* c = d.car(car);
    if (!c || !c->chain) return false;
    Chain& t = *c->chain;
    const bool ahead = c->facing == front;
    const usize k = Impl::placeOf(t, car.index);
    if (ahead ? k == 0 : k + 1 >= t.cars.size()) return false;
    const usize link = ahead ? k - 1 : k;
    if (!t.links[link].coupled) return false;
    const u32 a = t.cars[link], b = t.cars[link + 1];
    d.cars[a].apart[d.cars[a].facing ? 1 : 0] = false;
    d.cars[b].apart[d.cars[b].facing ? 0 : 1] = false;
    Chain& rear = d.cut(t, link + 1);
    for (Chain* part : {&t, &rear}) {
        if (part->driver == kNone) part->hold = brake ? 1.f : 0.f;
    }
    d.tell(RailEventKind::Uncoupled, a, b, 0.5f * (d.cars[a].pose[1].position + d.cars[b].pose[1].position), std::abs(static_cast<f32>(d.cars[a].v)));
    return true;
}

// -- Step -------------------------------------------------------------------------------------

void Railway::step(f32 dt) {
    if (dt > 0.f && std::isfinite(dt)) impl_->step(dt);
}

std::span<const RailEvent> Railway::events() const { return impl_->events; }

} // namespace iroha
