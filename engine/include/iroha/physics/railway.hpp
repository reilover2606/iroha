#pragma once

/// @file railway.hpp
/// @brief Tracks, switches and trains: also trams, subways, roller coasters, minecarts.
///
/// A car is not balanced on its wheels: it goes along the track, and couplers, brakes, slopes and wheels that
/// slip decide how fast. So trains of any length and weight run smoothly, on tracks of any form. To
/// everything else they are solid Kinematic bodies: they push what is in the way, carry who stands in
/// them, and one that comes off the rails becomes a Dynamic body and tumbles.
///
/// @code
/// railway_ = iroha::Railway::create(physics_.get());
/// iroha::RailPath path({0.f, 0.f, 0.f}, 0.f);
/// path.straight(100.f).turn(150.f, glm::pi<f32>()).straight(100.f).turn(150.f, glm::pi<f32>());
/// const auto oval = *railway_->addTrack({.points = path.points(), .loop = true, .cantSpeed = 20.f});
///
/// // Each car: a Kinematic body with its origin above the middle of the rails.
/// const auto loco = *railway_->addCar({.mass = 80000.f, .power = 2e6f, .force = 2.5e5f}, {oval, 60.f}, body);
/// railway_->setInput(loco, {.on = true, .throttle = 0.5f});
///
/// railway_->step(dt);  // each time just before
/// physics_->step(dt);
/// @endcode
///
/// With a Scene there is less to do: Scene::setRailway, setRailCar and createTrack. Units are meters,
/// kilograms, seconds and newtons. Main thread only.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/physics/physics.hpp"

#include <glm/vec3.hpp>

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace iroha {

struct TrackHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const TrackHandle&, const TrackHandle&) = default;
};

struct SwitchHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const SwitchHandle&, const SwitchHandle&) = default;
};

struct RailCarHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const RailCarHandle&, const RailCarHandle&) = default;
};

/// @brief Lays out a track from straights and curves, eased into each other as real ones are.
class RailPath {
public:
    /// `heading`: radians, 0 = toward -Z, above 0 turned to the left (as rotations about +Y).
    explicit RailPath(const glm::vec3& start = glm::vec3(0.f), f32 heading = 0.f);
    RailPath& straight(f32 length);
    /// @brief `angle`: radians, above 0 to the left. A radius below 0 is taken without its sign.
    RailPath& turn(f32 radius, f32 angle);
    /// @brief How steep it is from here on: 0.02 = 2 m up in 100. Reached over `easeLength`.
    RailPath& grade(f32 rise);
    /// @brief Meters over which a curve begins and ends (default 20), at most half of it.
    RailPath& ease(f32 length);

    [[nodiscard]] const std::vector<glm::vec3>& points() const { return points_; }
    [[nodiscard]] glm::vec3 position() const { return at_; }
    [[nodiscard]] glm::vec3 direction() const;
    [[nodiscard]] f32 heading() const { return heading_; }

private:
    void run(f32 length, f32 curvature, f32 ease);
    std::vector<glm::vec3> points_;
    glm::vec3 at_;
    f32 heading_, grade_ = 0.f, wantedGrade_ = 0.f, ease_ = 20.f;
};

/// @brief What is at an end of a track that leads nowhere.
enum class TrackStop : u8 {
    Buffers, ///< stops trains up to RailwaySettings::bufferSpeed; faster ones crash through and derail
    Open,    ///< the rails just end
};

struct TrackDesc {
    std::string name;                ///< for findTrack and scripts; may be empty
    /// A smooth curve is laid through these, on top of the rails. RailPath makes them, or take them from
    /// your own editor or terrain: a few meters apart in curves, any distance on straights.
    std::vector<glm::vec3> points;
    bool loop = false;               ///< the last point leads on to the first
    std::optional<glm::vec3> startDirection, endDirection; ///< to go on straight from another track (Railway::direction)
    f32 gauge = 1.435f;              ///< between the rails

    /// Curves are banked so that nobody is pushed aside at this speed (m/s), up to maxCant. 0 = flat.
    f32 cantSpeed = 0.f;
    f32 maxCant = 0.1f;              ///< radians
    std::vector<f32> cants;          ///< or by hand: one per point, radians, above 0 leaning to the right
    std::vector<glm::vec3> ups;      ///< or which way is up at each point: for loops and corkscrews of roller coasters

    f32 roughness = 1.f;             ///< how much cars shake: 0 = new, 3 = an old branch line
    TrackStop stop = TrackStop::Buffers; ///< at its ends that lead nowhere
};

/// @brief One end of a track.
struct TrackTip {
    TrackHandle track;
    bool end = true; ///< false: its start
    friend bool operator==(const TrackTip&, const TrackTip&) = default;
};

/// @brief A place on the rails.
struct RailPosition {
    TrackHandle track;
    f32 distance = 0.f; ///< meters from the start of the track
    bool ahead = true;  ///< facing the end of the track; false: the start
};

struct TrackSample {
    glm::vec3 position{0.f};          ///< midway between the tops of the rails
    glm::vec3 direction{0.f, 0.f, -1.f}; ///< toward the end of the track
    glm::vec3 up{0.f, 1.f, 0.f};
    glm::vec3 curvature{0.f};         ///< toward the center of the curve, 1 / radius long
};

/// @brief One car, or locomotive.
struct RailCarDesc {
    f32 length = 20.f;     ///< from coupler to coupler
    f32 width = 2.9f;      ///< with `length`: where cars on two tracks touch
    f32 middle = 0.f;      ///< of the length, along `forward` from the origin of the body
    glm::vec3 forward{0.f, 0.f, -1.f}; ///< of the body: X or Z
    f32 rail = 0.f;        ///< height of the top of the rails in the body's space (a model with its origin in the middle: below 0)
    /// Where it stands on the rails: the pivots of its bogies, or its axles if it has none, from front to rear along
    /// `forward` from the origin. Two of them, as a rule: the body turns with the line between the first and the last.
    std::vector<f32> bogies{7.f, -7.f};
    f32 wheelRadius = 0.46f;
    f32 mass = 40000.f;    ///< with its load: see also Railway::setMass
    f32 centerHeight = 1.7f; ///< of the center of mass over the rails: high ones tip over sooner in curves

    // The engine: all 0 for cars that are pulled.
    f32 power = 0.f;       ///< W
    f32 force = 0.f;       ///< N it pulls with at most, at low speed
    f32 maxSpeed = 40.f;   ///< m/s at which the engine stops pulling
    f32 throttleTime = 3.f; ///< seconds from nothing to full force
    f32 driven = 1.f;      ///< the part of its weight on driven wheels

    f32 brake = 1.f;       ///< m/s² with the brake full on; an emergency gives 30 % more
    f32 brakeTime = 2.f;   ///< seconds until the brakes are full on
    f32 brakeDelay = 0.1f; ///< seconds later than in the car before it: air brakes. 0 = electric, all at once

    f32 rolling = 0.0015f; ///< resistance, as a part of the weight
    f32 drag = 6.f;        ///< N per (m/s)²

    f32 slack = 0.02f;     ///< meters of play in a coupler. Freight trains of old: 0.1, and they clank
    f32 strength = 2e6f;   ///< N at which its couplers break
    bool autoCouple = true; ///< couples when it touches another car gently

    f32 sway = 1.f;        ///< how much the body leans and rocks on its springs
    f32 swayFrequency = 0.9f; ///< per second
    f32 tilt = 0.f;        ///< radians it leans into curves, up to: tilting trains 0.14
    bool clamped = false;  ///< cannot leave the rails: roller coasters. Cars without a body never do
};

/// @brief What the driver does. Holds until changed.
struct RailInput {
    /// Someone is at the controls here, and the whole train obeys: all its engines and brakes. If that is so in several
    /// cars, the one that was first keeps it.
    bool on = false;
    f32 throttle = 0.f;     ///< -1 to 1: below 0 backwards, as this car sees it
    f32 brake = 0.f;        ///< 0 to 1, of the whole train
    f32 engineBrake = 0.f;  ///< 0 to 1, of the cars with engines alone
    bool emergency = false; ///< everything there is, until it stands
    bool sand = false;      ///< on the rails before driven and braked wheels: grip also in the wet
    /// Keep this speed (m/s, below 0 backwards) and mind throttle and brake yourself; both above count as well.
    std::optional<f32> speed;
};

struct RailCarState {
    RailPosition place;     ///< of its middle
    f32 speed = 0.f;        ///< m/s the way it faces, below 0 backwards
    f32 acceleration = 0.f; ///< m/s²
    f32 throttle = 0.f;     ///< 0 to 1: how hard its engine works now
    f32 force = 0.f;        ///< N of its engine, along `speed`
    f32 brake = 0.f;        ///< 0 to 1, 1.3 in an emergency: how hard the brakes press now
    f32 slip = 0.f;         ///< m/s of the wheels' rims over the rails: they spin above 0, are locked or slow below
    f32 side = 0.f;         ///< m/s² a passenger feels to the right side, 0 where the banking fits the speed
    f32 grade = 0.f;        ///< of the track under it, up ahead above 0
    f32 radius = 0.f;       ///< m of the curve it is in; 0 = straight
    f32 wheelAngle = 0.f;   ///< radians its wheels have turned
    f32 pullFront = 0.f, pullRear = 0.f; ///< N in its couplers; below 0 they push
    RailCarHandle front, rear;  ///< coupled to
    bool derailed = false;
};

enum class RailEventKind : u8 {
    Coupled,      ///< `car` and `other`, at `speed`
    Uncoupled,    ///< by Railway::uncouple
    CouplerBroke, ///< between `car` and `other`
    Bumped,       ///< two trains met without coupling, or one met the buffers (no `other`)
    Collided,     ///< the same, too fast, or from the side
    Derailed,     ///< `car` left the rails
    Obstacle,     ///< `car` hit `body`, a thing that is no train
    SwitchForced, ///< a train came from the branch that `rail` was not set to, and pushed it over
};

struct RailEvent {
    RailEventKind kind = RailEventKind::Coupled;
    RailCarHandle car, other;
    SwitchHandle rail;
    BodyHandle body;
    glm::vec3 position{0.f};
    f32 speed = 0.f; ///< m/s at which they met; of the train for Derailed and SwitchForced
};

struct RailwaySettings {
    f32 adhesion = 0.3f;       ///< grip of wheels on rails: dry 0.3, wet 0.18, ice and leaves 0.08
    bool antiSlip = true;      ///< engines and brakes give no more than the wheels can take
    bool derail = true;        ///< trains leave the rails when too fast in curves and by collisions
    f32 coupleSpeed = 2.5f;    ///< m/s up to which cars couple when they meet
    f32 crashSpeed = 7.f;      ///< m/s from which trains that meet derail
    f32 bufferSpeed = 4.f;     ///< m/s that the buffers at the end of a track can stop
    f32 derailBlow = 2.5f;     ///< m/s that a blow, of an obstacle, must take from a car to derail it
    glm::vec3 gravity{0.f, -9.81f, 0.f}; ///< without a Physics; otherwise its own is used
};

class Railway {
public:
    /// `physics` must outlive it. Without one there are only poses to draw: trains that nothing touches.
    [[nodiscard]] static std::unique_ptr<Railway> create(Physics* physics = nullptr);
    ~Railway();
    Railway(const Railway&) = delete;
    Railway& operator=(const Railway&) = delete;

    RailwaySettings settings;

    // -- Tracks ---------------------------------------------------------------------------
    /// Fails with InvalidArgument: fewer than two points (three for a loop), points that are not finite or fall together.
    [[nodiscard]] Expected<TrackHandle> addTrack(const TrackDesc& desc);
    /// @brief Cars that stand on it are left without rails.
    void removeTrack(TrackHandle track);
    [[nodiscard]] bool valid(TrackHandle track) const;
    [[nodiscard]] f32 length(TrackHandle track) const;
    [[nodiscard]] const TrackDesc* description(TrackHandle track) const; ///< nullptr if it is not valid
    [[nodiscard]] TrackHandle findTrack(std::string_view name) const;
    [[nodiscard]] std::vector<TrackHandle> tracks() const;
    [[nodiscard]] TrackSample sample(TrackHandle track, f32 distance) const;
    /// @brief Position of a tip, and the direction that leads out of the track there.
    [[nodiscard]] glm::vec3 position(const TrackTip& tip) const;
    [[nodiscard]] glm::vec3 direction(const TrackTip& tip) const;
    /// @brief The nearest place on any track within `reach` meters of a point.
    [[nodiscard]] std::optional<RailPosition> nearest(const glm::vec3& point, f32 reach = 10.f) const;
    /// @brief Go on along the rails (below 0: backwards), over joints and through switches as they are set.
    /// Ends where the rails do.
    [[nodiscard]] RailPosition along(const RailPosition& from, f32 distance) const;

    /// @brief Trains go on from one track to the other. False if the tips are more than half a meter or 10 degrees apart.
    bool connect(const TrackTip& a, const TrackTip& b);
    void disconnect(const TrackTip& tip);
    /// @brief Cut a track in two, which stay connected, to put a switch there. Returns the second part; the first keeps
    /// the handle. A loop opens instead, begins at `at` from now on, and is returned itself.
    [[nodiscard]] Expected<TrackHandle> split(TrackHandle track, f32 at);

    /// @brief From `stem`, trains go on to one of `branches`: 2 or more. Each tip must lie at the stem's, as for connect. It is set to
    /// the first. What was connected to these tips before is no more.
    [[nodiscard]] Expected<SwitchHandle> addSwitch(const TrackTip& stem, std::span<const TrackTip> branches, std::string_view name = {});
    void removeSwitch(SwitchHandle rail);
    [[nodiscard]] bool valid(SwitchHandle rail) const;
    /// @brief False while a car stands on it: then it stays.
    bool setSwitch(SwitchHandle rail, u32 branch);
    [[nodiscard]] u32 branch(SwitchHandle rail) const;
    [[nodiscard]] bool occupied(SwitchHandle rail) const;
    [[nodiscard]] TrackTip stem(SwitchHandle rail) const;
    [[nodiscard]] std::span<const TrackTip> branches(SwitchHandle rail) const;
    [[nodiscard]] SwitchHandle findSwitch(std::string_view name) const;
    [[nodiscard]] std::vector<SwitchHandle> switches() const;

    // -- Cars -----------------------------------------------------------------------------
    /// @brief Put a car on the rails: `place` is that of its middle. `body`: Kinematic, may be missing; it is moved from now on, and stays yours.
    /// Cars are braked until someone drives. Fails with InvalidArgument.
    [[nodiscard]] Expected<RailCarHandle> addCar(const RailCarDesc& desc, const RailPosition& place, BodyHandle body = {});
    /// @brief The body stays.
    void removeCar(RailCarHandle car);
    [[nodiscard]] bool valid(RailCarHandle car) const;
    [[nodiscard]] const RailCarDesc* description(RailCarHandle car) const;
    [[nodiscard]] std::vector<RailCarHandle> cars() const;
    [[nodiscard]] BodyHandle bodyOf(RailCarHandle car) const;
    [[nodiscard]] RailCarHandle carOf(BodyHandle body) const;
    /// @brief Take it out of its train and put it elsewhere, also back on the rails after it derailed. It stands still.
    bool place(RailCarHandle car, const RailPosition& place);
    void setMass(RailCarHandle car, f32 mass); ///< loading and unloading
    /// @brief Push it along for the next step (N, the way it faces).
    void addForce(RailCarHandle car, f32 force);
    /// @brief The whole train goes at this speed at once, the way `car` faces.
    void setSpeed(RailCarHandle car, f32 speed);
    void derail(RailCarHandle car);

    void setInput(RailCarHandle car, const RailInput& input);
    [[nodiscard]] RailInput input(RailCarHandle car) const;
    [[nodiscard]] RailCarState state(RailCarHandle car) const;
    /// @brief Where it is after the last step, or with alpha < 1 between the last two. Of a derailed one, the body's.
    [[nodiscard]] BodyPose pose(RailCarHandle car, f32 alpha = 1.f) const;
    /// @brief One of its bogies, in the space of the car: turned to its own piece of track, at the height of the rails.
    [[nodiscard]] BodyPose bogie(RailCarHandle car, u32 index, f32 alpha = 1.f) const;
    [[nodiscard]] f32 wheelAngle(RailCarHandle car, f32 alpha = 1.f) const;

    // -- Trains ---------------------------------------------------------------------------
    /// @brief All cars of the train this one belongs to, from its front to its rear as this car faces.
    [[nodiscard]] std::vector<RailCarHandle> train(RailCarHandle car) const;
    /// @brief The one that drives it, or none.
    [[nodiscard]] RailCarHandle driver(RailCarHandle car) const;
    /// @brief Couple it at its front or rear to the car within `reach` meters there, which moves up to it with all of its train.
    bool couple(RailCarHandle car, bool front, f32 reach = 1.f);
    /// @brief Undo the coupler at its front or rear. The part without a driver brakes, or rolls on if not `brake`. They couple again only after they have been
    /// apart. False if there was nothing coupled.
    bool uncouple(RailCarHandle car, bool front, bool brake = true);

    // -- Step -----------------------------------------------------------------------------
    /// @brief Go on by `dt` seconds: each time right before Physics::step. (Scene::stepPhysics does it.)
    void step(f32 dt);
    /// @brief What happened in the last step, and by calls since.
    [[nodiscard]] std::span<const RailEvent> events() const;

private:
    struct Impl;
    explicit Railway(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
