#pragma once

/// @file physics.hpp
/// @brief Rigid bodies, collisions, joints, characters on foot, vehicles, cloth and ray casts.
///
/// @code
/// physics_ = std::move(*iroha::Physics::create());
///
/// // A floor, and a crate that falls on it:
/// (void)physics_->createBody({.shapes = {iroha::PhysicsShape::box({20.f, 0.5f, 20.f})}, .position = {0.f, -0.5f, 0.f}});
/// crate_ = *physics_->createBody({.type = iroha::BodyType::Dynamic,
///                                 .shapes = {iroha::PhysicsShape::box(glm::vec3(0.5f))},
///                                 .position = {0.f, 3.f, 0.f}});
///
/// void onFixedUpdate(f64 dt) override { physics_->step(static_cast<f32>(dt)); }
/// // When drawing: physics_->pose(crate_, static_cast<f32>(time().interpolationAlpha))
/// @endcode
///
/// With a Scene there is less to do: Scene::setPhysics and Scene::setRigidBody move the entities.
///
/// Units are meters, kilograms, seconds and newtons, Y is up. Everything is for the main thread;
/// step() spreads its work over threads of its own. createHull, createMesh and createHeightField
/// may be called from any thread, also during a step.

#include "iroha/core/expected.hpp"
#include "iroha/core/math.hpp"
#include "iroha/core/surface.hpp"
#include "iroha/core/types.hpp"
#include "iroha/physics/body_handle.hpp"
#include "iroha/physics/cloth.hpp"

#include <glm/gtc/quaternion.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace iroha {

struct MeshData;
struct ModelData;

struct JointHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const JointHandle&, const JointHandle&) = default;
};

struct CharacterHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const CharacterHandle&, const CharacterHandle&) = default;
};

struct VehicleHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const VehicleHandle&, const VehicleHandle&) = default;
};

/// @brief A hull, triangle mesh or height field prepared for collisions, shared by any number of bodies.
struct CollisionGeometryHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const CollisionGeometryHandle&, const CollisionGeometryHandle&) = default;
};

enum class PhysicsShapeType : u8 { Box, Ball, Capsule, Cylinder, Geometry };

/// @brief One solid piece of a body, placed in the body's own space.
struct PhysicsShape {
    PhysicsShapeType type = PhysicsShapeType::Box;
    /// Box: half its sides. Ball: x = radius. Capsule: x = radius, y = half the length of its axis
    /// (local Y) without the round ends. Cylinder: x = radius, y = half its height.
    glm::vec3 halfExtents{0.5f};
    CollisionGeometryHandle geometry; ///< for PhysicsShapeType::Geometry
    glm::vec3 position{0.f};
    glm::quat rotation{1.f, 0.f, 0.f, 0.f};

    [[nodiscard]] static PhysicsShape box(const glm::vec3& halfExtents, const glm::vec3& position = glm::vec3(0.f));
    [[nodiscard]] static PhysicsShape ball(f32 radius, const glm::vec3& position = glm::vec3(0.f));
    [[nodiscard]] static PhysicsShape capsule(f32 radius, f32 halfHeight, const glm::vec3& position = glm::vec3(0.f));
    [[nodiscard]] static PhysicsShape cylinder(f32 radius, f32 halfHeight, const glm::vec3& position = glm::vec3(0.f));
    [[nodiscard]] static PhysicsShape of(CollisionGeometryHandle geometry);
};

/// @brief Heights on a grid: terrain. The grid lies around the origin: sample (x, z) is at
/// ((x - (size.x - 1) / 2) * spacing.x, height, (z - (size.y - 1) / 2) * spacing.y).
struct HeightFieldDesc {
    std::span<const f32> heights; ///< size.x * size.y, x fastest; NaN = a hole
    glm::uvec2 size{0};
    glm::vec2 spacing{1.f};       ///< meters between samples
    /// What each square is made of: (size.x - 1) * (size.y - 1), x fastest. Empty: BodyDesc::surface.
    std::span<const StepSurface> surfaces;
};

enum class BodyType : u8 {
    Static,    ///< never moves: ground, walls
    Kinematic, ///< moved by you, pushes others and is not pushed: lifts, doors
    Dynamic,   ///< moved by gravity, forces and collisions
};

inline constexpr u32 kPhysicsLayers = 16;

struct BodyDesc {
    BodyType type = BodyType::Static;
    std::vector<PhysicsShape> shapes; ///< the body is all of them together
    glm::vec3 position{0.f};
    glm::quat rotation{1.f, 0.f, 0.f, 0.f};
    /// Of the shapes, along the body's axes. Balls, capsules and cylinders stay round: they take the
    /// larger of the scales across them.
    glm::vec3 scale{1.f};
    glm::vec3 velocity{0.f};        ///< m/s
    glm::vec3 angularVelocity{0.f}; ///< rad/s
    f32 mass = 0.f;        ///< kg; 0 = volume x density
    f32 density = 500.f;   ///< kg/m³: wood 500, water 1000, stone 2500, steel 7800
    /// Moves the center of mass from the middle of the shapes: down for things that should not tip over.
    glm::vec3 massOffset{0.f};
    f32 friction = 0.5f;   ///< 0 = ice, 1 = rubber (of two bodies: the geometric mean)
    f32 bounce = 0.1f;     ///< 0 = lands dead, 1 = comes back up all the way (of two: the larger)
    f32 linearDamping = 0.05f;  ///< share of the speed lost per second, as by air
    f32 angularDamping = 0.05f;
    f32 gravityFactor = 1.f;
    /// 0 to kPhysicsLayers - 1: which bodies meet is up to Physics::setLayersCollide.
    u8 layer = 0;
    bool sensor = false;   ///< notices what enters (contacts()) but stops nothing
    bool continuous = false; ///< for small fast things that would pass through walls between two steps
    bool canSleep = true;  ///< rest when it lies still, until something touches it
    bool lockRotation = false; ///< never turns (dynamic bodies)
    StepSurface surface = StepSurface::Stone; ///< for the sounds of steps and knocks
    u64 userData = 0;      ///< yours. With a Scene, the entity
};

struct BodyPose {
    glm::vec3 position{0.f};
    glm::quat rotation{1.f, 0.f, 0.f, 0.f};
};

/// @brief Two bodies that began or ceased to touch in the last step.
struct Contact {
    bool began = true;   ///< false: they came apart (or one is gone, then its handle is no longer valid)
    bool sensor = false; ///< one of them is a sensor
    BodyHandle a, b;
    // When they began to touch:
    glm::vec3 position{0.f};
    glm::vec3 normal{0.f}; ///< from a to b
    f32 speed = 0.f;       ///< m/s at which they met (0 when they only slide)
    f32 mass = 0.f;        ///< kg behind the knock: the lighter one's, less if both are free
    StepSurface surfaceA = StepSurface::Stone;
    StepSurface surfaceB = StepSurface::Stone;
};

/// @brief A blow to a body that Physics::watchBlows watches, or something that scrapes along it. Unlike a Contact there is one
/// for each place and each step in which they meet with some speed, also between bodies that touch already.
struct Blow {
    BodyHandle body, other;
    glm::vec3 position{0.f}; ///< in the world
    glm::vec3 normal{0.f};   ///< into `body`
    f32 speed = 0.f;         ///< m/s at which they met there
    f32 mass = 0.f;          ///< kg that `speed` stops there, of both, with how they can turn away
    glm::vec3 slide{0.f};    ///< m/s of `body` along the other
    f32 radius = 0.f;        ///< half the size of where they touch: a wall more than a pole
    StepSurface surface = StepSurface::Stone; ///< of the other
    [[nodiscard]] f32 impulse() const { return speed * mass; } ///< N·s
};

/// @brief What a query may hit.
struct QueryFilter {
    u32 layers = 0xFFFFu;   ///< one bit per layer
    bool sensors = false;
    bool cloth = false;     ///< rays only: RayHit::cloth
    BodyHandle ignore;      ///< e.g. CharacterState::body: a ray from within a body hits it at once
    std::vector<BodyHandle> ignoreAlso; ///< more of them, e.g. Scene::ragdollBodies
};

struct RayHit {
    BodyHandle body;
    glm::vec3 position{0.f};
    glm::vec3 normal{0.f}; ///< of the surface, toward where the ray came from
    f32 distance = 0.f;    ///< how far along the ray (or the sweep)
    ClothHandle cloth;     ///< with QueryFilter::cloth: then `body` is not valid
    u32 vertex = 0;        ///< of the cloth: the nearest to `position`
    StepSurface surface = StepSurface::Stone;
};

enum class JointType : u8 {
    Fixed,    ///< glued together
    Point,    ///< a ball in a socket: turns freely about the anchor
    Hinge,    ///< turns about an axis through the anchor: doors, wheels
    Slider,   ///< moves along an axis without turning: drawers, pistons
    Distance, ///< keeps two points within a distance: ropes, rods, springs
    Cone,     ///< a ball joint that swings and twists only so far about the axis: shoulders, necks
};

struct JointDesc {
    JointType type = JointType::Point;
    BodyHandle a;
    BodyHandle b;                     ///< not valid = the world
    glm::vec3 anchor{0.f};            ///< in the world, as the bodies stand now
    std::optional<glm::vec3> anchorB; ///< Distance: the point on b; otherwise the same anchor
    glm::vec3 axis{0.f, 1.f, 0.f};    ///< Hinge, Slider, Cone (from a toward b)
    /// Limits, from how the bodies stand now (min <= 0 <= max). Hinge: radians. Slider: meters. Distance: meters
    /// between the points, both 0 or more (default: as far as they are now). Cone: twist, radians.
    std::optional<f32> min, max;
    f32 coneAngle = 0.785398f;        ///< Cone: how far it swings from the axis, radians
    /// Springs at the limits: oscillations per second (0 = hard stops) and damping (1 = no overshoot).
    f32 springFrequency = 0.f;
    f32 springDamping = 0.5f;
    f32 friction = 0.f;               ///< Hinge, Cone: N·m, Slider: N
    f32 breakForce = std::numeric_limits<f32>::infinity(); ///< N: pulled harder, the joint gives way
    u32 iterations = 0;                ///< of the solver, up to 255: more keeps chains of joints together. 0 = as all
    bool collide = false;             ///< whether the two bodies collide with each other
};

struct CharacterDesc {
    f32 radius = 0.3f;
    f32 height = 1.8f;
    glm::vec3 position{0.f};     ///< of the feet
    f32 maxSlope = 0.872665f;    ///< steepest ground to walk up, radians (50 degrees)
    f32 stepHeight = 0.35f;      ///< stairs and curbs it climbs, and drops it follows down
    f32 mass = 75.f;             ///< kg: weighs on what it stands on
    f32 strength = 400.f;        ///< N with which it pushes things
    f32 acceleration = 40.f;     ///< m/s² on the ground, toward the speed asked for
    f32 airAcceleration = 8.f;   ///< in the air
    u8 layer = 0;
    u64 userData = 0;            ///< yours. With a Scene, the entity
};

/// @brief What a character wants to do. Holds until changed.
struct CharacterInput {
    /// m/s, wanted, in the world. Walking uses x and z; floating also y.
    glm::vec3 velocity{0.f};
    /// Take off with this speed (m/s: 4.5 = a meter high) if on the ground now or within a tenth of
    /// a second. Used up by the next step that jumps.
    f32 jump = 0.f;
    bool floating = false; ///< no gravity: swimming, climbing, flying
};

struct CharacterState {
    glm::vec3 position{0.f};  ///< of the feet
    glm::vec3 velocity{0.f};  ///< m/s, as it really moved
    f32 height = 0.f;
    bool onGround = false;
    bool sliding = false;     ///< on ground too steep to stand on
    glm::vec3 groundNormal{0.f, 1.f, 0.f};
    glm::vec3 groundVelocity{0.f};
    BodyHandle ground;        ///< what it stands on
    StepSurface surface = StepSurface::Stone; ///< of the ground, for WorldSounds::walk
    /// The character as others meet it: in contacts, ray hits, QueryFilter::ignore.
    BodyHandle body;
};

/// @brief One wheel of a vehicle, in the space of its body.
struct WheelDesc {
    glm::vec3 position{0.f};    ///< its center while the vehicle stands still: where the model shows it
    f32 radius = 0.35f;
    f32 width = 0.22f;
    f32 drive = 0.f;            ///< its part of the engine's force: 1 on both rear wheels = rear-wheel drive
    f32 steer = 0.f;            ///< radians at full lock (0.6 = 34 degrees); below 0 = the other way, for rear axles
    f32 brake = 1.f;            ///< its part of VehicleDesc::brake
    f32 handBrake = 0.f;        ///< its part of VehicleDesc::handBrake
    f32 grip = 1.f;             ///< on dry stone. Slicks 1.4, worn tires 0.7
    f32 springFrequency = 1.6f; ///< bounces per second: 1.2 = soft, 3 = a race car
    f32 springDamping = 0.5f;   ///< 1 = no bouncing after a bump
    f32 travelUp = 0.12f;       ///< meters it can go up from where it is at rest
    f32 travelDown = 0.12f;     ///< and down; at most as far as its spring reaches
    glm::vec3 suspension{0.f, -1.f, 0.f}; ///< the way it goes down: slanted for the fork of a motorcycle
    f32 mass = 20.f;            ///< kg, for how fast it spins up (its weight is in the body's)
};

/// @brief What makes a Dynamic body a vehicle.
struct VehicleDesc {
    std::vector<WheelDesc> wheels;     ///< any number. Two at the same place along the vehicle are an axle
    glm::vec3 forward{0.f, 0.f, -1.f}; ///< of the body: X or Z. Many models look along +Z

    f32 torque = 250.f;                ///< N·m, the engine at its best
    f32 idleRpm = 900.f;
    f32 maxRpm = 6500.f;
    std::vector<f32> gears{3.6f, 2.1f, 1.4f, 1.f, 0.8f}; ///< turns of the engine for one of the driving axle
    f32 reverseGear = 3.4f;
    f32 finalDrive = 3.7f;             ///< turns of the driving axle for one of the wheels
    f32 shiftUpRpm = 0.f;              ///< of the automatic gearbox; 0 = 80 % of maxRpm
    f32 shiftDownRpm = 0.f;            ///< 0 = 35 % of maxRpm
    f32 shiftTime = 0.25f;             ///< seconds without drive

    f32 brake = 9.f;                   ///< m/s² with the pedal down, if the tires hold
    f32 handBrake = 6.f;               ///< m/s²; strong enough to lock the wheels it acts on
    f32 antiRoll = 0.4f;               ///< stiffness against leaning in corners, of the springs' (0 = none)
    f32 drag = 0.4f;                   ///< N per (m/s)²: 0.4 a car, 3 a truck. In place of BodyDesc::linearDamping
    f32 downforce = 0.f;               ///< N per (m/s)², pressing it to the ground
    f32 steerTime = 0.3f;              ///< seconds from straight ahead to full lock

    // Help for the driver, as in most cars and games:
    bool steerAssist = true;           ///< at speed, steer only as far as the tires can follow
    bool antiLock = true;              ///< brakes that do not lock the wheels (the hand brake does)
    bool antiSpin = true;              ///< only as much drive as the tires can take
    bool antiSkid = true;              ///< turns a rear that breaks away back in line (not under the hand brake)
    bool hold = true;                  ///< stands still when nobody drives, also on a slope

    bool leans = false;                ///< motorcycles: keeps its balance and leans into corners
    f32 maxLean = 0.8f;                ///< radians

    /// Grip on each StepSurface, as a part of that on dry stone.
    std::array<f32, kStepSurfaceCount> surfaceGrip = defaultSurfaceGrip();
    [[nodiscard]] static std::array<f32, kStepSurfaceCount> defaultSurfaceGrip();
    /// Meters a wheel sinks into each StepSurface under its part of the weight, more under more. The deeper,
    /// the harder it is to drive. All 0: the ground is hard; softGround() has values for snow, sand and mud.
    std::array<f32, kStepSurfaceCount> surfaceSink{};
    [[nodiscard]] static std::array<f32, kStepSurfaceCount> softGround();
};

/// @brief What is broken about one wheel.
struct WheelCondition {
    f32 air = 1.f;     ///< 0 = flat: it stands lower, holds worse and rolls hard
    f32 bent = 0.f;    ///< radians it points to the right of where it should: the vehicle pulls that way
    bool lost = false; ///< gone: that corner drags over the ground
};

/// @brief What is broken about a vehicle. See Physics::setCondition.
struct VehicleCondition {
    f32 engine = 1.f;  ///< its power, 0 = dead (or out of fuel)
    std::vector<WheelCondition> wheels; ///< missing ones are fine
};

/// @brief What the driver does. Holds until changed.
struct VehicleInput {
    /// 1 = full ahead. Below 0: brakes while it rolls ahead, then drives back; and the other way round.
    f32 throttle = 0.f;
    f32 steer = 0.f;      ///< -1 = left, 1 = right
    f32 brake = 0.f;      ///< 0 to 1
    f32 handBrake = 0.f;  ///< 0 to 1
    /// Shift by hand: -1 = reverse, 0 = neutral, 1 = first... (throttle below 0 then only brakes).
    /// Empty: automatic.
    std::optional<i32> gear;
};

struct VehicleState {
    f32 speed = 0.f;       ///< m/s ahead over the ground, below 0 backwards
    f32 rpm = 0.f;
    i32 gear = 0;          ///< -1 = reverse, 0 = neutral
    bool shifting = false;
    f32 throttle = 0.f;    ///< 0 to 1: what the engine gets, after antiSpin
    f32 brake = 0.f;       ///< 0 to 1: for the brake lights
    f32 steer = 0.f;       ///< -1 to 1, on its way to the input's
    u32 wheelsOnGround = 0;
    f32 slide = 0.f;       ///< m/s, the wheel that slides the most
};

struct WheelState {
    /// Where to draw it, in the body's space: turned by steering and rolling. In the pose of rest the
    /// position is WheelDesc::position and the rotation none.
    BodyPose pose;
    f32 steer = 0.f;       ///< radians, right above 0
    f32 spin = 0.f;        ///< rad/s, ahead above 0
    bool onGround = false;
    BodyHandle ground;     ///< what it stands on
    glm::vec3 contact{0.f}; ///< in the world
    glm::vec3 normal{0.f, 1.f, 0.f};
    StepSurface surface = StepSurface::Stone;
    f32 load = 0.f;        ///< N, on the tire
    f32 slide = 0.f;       ///< m/s of the tire over the ground: skid marks, smoke and squeal from 2 or so
    f32 sink = 0.f;        ///< meters it has sunk in (VehicleDesc::surfaceSink)
};

/// @brief Water (or any fluid) around a body, for Physics::applyBuoyancy.
struct FluidPlane {
    glm::vec3 point{0.f};       ///< on the surface
    glm::vec3 normal{0.f, 1.f, 0.f};
    glm::vec3 velocity{0.f};    ///< the current, m/s
    f32 density = 1000.f;       ///< kg/m³
    f32 linearDrag = 0.6f;
    f32 angularDrag = 0.05f;
};

struct PhysicsLine {
    glm::vec3 a{0.f}, b{0.f};
    glm::vec3 color{1.f};
};

struct PhysicsConfig {
    glm::vec3 gravity{0.f, -9.81f, 0.f};
    u32 maxBodies = 16384;
    u32 maxContacts = 16384; ///< touching pairs at once; more are missed (with a warning)
    /// Threads for step(), besides the caller's. -1 = one per processor less one, at most 7.
    i32 threads = -1;
};

struct PhysicsStats {
    u32 bodies = 0;
    u32 active = 0;     ///< moving, not asleep
    u32 joints = 0;
    u32 characters = 0;
    u32 vehicles = 0;
    u32 touching = 0;   ///< pairs
    u32 cloths = 0;
    u32 clothVertices = 0; ///< of those that are awake
    f32 stepMs = 0.f;   ///< the last step
};

class Physics {
public:
    /// Fails with Unsupported on a processor without AVX2 (made before about 2013).
    [[nodiscard]] static Expected<std::unique_ptr<Physics>> create(const PhysicsConfig& config = {});
    ~Physics();
    Physics(const Physics&) = delete;
    Physics& operator=(const Physics&) = delete;

    // -- Geometry -------------------------------------------------------------------------
    /// @brief The tightest solid without dents around these points (up to 256 corners are kept). For
    /// moving things of any form; several make up a body with dents.
    [[nodiscard]] Expected<CollisionGeometryHandle> createHull(std::span<const glm::vec3> points);
    /// @brief Triangles exactly as they are, for static and kinematic bodies: buildings, caves.
    /// Solid from the front (counter-clockwise). About a second for a million triangles. `surfaces`:
    /// one per triangle, or empty for BodyDesc::surface.
    [[nodiscard]] Expected<CollisionGeometryHandle> createMesh(std::span<const glm::vec3> vertices, std::span<const u32> indices,
                                                               std::span<const StepSurface> surfaces = {});
    [[nodiscard]] Expected<CollisionGeometryHandle> createMesh(const MeshData& mesh);
    /// @brief All meshes of a model where its nodes place them (as Scene::instantiate does), at rest.
    [[nodiscard]] Expected<CollisionGeometryHandle> createMesh(const ModelData& model);
    /// @brief Terrain, for static bodies: much smaller and faster than the same ground as a mesh.
    [[nodiscard]] Expected<CollisionGeometryHandle> createHeightField(const HeightFieldDesc& desc);
    /// @brief Let go of it. Bodies made with it keep it.
    void destroyGeometry(CollisionGeometryHandle geometry);

    // -- Bodies ---------------------------------------------------------------------------
    /// Fails with InvalidArgument (no shapes, sizes that are not positive, a mesh that should be
    /// Dynamic) or OutOfMemory (PhysicsConfig::maxBodies).
    [[nodiscard]] Expected<BodyHandle> createBody(const BodyDesc& desc);
    /// @brief Remove it and its joints.
    void destroyBody(BodyHandle body);
    [[nodiscard]] bool valid(BodyHandle body) const;
    /// @brief After the last step; with alpha < 1 between the last two, for smooth drawing.
    [[nodiscard]] BodyPose pose(BodyHandle body, f32 alpha = 1.f) const;
    /// @brief Put it somewhere else at once, waking it. It keeps its velocity.
    void setPose(BodyHandle body, const BodyPose& pose);
    /// @brief Kinematic: be there after the next step, pushing and carrying what is in the way.
    void moveTo(BodyHandle body, const BodyPose& pose);
    void setScale(BodyHandle body, const glm::vec3& scale);
    /// @brief Dynamic to Kinematic and back, e.g. while it is carried.
    void setType(BodyHandle body, BodyType type);
    [[nodiscard]] BodyType type(BodyHandle body) const;
    [[nodiscard]] glm::vec3 velocity(BodyHandle body) const;
    [[nodiscard]] glm::vec3 angularVelocity(BodyHandle body) const;
    [[nodiscard]] glm::vec3 velocityAt(BodyHandle body, const glm::vec3& point) const;
    /// @brief A kinematic body goes on at this velocity until told otherwise.
    void setVelocity(BodyHandle body, const glm::vec3& velocity);
    void setAngularVelocity(BodyHandle body, const glm::vec3& velocity);
    /// @brief Push during the next step (N): call it every step for a lasting force.
    void addForce(BodyHandle body, const glm::vec3& force);
    void addForce(BodyHandle body, const glm::vec3& force, const glm::vec3& point);
    void addTorque(BodyHandle body, const glm::vec3& torque); ///< N·m
    /// @brief A knock (N·s = kg·m/s).
    void addImpulse(BodyHandle body, const glm::vec3& impulse);
    void addImpulse(BodyHandle body, const glm::vec3& impulse, const glm::vec3& point);
    /// @brief Lift and drag for the next step of `dt` seconds, by how much of it lies under the
    /// surface and where: things float upright, capsize and drift. False if it is dry.
    bool applyBuoyancy(BodyHandle body, const FluidPlane& fluid, f32 dt);
    [[nodiscard]] f32 mass(BodyHandle body) const; ///< kg; 0 if not dynamic
    [[nodiscard]] f32 volume(BodyHandle body) const; ///< m³
    [[nodiscard]] glm::vec3 centerOfMass(BodyHandle body) const; ///< in the world
    [[nodiscard]] bool active(BodyHandle body) const; ///< false while it sleeps
    void wake(BodyHandle body);
    void setLayer(BodyHandle body, u8 layer);
    void setFriction(BodyHandle body, f32 friction);
    void setBounce(BodyHandle body, f32 bounce);
    void setGravityFactor(BodyHandle body, f32 factor);
    [[nodiscard]] u64 userData(BodyHandle body) const;
    void setUserData(BodyHandle body, u64 data);
    /// @brief Whether these two collide with each other, whatever their layers say (default: they do, unless a
    /// joint between them says no). One may be a character's body.
    void setCollide(BodyHandle a, BodyHandle b, bool collide);
    [[nodiscard]] StepSurface surface(BodyHandle body) const;
    [[nodiscard]] Aabb bounds(BodyHandle body) const;      ///< in the world
    [[nodiscard]] Aabb localBounds(BodyHandle body) const; ///< in the body's space, scaled
    /// @brief The desc's shapes, unscaled. Empty for a character's body.
    [[nodiscard]] std::span<const PhysicsShape> shapes(BodyHandle body) const;
    /// @brief The character whose body it is, if any.
    [[nodiscard]] CharacterHandle characterOf(BodyHandle body) const;
    /// @brief The vehicle whose body it is, if any.
    [[nodiscard]] VehicleHandle vehicleOf(BodyHandle body) const;
    /// @brief Break it, or mend it. Holds until changed; createVehicle begins with a whole one.
    void setCondition(VehicleHandle vehicle, const VehicleCondition& condition);
    /// @brief One WheelCondition for each wheel.
    [[nodiscard]] VehicleCondition condition(VehicleHandle vehicle) const;
    /// @brief Every vehicle there is.
    [[nodiscard]] std::vector<VehicleHandle> vehicles() const;

    // -- Joints ---------------------------------------------------------------------------
    [[nodiscard]] Expected<JointHandle> createJoint(const JointDesc& desc);
    void destroyJoint(JointHandle joint);
    /// @brief False once it is destroyed, broken, or a body of it is gone.
    [[nodiscard]] bool valid(JointHandle joint) const;
    /// @brief Hinge: angle (radians). Slider: position (m). Distance: between the points (m).
    [[nodiscard]] f32 jointValue(JointHandle joint) const;
    /// @brief Drive a Hinge (rad/s, N·m) or Slider (m/s, N) at a speed. With 0 it brakes.
    void setMotorSpeed(JointHandle joint, f32 speed, f32 strength);
    /// @brief Drive it to a value and hold it there like a spring.
    void setMotorTarget(JointHandle joint, f32 value, f32 strength, f32 frequency = 2.f, f32 damping = 1.f);
    /// @brief Drive a Cone or Hinge joint like a muscle: turn `a` to where its rotation is that of `b` times this one.
    /// @param strength N·m at most, which it applies when `give` radians off
    /// @param time Seconds it takes to get there, roughly
    void setMotorTarget(JointHandle joint, const glm::quat& rotation, f32 strength, f32 give = 0.2f, f32 time = 0.1f);
    void motorOff(JointHandle joint);

    // -- Characters -----------------------------------------------------------------------
    /// @brief Someone on foot: an upright capsule that walks where you say, up stairs and slopes,
    /// along walls, on moving platforms; pushes things and is seen by sensors and rays.
    [[nodiscard]] Expected<CharacterHandle> createCharacter(const CharacterDesc& desc);
    void destroyCharacter(CharacterHandle character);
    [[nodiscard]] bool valid(CharacterHandle character) const;
    /// @brief What it does from the next step on.
    void setInput(CharacterHandle character, const CharacterInput& input);
    /// @brief After the last step; with alpha < 1 the position between the last two.
    [[nodiscard]] CharacterState state(CharacterHandle character, f32 alpha = 1.f) const;
    /// @brief Put the feet somewhere else at once.
    void setPosition(CharacterHandle character, const glm::vec3& position);
    /// @brief Throw it, e.g. by an explosion or a trampoline.
    void setVelocity(CharacterHandle character, const glm::vec3& velocity);
    /// @brief Crouch or stand up. False, and no change, where there is no room.
    bool setHeight(CharacterHandle character, f32 height);

    // -- Vehicles -------------------------------------------------------------------------
    /// @brief Put wheels under a Dynamic body and an engine in it. Its shapes are the chassis, without the
    /// wheels; give the body a massOffset downward, or it tips over in corners. Destroyed with the body;
    /// a body that is a vehicle already becomes another one, and the old handle is gone.
    /// The wheels feel the ground without being bodies: they are not in contacts().
    [[nodiscard]] Expected<VehicleHandle> createVehicle(BodyHandle body, const VehicleDesc& desc);
    /// @brief Take the wheels off again. The body stays.
    void destroyVehicle(VehicleHandle vehicle);
    [[nodiscard]] bool valid(VehicleHandle vehicle) const;
    [[nodiscard]] BodyHandle bodyOf(VehicleHandle vehicle) const;
    /// @brief What it was made from (nullptr: there is no such vehicle). To change it, create it again.
    [[nodiscard]] const VehicleDesc* description(VehicleHandle vehicle) const;
    void setInput(VehicleHandle vehicle, const VehicleInput& input);
    [[nodiscard]] VehicleInput input(VehicleHandle vehicle) const;
    [[nodiscard]] VehicleState state(VehicleHandle vehicle) const;
    [[nodiscard]] u32 wheelCount(VehicleHandle vehicle) const;
    /// @brief After the last step; with alpha < 1 the pose between the last two.
    [[nodiscard]] WheelState wheel(VehicleHandle vehicle, u32 index, f32 alpha = 1.f) const;

    // -- Cloth (see cloth.hpp) ----------------------------------------------------------------
    /// @brief Hang up or drop a piece of cloth. It collides with bodies (not with other cloth), characters part
    /// curtains, and what holds it feels its pull. Give it vertices about as close as the smallest
    /// thing it should lie on: only they collide, not the threads between.
    [[nodiscard]] Expected<ClothHandle> createCloth(const ClothDesc& desc);
    void destroyCloth(ClothHandle cloth);
    [[nodiscard]] bool valid(ClothHandle cloth) const;
    [[nodiscard]] ClothState state(ClothHandle cloth) const;
    /// @brief Vertices of its desc.
    [[nodiscard]] u32 vertexCount(ClothHandle cloth) const;
    /// @brief Where the desc's vertices are, in the world, after the last step; with alpha < 1 between the last two. As
    /// many as fit. `normals` may be empty: smooth ones, toward the side whose triangles run counter-clockwise.
    void clothVertices(ClothHandle cloth, std::span<glm::vec3> positions, std::span<glm::vec3> normals = {}, f32 alpha = 1.f) const;
    /// @brief Hold a vertex from now on, where it is. Again: hold it otherwise.
    void pin(ClothHandle cloth, const ClothPin& pin);
    void unpin(ClothHandle cloth, u32 vertex);
    [[nodiscard]] bool pinned(ClothHandle cloth, u32 vertex) const;
    /// @brief Take a pin of the world somewhere else: it is there after the next step.
    void movePin(ClothHandle cloth, u32 vertex, const glm::vec3& position);
    /// @brief N with which the cloth pulled at this pin in the last step. Only pins of Dynamic bodies and those that can
    /// tear off know (0 for others).
    [[nodiscard]] glm::vec3 pinForce(ClothHandle cloth, u32 vertex) const;
    /// @brief Move all of it at once, pins of the world too, e.g. with someone who is put elsewhere.
    void moveCloth(ClothHandle cloth, const glm::vec3& by, const glm::quat& turn = {1.f, 0.f, 0.f, 0.f}, const glm::vec3& around = {});
    /// @brief Push the vertices within `radius` of a point (N·s in all, less toward the edge): blasts, a hand.
    void addClothImpulse(ClothHandle cloth, const glm::vec3& impulse, const glm::vec3& point, f32 radius);
    /// @brief Whether it collides with this body (default: yes, unless the body holds it).
    void setCollide(ClothHandle cloth, BodyHandle body, bool collide);
    void setClothWind(ClothHandle cloth, f32 part);       ///< ClothDesc::wind
    void setClothPressure(ClothHandle cloth, f32 pascal); ///< ClothDesc::pressure
    void setClothIterations(ClothHandle cloth, u32 iterations);
    void setUserData(ClothHandle cloth, u64 data);
    [[nodiscard]] u64 userData(ClothHandle cloth) const;
    /// @brief The wind at a point in the world (m/s), for all cloth. Empty: still air.
    void setWind(std::function<glm::vec3(const glm::vec3& point)> wind);
    /// @brief Step this cloth alone, `steps` times `dt` seconds, while the world stands still: to let it settle before it
    /// is first seen, or for an editor, as finely and as slowly as you like (dt 1/240 and 40 iterations look
    /// like the real thing). Until
    /// it is at rest: ClothState::active. It uses this thread. Other cloths may not be stepped at the same time.
    void stepCloth(ClothHandle cloth, f32 dt, u32 steps = 1);
    /// @brief The same for many, `dt` seconds, on all threads.
    void stepCloths(std::span<const ClothHandle> cloths, f32 dt);

    // For clothes, see ClothDesc::loose. Scene::setGarment does all of it.
    /// @brief Something that cloth lies on and that is not rigid: a posed skin, one that breathes. Cloth meets its surface as it is, from
    /// outside. Closed is best; where it is open, cloth goes in. It is there only for cloth whose ClothDesc::bodies name it.
    [[nodiscard]] Expected<ClothBodyHandle> createClothBody(std::span<const glm::vec3> vertices, std::span<const u32> indices);
    void destroyClothBody(ClothBodyHandle body);
    [[nodiscard]] bool valid(ClothBodyHandle body) const;
    /// @brief Where its vertices are at the end of the cloths' next step.
    void moveClothBody(ClothBodyHandle body, std::span<const glm::vec3> vertices);
    /// @brief What this cloth lies on from now on (ClothDesc::bodies).
    void setClothBodies(ClothHandle cloth, std::span<const ClothBodyHandle> bodies);
    /// @brief Where the cloth's vertices belong at the end of its next step: how the skin would move them.
    void setClothTargets(ClothHandle cloth, std::span<const glm::vec3> positions);
    /// @brief In its next step the cloth is taken along by this much without feeling it, instead of what ClothDesc::inertia says. For
    /// clothes without targets whose wearer is put somewhere else.
    void carryCloth(ClothHandle cloth, const glm::vec3& by, const glm::quat& turn = {1.f, 0.f, 0.f, 0.f}, const glm::vec3& around = {});
    /// @brief Do work(0) to work(count - 1) on the threads of the physics, and wait for it.
    void parallel(u32 count, const std::function<void(u32)>& work);

    // -- Step -----------------------------------------------------------------------------
    /// @brief Go on by `dt` seconds. Always the same (1/60): call it from onFixedUpdate.
    void step(f32 dt);
    /// @brief List what strikes and scrapes this body in blows().
    void watchBlows(BodyHandle body, bool watch);
    /// @brief The blows to watched bodies in the last step, from 0.5 m/s, and what slid along them faster than 1.5 m/s.
    [[nodiscard]] std::span<const Blow> blows() const;
    /// @brief Who began and ceased to touch in the last step: read it after each.
    [[nodiscard]] std::span<const Contact> contacts() const;
    /// @brief Bodies that moved in the last step, or were put elsewhere since the one before.
    [[nodiscard]] std::span<const BodyHandle> moved() const;
    [[nodiscard]] bool touching(BodyHandle a, BodyHandle b) const;
    /// @brief The bodies touching this one now, e.g. inside a sensor.
    [[nodiscard]] std::vector<BodyHandle> touching(BodyHandle body) const;
    /// @brief Default: all layers collide with each other.
    void setLayersCollide(u8 a, u8 b, bool collide);
    void setGravity(const glm::vec3& gravity);
    [[nodiscard]] glm::vec3 gravity() const;

    // -- Queries --------------------------------------------------------------------------
    /// @brief The first thing a ray hits. `direction` need not be of length 1.
    [[nodiscard]] std::optional<RayHit> raycast(const glm::vec3& origin, const glm::vec3& direction, f32 maxDistance,
                                                const QueryFilter& filter = {}) const;
    /// @brief The first thing a shape hits, moved from `pose` along `direction`: for thick rays,
    /// cameras that stay out of walls.
    [[nodiscard]] std::optional<RayHit> sweep(const PhysicsShape& shape, const BodyPose& pose, const glm::vec3& direction,
                                              f32 maxDistance, const QueryFilter& filter = {}) const;
    /// @brief The bodies that a shape would touch.
    [[nodiscard]] std::vector<BodyHandle> overlap(const PhysicsShape& shape, const BodyPose& pose,
                                                  const QueryFilter& filter = {}) const;
    /// @brief The bodies that this one would touch where it stands now, also those it does not collide with.
    [[nodiscard]] std::vector<BodyHandle> overlap(BodyHandle body, const QueryFilter& filter = {}) const;
    /// @brief The bodies whose bounds touch a box in the world: faster, and a little too many.
    [[nodiscard]] std::vector<BodyHandle> bodiesIn(const Aabb& box, const QueryFilter& filter = {}) const;

    /// @brief The outlines of what collides within `radius` of a point, to draw over the picture:
    /// static grey, moving orange, asleep blue, sensors green, characters white. Up to `maxLines`.
    void debugLines(std::vector<PhysicsLine>& out, const glm::vec3& center, f32 radius, usize maxLines = 50000) const;

    [[nodiscard]] PhysicsStats stats() const;

private:
    struct Impl;
    explicit Physics(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/// @brief For Audio::setOcclusionQuery: how much of the way from a sound to the ears is blocked,
/// by a few rays. `physics` must outlive its use; take it back with setOcclusionQuery({}).
[[nodiscard]] std::function<f32(const glm::vec3& sound, const glm::vec3& listener)> soundOcclusion(const Physics& physics,
                                                                                                 QueryFilter filter = {});

} // namespace iroha
