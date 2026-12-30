// The physics world on Jolt Physics. This file alone sees Jolt, and is compiled like it: with AVX2
// and without RTTI (engine/CMakeLists.txt).

#include "iroha/physics/physics.hpp"

#include "physics/cloth_solver.hpp"
#include "iroha/core/log.hpp"

#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyActivationListener.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseQuery.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/PhysicsMaterialSimple.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Constraints/DistanceConstraint.h>
#include <Jolt/Physics/Constraints/FixedConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>
#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/SoftBody/SoftBodyContactListener.h>
#include <Jolt/Physics/SoftBody/SoftBodyManifold.h>
#include <Jolt/Physics/Vehicle/MotorcycleController.h>
#include <Jolt/Physics/Vehicle/VehicleCollisionTester.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>
#include <Jolt/RegisterTypes.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace iroha {

namespace {

// -- Conversions --------------------------------------------------------------------------------

JPH::Vec3 toJolt(const glm::vec3& v) { return {v.x, v.y, v.z}; }
JPH::Quat toJolt(const glm::quat& q) {
    const f32 length = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (!(length > 1e-6f)) return JPH::Quat::sIdentity();
    return {q.x / length, q.y / length, q.z / length, q.w / length};
}
glm::vec3 fromJolt(JPH::Vec3Arg v) { return {v.GetX(), v.GetY(), v.GetZ()}; }
glm::quat fromJolt(JPH::QuatArg q) { return glm::quat(q.GetW(), q.GetX(), q.GetY(), q.GetZ()); }

bool finite(f32 v) { return std::isfinite(v); }
bool finite(const glm::vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
bool finite(const glm::quat& q) { return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w); }

bool hasAvx2() {
#ifdef _MSC_VER
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    constexpr int kFmaXsaveAvxF16c = (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29);
    if ((info[2] & kFmaXsaveAvxF16c) != kFmaXsaveAvxF16c) return false;
    if ((_xgetbv(0) & 6) != 6) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#elif defined(__x86_64__) || defined(__i386__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return true;
#endif
}

void trace(const char* format, ...) {
    char text[512];
    va_list list;
    va_start(list, format);
    std::vsnprintf(text, sizeof text, format, list);
    va_end(list);
    log::warn("Physics: {}", text);
}

// Jolt's global registry, shared by all worlds.
std::mutex gJoltMutex;
u32 gJoltUsers = 0;

void retainJolt() {
    const std::lock_guard lock(gJoltMutex);
    if (gJoltUsers++ > 0) return;
    JPH::RegisterDefaultAllocator();
    JPH::Trace = trace;
    JPH::Factory::sInstance = new JPH::Factory;
    JPH::RegisterTypes();
}

void releaseJolt() {
    const std::lock_guard lock(gJoltMutex);
    if (--gJoltUsers > 0) return;
    JPH::UnregisterTypes();
    delete JPH::Factory::sInstance;
    JPH::Factory::sInstance = nullptr;
}

// -- Layers -------------------------------------------------------------------------------------

constexpr JPH::ObjectLayer kMoving = kPhysicsLayers; // bit: not static
constexpr JPH::BroadPhaseLayer kStaticPhase(0), kMovingPhase(1);

JPH::ObjectLayer objectLayer(u8 layer, bool moving) {
    return static_cast<JPH::ObjectLayer>((layer % kPhysicsLayers) | (moving ? kMoving : 0u));
}

struct Phases final : JPH::BroadPhaseLayerInterface {
    [[nodiscard]] JPH::uint GetNumBroadPhaseLayers() const override { return 2; }
    [[nodiscard]] JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override {
        return (layer & kMoving) != 0 ? kMovingPhase : kStaticPhase;
    }
};

struct LayerVsPhase final : JPH::ObjectVsBroadPhaseLayerFilter {
    [[nodiscard]] bool ShouldCollide(JPH::ObjectLayer layer, JPH::BroadPhaseLayer phase) const override {
        return (layer & kMoving) != 0 || phase == kMovingPhase;
    }
};

struct LayerPairs final : JPH::ObjectLayerPairFilter {
    std::array<u32, kPhysicsLayers> masks;
    LayerPairs() { masks.fill(0xFFFFu); }
    [[nodiscard]] bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override {
        if (((a | b) & kMoving) == 0) return false;
        return (masks[a % kPhysicsLayers] >> (b % kPhysicsLayers) & 1u) != 0;
    }
};

// -- Things -------------------------------------------------------------------------------------

/// Slots with a generation each. Pointers stay good until the next add.
template <class T, class H>
struct Slots {
    struct Slot {
        T value;
        u32 generation = 1;
        bool used = false;
    };
    std::vector<Slot> slots;
    std::vector<u32> unused;
    u32 count = 0;

    H add(T value) {
        u32 i;
        if (unused.empty()) {
            i = static_cast<u32>(slots.size());
            slots.emplace_back();
        } else {
            i = unused.back();
            unused.pop_back();
        }
        slots[i].value = std::move(value);
        slots[i].used = true;
        ++count;
        return {i, slots[i].generation};
    }
    void remove(H h) {
        if (!get(h)) return;
        Slot& s = slots[h.index];
        s.value = T{};
        s.used = false;
        ++s.generation;
        unused.push_back(h.index);
        --count;
    }
    T* get(H h) { return h.index < slots.size() && slots[h.index].used && slots[h.index].generation == h.generation ? &slots[h.index].value : nullptr; }
    const T* get(H h) const { return const_cast<Slots*>(this)->get(h); }
    H handle(u32 i) const { return {i, slots[i].generation}; }
};

struct BodySlot {
    JPH::BodyID id;
    BodyType type = BodyType::Static;
    std::vector<PhysicsShape> shapes;
    glm::vec3 scale{1.f};
    BodyPose before, now;
    f32 mass = 0.f, massGiven = 0.f, density = 500.f, volume = 0.f;
    StepSurface surface = StepSurface::Stone;
    u8 layer = 0;
    bool sensor = false;
    u64 userData = 0;
    std::vector<JointHandle> joints;
    std::vector<BodyHandle> strangers; ///< bodies set not to collide with it
    std::optional<BodyPose> target; ///< kinematic, for the next step
    CharacterHandle character;
    VehicleHandle vehicle;
    glm::vec3 massOffset{0.f};
    f32 linearDamping = 0.f; ///< while it is no vehicle
    bool watched = false;    ///< by watchBlows
    u32 stamp = 0;                  ///< of the last list it is in
};

struct JointSlot {
    JointDesc desc;
    JPH::Ref<JPH::TwoBodyConstraint> constraint;
    u64 pair = 0; ///< key in the set of pairs that do not collide, 0 = none
};

struct CharacterSlot {
    CharacterDesc desc;
    CharacterInput input;
    JPH::Ref<JPH::CharacterVirtual> character;
    BodyHandle body;
    glm::vec3 before{0.f}, now{0.f};
    glm::vec3 walk{0.f};     ///< its own horizontal velocity, relative to the ground
    glm::vec3 velocity{0.f}; ///< as it moved
    glm::vec3 groundNormal{0.f, 1.f, 0.f}; ///< in the last step
    f32 height = 1.8f;
    f32 jumpFor = 0.f;       ///< seconds during which a wanted jump still counts
    bool onGround = false;
    /// Bodies it met, as Impl::pairs counts them. It steps aside before Jolt's own contacts see them.
    struct Met {
        u64 pair = 0;
        f32 since = 0.f; ///< seconds
    };
    std::vector<Met> met;
};

/// Wheels roll over cloth as if it were not there.
struct NoClothFilter final : JPH::BodyFilter {
    JPH::BodyID self;
    [[nodiscard]] bool ShouldCollide(const JPH::BodyID& id) const override { return id != self; }
    [[nodiscard]] bool ShouldCollideLocked(const JPH::Body& body) const override { return !body.IsSoftBody(); }
};

/// Stays where it is: Jolt calls back into it during a step.
struct VehicleData {
    struct Wheel {
        JPH::Ref<JPH::WheelSettingsWV> settings;
        glm::vec3 mount{0.f};  ///< where the spring begins, in the body's space
        glm::vec3 down{0.f, -1.f, 0.f};
        f32 radius = 0.35f;
        f32 rest = 0.f;        ///< the spring's length at rest
        f32 brake = 0.f, handBrake = 0.f; ///< N·m
        f32 share = 0.f;       ///< of the weight, at rest
        f32 grip = 1.f;        ///< on the surface below, set during the step
        struct Pose {
            f32 length = 0.f, steer = 0.f, turn = 0.f; ///< steer: right above 0. turn: radians rolled
            f32 steerBent = 0.f; ///< WheelCondition::bent: it leans, too
        } before, now;
        WheelState state;
    };
    VehicleDesc desc;
    VehicleInput input;
    VehicleCondition condition; ///< with all wheels
    BodyHandle body;
    NoClothFilter ground;
    JPH::Ref<JPH::VehicleConstraint> constraint;
    bool attached = false;
    std::vector<Wheel> wheels;
    glm::vec3 up{0.f, 1.f, 0.f}, forward{0.f, 0.f, -1.f}, right{1.f, 0.f, 0.f};
    f32 wheelBase = 1.f, rearAxle = 0.f; ///< along `forward`: the axle that does not steer
    f32 fullLock = 0.f;    ///< the largest steering angle
    f32 grip = 1.f;        ///< of its tires on average
    f32 steer = 0.f;       ///< -1 to 1
    i32 gear = 0;          ///< shifted to by hand
    f32 shiftFor = 0.f;    ///< seconds the clutch stays open
    VehicleState state;

    [[nodiscard]] JPH::WheeledVehicleController& controller() const { return *static_cast<JPH::WheeledVehicleController*>(constraint->GetController()); }
};

struct VehicleSlot {
    std::unique_ptr<VehicleData> data;
};

struct ClothBodySlot {
    std::unique_ptr<ClothBodyData> data;
};

struct ClothSlot {
    std::unique_ptr<ClothData> data;
};

u64 pairKey(JPH::BodyID a, JPH::BodyID b) {
    u32 x = a.GetIndexAndSequenceNumber(), y = b.GetIndexAndSequenceNumber();
    if (x > y) std::swap(x, y);
    return static_cast<u64>(x) << 32 | y;
}

/// Two bodies that touch, in however many places.
struct Pair {
    i32 places = 0;
    bool begun = false;    ///< told to the app
    bool changed = false;  ///< in the list of pairs to look at
    bool asleep = false;   ///< no longer reported, but still touching
    JPH::BodyID idA, idB;
    Contact contact;
};

glm::vec3 pieceScale(const PhysicsShape& s, const glm::vec3& scale) {
    const glm::quat r = fromJolt(toJolt(s.rotation));
    if (std::abs(r.w) > 0.99999f) return scale;
    glm::vec3 out;
    for (int k = 0; k < 3; ++k) {
        glm::vec3 axis(0.f);
        axis[k] = 1.f;
        out[k] = glm::length(scale * (r * axis));
    }
    return out;
}

struct SolidFilter final : JPH::BodyFilter {
    std::vector<JPH::BodyID> ignore;
    bool sensors = false;
    bool cloth = false;
    SolidFilter() = default;
    SolidFilter(const Slots<BodySlot, BodyHandle>& slots, const QueryFilter& filter) : sensors(filter.sensors) {
        if (const BodySlot* s = slots.get(filter.ignore)) ignore.push_back(s->id);
        for (const BodyHandle h : filter.ignoreAlso) {
            if (const BodySlot* s = slots.get(h)) ignore.push_back(s->id);
        }
    }
    [[nodiscard]] bool ShouldCollide(const JPH::BodyID& id) const override { return std::ranges::find(ignore, id) == ignore.end(); }
    [[nodiscard]] bool ShouldCollideLocked(const JPH::Body& body) const override { return body.IsSoftBody() ? cloth : sensors || !body.IsSensor(); }
};

struct MaskFilter final : JPH::ObjectLayerFilter {
    u32 mask = 0xFFFFu;
    explicit MaskFilter(u32 m) : mask(m) {}
    [[nodiscard]] bool ShouldCollide(JPH::ObjectLayer layer) const override { return (mask >> (layer % kPhysicsLayers) & 1u) != 0; }
};

} // namespace

// -- Shapes ---------------------------------------------------------------------------------------

PhysicsShape PhysicsShape::box(const glm::vec3& halfExtents, const glm::vec3& position) {
    return {.type = PhysicsShapeType::Box, .halfExtents = halfExtents, .position = position};
}
PhysicsShape PhysicsShape::ball(f32 radius, const glm::vec3& position) {
    return {.type = PhysicsShapeType::Ball, .halfExtents = glm::vec3(radius), .position = position};
}
PhysicsShape PhysicsShape::capsule(f32 radius, f32 halfHeight, const glm::vec3& position) {
    return {.type = PhysicsShapeType::Capsule, .halfExtents = {radius, halfHeight, radius}, .position = position};
}
PhysicsShape PhysicsShape::cylinder(f32 radius, f32 halfHeight, const glm::vec3& position) {
    return {.type = PhysicsShapeType::Cylinder, .halfExtents = {radius, halfHeight, radius}, .position = position};
}
PhysicsShape PhysicsShape::of(CollisionGeometryHandle geometry) {
    return {.type = PhysicsShapeType::Geometry, .geometry = geometry};
}

// -- The world ------------------------------------------------------------------------------------

struct Physics::Impl final : JPH::ContactListener, JPH::BodyActivationListener, JPH::SoftBodyContactListener {
    struct Jolt {
        Jolt() { retainJolt(); }
        ~Jolt() { releaseJolt(); }
    } jolt; // first: everything below needs it

    Phases phases;
    LayerVsPhase layerVsPhase;
    LayerPairs layerPairs;
    JPH::TempAllocatorImplWithMallocFallback temporary{16 * 1024 * 1024};
    std::unique_ptr<JPH::JobSystemThreadPool> jobs;
    std::array<JPH::Ref<JPH::PhysicsMaterial>, kStepSurfaceCount> materials;

    mutable std::mutex geometryMutex;
    Slots<JPH::RefConst<JPH::Shape>, CollisionGeometryHandle> geometry;

    JPH::PhysicsSystem system;
    JPH::BodyInterface* bodies = nullptr;
    Slots<BodySlot, BodyHandle> slots;
    Slots<JointSlot, JointHandle> joints;
    Slots<CharacterSlot, CharacterHandle> characters;
    Slots<VehicleSlot, VehicleHandle> vehicles;
    Slots<ClothSlot, ClothHandle> cloths;
    std::function<glm::vec3(const glm::vec3&)> wind;
    std::unordered_map<u64, u32> apart; ///< pairs that do not collide, and by how many joints
    std::vector<JointHandle> breakable;

    std::mutex contactMutex; // the listener is called from the step's threads
    std::unordered_map<u64, Pair> pairs;
    std::vector<u64> changed, resting;
    std::atomic<bool> woke = false; ///< a body woke or went away: look at the resting pairs

    std::vector<Contact> contacts;
    std::vector<Blow> blows, struck; ///< of the last step; as the threads find them
    std::atomic<u32> watched = 0;
    std::vector<BodyHandle> moved, placed, stopping, targeted;
    std::vector<BodyHandle> wasActive;
    u32 stamp = 0;
    f32 stepMs = 0.f;
    bool warned = false;

    explicit Impl(const PhysicsConfig& config) {
        const u32 cores = std::max(std::thread::hardware_concurrency(), 1u);
        const i32 threads = config.threads >= 0 ? std::min(config.threads, 63) : static_cast<i32>(std::min(cores - 1, 7u));
        jobs = std::make_unique<JPH::JobSystemThreadPool>(JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, threads);
        for (u32 k = 0; k < kStepSurfaceCount; ++k)
            materials[k] = new JPH::PhysicsMaterialSimple(toString(static_cast<StepSurface>(k)), JPH::Color::sGrey);
        const u32 maxBodies = std::clamp(config.maxBodies, 16u, 1u << 22);
        const u32 maxContacts = std::clamp(config.maxContacts, 256u, 1u << 20);
        system.Init(maxBodies, 0, 2 * maxContacts, maxContacts, phases, layerVsPhase, layerPairs);
        JPH::PhysicsSettings settings = system.GetPhysicsSettings();
        settings.mPenetrationSlop = 0.005f; // things sink that far into each other; Jolt's 2 cm shows on small ones
        system.SetPhysicsSettings(settings);
        system.SetGravity(toJolt(config.gravity));
        system.SetContactListener(this);
        system.SetBodyActivationListener(this);
        system.SetSoftBodyContactListener(this);
        bodies = &system.GetBodyInterface();
    }

    ~Impl() override {
        system.SetBodyActivationListener(nullptr);
        system.SetContactListener(nullptr);
        system.SetSoftBodyContactListener(nullptr);
        for (auto& s : joints.slots) {
            if (s.used) system.RemoveConstraint(s.value.constraint);
            s.value.constraint = nullptr;
        }
        for (auto& s : vehicles.slots) {
            if (s.used) attach(*s.value.data, false);
            s.value.data = nullptr;
        }
        for (auto& s : characters.slots) s.value.character = nullptr; // takes its body along
        for (auto& s : cloths.slots) {
            if (!s.used) continue;
            if (!s.value.data->alone) bodies->RemoveBody(s.value.data->id);
            bodies->DestroyBody(s.value.data->id);
        }
        for (auto& s : slots.slots) {
            if (!s.used || s.value.character.valid()) continue;
            bodies->RemoveBody(s.value.id);
            bodies->DestroyBody(s.value.id);
        }
    }

    // -- Lookups ----------------------------------------------------------------------------

    BodySlot* get(BodyHandle h) { return slots.get(h); }
    /// A body the app may push around: not a character's.
    BodySlot* own(BodyHandle h) {
        BodySlot* s = slots.get(h);
        return s && !s->character.valid() ? s : nullptr;
    }
    /// Not valid for cloth.
    BodyHandle handle(const JPH::Body& body) const { return body.IsSoftBody() ? BodyHandle{} : slots.handle(static_cast<u32>(body.GetUserData())); }
    BodyHandle handle(JPH::BodyID id) const {
        if (id.IsInvalid() || !system.GetBodyInterfaceNoLock().IsAdded(id)) return {};
        if (system.GetBodyInterfaceNoLock().GetBodyType(id) == JPH::EBodyType::SoftBody) return {};
        return slots.handle(static_cast<u32>(system.GetBodyInterfaceNoLock().GetUserData(id)));
    }

    StepSurface surfaceOf(const JPH::PhysicsMaterial* material, BodyHandle body) const {
        for (u32 k = 0; k < kStepSurfaceCount; ++k) {
            if (materials[k] == material) return static_cast<StepSurface>(k);
        }
        const BodySlot* s = slots.get(body);
        return s ? s->surface : StepSurface::Stone;
    }

    JPH::PhysicsMaterialList materialList() const {
        JPH::PhysicsMaterialList list;
        for (const auto& m : materials) list.push_back(m.GetPtr());
        return list;
    }

    // -- Shapes -----------------------------------------------------------------------------

    static Expected<JPH::RefConst<JPH::Shape>> result(const JPH::ShapeSettings::ShapeResult& r) {
        if (r.HasError()) return makeError(ErrorCode::InvalidArgument, "Physics: {}", std::string_view(r.GetError().c_str()));
        return JPH::RefConst<JPH::Shape>(r.Get());
    }

    Expected<JPH::RefConst<JPH::Shape>> piece(const PhysicsShape& s, const glm::vec3& bodyScale) const {
        const glm::vec3 scale = pieceScale(s, bodyScale), size = glm::abs(scale);
        const glm::vec3 half = s.halfExtents * size;
        const f32 across = s.halfExtents.x * std::max(size.x, size.z);
        constexpr f32 kLeast = 1e-3f; // a millimeter
        const auto bad = [&] { return makeError(ErrorCode::InvalidArgument, "Physics: a shape's size must be positive and finite"); };
        if (!finite(s.halfExtents) || !finite(scale)) return bad();
        switch (s.type) {
            case PhysicsShapeType::Box: {
                if (!(half.x > 0.f && half.y > 0.f && half.z > 0.f)) return bad();
                const glm::vec3 h = glm::max(half, glm::vec3(kLeast));
                const f32 round = std::min(JPH::cDefaultConvexRadius, 0.2f * std::min({h.x, h.y, h.z}));
                return result(JPH::BoxShapeSettings(toJolt(h), round).Create());
            }
            case PhysicsShapeType::Ball: {
                const f32 r = s.halfExtents.x * std::max({size.x, size.y, size.z});
                if (!(r > 0.f)) return bad();
                return result(JPH::SphereShapeSettings(std::max(r, kLeast)).Create());
            }
            case PhysicsShapeType::Capsule: {
                if (!(across > 0.f) || half.y < 0.f) return bad();
                if (half.y < kLeast) return result(JPH::SphereShapeSettings(std::max(across, kLeast)).Create());
                return result(JPH::CapsuleShapeSettings(half.y, std::max(across, kLeast)).Create());
            }
            case PhysicsShapeType::Cylinder: {
                if (!(across > 0.f && half.y > 0.f)) return bad();
                const f32 r = std::max(across, kLeast), h = std::max(half.y, kLeast);
                return result(JPH::CylinderShapeSettings(h, r, std::min(JPH::cDefaultConvexRadius, 0.2f * std::min(r, h))).Create());
            }
            case PhysicsShapeType::Geometry: {
                JPH::RefConst<JPH::Shape> shape;
                {
                    const std::lock_guard lock(geometryMutex);
                    if (const auto* g = geometry.get(s.geometry)) shape = *g;
                }
                if (!shape) return makeError(ErrorCode::InvalidArgument, "Physics: the shape's geometry does not exist (any more)");
                if (scale == glm::vec3(1.f)) return shape;
                if (!(size.x > 0.f && size.y > 0.f && size.z > 0.f)) return bad();
                const JPH::Vec3 wanted = toJolt(scale);
                return result(JPH::ScaledShapeSettings(shape, shape->MakeScaleValid(wanted)).Create());
            }
        }
        return bad();
    }

    Expected<JPH::RefConst<JPH::Shape>> shape(std::span<const PhysicsShape> pieces, const glm::vec3& scale, const glm::vec3& massOffset) const {
        auto s = shape(pieces, scale);
        if (!s || massOffset == glm::vec3(0.f) || (*s)->MustBeStatic()) return s;
        return result(JPH::OffsetCenterOfMassShapeSettings(toJolt(massOffset * scale), *s).Create());
    }

    Expected<JPH::RefConst<JPH::Shape>> shape(std::span<const PhysicsShape> pieces, const glm::vec3& scale) const {
        if (pieces.empty()) return makeError(ErrorCode::InvalidArgument, "Physics: a body needs at least one shape");
        std::vector<JPH::RefConst<JPH::Shape>> made;
        for (const PhysicsShape& p : pieces) {
            if (!finite(p.position) || !finite(p.rotation)) return makeError(ErrorCode::InvalidArgument, "Physics: a shape's place is not finite");
            auto s = piece(p, scale);
            if (!s) return Unexpected(s.error());
            made.push_back(std::move(*s));
        }
        if (made.size() == 1) {
            const JPH::Vec3 at = toJolt(pieces[0].position * scale);
            const JPH::Quat turn = toJolt(pieces[0].rotation);
            if (at == JPH::Vec3::sZero() && turn == JPH::Quat::sIdentity()) return made[0];
            return result(JPH::RotatedTranslatedShapeSettings(at, turn, made[0]).Create());
        }
        JPH::StaticCompoundShapeSettings all;
        for (usize k = 0; k < made.size(); ++k) all.AddShape(toJolt(pieces[k].position * scale), toJolt(pieces[k].rotation), made[k]);
        return result(all.Create());
    }

    /// Mass and inertia for a dynamic body.
    static JPH::MassProperties massOf(const JPH::Shape& shape, f32 mass) {
        JPH::MassProperties m = shape.GetMassProperties();
        m.ScaleToMass(mass);
        return m;
    }

    CollisionGeometryHandle keep(JPH::RefConst<JPH::Shape> s) {
        const std::lock_guard lock(geometryMutex);
        return geometry.add(std::move(s));
    }

    // -- Bodies -----------------------------------------------------------------------------

    void wakeAround(const JPH::BodyID& id) {
        JPH::AABox box = bodies->GetTransformedShape(id).GetWorldSpaceBounds();
        box.ExpandBy(JPH::Vec3::sReplicate(0.1f));
        bodies->ActivateBodiesInAABox(box, {}, {});
    }

    void removeJoint(JointHandle h) {
        JointSlot* j = joints.get(h);
        if (!j) return;
        for (const BodyHandle b : {j->desc.a, j->desc.b}) {
            if (BodySlot* s = slots.get(b)) {
                std::erase(s->joints, h);
                bodies->ActivateBody(s->id);
                if (j->pair != 0) bodies->InvalidateContactCache(s->id);
            }
        }
        if (j->pair != 0) rejoin(j->pair);
        system.RemoveConstraint(j->constraint);
        std::erase(breakable, h);
        joints.remove(h);
    }

    void rejoin(u64 pair) {
        if (const auto it = apart.find(pair); it != apart.end() && --it->second == 0) apart.erase(it);
    }
    /// Before a body goes.
    void forget(BodyHandle h) {
        BodySlot& s = *slots.get(h);
        for (const BodyHandle o : s.strangers) {
            if (BodySlot* other = slots.get(o)) {
                std::erase(other->strangers, h);
                rejoin(pairKey(s.id, other->id));
            }
        }
        s.strangers.clear();
    }

    // -- Vehicles ---------------------------------------------------------------------------

    void attach(VehicleData& v, bool on) {
        if (v.attached == on || !v.constraint) return;
        v.attached = on;
        if (on) {
            system.AddConstraint(v.constraint);
            system.AddStepListener(v.constraint);
        } else {
            system.RemoveStepListener(v.constraint);
            system.RemoveConstraint(v.constraint);
        }
    }
    void rebuild(VehicleData& v);
    void driveVehicle(VehicleData& v, f32 dt, f32 substep);
    void readVehicle(VehicleData& v, f32 dt, f32 substep);

    // -- Cloth ------------------------------------------------------------------------------

    Slots<ClothBodySlot, ClothBodyHandle> clothBodies;
    /// These alone, while the world stands still.
    void stepAlone(std::span<ClothData* const> cloths, f32 dt);
    void each(u32 count, const std::function<void(u32)>& work) {
        if (count < 2) {
            if (count == 1) work(0);
            return;
        }
        JPH::JobSystem::Barrier* barrier = jobs->CreateBarrier();
        std::atomic<u32> next{0};
        const auto some = [&] {
            for (u32 k = next++; k < count; k = next++) work(k);
        };
        const u32 threads = std::min(count, static_cast<u32>(std::max(jobs->GetMaxConcurrency(), 1)));
        for (u32 t = 1; t < threads; ++t) barrier->AddJob(jobs->CreateJob("cloth", JPH::Color::sGreen, some));
        some();
        jobs->WaitForJobs(barrier);
        jobs->DestroyBarrier(barrier);
    }

    ClothData* cloth(ClothHandle h) const {
        const ClothSlot* s = cloths.get(h);
        return s ? s->data.get() : nullptr;
    }
    JPH::Body& softOf(const ClothData& c) const { return *system.GetBodyLockInterfaceNoLock().TryGetBody(c.id); }
    void hold(ClothData& c, const ClothPin& pin, u32 particle);
    void readyCloth(ClothData& c);
    bool awake(const ClothData& c) const { return c.fine ? c.awake : bodies->IsActive(c.id); }
    void wake(ClothData& c);
    void reweave(ClothData& c);
    bool weaveAgain(ClothData& c) const;

    JPH::SoftBodyValidateResult OnSoftBodyContactValidate(const JPH::Body& soft, const JPH::Body& other, JPH::SoftBodyContactSettings& how) override {
        const ClothData& c = *cloths.slots[static_cast<usize>(soft.GetUserData())].value.data;
        if (c.fine && !c.stepping) return JPH::SoftBodyValidateResult::RejectContact; // see Physics::step
        if (c.still) how.mInvMassScale2 = how.mInvInertiaScale2 = 0.f;
        if (c.alone && !c.toldOf(other.GetID())) {
            const BodySlot* s = slots.get(handle(other)); // its wearer is one, and others are not that wide
            if (s && s->character.valid()) return JPH::SoftBodyValidateResult::RejectContact;
        }
        return c.collidesWith(other.GetID()) ? JPH::SoftBodyValidateResult::AcceptContact : JPH::SoftBodyValidateResult::RejectContact;
    }
    void OnSoftBodyContactAdded(const JPH::Body& soft, const JPH::SoftBodyManifold& manifold) override {
        ClothData& c = *cloths.slots[static_cast<usize>(soft.GetUserData())].value.data;
        u32 touching = 0;
        for (const JPH::SoftBodyVertex& v : manifold.GetVertices()) touching += manifold.HasContact(v) ? 1u : 0u;
        c.touching = std::max(c.touching, touching);
    }

    // -- Contacts (called from many threads) --------------------------------------------------

    JPH::ValidateResult OnContactValidate(const JPH::Body& a, const JPH::Body& b, JPH::RVec3Arg, const JPH::CollideShapeResult&) override {
        return !apart.empty() && apart.contains(pairKey(a.GetID(), b.GetID())) ? JPH::ValidateResult::RejectAllContactsForThisBodyPair
                                                                              : JPH::ValidateResult::AcceptAllContactsForThisBodyPair;
    }

    /// A character does not stop what is heavier than it: a car goes on.
    void runOver(const JPH::Body& a, const JPH::Body& b, JPH::ContactSettings& settings) const {
        const auto over = [&](const JPH::Body& body, const JPH::Body& other) {
            const BodySlot *s = slots.get(handle(body)), *o = slots.get(handle(other));
            const CharacterSlot* c = s && o ? characters.get(o->character) : nullptr;
            const JPH::Vec3 way = other.GetCenterOfMassPosition() - body.GetCenterOfMassPosition();
            return c && s->type == BodyType::Dynamic && s->mass > c->desc.mass && body.GetLinearVelocity().Dot(way) > 2.5f * way.Length();
        };
        if (over(a, b)) settings.mInvMassScale1 = settings.mInvInertiaScale1 = 0.f;
        if (over(b, a)) settings.mInvMassScale2 = settings.mInvInertiaScale2 = 0.f;
    }

    void OnContactPersisted(const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& manifold, JPH::ContactSettings& settings) override {
        runOver(a, b, settings);
        if (watched > 0 && !settings.mIsSensor) strike(a, b, manifold);
    }

    void strike(const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& manifold) {
        const BodyHandle ha = handle(a), hb = handle(b);
        const BodySlot *sa = slots.get(ha), *sb = slots.get(hb);
        if (!(sa && sa->watched) && !(sb && sb->watched)) return;
        const JPH::uint count = manifold.mRelativeContactPointsOn1.size();
        JPH::Vec3 at = JPH::Vec3::sZero();
        for (JPH::uint k = 0; k < count; ++k) at += manifold.GetWorldSpaceContactPointOn1(k);
        at /= static_cast<float>(std::max(count, 1u));
        const JPH::Vec3 n = manifold.mWorldSpaceNormal, over = a.GetPointVelocity(at) - b.GetPointVelocity(at);
        const f32 speed = over.Dot(n);
        const JPH::Vec3 slide = over - n * speed;
        const bool deep = manifold.mPenetrationDepth > -0.01f; // else it only comes close
        if (speed < 0.5f && !(deep && slide.LengthSq() > 2.25f)) return;
        const auto give = [&](const JPH::Body& body) {
            if (!body.IsDynamic()) return 0.f;
            const JPH::Vec3 turn = (at - body.GetCenterOfMassPosition()).Cross(n);
            return body.GetMotionProperties()->GetInverseMass() + turn.Dot(body.GetInverseInertia().Multiply3x3(turn));
        };
        const f32 inverse = give(a) + give(b);
        Blow i{.body = ha, .other = hb, .position = fromJolt(at), .normal = -fromJolt(n), .speed = std::max(speed, 0.f), .mass = inverse > 0.f ? 1.f / inverse : 0.f,
                 .slide = fromJolt(slide), .radius = 0.f, .surface = surfaceOf(b.GetShape()->GetMaterial(manifold.mSubShapeID2), hb)};
        for (JPH::uint k = 0; k < count; ++k) i.radius = std::max(i.radius, (manifold.GetWorldSpaceContactPointOn1(k) - at).Length());
        const std::lock_guard lock(contactMutex);
        if (sa && sa->watched) struck.push_back(i);
        if (!sb || !sb->watched) return;
        std::swap(i.body, i.other);
        i.normal = -i.normal;
        i.slide = -i.slide;
        i.surface = surfaceOf(a.GetShape()->GetMaterial(manifold.mSubShapeID1), ha);
        struck.push_back(i);
    }

    void OnContactAdded(const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& manifold, JPH::ContactSettings& settings) override {
        runOver(a, b, settings);
        if (watched > 0 && !settings.mIsSensor) strike(a, b, manifold);
        const u64 key = pairKey(a.GetID(), b.GetID());
        const std::lock_guard lock(contactMutex);
        Pair& p = pairs[key];
        ++p.places;
        if (!p.changed) {
            p.changed = true;
            changed.push_back(key);
        }
        if (p.begun) return;
        const JPH::Vec3 at = manifold.GetWorldSpaceContactPointOn1(0);
        const f32 speed = std::max((a.GetPointVelocity(at) - b.GetPointVelocity(at)).Dot(manifold.mWorldSpaceNormal), 0.f);
        if (p.places > 1 && speed <= p.contact.speed) return; // the hardest of several places
        const auto inverseMass = [](const JPH::Body& body) { return body.IsDynamic() ? body.GetMotionProperties()->GetInverseMass() : 0.f; };
        const f32 inverse = inverseMass(a) + inverseMass(b);
        p.idA = a.GetID();
        p.idB = b.GetID();
        Contact& c = p.contact;
        c.a = handle(a);
        c.b = handle(b);
        c.sensor = settings.mIsSensor;
        c.position = fromJolt(at);
        c.normal = fromJolt(manifold.mWorldSpaceNormal);
        c.speed = speed;
        c.mass = inverse > 0.f ? 1.f / inverse : 0.f;
        c.surfaceA = surfaceOf(a.GetShape()->GetMaterial(manifold.mSubShapeID1), c.a);
        c.surfaceB = surfaceOf(b.GetShape()->GetMaterial(manifold.mSubShapeID2), c.b);
    }

    void part(u64 key) {
        const auto it = pairs.find(key);
        if (it == pairs.end()) return;
        --it->second.places;
        if (!it->second.changed) {
            it->second.changed = true;
            changed.push_back(key);
        }
    }

    /// What a character ran into, or was run into by, in its last move. `velocity`: its own before that.
    void meet(CharacterSlot& c, const glm::vec3& velocity, f32 dt) {
        for (CharacterSlot::Met& m : c.met) m.since += dt;
        const BodyHandle self = c.body;
        const JPH::BodyID id = slots.get(self)->id;
        for (const JPH::CharacterContact& k : c.character->GetActiveContacts()) {
            if (!k.mHadCollision || k.mIsSensorB || k.mBodyB.IsInvalid() || k.mMotionTypeB == JPH::EMotionType::Static) continue;
            const BodyHandle other = handle(k.mBodyB);
            const BodySlot* s = slots.get(other);
            if (!s) continue;
            const u64 key = pairKey(id, k.mBodyB);
            if (const auto it = std::ranges::find(c.met, key, &CharacterSlot::Met::pair); it != c.met.end()) {
                it->since = 0.f;
                continue;
            }
            c.met.push_back({key, 0.f});
            Pair& p = pairs[key];
            ++p.places;
            if (!p.changed) {
                p.changed = true;
                changed.push_back(key);
            }
            if (p.begun) continue;
            p.idA = id;
            p.idB = k.mBodyB;
            const f32 mass = s->type == BodyType::Dynamic ? s->mass : std::numeric_limits<f32>::max();
            p.contact = {.a = self,
                         .b = other,
                         .position = fromJolt(k.mPosition),
                         .normal = -fromJolt(k.mContactNormal),
                         .speed = std::max(glm::dot(fromJolt(k.mLinearVelocity) - velocity, fromJolt(k.mContactNormal)), 0.f),
                         .mass = std::min(mass, c.desc.mass),
                         .surfaceA = StepSurface::Dirt,
                         .surfaceB = surfaceOf(k.mMaterial, other)};
        }
        std::erase_if(c.met, [&](const CharacterSlot::Met& m) {
            if (m.since < 0.1f) return false; // it may only have bounced
            part(m.pair);
            return true;
        });
    }

    /// Light things that fly at a character. They bounce off its inner body, instead of it making way.
    void leaveFlying(const CharacterSlot& c, f32 dt, std::vector<BodyHandle>& out) const {
        const glm::vec3 feet = c.now, half(c.desc.radius + 0.1f, 0.5f * c.height + 0.1f, c.desc.radius + 0.1f), middle = feet + glm::vec3(0.f, 0.5f * c.height, 0.f);
        const f32 reach = 60.f * dt;
        JPH::AllHitCollisionCollector<JPH::CollideShapeBodyCollector> all;
        system.GetBroadPhaseQuery().CollideAABox(JPH::AABox(toJolt(middle - half - reach), toJolt(middle + half + reach)), all);
        for (const JPH::BodyID id : all.mHits) {
            const BodyHandle h = handle(id);
            const BodySlot* s = slots.get(h);
            if (!s || s->type != BodyType::Dynamic || s->sensor || s->mass > c.desc.mass) continue;
            const glm::vec3 velocity = fromJolt(bodies->GetLinearVelocity(id)) - c.velocity;
            glm::vec3 way = middle - fromJolt(bodies->GetCenterOfMassPosition(id));
            way.y -= std::clamp(way.y, c.desc.radius - 0.5f * c.height, 0.5f * c.height - c.desc.radius); // to its axis
            const f32 distance = glm::length(way);
            if (distance > 1e-3f && glm::dot(velocity, way) > 2.5f * distance) out.push_back(h);
        }
    }

    void OnContactRemoved(const JPH::SubShapeIDPair& pair) override {
        const std::lock_guard lock(contactMutex);
        part(pairKey(pair.GetBody1ID(), pair.GetBody2ID()));
    }

    /// Turn what happened in the many places into one event for each two bodies.
    void collectContacts() {
        contacts.clear();
        blows.clear();
        std::swap(blows, struck);
        std::ranges::sort(blows, [](const Blow& a, const Blow& b) { // the threads found them in any order
            const auto key = [](const Blow& i) { return std::make_tuple(i.body.index, i.other.index, i.position.x, i.position.y, i.position.z); };
            return key(a) < key(b);
        });
        if (woke.exchange(false)) {
            for (const u64 key : resting) {
                if (Pair& p = pairs[key]; !p.changed) {
                    p.changed = true;
                    changed.push_back(key);
                }
            }
            resting.clear();
        }
        std::ranges::sort(changed); // the threads found them in any order
        for (const u64 key : changed) {
            const auto it = pairs.find(key);
            Pair& p = it->second;
            p.changed = false;
            if (!p.begun) {
                p.begun = true;
                p.contact.began = true;
                contacts.push_back(p.contact);
            }
            if (p.places > 0) {
                p.asleep = false;
                continue;
            }
            if (slots.get(p.contact.a) && slots.get(p.contact.b)) {
                // Bodies that fall asleep stop reporting what they touch, and take a step after waking.
                const bool active = bodies->IsActive(p.idA) || bodies->IsActive(p.idB);
                if (!active || p.asleep) {
                    if (active) woke = true; // decide in the next step
                    p.asleep = !active;
                    resting.push_back(key);
                    continue;
                }
            }
            Contact ended = p.contact;
            ended.began = false;
            ended.speed = 0.f;
            contacts.push_back(ended);
            pairs.erase(it);
        }
        changed.clear();
    }

    void OnBodyActivated(const JPH::BodyID&, JPH::uint64) override { woke = true; }
    void OnBodyDeactivated(const JPH::BodyID&, JPH::uint64) override {}
};

Physics::Physics(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Physics::~Physics() = default;

Expected<std::unique_ptr<Physics>> Physics::create(const PhysicsConfig& config) {
    if (!hasAvx2()) return makeError(ErrorCode::Unsupported, "Physics: the processor lacks AVX2");
    if (!finite(config.gravity)) return makeError(ErrorCode::InvalidArgument, "Physics: the gravity is not finite");
    return std::unique_ptr<Physics>(new Physics(std::make_unique<Impl>(config)));
}

// -- Geometry -------------------------------------------------------------------------------------

Expected<CollisionGeometryHandle> Physics::createHull(std::span<const glm::vec3> points) {
    if (points.size() < 4) return makeError(ErrorCode::InvalidArgument, "Physics::createHull: at least 4 points are needed");
    JPH::Array<JPH::Vec3> p;
    p.reserve(points.size());
    glm::vec3 lo(std::numeric_limits<f32>::max()), hi(-lo);
    for (const glm::vec3& v : points) {
        if (!finite(v)) return makeError(ErrorCode::InvalidArgument, "Physics::createHull: a point is not finite");
        p.push_back(toJolt(v));
        lo = glm::min(lo, v);
        hi = glm::max(hi, v);
    }
    const glm::vec3 size = hi - lo;
    JPH::ConvexHullShapeSettings settings(p, std::min(JPH::cDefaultConvexRadius, 0.05f * std::min({size.x, size.y, size.z})));
    auto s = Impl::result(settings.Create());
    if (!s) return Unexpected(s.error());
    return impl_->keep(std::move(*s));
}

Expected<CollisionGeometryHandle> Physics::createMesh(std::span<const glm::vec3> vertices, std::span<const u32> indices,
                                                      std::span<const StepSurface> surfaces) {
    if (vertices.empty() || indices.size() < 3 || indices.size() % 3 != 0)
        return makeError(ErrorCode::InvalidArgument, "Physics::createMesh: no triangles, or indices that are not a multiple of 3");
    if (!surfaces.empty() && surfaces.size() != indices.size() / 3)
        return makeError(ErrorCode::InvalidArgument, "Physics::createMesh: {} surfaces for {} triangles", surfaces.size(), indices.size() / 3);
    JPH::VertexList v;
    v.reserve(vertices.size());
    for (const glm::vec3& p : vertices) {
        if (!finite(p)) return makeError(ErrorCode::InvalidArgument, "Physics::createMesh: a vertex is not finite");
        v.push_back(JPH::Float3(p.x, p.y, p.z));
    }
    JPH::IndexedTriangleList t;
    t.reserve(indices.size() / 3);
    for (usize i = 0; i + 2 < indices.size(); i += 3) {
        if (std::max({indices[i], indices[i + 1], indices[i + 2]}) >= vertices.size())
            return makeError(ErrorCode::InvalidArgument, "Physics::createMesh: an index is out of range");
        const u32 material = surfaces.empty() ? 0u : std::min(static_cast<u32>(surfaces[i / 3]), kStepSurfaceCount - 1);
        t.push_back(JPH::IndexedTriangle(indices[i], indices[i + 1], indices[i + 2], material));
    }
    JPH::PhysicsMaterialList list;
    if (!surfaces.empty()) list = impl_->materialList();
    auto s = Impl::result(JPH::MeshShapeSettings(std::move(v), std::move(t), std::move(list)).Create());
    if (!s) return Unexpected(s.error());
    return impl_->keep(std::move(*s));
}

Expected<CollisionGeometryHandle> Physics::createHeightField(const HeightFieldDesc& desc) {
    const glm::uvec2 n = desc.size;
    if (n.x < 2 || n.y < 2 || n.x > 16384 || n.y > 16384 || desc.heights.size() != static_cast<usize>(n.x) * n.y)
        return makeError(ErrorCode::InvalidArgument, "Physics::createHeightField: {} heights for {} x {} samples (2 to 16384 each way)",
                         desc.heights.size(), n.x, n.y);
    if (!(desc.spacing.x > 0.f && desc.spacing.y > 0.f) || !finite(desc.spacing.x) || !finite(desc.spacing.y))
        return makeError(ErrorCode::InvalidArgument, "Physics::createHeightField: the spacing must be positive");
    const usize squares = static_cast<usize>(n.x - 1) * (n.y - 1);
    if (!desc.surfaces.empty() && desc.surfaces.size() != squares)
        return makeError(ErrorCode::InvalidArgument, "Physics::createHeightField: {} surfaces for {} squares", desc.surfaces.size(), squares);
    // Jolt wants a square of blocks; the rest are holes.
    JPH::HeightFieldShapeSettings s;
    s.mBlockSize = 4;
    const u32 side = std::max((std::max(n.x, n.y) + s.mBlockSize - 1) / s.mBlockSize, 2u) * s.mBlockSize;
    s.mSampleCount = side;
    s.mHeightSamples.resize(static_cast<usize>(side) * side, JPH::HeightFieldShapeConstants::cNoCollisionValue);
    bool any = false;
    for (u32 z = 0; z < n.y; ++z) {
        for (u32 x = 0; x < n.x; ++x) {
            const f32 h = desc.heights[static_cast<usize>(z) * n.x + x];
            if (std::isnan(h)) continue;
            if (!finite(h)) return makeError(ErrorCode::InvalidArgument, "Physics::createHeightField: a height is infinite");
            s.mHeightSamples[static_cast<usize>(z) * side + x] = h;
            any = true;
        }
    }
    if (!any) return makeError(ErrorCode::InvalidArgument, "Physics::createHeightField: nothing but holes");
    s.mOffset = JPH::Vec3(-0.5f * static_cast<f32>(n.x - 1) * desc.spacing.x, 0.f, -0.5f * static_cast<f32>(n.y - 1) * desc.spacing.y);
    s.mScale = JPH::Vec3(desc.spacing.x, 1.f, desc.spacing.y);
    s.mBitsPerSample = s.CalculateBitsPerSampleForError(0.002f);
    if (!desc.surfaces.empty()) {
        s.mMaterials = impl_->materialList();
        s.mMaterialIndices.resize(static_cast<usize>(side - 1) * (side - 1), u8{0});
        for (u32 z = 0; z + 1 < n.y; ++z) {
            for (u32 x = 0; x + 1 < n.x; ++x) {
                const u32 k = static_cast<u32>(desc.surfaces[static_cast<usize>(z) * (n.x - 1) + x]);
                s.mMaterialIndices[static_cast<usize>(z) * (side - 1) + x] = static_cast<u8>(std::min(k, kStepSurfaceCount - 1));
            }
        }
    }
    auto shape = Impl::result(s.Create());
    if (!shape) return Unexpected(shape.error());
    return impl_->keep(std::move(*shape));
}

void Physics::destroyGeometry(CollisionGeometryHandle geometry) {
    const std::lock_guard lock(impl_->geometryMutex);
    impl_->geometry.remove(geometry);
}

// -- Bodies ---------------------------------------------------------------------------------------

Expected<BodyHandle> Physics::createBody(const BodyDesc& desc) {
    Impl& d = *impl_;
    if (!finite(desc.position) || !finite(desc.rotation) || !finite(desc.velocity) || !finite(desc.angularVelocity) || !finite(desc.mass) ||
        !finite(desc.massOffset) || !finite(desc.density) || !finite(desc.friction) || !finite(desc.bounce))
        return makeError(ErrorCode::InvalidArgument, "Physics::createBody: a value is not finite");
    auto shape = d.shape(desc.shapes, desc.scale, desc.massOffset);
    if (!shape) return Unexpected(shape.error());
    const bool still = desc.type == BodyType::Static;
    if (!still && (*shape)->MustBeStatic() && desc.type == BodyType::Dynamic)
        return makeError(ErrorCode::InvalidArgument, "Physics::createBody: triangle meshes and height fields cannot be Dynamic: use createHull");

    BodySlot s;
    s.type = desc.type;
    s.shapes = desc.shapes;
    s.scale = desc.scale;
    s.massOffset = desc.massOffset;
    s.linearDamping = std::max(desc.linearDamping, 0.f);
    s.now = s.before = {desc.position, fromJolt(toJolt(desc.rotation))};
    s.volume = (*shape)->MustBeStatic() ? 0.f : (*shape)->GetVolume();
    s.massGiven = std::max(desc.mass, 0.f);
    s.density = std::max(desc.density, 1e-3f);
    s.surface = desc.surface;
    s.layer = static_cast<u8>(desc.layer % kPhysicsLayers);
    s.sensor = desc.sensor;
    s.userData = desc.userData;

    JPH::BodyCreationSettings b(*shape, toJolt(s.now.position), toJolt(s.now.rotation), JPH::EMotionType::Static, objectLayer(s.layer, !still));
    if (!still) {
        b.mMotionType = desc.type == BodyType::Dynamic ? JPH::EMotionType::Dynamic : JPH::EMotionType::Kinematic;
        b.mLinearVelocity = toJolt(desc.velocity);
        b.mAngularVelocity = toJolt(desc.angularVelocity);
        b.mOverrideMassProperties = JPH::EOverrideMassProperties::MassAndInertiaProvided;
        if ((*shape)->MustBeStatic()) { // kinematic: never used
            b.mMassPropertiesOverride.mMass = s.mass = 1.f;
            b.mMassPropertiesOverride.mInertia = JPH::Mat44::sIdentity();
        } else {
            s.mass = std::max(s.massGiven > 0.f ? s.massGiven : s.volume * s.density, 1e-4f);
            b.mMassPropertiesOverride = Impl::massOf(**shape, s.mass);
        }
        if (desc.lockRotation)
            b.mAllowedDOFs = JPH::EAllowedDOFs::TranslationX | JPH::EAllowedDOFs::TranslationY | JPH::EAllowedDOFs::TranslationZ;
        b.mMotionQuality = desc.continuous ? JPH::EMotionQuality::LinearCast : JPH::EMotionQuality::Discrete;
        b.mLinearDamping = std::max(desc.linearDamping, 0.f);
        b.mAngularDamping = std::max(desc.angularDamping, 0.f);
        b.mGravityFactor = desc.gravityFactor;
        b.mAllowSleeping = desc.canSleep;
    }
    b.mIsSensor = desc.sensor;
    b.mFriction = std::max(desc.friction, 0.f);
    b.mRestitution = std::clamp(desc.bounce, 0.f, 1.f);

    const BodyHandle h = d.slots.add(std::move(s));
    b.mUserData = h.index;
    const JPH::BodyID id = d.bodies->CreateAndAddBody(b, still ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
    if (id.IsInvalid()) {
        d.slots.remove(h);
        return makeError(ErrorCode::OutOfMemory, "Physics::createBody: more than {} bodies (PhysicsConfig::maxBodies)", d.system.GetMaxBodies());
    }
    d.slots.get(h)->id = id;
    return h;
}

void Physics::destroyBody(BodyHandle body) {
    Impl& d = *impl_;
    BodySlot* s = d.own(body);
    if (!s) return;
    const std::vector<JointHandle> attached = s->joints;
    for (const JointHandle j : attached) d.removeJoint(j);
    destroyVehicle(s->vehicle);
    watchBlows(body, false);
    d.forget(body);
    d.wakeAround(s->id);
    d.bodies->RemoveBody(s->id);
    d.bodies->DestroyBody(s->id);
    d.slots.remove(body);
    d.woke = true;
}

bool Physics::valid(BodyHandle body) const { return impl_->get(body) != nullptr; }

BodyPose Physics::pose(BodyHandle body, f32 alpha) const {
    const BodySlot* s = impl_->get(body);
    if (!s) return {};
    if (s->character.valid()) return {state(s->character, alpha).position, {1.f, 0.f, 0.f, 0.f}};
    if (alpha >= 1.f) return s->now;
    const f32 t = std::max(alpha, 0.f);
    return {glm::mix(s->before.position, s->now.position, t), glm::slerp(s->before.rotation, s->now.rotation, t)};
}

void Physics::setPose(BodyHandle body, const BodyPose& pose) {
    Impl& d = *impl_;
    BodySlot* s = d.own(body);
    if (!s || !finite(pose.position) || !finite(pose.rotation)) return;
    d.wakeAround(s->id); // what lay on it
    s->now = s->before = {pose.position, fromJolt(toJolt(pose.rotation))};
    s->target.reset();
    const bool still = s->type == BodyType::Static;
    d.bodies->SetPositionAndRotation(s->id, toJolt(pose.position), toJolt(pose.rotation), still ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
    if (still) d.wakeAround(s->id);
    d.placed.push_back(body);
}

void Physics::moveTo(BodyHandle body, const BodyPose& pose) {
    BodySlot* s = impl_->own(body);
    if (!s || s->type != BodyType::Kinematic || !finite(pose.position) || !finite(pose.rotation)) return;
    if (!s->target) impl_->targeted.push_back(body);
    s->target = {pose.position, fromJolt(toJolt(pose.rotation))};
}

void Physics::setScale(BodyHandle body, const glm::vec3& scale) {
    Impl& d = *impl_;
    BodySlot* s = d.own(body);
    if (!s || s->scale == scale) return;
    auto shape = d.shape(s->shapes, scale, s->massOffset);
    if (!shape) {
        log::warn("Physics::setScale: {}", shape.error().message);
        return;
    }
    s->scale = scale;
    s->volume = (*shape)->MustBeStatic() ? 0.f : (*shape)->GetVolume();
    d.wakeAround(s->id);
    d.bodies->SetShape(s->id, *shape, false, s->type == BodyType::Static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
    if (s->type != BodyType::Static && !(*shape)->MustBeStatic()) {
        s->mass = std::max(s->massGiven > 0.f ? s->massGiven : s->volume * s->density, 1e-4f);
        const JPH::BodyLockWrite lock(d.system.GetBodyLockInterface(), s->id);
        if (lock.Succeeded()) {
            JPH::MotionProperties* m = lock.GetBody().GetMotionPropertiesUnchecked();
            m->SetMassProperties(m->GetAllowedDOFs(), Impl::massOf(**shape, s->mass));
        }
    }
    if (VehicleSlot* v = d.vehicles.get(s->vehicle)) {
        d.rebuild(*v->data);
        d.attach(*v->data, s->type == BodyType::Dynamic);
    }
}

void Physics::setType(BodyHandle body, BodyType type) {
    Impl& d = *impl_;
    BodySlot* s = d.own(body);
    if (!s || s->type == type) return;
    if (s->type == BodyType::Static || type == BodyType::Static) {
        log::warn("Physics::setType: a Static body stays one, and none becomes Static");
        return;
    }
    if (type == BodyType::Dynamic && d.bodies->GetShape(s->id)->MustBeStatic()) {
        log::warn("Physics::setType: triangle meshes cannot be Dynamic");
        return;
    }
    s->type = type;
    s->target.reset();
    d.bodies->SetMotionType(s->id, type == BodyType::Dynamic ? JPH::EMotionType::Dynamic : JPH::EMotionType::Kinematic, JPH::EActivation::Activate);
    if (VehicleSlot* v = d.vehicles.get(s->vehicle)) d.attach(*v->data, type == BodyType::Dynamic);
}

BodyType Physics::type(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s ? s->type : BodyType::Static;
}

glm::vec3 Physics::velocity(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    if (s && s->character.valid()) return impl_->characters.get(s->character)->velocity;
    return s ? fromJolt(impl_->bodies->GetLinearVelocity(s->id)) : glm::vec3(0.f);
}

glm::vec3 Physics::angularVelocity(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s ? fromJolt(impl_->bodies->GetAngularVelocity(s->id)) : glm::vec3(0.f);
}

glm::vec3 Physics::velocityAt(BodyHandle body, const glm::vec3& point) const {
    const BodySlot* s = impl_->get(body);
    if (s && s->character.valid()) return velocity(body);
    return s ? fromJolt(impl_->bodies->GetPointVelocity(s->id, toJolt(point))) : glm::vec3(0.f);
}

void Physics::setVelocity(BodyHandle body, const glm::vec3& velocity) {
    const BodySlot* s = impl_->own(body);
    if (s && s->type != BodyType::Static && finite(velocity)) impl_->bodies->SetLinearVelocity(s->id, toJolt(velocity));
}

void Physics::setAngularVelocity(BodyHandle body, const glm::vec3& velocity) {
    const BodySlot* s = impl_->own(body);
    if (s && s->type != BodyType::Static && finite(velocity)) impl_->bodies->SetAngularVelocity(s->id, toJolt(velocity));
}

void Physics::addForce(BodyHandle body, const glm::vec3& force) {
    const BodySlot* s = impl_->own(body);
    if (s && s->type == BodyType::Dynamic && finite(force)) impl_->bodies->AddForce(s->id, toJolt(force));
}

void Physics::addForce(BodyHandle body, const glm::vec3& force, const glm::vec3& point) {
    const BodySlot* s = impl_->own(body);
    if (s && s->type == BodyType::Dynamic && finite(force) && finite(point)) impl_->bodies->AddForce(s->id, toJolt(force), toJolt(point));
}

void Physics::addTorque(BodyHandle body, const glm::vec3& torque) {
    const BodySlot* s = impl_->own(body);
    if (s && s->type == BodyType::Dynamic && finite(torque)) impl_->bodies->AddTorque(s->id, toJolt(torque));
}

void Physics::addImpulse(BodyHandle body, const glm::vec3& impulse) {
    const BodySlot* s = impl_->own(body);
    if (s && s->type == BodyType::Dynamic && finite(impulse)) impl_->bodies->AddImpulse(s->id, toJolt(impulse));
}

void Physics::addImpulse(BodyHandle body, const glm::vec3& impulse, const glm::vec3& point) {
    const BodySlot* s = impl_->own(body);
    if (s && s->type == BodyType::Dynamic && finite(impulse) && finite(point)) impl_->bodies->AddImpulse(s->id, toJolt(impulse), toJolt(point));
}

bool Physics::applyBuoyancy(BodyHandle body, const FluidPlane& fluid, f32 dt) {
    const BodySlot* s = impl_->own(body);
    if (!s || s->type != BodyType::Dynamic || !(dt > 0.f) || !finite(fluid.point) || !finite(fluid.velocity) || !finite(fluid.normal)) return false;
    const f32 length = glm::length(fluid.normal);
    if (!(length > 1e-6f)) return false;
    return impl_->bodies->ApplyBuoyancyImpulse(s->id, toJolt(fluid.point), toJolt(fluid.normal / length), fluid.density * s->volume / s->mass,
                                               fluid.linearDrag, fluid.angularDrag, toJolt(fluid.velocity), impl_->system.GetGravity(), dt);
}

f32 Physics::mass(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s && s->type == BodyType::Dynamic ? s->mass : 0.f;
}

f32 Physics::volume(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s ? s->volume : 0.f;
}

glm::vec3 Physics::centerOfMass(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s ? fromJolt(impl_->bodies->GetCenterOfMassPosition(s->id)) : glm::vec3(0.f);
}

bool Physics::active(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s && impl_->bodies->IsActive(s->id);
}

void Physics::wake(BodyHandle body) {
    const BodySlot* s = impl_->own(body);
    if (s && s->type != BodyType::Static) impl_->bodies->ActivateBody(s->id);
}

void Physics::setLayer(BodyHandle body, u8 layer) {
    BodySlot* s = impl_->own(body);
    if (!s) return;
    s->layer = static_cast<u8>(layer % kPhysicsLayers);
    impl_->bodies->SetObjectLayer(s->id, objectLayer(s->layer, s->type != BodyType::Static));
    impl_->wakeAround(s->id);
}

void Physics::setFriction(BodyHandle body, f32 friction) {
    const BodySlot* s = impl_->own(body);
    if (s && finite(friction)) impl_->bodies->SetFriction(s->id, std::max(friction, 0.f));
}

void Physics::setBounce(BodyHandle body, f32 bounce) {
    const BodySlot* s = impl_->own(body);
    if (s && finite(bounce)) impl_->bodies->SetRestitution(s->id, std::clamp(bounce, 0.f, 1.f));
}

void Physics::setGravityFactor(BodyHandle body, f32 factor) {
    const BodySlot* s = impl_->own(body);
    if (!s || s->type == BodyType::Static || !finite(factor)) return;
    impl_->bodies->SetGravityFactor(s->id, factor);
    impl_->bodies->ActivateBody(s->id);
}

u64 Physics::userData(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s ? s->userData : 0;
}

void Physics::setUserData(BodyHandle body, u64 data) {
    if (BodySlot* s = impl_->get(body)) s->userData = data;
}

StepSurface Physics::surface(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s ? s->surface : StepSurface::Stone;
}

Aabb Physics::bounds(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    if (!s) return {};
    const JPH::AABox box = impl_->bodies->GetTransformedShape(s->id).GetWorldSpaceBounds();
    return {fromJolt(box.mMin), fromJolt(box.mMax)};
}

Aabb Physics::localBounds(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    if (!s) return {};
    const JPH::RefConst<JPH::Shape> shape = impl_->bodies->GetShape(s->id);
    const JPH::AABox box = shape->GetLocalBounds();
    const JPH::Vec3 center = shape->GetCenterOfMass();
    return {fromJolt(box.mMin + center), fromJolt(box.mMax + center)};
}

std::span<const PhysicsShape> Physics::shapes(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s ? std::span<const PhysicsShape>(s->shapes) : std::span<const PhysicsShape>{};
}

VehicleHandle Physics::vehicleOf(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s ? s->vehicle : VehicleHandle{};
}

void Physics::setCollide(BodyHandle a, BodyHandle b, bool collide) {
    Impl& d = *impl_;
    BodySlot *x = d.slots.get(a), *y = d.slots.get(b);
    if (!x || !y || x == y) return;
    const bool now = std::ranges::find(x->strangers, b) == x->strangers.end();
    if (now == collide) return;
    if (collide) {
        std::erase(x->strangers, b);
        std::erase(y->strangers, a);
        d.rejoin(pairKey(x->id, y->id));
    } else {
        x->strangers.push_back(b);
        y->strangers.push_back(a);
        ++d.apart[pairKey(x->id, y->id)];
    }
    for (const BodySlot* s : {x, y}) {
        d.bodies->InvalidateContactCache(s->id);
        if (s->type == BodyType::Dynamic) d.bodies->ActivateBody(s->id);
    }
}

CharacterHandle Physics::characterOf(BodyHandle body) const {
    const BodySlot* s = impl_->get(body);
    return s ? s->character : CharacterHandle{};
}

// -- Joints ---------------------------------------------------------------------------------------

Expected<JointHandle> Physics::createJoint(const JointDesc& desc) {
    Impl& d = *impl_;
    BodySlot* a = d.own(desc.a);
    BodySlot* b = d.own(desc.b);
    if (!a || (desc.b.valid() && !b) || a == b) return makeError(ErrorCode::InvalidArgument, "Physics::createJoint: a body does not exist, or both are the same");
    if (a->type != BodyType::Dynamic && (!b || b->type != BodyType::Dynamic))
        return makeError(ErrorCode::InvalidArgument, "Physics::createJoint: one of the bodies must be Dynamic");
    const f32 axisLength = glm::length(desc.axis);
    if (!finite(desc.anchor) || !finite(desc.axis) || !(axisLength > 1e-6f) || (desc.anchorB && !finite(*desc.anchorB)) ||
        (desc.min && !finite(*desc.min)) || (desc.max && !finite(*desc.max)) || std::isnan(desc.breakForce))
        return makeError(ErrorCode::InvalidArgument, "Physics::createJoint: a value is not finite, or the axis has no length");
    const JPH::Vec3 at = toJolt(desc.anchor), axis = toJolt(desc.axis / axisLength), across = axis.GetNormalizedPerpendicular();
    const JPH::SpringSettings spring(JPH::ESpringMode::FrequencyAndDamping, std::max(desc.springFrequency, 0.f), std::max(desc.springDamping, 0.f));
    // From b (or the world) to a, so that values are of a as seen from b.
    const JPH::BodyID first = b ? b->id : JPH::BodyID(), second = a->id;
    const f32 below = std::min(desc.min.value_or(0.f), 0.f), above = std::max(desc.max.value_or(0.f), 0.f);
    JPH::Ref<JPH::TwoBodyConstraintSettings> settings;
    switch (desc.type) {
        case JointType::Fixed: {
            auto* s = new JPH::FixedConstraintSettings;
            settings = s;
            s->mPoint1 = s->mPoint2 = at;
            break;
        }
        case JointType::Point: {
            auto* s = new JPH::PointConstraintSettings;
            settings = s;
            s->mPoint1 = s->mPoint2 = at;
            break;
        }
        case JointType::Hinge: {
            auto* s = new JPH::HingeConstraintSettings;
            settings = s;
            s->mPoint1 = s->mPoint2 = at;
            s->mHingeAxis1 = s->mHingeAxis2 = axis;
            s->mNormalAxis1 = s->mNormalAxis2 = across;
            if (desc.min || desc.max) {
                s->mLimitsMin = desc.min ? std::max(below, -JPH::JPH_PI) : -JPH::JPH_PI;
                s->mLimitsMax = desc.max ? std::min(above, JPH::JPH_PI) : JPH::JPH_PI;
            }
            s->mLimitsSpringSettings = spring;
            s->mMaxFrictionTorque = std::max(desc.friction, 0.f);
            break;
        }
        case JointType::Slider: {
            auto* s = new JPH::SliderConstraintSettings;
            settings = s;
            s->mPoint1 = s->mPoint2 = at;
            s->mSliderAxis1 = s->mSliderAxis2 = axis;
            s->mNormalAxis1 = s->mNormalAxis2 = across;
            if (desc.min) s->mLimitsMin = below;
            if (desc.max) s->mLimitsMax = above;
            s->mLimitsSpringSettings = spring;
            s->mMaxFrictionForce = std::max(desc.friction, 0.f);
            break;
        }
        case JointType::Distance: {
            auto* s = new JPH::DistanceConstraintSettings;
            settings = s;
            s->mPoint1 = toJolt(desc.anchorB.value_or(desc.anchor));
            s->mPoint2 = at;
            const f32 now = glm::distance(desc.anchor, desc.anchorB.value_or(desc.anchor));
            s->mMaxDistance = std::max(desc.max.value_or(std::max(now, desc.min.value_or(0.f))), 0.f);
            s->mMinDistance = std::clamp(desc.min.value_or(desc.max ? 0.f : now), 0.f, s->mMaxDistance);
            s->mLimitsSpringSettings = spring;
            break;
        }
        case JointType::Cone: {
            auto* s = new JPH::SwingTwistConstraintSettings;
            settings = s;
            s->mPosition1 = s->mPosition2 = at;
            s->mTwistAxis1 = s->mTwistAxis2 = axis;
            s->mPlaneAxis1 = s->mPlaneAxis2 = across;
            s->mNormalHalfConeAngle = s->mPlaneHalfConeAngle = std::clamp(desc.coneAngle, 0.f, JPH::JPH_PI);
            s->mTwistMinAngle = desc.min ? std::max(below, -JPH::JPH_PI) : -JPH::JPH_PI;
            s->mTwistMaxAngle = desc.max ? std::min(above, JPH::JPH_PI) : JPH::JPH_PI;
            s->mMaxFrictionTorque = std::max(desc.friction, 0.f);
            break;
        }
    }
    JointSlot j;
    j.desc = desc;
    j.constraint = d.bodies->CreateConstraint(settings, first, second);
    if (!j.constraint) return makeError(ErrorCode::Unknown, "Physics::createJoint: Jolt refused the joint");
    if (desc.iterations > 0) {
        const u32 steps = std::min(desc.iterations, 255u);
        j.constraint->SetNumVelocityStepsOverride(steps);
        j.constraint->SetNumPositionStepsOverride(std::max(steps / 4, 2u));
    }
    d.system.AddConstraint(j.constraint);
    if (b && !desc.collide) {
        j.pair = pairKey(a->id, b->id);
        ++d.apart[j.pair];
        d.bodies->InvalidateContactCache(a->id);
        d.bodies->InvalidateContactCache(b->id);
    }
    const JointHandle h = d.joints.add(std::move(j));
    a->joints.push_back(h);
    if (b) b->joints.push_back(h);
    if (finite(desc.breakForce)) d.breakable.push_back(h);
    wake(desc.a);
    wake(desc.b);
    return h;
}

void Physics::destroyJoint(JointHandle joint) { impl_->removeJoint(joint); }
bool Physics::valid(JointHandle joint) const { return impl_->joints.get(joint) != nullptr; }

f32 Physics::jointValue(JointHandle joint) const {
    const JointSlot* j = impl_->joints.get(joint);
    if (!j) return 0.f;
    const JPH::TwoBodyConstraint* c = j->constraint;
    switch (j->desc.type) {
        case JointType::Hinge: return static_cast<const JPH::HingeConstraint*>(c)->GetCurrentAngle();
        case JointType::Slider: return static_cast<const JPH::SliderConstraint*>(c)->GetCurrentPosition();
        case JointType::Distance:
            return (c->GetBody1()->GetCenterOfMassTransform() * c->GetConstraintToBody1Matrix().GetTranslation() -
                    c->GetBody2()->GetCenterOfMassTransform() * c->GetConstraintToBody2Matrix().GetTranslation())
                .Length();
        default: return 0.f;
    }
}

void Physics::setMotorSpeed(JointHandle joint, f32 speed, f32 strength) {
    JointSlot* j = impl_->joints.get(joint);
    if (!j || !finite(speed) || !finite(strength)) return;
    if (j->desc.type == JointType::Hinge) {
        auto* c = static_cast<JPH::HingeConstraint*>(j->constraint.GetPtr());
        c->GetMotorSettings().SetTorqueLimit(std::max(strength, 0.f));
        c->SetTargetAngularVelocity(speed);
        c->SetMotorState(JPH::EMotorState::Velocity);
    } else if (j->desc.type == JointType::Slider) {
        auto* c = static_cast<JPH::SliderConstraint*>(j->constraint.GetPtr());
        c->GetMotorSettings().SetForceLimit(std::max(strength, 0.f));
        c->SetTargetVelocity(speed);
        c->SetMotorState(JPH::EMotorState::Velocity);
    }
    impl_->bodies->ActivateConstraint(j->constraint);
}

void Physics::setMotorTarget(JointHandle joint, f32 value, f32 strength, f32 frequency, f32 damping) {
    JointSlot* j = impl_->joints.get(joint);
    if (!j || !finite(value) || !finite(strength) || !finite(frequency) || !finite(damping)) return;
    const JPH::SpringSettings spring(JPH::ESpringMode::FrequencyAndDamping, std::max(frequency, 0.01f), std::max(damping, 0.f));
    if (j->desc.type == JointType::Hinge) {
        auto* c = static_cast<JPH::HingeConstraint*>(j->constraint.GetPtr());
        c->GetMotorSettings().mSpringSettings = spring;
        c->GetMotorSettings().SetTorqueLimit(std::max(strength, 0.f));
        c->SetTargetAngle(value);
        c->SetMotorState(JPH::EMotorState::Position);
    } else if (j->desc.type == JointType::Slider) {
        auto* c = static_cast<JPH::SliderConstraint*>(j->constraint.GetPtr());
        c->GetMotorSettings().mSpringSettings = spring;
        c->GetMotorSettings().SetForceLimit(std::max(strength, 0.f));
        c->SetTargetPosition(value);
        c->SetMotorState(JPH::EMotorState::Position);
    }
    impl_->bodies->ActivateConstraint(j->constraint);
}

void Physics::setMotorTarget(JointHandle joint, const glm::quat& rotation, f32 strength, f32 give, f32 time) {
    JointSlot* j = impl_->joints.get(joint);
    if (!j || !finite(rotation) || !finite(strength) || !finite(give) || !finite(time)) return;
    const f32 stiffness = std::max(strength, 0.f) / std::max(give, 1e-3f);
    const JPH::SpringSettings spring(JPH::ESpringMode::StiffnessAndDamping, stiffness, stiffness * std::max(time, 0.f));
    const auto set = [&](JPH::MotorSettings& m) {
        m.mSpringSettings = spring;
        m.SetTorqueLimit(std::max(strength, 0.f));
    };
    const JPH::Quat target = toJolt(glm::normalize(rotation));
    if (j->desc.type == JointType::Cone) {
        auto* c = static_cast<JPH::SwingTwistConstraint*>(j->constraint.GetPtr());
        set(c->GetSwingMotorSettings());
        set(c->GetTwistMotorSettings());
        c->SetTargetOrientationBS(target);
        const auto on = stiffness > 0.f ? JPH::EMotorState::Position : JPH::EMotorState::Off;
        c->SetSwingMotorState(on);
        c->SetTwistMotorState(on);
    } else if (j->desc.type == JointType::Hinge) {
        auto* c = static_cast<JPH::HingeConstraint*>(j->constraint.GetPtr());
        set(c->GetMotorSettings());
        c->SetTargetOrientationBS(target);
        c->SetMotorState(stiffness > 0.f ? JPH::EMotorState::Position : JPH::EMotorState::Off);
    } else {
        return;
    }
    impl_->bodies->ActivateConstraint(j->constraint);
}

void Physics::motorOff(JointHandle joint) {
    JointSlot* j = impl_->joints.get(joint);
    if (!j) return;
    if (j->desc.type == JointType::Cone) {
        auto* c = static_cast<JPH::SwingTwistConstraint*>(j->constraint.GetPtr());
        c->SetSwingMotorState(JPH::EMotorState::Off);
        c->SetTwistMotorState(JPH::EMotorState::Off);
    }
    if (j->desc.type == JointType::Hinge) static_cast<JPH::HingeConstraint*>(j->constraint.GetPtr())->SetMotorState(JPH::EMotorState::Off);
    if (j->desc.type == JointType::Slider) static_cast<JPH::SliderConstraint*>(j->constraint.GetPtr())->SetMotorState(JPH::EMotorState::Off);
    impl_->bodies->ActivateConstraint(j->constraint);
}

// -- Characters -----------------------------------------------------------------------------------

namespace {

/// An upright capsule standing on the origin; `shrink` leaves its feet where they are.
JPH::RefConst<JPH::Shape> characterShape(f32 radius, f32 height, f32 shrink) {
    const f32 r = radius * shrink, middle = 0.5f * height;
    const f32 straight = std::max(middle - radius, 1e-3f);
    return JPH::RotatedTranslatedShapeSettings(JPH::Vec3(0.f, middle, 0.f), JPH::Quat::sIdentity(), new JPH::CapsuleShape(straight, r)).Create().Get();
}

} // namespace

Expected<CharacterHandle> Physics::createCharacter(const CharacterDesc& desc) {
    Impl& d = *impl_;
    if (!(desc.radius >= 0.01f) || !(desc.height >= 2.f * desc.radius) || !finite(desc.radius) || !finite(desc.height) || !finite(desc.position))
        return makeError(ErrorCode::InvalidArgument, "Physics::createCharacter: the height must be at least twice the radius");
    if (d.system.GetNumBodies() >= d.system.GetMaxBodies())
        return makeError(ErrorCode::OutOfMemory, "Physics::createCharacter: more than {} bodies (PhysicsConfig::maxBodies)", d.system.GetMaxBodies());
    CharacterSlot c;
    c.desc = desc;
    c.desc.layer = static_cast<u8>(desc.layer % kPhysicsLayers);
    c.height = desc.height;
    c.before = c.now = desc.position;

    BodySlot s;
    s.type = BodyType::Kinematic;
    s.layer = c.desc.layer;
    s.userData = desc.userData;
    const BodyHandle body = d.slots.add(std::move(s));
    c.body = body;

    JPH::Ref<JPH::CharacterVirtualSettings> settings = new JPH::CharacterVirtualSettings;
    settings->mShape = characterShape(desc.radius, desc.height, 1.f);
    settings->mInnerBodyShape = characterShape(desc.radius, desc.height, 0.9f);
    settings->mInnerBodyLayer = objectLayer(c.desc.layer, true);
    settings->mMass = std::max(desc.mass, 0.f);
    settings->mMaxStrength = std::max(desc.strength, 0.f);
    settings->mMaxSlopeAngle = std::clamp(desc.maxSlope, 0.f, 1.5f);
    settings->mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -desc.radius); // only the round end below stands on things
    settings->mEnhancedInternalEdgeRemoval = true;
    c.character = new JPH::CharacterVirtual(settings, toJolt(desc.position), JPH::Quat::sIdentity(), body.index, &d.system);
    d.slots.get(body)->id = c.character->GetInnerBodyID();
    const CharacterHandle h = d.characters.add(std::move(c));
    d.slots.get(body)->character = h;
    return h;
}

void Physics::destroyCharacter(CharacterHandle character) {
    Impl& d = *impl_;
    CharacterSlot* c = d.characters.get(character);
    if (!c) return;
    const BodyHandle body = c->body;
    d.wakeAround(d.slots.get(body)->id);
    d.forget(body);
    for (const CharacterSlot::Met& m : c->met) d.part(m.pair);
    d.characters.remove(character);
    d.slots.remove(body);
    d.woke = true;
}

bool Physics::valid(CharacterHandle character) const { return impl_->characters.get(character) != nullptr; }

void Physics::setInput(CharacterHandle character, const CharacterInput& input) {
    CharacterSlot* c = impl_->characters.get(character);
    if (!c || !finite(input.velocity) || !finite(input.jump)) return;
    if (input.jump > 0.f) c->jumpFor = 0.1f;
    const f32 jump = input.jump > 0.f ? input.jump : c->input.jump;
    c->input = input;
    c->input.jump = jump;
}

CharacterState Physics::state(CharacterHandle character, f32 alpha) const {
    CharacterState out;
    const CharacterSlot* c = impl_->characters.get(character);
    if (!c) return out;
    const JPH::CharacterVirtual& v = *c->character;
    out.position = alpha >= 1.f ? c->now : glm::mix(c->before, c->now, std::max(alpha, 0.f));
    out.velocity = c->velocity;
    out.height = c->height;
    out.body = c->body;
    const JPH::CharacterBase::EGroundState ground = v.GetGroundState();
    out.onGround = c->onGround;
    out.sliding = ground == JPH::CharacterBase::EGroundState::OnSteepGround;
    if (ground != JPH::CharacterBase::EGroundState::InAir) {
        out.groundNormal = fromJolt(v.GetGroundNormal());
        out.groundVelocity = fromJolt(v.GetGroundVelocity());
        out.ground = impl_->handle(v.GetGroundBodyID());
        out.surface = impl_->surfaceOf(v.GetGroundMaterial(), out.ground);
    }
    return out;
}

void Physics::setPosition(CharacterHandle character, const glm::vec3& position) {
    CharacterSlot* c = impl_->characters.get(character);
    if (!c || !finite(position)) return;
    c->before = c->now = position;
    c->character->SetPosition(toJolt(position));
}

void Physics::setVelocity(CharacterHandle character, const glm::vec3& velocity) {
    CharacterSlot* c = impl_->characters.get(character);
    if (!c || !finite(velocity)) return;
    c->walk = {velocity.x, 0.f, velocity.z};
    c->velocity = velocity;
    c->onGround = c->onGround && velocity.y < 0.1f;
    c->character->SetLinearVelocity(toJolt(velocity));
}

bool Physics::setHeight(CharacterHandle character, f32 height) {
    Impl& d = *impl_;
    CharacterSlot* c = d.characters.get(character);
    if (!c || !finite(height)) return false;
    const f32 h = std::max(height, 2.f * c->desc.radius);
    if (h == c->height) return true;
    const JPH::ObjectLayer layer = objectLayer(c->desc.layer, true);
    const f32 allowed = h < c->height ? std::numeric_limits<f32>::max() : 0.03f; // smaller always fits
    if (!c->character->SetShape(characterShape(c->desc.radius, h, 1.f), allowed, d.system.GetDefaultBroadPhaseLayerFilter(layer),
                                d.system.GetDefaultLayerFilter(layer), {}, {}, d.temporary))
        return false;
    c->character->SetInnerBodyShape(characterShape(c->desc.radius, h, 0.9f));
    c->height = h;
    return true;
}

// -- Vehicles -------------------------------------------------------------------------------------

std::array<f32, kStepSurfaceCount> VehicleDesc::defaultSurfaceGrip() {
    std::array<f32, kStepSurfaceCount> g{};
    const auto set = [&](StepSurface s, f32 grip) { g[static_cast<usize>(s)] = grip; };
    set(StepSurface::Grass, 0.6f);
    set(StepSurface::Dirt, 0.7f);
    set(StepSurface::Sand, 0.55f);
    set(StepSurface::Gravel, 0.65f);
    set(StepSurface::Stone, 1.f);
    set(StepSurface::Wood, 0.85f);
    set(StepSurface::Metal, 0.7f);
    set(StepSurface::Snow, 0.3f);
    set(StepSurface::Water, 0.5f);
    return g;
}

std::array<f32, kStepSurfaceCount> VehicleDesc::softGround() {
    std::array<f32, kStepSurfaceCount> s{};
    s[static_cast<usize>(StepSurface::Grass)] = 0.008f;
    s[static_cast<usize>(StepSurface::Dirt)] = 0.02f;
    s[static_cast<usize>(StepSurface::Sand)] = 0.045f;
    s[static_cast<usize>(StepSurface::Gravel)] = 0.012f;
    s[static_cast<usize>(StepSurface::Snow)] = 0.07f;
    return s;
}

namespace {

constexpr f32 kSlipPeak = 0.08f;      ///< of the wheel's speed over the ground's, where a tire holds best
constexpr f32 kSlipAnglePeak = 5.f;   ///< degrees, sideways
constexpr f32 kGravity = 9.81f;

/// Of the weight, as a force against rolling.
f32 rollingResistance(StepSurface surface) {
    switch (surface) {
        case StepSurface::Grass: return 0.05f;
        case StepSurface::Dirt: return 0.03f;
        case StepSurface::Sand: return 0.12f;
        case StepSurface::Gravel: return 0.03f;
        case StepSurface::Snow: return 0.04f;
        case StepSurface::Water: return 0.08f;
        default: return 0.013f;
    }
}

/// The part of the weight on each wheel when the vehicle stands: as even as balance allows.
std::vector<f32> weightShares(std::span<const glm::vec2> places) {
    // Of all loads that sum to 1 and balance about the center of mass, the one with the least squares:
    // a + b x + c y. Slightly loosened, for wheels that all lie on a line.
    glm::mat3 m(0.f);
    for (const glm::vec2& p : places) {
        const glm::vec3 row(1.f, p);
        m += glm::outerProduct(row, row);
    }
    const f32 spread = m[1][1] + m[2][2] + 1e-3f;
    m[1][1] += 1e-3f * spread;
    m[2][2] += 1e-3f * spread;
    const glm::vec3 k = glm::inverse(m) * glm::vec3(1.f, 0.f, 0.f);
    std::vector<f32> out;
    f32 sum = 0.f;
    for (const glm::vec2& p : places) {
        out.push_back(std::max(glm::dot(k, glm::vec3(1.f, p)), 0.1f / static_cast<f32>(places.size())));
        sum += out.back();
    }
    for (f32& w : out) w /= sum;
    return out;
}

glm::vec3 mainAxis(const glm::vec3& v) {
    return std::abs(v.x) > std::abs(v.z) ? glm::vec3(std::copysign(1.f, v.x), 0.f, 0.f) : glm::vec3(0.f, 0.f, std::copysign(1.f, v.z));
}

BodyPose wheelPose(const VehicleData& v, const VehicleData::Wheel& w, const VehicleData::Wheel::Pose& p) {
    return {w.mount + w.down * p.length, glm::angleAxis(-p.steer, -w.down) * glm::angleAxis(0.7f * p.steerBent, v.forward) * glm::angleAxis(-p.turn, v.right)};
}

} // namespace

/// Make Jolt's vehicle from the description and the body as it is now.
void Physics::Impl::rebuild(VehicleData& v) {
    BodySlot& body = *slots.get(v.body);
    const VehicleDesc& desc = v.desc;
    attach(v, false);
    v.constraint = nullptr;
    v.forward = mainAxis(desc.forward);
    v.right = glm::cross(v.forward, v.up);
    const glm::vec3 scale = body.scale;
    const f32 size = std::max({std::abs(scale.x), std::abs(scale.y), std::abs(scale.z)});
    const glm::vec3 center = fromJolt(bodies->GetShape(body.id)->GetCenterOfMass());

    std::vector<glm::vec2> places;
    for (const WheelDesc& w : desc.wheels) {
        const glm::vec3 from = w.position * scale - center;
        places.emplace_back(glm::dot(from, v.right), glm::dot(from, v.forward));
    }
    const std::vector<f32> shares = weightShares(places);

    JPH::VehicleConstraintSettings settings;
    settings.mUp = toJolt(v.up);
    settings.mForward = toJolt(v.forward);
    std::vector<VehicleData::Wheel> made(desc.wheels.size());
    std::vector<f32> stiffness(desc.wheels.size());
    f32 drive = 0.f, grip = 0.f;
    v.fullLock = 0.f;
    f32 front = -1e9f, back = 1e9f, steeredAt = 0.f, stillAt = 0.f;
    u32 steered = 0, still = 0;
    for (usize k = 0; k < made.size(); ++k) {
        const WheelDesc& from = desc.wheels[k];
        VehicleData::Wheel& w = made[k];
        w.radius = from.radius * size;
        w.down = glm::normalize(from.suspension);
        w.share = shares[k];
        // The spring carries its part of the weight when the wheel is where the model shows it.
        const f32 turn = 6.2831853f * from.springFrequency;
        const f32 sag = kGravity / (turn * turn), up = from.travelUp * size, droop = std::min(from.travelDown * size, sag);
        const f32 above = 0.5f * w.radius;
        w.rest = above + up;
        w.mount = from.position * scale - w.down * w.rest;
        const f32 load = shares[k] * body.mass;
        stiffness[k] = load * turn * turn;
        auto* s = new JPH::WheelSettingsWV;
        w.settings = s;
        s->mPosition = toJolt(w.mount);
        s->mSuspensionDirection = toJolt(w.down);
        s->mSteeringAxis = toJolt(-w.down);
        s->mWheelUp = toJolt(-w.down);
        s->mWheelForward = toJolt(glm::normalize(v.forward - w.down * glm::dot(v.forward, w.down)));
        s->mSuspensionMinLength = above;
        s->mSuspensionMaxLength = w.rest + droop;
        s->mSuspensionPreloadLength = sag - droop;
        s->mSuspensionSpring = JPH::SpringSettings(JPH::ESpringMode::StiffnessAndDamping, stiffness[k], 2.f * from.springDamping * load * turn);
        s->mRadius = w.radius;
        s->mWidth = from.width * size;
        s->mInertia = std::max(0.5f * from.mass * w.radius * w.radius, 1e-3f);
        s->mAngularDamping = 0.1f;
        s->mMaxSteerAngle = 0.f;
        w.brake = std::max(from.brake, 0.f) * desc.brake * load * w.radius;
        w.handBrake = std::max(from.handBrake, 0.f) * desc.handBrake * body.mass * w.radius;
        s->mMaxBrakeTorque = w.brake;
        s->mMaxHandBrakeTorque = w.handBrake;
        // Friction by slip: the best a little before the tire slides. Along the wheel it is there from the
        // start, or the wheel would spin up for a step before it finds any, again and again.
        s->mLongitudinalFriction.Clear();
        s->mLongitudinalFriction.AddPoint(0.f, from.grip);
        s->mLongitudinalFriction.AddPoint(kSlipPeak, from.grip);
        s->mLongitudinalFriction.AddPoint(0.3f, 0.85f * from.grip);
        s->mLateralFriction.Clear();
        s->mLateralFriction.AddPoint(0.f, 0.f);
        s->mLateralFriction.AddPoint(kSlipAnglePeak, from.grip);
        s->mLateralFriction.AddPoint(25.f, 0.85f * from.grip);
        w.now.length = w.before.length = w.rest;
        w.grip = from.grip;
        settings.mWheels.push_back(s);
        drive += std::max(from.drive, 0.f);
        grip += shares[k] * from.grip;
        v.fullLock = std::max(v.fullLock, std::abs(from.steer));
        front = std::max(front, places[k].y);
        back = std::min(back, places[k].y);
        (from.steer != 0.f ? steeredAt : stillAt) += places[k].y;
        ++(from.steer != 0.f ? steered : still);
    }
    v.grip = grip;
    v.rearAxle = still ? stillAt / static_cast<f32>(still) : 0.5f * (front + back);
    v.wheelBase = std::max(steered ? std::abs(steeredAt / static_cast<f32>(steered) - v.rearAxle) : front - back, 0.1f);

    // Axles: two wheels at the same place along the vehicle, on both sides.
    std::vector<std::pair<int, int>> axles; // left, right; -1 = none
    std::vector<bool> taken(made.size(), false);
    for (usize a = 0; a < made.size(); ++a) {
        if (taken[a]) continue;
        taken[a] = true;
        int left = static_cast<int>(a), right = -1;
        for (usize b = a + 1; b < made.size(); ++b) {
            if (taken[b] || std::abs(places[a].y - places[b].y) > 0.25f * made[a].radius || std::abs(places[a].x - places[b].x) < 0.1f * made[a].radius) continue;
            taken[b] = true;
            right = static_cast<int>(b);
            if (places[a].x > places[b].x) std::swap(left, right);
            break;
        }
        axles.emplace_back(left, right);
    }

    JPH::Ref<JPH::WheeledVehicleControllerSettings> c = desc.leans ? new JPH::MotorcycleControllerSettings : new JPH::WheeledVehicleControllerSettings;
    c->mEngine.mMaxTorque = desc.torque;
    c->mEngine.mMinRPM = desc.idleRpm;
    c->mEngine.mMaxRPM = desc.maxRpm;
    c->mEngine.mNormalizedTorque.Clear();
    c->mEngine.mNormalizedTorque.AddPoint(0.f, 0.75f);
    c->mEngine.mNormalizedTorque.AddPoint(0.6f, 1.f);
    c->mEngine.mNormalizedTorque.AddPoint(1.f, 0.75f);
    c->mEngine.mInertia = std::max(desc.torque * 1e-3f, 0.02f);
    c->mTransmission.mGearRatios.clear();
    for (const f32 g : desc.gears) c->mTransmission.mGearRatios.push_back(g);
    c->mTransmission.mReverseGearRatios = {-std::abs(desc.reverseGear)};
    c->mTransmission.mSwitchTime = std::max(desc.shiftTime, 0.f);
    c->mTransmission.mClutchReleaseTime = std::max(desc.shiftTime, 0.f);
    c->mTransmission.mShiftUpRPM = desc.shiftUpRpm > 0.f ? desc.shiftUpRpm : 0.8f * desc.maxRpm;
    c->mTransmission.mShiftDownRPM = desc.shiftDownRpm > 0.f ? desc.shiftDownRpm : 0.35f * desc.maxRpm;
    c->mTransmission.mClutchStrength = std::max(desc.torque * 0.04f, 0.5f);
    for (const auto& [left, right] : axles) {
        const auto driveOf = [&](int k) { return k >= 0 ? std::max(desc.wheels[static_cast<usize>(k)].drive, 0.f) : 0.f; };
        const f32 l = driveOf(left), rr = driveOf(right);
        if (l + rr > 0.f) {
            JPH::VehicleDifferentialSettings d;
            d.mLeftWheel = l > 0.f ? left : -1;
            d.mRightWheel = rr > 0.f ? right : -1;
            d.mLeftRightSplit = rr / (l + rr);
            d.mDifferentialRatio = desc.finalDrive;
            d.mEngineTorqueRatio = (l + rr) / drive;
            if (desc.antiSpin) d.mLimitedSlipRatio = std::numeric_limits<f32>::max(); // no wheel spins, so none has to be locked to the other
            c->mDifferentials.push_back(d);
        }
        if (right >= 0 && desc.antiRoll > 0.f) {
            JPH::VehicleAntiRollBar bar;
            bar.mLeftWheel = left;
            bar.mRightWheel = right;
            settings.mAntiRollBars.push_back(bar);
        }
    }
    if (desc.antiSpin) c->mDifferentialLimitedSlipRatio = std::numeric_limits<f32>::max();
    if (desc.leans) {
        auto* m = static_cast<JPH::MotorcycleControllerSettings*>(c.GetPtr());
        const JPH::Mat44 inertia = massOf(*bodies->GetShape(body.id), body.mass).mInertia;
        const f32 roll = std::abs(v.forward.x) > 0.5f ? inertia(0, 0) : inertia(2, 2);
        m->mMaxLeanAngle = std::clamp(std::min(desc.maxLean, std::atan(0.8f * grip)), 0.05f, 1.4f); // more, and the tires slide
        // Stiff enough to hold it against its weight, soft enough for steps of 1/60 s.
        m->mLeanSpringConstant = 700.f * roll;
        m->mLeanSpringDamping = 45.f * roll;
        settings.mMaxPitchRollAngle = std::min(desc.maxLean + 0.3f, 1.5f);
    }
    settings.mController = c;

    const JPH::BodyLockWrite lock(system.GetBodyLockInterface(), body.id);
    if (!lock.Succeeded()) return;
    lock.GetBody().GetMotionProperties()->SetLinearDamping(0.f); // VehicleDesc::drag instead
    v.constraint = new JPH::VehicleConstraint(lock.GetBody(), settings);
    v.ground.self = body.id;
    JPH::Ref<JPH::VehicleCollisionTester> tester = new JPH::VehicleCollisionTesterCastCylinder(objectLayer(body.layer, true), desc.leans ? 1.f : 0.3f);
    tester->SetBodyFilter(&v.ground);
    v.constraint->SetVehicleCollisionTester(tester);
    v.wheels = std::move(made);

    // Called during a step, from its threads.
    v.constraint->SetCombineFriction([this, &v](JPH::uint wheel, float& along, float& across, const JPH::Body& ground, const JPH::SubShapeID& part) {
        VehicleData::Wheel& w = v.wheels[wheel];
        const BodyHandle h = handle(ground);
        w.state.surface = surfaceOf(ground.GetShape()->GetMaterial(part), h);
        // Friction 0.5 is what bodies have by default: the surface alone decides then.
        const f32 factor = v.desc.surfaceGrip[static_cast<usize>(w.state.surface)] * std::sqrt(ground.GetFriction() / 0.5f) *
                           (0.55f + 0.45f * v.condition.wheels[wheel].air);
        w.grip = v.desc.wheels[wheel].grip * factor;
        along *= factor;
        across *= factor;
    });
    // A tire that slides pulls against the way it slides: locked wheels do not steer, spinning ones do not hold the rear.
    v.controller().SetTireMaxImpulseCallback([&v](JPH::uint wheel, float& along, float& across, float pressed, float frictionAlong, float frictionAcross, float slip,
                                                float slipAngle, float) {
        const f32 x = std::abs(slip) / kSlipPeak, y = std::abs(slipAngle) * 57.29578f / kSlipAnglePeak, both = std::hypot(x, y);
        const f32 much = std::clamp(both - 1.f, 0.f, 1.f);
        along = frictionAlong * pressed * (both > 0.f ? 1.f + much * (x / both - 1.f) : 1.f);
        across = frictionAcross * pressed * (both > 0.f ? 1.f + much * (y / both - 1.f) : 1.f);
        // Slip means little when it hardly moves: there the tire just sticks.
        const f32 sticks = std::clamp(1.5f - std::abs(v.state.speed), 0.f, 1.f) * v.wheels[wheel].grip * pressed;
        along = std::max(along, sticks);
        across = std::max(across, sticks);
    });
}

/// Before a step: from the driver's wishes to pedals, wheels and gears.
void Physics::Impl::driveVehicle(VehicleData& v, f32 dt, f32 substep) {
    BodySlot& body = *slots.get(v.body);
    if (!v.attached) return;
    const VehicleDesc& desc = v.desc;
    VehicleInput in = v.input;
    const bool wanted = in.throttle != 0.f || std::abs(in.steer - v.steer) > 1e-3f || (in.gear && *in.gear != v.gear);
    if (!bodies->IsActive(body.id)) {
        if (!wanted) return;
        bodies->ActivateBody(body.id);
    }
    JPH::WheeledVehicleController& c = v.controller();
    JPH::VehicleTransmission& box = c.GetTransmission();
    const glm::quat turn = body.now.rotation;
    const glm::vec3 velocity = fromJolt(bodies->GetLinearVelocity(body.id));
    const f32 speed = v.state.speed, fast = std::abs(speed);

    // Jolt adds a bar's impulse to the springs' velocity: over their softness it comes out as the force meant.
    for (JPH::VehicleAntiRollBar& bar : v.constraint->GetAntiRollBars()) {
        const JPH::SpringSettings &a = v.wheels[static_cast<usize>(bar.mLeftWheel)].settings->mSuspensionSpring,
                                  &b = v.wheels[static_cast<usize>(bar.mRightWheel)].settings->mSuspensionSpring;
        const f32 stiffness = 0.5f * (a.mStiffness + b.mStiffness), damping = 0.5f * (a.mDamping + b.mDamping);
        bar.mStiffness = desc.antiRoll * stiffness / (substep * (damping + substep * stiffness));
    }

    // Pedals.
    f32 forward = in.throttle, brake = in.brake;
    if (in.gear) {
        if (forward < 0.f) brake = std::max(brake, -forward);
        forward = std::max(forward, 0.f);
    } else if (forward * speed < 0.f && fast > 0.8f) {
        brake = std::max(brake, std::abs(forward));
        forward = 0.f;
    }
    if (desc.hold && in.throttle == 0.f && fast < 0.5f) brake = 1.f;

    // Gears. By hand, the clutch opens for the time of a shift.
    f32 ratio;
    if (in.gear) {
        const i32 gear = std::clamp(*in.gear, -1, static_cast<i32>(desc.gears.size()));
        if (box.mMode != JPH::ETransmissionMode::Manual || gear != v.gear) v.shiftFor = std::max(desc.shiftTime, 0.f);
        box.mMode = JPH::ETransmissionMode::Manual;
        v.gear = gear;
        v.shiftFor = std::max(v.shiftFor - dt, 0.f);
        // Slower than the engine idles, the clutch opens too, unless one drives off: it would push against the brakes.
        f32 turns = 0.f;
        for (usize k = 0; k < v.wheels.size(); ++k) {
            if (desc.wheels[k].drive > 0.f) turns = std::max(turns, std::abs(v.wheels[k].state.spin));
        }
        box.Set(gear, v.shiftFor > 0.f ? 0.f : 1.f);
        if (forward == 0.f && turns * 9.549297f * std::abs(box.GetCurrentRatio()) * desc.finalDrive < 1.1f * desc.idleRpm) box.Set(gear, 0.f);
        if (gear < 0) forward = -forward;
    } else {
        box.mMode = JPH::ETransmissionMode::Auto;
        v.shiftFor = 0.f;
        v.gear = box.GetCurrentGear();
    }
    ratio = std::abs(box.GetCurrentRatio()) * desc.finalDrive;

    forward *= v.condition.engine;

    // Only as much drive and brake as the tires hold, by the loads of the last step, and by what
    // the corner needs of them.
    f32 surface = 0.f, drives = 0.f, held = std::numeric_limits<f32>::max();
    for (usize k = 0; k < v.wheels.size(); ++k) {
        surface += v.wheels[k].share * v.wheels[k].grip;
        drives += std::max(desc.wheels[k].drive, 0.f);
    }
    for (usize k = 0; k < v.wheels.size(); ++k) {
        const VehicleData::Wheel& w = v.wheels[k];
        if (desc.wheels[k].drive > 0.f && !v.condition.wheels[k].lost) held = std::min(held, w.grip * w.state.load * w.radius * drives / desc.wheels[k].drive);
    }
    const glm::vec3 spin = fromJolt(bodies->GetAngularVelocity(body.id)), upward = turn * v.up;
    const f32 yaw = -glm::dot(spin, upward); // to the right
    const f32 sideways = std::min(std::abs(yaw * speed) / std::max(kGravity * surface, 0.1f), 0.95f);
    const f32 left = std::sqrt(1.f - sideways * sideways);
    if (desc.antiSpin && ratio > 0.f) {
        const f32 torque = std::max(c.GetEngine().GetTorque(1.f), 0.1f * desc.torque); // at these revolutions
        const f32 most = std::max(0.85f * left * held / std::max(torque * ratio, 1e-3f), 0.1f);
        forward = std::clamp(forward, -most, most);
    }
    for (VehicleData::Wheel& w : v.wheels) {
        const f32 most = desc.antiLock && fast > 1.5f ? std::max(0.9f * left * w.grip * w.state.load * w.radius, 0.02f * w.brake) : w.brake;
        w.settings->mMaxBrakeTorque = std::min(w.brake, brake > 0.f ? most / brake : w.brake);
    }

    // Steering: not at once, and at speed only as far as the tires can follow.
    const f32 rate = dt / std::max(desc.steerTime, 1e-3f);
    v.steer += std::clamp(in.steer - v.steer, -rate, rate);
    f32 angle = v.steer * v.fullLock;
    if (desc.steerAssist && fast > 3.f) {
        f32 across = 0.85f * surface, slip = 0.6f; // g, and of the angle at which a tire holds best
        if (desc.leans) {
            // Only a little ahead of how far it leans that way already: it leans in first, then turns.
            const f32 lean = -(turn * v.right).y, there = lean / std::sqrt(std::max(1.f - lean * lean, 0.1f)) * (angle < 0.f ? -1.f : 1.f);
            across = std::min(0.65f * surface, std::max(there + 0.3f, 0.05f));
            slip = 0.05f;
        }
        const f32 most = std::atan(across * v.wheelBase * kGravity / (speed * speed)) + glm::radians(slip * kSlipAnglePeak);
        angle = std::clamp(angle, -most, most);
    }
    // All wheels turn about one point, on the line of the axle that does not steer.
    const f32 curve = std::tan(std::min(std::abs(angle), 1.4f)) / v.wheelBase; // 1 / radius
    const f32 side = angle < 0.f ? -1.f : 1.f;
    const glm::vec3 center = fromJolt(bodies->GetShape(body.id)->GetCenterOfMass());
    for (usize k = 0; k < v.wheels.size(); ++k) {
        const f32 steer = desc.wheels[k].steer;
        f32 own = 0.f;
        if (steer != 0.f) {
            const glm::vec3 from = desc.wheels[k].position * body.scale - center;
            const f32 ahead = glm::dot(from, v.forward) - v.rearAxle, inward = glm::dot(from, v.right) * side;
            const bool turns = std::abs(ahead) > 0.1f * v.wheelBase;
            own = turns ? std::atan(std::abs(ahead) * curve / std::max(1.f - inward * curve, 0.2f)) : std::abs(angle);
            own = std::copysign(own * std::min(std::abs(steer) / v.fullLock, 1.f), steer);
        }
        // For what does not lean, the whole angle: the driver's part and what is bent.
        v.wheels[k].settings->mMaxSteerAngle = desc.leans ? steer : (angle == 0.f ? 0.f : own * side) + v.condition.wheels[k].bent;
    }
    c.SetDriverInput(forward, desc.leans ? (v.fullLock > 0.f ? angle / v.fullLock : 0.f) : 1.f, brake, in.handBrake);

    if (v.state.wheelsOnGround > 0 && desc.antiSkid && !desc.leans && in.handBrake == 0.f && fast > 2.f) {
        // Turning faster than the wheels ask for, or the tires allow: the rear is on its way out.
        const f32 asked = std::clamp(curve * side * speed, -kGravity * surface / fast, kGravity * surface / fast);
        const f32 over = yaw * speed > 0.f && std::abs(yaw) > std::abs(asked) && yaw * asked >= 0.f ? yaw - asked : yaw * asked < 0.f ? yaw : 0.f;
        const f32 margin = 0.05f;
        if (std::abs(over) > margin) {
            const JPH::Vec3 axis = toJolt(upward);
            const f32 inertia = 1.f / std::max(bodies->GetInverseInertia(body.id).Multiply3x3(axis).Dot(axis), 1e-9f);
            bodies->AddTorque(body.id, axis * (5.f * inertia * (over - std::copysign(margin, over))), JPH::EActivation::DontActivate);
        }
    }

    // The air, and what the tires lose by rolling: little on a road, much on soft ground.
    glm::vec3 slows = -desc.drag * glm::length(velocity) * velocity - desc.downforce * speed * speed * upward;
    if (v.state.wheelsOnGround > 0) {
        f32 soft = 0.f;
        // A wheel that has sunk in climbs out of its own rut all the time.
        for (usize k = 0; k < v.wheels.size(); ++k) {
            const VehicleData::Wheel& w = v.wheels[k];
            soft += w.share * (rollingResistance(w.state.surface) + 0.2f * std::sqrt(w.state.sink / (2.f * w.radius)) + 0.08f * (1.f - v.condition.wheels[k].air));
        }
        slows -= turn * v.forward * (body.mass * std::clamp(speed / dt, -kGravity * soft, kGravity * soft));
    }
    bodies->AddForce(body.id, toJolt(slows), JPH::EActivation::DontActivate);

    v.state.throttle = std::abs(forward);
    v.state.brake = brake;
    v.state.steer = v.steer;
}

/// After it: where the wheels are now.
void Physics::Impl::readVehicle(VehicleData& v, f32 dt, f32 substep) {
    const BodySlot& body = *slots.get(v.body);
    for (VehicleData::Wheel& w : v.wheels) w.before = w.now;
    const bool active = v.attached && bodies->IsActive(body.id);
    const glm::vec3 ahead = body.now.rotation * v.forward;
    VehicleState& s = v.state;
    if (!active) {
        s.speed = v.attached ? 0.f : glm::dot(fromJolt(bodies->GetLinearVelocity(body.id)), ahead);
        s.slide = s.throttle = 0.f;
        s.rpm = v.attached ? v.desc.idleRpm : 0.f;
        for (VehicleData::Wheel& w : v.wheels) w.state.spin = w.state.slide = 0.f;
        if (!v.attached) { // carried
            s.wheelsOnGround = 0;
            for (VehicleData::Wheel& w : v.wheels) {
                w.state.onGround = false;
                w.state.load = 0.f;
            }
        }
        return;
    }
    const JPH::WheeledVehicleController& c = v.controller();
    glm::vec3 floor(0.f);
    s.wheelsOnGround = 0;
    s.slide = 0.f;
    for (usize k = 0; k < v.wheels.size(); ++k) {
        VehicleData::Wheel& w = v.wheels[k];
        const JPH::Wheel& j = *v.constraint->GetWheel(static_cast<JPH::uint>(k));
        WheelState& out = w.state;
        out.spin = j.GetAngularVelocity();
        out.steer = -j.GetSteerAngle();
        // Jolt's angle starts over at a full turn. Take the turns from the speed and the rest from it.
        const f32 rolled = std::remainder(j.GetRotationAngle() - w.now.turn, 6.2831853f);
        const f32 turns = std::round((out.spin * dt - rolled) / 6.2831853f);
        w.now.turn += rolled + turns * 6.2831853f;
        w.now.length = j.GetSuspensionLength();
        w.now.steer = out.steer;
        if (std::abs(w.now.turn) > 1000.f) { // keep its precision
            const f32 whole = std::round(w.now.turn / 6.2831853f) * 6.2831853f;
            w.now.turn -= whole;
            w.before.turn -= whole;
        }
        out.onGround = j.HasContact();
        out.ground = out.onGround ? handle(j.GetContactBodyID()) : BodyHandle{};
        out.load = out.onGround ? j.GetSuspensionLambda() / substep : 0.f;
        out.slide = 0.f;
        // The wheel is cast as if it were smaller, so what is drawn at its full size stands in the ground.
        f32 sinks = 0.f;
        if (out.onGround) {
            const f32 pressed = std::sqrt(std::clamp(out.load / std::max(w.share * body.mass * kGravity, 1.f), 0.f, 4.f));
            sinks = std::min(v.desc.surfaceSink[static_cast<usize>(out.surface)] * body.scale.y * pressed, 0.4f * w.radius);
        }
        out.sink += (sinks - out.sink) * std::min(dt / 0.12f, 1.f);
        if (out.sink < 1e-4f && sinks == 0.f) out.sink = 0.f;
        const WheelCondition& state = v.condition.wheels[k];
        // A lost wheel is one that is too small to reach the ground.
        w.settings->mRadius = state.lost ? 0.05f * w.radius : w.radius * (0.86f + 0.14f * state.air) - out.sink;
        w.now.steerBent = state.bent;
        if (!out.onGround) continue;
        ++s.wheelsOnGround;
        out.contact = fromJolt(j.GetContactPosition());
        out.normal = fromJolt(j.GetContactNormal());
        const glm::vec3 ground = fromJolt(j.GetContactPointVelocity());
        const glm::vec3 over = fromJolt(bodies->GetPointVelocity(body.id, j.GetContactPosition())) - ground;
        out.slide = std::hypot(glm::dot(over, fromJolt(j.GetContactLongitudinal())) - out.spin * w.settings->mRadius, glm::dot(over, fromJolt(j.GetContactLateral())));
        s.slide = std::max(s.slide, out.slide);
        floor += ground;
    }
    if (s.wheelsOnGround > 0) floor /= static_cast<f32>(s.wheelsOnGround);
    s.speed = glm::dot(fromJolt(bodies->GetLinearVelocity(body.id)) - floor, ahead);
    s.rpm = c.GetEngine().GetCurrentRPM();
    s.gear = c.GetTransmission().GetCurrentGear();
    s.shifting = v.shiftFor > 0.f || c.GetTransmission().IsSwitchingGear();
}

Expected<VehicleHandle> Physics::createVehicle(BodyHandle body, const VehicleDesc& desc) {
    Impl& d = *impl_;
    BodySlot* s = d.own(body);
    const auto bad = [](std::string_view what) { return makeError(ErrorCode::InvalidArgument, "Physics::createVehicle: {}", what); };
    if (!s || s->type != BodyType::Dynamic) return bad("the body must exist and be Dynamic");
    if (desc.wheels.empty() || desc.wheels.size() > 64) return bad("1 to 64 wheels are needed");
    for (const WheelDesc& w : desc.wheels) {
        if (!finite(w.position) || !(w.radius > 0.f && w.width > 0.f && w.mass > 0.f) || !finite(w.radius) || !finite(w.width) || !finite(w.mass))
            return bad("a wheel's radius, width and mass must be positive, and all finite");
        if (!(w.springFrequency >= 0.2f && w.springFrequency <= 20.f) || !(w.springDamping >= 0.f) || !finite(w.springDamping) || !(w.travelUp >= 0.f) ||
            !(w.travelDown >= 0.f) || !finite(w.travelUp) || !finite(w.travelDown))
            return bad("a wheel's spring must bounce 0.2 to 20 times a second, and its damping and travel be 0 or more");
        if (!finite(w.suspension) || !(w.suspension.y < -0.1f * glm::length(w.suspension))) return bad("a wheel's suspension must point down");
        if (!finite(w.drive) || !finite(w.steer) || std::abs(w.steer) > 1.5f || !finite(w.brake) || !finite(w.handBrake) || !(w.grip >= 0.f) || !finite(w.grip))
            return bad("a wheel's steer must be within 1.5 radians, its grip 0 or more, and all finite");
    }
    if (!finite(desc.forward) || !(std::max(std::abs(desc.forward.x), std::abs(desc.forward.z)) > 0.5f * glm::length(desc.forward)) || !(glm::length(desc.forward) > 0.f))
        return bad("forward must be along X or Z");
    if (!(desc.torque > 0.f) || !finite(desc.torque) || !(desc.idleRpm > 0.f && desc.maxRpm > desc.idleRpm) || !finite(desc.maxRpm) || desc.gears.empty() ||
        !(desc.reverseGear > 0.f) || !finite(desc.reverseGear) || !(desc.finalDrive > 0.f) || !finite(desc.finalDrive) || !finite(desc.shiftTime))
        return bad("torque, speeds and gears must be positive, and maxRpm above idleRpm");
    for (const f32 g : desc.gears) {
        if (!(g > 0.f) || !finite(g)) return bad("a gear must be above 0");
    }
    for (const f32 sink : desc.surfaceSink) {
        if (!(sink >= 0.f) || !finite(sink)) return bad("surfaceSink must be 0 or more");
    }
    for (const f32 g : desc.surfaceGrip) {
        if (!(g >= 0.f) || !finite(g)) return bad("a surface's grip must be 0 or more");
    }
    for (const f32 value : {desc.brake, desc.handBrake, desc.antiRoll, desc.drag, desc.downforce, desc.steerTime, desc.maxLean}) {
        if (!(value >= 0.f) || !finite(value)) return bad("brakes, stiffness, drag and times must be 0 or more");
    }
    if (desc.leans && desc.wheels.size() < 2) return bad("a motorcycle needs two wheels");
    destroyVehicle(s->vehicle);
    auto data = std::make_unique<VehicleData>();
    data->desc = desc;
    data->condition.wheels.resize(desc.wheels.size());
    data->body = body;
    data->state.rpm = desc.idleRpm;
    d.rebuild(*data);
    if (!data->constraint) return makeError(ErrorCode::Unknown, "Physics::createVehicle: the body is locked");
    d.attach(*data, true);
    const VehicleHandle h = d.vehicles.add({std::move(data)});
    s->vehicle = h;
    d.bodies->ActivateBody(s->id);
    return h;
}

void Physics::destroyVehicle(VehicleHandle vehicle) {
    Impl& d = *impl_;
    VehicleSlot* v = d.vehicles.get(vehicle);
    if (!v) return;
    d.attach(*v->data, false);
    if (BodySlot* s = d.slots.get(v->data->body)) {
        s->vehicle = {};
        {
            const JPH::BodyLockWrite lock(d.system.GetBodyLockInterface(), s->id);
            if (lock.Succeeded()) lock.GetBody().GetMotionProperties()->SetLinearDamping(s->linearDamping);
        }
        d.bodies->ActivateBody(s->id);
    }
    d.vehicles.remove(vehicle);
}

bool Physics::valid(VehicleHandle vehicle) const { return impl_->vehicles.get(vehicle) != nullptr; }

BodyHandle Physics::bodyOf(VehicleHandle vehicle) const {
    const VehicleSlot* v = impl_->vehicles.get(vehicle);
    return v ? v->data->body : BodyHandle{};
}

void Physics::setCondition(VehicleHandle vehicle, const VehicleCondition& condition) {
    Impl& d = *impl_;
    VehicleSlot* v = d.vehicles.get(vehicle);
    if (!v) return;
    VehicleData& data = *v->data;
    VehicleCondition now = condition;
    now.wheels.resize(data.desc.wheels.size());
    now.engine = std::isfinite(now.engine) ? std::clamp(now.engine, 0.f, 1.f) : 1.f;
    for (WheelCondition& w : now.wheels) {
        w.air = std::isfinite(w.air) ? std::clamp(w.air, 0.f, 1.f) : 1.f;
        w.bent = std::isfinite(w.bent) ? std::clamp(w.bent, -0.6f, 0.6f) : 0.f;
    }
    data.condition = std::move(now);
    d.bodies->ActivateBody(d.slots.get(data.body)->id); // it may sink onto a corner
}

VehicleCondition Physics::condition(VehicleHandle vehicle) const {
    const VehicleSlot* v = impl_->vehicles.get(vehicle);
    return v ? v->data->condition : VehicleCondition{};
}

std::vector<VehicleHandle> Physics::vehicles() const {
    std::vector<VehicleHandle> out;
    const auto& all = impl_->vehicles;
    for (u32 k = 0; k < all.slots.size(); ++k) {
        if (all.slots[k].used) out.push_back(all.handle(k));
    }
    return out;
}

const VehicleDesc* Physics::description(VehicleHandle vehicle) const {
    const VehicleSlot* v = impl_->vehicles.get(vehicle);
    return v ? &v->data->desc : nullptr;
}

void Physics::setInput(VehicleHandle vehicle, const VehicleInput& input) {
    VehicleSlot* v = impl_->vehicles.get(vehicle);
    if (!v || !finite(input.throttle) || !finite(input.steer) || !finite(input.brake) || !finite(input.handBrake)) return;
    VehicleInput& in = v->data->input;
    in = input;
    in.throttle = std::clamp(in.throttle, -1.f, 1.f);
    in.steer = std::clamp(in.steer, -1.f, 1.f);
    in.brake = std::clamp(in.brake, 0.f, 1.f);
    in.handBrake = std::clamp(in.handBrake, 0.f, 1.f);
}

VehicleInput Physics::input(VehicleHandle vehicle) const {
    const VehicleSlot* v = impl_->vehicles.get(vehicle);
    return v ? v->data->input : VehicleInput{};
}

VehicleState Physics::state(VehicleHandle vehicle) const {
    const VehicleSlot* v = impl_->vehicles.get(vehicle);
    return v ? v->data->state : VehicleState{};
}

u32 Physics::wheelCount(VehicleHandle vehicle) const {
    const VehicleSlot* v = impl_->vehicles.get(vehicle);
    return v ? static_cast<u32>(v->data->wheels.size()) : 0;
}

WheelState Physics::wheel(VehicleHandle vehicle, u32 index, f32 alpha) const {
    const VehicleSlot* v = impl_->vehicles.get(vehicle);
    if (!v || index >= v->data->wheels.size()) return {};
    const VehicleData::Wheel& w = v->data->wheels[index];
    WheelState out = w.state;
    const f32 t = std::clamp(alpha, 0.f, 1.f);
    out.pose = wheelPose(*v->data, w, {glm::mix(w.before.length, w.now.length, t), glm::mix(w.before.steer, w.now.steer, t), glm::mix(w.before.turn, w.now.turn, t)});
    return out;
}

// -- Cloth ----------------------------------------------------------------------------------------

/// Hold a particle where it is.
void Physics::Impl::hold(ClothData& c, const ClothPin& pin, u32 particle) {
    ClothData::Pin p;
    p.particle = particle;
    p.breakForce = pin.breakForce;
    p.at = c.now[particle];
    if (const BodySlot* s = slots.get(pin.body)) {
        p.body = pin.body;
        p.id = s->id;
        const JPH::Body& b = *system.GetBodyLockInterfaceNoLock().TryGetBody(s->id);
        p.at = fromJolt(b.GetRotation().Conjugated() * (toJolt(p.at) - b.GetCenterOfMassPosition()));
    }
    if (ClothData::Pin* old = c.pinOf(particle)) *old = p;
    else c.pins.push_back(p);
}

/// The particles that are tied to something that does not give. True if they are others than before.
bool Physics::Impl::weaveAgain(ClothData& c) const {
    std::vector<u32> anchors;
    for (u32 p = 0; p < c.loose.size(); ++p) {
        if (c.loose[p] <= 0.f) anchors.push_back(p);
    }
    for (const ClothData::Pin& p : c.pins) {
        if (p.anchor(p.id.IsInvalid() ? nullptr : system.GetBodyLockInterfaceNoLock().TryGetBody(p.id))) anchors.push_back(p.particle);
    }
    std::ranges::sort(anchors);
    const auto twice = std::ranges::unique(anchors);
    anchors.erase(twice.begin(), twice.end());
    if (anchors == c.anchors) return false;
    c.anchors = std::move(anchors);
    return true;
}

/// Its threads anew, everything else as it is.
void Physics::Impl::reweave(ClothData& c) {
    const JPH::Body& old = softOf(c);
    const auto& was = *static_cast<const JPH::SoftBodyMotionProperties*>(old.GetMotionProperties());
    JPH::SoftBodyCreationSettings settings = old.GetSoftBodyCreationSettings();
    settings.mSettings = weave(c);
    JPH::Body* soft = bodies->CreateSoftBody(settings);
    if (!soft) return; // no room for a moment: it goes on with the old ones
    auto& now = static_cast<JPH::SoftBodyMotionProperties*>(soft->GetMotionProperties())->GetVertices();
    const JPH::Vec3 shift = old.GetCenterOfMassPosition() - soft->GetCenterOfMassPosition();
    for (usize p = 0; p < now.size(); ++p) {
        now[p].mPosition = was.GetVertex(static_cast<JPH::uint>(p)).mPosition + shift;
        now[p].mVelocity = was.GetVertex(static_cast<JPH::uint>(p)).mVelocity;
    }
    if (!c.alone) bodies->RemoveBody(c.id);
    bodies->DestroyBody(c.id);
    c.id = soft->GetID();
    if (!c.alone) bodies->AddBody(c.id, JPH::EActivation::DontActivate);
    bodies->SetPosition(c.id, soft->GetPosition(), JPH::EActivation::DontActivate); // its bounds are where it is now
    wake(c);
}

/// Before each step: pins whose body is gone let go, and the wind where it hangs.
void Physics::Impl::readyCloth(ClothData& c) {
    std::erase_if(c.pins, [&](const ClothData::Pin& p) {
        if (p.id.IsInvalid() || slots.get(p.body)) return false;
        static_cast<JPH::SoftBodyMotionProperties*>(softOf(c).GetMotionProperties())->GetVertex(p.particle).mInvMass = 1.f / c.mass[p.particle];
        wake(c);
        return true;
    });
    bool fine = c.selfCollision || c.alone || !c.to.empty() || !c.lies.empty(), pulled = false;
    for (const ClothData::Pin& p : c.pins) {
        const JPH::Body* b = p.id.IsInvalid() ? nullptr : system.GetBodyLockInterfaceNoLock().TryGetBody(p.id);
        fine = fine || !p.anchor(b);
        pulled = pulled || (b && b->IsActive());
    }
    if (fine != c.fine) {
        const bool was = awake(c);
        c.fine = fine;
        if (fine && !c.alone) bodies->DeactivateBody(c.id);
        static_cast<JPH::SoftBodyMotionProperties*>(softOf(c).GetMotionProperties())->SetNumIterations(fine ? 1 : c.iterations);
        if (was) wake(c);
    }
    if (weaveAgain(c)) reweave(c);
    JPH::Body& soft = softOf(c);
    for (ClothData::Lies& l : c.lies) {
        const ClothBodySlot* b = clothBodies.get(l.handle);
        l.body = b ? b->data.get() : nullptr;
        pulled = pulled || (l.body && l.body->version() != l.seen);
    }
    if (pulled && !awake(c)) wake(c);
    c.bounds = soft.GetWorldSpaceBounds();
    const JPH::Vec3 low = c.bounds.mMin, size = c.bounds.GetSize();
    f32 strongest = 0.f;
    const bool little = size.Length() < 1.f;
    for (usize k = 0; k < 8; ++k) {
        glm::vec3 w(0.f);
        if (wind && c.wind != 0.f && c.fabric.air > 0.f) {
            if (little && k > 0) {
                w = c.air[0];
            } else {
                const glm::vec3 corner = little ? glm::vec3(0.5f) : glm::vec3(k & 1 ? 1.f : 0.f, k & 2 ? 1.f : 0.f, k & 4 ? 1.f : 0.f);
                w = wind(fromJolt(low) + corner * fromJolt(size)) * c.wind;
                if (!finite(w)) w = glm::vec3(0.f);
            }
        }
        c.air[k] = w;
        strongest = std::max(strongest, glm::dot(w, w));
    }
    if (0.75f * strongest * c.fabric.air > 0.5f * c.fabric.weight && !awake(c)) wake(c); // half a m/s²
}

void Physics::Impl::wake(ClothData& c) {
    c.awake = true;
    c.calmFor = 0.f;
    c.stayedFor = 0.f;
    c.slowFor = 0.f;
    c.stayedAt.clear();
    if (!c.fine) bodies->ActivateBody(c.id);
}

Expected<ClothHandle> Physics::createCloth(const ClothDesc& desc) {
    Impl& d = *impl_;
    auto data = std::make_unique<ClothData>();
    JPH::SoftBodyCreationSettings settings;
    if (auto r = prepareCloth(desc, *data, settings); !r) return Unexpected(r.error());
    for (const ClothPin& p : desc.pins) {
        if (p.body.valid() && !d.get(p.body)) return makeError(ErrorCode::InvalidArgument, "Physics::createCloth: the body of a pin does not exist");
    }
    settings.mObjectLayer = objectLayer(data->layer, true);
    const ClothHandle h = d.cloths.add({std::move(data)});
    settings.mUserData = h.index;
    ClothData& c = *d.cloth(h);
    for (const ClothPin& p : desc.pins) d.hold(c, p, c.particleOf[p.vertex]);
    (void)d.weaveAgain(c);
    settings.mSettings = weave(c);
    if (c.alone) {
        const JPH::Body* made = d.bodies->CreateSoftBody(settings); // not in the world: nothing finds it
        if (made) c.id = made->GetID();
    } else {
        c.id = d.bodies->CreateAndAddSoftBody(settings, JPH::EActivation::Activate);
    }
    if (c.id.IsInvalid()) {
        d.cloths.remove(h);
        return makeError(ErrorCode::OutOfMemory, "Physics::createCloth: more than {} bodies (PhysicsConfig::maxBodies)", d.system.GetMaxBodies());
    }
    if (!desc.start.empty()) {
        JPH::Body& soft = d.softOf(c);
        const JPH::Vec3 center = soft.GetCenterOfMassPosition();
        auto& vertices = static_cast<JPH::SoftBodyMotionProperties*>(soft.GetMotionProperties())->GetVertices();
        for (usize p = 0; p < vertices.size(); ++p) vertices[p].mPosition = toJolt(c.now[p]) - center;
        d.bodies->SetPosition(c.id, soft.GetPosition(), JPH::EActivation::DontActivate);
    }
    d.readyCloth(c);
    return h;
}

void Physics::destroyCloth(ClothHandle cloth) {
    Impl& d = *impl_;
    const ClothData* c = d.cloth(cloth);
    if (!c) return;
    const JPH::BodyID id = c->id;
    if (!c->alone) d.bodies->RemoveBody(id);
    d.bodies->DestroyBody(id);
    d.cloths.remove(cloth);
}

bool Physics::valid(ClothHandle cloth) const { return impl_->cloth(cloth) != nullptr; }

ClothState Physics::state(ClothHandle cloth) const {
    ClothState out;
    const ClothData* c = impl_->cloth(cloth);
    if (!c) return out;
    out.active = impl_->awake(*c);
    out.vertices = static_cast<u32>(c->now.size());
    out.pins = static_cast<u32>(c->pins.size());
    out.touching = out.active ? c->touching : 0;
    for (usize e = 0; e < c->edges.size(); ++e) {
        out.stretch = std::max(out.stretch, glm::distance(c->now[c->edges[e][0]], c->now[c->edges[e][1]]) / std::max(c->lengths[e], 1e-6f) - 1.f);
    }
    const f32 share = 1.f / static_cast<f32>(c->now.size());
    for (const JPH::SoftBodyVertex& v : static_cast<const JPH::SoftBodyMotionProperties*>(impl_->softOf(*c).GetMotionProperties())->GetVertices())
        out.speed += out.active ? v.mVelocity.Length() * share : 0.f;
    for (const glm::vec3& p : c->now) out.center += p * share;
    return out;
}

u32 Physics::vertexCount(ClothHandle cloth) const {
    const ClothData* c = impl_->cloth(cloth);
    return c ? static_cast<u32>(c->particleOf.size()) : 0;
}

void Physics::clothVertices(ClothHandle cloth, std::span<glm::vec3> positions, std::span<glm::vec3> normals, f32 alpha) const {
    const ClothData* c = impl_->cloth(cloth);
    if (!c) return;
    const f32 t = std::clamp(alpha, 0.f, 1.f);
    std::vector<glm::vec3> at(c->now.size());
    for (usize p = 0; p < at.size(); ++p) at[p] = t >= 1.f ? c->now[p] : glm::mix(c->before[p], c->now[p], t);
    for (usize k = 0; k < std::min(positions.size(), c->particleOf.size()); ++k) positions[k] = at[c->particleOf[k]];
    if (normals.empty()) return;
    std::vector<glm::vec3> up(at.size(), glm::vec3(0.f));
    for (usize f = 0; f < c->faces.size(); f += 3) {
        const u32 i = c->faces[f], j = c->faces[f + 1], k = c->faces[f + 2];
        const glm::vec3 n = glm::cross(at[j] - at[i], at[k] - at[i]); // weighted by area
        up[i] += n;
        up[j] += n;
        up[k] += n;
    }
    for (glm::vec3& n : up) {
        const f32 length = glm::length(n);
        n = length > 1e-20f ? n / length : glm::vec3(0.f, 1.f, 0.f);
    }
    for (usize k = 0; k < std::min(normals.size(), c->particleOf.size()); ++k) normals[k] = up[c->particleOf[k]];
}

void Physics::pin(ClothHandle cloth, const ClothPin& pin) {
    Impl& d = *impl_;
    ClothData* c = d.cloth(cloth);
    if (!c || pin.vertex >= c->particleOf.size() || !(pin.breakForce > 0.f) || (pin.body.valid() && !d.get(pin.body))) return;
    d.hold(*c, pin, c->particleOf[pin.vertex]);
    d.wake(*c);
}

void Physics::unpin(ClothHandle cloth, u32 vertex) {
    Impl& d = *impl_;
    ClothData* c = d.cloth(cloth);
    if (!c || vertex >= c->particleOf.size()) return;
    const u32 p = c->particleOf[vertex];
    if (std::erase_if(c->pins, [&](const ClothData::Pin& pin) { return pin.particle == p; }) == 0) return;
    static_cast<JPH::SoftBodyMotionProperties*>(d.softOf(*c).GetMotionProperties())->GetVertex(p).mInvMass = 1.f / c->mass[p];
    d.wake(*c);
}

bool Physics::pinned(ClothHandle cloth, u32 vertex) const {
    const ClothData* c = impl_->cloth(cloth);
    return c && vertex < c->particleOf.size() && c->pinOf(c->particleOf[vertex]);
}

void Physics::movePin(ClothHandle cloth, u32 vertex, const glm::vec3& position) {
    ClothData* c = impl_->cloth(cloth);
    if (!c || vertex >= c->particleOf.size() || !finite(position)) return;
    ClothData::Pin* p = c->pinOf(c->particleOf[vertex]);
    if (!p || !p->id.IsInvalid() || p->at == position) return;
    p->at = position;
    impl_->wake(*c);
}

glm::vec3 Physics::pinForce(ClothHandle cloth, u32 vertex) const {
    const ClothData* c = impl_->cloth(cloth);
    const ClothData::Pin* p = c && vertex < c->particleOf.size() ? c->pinOf(c->particleOf[vertex]) : nullptr;
    return p ? p->force : glm::vec3(0.f);
}

void Physics::moveCloth(ClothHandle cloth, const glm::vec3& by, const glm::quat& turn, const glm::vec3& around) {
    Impl& d = *impl_;
    ClothData* c = d.cloth(cloth);
    if (!c || !finite(by) || !finite(turn) || !finite(around)) return;
    JPH::Body& soft = d.softOf(*c);
    const JPH::Quat q = toJolt(turn);
    const auto move = [&](const glm::vec3& p) { return around + by + fromJolt(q * toJolt(p - around)); };
    const glm::vec3 center = move(fromJolt(soft.GetCenterOfMassPosition()));
    for (JPH::SoftBodyVertex& v : static_cast<JPH::SoftBodyMotionProperties*>(soft.GetMotionProperties())->GetVertices()) {
        v.mPosition = q * v.mPosition;
        v.mVelocity = q * v.mVelocity;
    }
    d.bodies->SetPosition(c->id, toJolt(center), JPH::EActivation::DontActivate);
    for (glm::vec3& p : c->to) p = move(p);
    c->from = c->to;
    d.wake(*c);
    for (glm::vec3& p : c->now) p = move(p);
    c->before = c->now;
    for (ClothData::Pin& p : c->pins) {
        if (p.id.IsInvalid()) p.at = move(p.at);
    }
}

void Physics::addClothImpulse(ClothHandle cloth, const glm::vec3& impulse, const glm::vec3& point, f32 radius) {
    Impl& d = *impl_;
    ClothData* c = d.cloth(cloth);
    if (!c || !finite(impulse) || !finite(point) || !(radius > 0.f)) return;
    std::vector<f32> share(c->now.size());
    f32 sum = 0.f;
    for (usize p = 0; p < share.size(); ++p) {
        const f32 x = 1.f - glm::distance(c->now[p], point) / radius;
        share[p] = x > 0.f ? x * c->mass[p] : 0.f;
        sum += share[p];
    }
    if (!(sum > 0.f)) return;
    auto& vertices = static_cast<JPH::SoftBodyMotionProperties*>(d.softOf(*c).GetMotionProperties())->GetVertices();
    for (usize p = 0; p < share.size(); ++p) {
        if (vertices[p].mInvMass > 0.f) vertices[p].mVelocity += toJolt(impulse * (share[p] / (sum * c->mass[p])));
    }
    d.wake(*c);
}

void Physics::setCollide(ClothHandle cloth, BodyHandle body, bool collide) {
    ClothData* c = impl_->cloth(cloth);
    const BodySlot* s = impl_->get(body);
    if (!c || !s) return;
    std::erase_if(c->meets, [&](const auto& m) { return m.first == s->id; });
    c->meets.emplace_back(s->id, collide);
    impl_->wake(*c);
}

void Physics::setClothWind(ClothHandle cloth, f32 part) {
    if (ClothData* c = impl_->cloth(cloth); c && finite(part)) c->wind = part;
}

void Physics::setClothPressure(ClothHandle cloth, f32 pascal) {
    ClothData* c = impl_->cloth(cloth);
    if (!c || !finite(pascal)) return;
    f32 volume = 0.f;
    for (usize i = 0; i < c->faces.size(); i += 3) volume += glm::dot(c->rest[c->faces[i]], glm::cross(c->rest[c->faces[i + 1]], c->rest[c->faces[i + 2]])) / 6.f;
    static_cast<JPH::SoftBodyMotionProperties*>(impl_->softOf(*c).GetMotionProperties())->SetPressure(std::max(pascal, 0.f) * std::abs(volume));
    impl_->wake(*c);
}

void Physics::setClothIterations(ClothHandle cloth, u32 iterations) {
    ClothData* c = impl_->cloth(cloth);
    if (!c) return;
    c->iterations = std::clamp(iterations, 1u, 1000u);
    if (!c->fine) static_cast<JPH::SoftBodyMotionProperties*>(impl_->softOf(*c).GetMotionProperties())->SetNumIterations(c->iterations);
}

void Physics::setUserData(ClothHandle cloth, u64 data) {
    if (ClothData* c = impl_->cloth(cloth)) c->userData = data;
}

u64 Physics::userData(ClothHandle cloth) const {
    const ClothData* c = impl_->cloth(cloth);
    return c ? c->userData : 0;
}

void Physics::setWind(std::function<glm::vec3(const glm::vec3& point)> wind) { impl_->wind = std::move(wind); }

void Physics::Impl::stepAlone(std::span<ClothData* const> list, f32 dt) {
    std::vector<ClothBodyData*> lain;
    for (ClothData* c : list) {
        c->still = true;
        readyCloth(*c);
        for (const ClothData::Lies& l : c->lies) {
            ClothBodySlot* b = clothBodies.get(l.handle);
            if (b && std::ranges::find(lain, b->data.get()) == lain.end()) lain.push_back(b->data.get());
        }
    }
    each(static_cast<u32>(lain.size()), [&](u32 k) { lain[k]->prepare(); });
    const auto one = [&](u32 k) {
        ClothData& c = *list[k];
        JPH::Body& soft = softOf(c);
        beforeClothStep(c, soft, system.GetBodyLockInterfaceNoLock(), dt);
        if (c.fine) fineClothStep(c, soft, system, dt);
        else static_cast<JPH::SoftBodyMotionProperties*>(soft.GetMotionProperties())->CustomUpdate(dt, soft, system);
        afterClothStep(c, soft);
    };
    each(static_cast<u32>(list.size()), one);
    for (ClothData* c : list) {
        JPH::Body& soft = softOf(*c);
        if (!c->fine && clothRests(*c, soft, dt, true)) bodies->DeactivateBody(c->id);
        c->still = false;
    }
}

void Physics::stepCloth(ClothHandle cloth, f32 dt, u32 steps) {
    Impl& d = *impl_;
    ClothData* c = d.cloth(cloth);
    if (!c || !(dt > 0.f) || !finite(dt)) return;
    if (!d.awake(*c)) d.wake(*c);
    for (u32 k = 0; k < steps && d.awake(*c); ++k) d.stepAlone({&c, 1}, dt);
    c->before = c->now;
    d.bodies->SetPosition(c->id, d.softOf(*c).GetPosition(), JPH::EActivation::DontActivate); // queries find it where it is now
}

void Physics::stepCloths(std::span<const ClothHandle> cloths, f32 dt) {
    Impl& d = *impl_;
    if (!(dt > 0.f) || !finite(dt)) return;
    std::vector<ClothData*> list;
    for (const ClothHandle h : cloths) {
        ClothData* c = d.cloth(h);
        if (!c || std::ranges::find(list, c) != list.end()) continue;
        d.readyCloth(*c); // what it lies on may have moved, or the wind wakes it
        c->before = c->now;
        if (d.awake(*c)) list.push_back(c);
    }
    d.stepAlone(list, dt);
    for (ClothData* c : list) {
        c->before = c->now;
        if (!c->alone) d.bodies->SetPosition(c->id, d.softOf(*c).GetPosition(), JPH::EActivation::DontActivate);
    }
}

Expected<ClothBodyHandle> Physics::createClothBody(std::span<const glm::vec3> vertices, std::span<const u32> indices) {
    if (!std::ranges::all_of(vertices, [](const glm::vec3& v) { return finite(v); })) return makeError(ErrorCode::InvalidArgument, "Physics::createClothBody: a vertex is not finite");
    auto data = std::make_unique<ClothBodyData>();
    if (!data->build(vertices, indices)) return makeError(ErrorCode::InvalidArgument, "Physics::createClothBody: it needs triangles, and indices of its vertices");
    return impl_->clothBodies.add({std::move(data)});
}

void Physics::destroyClothBody(ClothBodyHandle body) { impl_->clothBodies.remove(body); }

bool Physics::valid(ClothBodyHandle body) const { return impl_->clothBodies.get(body) != nullptr; }

void Physics::moveClothBody(ClothBodyHandle body, std::span<const glm::vec3> vertices) {
    ClothBodySlot* s = impl_->clothBodies.get(body);
    if (s && std::ranges::all_of(vertices, [](const glm::vec3& v) { return finite(v); })) s->data->move(vertices);
}

void Physics::setClothBodies(ClothHandle cloth, std::span<const ClothBodyHandle> bodies) {
    ClothData* c = impl_->cloth(cloth);
    if (!c || std::ranges::equal(c->lies, bodies, {}, &ClothData::Lies::handle)) return;
    std::vector<ClothData::Lies> lies;
    for (const ClothBodyHandle b : bodies) {
        const auto known = std::ranges::find(c->lies, b, &ClothData::Lies::handle);
        if (known != c->lies.end()) lies.push_back(*known);
        else lies.push_back({.handle = b, .hints = std::vector<u32>(c->rest.size(), ~0u)});
    }
    c->lies = std::move(lies);
    impl_->wake(*c);
}

void Physics::setClothTargets(ClothHandle cloth, std::span<const glm::vec3> positions) {
    ClothData* c = impl_->cloth(cloth);
    if (!c || c->to.empty() || positions.size() != c->particleOf.size()) return;
    bool moves = false;
    for (usize k = 0; k < positions.size(); ++k) {
        if (!finite(positions[k])) continue;
        glm::vec3& to = c->to[c->particleOf[k]];
        moves = moves || glm::distance(to, positions[k]) > 1e-5f;
        to = positions[k];
    }
    if (!c->aimed) c->from = c->to; // it may have started elsewhere, hanging
    c->aimed = true;
    if (moves && !impl_->awake(*c)) impl_->wake(*c);
}

void Physics::carryCloth(ClothHandle cloth, const glm::vec3& by, const glm::quat& turn, const glm::vec3& around) {
    ClothData* c = impl_->cloth(cloth);
    if (!c || !finite(by) || !finite(turn) || !finite(around)) return;
    c->carried = true;
    c->carryBy = by;
    c->carryTurn = glm::normalize(turn);
    c->carryAround = around;
    if (!impl_->awake(*c)) impl_->wake(*c);
}

void Physics::parallel(u32 count, const std::function<void(u32)>& work) { impl_->each(count, work); }

// -- Step -----------------------------------------------------------------------------------------

namespace {

glm::vec3 approach(const glm::vec3& from, const glm::vec3& to, f32 most) {
    const glm::vec3 way = to - from;
    const f32 length = glm::length(way);
    return length <= most ? to : from + way * (most / length);
}

void moveCharacter(JPH::PhysicsSystem& system, JPH::TempAllocator& temporary, CharacterSlot& c, const JPH::BodyFilter& others, f32 dt) {
    JPH::CharacterVirtual& v = *c.character;
    const glm::vec3 gravity = fromJolt(system.GetGravity());
    v.UpdateGroundVelocity();
    const glm::vec3 ground = fromJolt(v.GetGroundVelocity());
    const f32 vertical = v.GetLinearVelocity().GetY();
    const bool standing = v.GetGroundState() == JPH::CharacterBase::EGroundState::OnGround && vertical - ground.y < 0.1f;
    const glm::vec3 level(1.f, 0.f, 1.f);
    if (standing && !c.onGround) c.walk -= ground * level; // landed: speeds are now over the ground
    if (!standing && c.onGround) c.walk += ground * level; // left it, taking its speed along
    c.onGround = standing;

    glm::vec3 velocity;
    glm::vec3 floor(0.f), expected(0.f), pull = gravity;
    if (c.input.floating) {
        const glm::vec3 before(c.walk.x, vertical, c.walk.z);
        velocity = approach(before, c.input.velocity, c.desc.airAcceleration * dt);
        c.walk = velocity * level;
        c.onGround = false;
    } else {
        c.walk = approach(c.walk, c.input.velocity * level, (standing ? c.desc.acceleration : c.desc.airAcceleration) * dt);
        velocity = c.walk;
        if (standing) {
            floor = ground;
            if (c.input.jump > 0.f && c.jumpFor > 0.f) {
                velocity += ground;
                velocity.y += c.input.jump;
                c.input.jump = c.jumpFor = 0.f;
                c.walk += ground * level;
                floor = glm::vec3(0.f);
                c.onGround = false;
            } else {
                // On a slope as fast as on the level. Uphill Jolt turns the level velocity along the
                // ground, which shortens it. (Not on the edges of stairs, where the normal jumps.)
                const glm::vec3 up = fromJolt(v.GetGroundNormal());
                const glm::vec3 along = c.walk - up * glm::dot(c.walk, up);
                const f32 speed = glm::length(c.walk), left = glm::length(along);
                if (speed > 1e-4f && left > 0.5f * speed && glm::dot(up, c.groundNormal) > 0.99f) {
                    const bool climbing = along.y > 0.f;
                    velocity *= climbing ? speed / left : left / speed;
                    expected = along * (speed / left);
                } else {
                    expected = along;
                }
                // Straight into the ground: feet do not creep downhill, or to the low side of a banked train.
                if (up.y > 0.f && glm::dot(up, c.groundNormal) > 0.99f) pull = up * glm::dot(gravity, up);
                c.groundNormal = up;
                velocity += ground;
            }
        } else {
            velocity.y = vertical;
        }
        velocity += pull * dt;
        if (v.GetGroundState() == JPH::CharacterBase::EGroundState::OnSteepGround) velocity = fromJolt(v.CancelVelocityTowardsSteepSlopes(toJolt(velocity)));
    }
    c.jumpFor = std::max(c.jumpFor - dt, 0.f);
    if (c.jumpFor <= 0.f) c.input.jump = 0.f;

    const JPH::ObjectLayer layer = objectLayer(c.desc.layer, true);
    JPH::CharacterVirtual::ExtendedUpdateSettings how;
    const f32 step = c.input.floating ? 0.f : std::max(c.desc.stepHeight, 0.f);
    how.mStickToFloorStepDown = JPH::Vec3(0.f, -step, 0.f);
    how.mWalkStairsStepUp = JPH::Vec3(0.f, step, 0.f);
    v.SetLinearVelocity(toJolt(velocity));
    v.ExtendedUpdate(dt, toJolt(gravity), how, system.GetDefaultBroadPhaseLayerFilter(layer), system.GetDefaultLayerFilter(layer), others, {}, temporary);

    c.before = c.now;
    c.now = fromJolt(v.GetPosition());
    c.velocity = (c.now - c.before) / dt;
    // What a wall or a ceiling took away is gone.
    const glm::vec3 own = (c.velocity - floor) * level, tried = (standing && c.onGround ? expected : velocity) * level;
    if (const f32 speed = glm::dot(tried, tried); speed > 1e-6f) {
        const f32 kept = std::clamp(glm::dot(own, tried) / speed, 0.f, 1.f);
        if (kept < 0.9f) c.walk *= kept;
    }
    if (velocity.y > 0.f && c.velocity.y < velocity.y) velocity.y = std::max(c.velocity.y, 0.f);
    v.SetLinearVelocity(toJolt(velocity));
    if (v.GetGroundState() != JPH::CharacterBase::EGroundState::OnGround && c.onGround) {
        c.onGround = false;
        c.walk += ground * level;
    } else if (v.GetGroundState() == JPH::CharacterBase::EGroundState::OnGround && !c.onGround && !c.input.floating && velocity.y - ground.y < 0.1f) {
        c.onGround = true;
        c.walk -= fromJolt(v.GetGroundVelocity()) * level;
    }
}

/// N that held the joint together in the last step.
f32 strain(const JointSlot& j, f32 dt) {
    const JPH::TwoBodyConstraint* c = j.constraint;
    f32 impulse = 0.f;
    switch (j.desc.type) {
        case JointType::Fixed: impulse = static_cast<const JPH::FixedConstraint*>(c)->GetTotalLambdaPosition().Length(); break;
        case JointType::Point: impulse = static_cast<const JPH::PointConstraint*>(c)->GetTotalLambdaPosition().Length(); break;
        case JointType::Hinge: impulse = static_cast<const JPH::HingeConstraint*>(c)->GetTotalLambdaPosition().Length(); break;
        case JointType::Cone: impulse = static_cast<const JPH::SwingTwistConstraint*>(c)->GetTotalLambdaPosition().Length(); break;
        case JointType::Distance: impulse = std::abs(static_cast<const JPH::DistanceConstraint*>(c)->GetTotalLambdaPosition()); break;
        case JointType::Slider: {
            const auto* s = static_cast<const JPH::SliderConstraint*>(c);
            const JPH::Vector<2> across = s->GetTotalLambdaPosition();
            impulse = std::hypot(across[0], across[1], s->GetTotalLambdaPositionLimits());
            break;
        }
    }
    return impulse / dt;
}

} // namespace

void Physics::step(f32 dt) {
    Impl& d = *impl_;
    if (!(dt > 0.f) || !finite(dt)) return;
    const auto start = std::chrono::steady_clock::now();

    // Bodies moved by the app get there by the end of the step.
    for (const BodyHandle h : d.targeted) {
        BodySlot* s = d.own(h);
        if (!s || !s->target) continue;
        d.bodies->MoveKinematic(s->id, toJolt(s->target->position), toJolt(s->target->rotation), dt);
        s->target.reset();
        d.stopping.push_back(h);
    }
    d.targeted.clear();

    for (const BodyHandle h : d.wasActive) {
        if (BodySlot* s = d.get(h)) s->before = s->now;
    }
    for (auto& c : d.characters.slots) {
        if (!c.used) continue;
        QueryFilter others{.sensors = true}; // Jolt leaves out sensors itself
        others.ignoreAlso = d.slots.get(c.value.body)->strangers;
        d.leaveFlying(c.value, dt, others.ignoreAlso);
        const glm::vec3 velocity = c.value.velocity;
        moveCharacter(d.system, d.temporary, c.value, SolidFilter(d.slots, others), dt);
        d.meet(c.value, velocity, dt);
    }
    const int substeps = std::clamp(static_cast<int>(std::ceil(dt * 60.f - 0.01f)), 1, 8);
    for (auto& v : d.vehicles.slots) {
        if (v.used) d.driveVehicle(*v.value.data, dt, dt / static_cast<f32>(substeps));
    }

    std::vector<ClothData*> waving, fine;
    for (auto& s : d.cloths.slots) {
        if (!s.used) continue;
        ClothData& c = *s.value.data;
        if (c.alone) continue;
        d.readyCloth(c);
        c.before = c.now;
        if (c.fine) fine.push_back(&c);
        else if (d.awake(c)) waving.push_back(&c);
    }
    const auto each = [&d](std::vector<ClothData*>& all, auto&& work) {
        if (all.size() < 2) {
            for (ClothData* c : all) work(*c);
            return;
        }
        JPH::JobSystem::Barrier* barrier = d.jobs->CreateBarrier();
        for (ClothData* c : all) barrier->AddJob(d.jobs->CreateJob("cloth", JPH::Color::sGreen, [&work, c] { work(*c); }));
        d.jobs->WaitForJobs(barrier);
        d.jobs->DestroyBarrier(barrier);
    };
    each(waving, [&d, dt](ClothData& c) { beforeClothStep(c, d.softOf(c), d.system.GetBodyLockInterfaceNoLock(), dt); });
    // Jolt wakes cloth that something touches, and steps it. That tells when to wake the fine ones; the step itself is undone.
    struct Kept {
        JPH::Vec3 position;
        JPH::Array<JPH::SoftBodyVertex> vertices;
    };
    std::vector<Kept> kept;
    for (const ClothData* c : fine) {
        const JPH::Body& soft = d.softOf(*c);
        kept.push_back({soft.GetPosition(), static_cast<const JPH::SoftBodyMotionProperties*>(soft.GetMotionProperties())->GetVertices()});
    }

    const JPH::EPhysicsUpdateError error = d.system.Update(dt, substeps, &d.temporary, d.jobs.get());
    if (error != JPH::EPhysicsUpdateError::None && !d.warned) {
        d.warned = true;
        log::warn("Physics: too many contacts at once, some are missed (PhysicsConfig::maxContacts)");
    }

    each(waving, [&d](ClothData& c) { afterClothStep(c, d.softOf(c)); });
    for (usize k = 0; k < fine.size(); ++k) {
        ClothData& c = *fine[k];
        JPH::Body& soft = d.softOf(c);
        if (d.bodies->IsActive(c.id)) {
            d.bodies->DeactivateBody(c.id);
            static_cast<JPH::SoftBodyMotionProperties*>(soft.GetMotionProperties())->GetVertices() = std::move(kept[k].vertices);
            d.bodies->SetPosition(c.id, kept[k].position, JPH::EActivation::DontActivate);
            c.touching = 0;
            d.wake(c);
        }
        if (!c.awake) continue;
        for (const ClothData::Lies& l : c.lies) {
            if (ClothBodySlot* b = d.clothBodies.get(l.handle)) b->data->prepare();
        }
        beforeClothStep(c, soft, d.system.GetBodyLockInterfaceNoLock(), dt);
        fineClothStep(c, soft, d.system, dt); // one after the other: they push the same bodies
        afterClothStep(c, soft);
    }

    for (const BodyHandle h : d.stopping) { // unless it is told to go on
        if (BodySlot* s = d.own(h)) d.bodies->SetLinearAndAngularVelocity(s->id, JPH::Vec3::sZero(), JPH::Vec3::sZero());
    }
    d.stopping.clear();

    // What moved: active before the step or after it, or put somewhere else.
    ++d.stamp;
    d.moved.clear();
    const auto add = [&](BodyHandle h) {
        BodySlot* s = d.get(h);
        if (!s || s->stamp == d.stamp || s->character.valid()) return;
        s->stamp = d.stamp;
        JPH::RVec3 position;
        JPH::Quat rotation;
        d.bodies->GetPositionAndRotation(s->id, position, rotation);
        s->now = {fromJolt(position), fromJolt(rotation)};
        d.moved.push_back(h);
    };
    for (const BodyHandle h : d.wasActive) add(h);
    d.wasActive.clear();
    JPH::BodyIDVector active;
    d.system.GetActiveBodies(JPH::EBodyType::RigidBody, active);
    for (const JPH::BodyID id : active) {
        const BodyHandle h = d.slots.handle(static_cast<u32>(d.bodies->GetUserData(id)));
        d.wasActive.push_back(h);
        add(h);
    }
    for (const BodyHandle h : d.placed) add(h);
    d.placed.clear();

    for (auto& v : d.vehicles.slots) {
        if (v.used) d.readVehicle(*v.value.data, dt, dt / static_cast<f32>(substeps));
    }

    d.collectContacts();
    const std::vector<JointHandle> strained = d.breakable;
    for (const JointHandle h : strained) {
        const JointSlot* j = d.joints.get(h);
        if (j && strain(*j, dt / static_cast<f32>(substeps)) > j->desc.breakForce) d.removeJoint(h);
    }
    d.stepMs = std::chrono::duration<f32, std::milli>(std::chrono::steady_clock::now() - start).count();
}

std::span<const Contact> Physics::contacts() const { return impl_->contacts; }
std::span<const Blow> Physics::blows() const { return impl_->blows; }
void Physics::watchBlows(BodyHandle body, bool watch) {
    BodySlot* s = impl_->own(body);
    if (!s || s->watched == watch) return;
    s->watched = watch;
    impl_->watched += watch ? 1u : ~0u;
}
std::span<const BodyHandle> Physics::moved() const { return impl_->moved; }

bool Physics::touching(BodyHandle a, BodyHandle b) const {
    const BodySlot *x = impl_->get(a), *y = impl_->get(b);
    return x && y && impl_->pairs.contains(pairKey(x->id, y->id));
}

std::vector<BodyHandle> Physics::touching(BodyHandle body) const {
    std::vector<BodyHandle> out;
    if (!valid(body)) return out;
    for (const auto& [key, p] : impl_->pairs) {
        if (p.contact.a == body && valid(p.contact.b)) out.push_back(p.contact.b);
        if (p.contact.b == body && valid(p.contact.a)) out.push_back(p.contact.a);
    }
    std::ranges::sort(out, {}, &BodyHandle::index);
    return out;
}

void Physics::setLayersCollide(u8 a, u8 b, bool collide) {
    if (a >= kPhysicsLayers || b >= kPhysicsLayers) return;
    auto& masks = impl_->layerPairs.masks;
    masks[a] = collide ? masks[a] | 1u << b : masks[a] & ~(1u << b);
    masks[b] = collide ? masks[b] | 1u << a : masks[b] & ~(1u << a);
}

void Physics::setGravity(const glm::vec3& gravity) {
    if (!finite(gravity) || gravity == this->gravity()) return;
    impl_->system.SetGravity(toJolt(gravity));
    for (const auto& s : impl_->slots.slots) {
        if (s.used && s.value.type == BodyType::Dynamic) impl_->bodies->ActivateBody(s.value.id);
    }
    for (const auto& s : impl_->cloths.slots) {
        if (s.used) impl_->wake(*s.value.data);
    }
}

glm::vec3 Physics::gravity() const { return fromJolt(impl_->system.GetGravity()); }

// -- Queries --------------------------------------------------------------------------------------

namespace {

template <class Shared>
RayHit describeHit(const Shared& d, JPH::BodyID id, const JPH::SubShapeID& part, JPH::Vec3Arg at, f32 distance) {
    RayHit out;
    out.position = fromJolt(at);
    out.distance = distance;
    const JPH::BodyLockRead lock(d.system.GetBodyLockInterface(), id);
    if (!lock.Succeeded()) return out;
    const JPH::Body& body = lock.GetBody();
    if (body.IsSoftBody()) {
        out.normal = fromJolt(body.GetWorldSpaceSurfaceNormal(part, at));
        out.cloth = d.cloths.handle(static_cast<u32>(body.GetUserData()));
        const ClothData& c = *d.cloth(out.cloth);
        f32 nearest = std::numeric_limits<f32>::max();
        for (u32 k = 0; k < c.particleOf.size(); ++k) {
            const f32 away = glm::distance(c.now[c.particleOf[k]], out.position);
            if (away < nearest) out.vertex = k;
            nearest = std::min(nearest, away);
        }
        return out;
    }
    out.body = d.handle(body);
    out.normal = fromJolt(body.GetWorldSpaceSurfaceNormal(part, at));
    out.surface = d.surfaceOf(body.GetShape()->GetMaterial(part), out.body);
    return out;
}

} // namespace

std::optional<RayHit> Physics::raycast(const glm::vec3& origin, const glm::vec3& direction, f32 maxDistance, const QueryFilter& filter) const {
    const Impl& d = *impl_;
    const f32 length = glm::length(direction);
    if (!finite(origin) || !finite(direction) || !(length > 1e-9f) || !(maxDistance > 0.f)) return std::nullopt;
    const glm::vec3 way = direction * (std::min(maxDistance, 1e5f) / length);
    SolidFilter solid(d.slots, filter);
    solid.cloth = filter.cloth;
    const JPH::RRayCast ray(toJolt(origin), toJolt(way));
    JPH::RayCastSettings settings;
    settings.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces; // walls stop sight from both sides
    JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> closest;
    d.system.GetNarrowPhaseQuery().CastRay(ray, settings, closest, {}, MaskFilter(filter.layers), solid);
    if (!closest.HadHit()) return std::nullopt;
    RayHit hit = describeHit(d, closest.mHit.mBodyID, closest.mHit.mSubShapeID2, ray.GetPointOnRay(closest.mHit.mFraction),
                             closest.mHit.mFraction * std::min(maxDistance, 1e5f));
    if (glm::dot(hit.normal, way) > 0.f) hit.normal = -hit.normal;
    return hit;
}

std::optional<RayHit> Physics::sweep(const PhysicsShape& shape, const BodyPose& pose, const glm::vec3& direction, f32 maxDistance,
                                     const QueryFilter& filter) const {
    const Impl& d = *impl_;
    const f32 length = glm::length(direction);
    if (!finite(pose.position) || !finite(pose.rotation) || !finite(direction) || !(length > 1e-9f) || !(maxDistance > 0.f)) return std::nullopt;
    const auto s = d.shape(std::span(&shape, 1), glm::vec3(1.f));
    if (!s || (*s)->MustBeStatic()) return std::nullopt;
    const f32 reach = std::min(maxDistance, 1e5f);
    const SolidFilter solid(d.slots, filter);
    const JPH::RShapeCast cast = JPH::RShapeCast::sFromWorldTransform(*s, JPH::Vec3::sOne(),
        JPH::RMat44::sRotationTranslation(toJolt(pose.rotation), toJolt(pose.position)), toJolt(direction * (reach / length)));
    JPH::ShapeCastSettings settings;
    settings.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
    settings.mReturnDeepestPoint = true;
    JPH::ClosestHitCollisionCollector<JPH::CastShapeCollector> closest;
    d.system.GetNarrowPhaseQuery().CastShape(cast, settings, JPH::RVec3::sZero(), closest, {}, MaskFilter(filter.layers), solid);
    if (!closest.HadHit()) return std::nullopt;
    RayHit hit = describeHit(d, closest.mHit.mBodyID2, closest.mHit.mSubShapeID2, closest.mHit.mContactPointOn2, closest.mHit.mFraction * reach);
    const JPH::Vec3 axis = closest.mHit.mPenetrationAxis;
    if (axis.LengthSq() > 1e-12f) hit.normal = -fromJolt(axis.Normalized());
    return hit;
}

namespace {

template <class World>
std::vector<BodyHandle> overlapping(const World& d, const JPH::Shape& shape, const BodyPose& pose, const QueryFilter& filter) {
    std::vector<BodyHandle> out;
    if (shape.MustBeStatic()) return out;
    struct Collector final : JPH::CollideShapeCollector {
        JPH::Array<JPH::BodyID> ids;
        void AddHit(const JPH::CollideShapeResult& r) override {
            if (ids.empty() || ids.back() != r.mBodyID2) ids.push_back(r.mBodyID2);
        }
    } all;
    const SolidFilter solid(d.slots, filter);
    JPH::CollideShapeSettings settings;
    settings.mBackFaceMode = JPH::EBackFaceMode::CollideWithBackFaces;
    const JPH::RMat44 place = JPH::RMat44::sRotationTranslation(toJolt(pose.rotation), toJolt(pose.position)).PreTranslated(shape.GetCenterOfMass());
    d.system.GetNarrowPhaseQuery().CollideShape(&shape, JPH::Vec3::sOne(), place, settings, toJolt(pose.position), all, {}, MaskFilter(filter.layers), solid);
    for (const JPH::BodyID id : all.ids) {
        if (const BodyHandle h = d.handle(id); h.valid()) out.push_back(h);
    }
    std::ranges::sort(out, {}, &BodyHandle::index);
    const auto twice = std::ranges::unique(out);
    out.erase(twice.begin(), twice.end());
    return out;
}

} // namespace

std::vector<BodyHandle> Physics::overlap(const PhysicsShape& shape, const BodyPose& pose, const QueryFilter& filter) const {
    if (!finite(pose.position) || !finite(pose.rotation)) return {};
    const auto s = impl_->shape(std::span(&shape, 1), glm::vec3(1.f));
    return s ? overlapping(*impl_, **s, pose, filter) : std::vector<BodyHandle>{};
}

std::vector<BodyHandle> Physics::overlap(BodyHandle body, const QueryFilter& filter) const {
    const BodySlot* s = impl_->get(body);
    if (!s) return {};
    std::vector<BodyHandle> out = overlapping(*impl_, *impl_->bodies->GetShape(s->id), pose(body), filter);
    std::erase(out, body);
    return out;
}

std::vector<BodyHandle> Physics::bodiesIn(const Aabb& box, const QueryFilter& filter) const {
    const Impl& d = *impl_;
    std::vector<BodyHandle> out;
    if (!finite(box.min) || !finite(box.max)) return out;
    const SolidFilter solid(d.slots, filter);
    JPH::AllHitCollisionCollector<JPH::CollideShapeBodyCollector> all;
    d.system.GetBroadPhaseQuery().CollideAABox(JPH::AABox(toJolt(glm::min(box.min, box.max)), toJolt(glm::max(box.min, box.max))), all, {},
                                               MaskFilter(filter.layers));
    for (const JPH::BodyID id : all.mHits) {
        const BodyHandle h = d.handle(id);
        const BodySlot* s = d.slots.get(h);
        if (s && solid.ShouldCollide(id) && (filter.sensors || !s->sensor)) out.push_back(h);
    }
    std::ranges::sort(out, {}, &BodyHandle::index);
    return out;
}

void Physics::debugLines(std::vector<PhysicsLine>& out, const glm::vec3& center, f32 radius, usize maxLines) const {
    const Impl& d = *impl_;
    const Aabb box{center - radius, center + radius};
    const usize end = out.size() + maxLines;
    for (const BodyHandle h : bodiesIn(box, {.sensors = true})) {
        const BodySlot& s = *d.slots.get(h);
        glm::vec3 color(0.55f);
        if (s.character.valid()) color = {1.f, 1.f, 1.f};
        else if (s.sensor) color = {0.2f, 0.9f, 0.3f};
        else if (s.type != BodyType::Static) color = d.bodies->IsActive(s.id) ? glm::vec3(1.f, 0.55f, 0.1f) : glm::vec3(0.3f, 0.5f, 1.f);
        const JPH::AABox region(toJolt(box.min), toJolt(box.max));
        JPH::AllHitCollisionCollector<JPH::TransformedShapeCollector> parts;
        d.bodies->GetTransformedShape(s.id).CollectTransformedShapes(region, parts);
        for (const JPH::TransformedShape& part : parts.mHits) {
            JPH::Shape::GetTrianglesContext context;
            part.GetTrianglesStart(context, region, JPH::RVec3::sZero());
            std::array<JPH::Float3, 3 * 64> v;
            while (const int n = part.GetTrianglesNext(context, 64, v.data())) {
                for (int k = 0; k < 3 * n; ++k) {
                    if (out.size() >= end) return;
                    const JPH::Float3 &p = v[static_cast<usize>(k)], &q = v[static_cast<usize>(k % 3 == 2 ? k - 2 : k + 1)];
                    out.push_back({{p.x, p.y, p.z}, {q.x, q.y, q.z}, color});
                }
            }
        }
    }
    for (const auto& s : d.cloths.slots) {
        if (!s.used) continue;
        const ClothData& c = *s.value.data;
        const glm::vec3 color = d.awake(c) ? glm::vec3(1.f, 0.4f, 0.8f) : glm::vec3(0.6f, 0.4f, 1.f);
        for (const auto& [a, b] : c.edges) {
            if (out.size() >= end) return;
            if (glm::distance(c.now[a], center) < radius) out.push_back({c.now[a], c.now[b], color});
        }
    }
}

PhysicsStats Physics::stats() const {
    const Impl& d = *impl_;
    PhysicsStats s;
    s.cloths = d.cloths.count;
    for (const auto& c : d.cloths.slots) {
        if (c.used && d.awake(*c.value.data)) s.clothVertices += static_cast<u32>(c.value.data->now.size());
    }
    s.bodies = d.slots.count - d.characters.count;
    s.active = static_cast<u32>(std::ranges::count_if(d.wasActive, [&](BodyHandle h) { const BodySlot* b = d.slots.get(h); return b && !b->character.valid(); }));
    s.joints = d.joints.count;
    s.characters = d.characters.count;
    s.vehicles = d.vehicles.count;
    s.touching = static_cast<u32>(d.pairs.size());
    s.stepMs = d.stepMs;
    return s;
}

} // namespace iroha
