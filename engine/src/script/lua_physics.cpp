// iroha.physics, and what entities do with it: bodies, characters, joints, touching.

#include "lua_support.hpp"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace iroha::script {

namespace {

constexpr std::string_view kBodyNames[] = {"static", "kinematic", "dynamic"};
constexpr std::string_view kShapeNames[] = {"box", "ball", "capsule", "cylinder", "geometry"};
constexpr std::string_view kJointNames[] = {"fixed", "point", "hinge", "slider", "distance", "cone"};

Entity self(Call& c) { return entity(c, 1, "the entity"); }

/// size, radius, height and offset for one of the shapes.
PhysicsShape readShape(Options& o, PhysicsShapeType type) {
    glm::vec3 size{1.f}, offset{0.f};
    f32 radius = 0.5f, height = 2.f;
    const bool sized = o.get("size", size), round = o.get("radius", radius), tall = o.get("height", height);
    o.get("offset", offset);
    if (type == PhysicsShapeType::Box) {
        if (round || tall) fail("a box has a size, not a radius or height");
        if (!(size.x > 0.f && size.y > 0.f && size.z > 0.f)) fail("size must be above 0");
        return PhysicsShape::box(0.5f * size, offset);
    }
    if (sized) fail("size is for a box; this shape has a radius{}", type == PhysicsShapeType::Ball ? "" : " and height");
    if (!(radius > 0.f)) fail("radius must be above 0");
    if (type == PhysicsShapeType::Ball) {
        if (tall) fail("a ball has no height");
        return PhysicsShape::ball(radius, offset);
    }
    if (type == PhysicsShapeType::Capsule) {
        if (!(height > 2.f * radius)) fail("a capsule's height includes its round ends: it must be more than twice the radius");
        return PhysicsShape::capsule(radius, 0.5f * height - radius, offset);
    }
    if (!(height > 0.f)) fail("height must be above 0");
    return PhysicsShape::cylinder(radius, 0.5f * height, offset);
}

// -- Bodies -------------------------------------------------------------------------------------

int setBody(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    if (missing(c, 2)) {
        s.removeRigidBody(e);
        return 0;
    }
    BodyDesc d;
    Options o(c, 2, false);
    o.choice("type", kBodyNames, d.type);
    PhysicsShapeType shape = PhysicsShapeType::Box;
    std::string geometry;
    const bool shaped = o.choice("shape", kShapeNames, shape), of = o.get("geometry", geometry);
    if (of) {
        if (shaped && shape != PhysicsShapeType::Geometry) fail("geometry and shape '{}' do not go together", kShapeNames[static_cast<usize>(shape)]);
        if (!c.vm.desc.geometry) fail("this application gives scripts no geometry");
        const CollisionGeometryHandle g = c.vm.desc.geometry(geometry);
        if (!g.valid()) fail("there is no geometry '{}'", geometry);
        d.shapes = {PhysicsShape::of(g)};
    } else if (shaped) {
        if (shape == PhysicsShapeType::Geometry) fail("name the geometry: geometry = 'cliff'");
        d.shapes = {readShape(o, shape)};
    }
    o.get("mass", d.mass);
    o.get("density", d.density);
    o.get("massOffset", d.massOffset);
    o.get("friction", d.friction);
    o.get("bounce", d.bounce);
    o.get("linearDamping", d.linearDamping);
    o.get("angularDamping", d.angularDamping);
    o.get("gravity", d.gravityFactor);
    o.get("velocity", d.velocity);
    o.get("angularVelocity", d.angularVelocity);
    o.get("layer", d.layer);
    o.get("sensor", d.sensor);
    o.get("continuous", d.continuous);
    o.get("canSleep", d.canSleep);
    o.get("lockRotation", d.lockRotation);
    o.choice("surface", kSurfaceNames, d.surface);
    o.done();
    if (d.layer >= kPhysicsLayers) fail("layer must be 0 to {}", kPhysicsLayers - 1);
    s.setRigidBody(e, d);
    return 0;
}

/// The physics of an entity that has any.
struct Moving {
    Physics* physics = nullptr;
    BodyHandle body;               ///< not valid: the next step makes it
    CharacterController* character = nullptr;
    RigidBody* rigid = nullptr;
};
Moving moving(Call& c, Entity e) {
    Scene& s = c.vm.scene();
    Moving m;
    m.physics = &c.vm.physics();
    m.character = s.registry().try_get<CharacterController>(e);
    m.rigid = s.registry().try_get<RigidBody>(e);
    if (!m.character && !m.rigid) fail("'{}' has no body (see entity:setBody)", s.name(e));
    m.body = s.body(e);
    if (!m.physics->valid(m.body)) m.body = {};
    return m;
}

int getVelocity(Call& c) {
    const Entity e = self(c);
    if (c.vm.scene().ragdollState(e).whole) { // of its hips
        pushVector(c.vm, c.L, c.vm.physics().velocity(c.vm.scene().ragdollBody(e)));
        return 1;
    }
    const Moving m = moving(c, e);
    glm::vec3 v{0.f};
    if (!m.rigid) v = m.body.valid() ? m.physics->state(m.character->character).velocity : glm::vec3(0.f);
    else v = m.body.valid() ? m.physics->velocity(m.body) : m.rigid->desc.velocity;
    pushVector(c.vm, c.L, v);
    return 1;
}
int setVelocity(Call& c) {
    const Entity e = self(c);
    const Moving m = moving(c, e);
    const glm::vec3 v = vector(c, 2, "velocity");
    if (!m.rigid) {
        if (m.body.valid()) m.physics->setVelocity(m.character->character, v);
    } else if (m.body.valid()) {
        m.physics->setVelocity(m.body, v);
    } else {
        m.rigid->desc.velocity = v;
    }
    return 0;
}
int getSpin(Call& c) {
    const Moving m = moving(c, self(c));
    pushVector(c.vm, c.L, !m.rigid ? glm::vec3(0.f) : m.body.valid() ? m.physics->angularVelocity(m.body) : m.rigid->desc.angularVelocity);
    return 1;
}
int setSpin(Call& c) {
    const Moving m = moving(c, self(c));
    const glm::vec3 v = vector(c, 2, "angularVelocity");
    if (!m.rigid) fail("a character does not turn by itself: set its rotation");
    if (m.body.valid()) m.physics->setAngularVelocity(m.body, v);
    else m.rigid->desc.angularVelocity = v;
    return 0;
}
int getMass(Call& c) {
    const Moving m = moving(c, self(c));
    if (m.rigid && !m.body.valid()) return 0; // not known yet
    lua_pushnumber(c.L, m.rigid ? m.physics->mass(m.body) : m.character->desc.mass);
    return 1;
}

int push(Call& c) {
    const Entity e = self(c);
    const Moving m = moving(c, e);
    PendingPush p{.entity = e, .impulse = vector(c, 2, "the impulse"), .point = {}};
    if (!missing(c, 3)) p.point = vector(c, 3, "the point");
    if (!m.rigid) fail("'{}' is a character: set its velocity", c.vm.scene().name(e));
    if (!m.body.valid()) c.vm.pushes.push_back(p);
    else if (p.point) m.physics->addImpulse(m.body, p.impulse, *p.point);
    else m.physics->addImpulse(m.body, p.impulse);
    return 0;
}
int addForce(Call& c) {
    const Moving m = moving(c, self(c));
    const glm::vec3 force = vector(c, 2, "the force");
    if (!m.rigid) fail("a character walks: set its velocity");
    if (!m.body.valid()) return 0; // it would act for the step that makes the body
    if (missing(c, 3)) m.physics->addForce(m.body, force);
    else m.physics->addForce(m.body, force, vector(c, 3, "the point"));
    return 0;
}
int addTorque(Call& c) {
    const Moving m = moving(c, self(c));
    const glm::vec3 torque = vector(c, 2, "the torque");
    if (!m.rigid) fail("a character does not turn by itself: set its rotation");
    if (m.body.valid()) m.physics->addTorque(m.body, torque);
    return 0;
}

int touching(Call& c) {
    const Entity e = self(c);
    const Moving m = moving(c, e);
    lua_newtable(c.L);
    if (!m.body.valid()) return 1;
    std::vector<Entity> all;
    for (const BodyHandle b : m.physics->touching(m.body)) {
        const Entity other = c.vm.scene().entityOf(b);
        if (other != kNullEntity && std::ranges::find(all, other) == all.end()) all.push_back(other);
    }
    lua_Integer k = 0;
    for (const Entity other : all) {
        pushEntity(c.vm, c.L, other);
        lua_rawseti(c.L, -2, ++k);
    }
    return 1;
}
int touches(Call& c) {
    const Moving a = moving(c, self(c)), b = moving(c, entity(c, 2, "the other entity"));
    lua_pushboolean(c.L, a.body.valid() && b.body.valid() && a.physics->touching(a.body, b.body));
    return 1;
}

// -- Characters -----------------------------------------------------------------------------------

int setCharacter(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    if (c.count() >= 2 && lua_isnil(c.L, 2)) {
        s.removeCharacter(e);
        return 0;
    }
    CharacterDesc d;
    Options o(c, 2);
    o.get("radius", d.radius);
    o.get("height", d.height);
    o.get("maxSlope", d.maxSlope);
    o.get("stepHeight", d.stepHeight);
    o.get("mass", d.mass);
    o.get("strength", d.strength);
    o.get("acceleration", d.acceleration);
    o.get("airAcceleration", d.airAcceleration);
    o.get("layer", d.layer);
    o.done();
    if (d.layer >= kPhysicsLayers) fail("layer must be 0 to {}", kPhysicsLayers - 1);
    s.setCharacter(e, d);
    return 0;
}
CharacterInput& inputOf(Call& c) {
    const Entity e = self(c);
    CharacterInput* in = c.vm.scene().characterInput(e);
    if (!in) fail("'{}' is no character (see entity:setCharacter)", c.vm.scene().name(e));
    return *in;
}
int walk(Call& c) {
    CharacterInput& in = inputOf(c);
    in.velocity = missing(c, 2) ? glm::vec3(0.f) : vector(c, 2, "the velocity");
    return 0;
}
int jump(Call& c) {
    CharacterInput& in = inputOf(c);
    const f32 speed = numberOr(c, 2, 4.5f, "the speed");
    if (speed < 0.f) fail("the speed cannot be below 0");
    in.jump = speed;
    return 0;
}
int swim(Call& c) {
    CharacterInput& in = inputOf(c);
    in.floating = missing(c, 2) || boolean(c, 2, "whether it floats");
    return 0;
}
int setHeight(Call& c) {
    (void)inputOf(c);
    const Moving m = moving(c, self(c));
    const f32 height = number(c, 2, "the height");
    if (!(height > 0.f)) fail("the height must be above 0");
    if (!m.body.valid()) {
        m.character->desc.height = height;
        lua_pushboolean(c.L, 1);
    } else {
        lua_pushboolean(c.L, m.physics->setHeight(m.character->character, height));
    }
    return 1;
}
int character(Call& c) {
    const Entity e = self(c);
    const CharacterController* cc = c.vm.scene().registry().try_get<CharacterController>(e);
    if (!cc) return 0;
    const Physics& p = c.vm.physics();
    const CharacterState s = p.valid(cc->character) ? p.state(cc->character) : CharacterState{.height = cc->desc.height};
    lua_newtable(c.L);
    setField(c.vm, c.L, "velocity", s.velocity);
    setField(c.L, "height", static_cast<f64>(s.height));
    setField(c.L, "onGround", s.onGround);
    setField(c.L, "sliding", s.sliding);
    setField(c.vm, c.L, "groundNormal", s.groundNormal);
    setField(c.vm, c.L, "ground", c.vm.scene().entityOf(s.ground));
    setField(c.L, "surface", kSurfaceNames[static_cast<usize>(s.surface)]);
    return 1;
}

// -- Vehicles -------------------------------------------------------------------------------------

/// The table on top of the stack: one wheel.
Entity readWheel(Call& c, Entity vehicle, WheelDesc& w) {
    Options o(c, lua_gettop(c.L), false);
    Entity shown = kNullEntity;
    if (o.get("entity", shown)) {
        const WheelDesc seen = c.vm.scene().measureWheel(vehicle, shown);
        w.position = seen.position;
        w.radius = seen.radius;
        w.width = seen.width;
    }
    const bool placed = o.get("position", w.position);
    if (!placed && shown == kNullEntity) fail("a wheel needs a position or an entity");
    o.get("radius", w.radius);
    o.get("width", w.width);
    o.get("drive", w.drive);
    o.get("steer", w.steer);
    o.get("brake", w.brake);
    o.get("handBrake", w.handBrake);
    o.get("grip", w.grip);
    o.get("springFrequency", w.springFrequency);
    o.get("springDamping", w.springDamping);
    o.get("travelUp", w.travelUp);
    o.get("travelDown", w.travelDown);
    o.get("suspension", w.suspension);
    o.get("mass", w.mass);
    o.done();
    return shown;
}
int setVehicle(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    if (missing(c, 2)) {
        s.removeVehicle(e);
        return 0;
    }
    VehicleDesc d;
    std::vector<Entity> shown;
    Options o(c, 2, false);
    if (!o.field("wheels") || !lua_istable(c.L, -1)) fail("wheels must be a list of tables");
    for (lua_Integer k = 1; lua_rawgeti(c.L, -1, k) != LUA_TNIL; ++k) {
        if (k > 64) fail("at most 64 wheels");
        shown.push_back(readWheel(c, e, d.wheels.emplace_back()));
        lua_pop(c.L, 1);
    }
    lua_pop(c.L, 2);
    if (d.wheels.empty()) fail("a vehicle needs wheels");
    if (o.field("gears")) {
        if (!lua_istable(c.L, -1)) fail("gears must be a list of numbers");
        d.gears.clear();
        for (lua_Integer k = 1; lua_rawgeti(c.L, -1, k) != LUA_TNIL; ++k) {
            const f32 gear = number(c, -1, "a gear");
            if (!(gear > 0.f) || k > 32) fail("gears must be numbers above 0, at most 32");
            d.gears.push_back(gear);
            lua_pop(c.L, 1);
        }
        lua_pop(c.L, 2);
        if (d.gears.empty()) fail("a vehicle needs a gear");
    }
    if (std::string forward; o.get("forward", forward)) {
        if (forward == "+z") d.forward = {0.f, 0.f, 1.f};
        else if (forward == "+x") d.forward = {1.f, 0.f, 0.f};
        else if (forward == "-x") d.forward = {-1.f, 0.f, 0.f};
        else if (forward != "-z") fail("forward must be '-z', '+z', '-x' or '+x', not '{}'", forward);
    }
    o.get("torque", d.torque);
    o.get("idleRpm", d.idleRpm);
    o.get("maxRpm", d.maxRpm);
    o.get("reverseGear", d.reverseGear);
    o.get("finalDrive", d.finalDrive);
    o.get("shiftUpRpm", d.shiftUpRpm);
    o.get("shiftDownRpm", d.shiftDownRpm);
    o.get("shiftTime", d.shiftTime);
    o.get("brake", d.brake);
    o.get("handBrake", d.handBrake);
    o.get("antiRoll", d.antiRoll);
    o.get("drag", d.drag);
    o.get("downforce", d.downforce);
    o.get("steerTime", d.steerTime);
    o.get("steerAssist", d.steerAssist);
    o.get("antiLock", d.antiLock);
    o.get("antiSpin", d.antiSpin);
    o.get("antiSkid", d.antiSkid);
    o.get("hold", d.hold);
    o.get("leans", d.leans);
    o.get("maxLean", d.maxLean);
    if (bool soft = false; o.get("softGround", soft) && soft) d.surfaceSink = VehicleDesc::softGround();
    o.done();
    const RigidBody* rb = s.registry().try_get<RigidBody>(e);
    if (!rb || rb->desc.type != BodyType::Dynamic) fail("'{}' needs a dynamic body first (see entity:setBody)", s.name(e));
    s.setVehicle(e, d, std::move(shown));
    return 0;
}
VehicleInput& pedalsOf(Call& c) {
    const Entity e = self(c);
    VehicleInput* in = c.vm.scene().vehicleInput(e);
    if (!in) fail("'{}' is no vehicle (see entity:setVehicle)", c.vm.scene().name(e));
    return *in;
}
int drive(Call& c) {
    VehicleInput& in = pedalsOf(c);
    in.throttle = std::clamp(numberOr(c, 2, 0.f, "the throttle"), -1.f, 1.f);
    in.steer = std::clamp(numberOr(c, 3, 0.f, "the steering"), -1.f, 1.f);
    in.brake = std::clamp(numberOr(c, 4, 0.f, "the brake"), 0.f, 1.f);
    in.handBrake = std::clamp(numberOr(c, 5, 0.f, "the hand brake"), 0.f, 1.f);
    return 0;
}
constexpr std::string_view kLampKinds[] = {"head", "tail", "reverse", "left", "right"};
constexpr std::string_view kIndicators[] = {"off", "left", "right", "hazard"};
int setLamps(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    if (missing(c, 2)) {
        s.removeVehicleLights(e);
        return 0;
    }
    if (!lua_istable(c.L, 2)) fail("the lamps must be a list of tables");
    std::vector<VehicleLamp> lamps;
    for (lua_Integer k = 1; lua_rawgeti(c.L, 2, k) != LUA_TNIL; ++k) {
        if (k > 64) fail("at most 64 lamps");
        VehicleLamp l;
        Options o(c, lua_gettop(c.L), false);
        if (!o.choice("kind", kLampKinds, l.kind)) fail("a lamp needs a kind");
        o.get("entity", l.entity);
        o.get("position", l.position);
        o.get("color", l.color);
        o.get("glow", l.glow);
        o.get("intensity", l.intensity);
        o.get("castShadows", l.castShadows);
        o.done();
        lamps.push_back(l);
        lua_pop(c.L, 1);
    }
    lua_pop(c.L, 1);
    s.setVehicleLights(e, std::move(lamps));
    return 0;
}
int switchLamps(Call& c) {
    const Entity e = self(c);
    VehicleLights* l = c.vm.scene().vehicleLights(e);
    if (!l) fail("'{}' has no lamps (see entity:setLamps)", c.vm.scene().name(e));
    if (missing(c, 2)) {
        lua_newtable(c.L);
        setField(c.L, "on", l->on);
        setField(c.L, "highBeam", l->highBeam);
        setField(c.L, "indicator", kIndicators[static_cast<usize>(l->indicator)]);
        return 1;
    }
    Options o(c, 2, false);
    o.get("on", l->on);
    o.get("highBeam", l->highBeam);
    o.choice("indicator", kIndicators, l->indicator);
    o.done();
    return 0;
}
int shift(Call& c) {
    VehicleInput& in = pedalsOf(c);
    if (missing(c, 2)) {
        in.gear.reset();
        return 0;
    }
    const f32 gear = number(c, 2, "the gear");
    if (gear != std::round(gear) || std::abs(gear) > 32.f) fail("the gear must be -1 (reverse), 0, 1, 2 ...");
    in.gear = static_cast<i32>(gear);
    return 0;
}
int vehicle(Call& c) {
    const Entity e = self(c);
    if (!c.vm.scene().vehicleInput(e)) return 0;
    const Physics& p = c.vm.physics();
    const VehicleHandle v = c.vm.scene().vehicle(e);
    const VehicleState s = p.valid(v) ? p.state(v) : VehicleState{};
    StepSurface surface = StepSurface::Stone;
    f32 most = -1.f;
    for (u32 k = 0; p.valid(v) && k < p.wheelCount(v); ++k) {
        const WheelState w = p.wheel(v, k);
        if (!w.onGround || w.load <= most) continue;
        most = w.load;
        surface = w.surface;
    }
    lua_newtable(c.L);
    setField(c.L, "speed", static_cast<f64>(s.speed));
    setField(c.L, "rpm", static_cast<f64>(s.rpm));
    setField(c.L, "gear", static_cast<f64>(s.gear));
    setField(c.L, "shifting", s.shifting);
    setField(c.L, "throttle", static_cast<f64>(s.throttle));
    setField(c.L, "brake", static_cast<f64>(s.brake));
    setField(c.L, "steer", static_cast<f64>(s.steer));
    setField(c.L, "wheelsOnGround", static_cast<f64>(s.wheelsOnGround));
    setField(c.L, "slide", static_cast<f64>(s.slide));
    setField(c.L, "surface", kSurfaceNames[static_cast<usize>(surface)]);
    return 1;
}

// -- Damage ---------------------------------------------------------------------------------------

constexpr std::string_view kPartKinds[] = {"panel", "glass"};
constexpr std::string_view kDamageKinds[] = {"blow", "scrape", "partLoose", "partLost", "glassBroke", "lampBroke", "wheelBent", "tireBurst", "wheelLost", "engineDied"};
int setDamage(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    if (c.count() >= 2 && lua_isnil(c.L, 2)) {
        s.removeDamage(e);
        return 0;
    }
    DamageDesc d;
    if (c.count() < 2) lua_newtable(c.L);
    Options o(c, 2, false);
    if (o.field("parts")) {
        if (!lua_istable(c.L, -1)) fail("parts must be a list of tables");
        for (lua_Integer k = 1; lua_rawgeti(c.L, -1, k) != LUA_TNIL; ++k) {
            if (k > 256) fail("at most 256 parts");
            DamagePart p;
            Options part(c, lua_gettop(c.L), false);
            if (!part.get("entity", p.entity)) fail("a part needs an entity");
            Entity up = p.entity;
            while (up != e && up != kNullEntity) up = s.parent(up);
            if (up != e || p.entity == e) fail("'{}' is not below '{}'", s.name(p.entity), s.name(e));
            part.choice("kind", kPartKinds, p.kind);
            part.get("toughness", p.toughness);
            part.get("mass", p.mass);
            part.get("hinge", p.hinge);
            part.get("axis", p.axis);
            part.get("opens", p.opens);
            part.done();
            d.parts.push_back(p);
            lua_pop(c.L, 1);
        }
        lua_pop(c.L, 2);
    }
    o.get("toughness", d.toughness);
    o.get("yield", d.yield);
    o.get("maxDent", d.maxDent);
    o.get("wheels", d.wheels);
    o.get("engine", d.engine);
    o.get("engineRadius", d.engineRadius);
    o.get("lostLife", d.lostLife);
    o.done();
    const RigidBody* rb = s.registry().try_get<RigidBody>(e);
    if (!rb || rb->desc.type != BodyType::Dynamic) fail("'{}' needs a dynamic body first (see entity:setBody)", s.name(e));
    s.setDamage(e, std::move(d));
    return 0;
}
const Damage& damageOf(Call& c, Entity e) {
    const Damage* d = c.vm.scene().damage(e);
    if (!d) fail("'{}' takes no damage (see entity:setDamage)", c.vm.scene().name(e));
    return *d;
}
int damage(Call& c) {
    const Entity e = self(c);
    const Damage* d = c.vm.scene().damage(e);
    if (!d) return 0;
    lua_newtable(c.L);
    setField(c.L, "taken", static_cast<f64>(d->taken));
    setField(c.L, "engine", static_cast<f64>(d->condition.engine));
    u32 lost = 0;
    for (const Damage::Part& p : d->parts) lost += p.lost ? 1 : 0;
    setField(c.L, "partsLost", static_cast<f64>(lost));
    lua_newtable(c.L);
    for (usize k = 0; k < d->condition.wheels.size(); ++k) {
        const WheelCondition& w = d->condition.wheels[k];
        lua_newtable(c.L);
        setField(c.L, "flat", w.air < 0.5f);
        setField(c.L, "bent", static_cast<f64>(w.bent));
        setField(c.L, "lost", w.lost);
        lua_rawseti(c.L, -2, static_cast<lua_Integer>(k) + 1);
    }
    lua_setfield(c.L, -2, "wheels");
    return 1;
}
int repair(Call& c) {
    const Entity e = self(c);
    (void)damageOf(c, e);
    c.vm.scene().repair(e);
    return 0;
}
int dent(Call& c) {
    const Entity e = self(c);
    (void)damageOf(c, e);
    const glm::vec3 at = vector(c, 2, "the point"), into = vector(c, 3, "the direction");
    const f32 depth = number(c, 4, "the depth"), radius = numberOr(c, 5, 0.3f, "the radius");
    c.vm.scene().hitDamage(e, at, into, depth, radius);
    return 0;
}

// -- Ragdolls -------------------------------------------------------------------------------------

Ragdoll& ragdollOf(Call& c) {
    const Entity e = self(c);
    Ragdoll* r = c.vm.scene().registry().try_get<Ragdoll>(e);
    if (!r) fail("'{}' has no ragdoll (see entity:setRagdoll)", c.vm.scene().name(e));
    return *r;
}
int setRagdoll(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    if (c.count() >= 2 && lua_isnil(c.L, 2)) {
        s.removeRagdoll(e);
        lua_pushboolean(c.L, 1);
        return 1;
    }
    RagdollDesc d;
    Options o(c, 2);
    o.get("mass", d.mass);
    o.get("stiffness", d.stiffness);
    o.get("friction", d.friction);
    o.get("bounce", d.bounce);
    o.get("layer", d.layer);
    o.get("solid", d.solid);
    o.get("forward", d.forward);
    o.done();
    if (d.layer >= kPhysicsLayers) fail("layer must be 0 to {}", kPhysicsLayers - 1);
    if (d.mass < 0.f || d.stiffness < 0.f) fail("mass and stiffness cannot be below 0");
    lua_pushboolean(c.L, s.setRagdoll(e, std::move(d)));
    return 1;
}
int goLimp(Call& c) {
    (void)ragdollOf(c);
    RagdollFall how;
    std::string bone;
    Options o(c, 2);
    o.get("bone", bone);
    o.get("muscles", how.muscles);
    o.get("velocity", how.velocity);
    o.get("off", how.off);
    o.done();
    if (how.muscles < 0.f) fail("muscles cannot be below 0");
    how.bone = bone;
    lua_pushboolean(c.L, c.vm.scene().goLimp(self(c), how));
    return 1;
}
int recover(Call& c) {
    (void)ragdollOf(c);
    const f32 seconds = numberOr(c, 2, 0.5f, "the seconds");
    lua_pushboolean(c.L, c.vm.scene().recover(self(c), seconds));
    return 1;
}
int setMuscles(Call& c) {
    Ragdoll& r = ragdollOf(c);
    const f32 muscles = number(c, 2, "the muscles");
    if (muscles < 0.f) fail("muscles cannot be below 0");
    r.muscles = muscles;
    return 0;
}
/// entity:hit(impulse, point) or entity:hit(impulse, "head").
int hit(Call& c) {
    (void)ragdollOf(c);
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    const glm::vec3 impulse = vector(c, 2, "the impulse");
    Physics& p = c.vm.physics();
    BodyHandle body;
    if (c.count() >= 3 && lua_type(c.L, 3) == LUA_TSTRING) {
        body = s.ragdollBody(e, lua_tostring(c.L, 3));
        if (p.valid(body)) p.addImpulse(body, impulse);
    } else if (!missing(c, 3)) {
        const glm::vec3 at = vector(c, 3, "the point");
        f32 least = std::numeric_limits<f32>::max();
        for (const BodyHandle b : s.ragdollBodies(e)) {
            if (const f32 d = glm::distance(p.centerOfMass(b), at); d < least) {
                least = d;
                body = b;
            }
        }
        if (p.valid(body)) p.addImpulse(body, impulse, at);
    } else {
        body = s.ragdollBody(e);
        if (p.valid(body)) p.addImpulse(body, impulse);
    }
    lua_pushboolean(c.L, p.valid(body) && p.type(body) == BodyType::Dynamic);
    return 1;
}
int ragdoll(Call& c) {
    const Entity e = self(c);
    if (!c.vm.scene().registry().all_of<Ragdoll>(e)) return 0;
    const RagdollState s = c.vm.scene().ragdollState(e);
    lua_newtable(c.L);
    setField(c.L, "limp", s.limp);
    setField(c.L, "whole", s.whole);
    setField(c.L, "recovering", s.recovering);
    setField(c.L, "still", static_cast<f64>(s.still));
    setField(c.vm, c.L, "position", s.position);
    setField(c.L, "upright", s.upright);
    setField(c.L, "faceUp", s.faceUp);
    setField(c.vm, c.L, "facing", s.facing);
    return 1;
}

// -- Queries --------------------------------------------------------------------------------------

QueryFilter readFilter(Call& c, int index) {
    QueryFilter f;
    Options o(c, index);
    o.get("sensors", f.sensors);
    o.get("cloth", f.cloth);
    Entity ignore = kNullEntity;
    if (o.get("ignore", ignore)) {
        f.ignore = c.vm.scene().body(ignore);
        f.ignoreAlso = c.vm.scene().ragdollBodies(ignore);
    }
    if (o.field("layers")) {
        if (!lua_istable(c.L, -1)) fail("layers must be a list of numbers, like {{0, 2}}");
        f.layers = 0;
        for (lua_Integer k = 1; lua_rawgeti(c.L, -1, k) != LUA_TNIL; ++k) {
            const lua_Integer layer = lua_isinteger(c.L, -1) ? lua_tointeger(c.L, -1) : -1;
            if (layer < 0 || layer >= static_cast<lua_Integer>(kPhysicsLayers)) fail("layers must be numbers from 0 to {}", kPhysicsLayers - 1);
            f.layers |= 1u << static_cast<u32>(layer);
            lua_pop(c.L, 1);
        }
        lua_pop(c.L, 2);
    }
    o.done();
    return f;
}
int giveHit(Call& c, const std::optional<RayHit>& hit) {
    if (!hit) return 0;
    lua_newtable(c.L);
    setField(c.vm, c.L, "entity", hit->cloth.valid() ? c.vm.scene().entityOf(hit->cloth) : c.vm.scene().entityOf(hit->body));
    if (const Entity bone = c.vm.scene().boneOf(hit->body); bone != kNullEntity) setField(c.L, "bone", std::string_view(c.vm.scene().name(bone)));
    setField(c.vm, c.L, "position", hit->position);
    setField(c.vm, c.L, "normal", hit->normal);
    setField(c.L, "distance", static_cast<f64>(hit->distance));
    setField(c.L, "surface", kSurfaceNames[static_cast<usize>(hit->surface)]);
    return 1;
}
struct Way {
    glm::vec3 origin, direction;
    f32 distance;
};
Way readWay(Call& c, int at) {
    Way w{vector(c, 1, "the origin"), vector(c, at, "the direction"), number(c, at + 1, "the distance")};
    if (!(glm::length(w.direction) > 1e-6f)) fail("the direction has no length");
    if (w.distance < 0.f) fail("the distance cannot be below 0");
    return w;
}
int raycast(Call& c) {
    const Way w = readWay(c, 2);
    const QueryFilter f = readFilter(c, 4);
    return giveHit(c, c.vm.physics().raycast(w.origin, w.direction, w.distance, f));
}
int ballcast(Call& c) {
    const f32 radius = number(c, 2, "the radius");
    if (!(radius > 0.f)) fail("the radius must be above 0");
    const Way w = readWay(c, 3);
    const QueryFilter f = readFilter(c, 5);
    return giveHit(c, c.vm.physics().sweep(PhysicsShape::ball(radius), {.position = w.origin}, w.direction, w.distance, f));
}
int giveEntities(Call& c, const std::vector<BodyHandle>& bodies) {
    std::vector<Entity> all;
    for (const BodyHandle b : bodies) {
        const Entity e = c.vm.scene().entityOf(b);
        if (e != kNullEntity && std::ranges::find(all, e) == all.end()) all.push_back(e);
    }
    lua_createtable(c.L, static_cast<int>(all.size()), 0);
    lua_Integer k = 0;
    for (const Entity e : all) {
        pushEntity(c.vm, c.L, e);
        lua_rawseti(c.L, -2, ++k);
    }
    return 1;
}
int inBall(Call& c) {
    const glm::vec3 center = vector(c, 1, "the center");
    const f32 radius = number(c, 2, "the radius");
    if (!(radius > 0.f)) fail("the radius must be above 0");
    const QueryFilter f = readFilter(c, 3);
    return giveEntities(c, c.vm.physics().overlap(PhysicsShape::ball(radius), {.position = center}, f));
}
int inBox(Call& c) {
    const glm::vec3 center = vector(c, 1, "the center"), size = vector(c, 2, "the size");
    if (!(size.x > 0.f && size.y > 0.f && size.z > 0.f)) fail("the size must be above 0");
    const glm::quat turn = missing(c, 3) ? glm::quat(1.f, 0.f, 0.f, 0.f) : quat(c, 3, "the rotation");
    const QueryFilter f = readFilter(c, 4);
    return giveEntities(c, c.vm.physics().overlap(PhysicsShape::box(0.5f * size), {center, turn}, f));
}
int gravity(Call& c) {
    pushVector(c.vm, c.L, c.vm.physics().gravity());
    return 1;
}
int setGravity(Call& c) {
    c.vm.physics().setGravity(vector(c, 1, "gravity"));
    return 0;
}

// -- Joints ----------------------------------------------------------------------------------------

bool hasBody(Scene& s, Entity e) { return s.registry().any_of<RigidBody, CharacterController>(e); }

/// Once both bodies are there. False: not yet.
bool makeJoint(Vm& vm, ScriptJoint& j) {
    Scene& s = vm.scene();
    Physics& p = vm.physics();
    const auto body = [&](Entity e, BodyHandle& out) {
        if (e == kNullEntity) return true;
        out = s.body(e);
        return p.valid(out);
    };
    if (!body(j.a, j.desc.a) || !body(j.b, j.desc.b)) return false;
    const auto made = p.createJoint(j.desc);
    j.made = true;
    if (!made) {
        j.gone = true;
        fail("no joint: {}", made.error().message);
    }
    j.joint = *made;
    if (j.speed) p.setMotorSpeed(j.joint, j.speed->first, j.speed->second);
    if (j.target) p.setMotorTarget(j.joint, j.target->first, j.target->second);
    return true;
}

int joint(Call& c) {
    Scene& s = c.vm.scene();
    (void)c.vm.physics();
    ScriptJoint j;
    Options o(c, 1, false);
    o.choice("type", kJointNames, j.desc.type);
    if (!o.get("a", j.a)) fail("which entity? a = ...");
    o.get("b", j.b);
    j.desc.anchor = s.worldPosition(j.a);
    o.get("anchor", j.desc.anchor);
    o.get("anchorB", j.desc.anchorB);
    if (j.desc.type == JointType::Distance && !j.desc.anchorB && j.b != kNullEntity) j.desc.anchorB = s.worldPosition(j.b);
    o.get("axis", j.desc.axis);
    o.get("min", j.desc.min);
    o.get("max", j.desc.max);
    o.get("coneAngle", j.desc.coneAngle);
    o.get("springFrequency", j.desc.springFrequency);
    o.get("springDamping", j.desc.springDamping);
    o.get("friction", j.desc.friction);
    o.get("breakForce", j.desc.breakForce);
    o.get("collide", j.desc.collide);
    o.done();
    for (const Entity e : {j.a, j.b}) {
        if (e != kNullEntity && !hasBody(s, e)) fail("'{}' has no body (see entity:setBody)", s.name(e));
    }
    (void)makeJoint(c.vm, j);
    const u32 id = c.vm.nextId++;
    c.vm.joints.emplace(id, std::move(j));
    pushJoint(c.vm, c.L, id);
    return 1;
}

/// Null once it is gone.
ScriptJoint* jointAt(Call& c, u32* id = nullptr) {
    if (!isObject(c.L, 1, c.vm.jointMeta)) fail("this must be a joint, not {} (joint:method())", describe(c, 1));
    const u32 at = *static_cast<const u32*>(lua_touserdata(c.L, 1));
    if (id) *id = at;
    const auto it = c.vm.joints.find(at);
    if (it == c.vm.joints.end() || it->second.gone) return nullptr;
    ScriptJoint& j = it->second;
    const Physics* p = c.vm.physicsOrNull();
    return j.made && !(p && p->valid(j.joint)) ? nullptr : &j;
}
int jointValid(Call& c) {
    lua_pushboolean(c.L, jointAt(c) != nullptr);
    return 1;
}
int jointValue(Call& c) {
    const ScriptJoint* j = jointAt(c);
    if (!j) return 0;
    lua_pushnumber(c.L, j->made ? c.vm.physics().jointValue(j->joint) : 0.f);
    return 1;
}
int jointMotor(Call& c) {
    ScriptJoint* j = jointAt(c);
    const f32 speed = number(c, 2, "the speed"), strength = number(c, 3, "the strength");
    if (!j) return 0;
    j->speed = {speed, strength};
    j->target.reset();
    if (j->made) c.vm.physics().setMotorSpeed(j->joint, speed, strength);
    return 0;
}
int jointMoveTo(Call& c) {
    ScriptJoint* j = jointAt(c);
    const f32 value = number(c, 2, "the value"), strength = number(c, 3, "the strength");
    if (!j) return 0;
    j->target = {value, strength};
    j->speed.reset();
    if (j->made) c.vm.physics().setMotorTarget(j->joint, value, strength);
    return 0;
}
int jointRelease(Call& c) {
    ScriptJoint* j = jointAt(c);
    if (!j) return 0;
    j->speed.reset();
    j->target.reset();
    if (j->made) c.vm.physics().motorOff(j->joint);
    return 0;
}
void forgetListeners(Vm& vm, u32 joint) {
    const auto it = vm.listeners.find(eventKey(LuaEvent::Break, static_cast<Entity>(joint)));
    if (it == vm.listeners.end()) return;
    const std::vector<CallbackPtr> all = std::move(it->second);
    vm.listeners.erase(it);
    for (const CallbackPtr& cb : all) vm.drop(cb);
}
int jointRemove(Call& c) {
    u32 id = 0;
    const ScriptJoint* j = jointAt(c, &id);
    if (j && j->made) c.vm.physics().destroyJoint(j->joint);
    c.vm.joints.erase(id);
    forgetListeners(c.vm, id);
    return 0;
}
int jointOnBreak(Call& c) {
    u32 id = 0;
    const ScriptJoint* j = jointAt(c, &id);
    function(c, 2, "what to do");
    const CallbackPtr cb = c.vm.keep(c.L, 2);
    if (j) c.vm.listen(LuaEvent::Break, static_cast<Entity>(id), cb);
    else c.vm.drop(cb);
    pushCallback(c.vm, c.L, cb);
    return 1;
}

} // namespace

void updatePhysics(Vm& vm) {
    Physics* p = vm.physicsOrNull();
    if (!p) return;
    Scene& s = vm.scene();
    std::vector<PendingPush> pushes;
    pushes.swap(vm.pushes);
    for (const PendingPush& push : pushes) {
        if (!s.valid(push.entity) || !s.registry().all_of<RigidBody>(push.entity)) continue;
        const BodyHandle b = s.body(push.entity);
        if (!p->valid(b)) {
            if (!s.registry().get<RigidBody>(push.entity).failed) vm.pushes.push_back(push);
        } else if (push.point) {
            p->addImpulse(b, push.impulse, *push.point);
        } else {
            p->addImpulse(b, push.impulse);
        }
    }

    std::vector<u32> broken;
    for (auto it = vm.joints.begin(); it != vm.joints.end();) {
        ScriptJoint& j = it->second;
        const auto lost = [&](Entity e) { return e != kNullEntity && !(s.valid(e) && hasBody(s, e)); };
        const bool alone = lost(j.a) || lost(j.b);
        if (!alone && !j.made) {
            try {
                (void)makeJoint(vm, j);
            } catch (const ScriptError& e) {
                if (vm.desc.onError) vm.desc.onError(e.what());
                else log::error("Lua: {}", e.what());
            }
        }
        if (!alone && !j.gone && (!j.made || p->valid(j.joint))) {
            ++it;
            continue;
        }
        // Broken by force only if its bodies are still what they were.
        const auto same = [&](Entity e, BodyHandle b) { return e == kNullEntity || s.body(e) == b; };
        const u32 id = it->first;
        const bool byForce = !alone && !j.gone && same(j.a, j.desc.a) && same(j.b, j.desc.b);
        it = vm.joints.erase(it);
        if (byForce) broken.push_back(id);
        else forgetListeners(vm, id);
    }
    for (const u32 id : broken) {
        vm.emit(LuaEvent::Break, static_cast<Entity>(id), [](lua_State*) { return 0; });
        forgetListeners(vm, id);
    }

    // Damage. Listeners may change anything: work on a copy.
    if (const auto news = s.stepDamageEvents(); !news.empty() && !vm.listeners.empty()) {
        const std::vector<DamageEvent> events(news.begin(), news.end());
        for (const DamageEvent& d : events) {
            const auto details = [&](lua_State* L) {
                lua_newtable(L);
                setField(L, "kind", kDamageKinds[static_cast<usize>(d.kind)]);
                setField(vm, L, "entity", d.entity);
                setField(vm, L, "part", d.part);
                setField(vm, L, "position", d.position);
                setField(vm, L, "normal", d.normal);
                setField(L, "strength", static_cast<f64>(d.strength));
                setField(L, "surface", kSurfaceNames[static_cast<usize>(d.surface)]);
                return 1;
            };
            vm.emit(LuaEvent::Damage, d.entity, details);
            vm.emit(LuaEvent::Damage, kNullEntity, details);
        }
    }

    // Collisions. Listeners may change anything: work on a copy.
    const std::span<const Contact> now = p->contacts();
    if (now.empty() || vm.listeners.empty()) return;
    struct Meeting {
        Contact contact;
        Entity a, b;
    };
    std::vector<Meeting> all;
    const auto heard = [&](LuaEvent event, Entity e) { return vm.listeners.contains(eventKey(event, e)); };
    for (const Contact& c : now) {
        const LuaEvent event = c.began ? LuaEvent::Touch : LuaEvent::TouchEnd;
        const Entity a = s.entityOf(c.a), b = s.entityOf(c.b);
        if (a == b && a != kNullEntity) continue; // a ragdoll's own limbs
        const bool wanted = heard(event, kNullEntity) || (a != kNullEntity && heard(event, a)) || (b != kNullEntity && heard(event, b));
        if (wanted) all.push_back({c, a, b});
    }
    for (const Meeting& m : all) {
        const Contact& c = m.contact;
        const LuaEvent event = c.began ? LuaEvent::Touch : LuaEvent::TouchEnd;
        // `own`, `other`: the surfaces of the listener and of what it meets.
        const auto details = [&](lua_State* L, const glm::vec3& normal, StepSurface other) {
            lua_newtable(L);
            setField(L, "sensor", c.sensor);
            if (!c.began) return;
            setField(vm, L, "position", c.position);
            setField(vm, L, "normal", normal);
            setField(L, "speed", static_cast<f64>(c.speed));
            setField(L, "mass", static_cast<f64>(c.mass));
            setField(L, "surface", kSurfaceNames[static_cast<usize>(other)]);
        };
        if (m.a != kNullEntity) {
            vm.emit(event, m.a, [&](lua_State* L) {
                pushEntity(vm, L, m.b);
                details(L, -c.normal, c.surfaceB);
                return 2;
            });
        }
        if (m.b != kNullEntity) {
            vm.emit(event, m.b, [&](lua_State* L) {
                pushEntity(vm, L, m.a);
                details(L, c.normal, c.surfaceA);
                return 2;
            });
        }
        vm.emit(event, kNullEntity, [&](lua_State* L) {
            pushEntity(vm, L, m.a);
            pushEntity(vm, L, m.b);
            details(L, c.normal, c.surfaceB);
            return 3;
        });
    }
}

void installPhysics(lua_State* L, Vm& vm) {
    static constexpr Entry kPhysics[] = {{"raycast", call<raycast>}, {"ballcast", call<ballcast>}, {"inBall", call<inBall>},       {"inBox", call<inBox>},
                                         {"joint", call<joint>},     {"gravity", call<gravity>},   {"setGravity", call<setGravity>}};
    static constexpr Entry kMethods[] = {{"setBody", call<setBody>},
                                         {"push", call<push>},
                                         {"addForce", call<addForce>},
                                         {"addTorque", call<addTorque>},
                                         {"touching", call<touching>},
                                         {"touches", call<touches>},
                                         {"setCharacter", call<setCharacter>},
                                         {"character", call<character>},
                                         {"walk", call<walk>},
                                         {"jump", call<jump>},
                                         {"swim", call<swim>},
                                         {"setHeight", call<setHeight>},
                                         {"setVehicle", call<setVehicle>},
                                         {"drive", call<drive>},
                                         {"shift", call<shift>},
                                         {"vehicle", call<vehicle>},
                                         {"setLamps", call<setLamps>},
                                         {"lamps", call<switchLamps>},
                                         {"setDamage", call<setDamage>},
                                         {"damage", call<damage>},
                                         {"repair", call<repair>},
                                         {"dent", call<dent>},
                                         {"setRagdoll", call<setRagdoll>},
                                         {"goLimp", call<goLimp>},
                                         {"recover", call<recover>},
                                         {"setMuscles", call<setMuscles>},
                                         {"hit", call<hit>},
                                         {"ragdoll", call<ragdoll>}};
    static constexpr Entry kGetters[] = {{"velocity", call<getVelocity>}, {"angularVelocity", call<getSpin>}, {"mass", call<getMass>}};
    static constexpr Entry kSetters[] = {{"velocity", call<setVelocity>}, {"angularVelocity", call<setSpin>}};
    static constexpr Entry kJoint[] = {{"valid", call<jointValid>},   {"value", call<jointValue>},     {"motor", call<jointMotor>},
                                       {"moveTo", call<jointMoveTo>}, {"release", call<jointRelease>}, {"remove", call<jointRemove>},
                                       {"onBreak", call<jointOnBreak>}};
    pushEntityPart(L, vm, "methods");
    addFunctions(L, vm, kMethods);
    lua_pop(L, 1);
    pushEntityPart(L, vm, "getters");
    addFunctions(L, vm, kGetters);
    lua_pop(L, 1);
    pushEntityPart(L, vm, "setters");
    addFunctions(L, vm, kSetters);
    lua_pop(L, 1);

    lua_newtable(L);
    lua_newtable(L);
    addFunctions(L, vm, kJoint);
    lua_setfield(L, -2, "__index");
    setField(L, "__name", std::string_view("joint"));
    setField(L, "__metatable", false);
    vm.jointMeta = luaL_ref(L, LUA_REGISTRYINDEX);

    lua_newtable(L);
    addFunctions(L, vm, kPhysics);
    lua_setfield(L, -2, "physics");
}

} // namespace iroha::script
