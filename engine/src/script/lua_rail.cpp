// iroha.rail, and what entities do on rails.

#include "lua_support.hpp"

#include "iroha/physics/railway.hpp"
#include "iroha/scene/rail.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>

namespace iroha::script {

namespace {

constexpr std::string_view kEventKinds[] = {"coupled", "uncoupled", "couplerBroke", "bumped", "collided", "derailed", "obstacle", "switchForced"};

Railway& railwayOf(Call& c) {
    Railway* r = c.vm.scene().railway();
    if (!r) fail("the scene has no railway");
    return *r;
}

TrackHandle trackAt(Call& c, int index) {
    const std::string_view name = text(c, index, "the track");
    const TrackHandle t = railwayOf(c).findTrack(name);
    if (!t.valid()) fail("there is no track '{}'", name);
    return t;
}

SwitchHandle switchAt(Call& c, int index) {
    const std::string_view name = text(c, index, "the switch");
    const SwitchHandle s = railwayOf(c).findSwitch(name);
    if (!s.valid()) fail("there is no switch '{}'", name);
    return s;
}

Entity carOf(Call& c, int index) {
    const Entity e = entity(c, index, "the entity");
    if (!c.vm.scene().railInput(e)) fail("'{}' is no rail car (see entity:setRailCar)", c.vm.scene().name(e));
    return e;
}

std::string_view nameOf(const Railway& r, TrackHandle t) {
    const TrackDesc* d = r.description(t);
    return d ? std::string_view(d->name) : std::string_view();
}

/// addTrack(name, {points...}, {loop = , cantSpeed = , gauge = , roughness = , open = })
int addTrack(Call& c) {
    Railway& r = railwayOf(c);
    TrackDesc d;
    d.name = text(c, 1, "the name");
    if (d.name.empty() || r.findTrack(d.name).valid()) fail("a track needs a name that no other one has");
    if (!lua_istable(c.L, 2)) fail("the points must be a list of vectors");
    for (lua_Integer k = 1; lua_rawgeti(c.L, 2, k) != LUA_TNIL; ++k) {
        if (k > 100000) fail("too many points");
        d.points.push_back(vector(c, lua_gettop(c.L), "a point"));
        lua_pop(c.L, 1);
    }
    lua_pop(c.L, 1);
    Options o(c, 3);
    o.get("loop", d.loop);
    o.get("cantSpeed", d.cantSpeed);
    o.get("gauge", d.gauge);
    o.get("roughness", d.roughness);
    if (bool open = false; o.get("open", open) && open) d.stop = TrackStop::Open;
    o.done();
    if (const auto made = r.addTrack(d); !made) fail("{}", made.error().message);
    return 0;
}

/// "name", or {"name", "start" or "end"}.
TrackTip tipAt(Call& c, int index, bool end) {
    if (!lua_istable(c.L, index)) return {trackAt(c, index), end};
    TrackTip tip;
    index = lua_absindex(c.L, index);
    lua_rawgeti(c.L, index, 1);
    tip.track = trackAt(c, lua_gettop(c.L));
    lua_rawgeti(c.L, index, 2);
    const std::string_view which = text(c, lua_gettop(c.L), "the end of the track");
    if (which != "start" && which != "end") fail("a track has a 'start' and an 'end', no '{}'", which);
    tip.end = which == "end";
    lua_pop(c.L, 2);
    return tip;
}

/// connect("a", "b"): the end of a to the start of b
int connect(Call& c) {
    lua_pushboolean(c.L, railwayOf(c).connect(tipAt(c, 1, true), tipAt(c, 2, false)));
    return 1;
}

/// split(track, distance) -> the name of the second part (of a loop, its own)
int split(Call& c) {
    Railway& r = railwayOf(c);
    const auto made = r.split(trackAt(c, 1), number(c, 2, "the distance"));
    if (!made) fail("{}", made.error().message);
    pushText(c.L, nameOf(r, *made));
    return 1;
}

/// addSwitch(name, stem, {branches...})
int addSwitch(Call& c) {
    Railway& r = railwayOf(c);
    const std::string name(text(c, 1, "the name"));
    if (name.empty() || r.findSwitch(name).valid()) fail("a switch needs a name that no other one has");
    const TrackTip stem = tipAt(c, 2, true);
    if (!lua_istable(c.L, 3)) fail("the branches must be a list of tracks");
    std::vector<TrackTip> branches;
    for (lua_Integer k = 1; lua_rawgeti(c.L, 3, k) != LUA_TNIL; ++k) {
        if (k > 16) fail("at most 16 branches");
        branches.push_back(tipAt(c, lua_gettop(c.L), false));
        lua_pop(c.L, 1);
    }
    lua_pop(c.L, 1);
    if (const auto made = r.addSwitch(stem, branches, name); !made) fail("{}", made.error().message);
    return 0;
}

/// show(track, {rails = "rust", sleepers = "wood", bed = "gravel", solid = false}) -> entity
int show(Call& c) {
    const TrackHandle t = trackAt(c, 1);
    RailTrackLook look;
    Options o(c, 2);
    const auto material = [&](const char* part, MaterialHandle& to) {
        if (std::string name; o.get(part, name)) to = named(c.vm.desc.material, "material", name);
    };
    material("rails", look.rails);
    material("sleepers", look.sleepers);
    material("bed", look.bed);
    o.get("solid", look.solid);
    o.done();
    pushEntity(c.vm, c.L, c.vm.scene().createTrack(nameOf(railwayOf(c), t), t, look));
    return 1;
}

int length(Call& c) {
    lua_pushnumber(c.L, static_cast<lua_Number>(railwayOf(c).length(trackAt(c, 1))));
    return 1;
}

/// at(track, distance) -> position, direction, up
int at(Call& c) {
    const TrackSample s = railwayOf(c).sample(trackAt(c, 1), number(c, 2, "the distance"));
    pushVector(c.vm, c.L, s.position);
    pushVector(c.vm, c.L, s.direction);
    pushVector(c.vm, c.L, s.up);
    return 3;
}

/// nearest(point, reach) -> track, distance
int nearest(Call& c) {
    const Railway& r = railwayOf(c);
    const auto found = r.nearest(vector(c, 1, "the point"), numberOr(c, 2, 10.f, "the reach"));
    if (!found) return 0;
    pushText(c.L, nameOf(r, found->track));
    lua_pushnumber(c.L, static_cast<lua_Number>(found->distance));
    return 2;
}

/// set("yard", 2): branches count from 1, as lists do in Lua
int setSwitch(Call& c) {
    Railway& r = railwayOf(c);
    const SwitchHandle s = switchAt(c, 1);
    const f32 branch = number(c, 2, "the branch");
    const usize count = r.branches(s).size();
    if (branch != std::round(branch) || branch < 1.f || branch > static_cast<f32>(count)) fail("the branch must be 1 to {}", count);
    lua_pushboolean(c.L, r.setSwitch(s, static_cast<u32>(branch) - 1));
    return 1;
}

int getSwitch(Call& c) {
    const Railway& r = railwayOf(c);
    const SwitchHandle s = switchAt(c, 1);
    lua_pushinteger(c.L, static_cast<lua_Integer>(r.branch(s)) + 1);
    lua_pushboolean(c.L, r.occupied(s));
    return 2;
}

int adhesion(Call& c) {
    RailwaySettings& s = railwayOf(c).settings;
    if (!missing(c, 1)) s.adhesion = std::max(number(c, 1, "the grip"), 0.f);
    lua_pushnumber(c.L, static_cast<lua_Number>(s.adhesion));
    return 1;
}

std::vector<Entity> entities(Options& o, Call& c, const char* name) {
    std::vector<Entity> all;
    if (!o.field(name)) return all;
    if (!lua_istable(c.L, -1)) fail("{} must be a list of entities", name);
    for (lua_Integer k = 1; lua_rawgeti(c.L, -1, k) != LUA_TNIL; ++k) {
        if (k > 256) fail("too many {}", name);
        all.push_back(entity(c, lua_gettop(c.L), name));
        lua_pop(c.L, 1);
    }
    lua_pop(c.L, 2);
    return all;
}

int setRailCar(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = entity(c, 1, "the entity");
    if (missing(c, 2)) {
        s.removeRailCar(e);
        return 0;
    }
    (void)railwayOf(c);
    Options o(c, 2, false);
    glm::vec3 forward(0.f, 0.f, -1.f);
    if (std::string f; o.get("forward", f)) {
        if (f == "+z") forward = {0.f, 0.f, 1.f};
        else if (f == "+x") forward = {1.f, 0.f, 0.f};
        else if (f == "-x") forward = {-1.f, 0.f, 0.f};
        else if (f != "-z") fail("forward must be '-z', '+z', '-x' or '+x', not '{}'", f);
    }
    RailCarParts parts;
    parts.wheels = entities(o, c, "wheels");
    parts.bogies = entities(o, c, "bogieEntities");
    RailCarDesc d = s.measureRailCar(e, parts.wheels, forward);
    std::string track;
    if (!o.get("track", track)) fail("a rail car needs a track");
    RailPosition place{railwayOf(c).findTrack(track)};
    if (!place.track.valid()) fail("there is no track '{}'", track);
    o.get("distance", place.distance);
    if (bool back = false; o.get("reversed", back)) place.ahead = !back;
    if (o.field("bogies")) {
        if (!lua_istable(c.L, -1)) fail("bogies must be a list of numbers");
        d.bogies.clear();
        for (lua_Integer k = 1; lua_rawgeti(c.L, -1, k) != LUA_TNIL; ++k) {
            if (k > 64) fail("at most 64 bogies");
            d.bogies.push_back(number(c, -1, "a bogie"));
            lua_pop(c.L, 1);
        }
        lua_pop(c.L, 2);
        std::sort(d.bogies.begin(), d.bogies.end(), std::greater<>());
    }
    o.get("length", d.length);
    o.get("width", d.width);
    o.get("middle", d.middle);
    o.get("rail", d.rail);
    o.get("wheelRadius", d.wheelRadius);
    o.get("mass", d.mass);
    o.get("centerHeight", d.centerHeight);
    o.get("power", d.power);
    o.get("force", d.force);
    o.get("maxSpeed", d.maxSpeed);
    o.get("throttleTime", d.throttleTime);
    o.get("driven", d.driven);
    o.get("brake", d.brake);
    o.get("brakeTime", d.brakeTime);
    o.get("brakeDelay", d.brakeDelay);
    o.get("rolling", d.rolling);
    o.get("drag", d.drag);
    o.get("slack", d.slack);
    o.get("strength", d.strength);
    o.get("autoCouple", d.autoCouple);
    o.get("sway", d.sway);
    o.get("tilt", d.tilt);
    o.get("clamped", d.clamped);
    o.done();
    if (!(d.length > 0.1f) || !(d.mass > 0.f) || d.bogies.empty()) fail("a rail car needs a length, a mass and a bogie");
    const RigidBody* rb = s.registry().try_get<RigidBody>(e);
    if (rb && rb->desc.type != BodyType::Kinematic) fail("the body of a rail car must be kinematic (see entity:setBody)");
    s.setRailCar(e, d, place, std::move(parts));
    return 0;
}

/// driveTrain(throttle, brake), driveTrain{throttle = , brake = , speed = ...}, or driveTrain(nil): nobody drives
int driveTrain(Call& c) {
    const Entity e = carOf(c, 1);
    RailInput in;
    if (lua_istable(c.L, 2)) {
        in.on = true;
        Options o(c, 2, false);
        o.get("throttle", in.throttle);
        o.get("brake", in.brake);
        o.get("engineBrake", in.engineBrake);
        o.get("emergency", in.emergency);
        o.get("sand", in.sand);
        o.get("speed", in.speed);
        o.done();
    } else if (!missing(c, 2)) {
        in.on = true;
        in.throttle = number(c, 2, "the throttle");
        in.brake = numberOr(c, 3, 0.f, "the brake");
    }
    *c.vm.scene().railInput(e) = in;
    return 0;
}

RailCarHandle handleOf(Call& c) { return c.vm.scene().railCar(carOf(c, 1)); }

bool frontOf(Call& c, int index) {
    if (missing(c, index)) return false;
    const std::string_view end = text(c, index, "the end");
    if (end != "front" && end != "rear") fail("the end must be 'front' or 'rear', not '{}'", end);
    return end == "front";
}

int couple(Call& c) {
    lua_pushboolean(c.L, railwayOf(c).couple(handleOf(c), frontOf(c, 2), numberOr(c, 3, 1.f, "the reach")));
    return 1;
}

int uncouple(Call& c) {
    const bool brake = missing(c, 3) || boolean(c, 3, "brake");
    lua_pushboolean(c.L, railwayOf(c).uncouple(handleOf(c), frontOf(c, 2), brake));
    return 1;
}

int derail(Call& c) {
    railwayOf(c).derail(handleOf(c));
    return 0;
}

int placeOnRails(Call& c) {
    const RailPosition p{trackAt(c, 2), number(c, 3, "the distance"), !(!missing(c, 4) && boolean(c, 4, "reversed"))};
    const RailCarHandle car = handleOf(c);
    if (railwayOf(c).valid(car)) railwayOf(c).place(car, p);
    else c.vm.scene().registry().get<RailCar>(carOf(c, 1)).place = p;
    return 0;
}

int train(Call& c) {
    const std::vector<RailCarHandle> all = railwayOf(c).train(handleOf(c));
    lua_createtable(c.L, static_cast<int>(all.size()), 0);
    lua_Integer k = 0;
    for (const RailCarHandle h : all) {
        const Entity e = c.vm.scene().entityOf(h);
        if (e == kNullEntity) continue;
        pushEntity(c.vm, c.L, e);
        lua_rawseti(c.L, -2, ++k);
    }
    return 1;
}

int railCar(Call& c) {
    const Entity e = entity(c, 1, "the entity");
    if (!c.vm.scene().railInput(e)) return 0;
    const Railway& r = railwayOf(c);
    const RailCarState s = r.state(c.vm.scene().railCar(e));
    lua_newtable(c.L);
    setField(c.L, "speed", static_cast<f64>(s.speed));
    setField(c.L, "acceleration", static_cast<f64>(s.acceleration));
    setField(c.L, "throttle", static_cast<f64>(s.throttle));
    setField(c.L, "force", static_cast<f64>(s.force));
    setField(c.L, "brake", static_cast<f64>(s.brake));
    setField(c.L, "slip", static_cast<f64>(s.slip));
    setField(c.L, "side", static_cast<f64>(s.side));
    setField(c.L, "grade", static_cast<f64>(s.grade));
    setField(c.L, "radius", static_cast<f64>(s.radius));
    setField(c.L, "derailed", s.derailed);
    if (r.valid(s.place.track)) {
        setField(c.L, "track", nameOf(r, s.place.track));
        setField(c.L, "distance", static_cast<f64>(s.place.distance));
        setField(c.L, "reversed", !s.place.ahead);
    }
    setField(c.vm, c.L, "front", c.vm.scene().entityOf(s.front));
    setField(c.vm, c.L, "rear", c.vm.scene().entityOf(s.rear));
    return 1;
}

} // namespace

void updateRail(Vm& vm) {
    if (!vm.desc.scene || vm.listeners.empty()) return;
    Scene& s = *vm.desc.scene;
    const Railway* r = s.railway();
    if (!r || r->events().empty()) return;
    // Listeners may change anything: work on a copy.
    struct News {
        RailEvent event;
        Entity car, other;
    };
    std::vector<News> all;
    for (const RailEvent& e : r->events()) all.push_back({e, s.entityOf(e.car), e.kind == RailEventKind::Obstacle ? s.entityOf(e.body) : s.entityOf(e.other)});
    for (const News& n : all) {
        const auto details = [&](Entity me, Entity other) {
            return [&vm, &s, &n, me, other](lua_State* L) {
                lua_newtable(L);
                setField(L, "kind", kEventKinds[static_cast<usize>(n.event.kind)]);
                setField(vm, L, "entity", me != kNullEntity && s.valid(me) ? me : kNullEntity);
                setField(vm, L, "other", other != kNullEntity && s.valid(other) ? other : kNullEntity);
                setField(vm, L, "position", n.event.position);
                setField(L, "speed", static_cast<f64>(n.event.speed));
                return 1;
            };
        };
        if (n.car != kNullEntity) vm.emit(LuaEvent::Rail, n.car, details(n.car, n.other));
        if (n.other != kNullEntity && n.event.kind != RailEventKind::Obstacle) vm.emit(LuaEvent::Rail, n.other, details(n.other, n.car));
        vm.emit(LuaEvent::Rail, kNullEntity, details(n.car, n.other));
    }
}

void installRail(lua_State* L, Vm& vm) {
    static constexpr Entry kRail[] = {{"addTrack", call<addTrack>}, {"addSwitch", call<addSwitch>}, {"split", call<split>},   {"show", call<show>},
                                      {"connect", call<connect>},   {"length", call<length>},       {"at", call<at>},         {"nearest", call<nearest>},
                                      {"setSwitch", call<setSwitch>}, {"switch", call<getSwitch>},  {"grip", call<adhesion>}};
    static constexpr Entry kMethods[] = {{"setRailCar", call<setRailCar>}, {"driveTrain", call<driveTrain>}, {"railCar", call<railCar>},
                                         {"train", call<train>},           {"couple", call<couple>},         {"uncouple", call<uncouple>},
                                         {"derail", call<derail>},         {"placeOnRails", call<placeOnRails>}};
    pushEntityPart(L, vm, "methods");
    addFunctions(L, vm, kMethods);
    lua_pop(L, 1);
    lua_newtable(L);
    addFunctions(L, vm, kRail);
    lua_setfield(L, -2, "rail");
}

} // namespace iroha::script
