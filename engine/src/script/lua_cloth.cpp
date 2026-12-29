// iroha.scene.cloth, and what entities that are cloth do.

#include "lua_support.hpp"

#include "iroha/assets/model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace iroha::script {

namespace {

ClothFabric fabricNamed(std::string_view name) {
    struct Named {
        std::string_view name;
        ClothFabric (*make)();
    };
    static constexpr std::array<Named, 9> kFabrics{{{"silk", ClothFabric::silk}, {"nylon", ClothFabric::nylon}, {"cotton", ClothFabric::cotton},
                                                    {"jersey", ClothFabric::jersey}, {"wool", ClothFabric::wool}, {"denim", ClothFabric::denim},
                                                    {"leather", ClothFabric::leather}, {"canvas", ClothFabric::canvas}, {"rubber", ClothFabric::rubber}}};
    for (const Named& f : kFabrics) {
        if (f.name == name) return f.make();
    }
    std::string all;
    for (const Named& f : kFabrics) all += (all.empty() ? "'" : ", '") + std::string(f.name) + "'";
    fail("fabric must be one of {}, not '{}'", all, name);
}

/// The vertices of a sheet that hold it: an edge, or places on it.
std::vector<u32> readPins(Options& o, const glm::uvec2& cells) {
    const u32 row = cells.x + 1;
    std::vector<u32> out;
    if (!o.field("pins")) {
        for (u32 x = 0; x <= cells.x; ++x) out.push_back(x);
        return out;
    }
    Call& c = o.call();
    if (lua_type(c.L, -1) == LUA_TSTRING) {
        const std::string_view where = text(c, -1, "pins");
        if (where == "top" || where == "bottom") {
            for (u32 x = 0; x <= cells.x; ++x) out.push_back(x + (where == "top" ? 0 : cells.y * row));
        } else if (where == "left" || where == "right") {
            for (u32 y = 0; y <= cells.y; ++y) out.push_back(y * row + (where == "left" ? 0 : cells.x));
        } else if (where == "corners") {
            out = {0, cells.x, cells.y * row, cells.y * row + cells.x};
        } else if (where != "none") {
            fail("pins must be 'top', 'bottom', 'left', 'right', 'corners', 'none' or a list of places like {{{{0, 0}}, {{1, 0}}}}, not '{}'", where);
        }
    } else if (lua_istable(c.L, -1)) {
        for (lua_Integer k = 1; lua_rawgeti(c.L, -1, k) != LUA_TNIL; ++k) {
            std::array<f32, 2> at{-1.f, -1.f};
            for (int d = 0; d < 2 && lua_istable(c.L, -1); ++d) {
                lua_rawgeti(c.L, -1, d + 1);
                if (lua_type(c.L, -1) == LUA_TNUMBER) at[static_cast<usize>(d)] = static_cast<f32>(lua_tonumber(c.L, -1));
                lua_pop(c.L, 1);
            }
            if (!(at[0] >= 0.f && at[0] <= 1.f && at[1] >= 0.f && at[1] <= 1.f)) fail("a place of pins is {{across, down}}, from 0 to 1");
            const auto x = static_cast<u32>(std::lround(at[0] * static_cast<f32>(cells.x))), y = static_cast<u32>(std::lround(at[1] * static_cast<f32>(cells.y)));
            out.push_back(y * row + x);
            lua_pop(c.L, 1);
        }
        lua_pop(c.L, 1);
    } else {
        fail("pins must be a word or a list, not {}", describe(c, -1));
    }
    lua_pop(c.L, 1);
    return out;
}

/// What it is made of, and how it is solved.
void readFabric(Options& o, ClothDesc& d) {
    std::string fabric;
    if (o.get("fabric", fabric)) d.fabric = fabricNamed(fabric);
    o.get("weight", d.fabric.weight);
    o.get("stretch", d.fabric.stretch);
    o.get("shear", d.fabric.shear);
    o.get("bend", d.fabric.bend);
    o.get("damping", d.fabric.damping);
    o.get("friction", d.fabric.friction);
    o.get("air", d.fabric.air);
    o.get("thickness", d.thickness);
    o.get("selfCollision", d.selfCollision);
    o.get("iterations", d.iterations);
    o.get("gravity", d.gravityFactor);
    o.get("wind", d.wind);
    o.get("layer", d.layer);
    o.get("canSleep", d.canSleep);
    if (d.layer >= kPhysicsLayers) fail("layer must be 0 to {}", kPhysicsLayers - 1);
    if (!(d.fabric.weight > 0.f && d.fabric.stretch > 0.f && d.fabric.shear > 0.f)) fail("weight, stretch and shear must be above 0");
    if (d.fabric.bend < 0.f || d.thickness < 0.f) fail("bend and thickness cannot be below 0");
}

int makeCloth(Call& c) {
    (void)c.vm.physics();
    const std::string name(missing(c, 1) ? std::string_view{} : text(c, 1, "the name"));
    Options o(c, 2, false);
    f32 width = 1.f, height = 1.f, cell = 0.07f;
    o.get("width", width);
    o.get("height", height);
    o.get("cell", cell);
    if (!(width > 0.f && height > 0.f && cell > 0.f)) fail("width, height and cell must be above 0");
    const glm::uvec2 cells(glm::clamp(glm::ceil(glm::vec2(width, height) / cell), glm::vec2(1.f), glm::vec2(1000.f)));
    if (cells.x * cells.y > 40000) fail("that is {} x {} cells: too fine", cells.x, cells.y);
    ClothDesc d;
    std::string material;
    readFabric(o, d);
    f32 breakForce = std::numeric_limits<f32>::infinity();
    if (o.get("breakForce", breakForce) && !(breakForce > 0.f)) fail("breakForce must be above 0");
    Entity by = kNullEntity, parent = kNullEntity;
    o.get("by", by);
    o.get("parent", parent);
    Transform t;
    readPlace(o, t);
    std::vector<ClothTie> ties;
    for (const u32 v : readPins(o, cells)) {
        if (by != kNullEntity) ties.push_back({v, by, breakForce});
        else d.pins.push_back({.vertex = v, .breakForce = breakForce});
    }
    const MaterialHandle drawn = o.get("material", material) ? named(c.vm.desc.material, "material", material) : MaterialHandle{};
    o.done();
    pushEntity(c.vm, c.L, c.vm.scene().createCloth(name, clothSheet({width, height}, cells), std::move(d), drawn, t, parent, std::move(ties)));
    return 1;
}

/// The entity's cloth; not valid until the next physics step has made it.
ClothHandle clothOf(Call& c) {
    const Entity e = entity(c, 1, "the entity");
    if (!c.vm.scene().registry().all_of<Cloth>(e)) fail("'{}' is no cloth (see iroha.scene.cloth)", c.vm.scene().name(e));
    return c.vm.scene().cloth(e);
}

int pushState(Call& c, ClothHandle cloth) {
    const ClothState s = c.vm.physics().state(cloth);
    lua_newtable(c.L);
    setField(c.L, "active", s.active);
    setField(c.L, "vertices", static_cast<f64>(s.vertices));
    setField(c.L, "pins", static_cast<f64>(s.pins));
    setField(c.L, "touching", static_cast<f64>(s.touching));
    setField(c.L, "stretch", static_cast<f64>(s.stretch));
    setField(c.L, "speed", static_cast<f64>(s.speed));
    setField(c.vm, c.L, "center", s.center);
    return 1;
}

int cloth(Call& c) {
    const Entity e = entity(c, 1, "the entity");
    return c.vm.scene().registry().all_of<Cloth>(e) ? pushState(c, c.vm.scene().cloth(e)) : 0;
}

// -- Clothes -----------------------------------------------------------------------------------

/// The part of a model that was spawned, by the name of its node.
Entity partNamed(const Scene& scene, Entity root, std::string_view name) {
    std::vector<Entity> all{root};
    for (usize k = 0; k < all.size(); ++k) {
        if (k > 0 && scene.name(all[k]) == name) return all[k];
        const auto below = scene.children(all[k]);
        all.insert(all.end(), below.begin(), below.end());
    }
    return kNullEntity;
}

Garment& garmentOf(Call& c) {
    const Entity e = entity(c, 1, "the entity");
    const std::string name(text(c, 2, "the garment's name"));
    const Entity part = partNamed(c.vm.scene(), e, name);
    Garment* g = part != kNullEntity ? c.vm.scene().registry().try_get<Garment>(part) : nullptr;
    if (!g) fail("'{}' wears no '{}' (see dress)", c.vm.scene().name(e), name);
    return *g;
}

int dress(Call& c) {
    (void)c.vm.physics();
    const Entity e = entity(c, 1, "the entity");
    const std::string name(text(c, 2, "the model's name")), garment(text(c, 3, "the garment's name"));
    if (!c.vm.desc.modelData) fail("this application gives scripts no models to dress");
    const ModelData* model = c.vm.desc.modelData(name);
    if (!model) fail("there is no model '{}'", name);
    Options o(c, 4);
    std::vector<std::string> over;
    if (o.field("over")) {
        if (lua_type(c.L, -1) == LUA_TSTRING) {
            over.emplace_back(text(c, -1, "over"));
        } else if (lua_istable(c.L, -1)) {
            for (lua_Integer k = 1; lua_rawgeti(c.L, -1, k) != LUA_TNIL; ++k) {
                over.emplace_back(text(c, -1, "a name in over"));
                lua_pop(c.L, 1);
            }
            lua_pop(c.L, 1);
        } else {
            fail("over must be a name or a list of names, not {}", describe(c, -1));
        }
        lua_pop(c.L, 1);
    }
    GarmentDesc d;
    readFabric(o, d.cloth);
    f32 loose = 0.3f, sewn = std::numeric_limits<f32>::infinity(), within = 0.3f;
    o.get("loose", loose);
    o.get("sewnAbove", sewn);
    o.get("within", within);
    o.get("shape", d.cloth.shape);
    o.get("inertia", d.cloth.inertia);
    o.get("vertices", d.vertices);
    o.get("range", d.range);
    o.done();
    if (!(loose >= 0.f) || !(within > 0.f) || !(d.range >= 0.f) || !(d.cloth.shape >= 0.f)) fail("loose, range and shape cannot be below 0, and within must be above");
    if (!(d.cloth.inertia >= 0.f && d.cloth.inertia <= 1.f)) fail("inertia must be 0 to 1");
    if (std::isfinite(sewn)) {
        d.looseAt = [=](const Vertex& v) { return loose * std::clamp((sewn - v.position.y) / within, 0.f, 1.f); };
    } else {
        d.looseAt = [=](const Vertex&) { return loose; };
    }
    const auto known = [&](std::string_view part) {
        if (partNamed(c.vm.scene(), e, part) == kNullEntity) fail("'{}' has no part '{}'", c.vm.scene().name(e), part);
    };
    known(garment);
    for (const std::string& b : over) known(b);
    const std::vector<std::string_view> names(over.begin(), over.end());
    lua_pushboolean(c.L, c.vm.scene().dress(e, *model, garment, names, d) > 0);
    return 1;
}

int undress(Call& c) {
    const Entity e = entity(c, 1, "the entity");
    const Entity part = partNamed(c.vm.scene(), e, text(c, 2, "the garment's name"));
    const bool worn = part != kNullEntity && c.vm.scene().registry().all_of<Garment>(part);
    if (worn) c.vm.scene().removeGarment(part);
    lua_pushboolean(c.L, worn);
    return 1;
}

int clothes(Call& c) {
    const Entity e = entity(c, 1, "the entity");
    const Entity part = partNamed(c.vm.scene(), e, text(c, 2, "the garment's name"));
    if (part == kNullEntity || !c.vm.scene().registry().all_of<Garment>(part)) return 0;
    return pushState(c, c.vm.scene().garmentCloth(part));
}

int setClothes(Call& c) {
    Garment& g = garmentOf(c);
    Options o(c, 3, false);
    f32 range = g.desc.range;
    o.get("active", g.active);
    if (o.get("range", range) && !(range >= 0.f)) fail("range cannot be below 0");
    o.done();
    g.desc.range = range;
    return 0;
}

/// The vertex closest to a point.
u32 nearest(const Physics& p, ClothHandle cloth, const glm::vec3& point) {
    std::vector<glm::vec3> at(p.vertexCount(cloth));
    p.clothVertices(cloth, at);
    const auto it = std::ranges::min_element(at, {}, [&](const glm::vec3& v) { return glm::distance(v, point); });
    return static_cast<u32>(it - at.begin());
}

int hold(Call& c) {
    const ClothHandle h = clothOf(c);
    const glm::vec3 point = vector(c, 2, "the point");
    Physics& p = c.vm.physics();
    ClothPin pin;
    if (!missing(c, 3)) {
        const Entity by = entity(c, 3, "who holds it");
        pin.body = c.vm.scene().body(by);
        if (!p.valid(pin.body)) fail("'{}' has no body to hold it with (see entity:setBody)", c.vm.scene().name(by));
    }
    pin.breakForce = numberOr(c, 4, pin.breakForce, "the force that tears it off");
    if (!(pin.breakForce > 0.f)) fail("the force that tears it off must be above 0");
    if (!p.valid(h)) return 0; // from the next step on
    pin.vertex = nearest(p, h, point);
    p.pin(h, pin);
    lua_pushboolean(c.L, 1);
    return 1;
}

int letGo(Call& c) {
    const ClothHandle h = clothOf(c);
    Physics& p = c.vm.physics();
    const bool all = missing(c, 2);
    const glm::vec3 point = all ? glm::vec3(0.f) : vector(c, 2, "the point");
    const f32 radius = numberOr(c, 3, 0.1f, "the radius");
    std::vector<glm::vec3> at(p.vertexCount(h));
    p.clothVertices(h, at);
    const u32 before = p.state(h).pins;
    for (u32 v = 0; v < at.size(); ++v) {
        if (all || glm::distance(at[v], point) <= radius) p.unpin(h, v);
    }
    lua_pushinteger(c.L, static_cast<lua_Integer>(before - p.state(h).pins));
    return 1;
}

int pushCloth(Call& c) {
    const ClothHandle h = clothOf(c);
    const glm::vec3 impulse = vector(c, 2, "the impulse"), point = vector(c, 3, "the point");
    const f32 radius = numberOr(c, 4, 0.3f, "the radius");
    if (!(radius > 0.f)) fail("the radius must be above 0");
    c.vm.physics().addClothImpulse(h, impulse, point, radius);
    return 0;
}

} // namespace

void installCloth(lua_State* L, Vm& vm) {
    static constexpr Entry kScene[] = {{"cloth", call<makeCloth>}};
    static constexpr Entry kMethods[] = {{"cloth", call<cloth>}, {"hold", call<hold>}, {"letGo", call<letGo>}, {"pushCloth", call<pushCloth>},
                                         {"dress", call<dress>}, {"undress", call<undress>}, {"clothes", call<clothes>}, {"setClothes", call<setClothes>}};
    lua_getfield(L, -1, "scene");
    addFunctions(L, vm, kScene);
    lua_pop(L, 1);
    pushEntityPart(L, vm, "methods");
    addFunctions(L, vm, kMethods);
    lua_pop(L, 1);
}

} // namespace iroha::script
