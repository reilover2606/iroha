// iroha.scene and entities; iroha.world.

#include "lua_support.hpp"

#include "iroha/core/log.hpp"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>

namespace iroha::script {

void readPlace(Options& o, Transform& t) {
    o.get("position", t.position);
    glm::vec3 a{0.f};
    if (o.get("angles", a)) t.rotation = Transform::fromEuler(a);
    o.get("rotation", t.rotation);
    if (o.field("scale")) {
        t.scale = lua_type(o.call().L, -1) == LUA_TNUMBER ? glm::vec3(number(o.call(), -1, "scale")) : vector(o.call(), -1, "scale");
        lua_pop(o.call().L, 1);
    }
}

namespace {

constexpr std::string_view kLightNames[] = {"directional", "point", "spot"};

Entity self(Call& c) { return entity(c, 1, "the entity"); }

template <class T>
void pushList(Vm& vm, lua_State* L, const T& entities) {
    lua_createtable(L, static_cast<int>(entities.size()), 0);
    lua_Integer k = 0;
    for (const Entity e : entities) {
        pushEntity(vm, L, e);
        lua_rawseti(L, -2, ++k);
    }
}

// -- iroha.scene ------------------------------------------------------------------------------------

int find(Call& c) {
    pushEntity(c.vm, c.L, c.vm.scene().find(text(c, 1, "the name")));
    return 1;
}
int findAll(Call& c) {
    const std::string_view name = text(c, 1, "the name");
    std::vector<Entity> all;
    for (auto [e, n] : c.vm.scene().registry().view<Name>().each()) {
        if (n.value == name) all.push_back(e);
    }
    std::ranges::sort(all, {}, [](Entity e) { return entt::to_integral(e); });
    pushList(c.vm, c.L, all);
    return 1;
}
int byId(Call& c) {
    if (!lua_isinteger(c.L, 1)) fail("the id must be a whole number, not {}", describe(c, 1));
    const lua_Integer id = lua_tointeger(c.L, 1);
    const bool fits = id >= 0 && id <= static_cast<lua_Integer>(~0u);
    const Entity e = fits ? static_cast<Entity>(static_cast<u32>(id)) : kNullEntity;
    pushEntity(c.vm, c.L, fits && c.vm.scene().valid(e) ? e : kNullEntity);
    return 1;
}
int roots(Call& c) {
    pushList(c.vm, c.L, c.vm.scene().roots());
    return 1;
}
int create(Call& c) {
    const std::string name(missing(c, 1) ? std::string_view{} : text(c, 1, "the name"));
    Options o(c, 2);
    Transform t;
    Entity parent = kNullEntity;
    readPlace(o, t);
    o.get("parent", parent);
    o.done();
    pushEntity(c.vm, c.L, c.vm.scene().createEntity(name, parent, t));
    return 1;
}
int spawn(Call& c) {
    const ModelHandle model = named(c.vm.desc.model, "model", text(c, 1, "the model's name"));
    Options o(c, 2);
    Transform t;
    Entity parent = kNullEntity;
    std::string name;
    readPlace(o, t);
    o.get("parent", parent);
    o.get("name", name);
    o.done();
    const Entity e = c.vm.scene().instantiate(model, t, parent);
    if (!name.empty()) c.vm.scene().setName(e, name);
    pushEntity(c.vm, c.L, e);
    return 1;
}
int activeCamera(Call& c) {
    pushEntity(c.vm, c.L, c.vm.scene().activeCamera());
    return 1;
}
int setActiveCamera(Call& c) {
    const Entity e = entity(c, 1, "the camera");
    if (!c.vm.scene().registry().all_of<Camera>(e)) fail("'{}' has no camera (see entity:setCamera)", c.vm.scene().name(e));
    c.vm.scene().setActiveCamera(e);
    return 0;
}

// -- Entities: values ---------------------------------------------------------------------------

glm::quat worldRotation(const Scene& s, Entity e) { return Transform::fromMatrix(s.worldMatrix(e)).rotation; }
/// Points in the world look along -Z, as cameras and lights do.
glm::vec3 worldAxis(const Scene& s, Entity e, const glm::vec3& axis) { return worldRotation(s, e) * axis; }

int getValid(Call& c) {
    lua_pushboolean(c.L, c.vm.scene().valid(anyEntity(c, 1, "the entity")));
    return 1;
}
int getId(Call& c) {
    lua_pushinteger(c.L, static_cast<lua_Integer>(entt::to_integral(anyEntity(c, 1, "the entity"))));
    return 1;
}
int getName(Call& c) {
    pushText(c.L, c.vm.scene().name(self(c)));
    return 1;
}
int setName(Call& c) {
    c.vm.scene().setName(self(c), text(c, 2, "name"));
    return 0;
}
int getPosition(Call& c) {
    pushVector(c.vm, c.L, c.vm.scene().transform(self(c)).position);
    return 1;
}
int setPosition(Call& c) {
    c.vm.scene().setPosition(self(c), vector(c, 2, "position"));
    return 0;
}
int getRotation(Call& c) {
    pushQuat(c.vm, c.L, c.vm.scene().transform(self(c)).rotation);
    return 1;
}
int setRotation(Call& c) {
    c.vm.scene().setRotation(self(c), quat(c, 2, "rotation"));
    return 0;
}
int getAngles(Call& c) {
    pushVector(c.vm, c.L, Transform::toEuler(c.vm.scene().transform(self(c)).rotation));
    return 1;
}
int setAngles(Call& c) {
    c.vm.scene().setRotation(self(c), Transform::fromEuler(vector(c, 2, "angles")));
    return 0;
}
int getScale(Call& c) {
    pushVector(c.vm, c.L, c.vm.scene().transform(self(c)).scale);
    return 1;
}
int setScale(Call& c) {
    const Entity e = self(c);
    c.vm.scene().setScale(e, lua_type(c.L, 2) == LUA_TNUMBER ? glm::vec3(number(c, 2, "scale")) : vector(c, 2, "scale"));
    return 0;
}
int getWorldPosition(Call& c) {
    pushVector(c.vm, c.L, c.vm.scene().worldPosition(self(c)));
    return 1;
}
int setWorldPosition(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c), p = s.parent(e);
    const glm::vec3 to = vector(c, 2, "worldPosition");
    s.setPosition(e, p == kNullEntity ? to : glm::vec3(glm::inverse(s.worldMatrix(p)) * glm::vec4(to, 1.f)));
    return 0;
}
int getWorldRotation(Call& c) {
    pushQuat(c.vm, c.L, worldRotation(c.vm.scene(), self(c)));
    return 1;
}
int getForward(Call& c) {
    pushVector(c.vm, c.L, worldAxis(c.vm.scene(), self(c), {0.f, 0.f, -1.f}));
    return 1;
}
int getRight(Call& c) {
    pushVector(c.vm, c.L, worldAxis(c.vm.scene(), self(c), {1.f, 0.f, 0.f}));
    return 1;
}
int getUp(Call& c) {
    pushVector(c.vm, c.L, worldAxis(c.vm.scene(), self(c), {0.f, 1.f, 0.f}));
    return 1;
}
int getParent(Call& c) {
    pushEntity(c.vm, c.L, c.vm.scene().parent(self(c)));
    return 1;
}
int setParent(Call& c) {
    const Entity e = self(c);
    const Entity parent = missing(c, 2) ? kNullEntity : entity(c, 2, "parent");
    if (!c.vm.scene().setParent(e, parent)) fail("an entity cannot be its own ancestor");
    return 0;
}

/// The entity and all below it. Stops when `visit` returns false.
template <class F>
bool each(const Scene& s, Entity e, F&& visit) {
    if (!visit(e)) return false;
    for (const Entity child : s.children(e)) {
        if (!each(s, child, visit)) return false;
    }
    return true;
}
/// Whether any mesh of it has the flag.
int getMeshFlag(Call& c, bool MeshRenderer::* flag) {
    const Scene& s = c.vm.scene();
    lua_pushboolean(c.L, !each(s, self(c), [&](Entity e) {
        const MeshRenderer* m = s.registry().try_get<MeshRenderer>(e);
        return !(m && m->*flag);
    }));
    return 1;
}
int setMeshFlag(Call& c, bool MeshRenderer::* flag, const char* name) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    const bool value = boolean(c, 2, name);
    each(s, e, [&](Entity at) {
        const MeshRenderer* m = s.registry().try_get<MeshRenderer>(at);
        if (m && m->*flag != value) s.patch<MeshRenderer>(at, [&](MeshRenderer& r) { r.*flag = value; });
        return true;
    });
    return 0;
}
int getVisible(Call& c) { return getMeshFlag(c, &MeshRenderer::visible); }
int setVisible(Call& c) { return setMeshFlag(c, &MeshRenderer::visible, "visible"); }
int getCastShadows(Call& c) { return getMeshFlag(c, &MeshRenderer::castShadows); }
int setCastShadows(Call& c) { return setMeshFlag(c, &MeshRenderer::castShadows, "castShadows"); }
int getVisibleToCamera(Call& c) { return getMeshFlag(c, &MeshRenderer::visibleToCamera); }
int setVisibleToCamera(Call& c) { return setMeshFlag(c, &MeshRenderer::visibleToCamera, "visibleToCamera"); }
int getVisibleInReflections(Call& c) { return getMeshFlag(c, &MeshRenderer::visibleInReflections); }
int setVisibleInReflections(Call& c) { return setMeshFlag(c, &MeshRenderer::visibleInReflections, "visibleInReflections"); }

// -- Entities: methods --------------------------------------------------------------------------

int destroy(Call& c) {
    const Entity e = anyEntity(c, 1, "the entity");
    if (c.vm.scene().valid(e)) c.vm.scene().destroyEntity(e);
    return 0;
}
int children(Call& c) {
    pushList(c.vm, c.L, c.vm.scene().children(self(c)));
    return 1;
}
int child(Call& c) {
    const Scene& s = c.vm.scene();
    const Entity e = self(c);
    const std::string_view name = text(c, 2, "the name");
    Entity found = kNullEntity;
    each(s, e, [&](Entity at) {
        if (at != e && s.name(at) == name) found = at;
        return found == kNullEntity;
    });
    pushEntity(c.vm, c.L, found);
    return 1;
}
int move(Call& c) {
    const Entity e = self(c);
    c.vm.scene().setPosition(e, c.vm.scene().transform(e).position + vector(c, 2, "the way"));
    return 0;
}
int rotate(Call& c) {
    const Entity e = self(c);
    const glm::vec3 axis = vector(c, 2, "the axis");
    if (!(glm::length(axis) > 1e-6f)) fail("the axis has no direction");
    const glm::quat turn = glm::angleAxis(number(c, 3, "the angle"), glm::normalize(axis));
    c.vm.scene().setRotation(e, glm::normalize(turn * c.vm.scene().transform(e).rotation));
    return 0;
}
int lookAt(Call& c) {
    const Entity e = self(c);
    const bool other = isObject(c.L, 2, c.vm.entityMeta);
    c.vm.scene().lookAt(e, other ? c.vm.scene().worldPosition(entity(c, 2, "the target")) : vector(c, 2, "the target"));
    return 0;
}
int distanceTo(Call& c) {
    const Scene& s = c.vm.scene();
    const Entity e = self(c);
    const bool other = isObject(c.L, 2, c.vm.entityMeta);
    lua_pushnumber(c.L, glm::distance(s.worldPosition(e), other ? s.worldPosition(entity(c, 2, "the target")) : vector(c, 2, "the target")));
    return 1;
}
int toWorld(Call& c) {
    const glm::mat4 m = c.vm.scene().worldMatrix(self(c));
    pushVector(c.vm, c.L, glm::vec3(m * glm::vec4(vector(c, 2, "the point"), 1.f)));
    return 1;
}
int toLocal(Call& c) {
    const glm::mat4 m = glm::inverse(c.vm.scene().worldMatrix(self(c)));
    pushVector(c.vm, c.L, glm::vec3(m * glm::vec4(vector(c, 2, "the point"), 1.f)));
    return 1;
}
int setMesh(Call& c) {
    const Entity e = self(c);
    if (missing(c, 2)) {
        c.vm.scene().removeMesh(e);
        return 0;
    }
    const MeshHandle mesh = named(c.vm.desc.mesh, "mesh", text(c, 2, "the mesh's name"));
    const MaterialHandle material = missing(c, 3) ? MaterialHandle{} : named(c.vm.desc.material, "material", text(c, 3, "the material's name"));
    c.vm.scene().setMesh(e, mesh, material);
    return 0;
}
int setMaterial(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    const MaterialHandle material = named(c.vm.desc.material, "material", text(c, 2, "the material's name"));
    if (!s.registry().all_of<MeshRenderer>(e)) fail("'{}' has no mesh", s.name(e));
    s.patch<MeshRenderer>(e, [&](MeshRenderer& m) { m.material = material; });
    return 0;
}

int setLight(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    if (missing(c, 2)) {
        s.removeLight(e);
        return 0;
    }
    const Light* old = s.registry().try_get<Light>(e);
    Light l = old ? *old : Light{};
    Options o(c, 2, false);
    static_assert(static_cast<int>(LightType::Directional) == 0 && static_cast<int>(LightType::Point) == 1 && static_cast<int>(LightType::Spot) == 2);
    o.choice("type", kLightNames, l.type);
    o.get("color", l.color);
    o.get("intensity", l.intensity);
    o.get("range", l.range);
    o.get("innerAngle", l.innerConeAngle);
    o.get("outerAngle", l.outerConeAngle);
    o.get("castShadows", l.castShadows);
    o.get("radius", l.sourceRadius);
    o.done();
    if (old) s.patch<Light>(e, [&](Light& at) { at = l; });
    else s.setLight(e, l);
    return 0;
}
int light(Call& c) {
    const Light* l = c.vm.scene().registry().try_get<Light>(self(c));
    if (!l) return 0;
    lua_newtable(c.L);
    setField(c.L, "type", kLightNames[static_cast<usize>(l->type)]);
    setField(c.vm, c.L, "color", l->color);
    setField(c.L, "intensity", static_cast<f64>(l->intensity));
    setField(c.L, "range", static_cast<f64>(l->range));
    setField(c.L, "innerAngle", static_cast<f64>(l->innerConeAngle));
    setField(c.L, "outerAngle", static_cast<f64>(l->outerConeAngle));
    setField(c.L, "castShadows", l->castShadows);
    setField(c.L, "radius", static_cast<f64>(l->sourceRadius));
    return 1;
}
int setCamera(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    const Camera* old = s.registry().try_get<Camera>(e);
    Camera k = old ? *old : Camera{};
    Options o(c, 2);
    o.get("fov", k.fovY);
    o.get("zNear", k.zNear);
    o.get("zFar", k.zFar);
    o.get("aperture", k.aperture);
    o.get("shutter", k.shutterSpeed);
    o.get("iso", k.iso);
    o.get("focus", k.focusDistance);
    o.done();
    if (!(k.fovY > 0.f && k.fovY < 3.14f)) fail("fov must be between 0 and pi (radians)");
    if (!(k.zNear > 0.f)) fail("zNear must be above 0");
    if (!(k.aperture > 0.f && k.shutterSpeed > 0.f && k.iso > 0.f && k.focusDistance > 0.f)) fail("aperture, shutter, iso and focus must be above 0");
    s.registry().emplace_or_replace<Camera>(e, k);
    return 0;
}

int setMorph(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = self(c);
    const f32 weight = number(c, 3, "the weight");
    const bool byName = lua_type(c.L, 2) == LUA_TSTRING;
    const std::string_view name = byName ? text(c, 2, "the target") : std::string_view{};
    if (!byName && !(lua_isinteger(c.L, 2) && lua_tointeger(c.L, 2) >= 1)) fail("the target must be a name or a number from 1");
    const usize index = byName ? 0 : static_cast<usize>(lua_tointeger(c.L, 2) - 1);
    bool found = false;
    each(s, e, [&](Entity at) { // a model's meshes are below its root
        const MeshRenderer* m = s.registry().try_get<MeshRenderer>(at);
        const MorphWeights* w = s.registry().try_get<MorphWeights>(at);
        if (!m || !w) return true;
        const auto targets = s.gpu().meshMorphTargets(m->mesh);
        for (usize k = 0; k < w->weights.size(); ++k) {
            if (byName ? !(k < targets.size() && targets[k].name == name) : k != index) continue;
            s.patch<MorphWeights>(at, [&](MorphWeights& mw) { mw.weights[k] = weight; });
            found = true;
        }
        return true;
    });
    if (!found) fail("'{}' has no morph target {}", s.name(e), describe(c, 2));
    return 0;
}

// -- Animation ----------------------------------------------------------------------------------

/// The Animator is on a model's root: also found from there.
Entity animated(Call& c) {
    const Entity e = self(c);
    if (!c.vm.scene().registry().all_of<Animator>(e)) fail("'{}' has no animations (use the entity spawn() returned)", c.vm.scene().name(e));
    return e;
}
int play(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = animated(c);
    const std::string clip(text(c, 2, "the animation"));
    AnimationPlay how;
    Options o(c, 3);
    o.get("fade", how.fade);
    o.get("loop", how.loop);
    o.get("speed", how.speed);
    o.get("weight", how.weight);
    o.get("time", how.time);
    o.get("layer", how.layer);
    o.get("stopAtEnd", how.stopAtEnd);
    o.get("matchPhase", how.matchPhase);
    o.get("restart", how.restart);
    o.done();
    const Animator& a = s.registry().get<Animator>(e);
    if (!a.find(clip)) {
        std::string all;
        for (const auto& k : a.clips) all += std::format("{}'{}'", all.empty() ? "" : ", ", k->name);
        fail("'{}' has no animation '{}' (it has: {})", s.name(e), clip, all);
    }
    (void)s.playAnimation(e, clip, how);
    return 0;
}
int stopPlaying(Call& c) {
    const Entity e = animated(c);
    const std::string clip(missing(c, 2) ? std::string_view{} : text(c, 2, "the animation"));
    lua_pushboolean(c.L, c.vm.scene().stopAnimation(e, clip, numberOr(c, 3, 0.2f, "the fade")));
    return 1;
}
int animations(Call& c) {
    const Animator* a = c.vm.scene().registry().try_get<Animator>(self(c));
    lua_newtable(c.L);
    if (!a) return 1;
    lua_Integer k = 0;
    for (const auto& clip : a->clips) {
        pushText(c.L, clip->name);
        lua_rawseti(c.L, -2, ++k);
    }
    return 1;
}
int animation(Call& c) {
    const Entity e = animated(c);
    const std::string clip(text(c, 2, "the animation"));
    const AnimationState* s = c.vm.scene().animation(e, clip);
    if (!s) return 0;
    lua_newtable(c.L);
    setField(c.L, "time", static_cast<f64>(s->time));
    setField(c.L, "duration", static_cast<f64>(s->clip ? s->clip->duration : 0.f));
    setField(c.L, "speed", static_cast<f64>(s->speed));
    setField(c.L, "weight", static_cast<f64>(s->weight));
    setField(c.L, "paused", s->paused);
    setField(c.L, "finished", s->finished());
    return 1;
}
int setAnimation(Call& c) {
    const Entity e = animated(c);
    const std::string clip(text(c, 2, "the animation"));
    AnimationState* s = c.vm.scene().animation(e, clip);
    if (!s) fail("'{}' is not playing", clip);
    AnimationState next = *s;
    Options o(c, 3, false);
    o.get("time", next.time);
    o.get("speed", next.speed);
    o.get("paused", next.paused);
    if (o.get("weight", next.weight)) next.targetWeight = next.weight, next.fadeRate = 0.f;
    o.done();
    *s = next;
    return 0;
}

int show(Call& c) {
    const Entity e = anyEntity(c, 1, "the entity");
    const Scene& s = c.vm.scene();
    lua_pushstring(c.L, s.valid(e) ? std::format("entity '{}' ({})", s.name(e), entt::to_integral(e)).c_str() : "entity (destroyed)");
    return 1;
}

/// Upvalues: methods, getters. A method first, then a value, then nil.
int indexEntity(lua_State* L) {
    lua_settop(L, 2);
    lua_pushvalue(L, 2);
    if (lua_rawget(L, lua_upvalueindex(1)) != LUA_TNIL) return 1;
    lua_pushvalue(L, 2);
    if (lua_rawget(L, lua_upvalueindex(2)) == LUA_TNIL) return 1;
    lua_pushvalue(L, 1);
    lua_call(L, 1, 1);
    return 1;
}
/// Upvalues: setters, getters.
int setEntityField(lua_State* L) {
    lua_settop(L, 3);
    lua_pushvalue(L, 2);
    if (lua_rawget(L, lua_upvalueindex(1)) == LUA_TNIL) {
        lua_pushvalue(L, 2);
        const bool known = lua_rawget(L, lua_upvalueindex(2)) != LUA_TNIL;
        const char* key = lua_type(L, 2) == LUA_TSTRING ? lua_tostring(L, 2) : "?";
        return luaL_error(L, known ? "an entity's '%s' can only be read" : "an entity has no field '%s' (keep your own data in a table with the entity as key)", key);
    }
    lua_pushvalue(L, 1);
    lua_pushvalue(L, 3);
    lua_call(L, 2, 0);
    return 0;
}

// -- iroha.world --------------------------------------------------------------------------------------

int wind(Call& c) {
    const Wind& w = c.vm.scene().settings.wind;
    lua_newtable(c.L);
    setField(c.L, "speed", static_cast<f64>(w.speed));
    setField(c.L, "direction", static_cast<f64>(w.direction));
    setField(c.L, "gusts", static_cast<f64>(w.gustStrength));
    setField(c.L, "gustSize", static_cast<f64>(w.gustSize));
    setField(c.L, "turbulence", static_cast<f64>(w.turbulence));
    return 1;
}
int setWind(Call& c) {
    Wind w = c.vm.scene().settings.wind;
    Options o(c, 1, false);
    o.get("speed", w.speed);
    o.get("direction", w.direction);
    o.get("gusts", w.gustStrength);
    o.get("gustSize", w.gustSize);
    o.get("turbulence", w.turbulence);
    o.done();
    if (w.speed < 0.f) fail("speed cannot be below 0");
    if (!(w.gustSize > 0.f)) fail("gustSize must be above 0");
    c.vm.scene().settings.wind = w;
    return 0;
}
int sky(Call& c) {
    const SceneEnvironment& e = c.vm.scene().settings.environment;
    lua_newtable(c.L);
    setField(c.vm, c.L, "zenith", e.zenithColor);
    setField(c.vm, c.L, "horizon", e.horizonColor);
    setField(c.vm, c.L, "ground", e.groundColor);
    setField(c.L, "intensity", static_cast<f64>(e.skyIntensity));
    setField(c.L, "ambient", static_cast<f64>(e.environmentIntensity));
    return 1;
}
int setSky(Call& c) {
    SceneEnvironment e = c.vm.scene().settings.environment;
    Options o(c, 1, false);
    o.get("zenith", e.zenithColor);
    o.get("horizon", e.horizonColor);
    o.get("ground", e.groundColor);
    o.get("intensity", e.skyIntensity);
    o.get("ambient", e.environmentIntensity);
    o.done();
    c.vm.scene().settings.environment = e;
    return 0;
}
int cloudDensity(Call& c) {
    lua_pushnumber(c.L, static_cast<f64>(c.vm.scene().gpu().cloudDensity(vector(c, 1, "the point"))));
    return 1;
}
int cloudSunlight(Call& c) {
    lua_pushnumber(c.L, static_cast<f64>(c.vm.scene().gpu().cloudSunlight(vector(c, 1, "the point"))));
    return 1;
}
int cloudTransmittance(Call& c) {
    lua_pushnumber(c.L, static_cast<f64>(c.vm.scene().gpu().cloudTransmittance(vector(c, 1, "the first point"), vector(c, 2, "the second point"))));
    return 1;
}
int waterDepth(Call& c) {
    lua_pushnumber(c.L, c.vm.desc.waterDepth(vector(c, 1, "the point")));
    return 1;
}

} // namespace

void pushEntityPart(lua_State* L, Vm& vm, const char* part) {
    lua_rawgeti(L, LUA_REGISTRYINDEX, vm.entityMeta);
    lua_getfield(L, -1, part);
    lua_remove(L, -2);
}

void installScene(lua_State* L, Vm& vm) {
    static constexpr Entry kMethods[] = {{"destroy", call<destroy>},
                                         {"children", call<children>},
                                         {"child", call<child>},
                                         {"move", call<move>},
                                         {"rotate", call<rotate>},
                                         {"lookAt", call<lookAt>},
                                         {"distanceTo", call<distanceTo>},
                                         {"toWorld", call<toWorld>},
                                         {"toLocal", call<toLocal>},
                                         {"setMesh", call<setMesh>},
                                         {"setMaterial", call<setMaterial>},
                                         {"setLight", call<setLight>},
                                         {"light", call<light>},
                                         {"setCamera", call<setCamera>},
                                         {"setMorph", call<setMorph>},
                                         {"play", call<play>},
                                         {"stop", call<stopPlaying>},
                                         {"animations", call<animations>},
                                         {"animation", call<animation>},
                                         {"setAnimation", call<setAnimation>}};
    static constexpr Entry kGetters[] = {{"valid", call<getValid>},
                                         {"id", call<getId>},
                                         {"name", call<getName>},
                                         {"position", call<getPosition>},
                                         {"rotation", call<getRotation>},
                                         {"angles", call<getAngles>},
                                         {"scale", call<getScale>},
                                         {"worldPosition", call<getWorldPosition>},
                                         {"worldRotation", call<getWorldRotation>},
                                         {"forward", call<getForward>},
                                         {"right", call<getRight>},
                                         {"up", call<getUp>},
                                         {"parent", call<getParent>},
                                         {"visible", call<getVisible>},
                                         {"castShadows", call<getCastShadows>},
                                         {"visibleToCamera", call<getVisibleToCamera>},
                                         {"visibleInReflections", call<getVisibleInReflections>}};
    static constexpr Entry kSetters[] = {{"name", call<setName>},
                                         {"position", call<setPosition>},
                                         {"rotation", call<setRotation>},
                                         {"angles", call<setAngles>},
                                         {"scale", call<setScale>},
                                         {"worldPosition", call<setWorldPosition>},
                                         {"parent", call<setParent>},
                                         {"visible", call<setVisible>},
                                         {"castShadows", call<setCastShadows>},
                                         {"visibleToCamera", call<setVisibleToCamera>},
                                         {"visibleInReflections", call<setVisibleInReflections>}};
    static constexpr Entry kMeta[] = {{"__tostring", call<show>}};

    lua_newtable(L); // the metatable
    const int meta = lua_gettop(L);
    lua_newtable(L);
    addFunctions(L, vm, kMethods);
    lua_newtable(L);
    addFunctions(L, vm, kGetters);
    lua_newtable(L);
    addFunctions(L, vm, kSetters);
    const int methods = meta + 1, getters = meta + 2, setters = meta + 3;
    lua_pushvalue(L, methods);
    lua_setfield(L, meta, "methods");
    lua_pushvalue(L, getters);
    lua_setfield(L, meta, "getters");
    lua_pushvalue(L, setters);
    lua_setfield(L, meta, "setters");
    lua_pushvalue(L, methods);
    lua_pushvalue(L, getters);
    lua_pushcclosure(L, indexEntity, 2);
    lua_setfield(L, meta, "__index");
    lua_pushvalue(L, setters);
    lua_pushvalue(L, getters);
    lua_pushcclosure(L, setEntityField, 2);
    lua_setfield(L, meta, "__newindex");
    // Scripts and the application may add methods of their own.
    lua_pushvalue(L, methods);
    lua_setfield(L, meta - 1, "Entity");
    lua_settop(L, meta);
    addFunctions(L, vm, kMeta);
    setField(L, "__name", std::string_view("entity"));
    setField(L, "__metatable", false);
    vm.entityMeta = luaL_ref(L, LUA_REGISTRYINDEX);

    lua_newtable(L); // the entities scripts hold, weakly
    lua_newtable(L);
    setField(L, "__mode", std::string_view("v"));
    lua_setmetatable(L, -2);
    vm.entities = luaL_ref(L, LUA_REGISTRYINDEX);

    static constexpr Entry kScene[] = {{"find", call<find>},     {"findAll", call<findAll>}, {"entity", call<byId>},
                                       {"roots", call<roots>},   {"create", call<create>},   {"spawn", call<spawn>},
                                       {"camera", call<activeCamera>}, {"setCamera", call<setActiveCamera>}};
    lua_newtable(L);
    addFunctions(L, vm, kScene);
    lua_setfield(L, -2, "scene");
}

void installWorld(lua_State* L, Vm& vm) {
    static constexpr Entry kWorld[] = {{"wind", call<wind>}, {"setWind", call<setWind>}, {"sky", call<sky>}, {"setSky", call<setSky>},
                                       {"cloudDensity", call<cloudDensity>}, {"cloudSunlight", call<cloudSunlight>}, {"cloudTransmittance", call<cloudTransmittance>}};
    static constexpr Entry kWater[] = {{"waterDepth", call<waterDepth>}};
    lua_newtable(L);
    addFunctions(L, vm, kWorld);
    if (vm.desc.waterDepth) addFunctions(L, vm, kWater);
    lua_setfield(L, -2, "world");
}

} // namespace iroha::script
