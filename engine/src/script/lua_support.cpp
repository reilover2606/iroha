#include "lua_support.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace iroha::script {

int raise(lua_State* L, const char* text) {
    lua_Debug d{};
    const char* name = lua_getstack(L, 0, &d) && lua_getinfo(L, "n", &d) ? d.name : nullptr;
    if (name && d.namewhat && *d.namewhat && std::string_view(d.namewhat) != "metamethod") return luaL_error(L, "%s: %s", name, text);
    return luaL_error(L, "%s", text);
}

void addFunctions(lua_State* L, Vm& vm, std::span<const Entry> entries) {
    for (const Entry& e : entries) {
        lua_rawgetp(L, LUA_REGISTRYINDEX, &vm); // the box
        lua_pushcclosure(L, e.function, 1);
        lua_setfield(L, -2, e.name);
    }
}

// -- Reading ----------------------------------------------------------------------------------

bool isObject(lua_State* L, int index, int metaRef) {
    if (!lua_isuserdata(L, index) || !lua_getmetatable(L, index)) return false;
    lua_rawgeti(L, LUA_REGISTRYINDEX, metaRef);
    const bool same = lua_rawequal(L, -1, -2) != 0;
    lua_pop(L, 2);
    return same;
}

std::string describe(Call& c, int index) {
    if (isObject(c.L, index, c.vm.entityMeta)) return "an entity";
    if (isObject(c.L, index, c.vm.vectorMeta)) return "a vector";
    if (isObject(c.L, index, c.vm.quatMeta)) return "a rotation";
    switch (lua_type(c.L, index)) {
        case LUA_TNONE: return "nothing";
        case LUA_TNIL: return "nil";
        case LUA_TSTRING: return std::format("'{}'", lua_tostring(c.L, index));
        case LUA_TNUMBER: return std::format("{}", lua_tonumber(c.L, index));
        default: return std::format("a {}", lua_typename(c.L, lua_type(c.L, index)));
    }
}

bool missing(Call& c, int index) { return lua_isnoneornil(c.L, index); }

namespace {

/// Push x, y, z (and w) of the argument, whatever it is. May raise errors: called protected.
int getComponents(lua_State* L) {
    lua_getfield(L, 1, "x");
    lua_getfield(L, 1, "y");
    lua_getfield(L, 1, "z");
    lua_getfield(L, 1, "w");
    return 4;
}

/// `count` numbers from a table or object. No errors.
bool components(lua_State* L, int index, int count, f32* out) {
    const int type = lua_type(L, index);
    if (type != LUA_TTABLE && type != LUA_TUSERDATA) return false;
    if (!lua_checkstack(L, 10)) return false;
    index = lua_absindex(L, index);
    const int top = lua_gettop(L);
    if (type == LUA_TTABLE && lua_rawgeti(L, index, 1) == LUA_TNUMBER) {
        for (int k = 1; k < count; ++k) lua_rawgeti(L, index, k + 1);
    } else {
        lua_settop(L, top);
        lua_pushcfunction(L, getComponents);
        lua_pushvalue(L, index);
        if (lua_pcall(L, 1, 4, 0) != LUA_OK) {
            lua_settop(L, top);
            return false;
        }
    }
    bool ok = true;
    for (int k = 0; k < count; ++k) {
        ok = ok && lua_type(L, top + 1 + k) == LUA_TNUMBER;
        out[k] = static_cast<f32>(lua_tonumber(L, top + 1 + k));
        ok = ok && std::isfinite(out[k]);
    }
    lua_settop(L, top);
    return ok;
}

} // namespace

bool readVector(Vm& vm, lua_State* L, int index, glm::vec3& out) {
    if (isObject(L, index, vm.vectorMeta)) {
        out = *static_cast<const glm::vec3*>(lua_touserdata(L, index));
        return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
    }
    return components(L, index, 3, &out.x);
}

bool readQuat(Vm& vm, lua_State* L, int index, glm::quat& out) {
    f32 v[4];
    if (isObject(L, index, vm.quatMeta)) {
        out = *static_cast<const glm::quat*>(lua_touserdata(L, index));
        return true;
    }
    if (!components(L, index, 4, v)) return false;
    const f32 length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
    if (!(length > 1e-6f) || !std::isfinite(length)) return false;
    out = glm::quat(v[3] / length, v[0] / length, v[1] / length, v[2] / length);
    return true;
}

f32 number(Call& c, int index, const char* what) {
    if (lua_type(c.L, index) != LUA_TNUMBER) fail("{} must be a number, not {}", what, describe(c, index));
    const f32 v = static_cast<f32>(lua_tonumber(c.L, index));
    if (!std::isfinite(v)) fail("{} must be a finite number", what);
    return v;
}
f32 numberOr(Call& c, int index, f32 otherwise, const char* what) { return missing(c, index) ? otherwise : number(c, index, what); }

bool boolean(Call& c, int index, const char* what) {
    if (!lua_isboolean(c.L, index)) fail("{} must be true or false, not {}", what, describe(c, index));
    return lua_toboolean(c.L, index) != 0;
}

std::string_view text(Call& c, int index, const char* what) {
    if (lua_type(c.L, index) != LUA_TSTRING) fail("{} must be a string, not {}", what, describe(c, index));
    size_t size = 0;
    const char* s = lua_tolstring(c.L, index, &size);
    return {s, size};
}

glm::vec3 vector(Call& c, int index, const char* what) {
    glm::vec3 v{0.f};
    if (!readVector(c.vm, c.L, index, v)) fail("{} must be a vector (x, y, z), not {}", what, describe(c, index));
    return v;
}

glm::quat quat(Call& c, int index, const char* what) {
    glm::quat q{1.f, 0.f, 0.f, 0.f};
    if (!readQuat(c.vm, c.L, index, q)) fail("{} must be a rotation (iroha.quat), not {}", what, describe(c, index));
    return q;
}

Entity anyEntity(Call& c, int index, const char* what) {
    if (!isObject(c.L, index, c.vm.entityMeta)) fail("{} must be an entity, not {}", what, describe(c, index));
    return *static_cast<const Entity*>(lua_touserdata(c.L, index));
}

Entity entity(Call& c, int index, const char* what) {
    const Entity e = anyEntity(c, index, what);
    if (!c.vm.scene().valid(e)) fail("{} no longer exists (see entity.valid)", what);
    return e;
}

void function(Call& c, int index, const char* what) {
    if (!lua_isfunction(c.L, index)) fail("{} must be a function, not {}", what, describe(c, index));
}

Options::Options(Call& c, int index, bool optional) : c_(c) {
    if (optional && missing(c, index)) return;
    if (!lua_istable(c.L, index)) fail("the options must be a table, not {}", describe(c, index));
    index_ = lua_absindex(c.L, index);
}

bool Options::field(const char* name) {
    asked_.emplace_back(name);
    if (index_ == 0) return false;
    if (!lua_checkstack(c_.L, 8)) fail("too much on the stack");
    lua_pushstring(c_.L, name);
    if (lua_rawget(c_.L, index_) != LUA_TNIL) return true;
    lua_pop(c_.L, 1);
    return false;
}

void Options::done() {
    if (index_ == 0) return;
    lua_pushnil(c_.L);
    while (lua_next(c_.L, index_)) {
        lua_pop(c_.L, 1);
        // Never lua_tostring a number key: it would confuse lua_next.
        if (lua_type(c_.L, -1) != LUA_TSTRING) fail("the options must have names, like {{radius = 2}}");
        const std::string_view key = lua_tostring(c_.L, -1);
        if (std::ranges::find(asked_, key) != asked_.end()) continue;
        std::string known;
        for (const std::string_view a : asked_) known += std::format("{}{}", known.empty() ? "" : ", ", a);
        fail("there is no option '{}' (there are: {})", key, known);
    }
}

void Options::read(const char* name, f32& out) { out = number(c_, -1, name); }
void Options::read(const char* name, bool& out) { out = boolean(c_, -1, name); }
void Options::read(const char* name, u32& out) {
    const f32 v = number(c_, -1, name);
    if (v < 0.f || v > 4.0e9f || v != std::floor(v)) fail("{} must be a whole number from 0", name);
    out = static_cast<u32>(lua_tonumber(c_.L, -1));
}
void Options::read(const char* name, u8& out) {
    u32 v = 0;
    read(name, v);
    if (v > 255) fail("{} is too large", name);
    out = static_cast<u8>(v);
}
void Options::read(const char* name, i32& out) {
    const f32 v = number(c_, -1, name);
    if (std::abs(v) > 2.0e9f || v != std::floor(v)) fail("{} must be a whole number", name);
    out = static_cast<i32>(v);
}
void Options::read(const char* name, std::string& out) { out = text(c_, -1, name); }
void Options::read(const char* name, glm::vec3& out) { out = vector(c_, -1, name); }
void Options::read(const char* name, glm::quat& out) { out = quat(c_, -1, name); }
void Options::read(const char* name, Entity& out) { out = entity(c_, -1, name); }

void Options::failChoice(const char* name, std::span<const std::string_view> names, std::string_view value) {
    std::string all;
    for (const std::string_view n : names) all += std::format("{}'{}'", all.empty() ? "" : ", ", n);
    fail("{} cannot be '{}' (it can be: {})", name, value, all);
}

// -- Writing ----------------------------------------------------------------------------------

void pushVector(Vm& vm, lua_State* L, const glm::vec3& v) {
    if (vm.desc.pushVector) vm.desc.pushVector(L, v);
    else pushObject(L, v, vm.vectorMeta);
}
void pushQuat(Vm& vm, lua_State* L, const glm::quat& q) { pushObject(L, q, vm.quatMeta); }

void pushEntity(Vm& vm, lua_State* L, Entity entity) {
    if (entity == kNullEntity) {
        lua_pushnil(L);
        return;
    }
    // One value per entity, as long as somebody holds it: it can be a key in tables.
    const auto id = static_cast<lua_Integer>(entt::to_integral(entity));
    lua_rawgeti(L, LUA_REGISTRYINDEX, vm.entities);
    if (lua_rawgeti(L, -1, id) == LUA_TNIL) {
        lua_pop(L, 1);
        pushObject(L, entity, vm.entityMeta);
        lua_pushvalue(L, -1);
        lua_rawseti(L, -3, id);
    }
    lua_remove(L, -2);
}

void pushText(lua_State* L, std::string_view s) { lua_pushlstring(L, s.data(), s.size()); }
void pushVoice(Vm& vm, lua_State* L, VoiceHandle voice) { pushObject(L, voice, vm.voiceMeta); }
void pushJoint(Vm& vm, lua_State* L, u32 id) { pushObject(L, id, vm.jointMeta); }
void pushCallback(Vm& vm, lua_State* L, const CallbackPtr& callback) { pushObject(L, callback->id, vm.callbackMeta); }

void setField(lua_State* L, const char* name, f64 value) {
    lua_pushnumber(L, value);
    lua_setfield(L, -2, name);
}
void setField(lua_State* L, const char* name, bool value) {
    lua_pushboolean(L, value);
    lua_setfield(L, -2, name);
}
void setField(lua_State* L, const char* name, std::string_view value) {
    pushText(L, value);
    lua_setfield(L, -2, name);
}
void setField(Vm& vm, lua_State* L, const char* name, const glm::vec3& value) {
    pushVector(vm, L, value);
    lua_setfield(L, -2, name);
}
void setField(Vm& vm, lua_State* L, const char* name, Entity value) {
    pushEntity(vm, L, value);
    lua_setfield(L, -2, name);
}

// -- Callbacks ----------------------------------------------------------------------------------

CallbackPtr Vm::keep(lua_State* L, int index) {
    auto c = std::make_shared<Callback>();
    c->id = nextId++;
    lua_pushvalue(L, index);
    c->ref = luaL_ref(L, LUA_REGISTRYINDEX);
    callbacks.emplace(c->id, c);
    return c;
}

void Vm::drop(const CallbackPtr& c) {
    if (c->removed) return;
    c->removed = true;
    if (main) luaL_unref(main, LUA_REGISTRYINDEX, c->ref);
    callbacks.erase(c->id);
}

void Vm::listen(LuaEvent event, Entity entity, const CallbackPtr& callback) {
    auto& list = listeners[eventKey(event, entity)];
    std::erase_if(list, [](const CallbackPtr& c) { return c->removed; });
    list.push_back(callback);
}

namespace {

int withTraceback(lua_State* L) {
    const char* message = lua_tostring(L, 1);
    if (!message) message = luaL_tolstring(L, 1, nullptr);
    luaL_traceback(L, L, message, 1);
    return 1;
}

} // namespace

void Vm::run(const CallbackPtr& callback, int args) {
    const int at = lua_gettop(main) - args; // the function
    lua_pushcfunction(main, withTraceback);
    lua_insert(main, at);
    if (lua_pcall(main, args, 0, at) != LUA_OK) {
        size_t size = 0;
        const char* message = lua_tolstring(main, -1, &size);
        const std::string copy = message ? std::string(message, size) : std::string("an error without a message");
        lua_settop(main, at - 1);
        error(callback, copy);
        return;
    }
    lua_settop(main, at - 1);
}

void Vm::error(const CallbackPtr& callback, std::string_view message) {
    constexpr u32 kMost = 10;
    if (callback->lastError == message || callback->errors == kMost) return;
    callback->lastError = message;
    const std::string last = ++callback->errors == kMost ? std::format("{}\n(no more is said of this function's errors)", message) : std::string(message);
    if (desc.onError) desc.onError(last);
    else log::error("Lua: {}", last);
}

} // namespace iroha::script
