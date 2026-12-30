#pragma once

// Shared by the lua_*.cpp files: how C++ and Lua meet.
//
// Lua reports errors with longjmp, which skips C++ destructors. So the engine's functions throw a
// ScriptError instead, and `call` turns it into a Lua error once everything is cleaned up. Inside
// them, use only Lua functions that cannot raise errors (raw access, no metamethods).

#include "iroha/core/log.hpp"
#include "iroha/platform/input.hpp"
#include "iroha/scene/animation.hpp"
#include "iroha/scene/scene.hpp"
#include "iroha/script/lua_api.hpp"

#include <lua.hpp>

#include <concepts>
#include <cstdio>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace iroha::script {

struct ScriptError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
template <class... Args>
[[noreturn]] void fail(std::format_string<Args...> fmt, Args&&... args) {
    throw ScriptError(std::format(fmt, std::forward<Args>(args)...));
}

enum class LuaEvent : u8 { Update, FixedUpdate, Touch, TouchEnd, AnimationEnd, Destroy, Break, Damage, Rail };

/// A Lua function that waits for something.
struct Callback {
    u32 id = 0;
    int ref = LUA_NOREF;
    bool removed = false;
    std::string lastError; ///< reported once, not every frame
    u32 errors = 0;        ///< different ones
};
using CallbackPtr = std::shared_ptr<Callback>;

struct Timer {
    CallbackPtr callback;
    f64 due = 0.0;
    f64 period = -1.0; ///< < 0: once
};

struct PlayingSound {
    CallbackPtr callback;
    VoiceHandle voice;
    std::shared_ptr<bool> finished;
};

/// A non-looping clip of an entity someone waits for.
struct WatchedClip {
    const AnimationClip* clip = nullptr;
    std::string name;
    f32 left = 0.f; ///< seconds to its end
    bool told = false, seen = false, ending = false;
};

struct ScriptJoint {
    JointDesc desc;                   ///< a and b are filled in once the bodies are there
    Entity a = kNullEntity, b = kNullEntity;
    JointHandle joint;
    bool made = false, gone = false;
    std::optional<std::pair<f32, f32>> speed, target; ///< motor settings from before it was made
};

/// A push for a body the next physics step makes.
struct PendingPush {
    Entity entity = kNullEntity;
    glm::vec3 impulse{0.f};
    std::optional<glm::vec3> point;
};

struct Vm {
    LuaApiDesc desc;
    lua_State* main = nullptr; ///< null once the state is closed
    Vm** box = nullptr;        ///< what the functions hold; in Lua's memory

    // Registry references.
    int table = LUA_NOREF, vectorMeta = LUA_NOREF, quatMeta = LUA_NOREF, entityMeta = LUA_NOREF;
    int voiceMeta = LUA_NOREF, jointMeta = LUA_NOREF, callbackMeta = LUA_NOREF, entities = LUA_NOREF;

    f64 time = 0.0;
    f32 delta = 0.f;
    u32 nextId = 1;
    std::unordered_map<u64, std::vector<CallbackPtr>> listeners; ///< by event and entity
    std::unordered_map<u32, CallbackPtr> callbacks;              ///< all that wait, by id
    std::vector<Timer> timers;
    std::vector<PlayingSound> sounds;
    std::unordered_map<Entity, std::vector<WatchedClip>> watched;
    std::unordered_map<u32, ScriptJoint> joints;
    std::vector<PendingPush> pushes;

    [[nodiscard]] Scene& scene() const {
        if (!desc.scene) fail("there is no scene");
        return *desc.scene;
    }
    [[nodiscard]] Physics* physicsOrNull() const { return desc.scene && desc.physics ? desc.scene->physics() : nullptr; }
    [[nodiscard]] Physics& physics() const {
        if (Physics* p = physicsOrNull()) return *p;
        fail("the scene has no physics");
    }

    CallbackPtr keep(lua_State* L, int index);
    void drop(const CallbackPtr& callback);
    void listen(LuaEvent event, Entity entity, const CallbackPtr& callback);
    /// Run the function under `args` values on the main thread's stack; report its error.
    void run(const CallbackPtr& callback, int args);
    /// Tell every listener. `push(L)` pushes the arguments and returns their number.
    template <class Push>
    void emit(LuaEvent event, Entity entity, Push&& push);
    void error(const CallbackPtr& callback, std::string_view message);
};

[[nodiscard]] inline u64 eventKey(LuaEvent event, Entity entity) {
    return (static_cast<u64>(event) << 32) | static_cast<u32>(entt::to_integral(entity));
}

template <class Push>
void Vm::emit(LuaEvent event, Entity entity, Push&& push) {
    const auto it = listeners.find(eventKey(event, entity));
    if (it == listeners.end()) return;
    const std::vector<CallbackPtr> all = it->second; // they may add and remove some
    for (const CallbackPtr& c : all) {
        if (c->removed || !main || !lua_checkstack(main, 16)) continue;
        lua_rawgeti(main, LUA_REGISTRYINDEX, c->ref);
        run(c, push(main));
    }
}

/// The arguments of a call.
struct Call {
    lua_State* L;
    Vm& vm;
    [[nodiscard]] int count() const { return lua_gettop(L); }
};
using Function = int (*)(Call&);

/// Raise `text` as an error at the script's line. Nothing of C++ may be alive here.
int raise(lua_State* L, const char* text);

template <Function F>
int call(lua_State* L) {
    char text[600];
    {
        Vm** box = static_cast<Vm**>(lua_touserdata(L, lua_upvalueindex(1)));
        if (!box || !*box) {
            std::snprintf(text, sizeof text, "the engine is gone");
        } else {
            try {
                Call c{L, **box};
                return F(c);
            } catch (const std::exception& e) { // not `...`: a Lua built as C++ throws its own
                std::snprintf(text, sizeof text, "%s", e.what());
            }
        }
    }
    return raise(L, text);
}

struct Entry {
    const char* name;
    lua_CFunction function;
};
/// Add functions to the table on top of the stack.
void addFunctions(lua_State* L, Vm& vm, std::span<const Entry> entries);

// -- Reading ----------------------------------------------------------------------------------

/// "a number", "nil", "an entity" ...
[[nodiscard]] std::string describe(Call& c, int index);
[[nodiscard]] bool isObject(lua_State* L, int index, int metaRef);

[[nodiscard]] bool readVector(Vm& vm, lua_State* L, int index, glm::vec3& out);
[[nodiscard]] bool readQuat(Vm& vm, lua_State* L, int index, glm::quat& out);

[[nodiscard]] f32 number(Call& c, int index, const char* what);
[[nodiscard]] f32 numberOr(Call& c, int index, f32 otherwise, const char* what);
[[nodiscard]] bool boolean(Call& c, int index, const char* what);
[[nodiscard]] std::string_view text(Call& c, int index, const char* what); ///< valid while the value is on the stack
[[nodiscard]] glm::vec3 vector(Call& c, int index, const char* what);
[[nodiscard]] glm::quat quat(Call& c, int index, const char* what);
/// A living entity.
[[nodiscard]] Entity entity(Call& c, int index, const char* what);
/// Also a destroyed one.
[[nodiscard]] Entity anyEntity(Call& c, int index, const char* what);
void function(Call& c, int index, const char* what);
[[nodiscard]] bool missing(Call& c, int index); ///< none or nil

/// The fields of a table like {radius = 2, color = {1, 0, 0}}. Names nobody asked for are an error, so
/// that typing mistakes show.
class Options {
public:
    Options(Call& c, int index, bool optional = true);

    template <class T>
    bool get(const char* name, T& out) {
        if (!field(name)) return false;
        read(name, out);
        lua_pop(c_.L, 1);
        return true;
    }
    template <class T>
    bool get(const char* name, std::optional<T>& out) {
        T value{};
        if (!get(name, value)) return false;
        out = value;
        return true;
    }
    /// One of `names`; the enum's value is its place among them.
    template <class E>
    bool choice(const char* name, std::span<const std::string_view> names, E& out) {
        std::string value;
        if (!get(name, value)) return false;
        for (usize k = 0; k < names.size(); ++k) {
            if (names[k] == value) {
                out = static_cast<E>(k);
                return true;
            }
        }
        failChoice(name, names, value);
    }
    /// Push the field's value, or nothing and return false.
    bool field(const char* name);
    void done();
    [[nodiscard]] Call& call() { return c_; }

private:
    void read(const char* name, f32& out);
    void read(const char* name, bool& out);
    void read(const char* name, u32& out);
    void read(const char* name, u8& out);
    void read(const char* name, i32& out);
    void read(const char* name, std::string& out);
    void read(const char* name, glm::vec3& out);
    void read(const char* name, glm::quat& out);
    void read(const char* name, Entity& out);
    [[noreturn]] static void failChoice(const char* name, std::span<const std::string_view> names, std::string_view value);

    Call& c_;
    int index_ = 0; ///< 0 = no table
    std::vector<std::string_view> asked_;
};

/// What the application calls by this name.
template <class Handle>
Handle named(const std::function<Handle(std::string_view)>& find, std::string_view kind, std::string_view name) {
    if (!find) fail("this application gives scripts no {}s", kind);
    const Handle h = find(name);
    if (!h.valid()) fail("there is no {} '{}'", kind, name);
    return h;
}

/// position, rotation or angles, scale.
void readPlace(Options& o, Transform& t);

inline constexpr std::string_view kSurfaceNames[] = {"grass", "dirt", "sand", "gravel", "stone", "wood", "metal", "snow", "water"};
inline constexpr std::string_view kBusNames[] = {"effects", "music", "ambience", "speech", "interface"};

// -- Writing ----------------------------------------------------------------------------------

void pushVector(Vm& vm, lua_State* L, const glm::vec3& v);
void pushQuat(Vm& vm, lua_State* L, const glm::quat& q);
void pushEntity(Vm& vm, lua_State* L, Entity entity);
void pushText(lua_State* L, std::string_view s);
void pushVoice(Vm& vm, lua_State* L, VoiceHandle voice);
void pushJoint(Vm& vm, lua_State* L, u32 id);
/// What on(), after() and every() return.
void pushCallback(Vm& vm, lua_State* L, const CallbackPtr& callback);
/// The table on top of the stack gets field `name`.
void setField(lua_State* L, const char* name, f64 value);
void setField(lua_State* L, const char* name, bool value);
void setField(lua_State* L, const char* name, std::string_view value);
void setField(Vm& vm, lua_State* L, const char* name, const glm::vec3& value);
void setField(Vm& vm, lua_State* L, const char* name, Entity value);
/// A userdata of T with the metatable.
template <class T>
void pushObject(lua_State* L, const T& value, int metaRef) {
    static_assert(std::is_trivially_copyable_v<T>);
    new (lua_newuserdatauv(L, sizeof(T), 0)) T(value);
    lua_rawgeti(L, LUA_REGISTRYINDEX, metaRef);
    lua_setmetatable(L, -2);
}

// -- The parts: each adds to the `iroha` table on top of the stack -----------------------------

void installMath(lua_State* L, Vm& vm);
void installScene(lua_State* L, Vm& vm);   ///< and entities
void installPhysics(lua_State* L, Vm& vm); ///< and what entities do with it: after installScene
void installCloth(lua_State* L, Vm& vm);   ///< likewise
void installRail(lua_State* L, Vm& vm);    ///< likewise
void installSound(lua_State* L, Vm& vm);   ///< likewise
void installInput(lua_State* L, Vm& vm);
void installWorld(lua_State* L, Vm& vm);
void installEvents(lua_State* L, Vm& vm);  ///< on, after, every, time, log

/// Push the methods, getters or setters of entities ("methods", "getters", "setters").
void pushEntityPart(lua_State* L, Vm& vm, const char* part);

/// Make what waited for the bodies (joints, pushes), and see which joints broke.
void updatePhysics(Vm& vm);
/// Tell what happened on the rails.
void updateRail(Vm& vm);

} // namespace iroha::script
