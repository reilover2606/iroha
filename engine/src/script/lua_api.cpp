// LuaApi: setting up and taking down, events and timers.

#include "lua_support.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace iroha {

using namespace script;

struct LuaApi::Impl : script::Vm {};

namespace script {
namespace {

// -- Events -----------------------------------------------------------------------------------------

struct EventName {
    std::string_view name;
    LuaEvent event;
    bool global, entity;
};
constexpr EventName kEvents[] = {{"update", LuaEvent::Update, true, false},       {"fixedUpdate", LuaEvent::FixedUpdate, true, false},
                                 {"touch", LuaEvent::Touch, true, true},          {"touchEnd", LuaEvent::TouchEnd, true, true},
                                 {"animationEnd", LuaEvent::AnimationEnd, false, true}, {"destroy", LuaEvent::Destroy, false, true},
                                 {"damage", LuaEvent::Damage, true, true},           {"rail", LuaEvent::Rail, true, true}};

LuaEvent eventNamed(std::string_view name, bool entity) {
    std::string all;
    for (const EventName& e : kEvents) {
        if (!(entity ? e.entity : e.global)) continue;
        if (e.name == name) return e.event;
        all += std::format("{}'{}'", all.empty() ? "" : ", ", e.name);
    }
    fail("there is no event '{}' {} (there are: {})", name, entity ? "of an entity" : "here", all);
}

int on(Call& c) {
    const LuaEvent event = eventNamed(text(c, 1, "the event"), false);
    function(c, 2, "what to do");
    const CallbackPtr cb = c.vm.keep(c.L, 2);
    c.vm.listen(event, kNullEntity, cb);
    pushCallback(c.vm, c.L, cb);
    return 1;
}
int entityOn(Call& c) {
    const Entity e = entity(c, 1, "the entity");
    const LuaEvent event = eventNamed(text(c, 2, "the event"), true);
    function(c, 3, "what to do");
    const CallbackPtr cb = c.vm.keep(c.L, 3);
    c.vm.listen(event, e, cb);
    pushCallback(c.vm, c.L, cb);
    return 1;
}

int addTimer(Call& c, bool again) {
    const f32 seconds = number(c, 1, "the seconds");
    if (seconds < 0.f) fail("the seconds cannot be below 0");
    function(c, 2, "what to do");
    const CallbackPtr cb = c.vm.keep(c.L, 2);
    c.vm.timers.push_back({cb, c.vm.time + seconds, again ? static_cast<f64>(seconds) : -1.0});
    pushCallback(c.vm, c.L, cb);
    return 1;
}
int after(Call& c) { return addTimer(c, false); }
int every(Call& c) { return addTimer(c, true); }

int removeCallback(Call& c) {
    if (!isObject(c.L, 1, c.vm.callbackMeta)) fail("this must be what on, after or every returned, not {}", describe(c, 1));
    const auto it = c.vm.callbacks.find(*static_cast<const u32*>(lua_touserdata(c.L, 1)));
    if (it != c.vm.callbacks.end()) c.vm.drop(CallbackPtr(it->second));
    return 0;
}
int callbackActive(Call& c) {
    if (!isObject(c.L, 1, c.vm.callbackMeta)) fail("this must be what on, after or every returned, not {}", describe(c, 1));
    lua_pushboolean(c.L, c.vm.callbacks.contains(*static_cast<const u32*>(lua_touserdata(c.L, 1))));
    return 1;
}

int time(Call& c) {
    lua_pushnumber(c.L, c.vm.time);
    return 1;
}
int delta(Call& c) {
    lua_pushnumber(c.L, c.vm.delta);
    return 1;
}

// -- The log ----------------------------------------------------------------------------------------

template <LogLevel Level>
int write(Call& c) {
    size_t size = 0;
    const char* s = lua_tolstring(c.L, 1, &size);
    log::write(Level, std::string_view(s, size));
    return 0;
}
/// Join the arguments like print, which may run __tostring and so raise errors; then write.
template <LogLevel Level>
int logAll(lua_State* L) {
    if (!log::enabled(Level)) return 0;
    const int n = lua_gettop(L);
    luaL_Buffer b;
    luaL_buffinit(L, &b);
    for (int k = 1; k <= n; ++k) {
        if (k > 1) luaL_addlstring(&b, " ", 1);
        luaL_tolstring(L, k, nullptr);
        luaL_addvalue(&b);
    }
    luaL_pushresult(&b);
    lua_replace(L, 1);
    if (n == 0) lua_settop(L, 0), lua_pushliteral(L, "");
    return call<write<Level>>(L);
}

/// The state is closing, before us.
int closeBox(lua_State* L) {
    Vm** box = static_cast<Vm**>(lua_touserdata(L, 1));
    if (box && *box) {
        (*box)->main = nullptr;
        (*box)->box = nullptr;
        *box = nullptr;
    }
    return 0;
}

int kInstalled = 0; ///< its address: the registry key of the state's LuaApi

/// Called protected, with the Vm as a light userdata.
int install(lua_State* L) {
    Vm& vm = *static_cast<Vm*>(lua_touserdata(L, 1));
    lua_settop(L, 0);
    lua_rawgeti(L, LUA_REGISTRYINDEX, LUA_RIDX_MAINTHREAD);
    vm.main = lua_tothread(L, -1);
    lua_settop(L, 0);

    // The box all functions hold: emptied when either side goes.
    Vm** box = static_cast<Vm**>(lua_newuserdatauv(L, sizeof(Vm*), 0));
    *box = &vm;
    lua_newtable(L);
    lua_pushcfunction(L, closeBox);
    lua_setfield(L, -2, "__gc");
    lua_setmetatable(L, -2);
    vm.box = box;
    lua_rawsetp(L, LUA_REGISTRYINDEX, &vm);
    lua_pushboolean(L, 1);
    lua_rawsetp(L, LUA_REGISTRYINDEX, &kInstalled);

    lua_newtable(L); // iroha
    installMath(L, vm);
    installEvents(L, vm);
    if (vm.desc.scene) {
        installScene(L, vm);
        static constexpr Entry kOn[] = {{"on", call<entityOn>}};
        pushEntityPart(L, vm, "methods");
        addFunctions(L, vm, kOn);
        lua_pop(L, 1);
        if (vm.desc.physics) installPhysics(L, vm);
        if (vm.desc.physics) installCloth(L, vm);
        if (vm.desc.physics) installRail(L, vm);
        if (vm.desc.world) installWorld(L, vm);
    }
    if (vm.desc.audio) installSound(L, vm);
    if (vm.desc.input) installInput(L, vm);
    lua_pushvalue(L, -1);
    vm.table = luaL_ref(L, LUA_REGISTRYINDEX);
    if (!vm.desc.global.empty()) lua_setglobal(L, vm.desc.global.c_str());
    return 0;
}

/// Protected, as the above.
int uninstall(lua_State* L) {
    Vm& vm = *static_cast<Vm*>(lua_touserdata(L, 1));
    for (const auto& [id, cb] : vm.callbacks) luaL_unref(L, LUA_REGISTRYINDEX, cb->ref);
    for (const int ref : {vm.table, vm.vectorMeta, vm.quatMeta, vm.entityMeta, vm.voiceMeta, vm.jointMeta, vm.callbackMeta, vm.entities}) {
        luaL_unref(L, LUA_REGISTRYINDEX, ref);
    }
    lua_pushnil(L);
    lua_rawsetp(L, LUA_REGISTRYINDEX, &vm);
    lua_pushnil(L);
    lua_rawsetp(L, LUA_REGISTRYINDEX, &kInstalled);
    return 0;
}

/// Non-looping clips that reached their end, of the entities someone listens to.
void watchAnimations(Vm& vm) {
    Scene& s = *vm.desc.scene;
    struct Ended {
        Entity entity;
        std::string clip;
    };
    std::vector<Ended> ended;
    std::vector<Entity> wanted;
    for (const auto& [key, list] : vm.listeners) {
        const Entity e = static_cast<Entity>(static_cast<u32>(key));
        if (static_cast<LuaEvent>(key >> 32) == LuaEvent::AnimationEnd && !list.empty() && s.valid(e)) wanted.push_back(e);
    }
    std::erase_if(vm.watched, [&](const auto& w) { return std::ranges::find(wanted, w.first) == wanted.end(); });
    for (const Entity e : wanted) {
        std::vector<WatchedClip>& clips = vm.watched[e];
        for (WatchedClip& w : clips) w.seen = false;
        if (const Animator* a = s.registry().try_get<Animator>(e)) {
            for (const AnimationState& st : a->states) {
                if (!st.clip || st.loop) continue;
                auto w = std::ranges::find(clips, st.clip.get(), &WatchedClip::clip);
                if (w == clips.end()) w = clips.insert(clips.end(), WatchedClip{.clip = st.clip.get(), .name = st.clip->name});
                const f32 speed = std::abs(st.speed * a->speed);
                w->seen = true;
                w->left = (st.speed < 0.f ? st.time : st.clip->duration - st.time) / std::max(speed, 1e-6f);
                w->ending = st.stopping && st.endFade >= 0.f;
                if (!st.finished()) w->told = false;
                else if (!std::exchange(w->told, true)) ended.push_back({e, w->name});
            }
        }
        // With stopAtEnd the state is gone as soon as it ends: this one had come to its end.
        for (const WatchedClip& w : clips) {
            if (!w.seen && !w.told && w.ending && w.left <= 2.f * vm.delta + 1e-3f) ended.push_back({e, w.name});
        }
        std::erase_if(clips, [](const WatchedClip& w) { return !w.seen; });
    }
    for (const Ended& x : ended) {
        vm.emit(LuaEvent::AnimationEnd, x.entity, [&](lua_State* L) {
            pushText(L, x.clip);
            return 1;
        });
    }
}

/// Listeners of entities that are gone: tell those for "destroy", forget the rest.
void sweepEntities(Vm& vm) {
    std::vector<u64> dead;
    for (auto it = vm.listeners.begin(); it != vm.listeners.end();) {
        std::erase_if(it->second, [](const CallbackPtr& c) { return c->removed; });
        const auto event = static_cast<LuaEvent>(it->first >> 32);
        const Entity e = static_cast<Entity>(static_cast<u32>(it->first));
        if (it->second.empty()) {
            it = vm.listeners.erase(it);
            continue;
        }
        if (e != kNullEntity && event != LuaEvent::Break && vm.desc.scene && !vm.desc.scene->valid(e)) dead.push_back(it->first);
        ++it;
    }
    for (const u64 key : dead) {
        const Entity e = static_cast<Entity>(static_cast<u32>(key));
        if (static_cast<LuaEvent>(key >> 32) == LuaEvent::Destroy) {
            vm.emit(LuaEvent::Destroy, e, [&](lua_State* L) {
                pushEntity(vm, L, e);
                return 1;
            });
        }
        const auto it = vm.listeners.find(key);
        if (it == vm.listeners.end()) continue;
        const std::vector<CallbackPtr> all = std::move(it->second);
        vm.listeners.erase(it);
        for (const CallbackPtr& cb : all) vm.drop(cb);
    }
}

void runTimers(Vm& vm) {
    // In the order they are due. Those set meanwhile wait for the next frame.
    std::vector<Timer> due;
    std::erase_if(vm.timers, [&](const Timer& t) {
        if (t.callback->removed) return true;
        if (t.due > vm.time) return false;
        due.push_back(t);
        return true;
    });
    std::ranges::stable_sort(due, {}, &Timer::due);
    for (Timer& t : due) {
        if (t.callback->removed || !vm.main) continue;
        if (t.period >= 0.0) { // back before it runs, so that it can remove itself
            Timer next = t;
            next.due = std::max(t.due + t.period, vm.time - t.period); // after a long pause: not a burst
            vm.timers.push_back(next);
        }
        lua_rawgeti(vm.main, LUA_REGISTRYINDEX, t.callback->ref);
        vm.run(t.callback, 0);
        if (t.period < 0.0) vm.drop(t.callback);
    }
}

void finishSounds(Vm& vm) {
    std::vector<PlayingSound> done;
    std::erase_if(vm.sounds, [&](const PlayingSound& p) {
        if (!*p.finished && vm.desc.audio->playing(p.voice)) return false;
        done.push_back(p);
        return true;
    });
    for (const PlayingSound& p : done) {
        if (*p.finished && !p.callback->removed && vm.main) {
            lua_rawgeti(vm.main, LUA_REGISTRYINDEX, p.callback->ref);
            vm.run(p.callback, 0);
        }
        vm.drop(p.callback);
    }
}

} // namespace

void installEvents(lua_State* L, Vm& vm) {
    static constexpr Entry kCallback[] = {{"remove", call<removeCallback>}, {"active", call<callbackActive>}};
    lua_newtable(L);
    lua_newtable(L);
    addFunctions(L, vm, kCallback);
    lua_setfield(L, -2, "__index");
    setField(L, "__name", std::string_view("callback"));
    setField(L, "__metatable", false);
    vm.callbackMeta = luaL_ref(L, LUA_REGISTRYINDEX);

    static constexpr Entry kFunctions[] = {{"on", call<on>},     {"after", call<after>}, {"every", call<every>},
                                           {"time", call<time>}, {"delta", call<delta>}};
    addFunctions(L, vm, kFunctions);
    static constexpr Entry kLog[] = {{"debug", logAll<LogLevel::Debug>},
                                     {"info", logAll<LogLevel::Info>},
                                     {"warn", logAll<LogLevel::Warn>},
                                     {"error", logAll<LogLevel::Error>}};
    lua_newtable(L);
    addFunctions(L, vm, kLog);
    lua_setfield(L, -2, "log");
}

} // namespace script

// -- LuaApi -------------------------------------------------------------------------------------------

LuaApi::LuaApi(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Expected<std::unique_ptr<LuaApi>> LuaApi::install(lua_State* L, LuaApiDesc desc) {
    if (!L) return makeError(ErrorCode::InvalidArgument, "LuaApi: no Lua state");
    if (const auto version = static_cast<int>(lua_version(L)); version != LUA_VERSION_NUM) {
        return makeError(ErrorCode::Unsupported, "LuaApi: made for Lua {}.{}, but the state is of Lua {}.{}", LUA_VERSION_NUM / 100, LUA_VERSION_NUM % 100,
                         version / 100, version % 100);
    }
    if (!lua_checkstack(L, 40)) return makeError(ErrorCode::OutOfMemory, "LuaApi: the Lua stack is full");
    const bool taken = lua_rawgetp(L, LUA_REGISTRYINDEX, &script::kInstalled) != LUA_TNIL;
    lua_pop(L, 1);
    if (taken) return makeError(ErrorCode::InvalidArgument, "LuaApi: this Lua state has one already");

    auto impl = std::make_unique<Impl>();
    impl->desc = std::move(desc);
    Vm* vm = impl.get();
    std::unique_ptr<LuaApi> api(new LuaApi(std::move(impl)));
    lua_pushcfunction(L, script::install);
    lua_pushlightuserdata(L, vm);
    if (lua_pcall(L, 1, 0, 0) != LUA_OK) {
        const char* why = lua_tostring(L, -1);
        std::string message = why ? why : "?";
        lua_pop(L, 1);
        return makeError(ErrorCode::Unknown, "LuaApi: {}", message);
    }
    return api;
}

LuaApi::~LuaApi() {
    Vm& vm = *impl_;
    if (vm.box) *vm.box = nullptr; // from here on, what scripts hold raises errors
    vm.box = nullptr;
    if (!vm.main) return;
    lua_State* L = std::exchange(vm.main, nullptr);
    if (!lua_checkstack(L, 8)) return;
    lua_pushcfunction(L, script::uninstall);
    lua_pushlightuserdata(L, &vm);
    if (lua_pcall(L, 1, 0, 0) != LUA_OK) lua_pop(L, 1);
}

void LuaApi::fixedUpdate(f32 dt) {
    Vm& vm = *impl_;
    if (!vm.main) return;
    updatePhysics(vm);
    updateRail(vm);
    vm.emit(LuaEvent::FixedUpdate, kNullEntity, [dt](lua_State* L) {
        lua_pushnumber(L, dt);
        return 1;
    });
}

void LuaApi::update(f32 dt) {
    Vm& vm = *impl_;
    if (!vm.main) return;
    vm.delta = dt;
    vm.time += dt;
    if (vm.desc.scene) watchAnimations(vm);
    sweepEntities(vm);
    if (vm.desc.audio) finishSounds(vm);
    runTimers(vm);
    vm.emit(LuaEvent::Update, kNullEntity, [dt](lua_State* L) {
        lua_pushnumber(L, dt);
        return 1;
    });
}

void LuaApi::push(lua_State* L) const {
    if (impl_->main) lua_rawgeti(L, LUA_REGISTRYINDEX, impl_->table);
    else lua_pushnil(L);
}
void LuaApi::push(lua_State* L, Entity entity) const {
    if (impl_->main && impl_->entityMeta != LUA_NOREF) pushEntity(*impl_, L, entity);
    else lua_pushnil(L);
}
void LuaApi::push(lua_State* L, const glm::vec3& v) const {
    if (impl_->main) pushVector(*impl_, L, v);
    else lua_pushnil(L);
}
Entity LuaApi::toEntity(lua_State* L, int index) const {
    if (!impl_->main || !isObject(L, index, impl_->entityMeta)) return kNullEntity;
    return *static_cast<const Entity*>(lua_touserdata(L, index));
}
std::optional<glm::vec3> LuaApi::toVector(lua_State* L, int index) const {
    glm::vec3 v{0.f};
    if (!impl_->main || !readVector(*impl_, L, index, v)) return std::nullopt;
    return v;
}

usize LuaApi::callbackCount() const { return impl_->callbacks.size(); }

} // namespace iroha
