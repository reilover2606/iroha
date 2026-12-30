#include "script_test.hpp"

#include "mannequin.hpp"

#include <iroha/script/lua_api.hpp>

#include <lua.hpp>

#include <cmath>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sandbox {

using namespace iroha;

namespace {

struct Checks {
    int done = 0, failed = 0;
    void operator()(bool ok, std::string_view what) {
        ++done;
        if (ok) return;
        ++failed;
        log::error("script test: {}", what);
    }
};

/// An application's own Lua state.
struct State {
    lua_State* L = luaL_newstate();
    Checks& check;
    explicit State(Checks& c) : check(c) {
        luaL_openlibs(L);
        lua_pushlightuserdata(L, &check);
        lua_pushcclosure(L, [](lua_State* s) {
            auto& checks = *static_cast<Checks*>(lua_touserdata(s, lua_upvalueindex(1)));
            checks(lua_toboolean(s, 1) != 0, luaL_optstring(s, 2, "?"));
            return 0;
        }, 1);
        lua_setglobal(L, "check");
        run(R"lua(
            function near(a, b, eps) return math.abs(a - b) < (eps or 1e-4) end
            function nearv(v, x, y, z, eps) return near(v.x, x, eps) and near(v.y, y, eps) and near(v.z, z, eps) end
            -- The function must fail, with this in its message.
            function fails(what, part, f, ...)
                local ok, message = pcall(f, ...)
                check(not ok, what .. ": should have failed")
                check(ok or string.find(tostring(message), part, 1, true), what .. ": said '" .. tostring(message) .. "'")
            end
        )lua");
    }
    ~State() {
        if (L) lua_close(L);
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    void run(const char* code) {
        const bool ok = luaL_dostring(L, code) == LUA_OK;
        const char* why = ok ? nullptr : lua_tostring(L, -1);
        check(ok, why ? why : "a test script runs");
        lua_settop(L, 0);
    }
    f64 number(const char* global) {
        lua_getglobal(L, global);
        const f64 v = lua_tonumber(L, -1);
        lua_pop(L, 1);
        return v;
    }
};

std::unique_ptr<LuaApi> install(State& state, LuaApiDesc desc) {
    auto made = LuaApi::install(state.L, std::move(desc));
    state.check(made.has_value(), made ? "" : made.error().message);
    return made ? std::move(*made) : nullptr;
}

void testMath(Checks& check) {
    State s(check);
    const auto api = install(s, {});
    if (!api) return;
    s.run(R"lua(
        local v = iroha.vec3(1, 2, 3)
        check(v.x == 1 and v.y == 2 and v.z == 3, "vec3 has x, y, z")
        check(nearv(v + {1, 1, 1}, 2, 3, 4), "vec3 + a list")
        check(nearv(v - {x = 1, y = 2, z = 3}, 0, 0, 0), "vec3 - a table")
        check(nearv(2 * v, 2, 4, 6) and nearv(v * 2, 2, 4, 6) and nearv(v / 2, 0.5, 1, 1.5) and nearv(-v, -1, -2, -3), "vec3 scales")
        check(v == iroha.vec3(1, 2, 3) and v ~= iroha.vec3(1, 2, 4), "vec3 compares")
        check(near(iroha.vec3(3, 0, 4):length(), 5) and near(v:dot(v), 14), "length, dot")
        check(nearv(iroha.vec3(1, 0, 0):cross({0, 1, 0}), 0, 0, 1), "cross")
        check(nearv(iroha.vec3():normalized(), 0, 0, 0) and near(v:normalized():length(), 1), "normalized")
        check(near(v:distance({1, 2, 7}), 4) and nearv(v:lerp({3, 4, 5}, 0.5), 2, 3, 4), "distance, lerp")
        check(tostring(v) == "(1, 2, 3)", "vec3 as text")
        check(v.w == nil and v.nothing == nil, "what a vec3 has not is nil")
        fails("changing a vec3", "cannot be changed", function() v.x = 5 end)
        fails("a vec3 of a string", "y must be a number, not 'two'", iroha.vec3, 1, "two", 3)
        fails("a vec3 of nan", "finite", iroha.vec3, 0 / 0, 0, 0)

        local q = iroha.axisAngle({0, 1, 0}, math.pi / 2)
        check(nearv(q * iroha.vec3(1, 0, 0), 0, 0, -1), "a quarter turn")
        check(nearv(q:inverse() * (q * iroha.vec3(1, 2, 3)), 1, 2, 3), "and back")
        check(nearv(iroha.angles(0.1, 0.2, 0.3):angles(), 0.1, 0.2, 0.3), "angles there and back")
        check(nearv(iroha.facing({3, 0, 0}) * iroha.vec3(0, 0, -1), 1, 0, 0), "facing")
        check(nearv(iroha.quat():slerp(q, 0.5) * iroha.vec3(1, 0, 0), math.sqrt(0.5), 0, -math.sqrt(0.5)), "slerp")
        check(nearv((q * q) * iroha.vec3(1, 0, 0), -1, 0, 0), "rotations multiply")
        check(q.w ~= nil and nearv(iroha.quat(q.x, q.y, q.z, q.w):angles(), 0, math.pi / 2, 0), "a quat of its parts")
        fails("a quat of nothing", "all zeros", iroha.quat, 0, 0, 0, 0)

        -- Other libraries' vectors: anything with x, y and z.
        local theirs = setmetatable({}, {__index = function(_, k) return ({x = 4, y = 5, z = 6})[k] end})
        check(nearv(iroha.vec3(theirs), 4, 5, 6), "another vector type")
        local bad = setmetatable({}, {__index = function() error("mine") end})
        fails("a vector that raises errors", "must be a vector", iroha.vec3, bad)
        check(getmetatable(v) == false, "the metatables are closed")

        check(iroha.scene == nil and iroha.physics == nil and iroha.sound == nil and iroha.input == nil and iroha.world == nil, "only what was given")
    )lua");
    check(lua_gettop(s.L) == 0, "the stack is as it was");
}

void testEvents(Checks& check) {
    State s(check);
    std::vector<std::string> errors;
    const auto api = install(s, {.onError = [&](std::string_view m) { errors.emplace_back(m); }});
    if (!api) return;
    s.run(R"lua(
        order, ticks, frames = "", 0, 0
        iroha.after(0.25, function() order = order .. "b" end)
        iroha.after(0.15, function() order = order .. "a" end)
        iroha.after(0, function() order = order .. "0" end)
        ticker = iroha.every(0.1, function() ticks = ticks + 1; if ticks == 5 then ticker:remove() end end)
        iroha.on("update", function(dt) frames = frames + 1; last = dt end)
        local gone = iroha.after(0.1, function() order = order .. "x" end)
        check(gone:active(), "a timer waits")
        gone:remove()
        gone:remove()
        check(not gone:active(), "and no longer")
        fails("an unknown event", "there is no event 'tuch'", iroha.on, "tuch", print)
        fails("a timer without a function", "must be a function, not nothing", iroha.after, 1)
        fails("a negative time", "below 0", iroha.after, -1, print)
        fails("an entity's event", "there is no event 'destroy'", iroha.on, "destroy", print)
        -- One listener may add and remove others.
        both = 0
        local second
        iroha.on("fixedUpdate", function() both = both + 1; if second then second:remove(); second = nil end end)
        second = iroha.on("fixedUpdate", function() both = both + 100 end)
    )lua");
    for (int k = 0; k < 40; ++k) api->update(0.02f);
    s.run(R"lua(
        check(order == "0ab", "timers run in order: " .. order)
        check(ticks == 5, "every() until removed: " .. ticks)
        check(frames == 40 and near(last, 0.02), "update every frame")
        check(near(iroha.time(), 0.8) and near(iroha.delta(), 0.02), "time")
        late = 0
        iroha.every(0.1, function() late = late + 1 end)
    )lua");
    api->fixedUpdate(0.02f);
    check(s.number("both") == 1.0, "a listener removed by one before it does not run");
    api->update(10.f);
    api->update(0.f);
    check(s.number("late") <= 2.0, "no burst after a long frame");
    check(api->callbackCount() == 3, "what is over is forgotten");

    // Errors: reported with a traceback, once, and nothing stops.
    s.run(R"lua(
        after = 0
        iroha.on("update", function() local nothing; return nothing.x end)
        iroha.on("update", function() after = after + 1 end)
        iroha.on("update", function() error("again", 0) end)
    )lua");
    for (int k = 0; k < 3; ++k) api->update(0.01f);
    check(errors.size() >= 1 && errors[0].find("nothing") != std::string::npos && errors[0].find("traceback") != std::string::npos, "an error is reported");
    check(s.number("after") == 3.0, "the others go on");
    check(errors.size() == 2, "the same error is reported once");
    s.run("local n = 0; iroha.on('update', function() n = n + 1; error(n) end)");
    for (int k = 0; k < 30; ++k) api->update(0.01f);
    check(errors.size() == 12 && errors.back().find("no more") != std::string::npos, "one that always differs is silenced after a while");
    check(lua_gettop(s.L) == 0, "the stack is as it was after errors");

    // From a coroutine that is over by then.
    s.run(R"lua(
        fromThread = 0
        coroutine.wrap(function() iroha.after(0.01, function() fromThread = 1 end) end)()
        collectgarbage()
    )lua");
    api->update(0.02f);
    check(s.number("fromThread") == 1.0, "a timer set in a coroutine");

    int logged = 0;
    const LogSinkId sink = log::addSink([&](LogLevel level, std::string_view m) { logged += level == LogLevel::Info && m == "one 2 true (1, 2, 3)"; });
    s.run(R"lua(iroha.log.info("one", 2, true, iroha.vec3(1, 2, 3)); iroha.log.info())lua");
    log::removeSink(sink);
    check(logged == 1, "the log");
}

void testSoundAndKeys(Checks& check) {
    auto audio = Audio::create({.device = false});
    check(audio.has_value(), "a mixer without a device");
    if (!audio) return;
    SoundData beep;
    beep.channels = 1;
    beep.sampleRate = 48000;
    beep.samples.assign(4800, 0.25f);
    const auto handle = (*audio)->create(beep, "beep");
    check(handle.has_value(), "a sound");
    if (!handle) return;
    Input input;
    State s(check);
    const auto api = install(s, {.audio = audio->get(), .input = &input, .sound = [&](std::string_view n) { return n == "beep" ? *handle : SoundHandle{}; }});
    if (!api) return;
    s.run(R"lua(
        finished = 0
        voice = iroha.sound.play("beep", {volume = 0.5, bus = "music", finished = function() finished = finished + 1 end})
        cut = iroha.sound.play("beep", {position = {1, 0, 0}, finished = function() finished = finished + 100 end})
        check(voice:playing(), "it plays")
        voice:setVolume(0.2); voice:setPitch(1); voice:setPosition({0, 0, -1}); voice:pause(); voice:pause(false)
        cut:stop()
        fails("an unknown sound", "there is no sound 'boop'", iroha.sound.play, "boop")
        fails("a typing mistake", "there is no option 'volum'", iroha.sound.play, "beep", {volum = 1})
        fails("an unknown bus", "bus cannot be 'loud'", iroha.sound.play, "beep", {bus = "loud"})
        fails("a wrong type", "volume must be a number, not a vector", iroha.sound.play, "beep", {volume = iroha.vec3()})
        fails("an array for options", "the options must have names", iroha.sound.play, "beep", {1, 2})
        fails("voice.stop()", "this must be a playing sound, not nothing", voice.stop)
        iroha.sound.setVolume(0.7); iroha.sound.setVolume("music", 0.4)
        check(near(iroha.sound.volume(), 0.7) and near(iroha.sound.volume("music"), 0.4), "volumes")
    )lua");
    std::vector<f32> out(2 * 4800);
    for (int k = 0; k < 8; ++k) {
        (*audio)->mix(out);
        (*audio)->update(0.1);
        api->update(0.1f);
    }
    s.run(R"lua(
        check(finished == 1, "a sound at its end calls back, a stopped one does not: " .. finished)
        check(not voice:playing(), "it is over")
    )lua");
    check(api->callbackCount() == 0, "both are forgotten");

    input.beginFrame();
    input.process(Event{KeyEvent{.key = Key::LeftShift, .pressed = true}});
    input.process(Event{KeyEvent{.key = Key::F12, .pressed = true}});
    s.run(R"lua(
        check(iroha.input.down("LeftShift") and iroha.input.pressed("leftshift") and not iroha.input.released("leftshift"), "a key goes down")
        check(iroha.input.down("F12") and not iroha.input.down("F1") and not iroha.input.down("a") and not iroha.input.down("0") and not iroha.input.down("kp7"), "other keys")
        fails("an unknown key", "there is no key 'Shift'", iroha.input.down, "Shift")
        check(not iroha.input.mouseDown("right") and not iroha.input.mousePressed(), "mouse buttons")
        local x, y = iroha.input.mousePosition()
        check(x == 0 and y == 0, "mouse")
    )lua");
}

void testLifetimes(Checks& check) {
    {
        // The engine goes first.
        State s(check);
        auto api = install(s, {});
        if (!api) return;
        s.run(R"lua(v = iroha.vec3(1, 2, 3); t = iroha.after(1, print); f = iroha.vec3; old = iroha)lua");
        check(!LuaApi::install(s.L, {}).has_value(), "one per state");
        api.reset();
        s.run(R"lua(
            fails("a function of an engine that is gone", "the engine is gone", f, 1, 2, 3)
            fails("arithmetic with what is left", "the engine is gone", function() return v + v end)
            fails("a timer of it", "the engine is gone", t.remove, t)
        )lua");
        // And comes back.
        const auto again = install(s, {.global = "engine"});
        if (!again) return;
        s.run(R"lua(
            check(engine.vec3(1, 1, 1).x == 1 and iroha == old, "installed again, under another name")
            check(nearv(engine.vec3(v), 1, 2, 3), "an old vector is still one: it has x, y and z")
        )lua");
    }
    {
        // The state goes first.
        auto s = std::make_unique<State>(check);
        auto api = install(*s, {});
        if (!api) return;
        s->run(R"lua(
            iroha.every(0, function() end)
            keep = setmetatable({f = iroha.vec3}, {__gc = function(k) pcall(k.f, 1, 2, 3) end}) -- while it closes
        )lua");
        s.reset();
        api->update(0.1f);
        api->fixedUpdate(0.1f);
        check(api->callbackCount() <= 1, "an update without a state does nothing");
    }
    {
        // The application's own vectors, and the table where it wants it.
        State s(check);
        int made = 0;
        const auto api = install(s, {.global = "", .pushVector = [&](lua_State* L, const glm::vec3& v) {
                                         ++made;
                                         lua_newtable(L);
                                         lua_pushnumber(L, v.x);
                                         lua_setfield(L, -2, "x");
                                         lua_pushnumber(L, v.y);
                                         lua_setfield(L, -2, "y");
                                         lua_pushnumber(L, v.z);
                                         lua_setfield(L, -2, "z");
                                     }});
        if (!api) return;
        api->push(s.L);
        lua_setglobal(s.L, "mine");
        s.run(R"lua(
            check(iroha == nil and type(mine.quat() * {1, 2, 3}) == "table", "the application's vector type")
        )lua");
        check(made == 1, "made by the application");
        api->push(s.L, glm::vec3(1.f, 2.f, 3.f));
        const auto v = api->toVector(s.L, -1);
        check(v && *v == glm::vec3(1.f, 2.f, 3.f), "a vector there and back");
        lua_pushinteger(s.L, 3);
        check(!api->toVector(s.L, -1) && api->toEntity(s.L, -1) == kNullEntity, "a number is no vector and no entity");
        lua_settop(s.L, 0);
    }
}

} // namespace

int testScripts() {
    Checks check;
    testMath(check);
    testEvents(check);
    testSoundAndKeys(check);
    testLifetimes(check);
    log::info("script test: {} of {} checks passed", check.done - check.failed, check.done);
    return check.failed;
}

int testSceneScripts(Scene& scene, MeshHandle box, ModelHandle model) {
    Checks check;
    auto made = Physics::create({.threads = 1});
    if (!made) return 1;
    const std::unique_ptr<Physics> physics = std::move(*made);
    scene.setPhysics(physics.get());
    const SceneSettings before = scene.settings;
    const Entity camera = scene.activeCamera();
    const usize entities = scene.entityCount();
    const Mannequin person = Mannequin::make(0.045f);
    const auto mannequin = scene.gpu().uploadModel(person.model);
    {
        State s(check);
        std::vector<std::string> errors;
        const auto api = install(s, {.scene = &scene,
                                     .model = [&](std::string_view n) { return n == "robot" ? model : n == "mannequin" && mannequin ? *mannequin : ModelHandle{}; },
                                     .mesh = [&](std::string_view n) { return n == "box" ? box : MeshHandle{}; },
                                     .modelData = [&](std::string_view n) { return n == "mannequin" ? &person.model : nullptr; },
                                     .waterDepth = [](const glm::vec3& p) { return p.y < 0.f ? -p.y : 0.f; },
                                     .onError = [&](std::string_view m) { errors.emplace_back(m); }});
        if (!api) return check.failed + 1;
        const auto step = [&](f32 seconds) {
            constexpr f32 dt = 1.f / 60.f;
            for (int k = 0; k < static_cast<int>(std::lround(seconds / dt)); ++k) {
                scene.stepPhysics(dt);
                api->fixedUpdate(dt);
                scene.applyPhysics();
                scene.animate(dt);
                api->update(dt);
            }
            scene.update();
        };

        s.run(R"lua(
            local o = iroha.vec3(700, 0, 700) -- clear of everything
            origin = o
            local a = iroha.scene.create("script a", {position = o, angles = {0, math.pi / 2, 0}, scale = 2})
            local b = iroha.scene.create("script b", {position = {0, 0, -1}, parent = a})
            check(a.valid and a.name == "script a" and nearv(a.scale, 2, 2, 2), "an entity")
            check(iroha.scene.find("script a") == a and iroha.scene.entity(a.id) == a and iroha.scene.find("nobody") == nil, "find it")
            check(({[a] = "yes"})[iroha.scene.find("script a")] == "yes", "an entity is a key")
            check(b.parent == a and a:children()[1] == b and a:child("script b") == b and a:child("nobody") == nil, "parent and child")
            check(nearv(b.worldPosition, 698, 0, 700, 1e-2), "in the world: " .. tostring(b.worldPosition))
            check(nearv(a.forward, -1, 0, 0) and nearv(a.right, 0, 0, -1) and nearv(a.up, 0, 1, 0), "its axes")
            check(nearv(a:toWorld({0, 0, -1}), 698, 0, 700, 1e-2) and nearv(a:toLocal(b.worldPosition), 0, 0, -1, 1e-2), "to the world and back")
            check(near(a:distanceTo(b), 2, 1e-2) and near(a:distanceTo(o), 0), "distance")
            b.worldPosition = o + {0, 3, 0}
            check(nearv(b.worldPosition, 700, 3, 700, 1e-2), "placed in the world")
            b.parent = nil
            check(b.parent == nil and nearv(b.worldPosition, 700, 3, 700, 1e-2), "set free, in its place")
            b:lookAt(o + {0, 3, 5})
            check(nearv(b.forward, 0, 0, 1, 1e-3), "looks at")
            b:move({1, 0, 0}); b:rotate({0, 1, 0}, math.pi)
            check(nearv(b.forward, 0, 0, -1, 1e-3) and nearv(b.position, 701, 3, 700, 1e-2), "moved and turned")
            fails("a cycle", "its own ancestor", function() b.parent = a; a.parent = b end)
            fails("a misspelled field", "has no field 'postion'", function() a.postion = o end)
            fails("a field to read", "can only be read", function() a.forward = o end)
            fails("a bad vector", "position must be a vector (x, y, z), not 'here'", function() a.position = "here" end)
            fails("a method without the colon", "the entity must be an entity, not nothing", a.children)
            check(a.whatever == nil, "an unknown field reads as nil")

            a:setMesh("box")
            check(a.visible and a.castShadows, "a mesh to see")
            a.visible = false; a.castShadows = false
            check(not a.visible and not a.castShadows, "hidden")
            check(a.visibleToCamera and a.visibleInReflections, "seen by the camera and in mirrors")
            a.visibleToCamera = false; a.visibleInReflections = false
            check(not a.visibleToCamera and not a.visibleInReflections, "left out of both")
            fails("an unknown mesh", "there is no mesh 'bax'", a.setMesh, a, "bax")
            fails("materials without a hook", "gives scripts no materials", a.setMaterial, a, "red")
            a:setLight{type = "spot", color = {1, 0, 0}, intensity = 5, outerAngle = 0.6}
            a:setLight{intensity = 7}
            check(a:light().intensity == 7 and a:light().type == "spot" and near(a:light().outerAngle, 0.6), "a light, changed in part")
            a:setLight(nil)
            check(a:light() == nil, "and gone")
            a:setCamera{fov = 1}
            local old = iroha.scene.camera()
            iroha.scene.setCamera(a)
            check(iroha.scene.camera() == a, "a camera")
            if old then iroha.scene.setCamera(old) end
            fails("no camera", "has no camera", iroha.scene.setCamera, b)

            -- A method of the script's own.
            function iroha.Entity:greet() return "I am " .. self.name end
            check(a:greet() == "I am script a", "a method of the script's own")

            ended = nil
            a:on("destroy", function(e) ended = e.id end)
            aId = a.id
            a:destroy()
            check(not a.valid and tostring(a) == "entity (destroyed)", "destroyed")
            check(not b.valid, "with its children")
            fails("using a destroyed entity", "no longer exists", function() return a.position end)
            a:destroy()

            iroha.world.setWind{speed = 12, direction = 90}
            check(iroha.world.wind().speed == 12 and iroha.world.wind().direction == 90, "wind")
            iroha.world.setSky{zenith = {0, 0, 1}, intensity = 100}
            check(nearv(iroha.world.sky().zenith, 0, 0, 1) and iroha.world.sky().intensity == 100, "sky")
            check(iroha.world.waterDepth({0, -2, 0}) == 2, "water")
        )lua");
        api->update(0.f);
        s.run(R"lua(check(ended == aId, "told that it is gone"))lua");

        s.run(R"lua(
            local o = origin
            floor = iroha.scene.create("script floor", {position = o - {0, 0.5, 0}})
            floor:setBody{shape = "box", size = {40, 1, 40}, surface = "wood"}
            crate = iroha.scene.create("script crate", {position = o + {0, 1, 0}, scale = 0.5})
            crate:setMesh("box")
            crate:setBody{type = "dynamic", mass = 2, surface = "metal"}
            touched, global, left = {}, 0, 0
            crate:on("touch", function(other, c) touched[#touched + 1] = {other = other, c = c} end)
            crate:on("touchEnd", function() left = left + 1 end)
            iroha.on("touch", function(a, b) if a == crate or b == crate then global = global + 1 end end)
            pushed = iroha.scene.create("script pushed", {position = o + {5, 0.5, 0}})
            pushed:setBody{type = "dynamic", shape = "ball", radius = 0.5, mass = 1, gravity = 0, linearDamping = 0}
            pushed:push({0, 0, 2}) -- before it has a body
            check(crate.mass == nil, "no mass before the first step")

            pad = iroha.scene.create("script pad", {position = o + {-5, 0, -4}})
            pad:setBody{shape = "box", size = {2, 2, 2}, sensor = true}
            visits = 0
            pad:on("touch", function(who) if who == walker then visits = visits + 1 end end)
            pad:on("touchEnd", function(who) if who == walker then visits = visits + 10 end end)
            walker = iroha.scene.create("script walker", {position = o + {-8, 0, -4}})
            walker:setCharacter{height = 1.6}
            walker:walk({3, 0, 0})

            -- A weight on a rope too weak for it, and a door.
            weight = iroha.scene.create("script weight", {position = o + {0, 5, 8}})
            weight:setBody{type = "dynamic", shape = "ball", radius = 0.2, mass = 100}
            rope = iroha.physics.joint{type = "distance", a = weight, anchorB = o + {0, 7, 8}, breakForce = 200}
            snapped = 0
            rope:onBreak(function() snapped = snapped + 1 end)
            post = iroha.scene.create("script post", {position = o + {10, 1, 0}})
            post:setBody{shape = "box", size = {0.1, 2, 0.1}}
            door = iroha.scene.create("script door", {position = o + {10.6, 1, 0}})
            door:setBody{type = "dynamic", shape = "box", size = {1, 1.8, 0.05}, mass = 10}
            hinge = iroha.physics.joint{type = "hinge", a = post, b = door, anchor = o + {10, 1, 0}, axis = {0, 1, 0}}
            check(hinge:valid() and rope:valid(), "joints wait for their bodies")
            hinge:motor(1, 100)

            fails("a body of a wrong shape", "shape cannot be 'cube'", crate.setBody, crate, {shape = "cube"})
            fails("a box with a radius", "a box has a size", crate.setBody, crate, {shape = "box", radius = 1})
            fails("a joint without a body", "has no body", function() iroha.physics.joint{a = iroha.scene.create("bare")} end)
            iroha.scene.find("bare"):destroy()
            fails("no body to push", "has no body", function()
                local e <close> = setmetatable({e = iroha.scene.create("bare")}, {__close = function(k) k.e:destroy() end})
                e.e:push({0, 1, 0})
            end)
        )lua");
        step(3.f);
        s.run(R"lua(
            local o = origin
            check(near(crate.position.y, 0.25, 0.03), "a crate fell: " .. crate.position.y)
            check(#touched >= 1 and touched[1].other == floor and touched[1].c.surface == "wood", "and touched the floor")
            check(#touched >= 1 and near(touched[1].c.normal.y, 1, 0.05) and touched[1].c.speed > 2, "with a normal toward it, at a speed")
            check(global >= 1, "everybody's touches")
            check(crate:touches(floor) and crate:touching()[1] == floor and near(crate.mass, 2), "it lies there")
            check(near(pushed.velocity.z, 2, 0.05) and pushed.position.z > o.z + 5, "a push that waited for the body")
            check(visits == 11, "a sensor: in and out: " .. visits)
            local c = walker:character()
            check(c.onGround and c.ground == floor and c.surface == "wood" and near(c.velocity.x, 3, 0.1), "a character walks")
            check(snapped == 1 and not rope:valid(), "the rope broke, once: " .. snapped)
            check(hinge:valid() and near(math.abs(hinge:value()), 3, 0.5), "the door turns: " .. tostring(hinge:value()))
            hinge:remove(); hinge:remove()
            check(not hinge:valid() and hinge:value() == nil, "no hinge any more")

            local hit = iroha.physics.raycast(o + {0, 5, 0}, {0, -1, 0}, 10)
            check(hit and hit.entity == crate and near(hit.distance, 4.5, 0.05) and nearv(hit.normal, 0, 1, 0, 0.05) and hit.surface == "metal", "a ray")
            hit = iroha.physics.raycast(o + {0, 5, 0}, {0, -1, 0}, 10, {ignore = crate})
            check(hit and hit.entity == floor, "past the crate")
            check(iroha.physics.raycast(o + {0, 5, 0}, {0, -1, 0}, 10, {layers = {3}}) == nil, "on another layer")
            check(iroha.physics.raycast(o + {0, 5, 0}, {0, 1, 0}, 10) == nil, "into the sky")
            hit = iroha.physics.ballcast(o + {0.4, 5, 0}, 0.3, {0, -1, 0}, 10)
            check(hit and hit.entity == crate, "a thick ray")
            local all = iroha.physics.inBall(o, 1)
            check(#all == 2 and (all[1] == crate or all[2] == crate), "what is in a ball")
            check(#iroha.physics.inBox(o + {0, 3, 0}, {1, 1, 1}) == 0, "nothing in a box")
            fails("a ray to nowhere", "no length", iroha.physics.raycast, o, {0, 0, 0}, 1)

            crate:push({0, 10, 0})
            walker:walk(); walker:jump()
            check(near(iroha.physics.gravity().y, -9.81, 0.01), "gravity")
        )lua");
        step(0.25f);
        s.run(R"lua(
            check(crate.position.y > 0.8 and left >= 1, "a crate pushed up")
            check(walker.position.y > 0.5 and not walker:character().onGround, "a jump")
            crate.velocity = {0, 0, 0}
            check(crate.velocity:length() < 1e-3, "stopped")
            -- Listeners that destroy what they are told of.
            crate:on("touch", function(other) crate:destroy() end)
        )lua");
        step(1.5f);
        s.run(R"lua(check(not crate.valid, "a listener destroyed its own entity"))lua");

        // A cart, driven by a script.
        s.run(R"lua(
            local o = origin + {0, 0, 12}
            cart = iroha.scene.create("script cart", {position = o + {-6, 0, 0}})
            cart:setBody{type = "dynamic", shape = "box", size = {2, 0.3, 1}, offset = {0, 0.5, 0}, mass = 200, massOffset = {0, -0.1, 0}}
            local wheels = {}
            for i, x in ipairs{0.8, 0.8, -0.8, -0.8} do
                local z = i % 2 == 0 and 0.5 or -0.5
                local w = iroha.scene.create("script wheel", {parent = cart, position = {x, 0.3, z}, scale = {0.6, 0.6, 0.2}})
                w:setMesh("box")
                wheels[i] = {entity = w, drive = 1, steer = x > 0 and 0.6 or 0}
            end
            fails("a vehicle without wheels", "wheels must be a list", cart.setVehicle, cart, {torque = 50})
            fails("a wheel with a typo", "there is no option 'radios'", cart.setVehicle, cart, {wheels = {{position = {0, 0, 0}, radios = 1}}})
            fails("a wheel nowhere", "a position or an entity", cart.setVehicle, cart, {wheels = {{radius = 1}}})
            fails("a wrong way ahead", "forward must be", cart.setVehicle, cart, {wheels = wheels, forward = "up"})
            fails("a static vehicle", "needs a dynamic body", floor.setVehicle, floor, {wheels = wheels})
            fails("no vehicle", "is no vehicle", floor.drive, floor, 1)
            check(cart:vehicle() == nil, "no vehicle yet")
            cart:setVehicle{wheels = wheels, forward = "+x", softGround = true, torque = 15, gears = {3.5, 2}}
            check(cart:vehicle().speed == 0, "a vehicle that waits for the next step")
            cart:drive(1)
            cartStart = cart.position
            firstWheel = wheels[1].entity
        )lua");
        step(1.5f);
        s.run(R"lua(
            local v = cart:vehicle()
            check(v.speed > 1 and v.wheelsOnGround == 4 and v.surface == "wood" and v.rpm > 800 and v.gear >= 1, "it drives: " .. v.speed)
            check(cart.position.x > cartStart.x + 1 and near(cart.position.y, 0, 0.03), "toward +X")
            check(math.abs(firstWheel.rotation.w) < 0.99999, "its wheel turns")
            cart:drive(0.3, 1)
        )lua");
        step(1.f);
        s.run(R"lua(
            check(cart.position.z > cartStart.z + 0.05, "right is +Z then")
            cart:drive(0, 0, 1)
            cart:shift(1)
        )lua");
        step(2.f);
        s.run(R"lua(
            check(near(cart:vehicle().speed, 0, 0.1) and cart:vehicle().gear == 1, "it stops, in first gear: " .. cart:vehicle().speed .. " " .. cart:vehicle().gear)
            fails("a gear between", "the gear must be", cart.shift, cart, 1.5)
            cart:shift()
            fails("a lamp of no kind", "a lamp needs a kind", cart.setLamps, cart, {{glow = 3}})
            fails("a wrong lamp", "kind", cart.setLamps, cart, {{kind = "disco"}})
            fails("no lamps to switch", "has no lamps", cart.lamps, cart, {on = true})
            cart:setLamps{{kind = "head", position = {0.5, 0.3, 0}}, {kind = "tail", entity = firstWheel, intensity = 0}}
            cart:lamps{on = true, indicator = "hazard"}
            check(cart:lamps().on and not cart:lamps().highBeam and cart:lamps().indicator == "hazard", "lamps switched on")
            cart:setLamps(nil)
            fails("no damage yet", "takes no damage", cart.repair, cart)
            fails("a part of something else", "is not below", cart.setDamage, cart, {parts = {{entity = floor}}})
            fails("a part of no kind", "kind", cart.setDamage, cart, {parts = {{entity = firstWheel, kind = "paper"}}})
            fails("a static wreck", "needs a dynamic body", floor.setDamage, floor)
            check(cart:damage() == nil, "nothing to break")
            cart:setDamage{toughness = 0.5, engine = {0.5, 0.2, 0}, engineRadius = 0.5}
            check(cart:damage().taken == 0 and cart:damage().engine == 1, "a whole cart")
            broken = {}
            cart:on("damage", function(d) broken[d.kind] = d end)
        )lua");
        step(0.1f);
        s.run(R"lua(
            check(#cart:damage().wheels == 4, "with four wheels")
            fails("a dent nowhere", "the depth", cart.dent, cart, cart.position, {1, 0, 0})
            cart:dent(firstWheel.worldPosition, {1, 0, 0}, 0.3)
        )lua");
        step(0.1f);
        s.run(R"lua(
            check(broken.blow and near(broken.blow.strength, 0.3, 1e-4) and broken.blow.entity == cart, "a blow is told")
            check(broken.tireBurst and broken.tireBurst.part == firstWheel and cart:damage().wheels[1].flat, "with a burst tire")
            cart:repair()
            check(cart:damage().taken == 0 and not cart:damage().wheels[1].flat, "repaired")
            cart:setDamage(nil)
            check(cart:damage() == nil, "for good")
            cart:setVehicle(nil)
            check(cart:vehicle() == nil, "no vehicle any more")
            cart:destroy()
        )lua");

        if (scene.gpu().model(model)) {
            s.run(R"lua(
                robot = iroha.scene.spawn("robot", {position = origin + {0, 0, -10}, name = "script robot"})
                check(robot.name == "script robot" and robot.visible, "a model")
                local clips = robot:animations()
                check(#clips >= 1, "with clips")
                clip = clips[1]
                ends = {}
                robot:on("animationEnd", function(name) ends[#ends + 1] = name end)
                robot:play(clip, {loop = false, speed = 4})
                fails("an unknown clip", "has no animation 'moonwalk'", robot.play, robot, "moonwalk")
                fails("a clip of a thing without", "has no animations", floor.play, floor, "walk")
                fails("an unknown model", "there is no model 'rabot'", iroha.scene.spawn, "rabot")
                robot.visible = false
                check(not robot.visible, "a model hidden, with all its meshes")
            )lua");
            step(2.f);
            s.run(R"lua(
                check(#ends == 1 and ends[1] == clip, "it ended, once: " .. #ends)
                check(robot:animation(clip).finished, "and holds")
                robot:play(clip, {loop = false, stopAtEnd = true, restart = true, fade = 0.1, speed = 4})
            )lua");
            step(2.f);
            s.run(R"lua(
                check(#ends == 2 and robot:animation(clip) == nil, "it ended and stopped: " .. #ends)
                robot:play(clip)
                robot:setAnimation(clip, {speed = 0.5, time = 0.1})
                check(near(robot:animation(clip).speed, 0.5), "a clip slowed down")
                check(robot:stop(clip, 0), "stopped")
                robot.visible = true

                -- Cloth.
                flag = iroha.scene.cloth("flag", {width = 1, height = 0.7, cell = 0.05, fabric = "nylon", pins = "left", position = origin + {5, 4, 0}})
                banner = iroha.scene.cloth("banner", {width = 0.5, height = 1, pins = {{0, 0}, {1, 0}}, by = door, breakForce = 50, position = origin + {-5, 4, 0}})
                check(flag:cloth().vertices == 0 and robot:cloth() == nil, "cloth from the next step on")
                fails("unknown cloth", "fabric must be one of", iroha.scene.cloth, "x", {fabric = "steel"})
                fails("pinned elsewhere", "from 0 to 1", iroha.scene.cloth, "x", {pins = {{0, 2}}})
                fails("a robot of cloth", "is no cloth", robot.letGo, robot)
                iroha.world.setWind{speed = 6, direction = 0}

                -- Clothes.
                dressed = iroha.scene.spawn("mannequin", {position = origin + {-9, 4, 0}})
                check(dressed:dress("mannequin", "skirt", {over = "body", fabric = "wool", sewnAbove = 0.95, loose = 0.5, iterations = 8}), "a skirt")
                check(dressed:dress("mannequin", "cape", {over = {"body", "skirt"}, sewnAbove = 1.35, loose = 0.8, inertia = 0.5, vertices = 300}), "a cape")
                check(dressed:clothes("skirt").vertices == 0 and dressed:clothes("shirt") == nil, "clothes from the next frame on")
                fails("no hat", "has no part 'hat'", dressed.dress, dressed, "mannequin", "hat")
                fails("an unknown model", "there is no model 'x'", dressed.dress, dressed, "x", "cape")
                fails("inertia of 2", "0 to 1", dressed.dress, dressed, "mannequin", "cape", {inertia = 2})
                fails("a shirt that is only skin", "wears no 'shirt'", dressed.setClothes, dressed, "shirt", {active = true})

                -- Limp, and up again.
                check(robot:ragdoll() == nil, "no ragdoll yet")
                fails("limp without a ragdoll", "has no ragdoll", robot.goLimp, robot)
                fails("a wrong option", "there is no option 'mas'", robot.setRagdoll, robot, {mas = 70})
                robot.position = origin + {0, 0, -6}
                robot:setCharacter{}
                check(robot:setRagdoll{mass = 70}, "a ragdoll")
                check(not floor:setRagdoll(), "not of a floor")
                check(not robot:hit({0, 0, 50}), "nobody to hit yet")
                check(not robot:recover(), "nothing to recover from")
            )lua");
            step(0.2f);
            s.run(R"lua(
                check(robot:goLimp{velocity = {0, 1, 0}}, "it goes limp")
                check(robot:hit({40, 0, 0}, "head") and robot:hit({40, 0, 0}, robot.worldPosition + {0, 1, 0}) and robot:hit({10, 0, 0}), "hit three times")
                check(not robot:hit({1, 0, 0}, "tail"), "but not on the tail")
                local r = robot:ragdoll()
                check(r.limp and r.whole and r.upright and r.still == 0, "still upright")
                check(robot.velocity.x > 0.05 and robot.velocity.y > 0.5, "thrown: " .. tostring(robot.velocity))
                selfTouches, floorTouches = 0, 0
                robot:on("touch", function(other)
                    if other == robot then selfTouches = selfTouches + 1 elseif other == floor then floorTouches = floorTouches + 1 end
                end)
            )lua");
            step(4.f);
            s.run(R"lua(
                local f = flag:cloth()
                check(f.vertices == 21 * 15 and f.pins == 15 and f.active and f.center.x > origin.x + 4.7, "a flag flies: " .. tostring(f.center) .. f.pins)
                check(banner:cloth().pins == 2, "a banner on the door")
                local hit = iroha.physics.raycast(f.center + {0, 0, 2}, {0, 0, -1}, 4, {cloth = true})
                check(hit and hit.entity == flag, "a ray finds it")
                local cape = dressed:clothes("cape")
                check(cape.vertices > 150 and cape.vertices < 310 and near(cape.center.x, origin.x - 9, 1), "a cape: " .. cape.vertices .. tostring(cape.center))
                check(dressed:undress("skirt") and dressed:clothes("skirt") == nil and not dressed:undress("skirt"), "a skirt comes off")
                dressed:setClothes("cape", {active = false})
                dressed:destroy()
                flag:pushCloth({0, 0, -0.2}, f.center)
                check(flag:letGo(origin + {4.5, 4, 0}) >= 1 and flag:letGo() >= 10 and flag:cloth().pins == 0, "let go")
                check(flag:hold(f.center) and flag:cloth().pins == 1, "held by its middle")
                flag:destroy()
                banner:destroy()
                local r = robot:ragdoll()
                check(not r.upright and r.position.y < 0.4 and r.still > 0.3 and robot.position.x > origin.x + 0.1, "it lies there: " .. tostring(r.position))
                check(floorTouches >= 3 and selfTouches == 0, "it touched the floor, not itself: " .. floorTouches)
                local hit = iroha.physics.raycast(r.position + {0, 2, 0}, {0, -1, 0}, 5)
                check(hit and hit.entity == robot and hit.bone == "hips", "a ray finds its hips: " .. tostring(hit and hit.bone))
                hit = iroha.physics.raycast(r.position + {0, 2, 0}, {0, -1, 0}, 5, {ignore = robot})
                check(hit and hit.entity == floor, "or passes it")
                check(robot:recover(0.4) and robot:ragdoll().recovering, "it recovers")
            )lua");
            step(0.6f);
            s.run(R"lua(
                local r = robot:ragdoll()
                check(not r.limp and not r.recovering and r.upright and r.position.y > 0.7, "and stands: " .. r.position.y)
                check(robot:goLimp{bone = "arm.L", muscles = 0.5} and not robot:ragdoll().whole, "one arm")
                robot:setMuscles(0)
                fails("weaker than limp", "cannot be below 0", robot.setMuscles, robot, -1)
                robot:walk({1, 0, 0})
                walkedFrom = robot.position.x
            )lua");
            step(1.f);
            s.run(R"lua(
                check(robot.position.x > walkedFrom + 0.7, "it walks with a limp arm")
                check(robot:setRagdoll(nil) and robot:ragdoll() == nil, "no ragdoll any more")
                robot:destroy()
            )lua");
        }
        check(errors.empty(), errors.empty() ? "" : errors[0]);
        // Everything of theirs goes, and nothing waits any more.
        s.run(R"lua(for _, e in ipairs{floor, pushed, pad, walker, weight, post, door} do e:destroy() end)lua");
        api->update(0.f);
        api->fixedUpdate(0.f);
        check(api->callbackCount() == 1, "listeners go with their entities");
        api->push(s.L, camera);
        check(api->toEntity(s.L, -1) == camera, "an entity there and back");
        lua_settop(s.L, 0);
    }
    check(scene.entityCount() == entities, "nothing is left over");
    scene.setPhysics(nullptr);
    scene.settings = before;
    if (scene.valid(camera)) scene.setActiveCamera(camera);
    log::info("script test: {} of {} checks passed in a scene", check.done - check.failed, check.done);
    if (mannequin) scene.gpu().destroyModel(*mannequin);
    return check.failed;
}

int testRailScripts(Scene& scene, MeshHandle box) {
    Checks check;
    auto made = Physics::create({.threads = 0});
    if (!made) return 1;
    const std::unique_ptr<Physics> physics = std::move(*made);
    const auto railway = Railway::create(physics.get());
    const usize entities = scene.entityCount();
    scene.setPhysics(physics.get());
    {
        State s(check);
        std::vector<std::string> errors;
        const auto api = install(s, {.scene = &scene, .mesh = [&](std::string_view n) { return n == "box" ? box : MeshHandle{}; }, .onError = [&](std::string_view m) { errors.emplace_back(m); }});
        if (!api) return check.failed + 1;
        const auto step = [&](f32 seconds) {
            constexpr f32 dt = 1.f / 60.f;
            for (int k = 0; k < static_cast<int>(std::lround(seconds / dt)); ++k) {
                scene.stepPhysics(dt);
                api->fixedUpdate(dt);
                scene.applyPhysics();
                api->update(dt);
            }
        };
        s.run(R"lua(fails("rails without a railway", "has no railway", iroha.rail.addTrack, "a", {{0, 0, 0}, {0, 0, -9}}))lua");
        scene.setRailway(railway.get());
        s.run(R"lua(
            local rail = iroha.rail
            rail.addTrack("line", {{0, 0, 0}, {0, 0, -100}, {0, 0, -200}}, {cantSpeed = 10})
            fails("the same name again", "that no other one has", rail.addTrack, "line", {{0, 0, 0}, {0, 0, -9}})
            fails("one point", "at least 2 points", rail.addTrack, "dot", {{0, 0, 0}})
            fails("a typo", "there is no option 'lop'", rail.addTrack, "typo", {{0, 0, 0}, {0, 0, -9}}, {lop = true})
            check(near(rail.length("line"), 200, 1e-2), "its length")
            local at, ahead, up = rail.at("line", 50)
            check(nearv(at, 0, 0, -50) and nearv(ahead, 0, 0, -1) and nearv(up, 0, 1, 0), "a place on it")
            local track, distance = rail.nearest({2, 0, -70})
            check(track == "line" and near(distance, 70, 0.01), "the nearest place")
            check(rail.nearest({0, 90, 0}) == nil, "nothing there")
            check(rail.split("line", 120) == "line 2", "cut in two")
            rail.addTrack("side", {{0, 0, -120}, {0, 0, -130}, {1, 0, -145}, {4, 0, -165}, {8, 0, -190}})
            rail.addSwitch("yard", "line", {"line 2", "side"})
            fails("a switch of nothing", "there is no track 'nowhere'", rail.addSwitch, "other", "line", {"nowhere", "side"})
            fails("a wrong end", "a 'start' and an 'end'", rail.connect, {"line", "middle"}, "side")
            check(rail.switch("yard") == 1 and rail.setSwitch("yard", 2) and rail.switch("yard") == 2, "a switch")
            fails("a third branch", "must be 1 to 2", rail.setSwitch, "yard", 3)
            shown = rail.show("line", {solid = false})
            check(shown.name == "line", "and something to see")
            check(near(rail.grip(), 0.3) and near(rail.grip(0.2), 0.2, 1e-5), "the grip of the rails")

            cars = {}
            for k = 1, 2 do
                local e = iroha.scene.create("script car " .. k)
                e:setMesh("box")
                e:setBody{type = "kinematic", shape = "box", size = {2, 2, 9}}
                fails("a car without a track", "needs a track", e.setRailCar, e, {length = 10})
                e:setRailCar{track = "line", distance = 60 - 10.2 * (k - 1), length = 10, bogies = {3, -3}, mass = 20000, force = k == 1 and 60000 or 0, power = k == 1 and 5e5 or 0}
                cars[k] = e
            end
            check(floorless == nil and cars[1]:railCar().speed == 0, "not yet on the rails")
            heard = {}
            cars[1]:on("rail", function(e) heard[#heard + 1] = e.kind end)
            all = 0
            iroha.on("rail", function(e) all = all + 1 end)
        )lua");
        step(0.1f);
        s.run(R"lua(
            check(nearv(cars[1].position, 0, 0.5, -60, 1e-2), "where it was put")
            check(cars[1]:couple("rear") and #cars[1]:train() == 2 and cars[1]:train()[2] == cars[2], "coupled")
            check(cars[1]:railCar().rear == cars[2] and cars[2]:railCar().front == cars[1] and cars[1]:railCar().front == nil, "to each other")
            cars[1]:driveTrain{speed = 6}
        )lua");
        step(16.f);
        s.run(R"lua(
            check(heard[1] == "coupled" and all == 1, "told, once each: " .. all)
            local s = cars[1]:railCar()
            check(near(s.speed, 6, 0.5) and s.track == "side" and not s.derailed, "driven to the side at a speed: " .. s.speed)
            cars[1]:driveTrain(0, 1)
        )lua");
        step(8.f);
        s.run(R"lua(
            check(cars[1]:railCar().speed == 0, "and stopped")
            check(cars[2]:uncouple("front") and #cars[1]:train() == 1, "uncoupled")
            cars[2]:placeOnRails("line", 30, true)
            check(cars[2]:railCar().reversed and near(cars[2]:railCar().distance, 30), "put elsewhere, facing back")
            cars[1]:derail()
            check(cars[1]:railCar().derailed, "derailed")
            fails("a thing that is no car", "is no rail car", shown.train, shown)
            cars[2]:setRailCar(nil)
            check(cars[2]:railCar() == nil, "no car any more")
        )lua");
        step(0.1f);
        s.run(R"lua(
            check(heard[#heard] == "derailed", "and told: " .. heard[#heard])
            for _, e in ipairs{cars[1], cars[2], shown} do e:destroy() end
        )lua");
        api->update(0.f);
        check(errors.empty(), errors.empty() ? "" : errors[0]);
        check(railway->cars().empty(), "gone");
    }
    check(scene.entityCount() == entities, "nothing is left over");
    scene.setRailway(nullptr);
    scene.setPhysics(nullptr);
    log::info("script test: {} of {} checks passed on rails", check.done - check.failed, check.done);
    return check.failed;
}

} // namespace sandbox
