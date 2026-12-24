// iroha.sound, and the sounds of entities; iroha.input.

#include "lua_support.hpp"

#include <algorithm>
#include <array>
#include <cctype>

namespace iroha::script {

namespace {

Audio& audio(Call& c) {
    if (!c.vm.desc.audio) fail("there is no sound");
    return *c.vm.desc.audio;
}
SoundHandle soundNamed(Call& c, std::string_view name) {
    if (!c.vm.desc.sound) fail("this application gives scripts no sounds");
    const SoundHandle s = c.vm.desc.sound(name);
    if (!s.valid()) fail("there is no sound '{}'", name);
    return s;
}
AudioBus bus(Call& c, int index) {
    const std::string_view name = text(c, index, "the bus");
    for (usize k = 0; k < std::size(kBusNames); ++k) {
        if (kBusNames[k] == name) return static_cast<AudioBus>(k);
    }
    fail("there is no bus '{}' (there are: effects, music, ambience, speech, interface)", name);
}

/// iroha.sound.play(name, options) and entity:playSound(name, options).
int start(Call& c, std::string_view name, int options, std::optional<glm::vec3> position) {
    Audio& a = audio(c);
    const SoundHandle sound = soundNamed(c, name);
    SoundPlay how;
    how.position = position;
    Options o(c, options);
    o.choice("bus", kBusNames, how.bus);
    o.get("volume", how.volume);
    o.get("pitch", how.pitch);
    o.get("pitchVariation", how.pitchVariation);
    o.get("volumeVariation", how.volumeVariation);
    o.get("pan", how.pan);
    o.get("loop", how.loop);
    o.get("fadeIn", how.fadeIn);
    o.get("delay", how.delay);
    o.get("startAt", how.startAt);
    o.get("position", how.position);
    o.get("minDistance", how.minDistance);
    o.get("maxDistance", how.maxDistance);
    o.get("rolloff", how.rolloff);
    o.get("reverb", how.reverb);
    o.get("doppler", how.doppler);
    o.get("priority", how.priority);
    CallbackPtr finished;
    if (o.field("finished")) {
        function(c, -1, "finished");
        o.done();
        finished = c.vm.keep(c.L, -1);
        lua_pop(c.L, 1);
    } else {
        o.done();
    }
    std::shared_ptr<bool> flag;
    if (finished) {
        flag = std::make_shared<bool>(false);
        how.onFinished = [flag] { *flag = true; }; // heard in the next update, not inside the mixer's
    }
    const VoiceHandle voice = a.play(sound, how);
    if (finished && voice.valid()) c.vm.sounds.push_back({finished, voice, flag});
    else if (finished) c.vm.drop(finished);
    pushVoice(c.vm, c.L, voice);
    return 1;
}
int play(Call& c) { return start(c, text(c, 1, "the sound's name"), 2, {}); }
int playAt(Call& c) {
    const Entity e = entity(c, 1, "the entity");
    return start(c, text(c, 2, "the sound's name"), 3, c.vm.scene().worldPosition(e));
}

int setSound(Call& c) {
    Scene& s = c.vm.scene();
    const Entity e = entity(c, 1, "the entity");
    if (missing(c, 2)) {
        s.removeSoundSource(e);
        return 0;
    }
    const SoundSource* old = s.registry().try_get<SoundSource>(e);
    SoundSource next = old ? *old : SoundSource{};
    std::string name;
    Options o(c, 2, false);
    if (o.get("sound", name)) next.sound = soundNamed(c, name);
    else if (!old) fail("which sound? sound = 'name'");
    o.choice("bus", kBusNames, next.bus);
    o.get("volume", next.volume);
    o.get("pitch", next.pitch);
    o.get("loop", next.loop);
    o.get("playing", next.playing);
    o.get("fade", next.fade);
    o.get("minDistance", next.minDistance);
    o.get("maxDistance", next.maxDistance);
    o.get("rolloff", next.rolloff);
    o.get("reverb", next.reverb);
    o.get("doppler", next.doppler);
    o.get("priority", next.priority);
    o.done();
    if (old) s.patch<SoundSource>(e, [&](SoundSource& at) { at = next; });
    else s.setSoundSource(e, next);
    return 0;
}

int volume(Call& c) {
    lua_pushnumber(c.L, missing(c, 1) ? audio(c).masterVolume() : audio(c).busVolume(bus(c, 1)));
    return 1;
}
int setVolume(Call& c) {
    const bool one = lua_type(c.L, 1) == LUA_TSTRING;
    const f32 v = number(c, one ? 2 : 1, "the volume");
    if (v < 0.f) fail("the volume cannot be below 0");
    if (one) audio(c).setBusVolume(bus(c, 1), v);
    else audio(c).setMasterVolume(v);
    return 0;
}
int stopAll(Call& c) {
    if (lua_type(c.L, 1) == LUA_TSTRING) audio(c).stopAll(bus(c, 1), numberOr(c, 2, 0.f, "the fade"));
    else audio(c).stopAll(numberOr(c, 1, 0.f, "the fade"));
    return 0;
}

// -- Voices -----------------------------------------------------------------------------------------

VoiceHandle voice(Call& c) {
    if (!isObject(c.L, 1, c.vm.voiceMeta)) fail("this must be a playing sound, not {} (voice:method())", describe(c, 1));
    return *static_cast<const VoiceHandle*>(lua_touserdata(c.L, 1));
}
int voicePlaying(Call& c) {
    lua_pushboolean(c.L, audio(c).playing(voice(c)));
    return 1;
}
int voiceStop(Call& c) {
    audio(c).stop(voice(c), numberOr(c, 2, 0.f, "the fade"));
    return 0;
}
int voicePause(Call& c) {
    audio(c).setPaused(voice(c), missing(c, 2) || boolean(c, 2, "whether it is paused"));
    return 0;
}
int voiceVolume(Call& c) {
    const f32 v = number(c, 2, "the volume");
    if (v < 0.f) fail("the volume cannot be below 0");
    audio(c).setVolume(voice(c), v, numberOr(c, 3, 0.f, "the seconds"));
    return 0;
}
int voicePitch(Call& c) {
    const f32 v = number(c, 2, "the pitch");
    if (!(v > 0.f)) fail("the pitch must be above 0");
    audio(c).setPitch(voice(c), v);
    return 0;
}
int voicePosition(Call& c) {
    audio(c).setPosition(voice(c), vector(c, 2, "the position"));
    return 0;
}
int voiceTime(Call& c) {
    lua_pushnumber(c.L, audio(c).time(voice(c)));
    return 1;
}

// -- iroha.input ------------------------------------------------------------------------------------

struct KeyWord {
    std::string_view name;
    Key key;
};
constexpr KeyWord kKeys[] = {
    {"return", Key::Return},       {"enter", Key::Return},          {"escape", Key::Escape},       {"backspace", Key::Backspace},
    {"tab", Key::Tab},             {"space", Key::Space},           {"minus", Key::Minus},         {"equals", Key::Equals},
    {"leftbracket", Key::LeftBracket}, {"rightbracket", Key::RightBracket}, {"backslash", Key::Backslash}, {"semicolon", Key::Semicolon},
    {"apostrophe", Key::Apostrophe},   {"grave", Key::Grave},       {"comma", Key::Comma},         {"period", Key::Period},
    {"slash", Key::Slash},         {"capslock", Key::CapsLock},     {"printscreen", Key::PrintScreen}, {"scrolllock", Key::ScrollLock},
    {"pause", Key::Pause},         {"insert", Key::Insert},         {"home", Key::Home},           {"pageup", Key::PageUp},
    {"delete", Key::Delete},       {"end", Key::End},               {"pagedown", Key::PageDown},   {"right", Key::Right},
    {"left", Key::Left},           {"down", Key::Down},             {"up", Key::Up},               {"kpdivide", Key::KpDivide},
    {"kpmultiply", Key::KpMultiply}, {"kpminus", Key::KpMinus},     {"kpplus", Key::KpPlus},       {"kpenter", Key::KpEnter},
    {"kp0", Key::Kp0},             {"kpperiod", Key::KpPeriod},     {"leftctrl", Key::LeftCtrl},   {"leftshift", Key::LeftShift},
    {"leftalt", Key::LeftAlt},     {"leftsuper", Key::LeftSuper},   {"rightctrl", Key::RightCtrl}, {"rightshift", Key::RightShift},
    {"rightalt", Key::RightAlt},   {"rightsuper", Key::RightSuper}};

Key key(Call& c) {
    std::string name(text(c, 1, "the key"));
    std::ranges::transform(name, name.begin(), [](char ch) { return static_cast<char>(std::tolower(static_cast<unsigned char>(ch))); });
    const auto at = [](Key first, int offset) { return static_cast<Key>(static_cast<int>(first) + offset); };
    const auto digit = [&](usize k) { return k < name.size() && name[k] >= '0' && name[k] <= '9'; };
    if (name.size() == 1 && name[0] >= 'a' && name[0] <= 'z') return at(Key::A, name[0] - 'a');
    if (name.size() == 1 && digit(0)) return name[0] == '0' ? Key::Num0 : at(Key::Num1, name[0] - '1');
    if (name.size() == 3 && name.starts_with("kp") && digit(2) && name[2] != '0') return at(Key::Kp1, name[2] - '1');
    if (name.size() <= 3 && name.size() >= 2 && name[0] == 'f' && digit(1) && (name.size() == 2 || digit(2))) {
        const int n = name.size() == 2 ? name[1] - '0' : 10 * (name[1] - '0') + name[2] - '0';
        if (n >= 1 && n <= 12) return at(Key::F1, n - 1);
    }
    for (const KeyWord& k : kKeys) {
        if (k.name == name) return k.key;
    }
    fail("there is no key '{}' (they are listed in docs/scripting.md)", text(c, 1, "the key"));
}
MouseButton button(Call& c) {
    const std::string_view name = missing(c, 1) ? "left" : text(c, 1, "the button");
    if (name == "left") return MouseButton::Left;
    if (name == "middle") return MouseButton::Middle;
    if (name == "right") return MouseButton::Right;
    if (name == "x1") return MouseButton::X1;
    if (name == "x2") return MouseButton::X2;
    fail("there is no mouse button '{}' (there are: left, middle, right, x1, x2)", name);
}
const Input& input(Call& c) {
    if (!c.vm.desc.input) fail("there is no input");
    return *c.vm.desc.input;
}
int giveBool(Call& c, bool b) {
    lua_pushboolean(c.L, b);
    return 1;
}
int givePair(Call& c, const glm::vec2& v) {
    lua_pushnumber(c.L, v.x);
    lua_pushnumber(c.L, v.y);
    return 2;
}
int keyDown(Call& c) { return giveBool(c, input(c).isKeyDown(key(c))); }
int keyPressed(Call& c) { return giveBool(c, input(c).wasKeyPressed(key(c))); }
int keyReleased(Call& c) { return giveBool(c, input(c).wasKeyReleased(key(c))); }
int mouseDown(Call& c) { return giveBool(c, input(c).isMouseDown(button(c))); }
int mousePressed(Call& c) { return giveBool(c, input(c).wasMousePressed(button(c))); }
int mouseReleased(Call& c) { return giveBool(c, input(c).wasMouseReleased(button(c))); }
int mousePosition(Call& c) { return givePair(c, input(c).mousePosition()); }
int mouseMotion(Call& c) { return givePair(c, input(c).mouseDelta()); }
int mouseWheel(Call& c) { return givePair(c, input(c).wheelDelta()); }

} // namespace

void installSound(lua_State* L, Vm& vm) {
    static constexpr Entry kSound[] = {{"play", call<play>}, {"volume", call<volume>}, {"setVolume", call<setVolume>}, {"stopAll", call<stopAll>}};
    static constexpr Entry kVoice[] = {{"playing", call<voicePlaying>},   {"stop", call<voiceStop>},         {"pause", call<voicePause>}, {"setVolume", call<voiceVolume>},
                                       {"setPitch", call<voicePitch>},    {"setPosition", call<voicePosition>}, {"time", call<voiceTime>}};
    static constexpr Entry kMethods[] = {{"playSound", call<playAt>}, {"setSound", call<setSound>}};
    if (vm.entityMeta != LUA_NOREF) {
        pushEntityPart(L, vm, "methods");
        addFunctions(L, vm, kMethods);
        lua_pop(L, 1);
    }
    lua_newtable(L);
    lua_newtable(L);
    addFunctions(L, vm, kVoice);
    lua_setfield(L, -2, "__index");
    setField(L, "__name", std::string_view("voice"));
    setField(L, "__metatable", false);
    vm.voiceMeta = luaL_ref(L, LUA_REGISTRYINDEX);
    lua_newtable(L);
    addFunctions(L, vm, kSound);
    lua_setfield(L, -2, "sound");
}

void installInput(lua_State* L, Vm& vm) {
    static constexpr Entry kInput[] = {{"down", call<keyDown>},           {"pressed", call<keyPressed>},           {"released", call<keyReleased>},
                                       {"mouseDown", call<mouseDown>},    {"mousePressed", call<mousePressed>},    {"mouseReleased", call<mouseReleased>},
                                       {"mousePosition", call<mousePosition>}, {"mouseMotion", call<mouseMotion>}, {"mouseWheel", call<mouseWheel>}};
    lua_newtable(L);
    addFunctions(L, vm, kInput);
    lua_setfield(L, -2, "input");
}

} // namespace iroha::script
