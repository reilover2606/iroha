#include "script_demo.hpp"

#include <lua.hpp>

#include <utility>

namespace sandbox {

using namespace iroha;

ScriptDemo::ScriptDemo(Scene& scene, Audio* audio, Input& input, MeshHandle box, MeshHandle ball, ModelHandle robot, const std::filesystem::path& file)
    : scene_(scene), audio_(audio) {
    // The application's part: a state, with the libraries it trusts its scripts with.
    lua_ = luaL_newstate();
    if (!lua_) return;
    luaL_openlibs(lua_);

    // The engine's part.
    LuaApiDesc desc{.scene = &scene, .audio = audio, .input = &input};
    desc.mesh = [box, ball](std::string_view n) { return n == "box" ? box : n == "ball" ? ball : MeshHandle{}; };
    desc.model = [robot](std::string_view n) { return n == "robot" ? robot : ModelHandle{}; };
    desc.material = [this](std::string_view n) { return material(n); };
    desc.sound = [this](std::string_view n) { return sound(n); };
    desc.onError = [this](std::string_view message) {
        log::error("Lua: {}", message);
        ok_ = false;
    };
    auto api = LuaApi::install(lua_, std::move(desc));
    if (!api) {
        log::error("--script: {}", api.error().message);
        return;
    }
    api_ = std::move(*api);

    ok_ = true;
    // Read here, not by Lua: on Windows it would not find names outside the system's code page.
    const auto code = paths::readBinaryFile(file);
    if (!code) {
        log::error("--script: {}", code.error().message);
        ok_ = false;
        return;
    }
    const std::string name = "@" + file.filename().string();
    if (luaL_loadbuffer(lua_, reinterpret_cast<const char*>(code->data()), code->size(), name.c_str()) != LUA_OK || lua_pcall(lua_, 0, 0, 0) != LUA_OK) {
        const char* why = lua_tostring(lua_, -1);
        log::error("--script: {}", why ? why : "?");
        ok_ = false;
    }
    lua_settop(lua_, 0);
}

ScriptDemo::~ScriptDemo() {
    api_.reset();
    if (lua_) lua_close(lua_);
}

std::optional<glm::vec3> ScriptDemo::vector(const char* global) const {
    if (!api_) return std::nullopt;
    lua_getglobal(lua_, global);
    const auto v = api_->toVector(lua_, -1);
    lua_pop(lua_, 1);
    return v;
}

void ScriptDemo::report() const {
    if (api_) log::info("Script: {} KiB of Lua, {} callbacks wait, {}", lua_gc(lua_, LUA_GCCOUNT), api_->callbackCount(), ok_ ? "no errors" : "with errors");
}

MaterialHandle ScriptDemo::material(std::string_view name) {
    if (const auto it = materials_.find(name); it != materials_.end()) return it->second;
    struct Paint {
        std::string_view name;
        glm::vec3 color;
        f32 roughness, metallic;
    };
    static constexpr Paint kPaints[] = {{"stone", {0.36f, 0.36f, 0.34f}, 0.85f, 0.f}, {"wood", {0.42f, 0.26f, 0.12f}, 0.7f, 0.f}, {"steel", {0.55f, 0.56f, 0.58f}, 0.35f, 1.f},
                                        {"red", {0.7f, 0.05f, 0.04f}, 0.45f, 0.f},    {"green", {0.05f, 0.5f, 0.12f}, 0.45f, 0.f}, {"dark", {0.04f, 0.05f, 0.07f}, 0.5f, 0.f}};
    for (const Paint& p : kPaints) {
        if (p.name != name) continue;
        const auto made = scene_.gpu().createMaterial(
            {.name = std::string(name), .baseColorFactor = glm::vec4(p.color, 1.f), .metallicFactor = p.metallic, .roughnessFactor = p.roughness});
        return materials_[std::string(name)] = made ? *made : MaterialHandle{};
    }
    return {};
}

SoundHandle ScriptDemo::sound(std::string_view name) {
    if (const auto it = sounds_.find(name); it != sounds_.end()) return it->second;
    for (u32 k = 0; k < kNaturalSoundCount; ++k) {
        const auto s = static_cast<NaturalSound>(k);
        if (toString(s) != name || !audio_) continue;
        const auto made = audio_->create(synthesizeSound(s), name);
        return sounds_[std::string(name)] = made ? *made : SoundHandle{};
    }
    return {};
}

} // namespace sandbox
