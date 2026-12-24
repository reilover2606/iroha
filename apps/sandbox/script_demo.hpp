#pragma once

// --script: runs a Lua file that uses the engine's functions (iroha::LuaApi). Also an example of how an
// application that has its own Lua state adds them, and what it lets scripts name.

#include <iroha/iroha.hpp>
#include <iroha/script/lua_api.hpp>

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace sandbox {

class ScriptDemo {
public:
    /// Runs the file. The scene has a Physics. Scripts can name the meshes "box" (of size 1) and "ball" (of
    /// radius 1), the model "robot", colors as materials ("red", "steel" ...) and every NaturalSound.
    ScriptDemo(iroha::Scene& scene, iroha::Audio* audio, iroha::Input& input, iroha::MeshHandle box, iroha::MeshHandle ball, iroha::ModelHandle robot,
               const std::filesystem::path& file);
    ~ScriptDemo();
    ScriptDemo(const ScriptDemo&) = delete;
    ScriptDemo& operator=(const ScriptDemo&) = delete;

    void fixedUpdate(iroha::f32 dt) { if (api_) api_->fixedUpdate(dt); }
    void update(iroha::f32 dt) { if (api_) api_->update(dt); }

    /// The file ran, and nothing went wrong since.
    [[nodiscard]] bool ok() const { return ok_; }
    /// A global vector of the script, e.g. where it wants the camera.
    [[nodiscard]] std::optional<glm::vec3> vector(const char* global) const;
    void report() const;

private:
    iroha::MaterialHandle material(std::string_view name);
    iroha::SoundHandle sound(std::string_view name);

    iroha::Scene& scene_;
    iroha::Audio* audio_;
    std::map<std::string, iroha::MaterialHandle, std::less<>> materials_;
    std::map<std::string, iroha::SoundHandle, std::less<>> sounds_;
    lua_State* lua_ = nullptr;
    std::unique_ptr<iroha::LuaApi> api_;
    bool ok_ = false;
};

} // namespace sandbox
