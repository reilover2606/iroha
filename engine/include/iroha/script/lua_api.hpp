#pragma once

/// @file lua_api.hpp
/// @brief The engine for Lua scripts: functions added to a Lua state the application has.
///
/// The application keeps its scripting: it makes the state, loads the scripts and decides when they
/// run. This adds one table, `iroha`, with which they find and move entities, play animations and
/// sounds, walk characters, cast rays and hear of collisions. docs/scripting.md lists it all.
///
/// @code
/// // Once, on a state of Lua 5.4 made by hand, by sol2 (`lua.lua_state()`) or by another library:
/// lua_ = *iroha::LuaApi::install(L, {.scene = scene_.get(), .audio = audio(), .input = &input()});
///
/// void onFixedUpdate(f64 dt) override {
///     scene_->stepPhysics(static_cast<f32>(dt));
///     lua_->fixedUpdate(static_cast<f32>(dt)); // collisions
/// }
/// void onUpdate(f64 dt) override {
///     lua_->update(static_cast<f32>(dt));      // timers, other events
/// }
/// @endcode
///
/// In the library `iroha::lua`, apart from the engine: link it beside `iroha::iroha`. It uses Lua's
/// own C interface only, so it goes together with any binding library.

#include "iroha/audio/audio.hpp"
#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/physics/physics.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/scene/components.hpp"

#include <glm/vec3.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

struct lua_State;

namespace iroha {

class Input;
class Scene;

struct ModelData;

/// @brief What scripts get. A part left null or false is missing from the table.
struct LuaApiDesc {
    Scene* scene = nullptr; ///< iroha.scene and entities; its Physics (Scene::setPhysics), if any, is iroha.physics
    Audio* audio = nullptr; ///< iroha.sound
    Input* input = nullptr; ///< iroha.input
    bool physics = true;    ///< false: no iroha.physics, bodies or characters, though the scene has them
    bool world = true;      ///< false: no iroha.world (wind, sky)

    /// The global variable that holds the table. Empty: none; put it where you want with push().
    std::string global = "iroha";

    // What a name in a script stands for ("spawn('oak')"). Return an invalid handle for a name you do
    // not know: the script gets an error. Unset: scripts cannot use these at all.
    std::function<ModelHandle(std::string_view name)> model;
    std::function<MeshHandle(std::string_view name)> mesh;
    /// The same model as it was loaded, for clothes: entity:dress. Null = unknown. It is only looked at during the call.
    std::function<const ModelData*(std::string_view name)> modelData;
    std::function<MaterialHandle(std::string_view name)> material;
    std::function<SoundHandle(std::string_view name)> sound;
    std::function<CollisionGeometryHandle(std::string_view name)> geometry;

    /// How deep a point (world space) is under water, meters, 0 = not: iroha.world.waterDepth.
    std::function<f32(const glm::vec3& point)> waterDepth;

    /// Give scripts the application's own vector type: push exactly one value. Unset: iroha.vec3.
    /// Taking vectors needs no hook: anything with x, y and z will do.
    std::function<void(lua_State* L, const glm::vec3& v)> pushVector;

    /// An error in a function the engine called (an event, a timer), with its traceback. Default: the
    /// log. An error in something a script calls goes to that script, as usual in Lua.
    std::function<void(std::string_view message)> onError;
};

/// @brief The engine's table in one Lua state. Main thread only.
///
/// It may go before the Lua state or after it. Once it is gone, what scripts still hold raises an error
/// when used. The scene, audio and input must outlive it.
class LuaApi {
public:
    [[nodiscard]] static Expected<std::unique_ptr<LuaApi>> install(lua_State* L, LuaApiDesc desc);
    ~LuaApi();
    LuaApi(const LuaApi&) = delete;
    LuaApi& operator=(const LuaApi&) = delete;

    /// @brief After each Scene::stepPhysics: "touch" and "touchEnd", "break" and "fixedUpdate".
    void fixedUpdate(f32 dt);
    /// @brief Once per frame, after Scene::animate if there is one: timers, "animationEnd",
    /// "destroy", finished sounds and "update". `dt`: seconds of game time (0 while paused).
    void update(f32 dt);

    /// @brief Push the `iroha` table onto the stack, to put it elsewhere or add to it.
    void push(lua_State* L) const;
    /// @brief Push an entity as scripts know it (nil for kNullEntity). The same entity is the same value.
    void push(lua_State* L, Entity entity) const;
    /// @brief Push a vector: LuaApiDesc::pushVector, or an iroha.vec3.
    void push(lua_State* L, const glm::vec3& v) const;
    /// @brief The entity at a stack index, kNullEntity if there is none.
    [[nodiscard]] Entity toEntity(lua_State* L, int index) const;
    /// @brief The vector at a stack index: any table or object with x, y, z, or an array of three.
    [[nodiscard]] std::optional<glm::vec3> toVector(lua_State* L, int index) const;

    /// @brief Listeners, timers and pending sounds: a number that only grows is a script that forgets them.
    [[nodiscard]] usize callbackCount() const;

private:
    struct Impl;
    explicit LuaApi(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
