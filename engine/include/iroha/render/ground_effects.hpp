#pragma once

/// @file ground_effects.hpp
/// @brief What vehicles leave on the ground and throw into the air: skid marks, tire tracks and ruts
/// in snow, sand and mud; tire smoke, dust, powder, spray, stones and sparks.
///
/// Tracks are bands projected onto whatever the camera sees there, so they follow any ground, also
/// a displaced one, and need nothing from its mesh or material. They darken it, cover it with a color
/// of their own, or press a groove into it whose walls catch the light and hide its floor.
/// Puffs are worked out on the GPU from how they started; nothing is simulated per puff.
///
/// @code
/// effects_ = std::move(*iroha::GroundEffects::create(*renderer()));
///
/// // onRender, after Scene::applyPhysics(alpha) and before GpuScene::addPasses:
/// effects_->from(*physics_, scene_->vehicle(car), alpha, deltaTime);   // each vehicle
/// effects_->addPasses(f, view, deltaTime);
///
/// // Or by hand: a sledge, a landing, a grinding rail.
/// effects_->track(id, {.position = p, .across = 0.1f * right, .look = {.darken = 0.3f, .depth = 0.05f}});
/// effects_->puff({.kind = iroha::PuffKind::Dust, .position = p, .velocity = {0.f, 1.f, 0.f}, .count = 20.f});
/// @endcode
///
/// Main thread only.

#include "iroha/core/expected.hpp"
#include "iroha/core/surface.hpp"
#include "iroha/core/types.hpp"
#include "iroha/physics/physics.hpp"

#include <glm/vec3.hpp>

#include <array>
#include <functional>
#include <memory>
#include <string>

namespace iroha {

class Renderer;
struct FrameContext;
struct SceneView;

/// @brief What a band on the ground looks like where it is at full strength.
struct TrackLook {
    f32 darken = 0.f;           ///< of the light the ground sends back, the part that is gone: rubber 0.6, wet sand 0.3
    glm::vec3 color{0.f};       ///< what covers the ground (linear albedo) ...
    f32 cover = 0.f;            ///< ... and how much of it: mud on a road 0.6
    f32 depth = 0.f;            ///< meters it is pressed in: a rut
    f32 tread = 0.f;            ///< 0 to 1: how clearly the tire's pattern shows
};

/// @brief What each kind of ground does under a wheel.
struct GroundLook {
    TrackLook track;             ///< left by rolling over it
    TrackLook skid;              ///< left by sliding, on top
    glm::vec3 dust{0.4f};        ///< color of what is thrown up (linear albedo)
    f32 dustRolling = 0.f;       ///< how much of it by driving fast, 1 = a dry dirt road
    f32 dustSliding = 0.f;       ///< by a wheel that slides or spins
    f32 stones = 0.f;            ///< stones, clods or lumps thrown by a wheel that slides
    f32 smoke = 0.f;             ///< the tire smokes when it slides: 1 on asphalt
    f32 powder = 0.f;            ///< 0 = dust hangs in the air, 1 = it falls like snow
    f32 carry = 0.f;             ///< how much sticks to the tires and is left on the next hard ground
};

enum class PuffKind : u8 {
    Smoke,  ///< rises and spreads for seconds
    Dust,   ///< spreads low and settles
    Powder, ///< snow: falls quickly
    Spray,  ///< fine drops off a wet road
    Stones, ///< solid bits that fly and fall: stones, clods, lumps of snow, bits of glass
    Sparks, ///< glow, fly and die
};

/// @brief Something thrown into the air, over a short time.
struct GroundPuff {
    PuffKind kind = PuffKind::Dust;
    glm::vec3 position{0.f};
    glm::vec3 path{0.f};         ///< how far the source moved while it threw it, up to `position`
    glm::vec3 velocity{0.f};     ///< m/s, of all of it
    f32 spread = 0.5f;           ///< m/s, at random on top
    f32 radius = 0.15f;          ///< meters around the position, and the size of a new puff
    glm::vec3 color{0.6f};       ///< linear albedo; of sparks, the light's color
    f32 opacity = 0.35f;         ///< of a new puff
    f32 count = 10.f;            ///< of puffs or bits; what is less than one adds up from call to call
    f32 life = 0.f;              ///< seconds; 0 = as suits the kind
    f32 duration = 0.f;          ///< seconds it takes to throw it
};

/// @brief One place along a band on the ground.
struct TrackPoint {
    glm::vec3 position{0.f};          ///< on the ground, in the middle of the band
    glm::vec3 normal{0.f, 1.f, 0.f};
    glm::vec3 across{0.1f, 0.f, 0.f}; ///< to its right edge: half as long as it is wide
    f32 strength = 1.f;               ///< 0 to 1; between two points it blends
    TrackLook look;
};

struct GroundEffectsDesc {
    u32 maxTrackPoints = 24576; ///< one per 0.3 m or so and wheel; the oldest fade away first
    u32 maxPuffs = 16000;       ///< in the air at once, with stones and sparks
    std::string name = "ground effects";
};

struct GroundEffectsSettings {
    bool tracks = true;
    bool puffs = true;
    f32 trackLife = 0.f;       ///< seconds until a track has faded: falling snow, rain. 0 = until its place is needed
    f32 trackDistance = 120.f; ///< meters from the camera at which tracks have faded out
    f32 grooveDistance = 30.f; ///< closer than this, ruts have depth; beyond, only shaded walls
    f32 reach = 0.12f;         ///< meters above and below the band that take it: more where the visible ground
                               ///< strays from the solid one, less if things on the ground get marked
    f32 amount = 1.f;          ///< scales the number of puffs
    f32 opacity = 1.f;         ///< scales how dense smoke and dust are
    f32 wetness = 0.f;         ///< 0 to 1: wheels throw spray on hard ground, and neither smoke nor dust
    f32 puffDistance = 150.f;  ///< meters from the camera beyond which vehicles throw up nothing

    /// What each StepSurface does. Change it to suit your ground: red sand, black earth.
    std::array<GroundLook, kStepSurfaceCount> looks = defaultLooks();
    [[nodiscard]] static std::array<GroundLook, kStepSurfaceCount> defaultLooks();
    /// Instead of `looks`, if set: by place, e.g. from the terrain's own colors.
    std::function<GroundLook(const glm::vec3& position, StepSurface surface)> lookAt;
};

struct GroundEffectsStats {
    u32 trackPoints = 0; ///< kept
    u32 tracksDrawn = 0; ///< pieces between two points in the last view
    u32 bursts = 0;
    u32 puffs = 0;       ///< in the air, at most
};

class GroundEffects {
public:
    /// Draws through pass hooks (AfterOpaque and AfterTransparency) while it exists.
    /// `renderer` must outlive it.
    [[nodiscard]] static Expected<std::unique_ptr<GroundEffects>> create(Renderer& renderer, const GroundEffectsDesc& desc = {});
    ~GroundEffects();
    GroundEffects(const GroundEffects&) = delete;
    GroundEffects& operator=(const GroundEffects&) = delete;

    GroundEffectsSettings settings;

    /// @brief What a vehicle's wheels do to the ground, for `deltaTime` seconds. `alpha` as for
    /// Physics::wheel. On ground that moves (a ferry's deck) it leaves no tracks. Invalid handles are ignored.
    void from(const Physics& physics, VehicleHandle vehicle, f32 alpha, f32 deltaTime);
    /// @brief The same for every vehicle there is.
    void from(const Physics& physics, f32 alpha, f32 deltaTime);

    /// @brief Go on with the band `id` to this point: call it each frame, points close together are
    /// merged. The first call of an id, or one after endTrack, begins a new band.
    void track(u64 id, const TrackPoint& point);
    void endTrack(u64 id);
    void puff(const GroundPuff& puff);
    void clear();

    /// @brief Move time on. Once per frame, before GpuScene::addPasses. The view's wind carries the puffs.
    void addPasses(FrameContext& frame, const SceneView& view, f32 deltaTime);

    [[nodiscard]] const GroundEffectsStats& stats() const;

private:
    struct Impl;
    explicit GroundEffects(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
