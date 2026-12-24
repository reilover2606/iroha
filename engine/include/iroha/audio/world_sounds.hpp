#pragma once

/// @file world_sounds.hpp
/// @brief The sounds of the engine's own events: splashes, streams, rivers, the sea, the wind,
/// footsteps, vehicles and things knocking together, played where they happen and as loud as they are.
///
/// @code
/// sounds_ = std::move(*iroha::WorldSounds::create(*audio()));
///
/// // Each frame (after the water's addPasses, if there is water):
/// sounds_->from(*river_, riverTransform);          // its white water, and what falls into it
/// sounds_->from(*waterfall_);                      // a WaterStream, where it lands
/// sounds_->from(*ocean_);                          // the surf
/// sounds_->wind(scene_->settings.wind, view.time);
/// sounds_->walk(0, {.position = feet, .surface = iroha::StepSurface::Grass, .onGround = grounded});
/// sounds_->drive(0, *physics_, scene_->vehicle(car), alpha); // its engine and tires
/// sounds_->from(*physics_);                        // knocks: after each step, in onFixedUpdate
/// sounds_->update(deltaTime);
/// @endcode
///
/// The engine makes these sounds itself, so there is nothing to load; setSounds puts your
/// recordings in their place. What is not mentioned in a frame fades out. Main thread only.

#include "iroha/audio/audio.hpp"
#include "iroha/core/expected.hpp"
#include "iroha/core/surface.hpp"
#include "iroha/core/types.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <memory>
#include <span>
#include <string_view>

namespace iroha {

class Ocean;
class Physics;
class ShallowWater;
class WaterStream;
struct WaterNoise;
struct WaterSplash;
struct WaterStreamLanding;
struct VehicleHandle;
struct Wind;

enum class NaturalSound : u8 {
    // Once:
    SplashSmall,  ///< a pebble
    SplashMedium, ///< a bucket, a foot
    SplashLarge,  ///< a person, a barrel
    Slosh,        ///< wading, one stride
    Drip,         ///< coming out of the water
    Breaker,      ///< a wave breaking on the shore
    StepGrass,
    StepDirt,
    StepSand,
    StepGravel,
    StepStone,
    StepWood,
    StepMetal,
    StepSnow,
    StepWater,
    ImpactSoft,  ///< something falls on earth, sand, grass, snow
    ImpactStone,
    ImpactWood,
    ImpactMetal,
    // Loops:
    Trickle,   ///< a tap
    Pour,      ///< a spout
    Waterfall,
    Brook,     ///< a small stream over stones
    Rapids,
    Surf,      ///< many waves breaking, some way off
    OpenSea,   ///< waves without a shore
    Wind,      ///< stereo
    WindHowl,  ///< stereo; strong wind only
    Leaves,    ///< stereo: rustling
    EngineIdle,  ///< a car's, at 1000 rpm
    EngineCoast, ///< at 3000 rpm, turned by the car
    EnginePull,  ///< at 3000 rpm with full throttle
    TireRoll,    ///< on something hard, at 20 m/s
    TireCrunch,  ///< on gravel, earth, snow
    TireSqueal,  ///< sliding over something hard
};
inline constexpr u32 kNaturalSoundCount = 35;
[[nodiscard]] std::string_view toString(NaturalSound sound);
[[nodiscard]] constexpr bool loops(NaturalSound sound) { return sound >= NaturalSound::Trickle; }

/// @brief Make one of the engine's sounds: the same one for the same variation, on any thread.
/// Loops have no seam.
[[nodiscard]] SoundData synthesizeSound(NaturalSound sound, u32 variation = 0);

/// @brief One footfall.
struct Footstep {
    glm::vec3 position{0.f};
    StepSurface surface = StepSurface::Dirt;
    f32 speed = 1.4f;  ///< m/s of the walker: faster is louder (1.4 = a walk, 4 = a run)
    f32 weight = 1.f;  ///< 1 = a person: heavier is louder and deeper
};

/// @brief One thing knocks against another.
struct Impact {
    glm::vec3 position{0.f};
    f32 speed = 1.f;   ///< m/s at which they met
    f32 mass = 1.f;    ///< kg behind it: heavier is louder and deeper
    StepSurface a = StepSurface::Stone, b = StepSurface::Stone; ///< what the two are made of
};

/// @brief Someone on foot, for WorldSounds::walk.
struct Walker {
    glm::vec3 position{0.f};               ///< of the feet
    StepSurface surface = StepSurface::Dirt; ///< under them now
    bool onGround = true;                  ///< false in the air: it lands with a step
    f32 stride = 0.f;                      ///< meters per step; 0 = from the speed
    f32 weight = 1.f;
};

/// @brief A vehicle, for WorldSounds::drive. Usually filled in from Physics.
struct Driving {
    glm::vec3 position{0.f};
    f32 rpm = 0.f;                         ///< of the engine; 0 = it is off
    f32 throttle = 0.f;                    ///< 0 to 1: a pulling engine is louder and rougher
    f32 speed = 0.f;                       ///< m/s over the ground
    f32 slide = 0.f;                       ///< m/s, of the tire that slides the most
    StepSurface surface = StepSurface::Stone; ///< under the tires
    f32 onGround = 1.f;                    ///< the part of its wheels that are
    f32 size = 1.f;                        ///< 1 = a car, 4 = a truck, 0.3 = a motorcycle: louder and deeper
};

struct WorldSoundSettings {
    // Volumes, 1 = as loud as in nature next to the others, 0 = off.
    f32 splashes = 1.f;
    f32 water = 1.f;     ///< streams, rivers
    f32 sea = 1.f;
    f32 wind = 1.f;
    f32 footsteps = 1.f;
    f32 impacts = 1.f;   ///< things falling and knocking together
    f32 engines = 1.f;
    f32 tires = 1.f;
    /// Leaves around the listener for the wind to rustle: 0 = none, 1 = in a forest. The engine
    /// does not know where your trees are: set it from the place.
    f32 leaves = 0.f;
    /// How sheltered from the wind the listener is: 0 = in the open, 1 = behind closed doors.
    f32 shelter = 0.f;
    f32 reach = 1.f;     ///< scales the distances sounds carry
};

struct WorldSoundStats {
    u32 loops = 0;      ///< playing now
    u32 splashes = 0;   ///< played since the start
    u32 breakers = 0;
    u32 steps = 0;
    u32 impacts = 0;
    f32 gust = 1.f;     ///< the wind's push at the listener, 1 = the mean
};

class WorldSounds {
public:
    /// Makes the built-in sounds (up to a second of work, about 16 MB). `audio` must outlive it.
    [[nodiscard]] static Expected<std::unique_ptr<WorldSounds>> create(Audio& audio);
    ~WorldSounds();
    WorldSounds(const WorldSounds&) = delete;
    WorldSounds& operator=(const WorldSounds&) = delete;

    WorldSoundSettings settings;

    // -- Water. Every frame ---------------------------------------------------------------
    /// @brief The splashes of its last addPasses and the noise of its white water.
    /// `transform`: its meshes' object-to-world matrix.
    void from(const ShallowWater& water, const glm::mat4& transform = glm::mat4(1.f));
    /// @brief Where the stream lands: from a trickle to a roar, by the power of the fall.
    void from(const WaterStream& stream);
    /// @brief The sea around the listener: surf and breakers along its shores (with
    /// Ocean::setSeabed), waves elsewhere.
    void from(const Ocean& ocean);
    /// @brief Noisy water of your own (a river that is only a mesh): points along it, in world
    /// space. `id` tells one from another.
    void flow(u64 id, std::span<const WaterNoise> points);
    /// @brief A fall of your own: where it lands and how hard.
    void fall(u64 id, const WaterStreamLanding& landing);

    // -- Wind. Every frame ----------------------------------------------------------------
    /// @brief The wind in the listener's ears. With the time given to SceneView::time, its gusts
    /// come as they pass over the grass.
    void wind(const Wind& wind, f32 time);

    // -- Footsteps ------------------------------------------------------------------------
    /// @brief Someone walks: every frame. Steps come by the distance covered, and on landing.
    void walk(u32 id, const Walker& walker);

    // -- Vehicles -------------------------------------------------------------------------
    /// @brief The engine and tires of a vehicle: every frame.
    void drive(u32 id, const Driving& driving);
    /// @brief The same from its state; the size from its mass. `alpha`: as given to Scene::applyPhysics.
    void drive(u32 id, const Physics& physics, VehicleHandle vehicle, f32 alpha = 1.f);

    // -- Physics --------------------------------------------------------------------------
    /// @brief The knocks of its last step, by the surfaces, masses and speeds. After every step (from
    /// onFixedUpdate). Characters are left to walk().
    void from(const Physics& physics);

    // -- Once -----------------------------------------------------------------------------
    void splash(const WaterSplash& splash);
    /// @brief One step now, e.g. from an animation when the foot comes down.
    void step(const Footstep& step);
    /// @brief One knock. Of many in one frame, the next update plays the loudest.
    void impact(const Impact& impact);

    /// @brief Play and blend everything. Once per frame, after the above. With a deltaTime of 0
    /// (time stands still) the loops fade out.
    void update(f32 deltaTime);
    /// @brief Fade out all loops now and forget walkers.
    void clear();

    /// @brief Your sounds in place of a built-in one; of several, a random one plays (never the same twice in a
    /// row). Loops use the first. They stay yours. Empty = none: silence.
    void setSounds(NaturalSound sound, std::span<const SoundHandle> sounds);
    /// @brief Back to the built-in one.
    void resetSounds(NaturalSound sound);
    [[nodiscard]] std::span<const SoundHandle> sounds(NaturalSound sound) const;

    [[nodiscard]] const WorldSoundStats& stats() const;

private:
    struct Impl;
    explicit WorldSounds(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
