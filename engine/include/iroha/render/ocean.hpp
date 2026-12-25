#pragma once

/// @file ocean.hpp
/// @brief Deep-water ocean waves from a wind-driven spectrum, synthesized with FFTs on
/// the GPU (Tessendorf 2001), for seas and large lakes.
///
/// The sea's height and horizontal (choppy) displacement are sums of many sine waves whose
/// amplitudes come from an empirical spectrum: JONSWAP for wind sea limited by fetch (up
/// to full development), with Toba's range for the short waves and a frequency-dependent
/// directional spread around the wind (Horvath 2015). Each frame the waves are advanced in
/// frequency space and turned into displacement and slope maps by inverse FFTs, in 1 to 4
/// cascades of different tile sizes (so large swells and small ripples coexist without
/// visible tiling). Where the long waves compress the surface (crests), whitecap foam
/// builds up and decays.
///
/// The global wind (Wind: speed and direction, SceneView::wind) drives it: stronger wind
/// gives longer, higher waves, and they travel downwind. When the wind changes, the sea
/// follows over `settings.windResponse` seconds.
///
/// The ocean draws as one GpuScene instance: a grid mesh that follows the camera, dense
/// near it and stretching to the horizon, with a transmissive material (Material::
/// oceanSurface) that takes its displacement, normals and foam from the cascades at each
/// point's world position (see GpuScene::setOceanWaves). The water refracts and absorbs
/// what lies under it, scatters sunlight and skylight back up, reflects the sky, and
/// casts caustics.
///
/// With a seabed (setSeabed: the terrain's heights) the sea meets solid ground. The waves
/// fade out over the shallows, cascade by cascade, and waves that travel toward the shore
/// take over: they turn with the coast, steepen, break and run up the beach. Steep shores
/// (cliffs, rocks) turn the water back instead, and ground below sea level that the sea
/// cannot reach stays dry. The terrain itself is the application's to draw.
///
/// @code
/// ocean_ = std::move(*iroha::Ocean::create(*renderer(), *gpu_, {.level = 0.f}));
/// oceanInstance_ = *gpu_->addInstance(ocean_->mesh(), ocean_->material(), glm::mat4(1.f));
///
/// // onRender, before GpuScene::addPasses (wind: the global wind, e.g. Scene::settings.wind):
/// gpu_->setTransform(oceanInstance_, ocean_->meshTransform(cameraPosition));
/// ocean_->addPasses(f, time().delta, view.wind);
/// @endcode
///
/// Main thread only. One ocean per GpuScene.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/gpu_scene.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <memory>
#include <optional>
#include <span>
#include <string>

namespace iroha {

class Renderer;
struct FrameContext;

struct OceanDesc {
    /// Texels per side of each cascade: 64, 128, 256 or 512.
    u32 resolution = 256;
    /// Cascades, 1 to 4 (the first `cascadeCount` of `patchSizes`).
    u32 cascadeCount = 3;
    /// Tile size of each cascade in meters, largest first. Each cascade carries the waves
    /// from 6 cycles per tile of its own size up to 6 cycles per tile of the next one,
    /// so no wavelength is counted twice.
    glm::vec4 patchSizes{250.f, 17.f, 5.f, 1.5f};
    f32 level = 0.f; ///< height of the sea at rest (y)
    /// Ocean mesh: vertices per side (2 to 1024), spacing at the center (m) and the
    /// distance it reaches (m). The spacing grows exponentially from the center.
    u32 meshResolution = 256;
    f32 meshSpacing = 0.1f;
    f32 meshExtent = 6000.f;
    u32 seed = 1;
    /// The waves near a shore (used with setSeabed): texels per side (64 to 2048, a power
    /// of 2) and size (m) of the window around the camera they are computed in. Past it,
    /// only the shallows' calming of the sea remains.
    u32 shoreResolution = 1024;
    f32 shoreWindow = 512.f;
    std::string name = "ocean";
};

/// @brief The ground under and around the sea: a grid of heights, usually the vertices of
/// the terrain's mesh.
struct OceanSeabed {
    /// World height (y) of each sample, x fastest (resolution.x × resolution.y values).
    std::span<const f32> heights;
    glm::uvec2 resolution{0}; ///< samples along x and z (3 to 4096)
    f32 cellSize = 1.f;       ///< distance between samples (m)
    /// World x, z of the grid's center: sample (i, j) is at
    /// center + (vec2(i, j) - (resolution - 1) / 2) × cellSize.
    glm::vec2 center{0.f};
};

/// @brief The waves at the shore (with a seabed), per frame.
struct OceanShoreSettings {
    /// Height of the waves that reach the shore, relative to the sea's (0 = none).
    f32 waveHeight = 1.f;
    /// Water depth (m) where they begin to take over from the open sea's waves.
    /// 0 = from the sea: 15% of the peak wavelength, at least 3 × its significant height.
    f32 depth = 0.f;
    /// How far waves run up the beach (1 = Hunt's formula, 0 = a still waterline).
    f32 runup = 1.f;
    /// How much waves differ from each other and along their crests (0 = all alike).
    f32 variation = 1.f;
    /// Wave height on shores the wind blows away from, relative to those it blows onto.
    f32 leeExposure = 0.25f;
    f32 foamIntensity = 1.f;
    f32 foamDecay = 0.5f;  ///< per second
    f32 foamScale = 0.6f;  ///< size of the cells in the foam's pattern (m)
    /// Land patches smaller than this (m²) stop the waves but do not turn them toward
    /// themselves. Read by setSeabed and setLevel.
    f32 minIslandArea = 150.f;
};

/// @brief What the ocean knows about a point of its seabed (Ocean::shoreAt).
struct OceanShorePoint {
    f32 depth = 0.f;      ///< still water depth (m), negative above the sea
    f32 distance = 0.f;   ///< to the nearest waterline (m), negative on land
    f32 travelTime = 0.f; ///< seconds a wave takes to the shore, negative on land
    f32 slope = 0.f;      ///< of the shore the waves travel to (rise over run)
    bool reached = true;  ///< false in basins below sea level that the sea cannot reach
};

/// @brief The water at a point of the world (Ocean::surfaceAt).
struct OceanSurfacePoint {
    f32 height = 0.f;              ///< world y of the surface, waves included
    glm::vec3 normal{0.f, 1.f, 0.f};
    glm::vec3 velocity{0.f};       ///< of the water there: round and round with the waves (m/s)
    f32 depth = 0.f;               ///< of the water under it down to the seabed; OceanSettings::depth without one
    bool wet = true;               ///< false on dry land and in basins that the sea cannot reach
};

struct OceanSettings {
    bool paused = false;
    f32 timeScale = 1.f;
    /// Seconds for the sea to follow a change of wind (exponential approach; 0 = at once).
    f32 windResponse = 3.f;
    /// Distance over which the wind has blown over open water (m): short fetches give
    /// short, steep waves. Past about 1700 U² meters (U: wind speed in m/s, so 15 km at
    /// 3 m/s, 170 km at 10 m/s) the sea is fully developed and a longer fetch changes nothing.
    f32 fetch = 100000.f;
    /// Water depth (m): shallower than half a wavelength, waves slow down and shorten.
    f32 depth = 500.f;
    /// Wave height multiplier (1 = the spectrum's).
    f32 amplitude = 1.f;
    /// Horizontal displacement toward crests (0 = round sine waves, 1 = sharp crests;
    /// past about 1.3 crests fold over).
    f32 choppiness = 1.f;
    /// 0 = waves spread widely around the wind, 1 and more = long-crested swell aligned
    /// with it.
    f32 swell = 0.2f;
    /// JONSWAP peak enhancement (1 = Pierson-Moskowitz, 3.3 = typical wind sea).
    f32 peakEnhancement = 3.3f;
    /// Damping of waves shorter than this (m).
    f32 shortWavesFade = 0.01f;
    /// The waves repeat after this many seconds (their frequencies are rounded to it, so
    /// time can run forever without losing precision).
    f32 repeatPeriod = 200.f;

    /// Whitecaps: foam forms where the long waves (the first cascade) compress the surface
    /// below this Jacobian (1 = flat, lower = rarer foam), and fades at `foamDecay` per
    /// second. The defaults cover about 0.4% of the sea at 6 m/s, 1% at 10 and 4% at 20.
    f32 foamThreshold = 0.8f;
    f32 foamDecay = 0.8f;
    f32 foamIntensity = 1.f;
    glm::vec3 foamColor{0.9f, 0.92f, 0.92f};

    /// Water: absorption and scattering coefficients (1/m). The defaults approach a clear
    /// open ocean (deep blue); more scattering gives greener, milkier water.
    glm::vec3 absorption{0.45f, 0.07f, 0.035f};
    glm::vec3 scattering{0.004f, 0.012f, 0.018f};
    /// Sunlight through thin wave crests toward the camera (0 = none).
    f32 crestGlow = 0.6f;

    OceanShoreSettings shore;
};

/// @brief Values the CPU tracks (nothing is read back from the GPU).
struct OceanStats {
    glm::vec2 wind{0.f};       ///< the wind the sea follows now: x, z (m/s)
    f32 significantHeight = 0; ///< mean height of the highest third of the waves (m), from the spectrum
    f32 peakWavelength = 0;    ///< meters
    f32 peakPeriod = 0;        ///< seconds
    f64 time = 0.0;            ///< simulated seconds
    u32 spectrumUpdates = 0;   ///< times the spectrum was regenerated
    // With a seabed:
    f32 shoreDepth = 0;        ///< where the shore's waves take over (m), see OceanShoreSettings::depth
    f32 shoreWaveHeight = 0;   ///< mean height of the waves offshore of a shore facing the wind (m)
    f32 dryBasinArea = 0;      ///< ground below sea level that the sea does not reach (m²)
};

class Ocean {
public:
    /// Creates the cascades' images (imported into `scene`), the mesh and the material.
    /// `scene` must outlive it.
    [[nodiscard]] static Expected<std::unique_ptr<Ocean>> create(Renderer& renderer, GpuScene& scene,
                                                                const OceanDesc& desc = {});
    ~Ocean();
    Ocean(const Ocean&) = delete;
    Ocean& operator=(const Ocean&) = delete;

    OceanSettings settings;

    /// @brief Advance the waves by deltaTime × timeScale toward the given wind, update
    /// the cascades and hand them to the scene (GpuScene::setOceanWaves). Call once per
    /// frame, before GpuScene::addPasses.
    void addPasses(FrameContext& frame, f32 deltaTime, const Wind& wind);

    /// @brief The transform for the ocean's instance: centered under the camera (snapped
    /// to the mesh's central spacing) at the sea's level. The shore's window follows the
    /// last position given here: call it every frame, before addPasses.
    [[nodiscard]] glm::mat4 meshTransform(glm::vec3 cameraPosition) const;

    /// @brief Height of the sea at rest.
    [[nodiscard]] f32 level() const;
    /// With a seabed, a change of more than 2 cm moves the shores: the next addPasses
    /// recomputes them (as setSeabed).
    void setLevel(f32 level);

    /// @brief Give the sea solid ground (copied) to meet. Computes the shores on the CPU
    /// (time proportional to the samples: tens of milliseconds for 512 × 512) and
    /// uploads them. Call it again when the terrain changes. Fails with InvalidArgument
    /// for a bad size or heights that are not finite, keeping the previous seabed.
    Expected<void> setSeabed(const OceanSeabed& seabed);
    /// @brief Back to the open sea.
    void clearSeabed();
    [[nodiscard]] bool hasSeabed() const;
    /// @brief The seabed at world x, z (interpolated); nothing outside it or without one.
    [[nodiscard]] std::optional<OceanShorePoint> shoreAt(glm::vec2 xz) const;

    /// @brief Where the water is at world x, z, with its waves, `ahead` seconds after the last addPasses. The same waves
    /// as drawn, computed on the CPU: nothing is late, no matter how many points or where. Without those shorter than
    /// about 4 m, which hardly move anything. A few microseconds per point; the first call in every eighth of a second of
    /// the sea's time takes about a millisecond more. Flat water before the first addPasses.
    [[nodiscard]] OceanSurfacePoint surfaceAt(glm::vec2 xz, f32 ahead = 0.f) const;

    [[nodiscard]] MeshHandle mesh() const;
    /// The material: transmissive water (ior 1.33, roughness 0.04) with oceanSurface. Edit
    /// it with GpuScene::updateMaterial, keeping oceanSurface and the transmission; its
    /// attenuation (what caustics under the water use) follows settings.absorption.
    [[nodiscard]] MaterialHandle material() const;
    [[nodiscard]] const OceanDesc& desc() const;
    [[nodiscard]] const OceanStats& stats() const;

private:
    struct Impl;
    explicit Ocean(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
