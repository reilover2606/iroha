#pragma once

/// @file clouds.hpp
/// @brief Clouds, per frame (SceneView::clouds): layers of volumetric clouds that the camera can fly
/// through, and thin sheets of high clouds, lit by the sun and drifting with the wind.
///
/// @code
/// view.clouds = iroha::CloudSettings::sky(iroha::CloudSky::Fair);      // a whole sky
/// view.clouds.layers[0].coverage = 0.6f;                               // changed
///
/// view.clouds.enabled = true;                                          // or put together
/// view.clouds.layers = {iroha::CloudLayer::of(iroha::CloudType::Stratocumulus)};
/// view.clouds.sheets = {iroha::CloudSheet::of(iroha::CloudSheetType::Cirrus)};
///
/// view.clouds = iroha::CloudSettings::mix(fair, storm, t);             // the weather turns
/// @endcode
///
/// All lengths are meters, and heights are world Y.

#include "iroha/core/types.hpp"
#include "iroha/render/handles.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <vector>

namespace iroha {

/// @brief Kinds of volumetric clouds. Each is a set of values for CloudLayer, to start from.
enum class CloudType : u8 {
    FairCumulus,    ///< small, flat cotton balls of a fine day
    Cumulus,        ///< heaped clouds with flat bases
    ToweringCumulus,///< cumulus congestus: as tall as they are wide, or taller
    Cumulonimbus,   ///< thunderstorms: dark bases, towers up to 11 km, spread out into anvils
    Stratocumulus,  ///< a low, lumpy sheet with gaps
    Stratus,        ///< a low, gray, even sheet. With `base` near the ground: hill fog
    Nimbostratus,   ///< thick, dark rain clouds over all of the sky
    Altocumulus,    ///< fields of small puffs at medium height, often in rows
    Altostratus,    ///< an even veil at medium height, the sun a dim spot
};
inline constexpr u32 kCloudTypeCount = 9;

/// @brief One layer of volumetric clouds. Layers may overlap; up to CloudSettings::kMaxLayers.
struct CloudLayer {
    CloudType type = CloudType::Cumulus; ///< what mix() pairs layers by; the values below decide how it looks
    f32 base = 1200.f;           ///< height of the undersides
    f32 thickness = 1800.f;      ///< from there to the tallest tops
    /// Share of the sky that clouds take, about: 0 = none, 1 = closed.
    f32 coverage = 0.4f;
    /// How much the coverage differs from region to region (each some ten clouds wide): 0 = the
    /// same everywhere, 1 = clear in places and closed in others.
    f32 variation = 0.4f;
    f32 size = 2500.f;           ///< width of a typical cloud, with the gap beside it
    f32 density = 0.05f;         ///< extinction (1/m) at the core. 0.01 is a thin mist, 0.1 as thick as clouds get
    /// How much a cloud's height follows its width: 0 = all tops are level (stratus), 1 = domes and
    /// towers (cumulus).
    f32 relief = 0.8f;
    f32 bottomFade = 0.08f;      ///< share of the height over which the undersides thicken: small = flat, sharp bases
    f32 topFade = 0.45f;         ///< and the tops thin out: small = a flat lid
    f32 softness = 0.4f;         ///< how gradually clouds end to the sides: 0.1 = steep walls, 1 = no edges to speak of
    f32 billows = 0.7f;          ///< how deep the large bulges cut into the shape, 0..1
    f32 detail = 0.5f;           ///< and the small ones, 0..1
    f32 wisps = 0.2f;            ///< small ones are 0 = round like a cauliflower, 1 = torn like smoke
    f32 anvil = 0.f;             ///< how far the tops spread sideways, 0..1 (Cumulonimbus)
    f32 rain = 0.f;              ///< 0..1: darker, denser clouds, most at the bottom
    /// Clouds in rows: length over width along streakDirection (degrees around +Y, as Wind::direction).
    f32 stretch = 1.f;
    f32 streakDirection = 0.f;
    f32 windScale = 1.5f;        ///< the layer's speed, times SceneView::wind's (higher up it blows harder)
    f32 lean = 300.f;            ///< m that the tops are blown ahead of the bases
    bool followsMap = true;      ///< CloudSettings::map applies to it

    static CloudLayer of(CloudType type);
};

/// @brief Kinds of thin, high clouds.
enum class CloudSheetType : u8 {
    Cirrus,       ///< fine streaks of ice
    Cirrocumulus, ///< ripples and grains ("mackerel sky")
    Cirrostratus, ///< a milky veil
};
inline constexpr u32 kCloudSheetTypeCount = 3;

/// @brief One thin sheet of high clouds: a curved surface without thickness, much cheaper than a layer.
struct CloudSheet {
    CloudSheetType type = CloudSheetType::Cirrus;
    f32 height = 8000.f;
    f32 coverage = 0.5f;         ///< 0..1
    f32 thickness = 0.5f;        ///< optical: how much light the thickest parts take, 1 = about two thirds
    f32 size = 12000.f;          ///< width of its patterns
    f32 stretch = 1.f;           ///< length over width along streakDirection
    f32 streakDirection = 20.f;
    f32 windScale = 3.f;

    static CloudSheet of(CloudSheetType type);
};

/// @brief Clouds drawn by the application instead of by chance: a texture over a region of the world,
/// for the layers with CloudLayer::followsMap.
///
/// Red: coverage 0..1, in place of CloudLayer::coverage. Green: height, times the layer's (0..1).
/// Blue: rain 0..1, added to CloudLayer::rain. Outside of the region, and toward its edges, the
/// layers follow their own values. Paint it, or change it while the game runs (GpuScene::updateTexture).
struct CloudMap {
    TextureHandle texture;       ///< unset = no map. Created with srgb = false
    glm::vec2 center{0.f};       ///< world x, z of its middle
    glm::vec2 size{40000.f};     ///< world size; u runs along +X, v along +Z
};

/// @brief How much work goes into the clouds: CloudSettings::setQuality.
enum class CloudQuality : u8 {
    Low,       ///< a quarter of the resolution, few steps: laptops, or skies that are only a backdrop
    Medium,    ///< the default
    High,      ///< finer steps, every pixel every frame
    Cinematic, ///< full resolution and very fine steps: pictures and films, not games
};

/// @brief Whole skies to start from.
enum class CloudSky : u8 {
    Clear,      ///< a few streaks of cirrus
    Fair,       ///< small cumulus
    Scattered,  ///< cumulus of all sizes under cirrus
    Broken,     ///< stratocumulus with gaps
    Overcast,   ///< closed stratus
    Rain,       ///< nimbostratus
    Storm,      ///< thunderstorms over cumulus
    Mackerel,   ///< rows of altocumulus and cirrocumulus
    Veiled,     ///< altostratus and cirrostratus: a dim sun
};
inline constexpr u32 kCloudSkyCount = 9;

struct CloudSettings {
    static constexpr u32 kMaxLayers = 4;
    static constexpr u32 kMaxSheets = 3;

    bool enabled = false;
    std::vector<CloudLayer> layers = {CloudLayer{}}; ///< the first kMaxLayers count
    std::vector<CloudSheet> sheets;                  ///< the first kMaxSheets count
    CloudMap map;

    glm::vec3 albedo{1.f};       ///< color of the clouds themselves (1 = white water droplets)
    f32 sunScale = 1.f;          ///< multiplier of the sunlight in them
    f32 ambientScale = 1.f;      ///< and of the light from the sky and the ground
    /// Henyey-Greenstein anisotropy: how strongly light goes on forward, for the silver lining
    /// around the sun.
    f32 anisotropy = 0.8f;
    /// Distance (m) at which about two thirds of a cloud have taken on the color of the sky behind it.
    f32 hazeDistance = 45000.f;
    f32 maxDistance = 120000.f;  ///< clouds beyond are not drawn
    f32 planetRadius = 6371000.f;///< clouds sink below the horizon with distance
    f32 groundLevel = 0.f;       ///< height of the ground or sea where the scene has none: hides what is below the horizon

    /// How fast clouds change shape, times the usual. They drift with SceneView::wind either way.
    f32 evolution = 1.f;
    f32 timeScale = 1.f;         ///< speed of drift and change, e.g. 30 for a time-lapse
    glm::vec2 offset{0.f};       ///< shifts the pattern (m): another sky from the same settings

    // -- On the rest of the scene.
    bool shadows = true;         ///< the clouds dim the sun and the moon on the ground, in the fog, on the water...
    f32 shadowStrength = 1.f;    ///< 0..1
    /// Half the side (m) of the area around the camera whose shadows have the full resolution. Eight
    /// times as far they are coarse, and beyond, the ground gets the average.
    f32 shadowDistance = 8000.f;
    u32 shadowResolution = 512;  ///< texels along that side: 128 to 2048
    /// The clouds are part of the sky's ambient light and reflections (AmbientMode::Environment).
    bool lightEnvironment = true;

    // -- Quality. See setQuality.
    u32 resolutionDivisor = 2;   ///< the clouds' image is this much smaller than the screen: 1, 2 or 4
    /// Compute one pixel in four of that image per frame, and take the others from the last frames.
    bool interleaved = true;
    u32 steps = 96;              ///< most samples along each pixel's ray
    f32 stepGrowth = 0.015f;     ///< distance between samples, over the distance from the camera
    u32 lightSteps = 6;          ///< samples toward the sun from each of them, 1..12
    /// Weight of a new sample over the picture gathered from earlier frames: less is smoother, more
    /// follows quick changes of light sooner.
    f32 response = 0.25f;

    void setQuality(CloudQuality quality);
    static CloudSettings sky(CloudSky sky);
    /// @brief The weather on the way from `a` (t = 0) to `b` (t = 1): layers and sheets of the same
    /// type turn into each other, others grow or dissolve. Everything that is not weather (quality,
    /// distances, map) is a's, with t < 1.
    static CloudSettings mix(const CloudSettings& a, const CloudSettings& b, f32 t);
};

} // namespace iroha
