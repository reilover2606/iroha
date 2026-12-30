// iroha sandbox: a small app that exercises the engine hooks.
//
// M16 frame:
//   Scene::update() pushes changed transforms, meshes, lights and fog volumes to the
//   GpuScene, then PostProcess::prepare picks the TAA jitter and pre-exposure of the
//   view, and GpuScene::addPasses records:
//     environment (when the sky changed: the sky captured into a cube map, prefiltered
//     reflections and SH irradiance for image-based ambient light) -> reset counts -> cull (camera, shadow and caustic views) -> light clusters -> sun
//     cascades, spot shadow maps and point-light cube maps (six faces in one layered pass) -> caustics (the sun's view of opaque depth and of the
//     transmissive surfaces, photons refracted and splatted into the caustic map and
//     volume) -> fog scatter (froxels lit by the lights, shadows, caustics and ambient,
//     blended with the reprojected last frame) -> fog integrate -> draw (opaque, masked,
//     sky; fog applied) into an RGBA16F HDR target (pre-exposed radiance) and an RG16F
//     velocity target -> refraction background (mipmapped copy of the HDR target) ->
//     transmission (refracting surfaces) -> OIT accumulate and composite (blended
//     surfaces, weighted blended order-independent transparency) -> light sources (bulbs
//     of point and spot lights) -> sun shafts (sky coverage at half resolution, blurred
//     toward the sun, added as lit haze)
//   PostProcess::addPasses: depth of field -> TAA -> motion blur -> bloom -> lens flare
//     (ghosts and halo at quarter resolution) -> diffraction spikes (half-resolution
//     streaks) -> histogram -> exposure -> tonemap (with lens dirt) -> Oklab grading
//     (lightness, contrast, chroma, hue, tints) -> FXAA -> color quantization (levels or
//     palette, dithered) -> readback, into an image encoded for the display:
//     RGBA8 sRGB (SDR), A2B10G10R10 PQ / BT.2020 (HDR10) or RGBA16F linear (scRGB)
//   hdr preview (compute, app shader, --hdr-preview or captures in HDR)  HDR10/scRGB ->
//     RGBA8 sRGB, an SDR view of the HDR signal
//   false color (compute, optional app shader)  HDR -> RGBA8, stops from middle grey
//   present (blit)     -> swapchain, then the engine composites the debug UI on top
//
// Light is in physical units: the sun is ~110 000 lux, the sky ~12 000 cd/m², and the
// camera (aperture, shutter, ISO) or auto exposure maps them to the display.
//
// Controls:
//   right mouse + WASD/QE   fly the active camera (Shift = faster, wheel = speed)
//   C                       switch to the next camera
//   L                       add a point light in front of the camera
//   F                       frame everything
//   Esc                     quit
//   F11                     toggle fullscreen
//   F12                     screenshot to screenshots/ (the whole screen; a region from
//                           the GUI's Display panel)
//   P                       pause / resume simulation time
//   F5                      recompile every shader now
//   drop a .gltf / .glb     load it (decoded on a worker thread)
//   drop a .hdr / .ktx2     use it as the sky (equirectangular)
//
// Command line:
//   --model PATH    load a glTF model (repeatable; default: assets/test_scene.glb)
//   --grid N        place an N x N grid of copies of every loaded model
//   --lights N      add N random point lights over the scene (clustered lighting stress test)
//   --sky PATH      equirectangular .hdr, .ktx2 (or LDR) image for the sky
//   --sun AZ,EL     sun azimuth and elevation in degrees (default 50,50)
//   --view X,Y,Z,TX,TY,TZ  start the editor camera at X,Y,Z looking at TX,TY,TZ
//   --frames N      quit after N frames (smoke tests / CI)
//   --size WxH      window size (default 1600x900)
//   --strict        exit with code 3 if the Vulkan validation layer reported errors
//   --no-gui        disable the Dear ImGui debug UI
//   --capture F     screenshot frame 30 (or the last frame of a shorter --frames run) to
//                   F, a .png or .ppm (Renderer::requestScreenshot: after post-processing,
//                   without the debug UI)
//   --capture-frame N  that frame instead
//   --capture-region X,Y,W,H  capture only that rectangle (pixels from the top left)
//   --gui-max-textures N   textures the debug UI can show at once (default 1024)
//   --world-offset X,Y,Z   move the scene and camera far from the origin (precision checks)
//   --debug-view N  start with a debug view (0 lit, 1 base color, 2 normals, ... 21)
//   --no-cull       start with GPU frustum culling off
//   --no-occlusion  draw also what is hidden behind other objects (SceneView::occlusionCulling)
//   --no-masked-prepass  draw alpha-masked surfaces in one pass with discard (no depth prepass)
//   --no-shadows    start with shadows off
//   --min-caster-texels N  shadow casters fewer shadow-map texels across are skipped
//                   (default 2, 0 = draw all)
//   --paused        start with simulation time paused (deterministic captures)
//   --self-test     exercise runtime paths: async model load and removal, re-instancing,
//                   material edits, light, fog volume and camera add / remove,
//                   re-parenting, every anti-aliasing mode, tonemapper and exposure mode,
//                   environment refiltering, the ambient fallbacks, a KTX2 (Basis
//                   Universal) sky, shallow water and the FFT ocean. Exits with code 4
//                   if a check fails. Use with --strict and --frames 40.
//   --preset NAME   lighting and camera preset: day (default), sunset, night
//   --tonemapper T  none, reinhard, aces, agx (default), neutral
//   --aa MODE       none, fxaa, taa (default)
//   --texture-compression C  KTX2 (Basis Universal) transcode target: bc, astc, etc2, none
//                   (default: the best the GPU supports)
//   --auto-exposure histogram-based exposure instead of the camera's settings
//   --false-color   start with the exposure false-color view
//   --aperture N    camera f-stop (e.g. 1.4 for shallow depth of field)
//   --focus M       camera focus distance in meters
//   --focal-length MM  camera focal length in millimeters (sets the field of view)
//   --auto-focus    focus on whatever is at the center of the screen
//   --shutter S     camera shutter time in seconds (longer = more motion blur, brighter)
//   --no-dof, --no-motion-blur, --no-bloom   turn an effect off
//   --no-lens-flare, --no-lens-dirt          turn lens flare (ghosts, halo) or lens dirt off
//   --flare-intensity X  share of a source's light per ghost (default 2e-4)
//   --quantize MODE color quantization: off (default), levels, palette
//   --levels R,G,B  levels per channel for --quantize levels (default 8,8,4: 256 colors)
//   --palette FILE  quantize to a palette (.hex, .gpl, Paint.NET .txt or an image of up to
//                   256 colors; default with --quantize palette: assets/test_palette.hex)
//   --dither NAME   quantization dither: none (keep banding), bayer (default), blue-noise
//                   (void-and-cluster)
//   --bayer-size N  Bayer matrix size: 2, 4 or 8 (default)
//   --oklab         turn on color grading in Oklab after tonemapping (the defaults change
//                   nothing; each option below also turns it on):
//   --oklab-lightness X  multiply Oklab lightness (default 1)
//   --oklab-contrast X   contrast around 18% grey (default 1)
//   --oklab-chroma X     multiply chroma (0 = greyscale, default 1)
//   --oklab-vibrance X   extra chroma for muted colors (default 0)
//   --oklab-hue DEG      rotate hues (default 0)
//   --oklab-tint A,B     Oklab a, b tint (white balance, e.g. 0.02,0.03 for warmer)
//   --no-gamut-mapping   clip per channel instead of lowering chroma to fit the display
//   --shallow-water a 10 m pond simulated with the shallow water equations behind the
//                   scene (a dam break, a spring), and the camera looking at it
//   --water-cells N pond resolution, N x N cells (default 128)
//   --water-open    the pond's edges let water out instead of reflecting it
//   --water-rain    raindrops on the pond
//   --river         a river with rapids, rocks and a waterfall, and the camera on it
//   --faucet        a tap running into a sink, and the camera on it
//   --wading        a pool with a robot wading through it, balls thrown in, a floating crate
//   --sounds        a humming ball that circles the scene, and music (made in code)
//   --no-audio      without sound
//   --physics       a yard with crates, a wrecking ball, a door, stairs, a lift and a robot that walks
//                   (arrows: walk it, Space: jump, B: throw a ball)
//   --floaters      a boat, a raft, crates and buoys on the ocean's waves (implies --ocean; also with --shore)
//   --ocean-test    check that Ocean::surfaceAt is the sea as drawn and that things float on it (implies
//                   --floaters --shore). Needs --frames 110
//   --clouds NAME   a sky with clouds: clear, fair, scattered, broken, overcast, rain, storm, mackerel or
//                   veiled
//   --moon AZ,EL,LUX   a moon beside the sun
//   --day S,T       a day takes S seconds, starting at T (0 = sunrise, 0.25 = noon, 0.5 = sunset)
//   --cloud-quality N   0 = low, 1 = medium (default), 2 = high, 3 = cinematic
//   --cloud-test    check that the clouds cover, light, hide and hold still as they should. Needs --frames 500
//   --cloud-gallery DIR   a picture of each kind of sky into DIR. Needs --frames 200
//   --cloth         a flag, washing, a curtain, a laid table, a hammock and a cart under sail, in the wind
//   --ragdolls      robots that are knocked down, fall down stairs, hang from a bar, and get up again
//   --ragdoll-test  check ragdolls (needs a graphics card), and quit
//   --crash N       --vehicles, with the car going into a concrete block at N m/s
//   --trains        an oval of track with a platform and a siding, a passenger train and a shunter
//   --rush N        --trains, at N m/s without stopping: from 21 or so they leave the curve
//   --train-time N  --trains, N seconds later
//   --wreck         --trains, with the switches set to the siding where the freight cars stand
//   --vehicles      a car, a motorcycle and a truck with a trailer on a course with a jump, crates, gravel
//                   and snow (arrows: drive, Space: hand brake, C: the next one, R: back on the wheels)
//   --script F      run a Lua file with the engine's functions (docs/scripting.md), e.g. assets/scripts/guard.lua
//   --script-test   check those functions as far as they need no scene, and exit (no window)
//   --physics-test  drop, stack, walk, float and measure, and exit (no window)
//   --clothes       people in shirt, skirt and cape who walk, run, spin, bend, wave and sit
//   --clothes-test  dress a mannequin, move it, and check that its clothes stay on and outside (no window)
//   --cloth-test    hang, drape, blow, pull and tear cloth, and exit (no window)
//   --vehicle-scene-test  check vehicles' lamps, tracks and damage in a scene, and exit; part of --self-test
//   --clothes-scene-test  check Scene::dress and what is drawn of it, and exit; part of --self-test
//   --cloth-scene-test  check cloth that is an entity, and what is drawn of it, and exit; part of --self-test
//   --rail-test     tracks, switches, couplers, brakes and derailments, and exit (no window)
//   --rail-scene-test  check cars, tracks and switches in a scene, and exit; part of --self-test
//   --vehicle-test  accelerate, brake, turn, climb, jump and lean, and exit (no window)
//   --sound-test    measure the mixer's output and exit (no window, no sound device)
//   --sound-demo F  mix three minutes of examples into the WAV file F and exit
//   --ocean         an FFT ocean around the scene (sea level -3 m), and the camera looking
//                   out to sea
//   --ocean-resolution N  texels per side of each ocean cascade: 64 to 512 (default 256)
//   --shore         a coast in that ocean (a beach, cliffs, rocks), and the camera on its beach
//   --wind S,DEG[,T] global wind: speed in m/s and the direction it blows toward in degrees
//                   (0 = +X, 90 = +Z; default 5,0), and the gusts' turbulence (0..1,
//                   default 0.5); drives the ocean's waves and sways vegetation
//   --no-spikes     start with diffraction spikes off
//   --spike-points N     4 or 6 point diffraction spikes (default 6)
//   --light-source-radius X  radius of the visible bulb of point and spot lights in meters
//                   (default 0.03; 0 = lights not drawn)
//   --no-fog        start with volumetric fog off
//   --fog-density D height fog extinction in 1/m (overrides the preset's)
//   --fog-volume    add a glowing box of fog over the scene
//   --no-oit        alpha blend blended surfaces in draw order instead of weighted blended OIT
//   --no-refraction transmissive surfaces do not refract (no background copy)
//   --no-caustics   start with caustics off
//   --no-sun-shafts start with sun shafts off
//   --no-subsurface start with subsurface scattering off (subsurface materials shade with plain diffuse)
//   --no-reflections  start with screen-space reflections off (the environment alone)
//   --ray-reflections   ray-traced reflections (needs a GPU with ray queries); --reflection-bounces N mirrors
//                   deep; --shade-reflections: every hit anew, also what is on screen
//   --mirrors       a room with facing mirrors, metals, someone walking, and the viewer, whom only the
//                   mirrors show (turns ray-traced reflections on; --mirrors-behind: the picture in the big
//                   mirror seen directly, to compare)
//   --mirror-test   check that the big mirror's picture is what is seen from behind it, then quit
//   --probes        a mirrored room beside the scene with two local reflection probes (a box
//                   inside, an ellipsoid at its opening), and the camera looking in
//   --no-probes     start with reflection probes off (with --probes: the room lit by the sky's
//                   reflections alone, to compare)
//   --gi            ray-traced global illumination (needs a GPU with ray queries; --probes has a
//                   closed-in room to see it in)
//   --gi-probes     the same, with its probes drawn as spheres
//   --gi-grids N, --gi-rays N   probe grids (1..6) and rays per probe (32..512)
//   --hall          a closed hall at night, lit by twelve candles, with a figure pacing in it: the
//                   hard case for global illumination (use with --preset night --gi), and the camera inside
//   --hall-dark N   put its candles out at frame N
//   --max-frame-delta S  a frame advances time by at most S seconds: when all take longer, runs repeat exactly
//   --walk M,D        the camera walks M meters and turns D degrees every frame
//   --churn N,F       N patches of ground beside the scene, replaced every frame (until frame F)
//   --shadow-margin F  how much more than needed sun shadow maps cover, to stay in place (0 = follow the camera)
//   --no-shadow-stagger  far sun shadows follow moving casters every frame
//   --no-shadow-split  draw still and moving shadow casters together
//   --town          a hundred houses with things in them, for occlusion culling
//   --occlusion-test  move and cut a camera through the town (implies --town --paused) with
//                   occlusion culling, then again without, and compare every frame; needs
//                   --frames 110. Exits with code 4 when a pixel differs
//   --ruins         walls of rough bricks, 3 million triangles, for cluster culling
//   --cluster-test  move and cut a camera through the ruins (implies --ruins --paused) with cluster
//                   culling, then again without, and compare every frame, lit and as normals;
//                   needs --frames 110. Exits with code 4 when a pixel differs
//   --geometry-test  create and destroy meshes, and check the memory of the vertex and index buffers;
//                   quits when it is done, about 300 frames. Exits with code 4 on a failed check
//   --no-sparse-geometry  GpuSceneConfig::sparseGeometry off: copy those buffers to larger and smaller ones
//   --cluster-commands N  GpuSceneConfig::maxClusterCommands: few of them, and meshes are drawn as a whole
//   --no-clusters   draw meshes as a whole (SceneView::clusterCulling)
//   --ruins-pose N  start at one of the 24 places of --cluster-test
//   --detail N      SceneView::detailError and ShadowSettings::detailError, 0 = all triangles
//   --shadow-detail N   the latter alone
//   --shadow-test   change one thing at a time in the hall (implies --hall --paused) and check
//                   that the shadow maps it touches, and no others, are drawn again
//   --steadiness N  over the last N frames, measure how much 16 x 16 pixel patches of the image
//                   change from frame to frame, and log it (use with --paused and --frames)
//   --no-opaque-prepass  shade opaque surfaces without the depth prepass
//   --no-shadow-reuse  draw every shadow map every frame, also when nothing in it changed
//   --timings       log the GPU time of every pass at the end, and the shaders' runs
//   --no-ray-tracing  do not use the GPU's ray queries even if it has them
//   --field N       --vegetation with N x N patches of the grass: a stress test for overdraw
//   --characters N  N x N robots (up to 32) playing glTF animations: idle, walk and run in turns,
//                   some of them waving, all of them blinking
//   --faces N       N x N heads of 8 k vertices with 52 morph targets each, all animated (up to
//                   16): a stress test for blend shapes
//   --vegetation    a meadow beyond the scene: grass and three trees swaying with the wind
//                   (see --wind), and the camera looking at it
//   --custom-shaders  start with the app's custom shaders on (sandbox/surface on the pyramid and
//                     the painted blocks; outline, fringe and vignette passes at the hook points)
//   --shaft-intensity X  haze optical depth of the sun shafts (default 0.05)
//   --hemisphere-ambient  hemispheric ambient light instead of image-based lighting
//   --display MODE  sdr (default), hdr10 or scrgb swapchain (SDR if the display has no HDR)
//   --paper-white N brightness of scene white and the UI in HDR, in nits (default 203)
//   --peak N        display peak brightness in nits (default 1000)
//   --hdr-preview MODE  on an SDR display, encode for hdr10 or scrgb and show (and capture)
//                   an SDR view of that signal: exercises the HDR output path anywhere
//   --hdr-preview-stops S  scale the preview by 2^S (e.g. -2 shows 4x paper white as white)

#include "cloth_demo.hpp"
#include "cloth_test.hpp"
#include "garment_demo.hpp"
#include "garment_test.hpp"
#include "mirror_demo.hpp"
#include "geometry_test.hpp"
#include "cloud_test.hpp"
#include "float_demo.hpp"
#include "fly_camera.hpp"
#include "ocean_test.hpp"
#include "physics_demo.hpp"
#include "physics_test.hpp"
#include "ragdoll_demo.hpp"
#include "ragdoll_test.hpp"
#include "ruins.hpp"
#include "rail_demo.hpp"
#include "rail_test.hpp"
#include "vehicle_demo.hpp"
#include "vehicle_test.hpp"
#include "sound_demo.hpp"
#if SANDBOX_HAS_LUA
#include "script_demo.hpp"
#include "script_test.hpp"
#endif

#include <iroha/iroha.hpp>

#include <imgui.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <future>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace iroha;

namespace {

constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kLdrFormat = VK_FORMAT_R8G8B8A8_UNORM;

struct FalseColorParams {
    BindlessIndex source;
    BindlessIndex target;
    f32 exposureScale;
    u32 pad;
    glm::uvec2 size;
};

/// sandbox/hooks.slang
struct HookParams {
    BindlessIndex color;
    BindlessIndex source;
    glm::uvec2 size;
    f32 strength;
    f32 pad[3];
};

struct HdrPreviewParams {
    BindlessIndex source;
    BindlessIndex target;
    u32 mode;
    f32 paperWhiteNits;
    f32 scale;
    u32 pad;
    glm::uvec2 size;
};

constexpr const char* kDisplayModeArgs[] = {"sdr", "hdr10", "scrgb"};

const char* presentModeName(PresentMode m) {
    switch (m) {
    case PresentMode::Fifo: return "FIFO (vsync)";
    case PresentMode::Mailbox: return "Mailbox";
    case PresentMode::Immediate: return "Immediate";
    }
    return "?";
}

const char* deviceTypeName(VkPhysicalDeviceType t) {
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
    }
}

constexpr const char* kDebugViews[] = {"lit",       "base color", "normals",     "metallic",        "roughness",
                                       "occlusion", "emissive",   "uv",          "draw id",         "material id",
                                       "light count", "shadow cascades", "clusters", "fog transmittance",
                                       "caustics",  "ambient",    "subsurface", "sheen", "direction", "reflections",
                                       "reflection probes", "clear coat", "global illumination"};
constexpr u32 kDebugViewCount = IM_ARRAYSIZE(kDebugViews);
constexpr const char* kBuckets[] = {"opaque",         "opaque 2-sided", "masked",       "masked 2-sided",
                                    "blend",          "blend 2-sided",  "transmission", "transmission 2-sided"};
constexpr const char* kLightTypes[] = {"directional", "point", "spot"};
constexpr const char* kTonemappers[] = {"none (clamp)", "Reinhard", "ACES (Hill fit)", "AgX", "Khronos PBR Neutral"};
constexpr const char* kTonemapperArgs[] = {"none", "reinhard", "aces", "agx", "neutral"};
constexpr const char* kAntiAliasing[] = {"none", "FXAA", "TAA"};
constexpr const char* kAntiAliasingArgs[] = {"none", "fxaa", "taa"};
constexpr const char* kPresets[] = {"day", "sunset", "night"};
/// CloudSky, in order (--clouds NAME).
constexpr std::string_view kSkies[] = {"clear", "fair", "scattered", "broken", "overcast", "rain", "storm", "mackerel", "veiled"};
constexpr const char* kQuantizeModes[] = {"off", "levels", "palette"};
/// Center of the --shallow-water pond: behind the test scene's spheres.
const glm::vec3 kWaterPondPosition(0.f, 0.f, -9.5f);
/// Center of the --wading pool.
const glm::vec3 kPoolPosition(80.f, 0.f, 0.f);
/// Center of the --physics yard.
const glm::vec3 kYardPosition(-90.f, 0.f, 0.f);
/// Center of the --ragdolls stage.
const glm::vec3 kStagePosition(-90.f, 0.f, 45.f);
/// Center of the --clothes stage.
const glm::vec3 kWardrobePosition(-90.f, 0.f, 104.f);
/// Center of the --cloth stage.
const glm::vec3 kLinenPosition(-90.f, 0.f, 80.f);
/// Center of the --trains oval.
const glm::vec3 kRailPosition(0.f, 0.f, -270.f);
/// Center of the --vehicles course.
const glm::vec3 kCoursePosition(-90.f, 0.f, -90.f);
// Sea level with --ocean: under the 24 m platform, clear of its waves.
constexpr f32 kOceanLevel = -3.f;
/// Center (x, z) and side (m) of the --shore coast.
constexpr glm::vec2 kShorePosition(0.f, 150.f);
constexpr f32 kShoreSize = 240.f;
constexpr const char* kDitherArgs[] = {"none", "bayer", "blue-noise"};
constexpr const char* kDitherNames[] = {"none (keep banding)", "Bayer", "void-and-cluster (blue noise)"};

/// Lighting and camera settings for a time of day, in physical units.
struct LightingPreset {
    f32 sunElevation;      ///< degrees
    glm::vec3 sunColor;
    f32 sunLux;
    f32 skyIntensity;      ///< cd/m²
    f32 ambientIntensity;  ///< cd/m²
    f32 emissiveLuminance; ///< cd/m²
    f32 aperture, shutter, iso;
    f32 fogDensity;        ///< 1/m at ground level
};

constexpr LightingPreset kPresetValues[] = {
    // Sunny 16: f/16, 1/125 s, ISO 100 (EV100 15).
    {50.f, {1.f, 0.95f, 0.88f}, 110000.f, 12000.f, 15000.f, 10000.f, 16.f, 1.f / 125.f, 100.f, 0.004f},
    // Low sun, warm light: f/5.6, 1/125 s, ISO 100 (EV100 12).
    {4.f, {1.f, 0.55f, 0.3f}, 12000.f, 2500.f, 1200.f, 3000.f, 5.6f, 1.f / 125.f, 100.f, 0.01f},
    // Moonlight: f/1.4, 1/8 s, ISO 3200 (EV100 -1). Lamps and emissives dominate.
    {40.f, {0.65f, 0.75f, 1.f}, 0.25f, 0.03f, 0.02f, 150.f, 1.4f, 1.f / 8.f, 3200.f, 0.015f},
};

constexpr u32 kNoPose = ~0u;

struct SandboxOptions {
    std::vector<std::filesystem::path> models;
    u32 grid = 1;
    u32 lights = 0;
    std::filesystem::path sky;
    glm::vec2 sun{50.f, 50.f};
    std::filesystem::path capturePath;
    std::optional<ScreenshotRegion> captureRegion;
    u32 debugView = 0;
    bool culling = true;
    bool maskedPrepass = true;
    bool opaquePrepass = true;
    bool occlusion = true;
    bool clusters = true;
    std::optional<u32> clusterCommands;
    std::optional<f32> detail, shadowDetail;
    u32 ruinsPose = kNoPose;
    bool shadowReuse = true;
    glm::vec2 walk{0.f}; ///< meters and degrees per frame
    glm::ivec2 churn{0, -1}; ///< patches replaced every frame, and until which frame (-1 = always)
    bool shadowSplit = true;
    bool shadowStagger = true;
    f32 shadowMargin = -1.f; // < 0 = the default
    u32 field = 1;
    u32 faces = 0;
    u32 characters = 0;
    bool shadows = true;
    std::optional<f32> minCasterTexels;
    bool paused = false;
    bool selfTest = false;
    u32 preset = 0;
    Tonemapper tonemapper = Tonemapper::AgX;
    AntiAliasing antiAliasing = AntiAliasing::Taa;
    bool autoExposure = false;
    bool falseColor = false;
    std::optional<f32> aperture;
    std::optional<f32> focus;
    std::optional<f32> focalLength; // millimeters
    std::optional<f32> shutter;     // seconds
    bool autoFocus = false;
    bool depthOfField = true;
    bool motionBlur = true;
    bool bloom = true;
    bool lensFlare = true;
    bool spikes = true;
    QuantizeMode quantize = QuantizeMode::Off;
    std::optional<glm::uvec3> levels;
    std::filesystem::path palette;
    DitherPattern dither = DitherPattern::Bayer;
    u32 bayerSize = 8;
    OklabGradingSettings oklab;
    bool shallowWater = false;
    bool river = false;
    bool faucet = false;
    bool wading = false;
    bool physics = false;
    bool trains = false;
    f32 rush = 0.f;
    f32 trainTime = 0.f;
    bool wreck = false;
    bool railSceneTest = false;
    bool vehicles = false;
    bool drift = false;            ///< --drift: the car of --vehicles turns on the spot
    bool groundEffects = true;
    bool trackSamples = false;
    f32 crash = 0.f; ///< --crash: m/s at which the car of --vehicles goes into a wall
    bool vehicleLights = false;
    f32 wetness = 0.f;
    bool ragdolls = false;
    bool cloth = false;
    bool clothes = false;
    u64 captureFrame = 0; ///< 0 = 30
    bool floaters = false;
    bool oceanTest = false;
    std::optional<CloudSky> clouds;
    CloudQuality cloudQuality = CloudQuality::Medium;
    std::optional<glm::vec3> moon; ///< azimuth, elevation (degrees), lux
    f32 day = 0.f; ///< seconds of a day, 0 = time stands still
    f32 dayStart = 0.f;
    bool cloudTest = false;
    std::filesystem::path cloudGallery;
    bool ragdollTest = false;
    bool clothSceneTest = false;
    bool clothesSceneTest = false;
    bool vehicleSceneTest = false;
    std::string script;
    bool sounds = false;
    u32 waterCells = 128;
    bool waterOpen = false;
    bool waterRain = false;
    bool ocean = false;
    u32 oceanResolution = 256;
    bool shore = false;
    std::optional<Wind> wind;
    std::optional<u32> spikePoints;
    f32 lightSourceRadius = 0.03f;
    bool lensDirt = true;
    std::optional<f32> flareIntensity;
    bool fog = true;
    std::optional<f32> fogDensity;
    std::optional<TextureCompression> textureCompression;
    bool fogVolume = false;
    bool fogSkipHidden = true;
    bool giHalf = true;
    bool windMap = true;
    bool oit = true;
    bool refraction = true;
    bool caustics = true;
    bool sunShafts = true;
    bool subsurface = true;
    bool reflections = true;
    bool rayReflections = false, shadeReflections = false, mirrors = false, mirrorsBehind = false;
    std::optional<u32> reflectionBounces;
    bool customShaders = false;
    bool probes = false;
    bool vegetation = false;
    bool probesEnabled = true;
    bool gi = false;
    bool giProbes = false;
    std::optional<u32> giGrids, giRays;
    bool hall = false;
    bool town = false;
    bool occlusionTest = false;
    bool ruins = false;
    bool clusterTest = false;
    bool geometryTest = false, mirrorTest = false;
    bool sparseGeometry = true;
    std::optional<u64> hallDark;
    bool shadowTest = false;
    u32 steadiness = 0;
    bool timings = false;
    bool rayTracing = true;
    std::optional<f32> shaftIntensity;
    bool environmentLighting = true;
    std::optional<std::array<f32, 6>> view; // eye xyz, target xyz
    glm::vec3 worldOffset{0.f};             // --world-offset: everything moved by this
    DisplayMode display = DisplayMode::Sdr;
    std::optional<f32> paperWhite;
    std::optional<f32> peak;
    DisplayMode hdrPreview = DisplayMode::Sdr; // Sdr = off
    f32 hdrPreviewStops = 0.f;
};

struct LoadedModel {
    ModelHandle handle;
    std::string name;
    Aabb bounds;                ///< model space
    std::vector<Entity> roots;  ///< one per Scene::instantiate() call
    usize lightCount = 0;
    usize cameraCount = 0;
};

struct Spinner {
    Entity entity;
    glm::quat base;
};

/// A water surface that drifts on a small Lissajous path so its ripples (and caustics)
/// move.
struct Drifter {
    Entity entity;
    glm::vec3 base;
};

/// A mesh of the test scene whose morph weights the sandbox animates around its defaults.
struct Morpher {
    Entity entity;
    std::vector<f32> base;
};

/// A joint of the test scene's tentacle, swayed about its default-scene rotation.
struct Swayer {
    Entity entity;
    glm::quat base;
    u32 index; ///< position along the chain (1 = nearest the root)
};

bool nearlyEqual(const glm::mat4& a, const glm::mat4& b, f32 eps = 1e-4f) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            if (std::abs(a[c][r] - b[c][r]) > eps) return false;
        }
    }
    return true;
}

std::string lowerExtension(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::ranges::transform(ext, ext.begin(), [](char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

} // namespace

class Sandbox final : public Application {
public:
    Sandbox(ApplicationConfig config, SandboxOptions options)
        : Application(std::move(config)), options_(std::move(options)) {}

protected:
    bool onInit() override {
        Renderer& r = *renderer();
        const GpuInfo& gpu = r.device().info();
        log::info("GPU: {} ({}), Vulkan {}.{}.{}", gpu.name, deviceTypeName(gpu.type),
                  VK_API_VERSION_MAJOR(gpu.apiVersion), VK_API_VERSION_MINOR(gpu.apiVersion),
                  VK_API_VERSION_PATCH(gpu.apiVersion));

        GpuSceneConfig sceneConfig{.colorFormat = kHdrFormat};
        sceneConfig.sparseGeometry = options_.sparseGeometry;
        if (options_.clusterCommands) sceneConfig.maxClusterCommands = *options_.clusterCommands;
        if (options_.selfTest) {
            // Tiny geometry buffers have to grow on the first upload.
            sceneConfig.initialVertexCapacity = 1024;
            sceneConfig.initialIndexCapacity = 2048;
        }
        if (options_.customShaders) sceneConfig.surfaceShader = "sandbox/surface";
        auto gpuScene = GpuScene::create(r, sceneConfig);
        if (!gpuScene) {
            log::error("GpuScene: {}", gpuScene.error().message);
            return false;
        }
        gpu_ = std::move(*gpuScene);
        scene_ = std::make_unique<Scene>(*gpu_);
        if (options_.ragdollTest) {
            const bool good = testSceneRagdolls();
            requestQuit(good ? 0 : 4);
            return true;
        }

        if (options_.railSceneTest) {
            int failed = sandbox::testRailScene(*gpu_, boxMesh());
#if SANDBOX_HAS_LUA
            failed += sandbox::testRailScripts(*scene_, boxMesh());
#endif
            requestQuit(failed == 0 ? 0 : 4);
            return true;
        }

        if (options_.vehicleSceneTest) {
            const int failed = sandbox::testVehicleEffects(*renderer(), *gpu_, boxMesh()) + sandbox::testVehicleDamage(*renderer(), *gpu_);
            requestQuit(failed == 0 ? 0 : 4);
            return true;
        }

        if (options_.clothesSceneTest) {
            requestQuit(sandbox::testSceneClothes(*scene_) == 0 ? 0 : 4);
            return true;
        }

        if (options_.clothSceneTest) {
            requestQuit(sandbox::testSceneCloth(*scene_) == 0 ? 0 : 4);
            return true;
        }

        auto post = PostProcess::create(r, PostProcessConfig{.hdrFormat = kHdrFormat});
        if (!post) {
            log::error("PostProcess: {}", post.error().message);
            return false;
        }
        post_ = std::move(*post);
        post_->settings.tonemapper = options_.tonemapper;
        post_->settings.antiAliasing = options_.antiAliasing;
        // The palette for --quantize palette (and the GUI): --palette, else the test palette.
        std::filesystem::path palettePath = options_.palette;
#ifdef SANDBOX_ASSET_DIR
        if (palettePath.empty()) palettePath = std::filesystem::path(SANDBOX_ASSET_DIR) / "test_palette.hex";
#endif
        if (!palettePath.empty()) {
            if (auto colors = assets::loadPalette(palettePath)) {
                palette_ = std::move(*colors);
                log::info("Palette '{}': {} colors", palettePath.filename().string(), palette_.size());
            } else {
                log::error("Palette: {}", colors.error().message);
            }
        }
        applyOptionSettings(post_->settings);
        falseColor_ = options_.falseColor;

        // An app-side shader (apps/sandbox/shaders) running on the engine's bindless set.
        auto falseColor = r.pipelines().createCompute({
            .compute = {"sandbox/false_color", "csFalseColor"},
            .debugName = "sandbox false color",
        });
        if (!falseColor) {
            log::error("Pipeline creation failed: {}", falseColor.error().message);
            return false;
        }
        falseColorPso_ = *falseColor;
        auto hdrPreview = r.pipelines().createCompute({
            .compute = {"sandbox/hdr_preview", "csHdrPreview"},
            .debugName = "sandbox hdr preview",
        });
        if (!hdrPreview) {
            log::error("Pipeline creation failed: {}", hdrPreview.error().message);
            return false;
        }
        hdrPreviewPso_ = *hdrPreview;
        // App passes for the engine's pass hook points (sandbox/hooks.slang).
        for (auto [pso, entry] : {std::pair{&outlinePso_, "csOutline"}, std::pair{&fringePso_, "csFringe"},
                                  std::pair{&vignettePso_, "csVignette"}}) {
            auto made = r.pipelines().createCompute({.compute = {"sandbox/hooks", entry}, .debugName = entry});
            if (!made) {
                log::error("Pipeline creation failed: {}", made.error().message);
                return false;
            }
            *pso = *made;
        }
        hdrPreview_ = options_.hdrPreview;
        hdrPreviewStops_ = options_.hdrPreviewStops;
        if (r.displayMode() != options_.display)
            log::info("Display: {} requested, presenting {}", displayModeName(options_.display),
                      displayModeName(r.displayMode()));
        debugView_ = static_cast<SceneDebugView>(std::min(options_.debugView, kDebugViewCount - 1));
        culling_ = options_.culling;
        occlusion_ = options_.occlusion;
        clusters_ = options_.clusters;
        if (options_.detail) scene_->settings.shadows.detailError = detail_ = *options_.detail;
        if (options_.shadowDetail) scene_->settings.shadows.detailError = *options_.shadowDetail;
        maskedPrepass_ = options_.maskedPrepass;
        opaquePrepass_ = options_.opaquePrepass;
        scene_->settings.shadows.enabled = options_.shadows;
        scene_->settings.shadows.reuse = options_.shadowReuse;
        scene_->settings.shadows.splitMoving = options_.shadowSplit;
        scene_->settings.shadows.staggerCascades = options_.shadowStagger;
        scene_->settings.fog.skipHidden = options_.fogSkipHidden;
        if (options_.shadowMargin >= 0.f) scene_->settings.shadows.cascadeMargin = options_.shadowMargin;
        if (options_.minCasterTexels) scene_->settings.shadows.minCasterTexels = *options_.minCasterTexels;
        scene_->settings.fog.enabled = options_.fog;
        scene_->settings.fog.heightFalloff = 0.15f;
        scene_->settings.transparency.orderIndependent = options_.oit;
        scene_->settings.transparency.refraction = options_.refraction;
        scene_->settings.subsurface.enabled = options_.subsurface;
        scene_->settings.reflections.enabled = options_.reflections;
        scene_->settings.reflections.rayTraced = options_.rayReflections;
        scene_->settings.reflections.reuseScreen = !options_.shadeReflections;
        if (options_.reflectionBounces) scene_->settings.reflections.bounces = *options_.reflectionBounces;
        if (options_.rayReflections && !gpu_->rayTracingSupported())
            log::warn("--ray-reflections: this GPU has no ray queries (or --no-ray-tracing): reflections of the screen alone");
        scene_->settings.probes.enabled = options_.probesEnabled;
        scene_->settings.globalIllumination.enabled = options_.gi;
        scene_->settings.globalIllumination.showProbes = options_.giProbes;
        scene_->settings.globalIllumination.halfResolution = options_.giHalf;
        if (options_.giGrids) scene_->settings.globalIllumination.cascades = *options_.giGrids;
        if (options_.giRays) scene_->settings.globalIllumination.raysPerProbe = *options_.giRays;
        if (options_.gi && !gpu_->globalIlluminationSupported())
            log::warn("--gi: this GPU has no ray queries (or --no-ray-tracing): the sky lights the scene alone");
        scene_->settings.caustics.enabled = options_.caustics;
        scene_->settings.sunShafts.enabled = options_.sunShafts;
        if (options_.shaftIntensity) scene_->settings.sunShafts.intensity = *options_.shaftIntensity;
        if (options_.clouds) scene_->settings.clouds = CloudSettings::sky(*options_.clouds);
        scene_->settings.clouds.setQuality(options_.cloudQuality);
        if (!options_.environmentLighting) scene_->settings.environment.ambient = AmbientMode::Hemisphere;
        if (options_.paused) togglePause();

        sunAzimuth_ = options_.sun.x;
        sunElevation_ = options_.sun.y;
        // The editor camera is created first, so it is the active one.
        editorCamera_ = scene_->createCamera("editor camera");
        sun_ = scene_->createLight("sun", Light{.type = LightType::Directional,
                                                .color = {1.f, 0.95f, 0.88f},
                                                .intensity = 110000.f,
                                                .castShadows = true});
        applyPreset(std::min<u32>(options_.preset, IM_ARRAYSIZE(kPresets) - 1), false);
        scene_->patch<Camera>(editorCamera_, [&](Camera& c) {
            if (options_.aperture) setApertureKeepExposure(c, std::max(*options_.aperture, 0.5f));
            if (options_.focus) c.focusDistance = std::max(*options_.focus, 0.1f);
            if (options_.shutter) c.shutterSpeed = std::clamp(*options_.shutter, 1e-5f, 30.f);
            if (options_.focalLength) c.setFocalLength(std::clamp(*options_.focalLength, 4.f, 2000.f) / 1000.f);
        });
        if (options_.sun != glm::vec2(50.f, 50.f)) {
            sunAzimuth_ = options_.sun.x;
            sunElevation_ = options_.sun.y;
        }
        aimSun();
        if (options_.moon) setMoon(options_.moon->x, options_.moon->y, options_.moon->z);
        dayTime_ = options_.dayStart;
        if (options_.fogDensity) scene_->settings.fog.density = std::max(*options_.fogDensity, 0.f);

        // Load the requested models synchronously so the first frame shows them.
        for (const auto& path : options_.models) {
            auto data = assets::loadGltf(path, gltfOptions());
            if (!data) {
                log::error("{}", data.error().message);
                return false;
            }
            addModel(*data, options_.grid);
        }
        if (options_.fogVolume) addFogVolume(true);
        if (options_.customShaders) setCustomShaders(true);
        // Start from the first glTF camera's pose and FOV when there is one.
        Entity gltfCamera = kNullEntity;
        for (Entity c : scene_->cameras()) {
            if (c != editorCamera_) {
                gltfCamera = c;
                break;
            }
        }
        if (gltfCamera != kNullEntity) {
            fly_.setFromTransform(scene_->worldMatrix(gltfCamera));
            const Camera src = scene_->registry().get<Camera>(gltfCamera);
            if (!options_.focalLength) scene_->patch<Camera>(editorCamera_, [&](Camera& c) { c.fovY = src.fovY; });
            // glTF cameras carry no exposure settings: give them the preset's.
            scene_->patch<Camera>(gltfCamera, [&](Camera& c) { copyExposure(activeCameraComponent(), c); });
            scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
        } else {
            frameAll();
        }
        if (options_.view) {
            const auto& v = *options_.view;
            const glm::vec3 eye(v[0], v[1], v[2]), target(v[3], v[4], v[5]);
            if (glm::length(target - eye) > 1e-4f) {
                fly_.setFromTransform(glm::inverse(glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f))));
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
            }
        }
        if (options_.lights > 0) addRandomLights(options_.lights);
        if (options_.probes) {
            createProbeRoom();
            if (!options_.view) {
                // From outside the opening, looking in at the mirror block.
                const glm::vec3 eye = probeRoomPosition_ + glm::vec3(-7.f, 1.6f, 1.2f);
                const glm::vec3 target = probeRoomPosition_ + glm::vec3(0.5f, 0.9f, 0.f);
                fly_.setFromTransform(glm::inverse(glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f))));
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
            }
        }
        if (options_.hall) {
            createHall();
            if (!options_.view) {
                const glm::vec3 eye = hallPosition_ + glm::vec3(-5.5f, 1.7f, 3.2f);
                const glm::vec3 target = hallPosition_ + glm::vec3(1.5f, 1.4f, -1.f);
                fly_.setFromTransform(glm::inverse(glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f))));
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
            }
        }
        if (options_.mirrors) {
            Aabb bounds = sceneBounds();
            if (bounds.empty()) bounds = Aabb{glm::vec3(-2.f, 0.f, -2.f), glm::vec3(2.f, 1.f, 2.f)};
            mirrors_ = std::make_unique<sandbox::MirrorDemo>(*scene_, boxMesh(), ballMesh(), glm::vec3(bounds.max.x + 12.f, bounds.min.y + 0.05f, bounds.center().z));
            if (options_.mirrorTest) mirrors_->update(4.2f, mirrors_->view()); // the walker beside the mirror, not before it
            if (!options_.view) {
                fly_.setFromTransform(options_.mirrorsBehind ? mirrors_->behindMirror() : mirrors_->view());
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
            }
        }
        if (options_.town) {
            createTown();
            if (!options_.view) aimTownCamera({10.f, 1.7f, 1.f}, 70.f);
        }
        if (options_.ruins) {
            Aabb bounds = sceneBounds();
            if (bounds.empty()) bounds = Aabb{glm::vec3(-2.f, 0.f, -2.f), glm::vec3(2.f, 1.f, 2.f)};
            ruins_ = std::make_unique<sandbox::Ruins>(*scene_, glm::vec3(bounds.center().x, bounds.min.y, bounds.min.z - 60.f));
            if (!options_.view) aimAt(ruins_->pose(options_.ruinsPose == kNoPose ? 2 : options_.ruinsPose));
        }
        if (options_.characters > 0) {
            createCharacters();
            if (!options_.view) {
                const f32 back = 1.6f + 1.4f * static_cast<f32>(options_.characters);
                const glm::vec3 eye = kCharactersPosition + glm::vec3(0.35f * back, 1.f + 0.35f * back, back);
                fly_.setFromTransform(glm::inverse(glm::lookAt(eye, kCharactersPosition + glm::vec3(0.f, 0.8f, 0.f), glm::vec3(0.f, 1.f, 0.f))));
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
            }
        }
        if (options_.faces > 0) {
            createFaces();
            if (!options_.view) {
                const f32 back = 1.5f + 1.4f * static_cast<f32>(options_.faces);
                const glm::vec3 eye = kFacesPosition + glm::vec3(0.f, 1.2f + 0.4f * back, back);
                fly_.setFromTransform(glm::inverse(glm::lookAt(eye, kFacesPosition, glm::vec3(0.f, 1.f, 0.f))));
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
            }
        }
        if (options_.vegetation) {
            createMeadow();
            if (!options_.view && !options_.probes) {
                // From the scene's side of the meadow, across the grass to the trees.
                const glm::vec3 eye = meadowPosition_ + glm::vec3(-1.f, 1.4f, 6.5f);
                const glm::vec3 target = meadowPosition_ + glm::vec3(0.5f, 1.f, -2.f);
                fly_.setFromTransform(glm::inverse(glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f))));
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
            }
        }
        if (!options_.sky.empty()) (void)loadSky(options_.sky);
        if (options_.wind) scene_->settings.wind = *options_.wind;
        scene_->settings.wind.map = options_.windMap;
        if (options_.ocean) {
            createOcean(options_.oceanResolution);
            if (options_.shore) createShore();
            if (options_.shore && !options_.view) {
                // On the beach, along the surf toward the headland.
                const glm::vec3 eye(kShorePosition.x + 16.f, kOceanLevel + 4.5f, kShorePosition.y - 34.f);
                const glm::vec3 target(kShorePosition.x - 16.f, kOceanLevel, kShorePosition.y + 14.f);
                fly_.setFromTransform(glm::inverse(glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f))));
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
            } else if (!options_.view) {
                // From the edge of the platform, out to sea toward the sun.
                const glm::vec3 eye(-11.f, 2.5f, 11.f), target(-40.f, -2.f, 40.f);
                fly_.setFromTransform(glm::inverse(glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f))));
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
            }
        }
        if (options_.shallowWater) {
            createWater(options_.waterCells, kWaterPondPosition);
            if (!options_.view) {
                // Look down at the pond from its near side.
                const glm::vec3 eye = kWaterPondPosition + glm::vec3(0.f, 6.f, 8.5f);
                fly_.setFromTransform(glm::inverse(glm::lookAt(eye, kWaterPondPosition, glm::vec3(0.f, 1.f, 0.f))));
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
            }
        }

        if (options_.river) {
            createRiver();
            if (!options_.view) lookFrom(kRiverPosition + glm::vec3(2.f, 5.2f, 8.5f), kRiverPosition + glm::vec3(-1.5f, 0.8f, 0.f));
        }
        if (options_.faucet) {
            createFaucet();
            if (!options_.view) lookFrom(kFaucetPosition + glm::vec3(0.45f, 0.55f, 0.6f), kFaucetPosition + glm::vec3(0.f, 0.15f, 0.f));
        }

        if (options_.wading) {
            createPool();
            if (!options_.view) lookFrom(kPoolPosition + glm::vec3(1.f, 2.2f, 5.6f), kPoolPosition + glm::vec3(0.2f, 0.4f, 0.f));
        }

        if (options_.physics) {
            createYard();
            if (!options_.view) lookFrom(kYardPosition + glm::vec3(1.5f, 6.5f, 15.5f), kYardPosition + glm::vec3(-0.5f, 0.f, 0.f));
        }

        if (options_.floaters) {
            createFloaters();
            if (!options_.view) lookFrom(floatersAt() + glm::vec3(5.f, 4.f, -15.f), floatersAt() + glm::vec3(0.f, 0.f, 0.f));
        }
        if (options_.cloudTest || !options_.cloudGallery.empty()) {
            cloudTest_ = std::make_unique<sandbox::CloudTest>(*renderer(), *scene_,
                                                              sandbox::CloudTest::Stage{[this](const glm::vec3& eye, const glm::vec3& target) { lookFrom(eye, target); },
                                                                                        [this](f32 azimuth, f32 elevation) {
                                                                                            sunAzimuth_ = azimuth;
                                                                                            sunElevation_ = elevation;
                                                                                            aimSun();
                                                                                        },
                                                                                        [this](f32 azimuth, f32 elevation, f32 lux) { setMoon(azimuth, elevation, lux); }},
                                                              options_.cloudGallery, options_.cloudQuality);
        }
        if (options_.oceanTest && ocean_ && afloat_) oceanTest_ = std::make_unique<sandbox::OceanTest>(*renderer(), *scene_, kShorePosition);

        if (options_.ragdolls) {
            createStage();
            if (!options_.view) lookFrom(kStagePosition + glm::vec3(3.f, 4.2f, 10.5f), kStagePosition + glm::vec3(-1.f, 0.6f, -2.f));
        }

        if (options_.cloth) {
            createLinen();
            if (!options_.view) lookFrom(kLinenPosition + glm::vec3(0.5f, 4.f, 13.f), kLinenPosition + glm::vec3(0.f, 1.2f, -1.f));
        }

        if (options_.clothes) {
            createWardrobe();
            if (!options_.view) lookFrom(kWardrobePosition + glm::vec3(0.f, 2.f, 7.5f), kWardrobePosition + glm::vec3(0.f, 0.8f, 0.f));
        }

        if (options_.trains) {
            createRails();
            if (rails_ && options_.view) rails_->free();
        }

        if (options_.vehicles) {
            createCourse();
            if (course_ && options_.view) course_->free();
        }

#if SANDBOX_HAS_LUA
        if (!options_.script.empty() && !startScript()) return false;
#endif

        scene_->setAudio(audio());
        if (options_.sounds) {
            startSounds();
            startWorldSounds();
        } else if (physics_ && audio()) {
            audio()->setOcclusionQuery(soundOcclusion(*physics_));
        }

        if (options_.worldOffset != glm::vec3(0.f)) offsetWorld(options_.worldOffset);

        // Shader hot-reload hook: runs on the main thread after every reload attempt.
        reloadListener_ = r.pipelines().addReloadListener([this](const ShaderReloadEvent& e) {
            lastReload_ = e.success ? std::format("{} module(s), {} pipeline(s) rebuilt", e.modules.size(),
                                                  e.pipelinesRebuilt)
                                    : "failed: " + e.diagnostics;
        });

        // Typed listener hooks: they run after onEvent unless that marked the event handled.
        events().on<KeyEvent>([this](const KeyEvent& k) {
            if (!k.pressed || k.repeat) return;
            if (k.key == Key::F11) window().setFullscreen(!window().isFullscreen());
            if (k.key == Key::F12) takeScreenshot(false);
            if (k.key == Key::P) togglePause();
            if (k.key == Key::F5) renderer()->pipelines().reloadAll();
            if (k.key == Key::F) frameAll();
            if (k.key == Key::C) cycleCamera();
            if (k.key == Key::L) addLightAtView(LightType::Point);
        });
        events().on<FileDropEvent>([this](const FileDropEvent& f) {
            if (const std::string ext = lowerExtension(f.path); ext == ".hdr" || ext == ".ktx2") {
                (void)loadSky(f.path);
            } else {
                startLoad(f.path);
            }
        });
        return true;
    }

    void onEvent(Event& e) override {
        if (const auto* k = e.as<KeyEvent>(); k && k->pressed && k->key == Key::Escape) {
            requestQuit();
            e.handled = true;
        }
    }

    void onFixedUpdate(f64 dt) override {
        simulatedSeconds_ += dt;
        if (!physics_ || options_.selfTest) return;
        const auto h = static_cast<f32>(dt);
        if (yard_) yard_->beforeStep(h);
        if (stage_) stage_->beforeStep(h);
        if (linen_) linen_->beforeStep(h);
        if (course_) course_->beforeStep(h);
        if (rails_) rails_->beforeStep(h);
        if (pool_) {
            throwFloaters(h);
            waterPhysics_->couple(*pool_, glm::translate(glm::mat4(1.f), kPoolPosition), h);
        }
        if (ocean_) waterPhysics_->couple(*ocean_, h);
        scene_->stepPhysics(h);
        if (worldSounds_) worldSounds_->from(*physics_);
        if (yard_) yard_->afterStep(h);
        if (stage_) stage_->afterStep(h);
        if (linen_) linen_->afterStep(h);
        if (course_) course_->afterStep(h);
        if (rails_) rails_->afterStep();
#if SANDBOX_HAS_LUA
        if (script_) script_->fixedUpdate(h);
#endif
    }

    void onUpdate(f64 dt) override {
        pollPendingLoads();
        if (options_.selfTest) runSelfTestStep();
        if (options_.shadowTest) runShadowTestStep();
        if (options_.occlusionTest) runOcclusionTestStep();
        if (oceanTest_ && !oceanTest_->done()) {
            if (const auto look = oceanTest_->step(*ocean_, *waterPhysics_, *afloat_)) aimAt(*look);
        }
        if (cloudTest_) cloudTest_->step();
        if (options_.day > 0.f) turnDay(static_cast<f32>(dt));
        if (cloudChange_ < 1.f) {
            cloudChange_ = cloudChangeTime_ > 0.f ? std::min(cloudChange_ + static_cast<f32>(time().unscaledDelta) / cloudChangeTime_, 1.f) : 1.f;
            scene_->settings.clouds = CloudSettings::mix(cloudsFrom_, cloudsTo_, cloudChange_);
        }
        if (options_.clusterTest) runClusterTestStep();
        if (options_.mirrorTest) mirrorTest();
        if (options_.geometryTest) {
            geometryTest_.step(*gpu_);
            if (geometryTest_.done()) requestQuit(geometryTest_.failed() == 0 ? 0 : 4);
        }
        else if (ruins_ && options_.ruinsPose != kNoPose && gpu_->stats().clustersPending > 0)
            std::this_thread::sleep_for(std::chrono::seconds(1)); // for pictures and numbers of the clusters, not of whole walls
        if (options_.walk != glm::vec2(0.f)) walk();
        if (options_.churn.x > 0) churn();
        driveCamera(static_cast<f32>(time().unscaledDelta)); // the camera ignores pause
        animate();
        if (hummer_ != kNullEntity && scene_->valid(hummer_)) {
            const auto t = static_cast<f32>(time().elapsed) * 0.7f;
            scene_->setPosition(hummer_, {std::cos(t) * 5.f, 1.6f, std::sin(t) * 5.f});
        }
        // After the sandbox's own motion: clips win where both move something.
        if (!options_.selfTest) {
            if (yard_) yard_->update(input(), scene_->worldMatrix(scene_->activeCamera()));
            if (stage_) stage_->update(input(), scene_->worldMatrix(scene_->activeCamera()));
            if (linen_) linen_->update(input(), scene_->worldMatrix(scene_->activeCamera()));
            if (course_) course_->update(input());
            if (rails_) rails_->update(input());
            if (mirrors_) mirrors_->update(options_.mirrorTest ? 0.f : static_cast<f32>(time().delta), fly_.worldMatrix());
            if (wardrobe_) wardrobe_->update(static_cast<f32>(time().delta));
            scene_->applyPhysics(static_cast<f32>(time().interpolationAlpha));
            if (course_) {
                if (const auto v = course_->chase(static_cast<f32>(time().delta))) lookFrom(v->eye, v->target);
            }
            if (rails_) {
                if (const auto v = rails_->look()) lookFrom(v->eye, v->target);
            }
            if (pool_) movePool(static_cast<f32>(time().delta));
            cueCharacters();
            scene_->animate(static_cast<f32>(dt));
#if SANDBOX_HAS_LUA
            if (script_) script_->update(static_cast<f32>(dt));
#endif
        }

        fpsAccum_ += time().unscaledDelta;
        ++fpsFrames_;
        if (fpsAccum_ >= 0.5) {
            fps_ = static_cast<f64>(fpsFrames_) / fpsAccum_;
            fpsAccum_ = 0.0;
            fpsFrames_ = 0;
        }
        frameMs_[frameMsCursor_] = static_cast<f32>(time().unscaledDelta * 1000.0);
        frameMsCursor_ = (frameMsCursor_ + 1) % frameMs_.size();
    }

    void onGui() override {
        ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(430, 0), ImGuiCond_FirstUseEver);
        ImGui::Begin("iroha sandbox");
        guiRenderer();
        guiView();
        guiCameras();
        guiLighting();
        guiClouds();
        guiScene();
        guiWater();
        guiFlowingWater();
        guiPhysics();
        guiOcean();
        guiSound();
        guiMaterials();
        guiShaders();
        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(460, 12), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(360, 520), ImGuiCond_FirstUseEver);
        ImGui::Begin("Outliner");
        guiOutliner();
        ImGui::End();
    }

    void onRender(FrameContext& f) override {
        RenderGraph& g = f.graph;
        const u32 w = f.extent.x;
        const u32 h = f.extent.y;

        const GraphImage hdr = g.createImage("hdr", {.format = kHdrFormat, .width = w, .height = h});
        const GraphImage depth =
            g.createImage("depth", {.format = GpuScene::kDepthFormat, .width = w, .height = h});
        const GraphImage velocity =
            g.createImage("velocity", {.format = VK_FORMAT_R16G16_SFLOAT, .width = w, .height = h});

        // The ocean's grid follows the camera (it set its matrix in onUpdate).
        if (ocean_ && scene_->valid(oceanEntity_) && scene_->valid(scene_->activeCamera()))
            scene_->setWorldMatrix(oceanEntity_,
                                   ocean_->meshTransform(glm::vec3(scene_->worldMatrix(scene_->activeCamera())[3])));
        scene_->update();
        const Light* sun = scene_->valid(sun_) ? scene_->registry().try_get<Light>(sun_) : nullptr;
        scene_->settings.environment.sunLight = sun && sun->type == LightType::Directional ? sun->handle : LightHandle{};
        const Light* moon = scene_->valid(moon_) ? scene_->registry().try_get<Light>(moon_) : nullptr;
        scene_->settings.environment.moonLight = moon ? moon->handle : LightHandle{};

        SceneView view = scene_->view(static_cast<f32>(w) / static_cast<f32>(h));
        view.debugView = debugView_;
        view.frustumCulling = culling_;
        view.occlusionCulling = occlusion_;
        view.clusterCulling = clusters_;
        view.detailError = detail_;
        view.maskedDepthPrepass = maskedPrepass_;
        view.opaqueDepthPrepass = opaquePrepass_;
        if (freezeCulling_) {
            if (!frozenViewProj_) frozenViewProj_ = view.proj * view.view;
            view.cullViewProj = frozenViewProj_;
        } else {
            frozenViewProj_.reset();
        }
        view.clearColor = glm::vec4(0.f, 0.f, 0.f, 1.f);
        view.time = static_cast<f32>(time().elapsed);
        // A camera switch is a cut: no motion vectors or TAA history across it.
        const Entity viewCamera = scene_->activeCamera();
        view.resetHistory = viewCamera != lastViewCamera_;
        lastViewCamera_ = viewCamera;

        // Display output: the post output is encoded for the swapchain's mode, or, with
        // --hdr-preview on an SDR display, for an HDR mode that is then viewed in SDR.
        DisplayOutput out = f.display;
        const bool preview = f.display.mode == DisplayMode::Sdr && hdrPreview_ != DisplayMode::Sdr;
        if (preview) out.mode = hdrPreview_;
        const bool encodedHdr = out.mode != DisplayMode::Sdr;
        const bool falseColor = falseColor_ && view.debugView == SceneDebugView::Lit;
        if (!options_.capturePath.empty() && !captureRequested_ && f.frameIndex == captureFrame()) requestCapture();
        measureSteadiness(f.frameIndex);
        measureTimings(f.frameIndex);
        if (options_.hallDark && f.frameIndex == *options_.hallDark) {
            for (Entity e : candles_) scene_->destroyEntity(e);
            candles_.clear();
        }
        // ldr: the sRGB-encoded SDR image (post output in SDR, the preview, false color).
        // Not needed when an HDR display shows the post output directly.
        const bool needLdr = !encodedHdr || preview || falseColor;
        const GraphImage ldr =
            needLdr ? g.createImage("ldr", {.format = kLdrFormat, .width = w, .height = h}) : GraphImage{};
        const GraphImage display =
            encodedHdr ? g.createImage("display", {.format = f.renderer.displayTargetFormat(out.mode),
                                                   .width = w,
                                                   .height = h})
                       : ldr;

        post_->prepare(f, view, {w, h});
        if (water_) {
            if (waterRain_ && time().delta > 0.0) addRaindrops(static_cast<f32>(time().delta));
            water_->addPasses(f, static_cast<f32>(time().delta), view.wind,
                              scene_->worldMatrix(waterSurface_)); // before the scene draws its meshes
        }
        const f32 waterDt = static_cast<f32>(time().delta);
        if (riverFall_) riverFall_->addPasses(f, waterDt);
        if (river_) river_->addPasses(f, waterDt, view.wind, scene_->worldMatrix(riverSurface_));
        if (tap_) tap_->addPasses(f, waterDt);
        if (sink_) sink_->addPasses(f, waterDt);
        if (pool_) {
            pool_->addPasses(f, waterDt, view.wind, glm::translate(glm::mat4(1.f), kPoolPosition));
        }
        if (spray_) {
            for (const ShallowWater* pond : {water_.get(), river_.get(), sink_.get(), pool_.get()}) {
                if (pond) spray_->from(*pond);
            }
            for (const WaterStream* jet : {riverFall_.get(), tap_.get()}) {
                if (jet) spray_->from(*jet, waterDt);
            }
            spray_->addPasses(f, waterDt, view.wind);
        }
        if (groundEffects_ && physics_) {
            groundEffects_->from(*physics_, static_cast<f32>(time().interpolationAlpha), waterDt);
            scene_->showDamage(*groundEffects_, waterDt);
            groundEffects_->addPasses(f, view, waterDt);
        }
        if (worldSounds_) playWorldSounds(view, waterDt);
        if (testJet_) {
            testJet_->addPasses(f, 0.2f);
        }
        if (testChannel_) testChannel_->addPasses(f, 0.2f);
        if (testTank_) {
            if (testTankFrame_ == 3) testTank_->updateBody(testBall_, testBallAt(0.5f, -3.f));
            if (testTankFrame_ == 4) testTank_->updateBody(testBall_, testBallAt(0.5f, 0.f));
            testTank_->addPasses(f, 0.1f, {.speed = 0.f}, glm::translate(glm::mat4(1.f), glm::vec3(50.f, 2.f, 0.f)));
            for (const WaterSplash& s : testTank_->splashes()) testSplashes_.push_back(s);
            if (testSpray_) {
                testSpray_->from(*testTank_);
                testSpray_->addPasses(f, 0.02f);
                testDrops_ = std::max(testDrops_, testSpray_->stats().drops);
            }
            ++testTankFrame_;
        }
        if (testWorldSounds_) {
            // Heard from beside the channel.
            const AudioListener ears = audio()->listener();
            audio()->setListener({.position = {30.f, 1.5f, 31.f}});
            if (testChannel_) testWorldSounds_->from(*testChannel_, glm::translate(glm::mat4(1.f), glm::vec3(30.f, 0.f, 30.f)));
            if (testJet_) testWorldSounds_->from(*testJet_);
            if (testTank_) testWorldSounds_->from(*testTank_, glm::translate(glm::mat4(1.f), glm::vec3(50.f, 2.f, 0.f)));
            testWorldSounds_->update(0.1f);
            audio()->setListener(ears);
        }
        if (testFloatTank_) stepFloatTest(f);
        if (testOpenWater_) testOpenWater_->addPasses(f, 0.1f);
        if (testWindWater_) testWindWater_->addPasses(f, 0.1f, {.speed = 15.f, .direction = 90.f});
        if (ocean_) ocean_->addPasses(f, static_cast<f32>(time().delta), view.wind); // before the scene draws it
        gpu_->addPasses(f, view, hdr, depth, velocity);
        post_->addPasses(f, view, hdr, depth, velocity, display, out);

        if (encodedHdr && preview && !falseColor) {
            const HdrPreviewParams params{0,
                                          0,
                                          static_cast<u32>(out.mode),
                                          out.settings.paperWhiteNits,
                                          std::exp2(preview ? hdrPreviewStops_ : 0.f),
                                          0,
                                          {w, h}};
            g.addComputePass(
                "hdr preview",
                [&](PassBuilder& b) {
                    b.sampled(display, ShaderStages::Compute);
                    b.storageWrite(ldr, ShaderStages::Compute);
                },
                [pso = hdrPreviewPso_, display, ldr, params, w, h](PassContext& ctx) {
                    HdrPreviewParams p = params;
                    p.source = ctx.sampledIndex(display);
                    p.target = ctx.storageIndex(ldr);
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(p);
                    ctx.dispatchFor(w, h);
                });
        }

        if (falseColor) {
            const PostStats& ps = post_->stats();
            const f32 scale = ps.valid && view.preExposure > 0.f ? ps.exposure / view.preExposure : 1.f;
            g.addComputePass(
                "false color",
                [&](PassBuilder& b) {
                    b.sampled(hdr, ShaderStages::Compute);
                    b.storageWrite(ldr, ShaderStages::Compute);
                },
                [pso = falseColorPso_, hdr, ldr, w, h, scale](PassContext& ctx) {
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(
                        FalseColorParams{ctx.sampledIndex(hdr), ctx.storageIndex(ldr), scale, 0, {w, h}});
                    ctx.dispatchFor(w, h);
                });
        }

        if (f.display.mode == DisplayMode::Sdr) f.renderer.addBlitPass(g, "present", ldr, f.backbuffer);
        else if (falseColor) f.renderer.addSdrBlitPass(g, "present", ldr, f.backbuffer);
        else f.renderer.addBlitPass(g, "present", display, f.backbuffer);
    }

    void onShutdown() override {
        Renderer& r = *renderer();
        reportSteadiness();
        if (options_.geometryTest) check(geometryTest_.done(), "geometry test: finished");
        if (options_.mirrorTest) check(mirrorShots_.size() == 2, "mirror test: finished");
        if (options_.clusterTest && !clusterReported_) log::error("Cluster test: not finished, it needs --frames 160");
        if (cloudTest_) {
            check(cloudTest_->done() && cloudTest_->failures() == 0, "cloud test or gallery (they need --frames 500 and 200)");
            cloudTest_.reset();
        }
        if (oceanTest_) {
            check(oceanTest_->done() && oceanTest_->failures() == 0, "ocean test (it needs --frames 110)");
            oceanTest_.reset();
        }
        if (options_.occlusionTest && !occlusionReported_) log::error("Occlusion test: not finished, it needs --frames 110");
        if (options_.timings || walkViews_.x > 0) reportTimings();
        if (options_.churn.x > 0) reportChurn();
        // run() waits for the GPU before onShutdown, so the readback is complete.
        for (auto& p : pending_) p.wait();
        r.pipelines().removeReloadListener(reloadListener_);
        r.pipelines().destroy(falseColorPso_);
        r.pipelines().destroy(hdrPreviewPso_);
        for (u32 id : hookIds_) r.passHooks().remove(id);
        hookIds_.clear();
        for (PipelineHandle p : {outlinePso_, fringePso_, vignettePso_}) r.pipelines().destroy(p);
        r.device().destroyImage(testDirt_);
        r.device().destroyImage(testGuiImage_);
        post_.reset();
        testOpenWater_.reset();
        testWindWater_.reset();
        testJet_.reset();
        testChannel_.reset();
        testSpray_.reset();
        testTank_.reset();
        testFloatWater_.reset();
        testFloatWorld_.reset();
        testFloatTank_.reset();
        testWorldSounds_.reset();
        if (worldSounds_) {
            const WorldSoundStats& s = worldSounds_->stats();
            log::info("World sounds: {} loops at the end, peak {:.2f}; {} splashes, {} breakers, {} steps", s.loops,
                      std::max(soundPeak_.x, soundPeak_.y), s.splashes, s.breakers, s.steps);
        }
        worldSounds_.reset();
        if (water_ && water_->stats().valid) {
            const ShallowWaterStats& ws = water_->stats();
            log::info("Shallow water: {:.4f} m³ after {:.1f} s ({:.4f} m³ added), deepest {:.2f} m, fastest {:.2f} m/s, "
                      "{} substeps of {:.2f} ms last frame",
                      ws.volume, ws.simulatedTime, ws.addedVolume, ws.maxDepth, ws.maxSpeed, ws.substeps,
                      ws.timeStep * 1000.f);
        }
        for (const ShallowWater* w : {river_.get(), sink_.get()}) {
            if (!w || !w->stats().valid) continue;
            const ShallowWaterStats& ws = w->stats();
            log::info("Flowing water: {:.4f} m³ after {:.1f} s, deepest {:.3f} m, fastest {:.2f} m/s, {} substeps of {:.2f} ms",
                      ws.volume, ws.simulatedTime, ws.maxDepth, ws.maxSpeed, ws.substeps, ws.timeStep * 1000.f);
        }
        if (yard_) yard_->report();
        if (stage_) stage_->report();
        if (linen_) linen_->report();
        if (wardrobe_) wardrobe_->report();
        if (afloat_ && ocean_) afloat_->report(*ocean_, *waterPhysics_);
        if (course_) course_->report();
        if (rails_) rails_->report();
        if (pool_ && physics_) {
            for (const Floater& f : floaters_) {
                const BodyHandle b = scene_->body(f.entity);
                log::info("Pool: a ball at {:.2f} m, {:.2f} m deep in the water", physics_->pose(b).position.y - kPoolPosition.y, waterPhysics_->depth(b));
            }
        }
#if SANDBOX_HAS_LUA
        if (script_) {
            script_->report();
            if (!script_->ok()) requestQuit(4);
            script_.reset();
        }
#endif
        destroyPhysics();
        destroyFlowingWater();
        destroyWater();
        if (ocean_) {
            const OceanStats& os = ocean_->stats();
            log::info("Ocean: wind {:.1f} m/s, significant wave height {:.2f} m, peak {:.1f} m / {:.1f} s, "
                      "{:.1f} s simulated",
                      glm::length(os.wind), os.significantHeight, os.peakWavelength, os.peakPeriod, os.time);
        }
        destroyOcean();
        mirrors_.reset();
        scene_.reset(); // removes its instances and lights from the GpuScene
        gpu_.reset();   // GPU resources go back to the device before the renderer shuts down
        log::info("Sandbox ran {:.2f} s of simulation time", simulatedSeconds_);
    }

private:
    // -- Models -----------------------------------------------------------------------

    void addModel(const ModelData& data, u32 grid) {
        auto handle = gpu_->uploadModel(data);
        if (!handle) {
            log::error("Upload of '{}' failed: {}", data.name, handle.error().message);
            return;
        }
        LoadedModel m;
        m.handle = *handle;
        m.name = data.name;
        if (customShaders_) assignCustomMaterials(true);
        m.bounds = data.bounds;
        m.lightCount = data.lights.size();
        m.cameraCount = data.cameras.size();
        models_.push_back(std::move(m));
        placeGrid(models_.back(), grid);
        if (data.name == "test_scene" && hairBall_ == kNullEntity) addHairBall();
        log::info("Loaded '{}': {} meshes, {} materials, {} textures, {} triangles, {} lights, {} cameras", data.name,
                  data.meshes.size(), data.materials.size(), data.textures.size(), data.triangleCount(),
                  data.lights.size(), data.cameras.size());
    }

    /// A pom-pom of hair strands (GpuScene::createStrandMesh) beside the test scene's hair
    /// cards: strands from a small core outward, drooping under their weight.
    void addHairBall() {
        constexpr u32 kStrands = 1200, kPoints = 7;
        std::mt19937 rng(42);
        std::uniform_real_distribution<f32> uni(0.f, 1.f);
        std::vector<glm::vec3> points;
        std::vector<u32> counts(kStrands, kPoints);
        points.reserve(kStrands * kPoints);
        for (u32 k = 0; k < kStrands; ++k) {
            // Directions over the sphere but its underside.
            const f32 z = -0.6f + 1.6f * uni(rng);
            const f32 phi = 6.2831853f * uni(rng);
            const f32 r = std::sqrt(std::max(1.f - std::min(z, 1.f) * std::min(z, 1.f), 0.f));
            const glm::vec3 dir(r * std::cos(phi), std::min(z, 1.f), r * std::sin(phi));
            const f32 length = 0.18f + 0.08f * uni(rng);
            const glm::vec3 curl = glm::normalize(glm::cross(dir, glm::vec3(0.3f, 1.f, 0.2f)) + glm::vec3(1e-4f));
            const f32 phase = 6.2831853f * uni(rng);
            for (u32 j = 0; j < kPoints; ++j) {
                const f32 t = static_cast<f32>(j) / static_cast<f32>(kPoints - 1);
                glm::vec3 p = dir * (0.03f + length * t);
                p.y -= 0.07f * t * t;                                  // droop
                p += curl * (0.012f * std::sin(phase + 5.f * t) * t);  // a little wave
                points.push_back(p);
            }
        }
        auto mesh = gpu_->createStrandMesh(
            {.points = points, .pointCounts = counts, .rootWidth = 0.0015f, .tipWidth = 0.0004f, .name = "hair ball"});
        if (!mesh) {
            log::error("Hair ball: {}", mesh.error().message);
            return;
        }
        Material hair;
        hair.name = "hair ball";
        hair.baseColorFactor = glm::vec4(0.75f, 0.52f, 0.28f, 1.f);
        hair.roughnessFactor = 0.35f;
        hair.doubleSided = true;
        hair.hair = true;
        auto material = gpu_->createMaterial(hair);
        if (!material) return;
        hairBall_ = scene_->createEntity("hair ball", kNullEntity, Transform{.position = glm::vec3(-6.4f, 0.3f, 2.2f)});
        scene_->setMesh(hairBall_, *mesh, *material);
    }

    /// Instantiate `grid` x `grid` copies of a model side by side.
    void placeGrid(LoadedModel& m, u32 grid) {
        const glm::vec3 size = m.bounds.empty() ? glm::vec3(1.f) : m.bounds.extent();
        const f32 spacing = std::max(size.x, size.z) * 1.1f;
        const f32 half = static_cast<f32>(grid - 1) * 0.5f;
        for (u32 z = 0; z < grid; ++z) {
            for (u32 x = 0; x < grid; ++x) {
                const glm::vec3 offset((static_cast<f32>(x) - half) * spacing, 0.f,
                                       (static_cast<f32>(z) - half) * spacing);
                const Entity root = scene_->instantiate(m.handle, Transform{.position = offset});
                if (root == kNullEntity) continue;
                m.roots.push_back(root);
                collectSpinners(root);
                // A model of its own: show its first animation.
                if (const auto* a = scene_->registry().try_get<Animator>(root)) scene_->playAnimation(root, a->clips.front());
            }
        }
    }

    /// Hook up the test scene's animated and decorated nodes: spinners, the drifting water
    /// surface and the aquarium's fog. glTF point and spot lights cast shadows and get a
    /// visible bulb (the file format has neither).
    void collectSpinners(Entity e) {
        const std::string& name = scene_->name(e);
        if (const Light* l = scene_->registry().try_get<Light>(e); l && l->type != LightType::Directional) {
            scene_->patch<Light>(e, [r = options_.lightSourceRadius](Light& light) {
                light.castShadows = true;
                light.sourceRadius = r;
            });
        }
        if (name == "spinner") spinners_.push_back({e, scene_->transform(e).rotation});
        if (name == "water") drifters_.push_back({e, scene_->transform(e).position});
        if (constexpr std::string_view kBone = "tentacle bone "; name.starts_with(kBone)) {
            const u32 index = static_cast<u32>(std::atoi(name.c_str() + kBone.size()));
            if (index > 0) swayers_.push_back({e, scene_->transform(e).rotation, index});
        }
        if (const auto* mw = scene_->registry().try_get<MorphWeights>(e); mw && (name == "blob" || name == "tentacle skin")) {
            morphers_.push_back({e, mw->weights});
        }
        if (name == "underwater fog") {
            // Light scattered by the water: the caustic light draws shafts through it.
            scene_->setFogVolume(e, FogVolume{.density = 0.9f, .albedo = {0.55f, 0.85f, 0.95f}, .edgeFade = 0.04f});
        }
        for (Entity c : scene_->children(e)) collectSpinners(c);
    }

    void removeModel(usize index) {
        for (Entity root : models_[index].roots) scene_->destroyEntity(root);
        gpu_->destroyModel(models_[index].handle); // after its entities are gone
        models_.erase(models_.begin() + static_cast<std::ptrdiff_t>(index));
        std::erase_if(spinners_, [&](const Spinner& s) { return !scene_->valid(s.entity); });
        std::erase_if(drifters_, [&](const Drifter& d) { return !scene_->valid(d.entity); });
        std::erase_if(swayers_, [&](const Swayer& w) { return !scene_->valid(w.entity); });
        std::erase_if(morphers_, [&](const Morpher& m) { return !scene_->valid(m.entity); });
        selectedMaterial_ = 0;
    }

    void startLoad(const std::filesystem::path& path) {
        const std::string ext = lowerExtension(path);
        if (ext != ".gltf" && ext != ".glb") {
            log::warn("Not a glTF file: {}", path.string());
            return;
        }
        log::info("Loading '{}' in the background", path.string());
        // Decoding is CPU-only and thread-safe; the upload happens on the main thread.
        pending_.push_back(
            std::async(std::launch::async, [path, options = gltfOptions()] { return assets::loadGltf(path, options); }));
    }

    /// KTX2 (KHR_texture_basisu) images are transcoded to the GPU's best compressed format.
    [[nodiscard]] assets::GltfLoadOptions gltfOptions() const {
        return {.textureCompression = textureCompression()};
    }

    [[nodiscard]] TextureCompression textureCompression() const {
        return options_.textureCompression.value_or(gpu_->textureCompression());
    }

    // -- Custom shaders --------------------------------------------------------------------

    /// Turn the app's custom shaders on or off: the surface shader (sandbox/surface) for
    /// the scene's meshes, the demo materials that use it, and the hook passes.
    bool setCustomShaders(bool on) {
        Renderer& r = *renderer();
        if (on == customShaders_) return true;
        if (on) {
            if (auto ok = gpu_->setSurfaceShader("sandbox/surface"); !ok) {
                log::error("Surface shader: {}", ok.error().message);
                return false;
            }
            addHooks(r.passHooks());
        } else {
            for (u32 id : hookIds_) r.passHooks().remove(id);
            hookIds_.clear();
            if (auto ok = gpu_->setSurfaceShader(""); !ok) log::error("Surface shader: {}", ok.error().message);
        }
        customShaders_ = on;
        assignCustomMaterials(on);
        return true;
    }

    /// The demo materials of the test scene: the pyramid in toon bands, the painted blocks
    /// with scrolling stripes.
    void assignCustomMaterials(bool on) {
        for (MaterialHandle h : gpu_->materials()) {
            const Material* cur = gpu_->material(h);
            if (!cur) continue;
            Material m = *cur;
            u32 shader = 0;
            if (m.name == "pyramid") {
                shader = 1;
                m.customParams[0] = glm::vec4(0.3f, 0.2f, 0.45f, 3.f);
            } else if (m.name == "painted") {
                shader = 2;
                m.customParams[0] = glm::vec4(0.2f, 0.9f, 1.f, 5.f);
                m.customParams[1] = glm::vec4(0.4f, 2.f, 0.f, 0.f);
            } else {
                continue;
            }
            m.customShader = on ? shader : 0u;
            if (m.customShader != cur->customShader || m.customParams != cur->customParams) gpu_->updateMaterial(h, m);
        }
    }

    /// One compute pass of sandbox/hooks.slang on the hook's color; `source` (depth or a
    /// copy of the color) is sampled.
    static void addHookPass(PassHookContext& c, const char* name, PipelineHandle pso, GraphImage source, f32 strength) {
        c.frame.graph.addComputePass(
            name,
            [&](PassBuilder& b) {
                b.storageReadWrite(c.color, ShaderStages::Compute);
                if (source.valid()) b.sampled(source, ShaderStages::Compute);
            },
            [pso, color = c.color, source, size = c.size, strength](PassContext& ctx) {
                HookParams p{};
                p.color = ctx.storageIndex(color);
                p.source = source.valid() ? ctx.sampledIndex(source) : 0u;
                p.size = size;
                p.strength = strength;
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(size.x, size.y);
            });
    }

    void addHooks(PassHooks& hooks) {
        hookIds_.push_back(hooks.add(PassHookPoint::AfterOpaque, [this](PassHookContext& c) {
            ++hookRuns_[0];
            if (outlineStrength_ > 0.f) addHookPass(c, "sandbox: outline", outlinePso_, c.depth, outlineStrength_);
        }));
        hookIds_.push_back(hooks.add(PassHookPoint::BeforeTonemap, [this](PassHookContext& c) {
            ++hookRuns_[1];
            if (fringeStrength_ > 0.f)
                addHookPass(c, "sandbox: fringe", fringePso_, c.copyColor("sandbox: fringe source"), fringeStrength_);
        }));
        hookIds_.push_back(hooks.add(PassHookPoint::AfterTonemap, [this](PassHookContext& c) {
            ++hookRuns_[2];
            if (vignetteStrength_ > 0.f) addHookPass(c, "sandbox: vignette", vignettePso_, {}, vignetteStrength_);
        }));
    }

    void pollPendingLoads() {
        for (auto it = pending_.begin(); it != pending_.end();) {
            if (it->wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                ++it;
                continue;
            }
            auto data = it->get();
            it = pending_.erase(it);
            if (!data) {
                log::error("{}", data.error().message);
                continue;
            }
            addModel(*data, 1);
            frameAll();
        }
    }

    bool loadSky(const std::filesystem::path& path) {
        auto image = assets::loadImage(path, {.compression = textureCompression()});
        if (!image) {
            log::error("Sky: {}", image.error().message);
            return false;
        }
        const bool hdr = image->hdr;
        // KTX2 files say how their colors are encoded; other LDR images are sRGB.
        const bool srgb = image->format == PixelFormat::Gpu ? image->srgb : !hdr;
        auto texture = gpu_->createTexture(*image, srgb);
        if (!texture) {
            log::error("Sky: {}", texture.error().message);
            return false;
        }
        SceneEnvironment& env = scene_->settings.environment;
        if (env.skyTexture.valid()) gpu_->destroyTexture(env.skyTexture);
        env.skyTexture = *texture;
        env.sky = SkyMode::Texture;
        log::info("Sky: '{}' ({}x{}, {}{})", path.string(), image->width, image->height, hdr ? "HDR" : "LDR",
                  image->transcoded ? ", Basis Universal transcoded" : "");
        return true;
    }

    [[nodiscard]] Aabb sceneBounds() const {
        Aabb all;
        for (const auto& m : models_) {
            if (m.bounds.empty()) continue;
            for (Entity root : m.roots) {
                if (scene_->valid(root)) all.expand(m.bounds.transformed(scene_->worldMatrix(root)));
            }
        }
        return all;
    }

    // -- Cameras ----------------------------------------------------------------------

    [[nodiscard]] Camera activeCameraComponent() const {
        const Entity cam = scene_->activeCamera();
        return scene_->valid(cam) ? scene_->registry().get<Camera>(cam) : Camera{};
    }

    void frameAll() {
        fly_.frame(sceneBounds(), activeCameraComponent().fovY);
        if (scene_->valid(scene_->activeCamera())) scene_->setWorldMatrix(scene_->activeCamera(), fly_.worldMatrix());
    }

    void cycleCamera() {
        const std::vector<Entity> cams = scene_->cameras();
        if (cams.empty()) return;
        auto it = std::ranges::find(cams, scene_->activeCamera());
        const usize next = it == cams.end() ? 0 : (static_cast<usize>(it - cams.begin()) + 1) % cams.size();
        scene_->setActiveCamera(cams[next]);
        log::info("Camera: {}", scene_->name(cams[next]));
    }

    /// The fly controls move whichever camera is active. When the camera is moved by other
    /// means (inspector, a moving parent), the controller picks up its new pose.
    void driveCamera(f32 dt) {
        Entity cam = scene_->activeCamera();
        if (!scene_->valid(cam)) {
            editorCamera_ = scene_->createCamera("editor camera", Camera{}, Transform::fromMatrix(fly_.worldMatrix()));
            scene_->setActiveCamera(editorCamera_);
            cam = editorCamera_;
        }
        const glm::mat4 world = scene_->worldMatrix(cam);
        if (cam != drivenCamera_ || !nearlyEqual(world, lastCameraWorld_)) {
            fly_.setFromTransform(world);
            drivenCamera_ = cam;
        }
        if (fly_.update(input(), dt)) scene_->setWorldMatrix(cam, fly_.worldMatrix());
        lastCameraWorld_ = scene_->worldMatrix(cam);
    }

    void animate() {
        if (simulatedSeconds_ == lastAnimated_) return;
        lastAnimated_ = simulatedSeconds_;
        const glm::quat spin = glm::angleAxis(static_cast<f32>(simulatedSeconds_) * 0.8f, glm::vec3(0.f, 1.f, 0.f));
        for (const Spinner& s : spinners_) {
            if (scene_->valid(s.entity)) scene_->setRotation(s.entity, spin * s.base);
        }
        const f32 t = static_cast<f32>(simulatedSeconds_);
        const glm::vec3 drift(0.045f * std::sin(t * 0.37f), 0.f, 0.02f * std::sin(t * 0.53f + 1.f));
        for (const Drifter& d : drifters_) {
            if (scene_->valid(d.entity)) scene_->setPosition(d.entity, d.base + drift);
        }
        if (figure_ != kNullEntity && scene_->valid(figure_))
            scene_->setPosition(figure_, {-1.f + 0.5f * std::sin(0.9f * t), 0.95f, -0.6f});
        // The tentacle's joints: a wave running up the chain (GPU skinning re-poses it).
        if (sway_) {
            for (const Swayer& w : swayers_) {
                if (!scene_->valid(w.entity)) continue;
                const f32 phase = t * 1.4f - 0.7f * static_cast<f32>(w.index);
                const glm::quat bend = glm::angleAxis(0.3f * std::sin(phase), glm::vec3(0.f, 0.f, 1.f)) *
                                       glm::angleAxis(0.25f * std::sin(0.8f * phase + 1.f), glm::vec3(1.f, 0.f, 0.f));
                scene_->setRotation(w.entity, w.base * bend);
            }
            // Faces: each shape comes and goes on its own, about a fifth of them at a time.
            for (usize f = 0; f < faces_.size(); ++f) {
                if (!scene_->valid(faces_[f])) continue;
                scene_->patch<MorphWeights>(faces_[f], [&](MorphWeights& mw) {
                    for (usize i = 0; i < mw.weights.size(); ++i) {
                        const f32 phase = static_cast<f32>(f) * 1.7f + static_cast<f32>(i) * 2.4f;
                        mw.weights[i] = std::max(0.f, 5.f * std::sin(t * (0.9f + 0.03f * static_cast<f32>(i)) + phase) - 4.f);
                    }
                });
            }
            // Morph weights: the blob squashes and grows spikes, the tentacle's tip swells.
            for (const Morpher& m : morphers_) {
                if (!scene_->valid(m.entity)) continue;
                scene_->patch<MorphWeights>(m.entity, [&](MorphWeights& mw) {
                    for (usize i = 0; i < mw.weights.size() && i < 2; ++i) {
                        mw.weights[i] = 0.5f + 0.5f * std::sin(t * (1.1f + 0.6f * static_cast<f32>(i)) + 1.3f * static_cast<f32>(i));
                    }
                });
            }
        }
    }

    // -- Shallow water ----------------------------------------------------------------

    /// Bed of the demo pond (local meters, domain half-size `half`): a raised basin with a
    /// rim, a gently rippled floor, an island, and a beach rising toward +x. The outer band
    /// drops just below the ground plane so the bed's edge does not float.
    static f32 pondBed(f32 x, f32 z, f32 half) {
        const f32 d = std::max(std::abs(x), std::abs(z)) / half;
        f32 b = 0.08f + 0.05f * std::sin(0.9f * x) * std::cos(0.7f * z);
        b += 0.85f * std::exp(-((x - 0.25f * half) * (x - 0.25f * half) + (z + 0.15f * half) * (z + 0.15f * half)) /
                              (0.02f * half * half));
        b += 0.7f * glm::smoothstep(0.1f, 0.95f, x / half);
        b += 1.1f * glm::smoothstep(0.7f, 0.86f, d);
        return glm::mix(b, -0.05f, glm::smoothstep(0.93f, 1.f, d));
    }

    /// Color a bed by `color` (of local x, z) with some grain and pebbles. The caller frees the texture.
    template <typename Color>
    TextureHandle paintBed(ShallowWater& water, Color&& color) {
        const glm::vec2 size = water.size();
        ImageData img;
        img.width = 512;
        img.height = std::max(static_cast<u32>(512.f * size.y / size.x), 1u);
        img.name = "bed color";
        img.pixels.resize(static_cast<usize>(img.width) * img.height * 4);
        u32 seed = 777;
        for (u32 j = 0; j < img.height; ++j) {
            for (u32 i = 0; i < img.width; ++i) {
                const f32 x = ((static_cast<f32>(i) + 0.5f) / static_cast<f32>(img.width) - 0.5f) * size.x;
                const f32 z = ((static_cast<f32>(j) + 0.5f) / static_cast<f32>(img.height) - 0.5f) * size.y;
                glm::vec3 c = color(x, z);
                seed = seed * 1664525u + 1013904223u;
                const f32 grain = 0.85f + 0.3f * static_cast<f32>(seed >> 8) / static_cast<f32>(1u << 24);
                // Pebbles: one dark stone of random size and place in each 25 cm cell.
                const glm::vec2 q(x * 4.f, z * 4.f);
                const glm::ivec2 cellId(glm::floor(q));
                u32 hsh = static_cast<u32>(cellId.x) * 73856093u ^ static_cast<u32>(cellId.y) * 19349663u;
                auto rnd = [&] {
                    hsh = hsh * 1664525u + 1013904223u;
                    return static_cast<f32>(hsh >> 8) / static_cast<f32>(1u << 24);
                };
                const glm::vec2 stone = glm::vec2(cellId) + 0.25f + 0.5f * glm::vec2(rnd(), rnd());
                const bool pebble = rnd() < 0.45f && glm::length(q - stone) < 0.08f + 0.17f * rnd();
                c *= grain * (pebble ? 0.55f + 0.3f * rnd() : 1.f);
                u8* px = img.pixels.data() + (static_cast<usize>(j) * img.width + i) * 4;
                for (int k = 0; k < 3; ++k) px[k] = static_cast<u8>(std::clamp(std::pow(c[k], 1.f / 2.2f), 0.f, 1.f) * 255.f);
                px[3] = 255;
            }
        }
        auto tex = gpu_->createTexture(img, true);
        if (!tex) return {};
        Material m = *gpu_->material(water.bedMaterial());
        m.baseColorFactor = glm::vec4(1.f);
        m.baseColorTexture = {*tex, static_cast<BindlessIndex>(DefaultSampler::LinearClamp)};
        gpu_->updateMaterial(water.bedMaterial(), m);
        return *tex;
    }

    // -- Flowing water ------------------------------------------------------------------
    /// The --river bed (local meters): a winding channel falling toward +x, with a drop half
    /// way, rocks in the stream, a pool under the waterfall and banks.
    static f32 riverCenter(f32 x) { return 1.6f * std::sin(0.3f * x); }
    static f32 riverBed(f32 x, f32 z) {
        const f32 off = std::abs(z - riverCenter(x));
        f32 b = 1.35f - 0.03f * (x + 14.f) - 0.55f * glm::smoothstep(2.2f, 3.1f, x);
        const f32 half = 1.7f + 0.35f * std::sin(0.55f * x + 1.f);
        b += 0.95f * glm::smoothstep(half * 0.75f, half + 1.1f, off) + 0.10f * std::max(off - half - 1.f, 0.f);
        const glm::vec2 fall(x + 6.f, z - riverCenter(-6.f) + 0.5f);
        b -= 0.35f * std::exp(-glm::dot(fall, fall) / 1.4f);
        for (const glm::vec4& rock : {glm::vec4(-1.5f, 0.3f, 0.42f, 0.75f), glm::vec4(0.3f, -0.8f, 0.3f, 0.6f),
                                      glm::vec4(5.4f, 0.5f, 0.5f, 0.8f), glm::vec4(7.2f, -0.6f, 0.36f, 0.65f),
                                      glm::vec4(9.5f, 0.2f, 0.45f, 0.7f), glm::vec4(-9.8f, -0.4f, 0.35f, 0.6f)}) {
            const glm::vec2 d(x - rock.x, z - riverCenter(rock.x) - rock.y);
            b += rock.w * (1.f - glm::smoothstep(0.55f * rock.z, 1.25f * rock.z, glm::length(d)));
        }
        return b + 0.03f * std::sin(3.1f * x) * std::cos(2.7f * z);
    }

    /// --river: a stream over that bed, fed at one end and by a waterfall, leaving at the other.
    void createRiver() {
        ShallowWaterDesc desc;
        desc.resolution = {288, 144};
        desc.cellSize = 0.1f;
        desc.name = "river";
        const glm::vec2 half = 0.5f * desc.cellSize * glm::vec2(desc.resolution);
        for (u32 j = 0; j < desc.resolution.y; ++j) {
            for (u32 i = 0; i < desc.resolution.x; ++i) {
                const f32 x = (static_cast<f32>(i) + 0.5f) * desc.cellSize - half.x;
                const f32 z = (static_cast<f32>(j) + 0.5f) * desc.cellSize - half.y;
                desc.bed.push_back(riverBed(x, z));
                // Start with some water in the channel.
                desc.depth.push_back(std::max(riverBed(x, riverCenter(x)) + 0.22f - desc.bed.back(), 0.f) *
                                     (std::abs(z - riverCenter(x)) < 3.f ? 1.f : 0.f));
            }
        }
        auto water = ShallowWater::create(*renderer(), *gpu_, desc);
        if (!water) {
            log::error("--river: {}", water.error().message);
            return;
        }
        river_ = std::move(*water);
        river_->settings.friction = 0.35f;
        river_->settings.edges[1] = ShallowWaterBoundary::Open; // it leaves at +x
        // Between its banks the wind hardly reaches it.
        Material sheltered = *gpu_->material(river_->surfaceMaterial());
        sheltered.windRipples = 0.4f;
        gpu_->updateMaterial(river_->surfaceMaterial(), sheltered);
        const Transform t{.position = kRiverPosition};
        scene_->setMesh(scene_->createEntity("river bed", kNullEntity, t), river_->bedMesh(), river_->bedMaterial());
        riverSurface_ = scene_->createEntity("river water", kNullEntity, t);
        scene_->setMesh(riverSurface_, river_->surfaceMesh(), river_->surfaceMaterial());
        river_->addSource({.position = {-13.4f, riverCenter(-13.4f)}, .radius = 1.f, .rate = 0.75f, .velocity = {1.2f, 0.45f}});
        riverBedTexture_ = paintBed(*river_, [](f32 x, f32 z) {
            const f32 over = riverBed(x, z) - riverBed(x, riverCenter(x));
            const glm::vec3 c = glm::mix(glm::vec3(0.27f, 0.24f, 0.19f), glm::vec3(0.42f, 0.38f, 0.30f), glm::smoothstep(0.1f, 0.4f, over));
            return glm::mix(c, glm::vec3(0.18f, 0.29f, 0.10f), glm::smoothstep(0.7f, 1.0f, over));
        });

        // The waterfall: a sheet over the edge of a cliff on the far bank.
        const f32 edge = riverCenter(-6.f) - 1.5f, top = 3.5f;
        if (const MeshHandle box = boxMesh(); box.valid()) {
            auto rock = gpu_->createMaterial({.name = "cliff", .baseColorFactor = {0.33f, 0.31f, 0.28f, 1.f}, .roughnessFactor = 0.9f});
            const Entity e = scene_->createEntity("cliff", kNullEntity,
                                                  Transform{.position = kRiverPosition + glm::vec3(-6.f, 0.5f * top, edge - 1.f),
                                                            .scale = {4.5f, top, 2.f}});
            if (rock) scene_->setMesh(e, box, *rock);
        }
        if (auto fall = WaterStream::create(*renderer(), *gpu_, {.sheet = true, .name = "waterfall"})) {
            riverFall_ = std::move(*fall);
            WaterStreamSettings& f = riverFall_->settings;
            f.position = kRiverPosition + glm::vec3(-6.f, top + 0.03f, edge - 0.05f);
            f.direction = {0.f, 0.f, 1.f};
            f.speed = 1.1f;
            f.radius = 0.035f;
            f.width = 2.4f;
            f.turbulence = 0.8f;
            f.aeration = 0.2f;
            riverFall_->pourInto(river_.get(), glm::translate(glm::mat4(1.f), kRiverPosition));
        }
        createSpray();
    }

    /// --faucet: a tap running into a sink with a drain.
    void createFaucet() {
        ShallowWaterDesc desc;
        desc.resolution = {96, 96};
        desc.cellSize = 0.006f;
        desc.name = "sink";
        const f32 half = 0.5f * desc.cellSize * 96.f;
        for (u32 j = 0; j < 96; ++j) {
            for (u32 i = 0; i < 96; ++i) {
                const glm::vec2 p = (glm::vec2(i, j) + 0.5f) * desc.cellSize - half;
                // A bowl with a flat rim, its floor falling a little toward the drain.
                const f32 d = glm::length(glm::max(glm::abs(p) - 0.1f, glm::vec2(0.f)));
                desc.bed.push_back(0.14f * glm::smoothstep(0.05f, 0.145f, d) + 0.05f * glm::length(p));
            }
        }
        desc.level = 0.045f;
        auto water = ShallowWater::create(*renderer(), *gpu_, desc);
        if (!water) {
            log::error("--faucet: {}", water.error().message);
            return;
        }
        sink_ = std::move(*water);
        sink_->settings.friction = 1.f;
        sink_->settings.maxSubsteps = 32;
        sink_->settings.dryDepth = 2e-4f;
        Material porcelain = *gpu_->material(sink_->bedMaterial());
        porcelain.baseColorFactor = {0.8f, 0.8f, 0.78f, 1.f};
        porcelain.roughnessFactor = 0.25f;
        gpu_->updateMaterial(sink_->bedMaterial(), porcelain);
        const Transform t{.position = kFaucetPosition};
        scene_->setMesh(scene_->createEntity("sink", kNullEntity, t), sink_->bedMesh(), sink_->bedMaterial());
        sinkSurface_ = scene_->createEntity("sink water", kNullEntity, t);
        scene_->setMesh(sinkSurface_, sink_->surfaceMesh(), sink_->surfaceMaterial());
        sink_->addSource({.position = {0.06f, 0.05f}, .radius = 0.025f, .rate = -2.2e-4f});

        const glm::vec3 nozzle = kFaucetPosition + glm::vec3(-0.03f, 0.36f, -0.03f);
        if (const MeshHandle box = boxMesh(); box.valid()) {
            auto steel = gpu_->createMaterial({.name = "tap", .baseColorFactor = {0.7f, 0.7f, 0.72f, 1.f}, .metallicFactor = 1.f, .roughnessFactor = 0.2f});
            auto counter = gpu_->createMaterial({.name = "counter", .baseColorFactor = {0.25f, 0.2f, 0.16f, 1.f}, .roughnessFactor = 0.6f});
            auto part = [&](const char* name, glm::vec3 at, glm::vec3 scale, const Expected<MaterialHandle>& m) {
                const Entity e = scene_->createEntity(name, kNullEntity, Transform{.position = at, .scale = scale});
                if (m) scene_->setMesh(e, box, *m);
            };
            part("tap spout", nozzle + glm::vec3(0.f, 0.03f, -0.1f), {0.03f, 0.03f, 0.23f}, steel);
            part("tap mouth", nozzle + glm::vec3(0.f, 0.012f, 0.f), {0.026f, 0.024f, 0.026f}, steel);
            part("tap post", nozzle + glm::vec3(0.f, -0.08f, -0.2f), {0.035f, 0.25f, 0.035f}, steel);
            part("counter", kFaucetPosition + glm::vec3(0.f, 0.12f, -0.42f), {1.6f, 0.05f, 0.28f}, counter);
        }
        if (auto tap = WaterStream::create(*renderer(), *gpu_, {.name = "tap water"})) {
            tap_ = std::move(*tap);
            WaterStreamSettings& f = tap_->settings;
            f.position = nozzle;
            f.speed = 0.9f;
            f.radius = 0.0095f;
            f.turbulence = 0.25f;
            f.aeration = 0.2f;
            f.floor = kFaucetPosition.y;
            tap_->pourInto(sink_.get(), glm::translate(glm::mat4(1.f), kFaucetPosition));
        }
        createSpray();
    }

    /// Drops and mist for every water of the sandbox.
    void createSpray() {
        if (spray_) return;
        if (auto s = WaterSpray::create(*renderer())) spray_ = std::move(*s);
        else log::error("WaterSpray: {}", s.error().message);
    }

    /// A ball of radius 1.
    MeshHandle ballMesh() {
        if (ballMesh_.valid()) return ballMesh_;
        constexpr u32 kAround = 32, kDown = 16;
        std::vector<Vertex> vertices;
        std::vector<u32> indices;
        for (u32 j = 0; j <= kDown; ++j) {
            for (u32 i = 0; i <= kAround; ++i) {
                const glm::vec2 uv(static_cast<f32>(i) / kAround, static_cast<f32>(j) / kDown);
                const f32 a = uv.x * 6.2831853f, b = uv.y * 3.1415927f;
                Vertex v;
                v.position = v.normal = {std::sin(b) * std::cos(a), std::cos(b), -std::sin(b) * std::sin(a)};
                v.tangent = {-std::sin(a), 0.f, -std::cos(a), 1.f};
                v.uv = uv;
                vertices.push_back(v);
            }
        }
        for (u32 j = 0; j < kDown; ++j) {
            for (u32 i = 0; i < kAround; ++i) {
                const u32 k = j * (kAround + 1) + i, below = k + kAround + 1;
                for (u32 t : {k, below, k + 1, k + 1, below, below + 1}) indices.push_back(t);
            }
        }
        if (auto m = gpu_->createMesh(vertices, indices, "ball")) ballMesh_ = *m;
        return ballMesh_;
    }

    /// --wading: a pool with a robot walking through it, balls dropped in and a floating crate.
    void createPool() {
        ShallowWaterDesc desc;
        desc.resolution = {192, 192};
        desc.cellSize = 0.05f;
        desc.level = 0.42f;
        desc.name = "pool";
        const f32 half = 0.5f * desc.cellSize * 192.f;
        const auto bed = [half](f32 x, f32 z) {
            return 0.75f * glm::smoothstep(0.86f * half, 0.95f * half, std::max(std::abs(x), std::abs(z)));
        };
        for (u32 j = 0; j < 192; ++j) {
            for (u32 i = 0; i < 192; ++i)
                desc.bed.push_back(bed((static_cast<f32>(i) + 0.5f) * desc.cellSize - half, (static_cast<f32>(j) + 0.5f) * desc.cellSize - half));
        }
        auto water = ShallowWater::create(*renderer(), *gpu_, desc);
        if (!water) {
            log::error("--wading: {}", water.error().message);
            return;
        }
        if (!startPhysics()) return;
        pool_ = std::move(*water);
        pool_->settings.friction = 0.25f;
        const Transform t{.position = kPoolPosition};
        scene_->setMesh(scene_->createEntity("pool bed", kNullEntity, t), pool_->bedMesh(), pool_->bedMaterial());
        scene_->setMesh(scene_->createEntity("pool water", kNullEntity, t), pool_->surfaceMesh(), pool_->surfaceMaterial());
        poolBedTexture_ = paintBed(*pool_, [bed](f32 x, f32 z) {
            return glm::mix(glm::vec3(0.36f, 0.32f, 0.25f), glm::vec3(0.45f, 0.43f, 0.4f), glm::smoothstep(0.3f, 0.7f, bed(x, z)));
        });
        createSpray();

        auto paint = [&](const char* name, glm::vec3 color) {
            auto m = gpu_->createMaterial({.name = name, .baseColorFactor = glm::vec4(color, 1.f), .roughnessFactor = 0.4f});
            return m ? *m : MaterialHandle{};
        };
        const MeshHandle ball = ballMesh();
        const glm::vec3 colors[3] = {{0.75f, 0.12f, 0.08f}, {0.85f, 0.6f, 0.08f}, {0.1f, 0.3f, 0.7f}};
        for (u32 k = 0; k < 3; ++k) {
            const f32 radius = 0.14f + 0.05f * static_cast<f32>(k);
            const Entity e = scene_->createEntity("ball", kNullEntity, Transform{.position = kPoolPosition + floaterStart(k), .scale = glm::vec3(radius)});
            scene_->setMesh(e, ball, paint("ball", colors[k]));
            scene_->setRigidBody(e, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(1.f)}, .density = 350.f, .bounce = 0.4f});
            floaters_.push_back({e});
        }
        for (u32 k = 0; k < 3; ++k) {
            const Entity e = scene_->createEntity("crate", kNullEntity, Transform{.position = kPoolPosition + glm::vec3(2.4f - 0.1f * static_cast<f32>(k), 0.9f + 0.6f * static_cast<f32>(k), 1.9f),
                                                                                  .rotation = glm::angleAxis(0.5f * static_cast<f32>(k), glm::vec3(0.f, 1.f, 0.f)), .scale = glm::vec3(0.44f - 0.06f * static_cast<f32>(k))});
            scene_->setMesh(e, boxMesh(), paint("crate", {0.42f, 0.27f, 0.13f}));
            scene_->setRigidBody(e, {.type = BodyType::Dynamic, .density = 450.f, .surface = StepSurface::Wood});
        }
        // The basin is solid, and nothing leaves it.
        std::vector<f32> heights;
        for (u32 j = 0; j <= 48; ++j) {
            for (u32 i = 0; i <= 48; ++i) heights.push_back(bed(static_cast<f32>(i) * 0.2f - half, static_cast<f32>(j) * 0.2f - half));
        }
        const auto basin = physics_->createHeightField({.heights = heights, .size = {49, 49}, .spacing = {0.2f, 0.2f}});
        if (basin) {
            const Entity e = scene_->createEntity("pool basin", kNullEntity, t);
            BodyDesc solid{.shapes = {PhysicsShape::of(*basin)}, .surface = StepSurface::Dirt};
            scene_->setRigidBody(e, solid);
        }
        for (const glm::vec2 side : {glm::vec2(1.f, 0.f), glm::vec2(-1.f, 0.f), glm::vec2(0.f, 1.f), glm::vec2(0.f, -1.f)}) {
            const glm::vec3 thick = glm::mix(glm::vec3(half, 4.f, half), glm::vec3(0.1f, 4.f, 0.1f), glm::vec3(std::abs(side.x), 0.f, std::abs(side.y)));
            (void)physics_->createBody({.shapes = {PhysicsShape::box(thick)}, .position = kPoolPosition + glm::vec3(side.x * half, 4.f, side.y * half)});
        }

        // The robot, and the parts of its legs that touch the water.
        const auto data = assets::loadGltf(std::filesystem::path(SANDBOX_ASSET_DIR) / "character.glb");
        const auto model = data ? gpu_->uploadModel(*data) : Expected<ModelHandle>(Unexpected(data.error()));
        if (!model) return;
        wader_ = scene_->instantiate(*model, Transform{.position = kPoolPosition});
        scene_->playAnimation(wader_, "walk", {});
        for (auto [e, name] : scene_->registry().view<Name>().each()) {
            if (name.value != "shin.L" && name.value != "shin.R" && name.value != "thigh.L" && name.value != "thigh.R") continue;
            Entity up = e;
            while (scene_->valid(up) && up != wader_) up = scene_->parent(up);
            if (up == wader_) limbs_.push_back({e, pool_->addBody({.shape = WaterBodyShape::Capsule})});
        }
    }

    /// The robot walks a circle; the balls and the crate fall, float and are thrown again.
    void movePool(f32 dt) {
        poolTime_ += dt;
        if (scene_->valid(wader_)) {
            constexpr f32 kCircle = 2.2f, kPace = 0.95f; // m, m/s
            const f32 a = poolTime_ * kPace / kCircle;
            const glm::vec3 at = kPoolPosition + kCircle * glm::vec3(std::cos(a), 0.f, std::sin(a));
            const glm::vec3 ahead(-std::sin(a), 0.f, std::cos(a));
            scene_->setTransform(wader_, Transform{.position = at,
                                                   .rotation = glm::angleAxis(std::atan2(ahead.x, ahead.z), glm::vec3(0.f, 1.f, 0.f))});
            for (Limb& l : limbs_) {
                const glm::mat4 world = scene_->worldMatrix(l.joint) * glm::translate(glm::mat4(1.f), glm::vec3(0.f, -0.2f, 0.f));
                const glm::vec3 now(world[3]);
                const glm::vec3 v = l.moved && dt > 1e-5f ? (now - l.last) / dt : glm::vec3(0.f);
                pool_->updateBody(l.body, {.shape = WaterBodyShape::Capsule, .transform = world, .halfExtents = {0.075f, 0.16f, 0.f}, .velocity = v});
                l.last = now;
                l.moved = true;
            }
        }
    }

    static glm::vec3 floaterStart(u32 k) {
        return {-1.2f + 1.1f * static_cast<f32>(k), 2.f + 0.8f * static_cast<f32>(k), -1.9f + 0.5f * static_cast<f32>(k)};
    }

    /// The balls are thrown in again now and then.
    void throwFloaters(f32 dt) {
        for (u32 k = 0; k < floaters_.size(); ++k) {
            Floater& f = floaters_[k];
            f.rest += dt;
            if (f.rest < 5.f + 1.3f * static_cast<f32>(k) || !scene_->valid(f.entity)) continue;
            f.rest = 0.f;
            scene_->setPosition(f.entity, kPoolPosition + floaterStart(k));
            physics_->setVelocity(scene_->body(f.entity), {0.4f, 0.f, 0.3f});
        }
    }

    // -- Physics ----------------------------------------------------------------------

    /// What falls, collides and walks. Made when something first needs it.
    bool startPhysics() {
        if (physics_) return true;
        auto p = Physics::create();
        if (!p) {
            log::error("Physics: {}", p.error().message);
            return false;
        }
        physics_ = std::move(*p);
        waterPhysics_ = std::make_unique<WaterPhysics>(*physics_);
        scene_->setPhysics(physics_.get());
        return true;
    }

    /// character.glb, for the demos of physics.
    ModelHandle robotModel() {
        if (robot_.valid()) return robot_;
        const auto data = assets::loadGltf(std::filesystem::path(SANDBOX_ASSET_DIR) / "character.glb");
        const auto robot = data ? gpu_->uploadModel(*data) : Expected<ModelHandle>(Unexpected(data.error()));
        if (!robot) log::error("character.glb: {}", robot.error().message);
        return robot_ = robot.value_or(ModelHandle{});
    }

    void createYard() {
        if (yard_ || !startPhysics()) return;
        yard_ = std::make_unique<sandbox::PhysicsDemo>(*scene_, boxMesh(), ballMesh(), robotModel(), kYardPosition);
    }

    void createStage() {
        if (stage_ || !startPhysics()) return;
        stage_ = std::make_unique<sandbox::RagdollDemo>(*scene_, boxMesh(), ballMesh(), robotModel(), kStagePosition);
    }

    void createLinen() {
        if (linen_ || !startPhysics()) return;
        if (!options_.wind) scene_->settings.wind.direction = 35.f;
        linen_ = std::make_unique<sandbox::ClothDemo>(*scene_, boxMesh(), ballMesh(), robotModel(), kLinenPosition);
    }

    void createWardrobe() {
        if (wardrobe_ || !startPhysics()) return;
        wardrobe_ = std::make_unique<sandbox::GarmentDemo>(*scene_, boxMesh(), kWardrobePosition);
    }

    /// On the sea's level: off the platform, or off the beach.
    [[nodiscard]] glm::vec3 floatersAt() const {
        const glm::vec2 xz = ocean_ && ocean_->hasSeabed() ? kShorePosition + glm::vec2(-52.f, -26.f) : glm::vec2(-32.f, 32.f);
        return {xz.x, ocean_ ? ocean_->level() : kOceanLevel, xz.y};
    }

    void createFloaters() {
        if (afloat_ || !ocean_ || !startPhysics()) return;
        addShoreGround();
        afloat_ = std::make_unique<sandbox::FloatDemo>(*scene_, boxMesh(), ballMesh(), floatersAt());
    }

    /// The shore, for things to run aground on.
    void addShoreGround() {
        if (!physics_ || !scene_->valid(shoreEntity_)) return;
        constexpr u32 kSide = 161;
        constexpr f32 kCell = kShoreSize / static_cast<f32>(kSide - 1);
        std::vector<f32> heights;
        for (u32 j = 0; j < kSide; ++j) {
            for (u32 i = 0; i < kSide; ++i) heights.push_back(shoreGround(static_cast<f32>(i) * kCell - 0.5f * kShoreSize, static_cast<f32>(j) * kCell - 0.5f * kShoreSize));
        }
        const auto ground = physics_->createHeightField({.heights = heights, .size = {kSide, kSide}, .spacing = glm::vec2(kCell)});
        if (!ground) {
            log::error("Shore: {}", ground.error().message);
            return;
        }
        BodyDesc solid{.shapes = {PhysicsShape::of(*ground)}, .surface = StepSurface::Sand};
        scene_->setRigidBody(shoreEntity_, solid);
    }

    void createRails() {
        if (rails_ || !startPhysics()) return;
        rails_ = std::make_unique<sandbox::RailDemo>(*scene_, boxMesh(), kRailPosition);
        if (options_.rush > 0.f) rails_->rush(options_.rush);
        if (options_.wreck) rails_->wreck();
        rails_->skip(options_.trainTime);
    }

    void createCourse() {
        if (course_ || !startPhysics()) return;
        course_ = std::make_unique<sandbox::VehicleDemo>(*scene_, boxMesh(), robotModel(), kCoursePosition);
        if (options_.drift) course_->drift();
        if (options_.vehicleLights) course_->lights(true);
        if (options_.crash > 0.f) course_->crash(options_.crash);
        if (options_.groundEffects && !groundEffects_) {
            if (auto e = GroundEffects::create(*renderer())) groundEffects_ = std::move(*e);
            else log::error("GroundEffects: {}", e.error().message);
            if (groundEffects_) groundEffects_->settings.wetness = options_.wetness;
            if (groundEffects_ && options_.trackSamples) course_->samples(*groundEffects_);
        }
    }

#if SANDBOX_HAS_LUA
    bool startScript() {
        if (!startPhysics()) return false;
        const auto data = assets::loadGltf(std::filesystem::path(SANDBOX_ASSET_DIR) / "character.glb");
        const auto robot = data ? gpu_->uploadModel(*data) : Expected<ModelHandle>(Unexpected(data.error()));
        if (!robot) log::error("--script: {}", robot.error().message);
        script_ = std::make_unique<sandbox::ScriptDemo>(*scene_, audio(), input(), boxMesh(), ballMesh(), robot.value_or(ModelHandle{}), options_.script);
        const auto eye = script_->vector("eye"), target = script_->vector("target");
        if (!options_.view && eye && target) lookFrom(*eye, *target);
        return script_->ok();
    }
#endif

    void guiPhysics() {
        if (!ImGui::CollapsingHeader("Physics")) return;
        if (!yard_ && ImGui::Button("create yard")) {
            createYard();
            lookFrom(kYardPosition + glm::vec3(1.5f, 6.5f, 15.5f), kYardPosition + glm::vec3(-0.5f, 0.f, 0.f));
        }
        if (yard_) yard_->gui(scene_->worldMatrix(scene_->activeCamera()));
        ImGui::SeparatorText("Afloat");
        if (!afloat_ && ocean_ && ImGui::Button("things on the sea")) {
            createFloaters();
            lookFrom(floatersAt() + glm::vec3(5.f, 4.f, -15.f), floatersAt());
        }
        if (afloat_ && ocean_) afloat_->gui(*ocean_, *waterPhysics_);
        ImGui::SeparatorText("Ragdolls");
        if (!stage_ && ImGui::Button("create stage")) {
            createStage();
            lookFrom(kStagePosition + glm::vec3(3.f, 4.2f, 10.5f), kStagePosition + glm::vec3(-1.f, 0.6f, -2.f));
        }
        if (stage_) stage_->gui(scene_->worldMatrix(scene_->activeCamera()));
        ImGui::SeparatorText("Cloth");
        if (!linen_ && ImGui::Button("hang out the washing")) {
            createLinen();
            lookFrom(kLinenPosition + glm::vec3(0.5f, 4.f, 13.f), kLinenPosition + glm::vec3(0.f, 1.2f, -1.f));
        }
        if (linen_) linen_->gui(scene_->worldMatrix(scene_->activeCamera()));
        ImGui::SeparatorText("Clothes");
        if (!wardrobe_ && ImGui::Button("dress people")) {
            createWardrobe();
            lookFrom(kWardrobePosition + glm::vec3(0.f, 2.f, 7.5f), kWardrobePosition + glm::vec3(0.f, 0.8f, 0.f));
        }
        if (wardrobe_) wardrobe_->gui();
        ImGui::SeparatorText("Vehicles");
        if (!course_ && ImGui::Button("create course")) createCourse();
        if (course_) course_->gui();
        ImGui::SeparatorText("Trains");
        if (!rails_ && ImGui::Button("lay tracks")) createRails();
        if (rails_) rails_->gui();
        if (groundEffects_) {
            GroundEffectsSettings& gs = groundEffects_->settings;
            const GroundEffectsStats& st = groundEffects_->stats();
            ImGui::Text("tracks: %u points, %u pieces drawn; %u puffs", st.trackPoints, st.tracksDrawn, st.puffs);
            ImGui::Checkbox("tracks", &gs.tracks);
            ImGui::SameLine();
            ImGui::Checkbox("smoke and dust", &gs.puffs);
            ImGui::SliderFloat("wet ground", &gs.wetness, 0.f, 1.f);
            ImGui::SliderFloat("amount##effects", &gs.amount, 0.f, 3.f);
            ImGui::SliderFloat("density##effects", &gs.opacity, 0.f, 2.f);
            if (ImGui::Button("sweep the ground")) groundEffects_->clear();
        }
    }

    /// Before the scene and the waters it knows.
    void destroyPhysics() {
        if (!physics_) return;
        if (audio()) audio()->setOcclusionQuery({});
        scene_->setPhysics(nullptr);
        yard_.reset();
        stage_.reset();
        linen_.reset();
        wardrobe_.reset();
        afloat_.reset();
        course_.reset();
        rails_.reset();
        groundEffects_.reset();
        waterPhysics_.reset();
        physics_.reset();
    }

    void destroyFlowingWater() {
        spray_.reset();
        pool_.reset();
        floaters_.clear();
        limbs_.clear();
        if (gpu_) gpu_->destroyTexture(poolBedTexture_);
        poolBedTexture_ = {};
        riverFall_.reset();
        tap_.reset();
        river_.reset();
        sink_.reset();
        if (gpu_) gpu_->destroyTexture(riverBedTexture_);
        riverBedTexture_ = {};
    }

    void lookFrom(const glm::vec3& eye, const glm::vec3& target) {
        fly_.setFromTransform(glm::inverse(glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f))));
        scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
        scene_->setActiveCamera(editorCamera_);
    }

    /// A pond of cells x cells (cellSize 8 cm) at `position`, starting with a dam break:
    /// deep water on the -x side, shallow elsewhere. A spring feeds it.
    bool createWater(u32 cells, glm::vec3 position) {
        destroyWater();
        cells = std::clamp(cells, 16u, 1024u);
        ShallowWaterDesc desc;
        desc.resolution = {cells, cells};
        desc.cellSize = 10.24f / static_cast<f32>(cells);
        desc.name = "pond";
        const f32 half = 0.5f * desc.cellSize * static_cast<f32>(cells);
        desc.bed.resize(static_cast<usize>(cells) * cells);
        desc.depth.resize(desc.bed.size());
        for (u32 j = 0; j < cells; ++j) {
            for (u32 i = 0; i < cells; ++i) {
                const f32 x = (static_cast<f32>(i) + 0.5f) * desc.cellSize - half;
                const f32 z = (static_cast<f32>(j) + 0.5f) * desc.cellSize - half;
                const usize c = static_cast<usize>(j) * cells + i;
                desc.bed[c] = pondBed(x, z, half);
                const f32 level = x < -0.4f * half ? 0.75f : 0.35f;
                const bool inRim = std::max(std::abs(x), std::abs(z)) < 0.85f * half;
                desc.depth[c] = inRim ? std::max(level - desc.bed[c], 0.f) : 0.f;
            }
        }
        auto water = ShallowWater::create(*renderer(), *gpu_, desc);
        if (!water) {
            log::error("ShallowWater: {}", water.error().message);
            return false;
        }
        water_ = std::move(*water);
        water_->settings.boundary = options_.waterOpen ? ShallowWaterBoundary::Open : ShallowWaterBoundary::Wall;
        waterStartDepth_ = std::move(desc.depth);
        waterRain_ = options_.waterRain;
        const Transform t{.position = position};
        waterBed_ = scene_->createEntity("pond bed", kNullEntity, t);
        scene_->setMesh(waterBed_, water_->bedMesh(), water_->bedMaterial());
        waterSurface_ = scene_->createEntity("pond water", kNullEntity, t);
        scene_->setMesh(waterSurface_, water_->surfaceMesh(), water_->surfaceMaterial());
        waterSpring_ = water_->addSource({.position = {-0.6f * half, 0.6f * half}, .radius = 0.4f, .rate = 0.02f});
        // Color the bed by height (wet sand, sand, grass), so the water's refraction and depth show.
        waterBedTexture_ = paintBed(*water_, [half](f32 x, f32 z) {
            const f32 bed = pondBed(x, z, half);
            const glm::vec3 c = glm::mix(glm::vec3(0.30f, 0.25f, 0.18f), glm::vec3(0.62f, 0.54f, 0.40f),
                                         glm::smoothstep(0.2f, 0.55f, bed));
            return glm::mix(c, glm::vec3(0.20f, 0.33f, 0.11f), glm::smoothstep(0.85f, 1.05f, bed));
        });
        log::info("Shallow water: {0}x{0} cells of {1:.1f} cm, {2:.2f} m³", cells, desc.cellSize * 100.f,
                  water_->stats().volume);
        return true;
    }

    void destroyWater() {
        if (!water_) return;
        for (Entity e : {waterSurface_, waterBed_}) {
            if (scene_ && scene_->valid(e)) scene_->destroyEntity(e);
        }
        waterSurface_ = waterBed_ = kNullEntity;
        water_.reset(); // frees its meshes, materials and textures in the GpuScene
        if (gpu_) gpu_->destroyTexture(waterBedTexture_);
        waterBedTexture_ = {};
        waterRain_ = false;
    }

    /// An ocean at kOceanLevel, drawn as one entity whose grid follows the camera.
    bool createOcean(u32 resolution, u32 cascades = 3, u32 meshResolution = 256) {
        destroyOcean();
        OceanDesc desc;
        desc.resolution = resolution;
        desc.cascadeCount = cascades;
        desc.meshResolution = meshResolution;
        if (scene_->settings.clouds.enabled) desc.meshExtent = 60000.f; // seen from up there
        desc.level = kOceanLevel;
        desc.shoreResolution = 4 * std::clamp(std::bit_ceil(resolution), 64u, 512u);
        auto ocean = Ocean::create(*renderer(), *gpu_, desc);
        if (!ocean) {
            log::error("Ocean: {}", ocean.error().message);
            return false;
        }
        ocean_ = std::move(*ocean);
        oceanEntity_ = scene_->createEntity("ocean");
        scene_->setMesh(oceanEntity_, ocean_->mesh(), ocean_->material());
        log::info("Ocean: {} cascades of {}x{} texels, wind {:.1f} m/s toward {:.0f}°", cascades, resolution,
                  resolution, scene_->settings.wind.speed, scene_->settings.wind.direction);
        return true;
    }

    /// Height of the --shore ground over the sea's level, at x, z from its center: open sea
    /// toward -x, a beach along a curved coast, a headland with cliffs, rocks in the surf,
    /// and behind the dunes a hollow below sea level that must stay dry.
    static f32 shoreGround(f32 x, f32 z) {
        const f32 coast = 12.f * std::sin(z * 0.035f) + 5.f * std::sin(z * 0.083f + 1.3f);
        const f32 inland = x - coast;
        f32 h = inland < 0.f ? std::max(0.055f * inland, -10.f)
                             : 3.2f * (1.f - std::exp(-inland * 0.075f / 3.2f));
        h += glm::smoothstep(12.f, 40.f, inland) * (1.2f + 0.7f * std::sin(x * 0.11f) * std::sin(z * 0.09f + 1.f));
        // The hollow.
        const f32 hollow = glm::length(glm::vec2(x - 70.f, z + 25.f));
        h = glm::mix(-1.5f, h, glm::smoothstep(8.f, 22.f, hollow));
        // The headland: a plateau with an uneven outline.
        const glm::vec2 q(x + 12.f, z - 62.f);
        const f32 bearing = std::atan2(q.y, q.x);
        const f32 outline = 30.f + 4.f * std::sin(3.f * bearing + 0.6f) + 2.f * std::sin(7.f * bearing) +
                            1.f * std::sin(13.f * bearing + 2.f);
        const f32 top = 8.f + 0.8f * std::sin(x * 0.2f) * std::cos(z * 0.17f);
        h = glm::mix(std::max(h, top), h, glm::smoothstep(outline - 3.f, outline + 1.5f, glm::length(q)));
        // Rocks: center x, z, radius, height above the sea.
        for (const glm::vec4& rock : {glm::vec4(-20.f, -4.f, 3.2f, 1.3f), glm::vec4(-26.f, -10.f, 2.4f, 0.7f),
                                      glm::vec4(-34.f, 12.f, 4.f, 1.8f), glm::vec4(-8.f, -62.f, 3.f, 1.4f)}) {
            const f32 d = glm::length(glm::vec2(x - rock.x, z - rock.y)) / rock.z;
            const f32 bump = rock.w + 0.25f * std::sin(x * 2.1f) * std::sin(z * 1.7f);
            h = glm::mix(std::max(h, bump), h, glm::smoothstep(0.55f, 1.f, d));
        }
        return h;
    }

    /// A coast in the ocean: solid ground drawn as a mesh, and given to the ocean as its seabed.
    bool createShore() {
        destroyShore();
        if (!ocean_) return false;
        constexpr u32 kSide = 321;
        constexpr f32 kCell = kShoreSize / static_cast<f32>(kSide - 1);
        const f32 level = ocean_->level();
        auto local = [](u32 i) { return (static_cast<f32>(i) - 0.5f * static_cast<f32>(kSide - 1)) * kCell; };
        std::vector<f32> heights(static_cast<usize>(kSide) * kSide);
        std::vector<Vertex> vertices(heights.size());
        std::vector<u32> indices;
        indices.reserve(static_cast<usize>(kSide - 1) * (kSide - 1) * 6);
        for (u32 j = 0; j < kSide; ++j) {
            for (u32 i = 0; i < kSide; ++i) {
                const f32 x = local(i), z = local(j);
                const usize c = static_cast<usize>(j) * kSide + i;
                const f32 h = shoreGround(x, z);
                heights[c] = level + h;
                const glm::vec3 slope(shoreGround(x - kCell, z) - shoreGround(x + kCell, z), 2.f * kCell,
                                      shoreGround(x, z - kCell) - shoreGround(x, z + kCell));
                vertices[c] = {.position = {x, h, z},
                               .normal = glm::normalize(slope),
                               .tangent = {1.f, 0.f, 0.f, 1.f},
                               .uv = {x / kShoreSize + 0.5f, z / kShoreSize + 0.5f}};
                if (i + 1 < kSide && j + 1 < kSide) {
                    const u32 a = static_cast<u32>(c), b = a + kSide;
                    for (u32 k : {a, b, a + 1, a + 1, b, b + 1}) indices.push_back(k);
                }
            }
        }
        if (auto r = ocean_->setSeabed(
                {.heights = heights, .resolution = {kSide, kSide}, .cellSize = kCell, .center = kShorePosition});
            !r) {
            log::error("Shore: {}", r.error().message);
            return false;
        }
        // Colors: sand, wet near the water, grass behind the dunes, rock where it is steep.
        constexpr u32 kTex = 1024;
        ImageData img;
        img.width = img.height = kTex;
        img.name = "shore color";
        img.pixels.resize(static_cast<usize>(kTex) * kTex * 4);
        std::mt19937 rng(31);
        std::uniform_real_distribution<f32> unit(0.f, 1.f);
        for (u32 j = 0; j < kTex; ++j) {
            for (u32 i = 0; i < kTex; ++i) {
                const f32 x = ((static_cast<f32>(i) + 0.5f) / kTex - 0.5f) * kShoreSize;
                const f32 z = ((static_cast<f32>(j) + 0.5f) / kTex - 0.5f) * kShoreSize;
                const f32 h = shoreGround(x, z);
                const f32 steep = glm::length(glm::vec2(shoreGround(x + 0.4f, z) - h, shoreGround(x, z + 0.4f) - h)) / 0.4f;
                glm::vec3 c = glm::mix(glm::vec3(0.27f, 0.21f, 0.14f), glm::vec3(0.56f, 0.47f, 0.33f),
                                       glm::smoothstep(0.2f, 0.9f, h));
                c = glm::mix(c, glm::vec3(0.16f, 0.24f, 0.08f), glm::smoothstep(3.f, 4.2f, h + 0.5f * unit(rng)));
                c = glm::mix(c, glm::vec3(0.23f, 0.21f, 0.19f), glm::smoothstep(0.35f, 0.7f, steep));
                c *= 0.85f + 0.3f * unit(rng);
                u8* px = img.pixels.data() + (static_cast<usize>(j) * kTex + i) * 4;
                for (int k = 0; k < 3; ++k) px[k] = static_cast<u8>(std::clamp(std::pow(c[k], 1.f / 2.2f), 0.f, 1.f) * 255.f);
                px[3] = 255;
            }
        }
        Material ground{.name = "shore ground", .metallicFactor = 0.f, .roughnessFactor = 0.9f};
        if (auto tex = gpu_->createTexture(img, true)) {
            shoreTexture_ = *tex;
            ground.baseColorTexture = {shoreTexture_, static_cast<BindlessIndex>(DefaultSampler::LinearClamp)};
        }
        auto mesh = gpu_->createMesh(vertices, indices, "shore ground");
        auto material = gpu_->createMaterial(ground);
        if (!mesh || !material) {
            log::error("Shore: no room for its ground");
            return false;
        }
        shoreMesh_ = *mesh;
        shoreMaterial_ = *material;
        shoreEntity_ = scene_->createEntity("shore", kNullEntity,
                                            Transform{.position = {kShorePosition.x, level, kShorePosition.y}});
        scene_->setMesh(shoreEntity_, shoreMesh_, shoreMaterial_);
        log::info("Shore: {0}x{0} samples of {1:.2f} m, {2:.0f} m² below the sea stay dry", kSide, kCell,
                  ocean_->stats().dryBasinArea);
        return true;
    }

    void destroyShore() {
        if (ocean_) ocean_->clearSeabed();
        if (scene_ && scene_->valid(shoreEntity_)) scene_->destroyEntity(shoreEntity_);
        shoreEntity_ = kNullEntity;
        if (gpu_) {
            gpu_->destroyMesh(shoreMesh_);
            gpu_->destroyMaterial(shoreMaterial_);
            gpu_->destroyTexture(shoreTexture_);
        }
        shoreMesh_ = {};
        shoreMaterial_ = {};
        shoreTexture_ = {};
    }

    void destroyOcean() {
        if (!ocean_) return;
        destroyShore();
        if (scene_ && scene_->valid(oceanEntity_)) scene_->destroyEntity(oceanEntity_);
        oceanEntity_ = kNullEntity;
        ocean_.reset(); // frees its mesh, material and textures and clears the scene's waves
    }

    /// About 40 drops per second over the pond, each a cosine bump of water.
    void addRaindrops(f32 dt) {
        const glm::vec2 size = water_->size();
        auto next = [&] {
            waterRng_ = waterRng_ * 1664525u + 1013904223u;
            return static_cast<f32>(waterRng_ >> 8) / static_cast<f32>(1u << 24);
        };
        const f32 expected = 40.f * dt;
        u32 drops = static_cast<u32>(expected);
        if (next() < expected - static_cast<f32>(drops)) ++drops;
        for (u32 i = 0; i < drops; ++i) {
            const glm::vec2 p = (glm::vec2(next(), next()) - 0.5f) * size * 0.8f;
            water_->addWater(p, 0.15f, 1e-3f); // heavy drops: the cells (8 cm) miss real ones
        }
    }

    // -- Lights -----------------------------------------------------------------------

    /// Point the sun along the azimuth / elevation sliders.
    void aimSun() {
        if (!scene_->valid(sun_)) return;
        const f32 az = glm::radians(sunAzimuth_);
        const f32 el = glm::radians(sunElevation_);
        const glm::vec3 toSun(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az));
        scene_->lookAt(sun_, scene_->worldPosition(sun_) - toSun);
    }

    /// The moon, made when it is first needed. 0 lux: none.
    void setMoon(f32 azimuth, f32 elevation, f32 lux) {
        moonAzimuth_ = azimuth;
        moonElevation_ = elevation;
        if (!(lux > 0.f)) {
            if (scene_->valid(moon_)) scene_->destroyEntity(moon_);
            moon_ = kNullEntity;
            return;
        }
        const Light light{.type = LightType::Directional, .color = {0.75f, 0.85f, 1.f}, .intensity = lux, .castShadows = true};
        if (scene_->valid(moon_)) scene_->setLight(moon_, light);
        else moon_ = scene_->createLight("moon", light);
        const f32 az = glm::radians(azimuth), el = glm::radians(elevation);
        scene_->lookAt(moon_, scene_->worldPosition(moon_) - glm::vec3(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az)));
    }

    /// --day: the sun goes round, the moon opposite of it, and the sky takes its colors from them.
    void turnDay(f32 seconds) {
        dayTime_ = glm::fract(dayTime_ + seconds / std::max(options_.day, 1.f));
        const f32 turn = dayTime_ * 2.f * glm::pi<f32>(); // 0 = sunrise in the east (+x), 0.25 = noon
        const f32 height = std::sin(turn) * 0.9f;
        sunElevation_ = glm::degrees(std::asin(height));
        sunAzimuth_ = glm::degrees(std::atan2(std::cos(turn), 0.45f * std::sin(turn) + 0.05f));
        aimSun();
        const f32 day = glm::smoothstep(-0.12f, 0.25f, height), low = 1.f - glm::smoothstep(0.f, 0.35f, std::abs(height));
        Light sun = scene_->registry().get<Light>(sun_);
        sun.intensity = 110000.f * glm::smoothstep(-0.08f, 0.35f, height);
        sun.color = glm::mix(glm::vec3(1.f, 0.96f, 0.9f), glm::vec3(1.f, 0.45f, 0.18f), low);
        scene_->setLight(sun_, sun);
        setMoon(sunAzimuth_ - 180.f + 25.f, -sunElevation_ + 6.f, 0.3f);
        SceneEnvironment& env = scene_->settings.environment;
        env.skyIntensity = glm::mix(0.03f, 12000.f, day * day * day);
        env.zenithColor = glm::mix(glm::vec3(0.25f, 0.45f, 0.85f), glm::vec3(0.2f, 0.28f, 0.6f), low);
        env.horizonColor = glm::mix(glm::vec3(0.7f, 0.8f, 0.92f), glm::vec3(1.f, 0.55f, 0.3f), low * day);
    }

    Entity addLightAtView(LightType type) {
        Light light{.type = type};
        const char* name = "point light";
        // Candela for point and spot lights, lux for directional ones. A 100 W bulb is about
        // 140 cd: bright at night, invisible next to the sun.
        light.intensity = 400.f;
        light.castShadows = type != LightType::Directional;
        light.sourceRadius = type != LightType::Directional ? options_.lightSourceRadius : 0.f;
        if (type == LightType::Spot) {
            light.intensity = 4000.f;
            light.innerConeAngle = glm::radians(20.f);
            light.outerConeAngle = glm::radians(30.f);
            name = "spot light";
        } else if (type == LightType::Directional) {
            light.intensity = 10000.f;
            name = "directional light";
        }
        const glm::vec3 pos = type == LightType::Directional ? glm::vec3(0.f) : fly_.position + fly_.forward() * 2.f;
        const Entity e = scene_->createLight(name, light, Transform{.position = pos});
        scene_->lookAt(e, pos + fly_.forward());
        selected_ = e;
        return e;
    }

    /// A box of fog in front of the camera (or over the scene), glowing faintly.
    /// A unit cube ([-0.5, 0.5]^3) with normals, tangents and UVs per face.
    MeshHandle boxMesh() {
        if (boxMesh_.valid()) return boxMesh_;
        std::vector<Vertex> vertices;
        std::vector<u32> indices;
        const glm::vec3 axes[3] = {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
        for (int a = 0; a < 3; ++a) {
            for (f32 sign : {1.f, -1.f}) {
                const glm::vec3 n = axes[a] * sign;
                const glm::vec3 t = axes[(a + 1) % 3] * sign;
                const glm::vec3 b = glm::cross(n, t);
                const u32 base = static_cast<u32>(vertices.size());
                for (int k = 0; k < 4; ++k) {
                    const glm::vec2 st((k & 1) ? 1.f : -1.f, (k & 2) ? 1.f : -1.f);
                    vertices.push_back({.position = 0.5f * (n + st.x * t + st.y * b),
                                        .normal = n,
                                        .tangent = glm::vec4(t, 1.f),
                                        .uv = st * 0.5f + 0.5f});
                }
                for (u32 i : {0u, 1u, 3u, 0u, 3u, 2u}) indices.push_back(base + i);
            }
        }
        auto mesh = gpu_->createMesh(vertices, indices, "box");
        if (mesh) boxMesh_ = *mesh;
        return boxMesh_;
    }

    /// --probes: a room beside the scene, open toward it, with colored walls, a mirror
    /// block and a rough gold block on a polished floor, lit by the sun through the
    /// opening and a lamp; a box probe fills the room and an ellipsoid probe covers the
    /// ground in front of the opening, blending with it there.
    void createProbeRoom() {
        if (scene_->valid(probeRoom_)) return;
        const MeshHandle box = boxMesh();
        if (!box.valid()) return;
        Aabb bounds = sceneBounds();
        if (bounds.empty()) bounds = Aabb{glm::vec3(-2.f, 0.f, -2.f), glm::vec3(2.f, 1.f, 2.f)};
        probeRoomPosition_ = glm::vec3(bounds.max.x + 9.f, bounds.min.y, bounds.center().z);
        probeRoom_ = scene_->createEntity("probe room", kNullEntity, Transform{.position = probeRoomPosition_});
        auto material = [&](std::string name, glm::vec3 color, f32 metallic, f32 roughness) {
            auto m = gpu_->createMaterial(Material{.name = std::move(name),
                                                   .baseColorFactor = glm::vec4(color, 1.f),
                                                   .metallicFactor = metallic,
                                                   .roughnessFactor = roughness});
            return m ? *m : MaterialHandle{};
        };
        auto part = [&](std::string_view name, glm::vec3 center, glm::vec3 size, MaterialHandle m) {
            const Entity e = scene_->createEntity(name, probeRoom_, Transform{.position = center, .scale = size});
            scene_->setMesh(e, box, m);
            return e;
        };
        // 6 x 3 x 6 m inside, open toward -x.
        part("room floor", {0.f, -0.05f, 0.f}, {7.f, 0.12f, 6.4f}, material("polished floor", glm::vec3(0.04f), 0.f, 0.06f));
        part("room back wall", {3.1f, 1.5f, 0.f}, {0.2f, 3.f, 6.4f}, material("red wall", {0.62f, 0.09f, 0.06f}, 0.f, 0.8f));
        part("room left wall", {0.f, 1.5f, 3.1f}, {6.f, 3.f, 0.2f}, material("green wall", {0.1f, 0.5f, 0.14f}, 0.f, 0.8f));
        part("room right wall", {0.f, 1.5f, -3.1f}, {6.f, 3.f, 0.2f}, material("blue wall", {0.1f, 0.18f, 0.62f}, 0.f, 0.8f));
        part("room ceiling", {0.f, 3.1f, 0.f}, {6.4f, 0.2f, 6.4f}, material("ceiling", glm::vec3(0.8f), 0.f, 0.9f));
        part("mirror block", {0.6f, 0.6f, 0.f}, {1.2f, 1.2f, 1.2f}, material("mirror", glm::vec3(0.95f), 1.f, 0.04f));
        part("gold block", {1.4f, 0.4f, -1.8f}, {0.8f, 0.8f, 0.8f}, material("rough gold", {1.f, 0.78f, 0.34f}, 1.f, 0.35f));
        scene_->createLight("room lamp",
                            Light{.type = LightType::Point, .color = {1.f, 0.85f, 0.65f}, .intensity = 1500.f, .range = 12.f,
                                  .castShadows = true, .sourceRadius = options_.lightSourceRadius},
                            Transform{.position = {1.f, 2.6f, 1.2f}}, probeRoom_);
        scene_->createReflectionProbe("room probe",
                                      ReflectionProbe{.blendDistance = 0.25f, .captureDistance = 60.f, .priority = 1},
                                      Transform{.position = {0.f, 1.5f, 0.f}, .scale = {6.f, 3.f, 6.f}}, probeRoom_);
        scene_->createReflectionProbe("porch probe",
                                      ReflectionProbe{.shape = ReflectionProbeShape::Ellipsoid,
                                                      .captureOffset = {0.f, -1.f, 0.f},
                                                      .blendDistance = 1.5f,
                                                      .captureDistance = 60.f},
                                      Transform{.position = {-5.f, 2.f, 0.f}, .scale = {8.f, 5.f, 8.f}}, probeRoom_);
    }

    /// --hall: a closed stone hall (14 x 5 x 10 m) with marble pillars, a wooden floor, a
    /// table and twelve candles, each a small bright flame with a point light at it. Most of
    /// what is seen is lit by bounces alone, from surfaces lit very unevenly.
    void createHall() {
        if (scene_->valid(hall_)) return;
        const MeshHandle box = boxMesh();
        if (!box.valid()) return;
        Aabb bounds = sceneBounds();
        if (bounds.empty()) bounds = Aabb{glm::vec3(-2.f, 0.f, -2.f), glm::vec3(2.f, 1.f, 2.f)};
        hallPosition_ = glm::vec3(bounds.min.x - 14.f, bounds.min.y, bounds.center().z);
        hall_ = scene_->createEntity("hall", kNullEntity, Transform{.position = hallPosition_});
        auto material = [&](std::string name, glm::vec3 color, f32 roughness, glm::vec3 emissive = glm::vec3(0.f)) {
            auto m = gpu_->createMaterial(Material{.name = std::move(name),
                                                   .baseColorFactor = glm::vec4(color, 1.f),
                                                   .metallicFactor = 0.f,
                                                   .roughnessFactor = roughness,
                                                   .emissiveFactor = emissive});
            return m ? *m : MaterialHandle{};
        };
        auto part = [&](std::string_view name, glm::vec3 center, glm::vec3 size, MaterialHandle m) {
            const Entity e = scene_->createEntity(name, hall_, Transform{.position = center, .scale = size});
            scene_->setMesh(e, box, m);
            return e;
        };
        const MaterialHandle stone = material("hall stone", {0.09f, 0.08f, 0.07f}, 0.85f);
        const MaterialHandle marble = material("hall marble", glm::vec3(0.6f), 0.35f);
        const MaterialHandle wood = material("hall wood", {0.09f, 0.045f, 0.025f}, 0.5f);
        const MaterialHandle wax = material("wax", glm::vec3(0.85f, 0.8f, 0.7f), 0.6f);
        const MaterialHandle flame = material("flame", glm::vec3(0.f), 1.f, {100.f, 45.f, 12.f});
        part("hall floor", {0.f, -0.15f, 0.f}, {15.f, 0.4f, 11.f}, wood);
        part("hall ceiling", {0.f, 5.15f, 0.f}, {15.f, 0.3f, 11.f}, stone);
        part("hall wall -x", {-7.15f, 2.5f, 0.f}, {0.3f, 5.6f, 10.6f}, stone);
        part("hall wall +x", {7.15f, 2.5f, 0.f}, {0.3f, 5.6f, 10.6f}, stone);
        part("hall wall -z", {0.f, 2.5f, -5.15f}, {14.6f, 5.6f, 0.3f}, stone);
        part("hall wall +z", {0.f, 2.5f, 5.15f}, {14.6f, 5.6f, 0.3f}, stone);
        for (f32 x : {-3.f, 0.f, 3.f}) {
            for (f32 z : {-2.2f, 2.2f}) part("pillar", {x, 2.5f, z}, {0.5f, 5.2f, 0.5f}, marble);
        }
        part("table", {1.5f, 0.8f, 0.f}, {2.2f, 0.08f, 0.9f}, wood);
        for (f32 x : {0.6f, 2.4f}) part("table leg", {x, 0.4f, 0.f}, {0.1f, 0.8f, 0.7f}, wood);
        figure_ = part("figure", {-1.f, 0.95f, -0.6f}, {0.45f, 1.8f, 0.3f}, marble);
        const glm::vec3 candles[] = {{-3.f, 0.05f, -2.7f}, {0.6f, 0.05f, 2.8f},  {3.f, 0.05f, 1.6f},  {1.1f, 0.84f, 0.1f},
                                     {2.1f, 0.84f, -0.2f}, {6.6f, 0.05f, -4.6f}, {-6.6f, 0.05f, -4.6f}, {6.7f, 0.05f, 4.6f},
                                     {0.f, 0.05f, -4.7f},  {-6.7f, 0.05f, 0.f},  {4.6f, 0.05f, -2.2f}, {-1.4f, 0.05f, 4.7f}};
        for (const glm::vec3& at : candles) {
            part("candle", at + glm::vec3(0.f, 0.08f, 0.f), {0.05f, 0.16f, 0.05f}, wax);
            const Entity flameEntity = part("flame", at + glm::vec3(0.f, 0.185f, 0.f), {0.02f, 0.06f, 0.02f}, flame);
            const Entity light = scene_->createLight("candle light",
                                Light{.type = LightType::Point, .color = {1.f, 0.5f, 0.18f}, .intensity = 2.f,
                                      .castShadows = true, .sourceRadius = 0.f},
                                Transform{.position = at + glm::vec3(0.f, 0.22f, 0.f)}, hall_);
            candles_.push_back(flameEntity);
            candles_.push_back(light);
        }
    }

    /// --town: 10 x 10 houses, each with a door, a glass pane beside it and a dozen balls inside,
    /// three walkers in the streets. From the street nearly all of it is hidden.
    void createTown() {
        const MeshHandle box = boxMesh(), ball = ballMesh();
        if (!box.valid() || !ball.valid()) return;
        Aabb bounds = sceneBounds();
        if (bounds.empty()) bounds = Aabb{glm::vec3(-2.f, 0.f, -2.f), glm::vec3(2.f, 1.f, 2.f)};
        townPosition_ = glm::vec3(bounds.max.x + 40.f, bounds.min.y, bounds.center().z - 50.f);
        const Entity town = scene_->createEntity("town", kNullEntity, Transform{.position = townPosition_});
        auto material = [&](std::string name, glm::vec4 color, AlphaMode alpha = AlphaMode::Opaque) {
            auto m = gpu_->createMaterial(Material{.name = std::move(name), .baseColorFactor = color, .metallicFactor = 0.f,
                                                   .roughnessFactor = 0.8f, .alphaMode = alpha});
            return m ? *m : MaterialHandle{};
        };
        const MaterialHandle glass = material("pane", {0.5f, 0.7f, 0.8f, 0.3f}, AlphaMode::Blend);
        const MaterialHandle cobbles = material("cobbles", {0.2f, 0.19f, 0.18f, 1.f});
        const MaterialHandle roof = material("roof", {0.3f, 0.09f, 0.05f, 1.f});
        std::array<MaterialHandle, 8> paints;
        for (u32 i = 0; i < paints.size(); ++i) {
            const f32 a = 0.8f * static_cast<f32>(i);
            // Every other one alpha tested (and never cut), for the masked buckets.
            paints[i] = material("paint", {0.5f + 0.3f * std::sin(a), 0.5f + 0.3f * std::sin(a + 2.f), 0.5f + 0.3f * std::sin(a + 4.f), 1.f},
                                 i % 2 ? AlphaMode::Mask : AlphaMode::Opaque);
        }
        auto part = [&](MeshHandle mesh, Entity parent, glm::vec3 center, glm::vec3 size, MaterialHandle m) {
            const Entity e = scene_->createEntity("town part", parent, Transform{.position = center, .scale = size});
            scene_->setMesh(e, mesh, m);
            return e;
        };
        part(box, town, {50.f, -0.1f, 50.f}, {104.f, 0.2f, 104.f}, cobbles);
        for (u32 z = 0; z < 10; ++z) {
            for (u32 x = 0; x < 10; ++x) {
                const u32 n = z * 10 + x;
                const MaterialHandle wall = paints[(n * 2) % 8];
                const Entity house = scene_->createEntity("house", town, Transform{.position = {5.f + 10.f * static_cast<f32>(x), 0.f, 5.f + 10.f * static_cast<f32>(z)}});
                part(box, house, {-3.4f, 1.6f, 0.f}, {0.2f, 3.2f, 7.f}, wall);
                part(box, house, {3.4f, 1.6f, 0.f}, {0.2f, 3.2f, 7.f}, wall);
                part(box, house, {0.f, 1.6f, -3.4f}, {6.6f, 3.2f, 0.2f}, wall);
                part(box, house, {-2.05f, 1.6f, 3.4f}, {2.5f, 3.2f, 0.2f}, wall);
                part(box, house, {1.8f, 1.6f, 3.4f}, {3.f, 3.2f, 0.2f}, wall);
                part(box, house, {0.f, 3.3f, 0.f}, {7.4f, 0.2f, 7.4f}, roof);
                part(box, house, {-0.25f, 2.7f, 3.4f}, {1.1f, 1.f, 0.05f}, glass);
                for (u32 k = 0; k < 12; ++k) {
                    const f32 r = 0.15f + 0.03f * static_cast<f32>((n + k) % 6);
                    part(ball, house, {-2.4f + 1.6f * static_cast<f32>(k % 4), r, -2.2f + 1.7f * static_cast<f32>(k / 4)}, glm::vec3(r), paints[(n + k) % 8]);
                }
            }
        }
        for (u32 i = 0; i < 3; ++i) walkers_.push_back(part(box, town, {10.f * static_cast<f32>(i + 1), 0.9f, 10.f}, {0.4f, 1.8f, 0.4f}, paints[i]));
    }

    /// Eye in the town's coordinates; turned `degrees` from +x toward +z.
    void aimTownCamera(glm::vec3 eye, f32 degrees) {
        const f32 a = glm::radians(degrees);
        eye += townPosition_;
        fly_.setFromTransform(glm::inverse(glm::lookAt(eye, eye + glm::vec3(std::cos(a), -0.05f, std::sin(a)), glm::vec3(0.f, 1.f, 0.f))));
        scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
        scene_->setActiveCamera(editorCamera_);
    }

    // -- Occlusion culling (--occlusion-test) ---------------------------------------------------

    /// The same poses with and without occlusion culling must give the same draws in every
    /// pixel, also in the first frame after a cut, a turn or a step past a corner.
    void runOcclusionTestStep() {
        constexpr u32 kFirst = 8, kPoses = 48;
        const u32 frame = occlusionFrame_++;
        if (frame == 0) debugView_ = SceneDebugView::DrawId;
        if (frame < kFirst) return;
        const u32 step = frame - kFirst;
        occlusion_ = step < kPoses;
        if (step > 2 && step < kPoses) {
            const GpuSceneStats st = gpu_->stats();
            check(st.occlusionLastFrame, "occlusion test: it ran");
            occludedSeen_ = std::max(occludedSeen_, st.occludedDraws);
            lateSeen_ = std::max(lateSeen_, st.lateDraws);
            if (step >= 43) orthoOccludedSeen_ = std::max(orthoOccludedSeen_, st.occludedDraws);
        }
        if (step >= 2 * kPoses) return;
        const u32 pose = step % kPoses;
        const f32 t = static_cast<f32>(pose);
        if (pose < 14) {
            aimTownCamera({10.f, 1.7f, 4.f + 1.1f * t}, 90.f - 3.f * t); // along a street, turning into the next
        } else if (pose < 20) {
            aimTownCamera({14.5f + 0.1f * t, 1.7f, 20.f}, 60.f * t); // turning on the spot
        } else if (pose < 28) {
            aimTownCamera({4.75f, 1.6f, 11.f - 1.1f * (t - 20.f)}, 270.f); // through a door, into the wall behind
        } else if (pose < 36) {
            aimTownCamera({10.f * static_cast<f32>(1 + pose % 5), 1.7f, 10.f * static_cast<f32>(1 + pose % 7)}, 77.f * t); // cuts
        } else {
            aimTownCamera({30.f, 1.f + 1.5f * (t - 36.f), 40.f}, 200.f + 4.f * t); // up over the roofs
        }
        // The last through an orthographic camera.
        scene_->patch<Camera>(editorCamera_, [&](Camera& c) {
            c.projection = pose >= 38 ? Projection::Orthographic : Projection::Perspective;
            c.orthoHeight = 12.f;
        });
        for (u32 i = 0; i < walkers_.size(); ++i) {
            scene_->setPosition(walkers_[i], {10.f * static_cast<f32>(i + 1) - 2.f, 0.9f, 2.f + 1.7f * std::fmod(t + 4.f * static_cast<f32>(i), 14.f)});
        }
        auto requested = renderer()->requestScreenshot({.onComplete = [this, step, pose](const Expected<Screenshot>& shot) {
            if (!shot) return;
            ++occlusionShots_;
            if (step < kPoses) {
                occlusionImages_.push_back(shot->pixels);
                return;
            }
            u32 differ = 0;
            const auto& with = occlusionImages_[pose];
            for (usize i = 0; i + 3 < with.size() && i < shot->pixels.size(); i += 4) {
                // Dithering, new every frame, changes a value by one.
                int most = 0;
                for (usize c = 0; c < 3; ++c) most = std::max(most, std::abs(int(with[i + c]) - int(shot->pixels[i + c])));
                differ += most > 2 ? 1 : 0;
            }
            if (differ) log::error("Occlusion test: pose {}: {} pixels differ", pose, differ);
            check(differ == 0, "occlusion test: the same image");
            if (occlusionShots_ == 2 * kPoses) reportOcclusionTest();
        }});
        if (!requested) log::error("--occlusion-test: {}", requested.error().message);
    }

    void reportOcclusionTest() {
        occlusionReported_ = true;
        log::info("Occlusion test: {} frames compared; up to {} draws hidden ({} orthographic), {} late", occlusionShots_ / 2, occludedSeen_, orthoOccludedSeen_, lateSeen_);
        occlusionImages_.clear();
        check(occludedSeen_ > 100 && orthoOccludedSeen_ > 20 && lateSeen_ > 0, "occlusion test: draws were hidden, and came into sight");
    }

    // -- Cluster culling (--cluster-test) -------------------------------------------------------

    void aimAt(const glm::mat4& cameraToWorld) {
        fly_.setFromTransform(cameraToWorld);
        scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
        scene_->setActiveCamera(editorCamera_);
    }

    /// The same poses with and without cluster culling must give the same image: lit, for the shadow
    /// maps, then the normals. Then with detail levels: nearly the same.
    void runClusterTestStep() {
        constexpr u32 kFirst = 10, kPoses = sandbox::Ruins::kPoses;
        if (!ruins_ || !ruins_->valid()) return;
        const u32 frame = clusterFrame_++;
        if (gpu_->stats().clustersPending > 0) std::this_thread::sleep_for(std::chrono::seconds(4)); // the background threads
        if (frame == 0) {
            // Nothing that depends on the frames before.
            scene_->settings.fog.enabled = false;
            scene_->settings.reflections.enabled = false;
            scene_->settings.shadows.reuse = false;
            scene_->settings.shadows.cascadeMargin = 0.f;
            post_->settings.motionBlur.enabled = false;
        }
        if (frame < kFirst) return;
        const u32 step = frame - kFirst;
        const u32 part = step / kPoses, pose = step % kPoses;
        if (step == 0) {
            check(sandbox::testMeshClusters(*gpu_) == 0, "cluster test: the clusters are right");
            const GpuSceneStats st = gpu_->stats();
            check(st.clusteredMeshes >= 3 && st.clusters * 128 >= ruins_->triangles(), "cluster test: the walls are clustered");
        }
        if (step > 2 && part < 6) {
            const GpuSceneStats st = gpu_->stats();
            const u32 before = (step - 3) / kPoses; // the statistics are of some frames ago
            if (before == part) {
                auto& sums = clusterSums_[part < 4 ? part % 2 : 2];
                sums[0] += st.trianglesDrawn;
                sums[1] += st.shadowTriangles;
                clustersTested_ += st.clustersTested;
                clustersDrawn_ += st.clustersDrawn;
                clusterLate_ = std::max(clusterLate_, st.lateDraws);
            }
        }
        const f32 detail = options_.detail.value_or(SceneView{}.detailError);
        scene_->settings.shadows.detailError = detail_ = part < 4 ? 0.f : detail;
        clusters_ = part % 2 == 0 || part >= 4;
        if (part >= 6) {
            clusters_ = options_.clusters;
            return;
        }
        debugView_ = part < 2 || part == 4 ? SceneDebugView::Lit : SceneDebugView::Normals;
        aimAt(ruins_->pose(pose));
        scene_->patch<Camera>(editorCamera_, [&](Camera& c) {
            c.projection = pose >= 21 ? Projection::Orthographic : Projection::Perspective;
            c.orthoHeight = 14.f;
        });
        auto requested = renderer()->requestScreenshot({.onComplete = [this, part, pose](const Expected<Screenshot>& shot) {
            if (!shot) return;
            if (part >= 4) {
                compareDetail(part, pose, *shot);
                return;
            }
            if (part % 2 == 0) {
                clusterImages_.push_back(shot->pixels);
                return;
            }
            clusterReference_.push_back(shot->pixels);
            u32 differ = 0;
            const auto& with = clusterImages_[pose];
            for (usize i = 0; i + 3 < with.size() && i < shot->pixels.size(); i += 4) {
                int most = 0; // dithering changes a value by one
                for (usize c = 0; c < 3; ++c) most = std::max(most, std::abs(int(with[i + c]) - int(shot->pixels[i + c])));
                differ += most > 2 ? 1 : 0;
            }
            if (differ) log::error("Cluster test: {} pose {}: {} pixels differ", part == 1 ? "lit" : "normals", pose, differ);
            check(differ == 0, "cluster test: the same image");
            if (pose + 1 < kPoses) return;
            clusterImages_.clear();
        }});
        if (!requested) log::error("--cluster-test: {}", requested.error().message);
    }

    /// Fewer triangles may change the image a little, but leave no gaps, and nothing out of its place. Compares averages
    /// of 4 x 4 pixels: single ones are a sample each of relief finer than they are, without anti-aliasing.
    void compareDetail(u32 part, u32 pose, const Screenshot& shot) {
        constexpr u32 kBlock = 4;
        const auto& all = clusterReference_[(part - 4) * sandbox::Ruins::kPoses + pose];
        u64 sum = 0;
        u32 off = 0, blocks = 0;
        for (u32 y = 0; y + kBlock <= shot.extent.y; y += kBlock) {
            for (u32 x = 0; x + kBlock <= shot.extent.x; x += kBlock, ++blocks) {
                int most = 0;
                for (usize c = 0; c < 3; ++c) {
                    int d = 0;
                    for (u32 k = 0; k < kBlock * kBlock; ++k) {
                        const usize at = (usize(y + k / kBlock) * shot.extent.x + x + k % kBlock) * 4 + c;
                        d += int(all[at]) - int(shot.pixels[at]);
                    }
                    most = std::max(most, std::abs(d));
                }
                sum += static_cast<u64>(most);
                off += most > 24 * static_cast<int>(kBlock * kBlock) ? 1 : 0;
            }
        }
        const f64 mean = static_cast<f64>(sum) / (kBlock * kBlock) / std::max(blocks, 1u), share = static_cast<f64>(off) / std::max(blocks, 1u);
        auto& worst = detailWorst_[part - 4];
        worst = {std::max(worst[0], mean), std::max(worst[1], share)};
        if (part == 5 && pose + 1 == sandbox::Ruins::kPoses) reportClusterTest();
    }

    void reportClusterTest() {
        clusterReported_ = true;
        const auto millions = [](u64 n) { return static_cast<f64>(n) / 1e6 / (2.0 * (sandbox::Ruins::kPoses - 3)); };
        log::info("Cluster test: camera {:.2f} M triangles a frame instead of {:.2f}, shadows {:.2f} instead of {:.2f}; {} of {} clusters drawn",
                  millions(clusterSums_[0][0]), millions(clusterSums_[1][0]), millions(clusterSums_[0][1]), millions(clusterSums_[1][1]),
                  clustersDrawn_, clustersTested_);
        log::info("Cluster test: with detail levels camera {:.2f}, shadows {:.2f}; lit image off by {:.2f} of 255 on average, {:.2f} % of blocks by more than 24; normals {:.2f}, {:.2f} %",
                  millions(clusterSums_[2][0]), millions(clusterSums_[2][1]), detailWorst_[0][0], detailWorst_[0][1] * 100.0, detailWorst_[1][0],
                  detailWorst_[1][1] * 100.0);
        clusterReference_.clear();
        if (options_.clusterCommands) return; // too few of them, perhaps
        check(clusterSums_[0][0] * 2 < clusterSums_[1][0], "cluster test: less than half of the camera's triangles");
        check(clusterSums_[0][1] < clusterSums_[1][1], "cluster test: fewer triangles in the shadow maps");
        if (options_.detail) return;
        check(clusterSums_[2][0] < clusterSums_[0][0] && clusterSums_[2][1] * 5 < clusterSums_[1][1] * 2, "cluster test: fewer still with detail levels");
        // About 1 and 0.001 from 240x135 to 640x360; with errors of 12 pixels allowed 5 and 0.04.
        check(detailWorst_[0][0] < 2.0 && detailWorst_[0][1] < 0.005, "cluster test: nearly the same image with detail levels");
    }

    // -- Shadow reuse (--shadow-test) -----------------------------------------------------------

    /// Every third frame changes one thing; the next must draw the shadow maps that show it,
    /// the one after it none.
    void runShadowTestStep() {
        constexpr u64 kFirst = 8;
        if (shadowTestFrame_ == 0) {
            if (!scene_->valid(figure_)) return;
            shadowTestProp_ = std::exchange(figure_, kNullEntity); // no longer paced by animate()
            scene_->settings.shadows.staggerCascades = false;       // changes show in the next frame
        }
        const u64 frame = shadowTestFrame_++;
        if (frame < kFirst) return;
        const u32 step = static_cast<u32>((frame - kFirst) / 3);
        const u32 phase = static_cast<u32>((frame - kFirst) % 3);
        const GpuSceneStats st = gpu_->stats(); // of the last frame
        struct Change {
            const char* name;
            u32 atLeast, atMost; ///< views drawn
        };
        // The hall's camera sees 4 cascades and 4 cubes: 28 views.
        // By day the exposure leaves the candles too short a range for maps.
        const bool night = std::string_view(kPresets[options_.preset]) == "night";
        // Those of the sun stay where they are for a small move, unless they have no margin;
        // but three see plants outside, whose sway is finer near the camera.
        const bool follows = scene_->settings.shadows.cascadeMargin <= 0.f;
        const Change kChanges[] = {
            {"figure moved", 1, 27},        {"figure set where it is", 0, 0}, {"marble recolored", 0, 0},
            {"marble made glass", 1, 28},    {"marble solid again", 1, 28},    {"figure casts no shadow", 1, 27},
            {"figure hidden", 0, 0},         {"figure back", 1, 27},           {"candle moved", night ? 6u : 0u, 6},
            {"candle dimmed", 0, 0},         {"camera moved a little", follows ? 1u : 0u, follows ? 4u : 3u},  {"figure removed", 1, 27},
        };
        constexpr u64 kPacing = kFirst + 3 * std::size(kChanges);
        if (frame > kPacing) {
            pacingShadowTest(frame - kPacing, st);
            return;
        }
        if (!scene_->settings.shadows.reuse) {
            check(st.shadowViewsDrawn == st.shadowViews, "shadow test: without reuse every view is drawn");
        } else if (phase != 1) {
            check(st.shadowViewsDrawn == 0 && st.shadowViewsSplit == 0, "shadow test: nothing changed, nothing drawn");
        } else {
            const Change& c = kChanges[step];
            log::info("Shadow test: {}: {} of {} views drawn", c.name, st.shadowViewsDrawn, st.shadowViews);
            check(st.shadowViewsDrawn >= c.atLeast && st.shadowViewsDrawn <= c.atMost, c.name);
        }
        if (phase != 0 || step == std::size(kChanges)) return;

        const Entity candle = candles_[23]; // the light of the last, near the camera: it has a shadow map
        auto editMaterial = [&](auto&& edit) {
            const MaterialHandle handle = scene_->registry().get<MeshRenderer>(shadowTestProp_).material;
            Material m = *gpu_->material(handle);
            edit(m);
            gpu_->updateMaterial(handle, m);
        };
        auto editRenderer = [&](auto&& edit) { scene_->patch<MeshRenderer>(shadowTestProp_, edit); };
        const glm::vec3 place{0.4f, 0.95f, 0.9f};
        switch (step) {
        case 0:
        case 1: scene_->setPosition(shadowTestProp_, place); break;
        case 2: editMaterial([](Material& m) { m.baseColorFactor = glm::vec4(0.2f, 0.4f, 0.6f, 1.f); }); break;
        case 3: editMaterial([](Material& m) { m.transmissionFactor = 1.f; }); break;
        case 4: editMaterial([](Material& m) { m.transmissionFactor = 0.f; }); break;
        case 5: editRenderer([](MeshRenderer& r) { r.castShadows = false; }); break;
        case 6: editRenderer([](MeshRenderer& r) { r.visible = false; }); break;
        case 7: editRenderer([](MeshRenderer& r) { r.castShadows = r.visible = true; }); break;
        case 8: {
            Transform moved = scene_->registry().get<Transform>(candle);
            moved.position += glm::vec3(0.3f, 0.2f, 0.f);
            scene_->setTransform(candle, moved);
            break;
        }
        case 9: {
            Light dimmed = scene_->registry().get<Light>(candle);
            dimmed.intensity *= 0.97f;
            scene_->setLight(candle, dimmed);
            break;
        }
        case 10: {
            const glm::vec3 eye = hallPosition_ + glm::vec3(-5.2f, 1.7f, 3.f);
            const glm::vec3 target = hallPosition_ + glm::vec3(1.5f, 1.4f, -1.f);
            fly_.setFromTransform(glm::inverse(glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f))));
            scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
            break;
        }
        default: scene_->destroyEntity(shadowTestProp_); break;
        }
    }

    /// Then a second figure paces, a wall is moved behind it, and the sun creeps on.
    void pacingShadowTest(u64 frame, const GpuSceneStats& st) {
        ShadowSettings& sh = scene_->settings.shadows;
        const bool split = sh.reuse && sh.splitMoving;
        auto sunCreeps = [&] { sunAzimuth_ += 0.015f; aimSun(); };
        if (frame == 1) {
            sh.staggerCascades = options_.shadowStagger;
            shadowTestProp_ = scene_->createEntity("pacing figure", hall_, Transform{.position = {0.4f, 0.95f, 0.9f}, .scale = {0.45f, 1.8f, 0.3f}});
            scene_->setMesh(shadowTestProp_, boxMesh(), scene_->registry().get<MeshRenderer>(candles_[0]).material);
            shadowTestWall_ = scene_->createEntity("new wall", hall_, Transform{.position = {-2.f, 1.f, -1.5f}, .scale = {0.8f, 2.f, 0.2f}});
            scene_->setMesh(shadowTestWall_, boxMesh(), scene_->registry().get<MeshRenderer>(candles_[0]).material);
        }
        if (frame > 1 && frame < 34) scene_->setPosition(shadowTestProp_, {0.4f + 0.02f * static_cast<f32>(frame), 0.95f, 0.9f});
        if (split && ((frame >= 10 && frame < 13) || (frame >= 15 && frame < 20))) {
            if (st.shadowViewsDrawn != 0) log::info("Shadow test: pacing frame {}: {} views drawn, {} split", frame, st.shadowViewsDrawn, st.shadowViewsSplit);
            // By day other lamps have the maps: the figure walks into one of their views, drawn whole twice.
            const bool night = std::string_view(kPresets[options_.preset]) == "night";
            check(st.shadowViewsDrawn <= (night ? 0u : 1u) && st.shadowViewsSplit > 0, "shadow test: only the pacing figure is drawn");
        }
        if (frame == 13) scene_->setPosition(shadowTestWall_, {-2.f, 1.f, -1.2f});
        if (frame == 14 && split) {
            log::info("Shadow test: wall moved behind the figure: {} views drawn, {} split", st.shadowViewsDrawn, st.shadowViewsSplit);
            check(st.shadowViewsDrawn > 0 && st.shadowViewsDrawn < st.shadowViews, "shadow test: the wall's views are drawn again");
        }
        // 0.2 degrees in 14 frames: one step for each of the four cascades.
        if (frame >= 20 && frame < 34) sunCreeps();
        if (frame >= 21 && frame < 35) shadowTestDrawn_ += st.shadowViewsDrawn;
        if (frame == 34) sh.sunStepDegrees = 0.f; // from here on, exactly where the sun is
        if (frame == 35 && split) {
            log::info("Shadow test: sun turned over 14 frames: {} views drawn", shadowTestDrawn_);
            check(shadowTestDrawn_ == 4, "shadow test: the cascades follow the sun in steps");
        }
        // A walk of 2 m with a turn of 20 degrees: the cascades stay in place for most of it.
        if (frame >= 36 && frame < 76) {
            const f32 t = static_cast<f32>(frame - 35) / 40.f;
            const glm::vec3 eye = hallPosition_ + glm::vec3(-5.2f + 2.f * t, 1.7f, 3.f);
            const f32 turn = glm::radians(-31.f + 20.f * t);
            fly_.setFromTransform(glm::inverse(glm::lookAt(eye, eye + glm::vec3(std::cos(turn), -0.05f, std::sin(turn)), glm::vec3(0.f, 1.f, 0.f))));
            scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
        }
        if (frame == 36) shadowTestDrawn_ = 0;
        if (frame >= 37 && frame < 77) shadowTestDrawn_ += st.shadowViewsDrawn;
        if (frame == 77) {
            log::info("Shadow test: walked 40 frames: {} views drawn", shadowTestDrawn_);
            // All four every frame would be 160, before any lamp gets or loses its map.
            check(!sh.reuse || sh.cascadeMargin <= 0.f || shadowTestDrawn_ < 80, "shadow test: the cascades stay in place");
            log::info("Shadow test finished");
        }
    }

    // -- Steadiness (--steadiness) --------------------------------------------------------------

    /// Keep the mean light of every 16 x 16 pixel patch of this frame; report after the last.
    void measureSteadiness(u64 frameIndex) {
        const u64 last = config().maxFrames;
        if (options_.steadiness < 2 || last < options_.steadiness + 1 || frameIndex + options_.steadiness < last) return;
        auto requested = renderer()->requestScreenshot({.onComplete = [this](const Expected<Screenshot>& shot) {
            if (!shot) return;
            constexpr u32 kPatch = 16;
            const u32 nx = shot->extent.x / kPatch, ny = shot->extent.y / kPatch;
            std::vector<f32> means(usize{nx} * ny, 0.f);
            for (u32 y = 0; y < ny * kPatch; ++y) {
                for (u32 x = 0; x < nx * kPatch; ++x) {
                    const u8* p = shot->pixels.data() + (usize{y} * shot->extent.x + x) * 4;
                    auto linear = [](u8 v) { return std::pow(static_cast<f32>(v) / 255.f, 2.2f); };
                    means[usize{y / kPatch} * nx + x / kPatch] +=
                        (0.2126f * linear(p[0]) + 0.7152f * linear(p[1]) + 0.0722f * linear(p[2])) / (kPatch * kPatch);
                }
            }
            patches_.push_back(std::move(means));
        }});
        if (!requested) log::error("--steadiness: {}", requested.error().message);
    }

    void reportSteadiness() {
        if (patches_.size() < 2) return;
        std::vector<f32> deviations, steps;
        const f32 n = static_cast<f32>(patches_.size());
        for (usize i = 0; i < patches_[0].size(); ++i) {
            f32 mean = 0.f, square = 0.f, step = 0.f;
            for (usize k = 0; k < patches_.size(); ++k) {
                const f32 v = patches_[k][i];
                mean += v / n;
                square += v * v / n;
                if (k > 0) step = std::max(step, std::abs(v - patches_[k - 1][i]) / std::max(std::max(v, patches_[k - 1][i]), 1e-3f));
            }
            // Darker than about 3 of 255: a step of one looks like a flash and is not seen.
            if (mean < 5e-4f) continue;
            deviations.push_back(std::sqrt(std::max(square - mean * mean, 0.f)) / mean);
            steps.push_back(step);
        }
        if (options_.hallDark) {
            std::string course;
            for (const auto& frame : patches_) {
                f64 sum = 0.0;
                for (f32 v : frame) sum += v;
                course += std::format(" {:.2f}", 1000.0 * sum / static_cast<f64>(frame.size()));
            }
            log::info("Mean light per frame (x 0.001):{}", course);
        }
        if (deviations.empty()) return;
        std::ranges::sort(deviations);
        std::ranges::sort(steps);
        auto at = [](const std::vector<f32>& v, f32 q) { return 100.f * v[static_cast<usize>(q * static_cast<f32>(v.size() - 1))]; };
        log::info("Steadiness over {} frames, {} patches: deviation {:.2f} % median, {:.2f} % p95, {:.2f} % worst; "
                  "largest frame to frame step {:.2f} % median, {:.2f} % p95, {:.2f} % worst",
                  patches_.size(), deviations.size(), at(deviations, 0.5f), at(deviations, 0.95f), at(deviations, 1.f),
                  at(steps, 0.5f), at(steps, 0.95f), at(steps, 1.f));
    }

    /// --mirror-test: what the big mirror shows, against the same room seen from behind the mirror
    /// (where the viewer's picture stands), swapped left and right.
    void mirrorTest() {
        const u32 kSettle = options_.gi ? 60 : 8;
        const u32 frame = mirrorFrame_++;
        if (frame == 0) {
            mirrorsGood_ &= check(gpu_->rayTracingSupported(), "mirror test: this GPU has ray queries");
            scene_->settings.reflections.bounces = 3;
        }
        if (frame == kSettle || frame == 2 * kSettle) {
            const auto requested = renderer()->requestScreenshot({.onComplete = [this](const Expected<Screenshot>& shot) {
                if (shot) mirrorShots_.push_back(*shot);
            }});
            check(requested.has_value(), "mirror test: a picture");
        }
        if (frame == kSettle + 1) {
            mirrorsGood_ &= check(gpu_->stats().rayTracedReflections, "mirror test: reflections are ray traced");
            fly_.setFromTransform(mirrors_->behindMirror());
            scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
            scene_->settings.reflections.bounces = 2; // the big mirror was the first of three
        }
        if (mirrorShots_.size() < 2) return;
        const Screenshot &seen = mirrorShots_[0], &direct = mirrorShots_[1];
        const i32 w = static_cast<i32>(seen.extent.x), h = static_cast<i32>(seen.extent.y);
        const glm::vec4 area = mirrors_->mirrorOnScreen(scene_->registry().get<Camera>(editorCamera_).projectionMatrix(static_cast<f32>(w) / static_cast<f32>(h)));
        const i32 x0 = static_cast<i32>(area.x * static_cast<f32>(w)) + 2, x1 = static_cast<i32>(area.z * static_cast<f32>(w)) - 2;
        const i32 y0 = static_cast<i32>(area.y * static_cast<f32>(h)) + 2, y1 = static_cast<i32>(area.w * static_cast<f32>(h)) - 2;
        u32 count = 0, wrong = 0;
        for (i32 y = y0; y < y1; ++y) {
            for (i32 x = x0; x < x1; ++x) {
                const u8* a = seen.pixels.data() + (usize(y) * usize(w) + usize(x)) * 4;
                // Edges may lie a pixel off.
                i32 best = 255;
                for (i32 dy = -1; dy <= 1; ++dy) {
                    for (i32 dx = -1; dx <= 1; ++dx) {
                        const u8* b = direct.pixels.data() + (usize(y + dy) * usize(w) + usize(w - 1 - (x + dx))) * 4;
                        i32 most = 0;
                        for (int c = 0; c < 3; ++c) most = std::max(most, std::abs(i32{a[c]} - i32{b[c]}));
                        best = std::min(best, most);
                    }
                }
                ++count;
                if (best > 16) ++wrong;
            }
        }
        const f64 share = 100.0 * wrong / std::max(count, 1u);
        log::info("Mirror test: {} of {} pixels in the mirror differ from the view from behind it ({:.2f} %)", wrong, count, share);
        mirrorsGood_ &= check(count > 1000 && share < (options_.gi ? 8.0 : 2.0), "mirror test: the mirror shows the room as it is");
        requestQuit(mirrorsGood_ ? 0 : 4);
    }

    /// --walk: the same path whatever the frame rate.
    void walk() {
        const GpuSceneStats st = gpu_->stats(); // of the last frame
        walkViews_ += glm::u64vec3(st.shadowViews, st.shadowViewsDrawn, st.shadowViewsSplit);
        const Entity cam = scene_->activeCamera();
        if (!scene_->valid(cam)) return;
        const glm::mat4 world = scene_->worldMatrix(cam);
        const glm::vec3 eye(world[3]);
        const glm::mat3 turn(glm::rotate(glm::mat4(1.f), glm::radians(options_.walk.y), glm::vec3(0.f, 1.f, 0.f)));
        const glm::vec3 look = turn * -glm::vec3(world[2]);
        const glm::vec3 next = eye + glm::normalize(glm::vec3(look.x, 0.f, look.z)) * options_.walk.x;
        fly_.setFromTransform(glm::inverse(glm::lookAt(next, next + look, glm::vec3(0.f, 1.f, 0.f))));
        scene_->setWorldMatrix(cam, fly_.worldMatrix());
    }

    /// --churn: what an application does that streams its world around the camera. The patches
    /// come out the same every time, so the image does not depend on it.
    void churn() {
        const Device::UploadStats& up = renderer()->stats().uploads; // of the last frame
        if (churnFrame_ > 1) { // past the loading
            churnWaits_ += up.waits;
            churnWaitMs_ += up.waitMs;
            churnBytes_ += up.bytes;
        }
        const i32 frame = churnFrame_++;
        if (frame > 0 && options_.churn.y >= 0 && frame >= options_.churn.y) return;
        const f64 start = monotonicSeconds();
        for (MeshHandle m : churned_) gpu_->destroyMesh(m); // and their instances
        churned_.clear();
        for (i32 i = 0; i < options_.churn.x; ++i) {
            auto mesh = gpu_->createGridMesh({65, 65}, {0.9f, 0.9f}, {0.f, 0.f}, {1.f, 1.f}, "churned patch");
            if (!mesh) {
                log::error("--churn: {}", mesh.error().message);
                return;
            }
            churned_.push_back(*mesh);
            const glm::vec3 at(static_cast<f32>(i % 8) - 3.5f, 0.07f, 4.f + static_cast<f32>(i / 8));
            if (auto r = gpu_->addInstance(*mesh, {}, glm::translate(glm::mat4(1.f), at)); !r)
                log::error("--churn: {}", r.error().message);
        }
        if (frame > 0) {
            churnMs_ += (monotonicSeconds() - start) * 1000.0;
            ++churnFrames_;
        }
    }

    void reportChurn() {
        log::info("Churn: {} meshes a frame took {:.2f} ms of CPU time a frame over {} frames; {:.1f} MB uploaded, {} waits for the GPU ({:.1f} ms)",
                  options_.churn.x, churnFrames_ > 0 ? churnMs_ / churnFrames_ : 0.0, churnFrames_,
                  static_cast<f64>(churnBytes_) / 1e6, churnWaits_, churnWaitMs_);
        check(churnWaits_ == 0, "churn: creating meshes does not wait for the GPU");
    }

    /// --timings: the GPU's time per pass, averaged over the second half of the run (the first
    /// frames compile shaders and fill caches).
    void measureTimings(u64 frameIndex) {
        if (!options_.timings || frameIndex < config().maxFrames / 2) return;
        ++timedFrames_;
        for (const auto& t : renderer()->gpuTimings()) {
            auto it = std::ranges::find(passTimes_, t.name, &std::pair<std::string, f64>::first);
            if (it == passTimes_.end()) passTimes_.emplace_back(t.name, t.ms);
            else it->second += t.ms;
        }
    }

    void reportTimings() {
        if (walkViews_.x > 0)
            log::info("Shadow views over the walk: {} of {} drawn, in {} more only what moves", walkViews_.y, walkViews_.x, walkViews_.z);
        if (timedFrames_ == 0) return;
        f64 total = 0.0;
        for (const auto& [name, ms] : passTimes_) total += ms / timedFrames_;
        const GpuSceneStats st = gpu_->stats();
        if (st.globalIllumination)
            log::info("Global illumination: {} of {} probes lit, {:.3f} M rays, {} lights, {} instances of {} meshes", st.giProbesLit,
                      st.giProbesUpdated, static_cast<f64>(st.giRays) / 1e6, st.giLights, st.rayInstances, st.rayGeometries);
        if (st.trianglesDrawn > 0) log::info("Triangles: camera {:.3f} M, shadow maps {:.3f} M; {} of {} clusters drawn", static_cast<f64>(st.trianglesDrawn) / 1e6,
                  static_cast<f64>(st.shadowTriangles) / 1e6, st.clustersDrawn, st.clustersTested);
        log::info("Geometry: {:.1f} of {:.1f} MiB used, {:.2f} M vertices, {:.2f} M indices", static_cast<f64>(st.geometryBytesUsed) / (1024.0 * 1024.0),
                  static_cast<f64>(st.geometryBytes) / (1024.0 * 1024.0), static_cast<f64>(st.verticesUsed) / 1e6, static_cast<f64>(st.indicesUsed) / 1e6);
        log::info("GPU time: {:.2f} ms over {} frames", total, timedFrames_);
        for (const auto& [name, ms] : passTimes_) log::info("  {:8.3f} ms  {}", ms / timedFrames_, name);
        // How often the shaders ran in the latest frame: fragments per pixel is the overdraw.
        const VkExtent2D size = renderer()->swapchain().extent();
        for (const auto& t : renderer()->gpuTimings())
            if (t.name.starts_with("scene: ") && t.vertices > 0)
                log::info("  {:8.3f} M vertices {:8.3f} M fragments ({:.2f} a pixel)  {}", static_cast<f64>(t.vertices) / 1e6,
                          static_cast<f64>(t.fragments) / 1e6,
                          static_cast<f64>(t.fragments) / (static_cast<f64>(size.width) * size.height), t.name);
    }

    /// Sound sources of the scene: one that loops, one that plays once.
    void testSceneSoundStart() {
        if (!audio()) return;
        testSoundLoop_ = audio()->create(sandbox::makeHum(), "test loop").value_or(SoundHandle{});
        SoundData click;
        click.samples.assign(480, 0.1f);
        testSoundShort_ = audio()->create(click, "test click").value_or(SoundHandle{});
        testSpeaker_ = scene_->createSoundSource("speaker", {.sound = testSoundLoop_, .volume = 0.2f}, Transform{.position = {3.f, 0.f, 0.f}});
        testShot_ = scene_->createSoundSource("shot", {.sound = testSoundShort_, .loop = false});
        scene_->update();
        const auto& speaker = scene_->registry().get<SoundSource>(testSpeaker_);
        check(audio()->playing(speaker.voice), "a sound source plays");
        const glm::vec3 ears = scene_->worldPosition(scene_->activeCamera());
        check(glm::distance(audio()->listener().position, ears) < 1e-4f, "the camera listens");
        scene_->setListener(testSpeaker_);
        scene_->update();
        check(audio()->listener().position == glm::vec3(3.f, 0.f, 0.f), "another entity listens");
        audio()->update(0.0);
        check(std::abs(audio()->audibility(speaker.voice) - 0.2f) < 1e-4f, "it hears itself in full");
        scene_->setListener(kNullEntity);

        // Spaces: a small one of higher priority inside a large one, turned by 90 degrees.
        const ReverbSettings none = scene_->settings.reverb;
        const Entity large = scene_->createReverbZone("large", {.reverb = ReverbSettings::cathedral(), .blendDistance = 2.f},
                                                      Transform{.position = {100.f, 0.f, 0.f}, .rotation = Transform::fromEuler({0.f, glm::half_pi<f32>(), 0.f}), .scale = {10.f, 10.f, 40.f}});
        const Entity small = scene_->createReverbZone("small", {.reverb = ReverbSettings::bathroom(), .shape = ReverbZoneShape::Ellipsoid, .blendDistance = 0.f, .priority = 1},
                                                      Transform{.position = {110.f, 0.f, 0.f}, .scale = glm::vec3(4.f)});
        scene_->update();
        check(scene_->reverbAt({85.f, 0.f, 0.f}) == ReverbSettings::cathedral(), "inside a reverb zone, along its turned axis");
        check(scene_->reverbAt({100.f, 0.f, 15.f}) == none, "outside it");
        check(std::abs(scene_->reverbAt({100.f, 6.f, 0.f}).level - glm::mix(none.level, ReverbSettings::cathedral().level, 0.5f)) < 1e-4f, "half way out");
        check(scene_->reverbAt({111.f, 0.f, 0.f}) == ReverbSettings::bathroom(), "a zone of higher priority inside it");
        check(scene_->reverbAt({111.8f, 1.8f, 0.f}) == ReverbSettings::cathedral(), "which is round");
        scene_->setListener(small);
        scene_->update();
        check(audio()->reverb() == ReverbSettings::bathroom(), "the listener hears the zone it is in");
        scene_->setListener(kNullEntity);
        scene_->destroyEntity(large);
        scene_->destroyEntity(small);
        scene_->update();
        check(audio()->reverb() == none, "and nothing of zones that are gone");
    }

    void testSceneSoundEnd() {
        if (!audio() || !scene_->valid(testSpeaker_)) return;
        check(!scene_->registry().get<SoundSource>(testShot_).playing, "a sound source that played once turns itself off");
        const VoiceHandle voice = scene_->registry().get<SoundSource>(testSpeaker_).voice;
        check(audio()->playing(voice), "a looping one goes on");
        scene_->patch<SoundSource>(testSpeaker_, [](SoundSource& s) { s.playing = false; });
        scene_->update();
        check(!audio()->playing(voice), "until it is turned off");
        scene_->patch<SoundSource>(testSpeaker_, [](SoundSource& s) { s.playing = true; });
        scene_->update();
        const VoiceHandle again = scene_->registry().get<SoundSource>(testSpeaker_).voice;
        check(audio()->playing(again) && again != voice, "and on again");
        scene_->destroyEntity(testSpeaker_);
        scene_->destroyEntity(testShot_);
        check(!audio()->playing(again), "a destroyed source falls silent");
        audio()->destroy(testSoundLoop_);
        audio()->destroy(testSoundShort_);
    }

    bool testSceneRagdolls() {
        const auto data = assets::loadGltf(std::filesystem::path(SANDBOX_ASSET_DIR) / "character.glb");
        const auto robot = data ? gpu_->uploadModel(*data) : Expected<ModelHandle>(Unexpected(data.error()));
        if (!check(robot.has_value(), "a model for ragdolls")) return false;
        const bool good = check(sandbox::testRagdolls(*scene_, *robot) == 0, "ragdolls in a scene");
        gpu_->destroyModel(*robot);
        scene_->setPhysics(physics_.get());
        return good;
    }

#if SANDBOX_HAS_LUA
    void testSceneLua() {
        const auto data = assets::loadGltf(std::filesystem::path(SANDBOX_ASSET_DIR) / "character.glb");
        const auto robot = data ? gpu_->uploadModel(*data) : Expected<ModelHandle>(Unexpected(data.error()));
        if (!check(robot.has_value(), "a model for scripts")) return;
        check(sandbox::testSceneScripts(*scene_, boxMesh(), *robot) == 0, "scripts in a scene");
        check(sandbox::testRailScripts(*scene_, boxMesh()) == 0, "scripts on rails");
        gpu_->destroyModel(*robot);
        scene_->setPhysics(physics_.get());
    }
#endif

    /// A model with its wheels somewhere below it, one of them turned and off its center.
    template <class Run>
    void testSceneVehicle(Physics& p, const glm::vec3& at, Run&& run) {
        const Entity car = scene_->createEntity("test car", kNullEntity, Transform{.position = at, .rotation = glm::angleAxis(glm::radians(-90.f), glm::vec3(0.f, 1.f, 0.f))});
        const Entity axle = scene_->createEntity("front axle", car, Transform{.position = {0.f, 0.3f, -0.8f}, .rotation = Transform::fromEuler({0.f, 0.5f, 0.f}), .scale = glm::vec3(0.5f)});
        VehicleDesc desc;
        std::vector<Entity> wheels;
        std::vector<glm::mat4> before;
        for (int k = 0; k < 4; ++k) {
            const bool front = k < 2;
            const glm::vec3 center(k % 2 ? 0.5f : -0.5f, 0.3f, front ? -0.8f : 0.8f);
            const Entity w = scene_->createEntity("test wheel", front ? axle : car);
            // The node is not where the wheel turns: its mesh is moved.
            const glm::mat4 world = scene_->worldMatrix(car) * glm::translate(glm::mat4(1.f), center + glm::vec3(0.f, -0.1f, 0.f));
            scene_->setWorldMatrix(w, world);
            const Entity tire = scene_->createEntity("test tire", w);
            scene_->setWorldMatrix(tire, scene_->worldMatrix(car) * glm::translate(glm::mat4(1.f), center) * glm::scale(glm::mat4(1.f), glm::vec3(0.2f, 0.6f, 0.6f)));
            scene_->setMesh(tire, boxMesh());
            WheelDesc d = scene_->measureWheel(car, w);
            check(glm::distance(d.position, center) < 1e-3f && std::abs(d.radius - 0.3f) < 1e-3f && std::abs(d.width - 0.2f) < 1e-3f, "a wheel measured from its mesh");
            d.steer = front ? 0.6f : 0.f;
            d.drive = 1.f;
            desc.wheels.push_back(d);
            wheels.push_back(w);
            before.push_back(scene_->transform(w).matrix());
        }
        desc.torque = 60.f;
        scene_->setVehicle(car, desc, wheels);
        check(scene_->vehicleInput(car) && !scene_->vehicleInput(axle), "a vehicle listens");
        scene_->setRigidBody(car, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({0.4f, 0.2f, 1.f}, {0.f, 0.5f, 0.f})}, .mass = 200.f, .massOffset = {0.f, -0.1f, 0.f}});
        run(1.f);
        const VehicleHandle v = scene_->vehicle(car);
        check(p.valid(v) && p.bodyOf(v) == scene_->body(car) && p.state(v).wheelsOnGround == 4, "an entity with wheels");
        const auto places = [&](usize k) { return glm::vec3(glm::inverse(scene_->worldMatrix(car)) * scene_->worldMatrix(wheels[k])[3]); };
        f32 off = 0.f;
        for (usize k = 0; k < 4; ++k) off = std::max(off, glm::distance(places(k), desc.wheels[k].position + glm::vec3(0.f, -0.1f, 0.f)));
        check(off < 0.02f, "at rest its wheels are where the model has them");
        scene_->vehicleInput(car)->throttle = 0.5f;
        scene_->vehicleInput(car)->steer = 1.f;
        run(1.2f);
        check(scene_->worldPosition(car).x > at.x + 1.f && scene_->worldPosition(car).z > at.z + 0.05f, "it drives, and turns right");
        bool follows = true;
        for (u32 k = 0; k < 4; ++k) {
            const BodyPose pose = p.wheel(v, k).pose;
            const glm::vec3 there = pose.position + pose.rotation * glm::vec3(0.f, -0.1f, 0.f);
            follows = follows && glm::distance(places(k), there) < 2e-3f;
            // The tire turns about its own center.
            const glm::vec3 middle = glm::vec3(glm::inverse(scene_->worldMatrix(car)) * scene_->worldMatrix(scene_->children(wheels[k])[0])[3]);
            follows = follows && glm::distance(middle, pose.position) < 2e-3f;
        }
        check(follows, "the wheels turn about their centers, below a turned and scaled node too");
        scene_->setRigidBody(car, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({0.4f, 0.2f, 1.f}, {0.f, 0.5f, 0.f})}, .mass = 300.f});
        run(0.2f);
        check(!p.valid(v) && p.valid(scene_->vehicle(car)), "a new body gets the wheels");
        scene_->removeVehicle(car);
        f32 moved = 0.f;
        for (usize k = 0; k < 4; ++k) {
            const glm::mat4 now = scene_->transform(wheels[k]).matrix();
            for (int c = 0; c < 4; ++c) moved = std::max(moved, glm::length(now[c] - before[k][c]));
        }
        check(moved < 1e-3f && p.stats().vehicles == 0 && !scene_->vehicleInput(car), "without a vehicle they are back in place");
        scene_->setVehicle(car, desc, wheels);
        run(0.1f);
        check(p.stats().vehicles == 1, "again");
        scene_->destroyEntity(wheels[3]);
        run(0.1f);
        scene_->destroyEntity(car);
        check(p.stats().vehicles == 0, "gone with its entity");
    }

    /// Entities with bodies: made, moved both ways, parented, scaled, destroyed. In a Physics of its own.
    void testScenePhysics() {
        auto made = Physics::create({.threads = 1});
        if (!check(made.has_value(), "physics")) return;
        const std::unique_ptr<Physics> own = std::move(*made);
        Physics& p = *own;
        const glm::vec3 o(500.f, 0.f, 500.f); // clear of everything
        constexpr f32 kStep = 1.f / 60.f;
        const auto run = [&](f32 seconds) {
            for (int k = 0; k < static_cast<int>(std::lround(seconds / kStep)); ++k) scene_->stepPhysics(kStep);
            scene_->applyPhysics();
            scene_->update();
        };
        const Entity floor = scene_->createEntity("floor", kNullEntity, Transform{.position = o - glm::vec3(0.f, 0.5f, 0.f), .scale = {20.f, 1.f, 20.f}});
        scene_->setRigidBody(floor, {.shapes = {PhysicsShape::box(glm::vec3(0.5f))}, .surface = StepSurface::Wood});
        const Entity crate = scene_->createEntity("crate", kNullEntity, Transform{.position = o + glm::vec3(0.f, 2.f, 0.f), .scale = glm::vec3(0.5f)});
        scene_->setMesh(crate, boxMesh());
        scene_->setRigidBody(crate, {.type = BodyType::Dynamic}); // a box around the mesh
        const Entity lamp = scene_->createEntity("lamp", crate, Transform{.position = {0.f, 1.f, 0.f}});
        check(!scene_->body(crate).valid(), "no body without a Physics");
        scene_->setPhysics(&p);
        run(2.f);
        const BodyHandle body = scene_->body(crate);
        check(p.valid(body) && scene_->entityOf(body) == crate, "an entity has a body, and the body its entity");
        log::info("Self-test: a crate of 0.5 m lies at {:.4f} m", scene_->worldPosition(crate).y);
        check(std::abs(scene_->worldPosition(crate).y - 0.25f) < 0.03f, "it falls to the floor, as large as its mesh");
        check(std::abs(scene_->worldPosition(lamp).y - 0.75f) < 0.03f, "its child goes along");
        scene_->setPosition(crate, o + glm::vec3(3.f, 5.f, 0.f));
        run(kStep);
        check(scene_->worldPosition(crate).y > 4.9f && scene_->worldPosition(crate).x > o.x + 2.9f, "put elsewhere, it falls from there");
        scene_->setScale(crate, glm::vec3(1.f));
        run(2.f);
        check(std::abs(scene_->worldPosition(crate).y - 0.5f) < 0.03f, "scaled, it is larger for others too");

        // Between two steps.
        scene_->setPosition(crate, o + glm::vec3(3.f, 5.f, 0.f));
        for (int k = 0; k < 30; ++k) scene_->stepPhysics(kStep);
        scene_->applyPhysics(0.5f);
        const f32 between = scene_->transform(crate).position.y;
        check(between > p.pose(body).position.y && between < p.pose(body, 0.f).position.y, "drawn between two steps");
        scene_->stepPhysics(kStep);
        check(p.velocity(body).y < -4.5f, "which does not disturb its fall");

        // A turned and scaled parent; a platform moved by the app carries what stands on it.
        const Entity frame = scene_->createEntity("frame", kNullEntity, Transform{.position = o + glm::vec3(-5.f, 0.f, 0.f), .rotation = Transform::fromEuler({0.f, 1.f, 0.f}), .scale = glm::vec3(2.f)});
        const Entity inside = scene_->createEntity("inside", frame, Transform{.position = {0.f, 2.f, 0.f}});
        scene_->setRigidBody(inside, {.type = BodyType::Dynamic, .shapes = {PhysicsShape::ball(0.25f)}});
        const Entity platform = scene_->createEntity("platform", kNullEntity, Transform{.position = o + glm::vec3(0.f, 0.5f, 5.f), .scale = {2.f, 0.2f, 2.f}});
        scene_->setRigidBody(platform, {.type = BodyType::Kinematic, .shapes = {PhysicsShape::box(glm::vec3(0.5f))}});
        const Entity walker = scene_->createEntity("walker", kNullEntity, Transform{.position = o + glm::vec3(0.f, 0.62f, 5.f)});
        scene_->setCharacter(walker, {});
        check(scene_->characterInput(walker) && !scene_->characterInput(crate), "a character listens");
        for (int k = 1; k <= 60; ++k) {
            scene_->setPosition(platform, o + glm::vec3(0.f, 0.5f + static_cast<f32>(k) * kStep, 5.f));
            scene_->stepPhysics(kStep);
        }
        scene_->applyPhysics();
        scene_->update();
        check(std::abs(scene_->worldPosition(walker).y - 1.6f) < 0.08f, "a platform moved by hand lifts a character");
        check(glm::distance(scene_->worldPosition(inside), o + glm::vec3(-5.f, 0.5f, 0.f)) < 0.05f, "inside a scaled parent it lies where it should");
        scene_->characterInput(walker)->velocity = {3.f, 0.f, 0.f};
        run(1.5f);
        check(scene_->worldPosition(walker).x > o.x + 3.f && scene_->worldPosition(walker).y < 0.1f, "and walks off it");
        check(scene_->entityOf(scene_->body(walker)) == walker, "a character's body has its entity");

        scene_->destroyEntity(crate);
        check(!p.valid(body) && scene_->entityOf(body) == kNullEntity, "a destroyed entity takes its body along");
        testSceneVehicle(p, o + glm::vec3(-6.f, 0.f, -6.f), run);
        scene_->removeRigidBody(floor);
        check(p.stats().bodies >= 1 && !scene_->body(floor).valid(), "a removed one, too");
        const BodyHandle last = scene_->body(inside);
        scene_->setPhysics(physics_.get());
        check(!p.valid(last), "and all of them when the Physics is taken away");
        for (const Entity e : {floor, frame, platform, walker}) scene_->destroyEntity(e);
    }

    /// A crate falls into a tank through WaterPhysics.
    void startFloatTest() {
        auto tank = ShallowWater::create(*renderer(), *gpu_, {.resolution = {24, 24}, .cellSize = 0.1f, .level = 0.6f, .name = "float tank"});
        auto world = Physics::create({.threads = 0});
        if (!check(tank.has_value() && world.has_value(), "a tank to float in")) return;
        testFloatTank_ = std::move(*tank);
        testFloatWorld_ = std::move(*world);
        testFloatWater_ = std::make_unique<WaterPhysics>(*testFloatWorld_);
        const auto crate = testFloatWorld_->createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(glm::vec3(0.2f))}, .position = {-40.f, 2.9f, 0.f}, .density = 500.f});
        testFloater_ = crate.value_or(BodyHandle{});
        testFloatSplashes_ = testFloatFrame_ = 0;
    }

    void stepFloatTest(FrameContext& f) {
        const glm::mat4 at = glm::translate(glm::mat4(1.f), glm::vec3(-40.f, 2.f, 0.f));
        for (int k = 0; k < 6; ++k) {
            testFloatWater_->couple(*testFloatTank_, at, 1.f / 60.f);
            if (testFloatFrame_ >= 4) testFloatWorld_->step(1.f / 60.f); // the water's first answer takes a few frames
        }
        ++testFloatFrame_;
        testFloatTank_->addPasses(f, 0.1f, {.speed = 0.f}, at);
        testFloatSplashes_ += static_cast<u32>(testFloatTank_->splashes().size());
    }

    void endFloatTest() {
        if (!testFloatTank_) return;
        const f32 y = testFloatWorld_->pose(testFloater_).position.y - 2.f, deep = testFloatWater_->depth(testFloater_);
        log::info("Self-test: a crate floats at {:.3f} m, {:.3f} m deep, {} splashes", y, deep, testFloatSplashes_);
        check(y > 0.3f && y < 0.85f && deep > 0.02f && deep < 0.55f, "a wooden crate floats");
        check(testFloatSplashes_ >= 1 && testFloatWater_->bodyCount() == 1, "and splashed as it fell in");
        testFloatWater_->release(*testFloatTank_);
        check(testFloatWater_->bodyCount() == 0, "taken out of the water");
        testFloatWater_.reset();
        testFloatWorld_.reset();
        testFloatTank_.reset();
    }

    /// The self-test's ball: radius 0.3 m, `y` above the bed of its tank.
    static WaterBody testBallAt(f32 y, f32 speed) {
        return {.transform = glm::translate(glm::mat4(1.f), glm::vec3(50.f, 2.f + y, 0.f)), .halfExtents = glm::vec3(0.3f), .velocity = {0.f, speed, 0.f}};
    }

    /// It lies half under water: what it displaces, how it is lifted and what it threw up.
    void testWaterBody() {
        if (!testTank_) return;
        const WaterBodyState b = testTank_->body(testBall_);
        const ShallowWaterStats& st = testTank_->stats();
        log::info("Self-test: ball {:.1f} l under water at {:.3f} m, {:.0f} N up; {:.4f} m³ in the tank; {} drops", b.submergedVolume * 1000.f,
                  b.surface - 2.f, b.force.y, st.volume, testDrops_);
        check(b.valid && b.inWater && std::abs(b.submergedFraction - 0.5f) < 0.2f, "a body half under water");
        check(std::abs(b.submergedVolume - 0.1131f * b.submergedFraction) < 1e-3f, "its volume under water");
        check(b.force.y > 0.6f * 9810.f * b.submergedVolume && b.centerOfBuoyancy.y < b.surface, "it is lifted");
        check(b.surface > 2.5f, "the water rises around it");
        check(std::abs(st.volume - 0.5 * 2.4 * 2.4) < 2e-3, "a body neither adds nor takes water");
        check(testSplashes_.size() == 1 && testSplashes_[0].kind == WaterSplash::Kind::Entry && testSplashes_[0].body == testBall_ &&
                  testSplashes_[0].volume > 0.f,
              "one splash as it falls in");
        check(testDrops_ > 100 && testDrops_ <= 2000, "it throws up drops");
        if (testSpray_) {
            testSpray_->clear();
            check(testSpray_->stats().drops == 0, "no drops left");
        }
        if (testWorldSounds_) {
            check(testWorldSounds_->stats().splashes == 1, "and one is heard");
            testWorldSounds_.reset();
        }
        testSplashes_.clear();
        testSpray_.reset();
        testTank_.reset();
    }

    /// The channel and the jet of frame 31: a current, probes and where the jet lands.
    void testFlowingWater() {
        if (testChannel_) {
            const ShallowWaterSample p = testChannel_->probe(testProbes_[0]);
            log::info("Self-test: channel {:.3f} m deep, {:.3f}, {:.3f} m/s", p.depth, p.velocity.x, p.velocity.y);
            check(p.valid && p.wet && p.velocity.x > 0.1f && std::abs(p.velocity.y) < 0.05f, "a source with a velocity makes a current");
            check(std::abs(p.surface - p.depth) < 1e-4f && p.depth > 0.1f && p.depth < 0.6f && p.bed == 0.f, "a probe reads the water");
            check(!testChannel_->probe(testProbes_[1]).valid, "no water outside the domain");
            f32 loud = 0.f, upstream = 0.f;
            for (const WaterNoise& n : testChannel_->noise()) {
                loud += n.amount;
                if (n.position.x < -0.8f) upstream += n.amount;
            }
            const u32 loopsNow = testWorldSounds_ ? testWorldSounds_->stats().loops : 0;
            log::info("Self-test: the channel's noise is {:.3f} m² m/s in {} places, {} loops play", loud, testChannel_->noise().size(), loopsNow);
            check(testChannel_->noise().size() <= 3 && loud > 1e-3f && loud < 10.f && upstream > 0.f, "a current makes noise");
            check(!testWorldSounds_ || loopsNow >= 2, "the channel and the jet are heard");
            check(testChannel_->stats().volume < 0.2 * 4.8 * 1.6 + testChannel_->stats().addedVolume - 0.01, "water leaves by the open edge");
        }
        if (testJet_) {
            // 2 m/s level, from 1.2 m to the water at about 0.2 m: t = sqrt(2 h / g).
            const WaterStreamLanding& l = testJet_->landing();
            const f32 t = std::sqrt(2.f * (1.2f - l.position.y) / 9.81f);
            check(l.landing && std::abs(l.position.x - 30.f - 2.f * t) < 0.01f && std::abs(l.position.z - 30.f) < 1e-3f,
                  "a jet lands where it should");
            check(l.position.y > 0.1f && l.position.y < 0.5f, "on the water");
            check(std::abs(l.velocity.y + 9.81f * t) < 0.05f, "as fast as it fell");
            check(std::abs(l.flow - testJet_->flowRate()) < 1e-6f && l.radius < 0.025f, "with its flow, thinner");
            testJet_->settings.running = false;
            check(testJet_->flowRate() == 0.f, "a jet turned off");
        }
    }

    /// glTF animations: character.glb played by hand, against poses known from its keys.
    void testAnimation() {
        const auto data = assets::loadGltf(std::filesystem::path(SANDBOX_ASSET_DIR) / "character.glb");
        if (!check(data.has_value() && data->warnings.empty(), "character loaded")) return;
        const auto model = gpu_->uploadModel(*data);
        if (!check(model.has_value(), "character uploaded")) return;
        const Entity root = scene_->instantiate(*model, Transform{.position = {0.f, 0.f, 70.f}});
        const auto* a = scene_->registry().try_get<Animator>(root);
        if (!check(a && a->clips.size() == 5 && a->states.empty(), "a model with animations gets an Animator, playing nothing")) return;
        auto node = [&](std::string_view name) {
            for (usize n = 0; n < data->nodes.size(); ++n)
                if (data->nodes[n].name == name) return a->nodes[n].entity;
            return kNullEntity;
        };
        const Entity thigh = node("thigh.L"), armL = node("arm.L"), armR = node("arm.R"), hips = node("hips"),
                     bulb = node("bulb"), head = node("head"), body = node("robot body");
        auto turned = [&](Entity e, const glm::vec3& axis, f32 degrees) {
            return std::abs(glm::dot(scene_->transform(e).rotation, glm::angleAxis(glm::radians(degrees), axis))) > 0.99999f;
        };
        const glm::vec3 x(1.f, 0.f, 0.f), z(0.f, 0.f, 1.f);
        const auto walk = a->find("walk"), idle = a->find("idle");
        check(walk && std::abs(walk->duration - 1.f) < 1e-5f && walk->channels.size() == 10, "walk loaded with its channels");

        // Linear keys, looping. The first clip starts at once.
        check(scene_->playAnimation(root, "walk"), "a clip plays");
        scene_->animate(0.25f);
        check(turned(thigh, x, -28.f), "linear rotation keys");
        scene_->animate(1.f);
        check(turned(thigh, x, -28.f), "a looping clip starts over");
        scene_->update();
        const auto pose = gpu_->skinPose(scene_->registry().get<MeshRenderer>(body).instance);
        check(pose.size() == 11 && pose[7] != glm::mat4(1.f), "animated joints pose the skin");

        // Cross-fade in step; a second layer over it, once.
        scene_->playAnimation(root, "run", {.fade = 0.4f, .matchPhase = true});
        check(std::abs(scene_->animation(root, "run")->phase() - 0.25f) < 1e-4f, "a clip starts in step");
        scene_->animate(0.2f);
        const AnimationState *from = scene_->animation(root, "walk"), *to = scene_->animation(root, "run");
        check(from && to && std::abs(from->weight - 0.5f) < 1e-4f && std::abs(to->weight - 0.5f) < 1e-4f, "clips cross-fade");
        scene_->animate(0.3f);
        check(!scene_->animation(root, "walk") && a->states.size() == 1, "a faded clip is gone");
        scene_->playAnimation(root, "wave", {.fade = 0.2f, .loop = false, .layer = 1, .stopAtEnd = true});
        scene_->animate(0.7f);
        check(turned(armR, z, -150.f) && !turned(armL, z, -150.f) && a->states.size() == 2, "a layer covers only what it animates");
        for (int k = 0; k < 13; ++k) scene_->animate(0.1f);
        check(!scene_->animation(root, "wave") && scene_->animation(root, "run"), "a clip that stops at its end fades out");

        // Morph weights, on every mesh of the node.
        scene_->playAnimation(root, "face", {.fade = 0.f, .time = 1.08f, .layer = 2});
        scene_->animate(0.f);
        usize blinking = 0;
        for (Entity e : {head, scene_->children(head).front(), scene_->find("head#1")}) {
            const auto* mw = scene_->valid(e) ? scene_->registry().try_get<MorphWeights>(e) : nullptr;
            if (mw && mw->weights.size() == 2 && std::abs(mw->weights[0] - 1.f) < 1e-3f && mw->weights[1] == 0.f) ++blinking;
        }
        check(blinking >= 2, "morph weight keys reach every mesh of the node");

        // Cubic spline and step keys, set by hand.
        scene_->playAnimation(root, "idle", {.fade = 0.f});
        AnimationState* still = scene_->animation(root, "idle");
        still->paused = true;
        still->time = 0.49f;
        scene_->animate(0.1f);
        check(scene_->transform(bulb).scale == glm::vec3(1.f), "step keys hold");
        scene_->animation(root, "idle")->time = 0.5f;
        scene_->animate(0.1f);
        check(std::abs(scene_->transform(bulb).scale.x - 1.6f) < 1e-5f, "step keys jump");
        check(std::abs(scene_->transform(hips).position.y - 0.855f) < 1e-5f, "cubic spline keys");

        // Stopped: back to rest once, then the application's own.
        check(scene_->stopAnimation(root, {}, 0.f), "all clips stop");
        scene_->animate(0.1f);
        check(scene_->transform(thigh).rotation == glm::quat(1.f, 0.f, 0.f, 0.f) && scene_->transform(bulb).scale == glm::vec3(1.f) &&
                  std::abs(scene_->transform(hips).position.y - 0.86f) < 1e-5f,
              "stopped, the rest pose returns");
        scene_->setRotation(thigh, glm::angleAxis(1.f, x));
        scene_->animate(0.1f);
        check(turned(thigh, x, glm::degrees(1.f)), "what no clip animates is left alone");
        check(!scene_->playAnimation(root, "fly") && !scene_->playAnimation(thigh, "walk") && !scene_->stopAnimation(root),
              "unknown clips and entities without an Animator refused");
        scene_->destroyEntity(root);
        gpu_->destroyModel(*model);
    }

    /// --characters N: robots from assets/character.glb on a floor of their own.
    void createCharacters() {
        const auto data = assets::loadGltf(std::filesystem::path(SANDBOX_ASSET_DIR) / "character.glb");
        const auto model = data ? gpu_->uploadModel(*data) : Expected<ModelHandle>(Unexpected(data.error()));
        if (!model) {
            log::error("--characters: {}", model.error().message);
            return;
        }
        const u32 n = options_.characters;
        const f32 side = 1.4f * static_cast<f32>(n);
        if (const MeshHandle box = boxMesh(); box.valid()) {
            auto floor = gpu_->createMaterial({.name = "stage", .baseColorFactor = {0.45f, 0.47f, 0.5f, 1.f}, .roughnessFactor = 0.8f});
            const Entity e = scene_->createEntity("stage", kNullEntity,
                                                  Transform{.position = kCharactersPosition - glm::vec3(0.f, 0.05f, 0.f),
                                                            .scale = {side + 1.f, 0.1f, side + 1.f}});
            if (floor) scene_->setMesh(e, box, *floor);
        }
        for (u32 k = 0; k < n * n; ++k) {
            const glm::vec3 at(1.4f * (static_cast<f32>(k % n) - 0.5f * static_cast<f32>(n - 1)), 0.f,
                               1.4f * (static_cast<f32>(k / n) - 0.5f * static_cast<f32>(n - 1)));
            const Entity e = scene_->instantiate(*model, Transform{.position = kCharactersPosition + at});
            characters_.push_back({e, -1});
            const f32 offset = 0.37f * static_cast<f32>(k);
            scene_->playAnimation(e, "face", {.time = std::fmod(offset, 3.f), .layer = 2});
        }
        log::info("Characters: {}, with {} animations", n * n, data->animations.size());
    }

    /// The clips of every animated model: click to play, drag to scrub.
    void animationGui() {
        for (auto [e, a] : scene_->registry().view<Animator>().each()) {
            if (!characters_.empty() && e != characters_.front().root) continue; // they cue themselves; show one
            ImGui::PushID(static_cast<int>(entt::to_integral(e)));
            if (ImGui::TreeNode("animations", "animations: %s", scene_->name(e).c_str())) {
                ImGui::Checkbox("paused", &a.paused);
                ImGui::SameLine();
                ImGui::SliderFloat("speed", &a.speed, 0.f, 3.f);
                for (const auto& clip : a.clips) {
                    ImGui::PushID(clip.get());
                    if (ImGui::SmallButton(clip->name.c_str())) scene_->playAnimation(e, clip, {.matchPhase = true});
                    if (AnimationState* s = scene_->animation(e, clip->name)) {
                        ImGui::SameLine();
                        ImGui::SliderFloat("##time", &s->time, 0.f, clip->duration, "%.2f s");
                        ImGui::SameLine();
                        ImGui::Text("%.0f %%", static_cast<f64>(s->weight) * 100.0);
                    }
                    ImGui::PopID();
                }
                if (ImGui::SmallButton("stop")) scene_->stopAnimation(e);
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }

    /// Every 3 s each character goes on to its next gait, and every third one waves.
    void cueCharacters() {
        static constexpr std::string_view kGaits[] = {"idle", "walk", "run", "walk"};
        for (usize k = 0; k < characters_.size(); ++k) {
            Character& c = characters_[k];
            const i32 step = static_cast<i32>(simulatedSeconds_ / 3.0 + 0.3 * static_cast<f64>(k));
            if (step == c.step || !scene_->valid(c.root)) continue;
            c.step = step;
            scene_->playAnimation(c.root, kGaits[(static_cast<usize>(step) + k) % 4], {.fade = 0.4f, .matchPhase = true});
            if ((static_cast<usize>(step) + k) % 3 == 0)
                scene_->playAnimation(c.root, "wave", {.fade = 0.25f, .loop = false, .layer = 1, .stopAtEnd = true, .restart = true});
        }
    }

    /// --faces N: heads (spheres) with as many blend shapes as a facial capture rig, each a
    /// bump or dent on a small part of the head.
    void createFaces() {
        constexpr u32 kAround = 128, kDown = 64, kTargets = 52;
        std::vector<Vertex> vertices;
        std::vector<u32> indices;
        for (u32 j = 0; j <= kDown; ++j) {
            for (u32 i = 0; i <= kAround; ++i) {
                const glm::vec2 uv(static_cast<f32>(i) / kAround, static_cast<f32>(j) / kDown);
                const f32 a = uv.x * 6.2831853f, b = uv.y * 3.1415927f;
                const glm::vec3 n(std::sin(b) * std::cos(a), std::cos(b), -std::sin(b) * std::sin(a));
                vertices.push_back({.position = 0.5f * n,
                                    .normal = n,
                                    .tangent = glm::vec4(-std::sin(a), 0.f, -std::cos(a), 1.f),
                                    .uv = uv});
            }
        }
        for (u32 j = 0; j < kDown; ++j) {
            for (u32 i = 0; i < kAround; ++i) {
                const u32 k = j * (kAround + 1) + i, below = k + kAround + 1;
                for (u32 v : {k, below, k + 1, k + 1, below, below + 1}) indices.push_back(v);
            }
        }
        std::vector<MorphTarget> targets(kTargets);
        for (u32 t = 0; t < kTargets; ++t) {
            // Spread evenly over the head, 0.35 to 0.65 rad wide, every third one a dent.
            const f32 y = 1.f - 2.f * (static_cast<f32>(t) + 0.5f) / kTargets, a = 2.3999632f * static_cast<f32>(t);
            const f32 h = std::sqrt(1.f - y * y);
            const glm::vec3 center(h * std::cos(a), y, h * std::sin(a));
            const f32 reach = 0.35f + 0.1f * static_cast<f32>(t % 4), height = t % 3 == 2 ? -0.06f : 0.08f;
            MorphTarget& target = targets[t];
            target.name = "shape " + std::to_string(t);
            target.positions.assign(vertices.size(), glm::vec3(0.f));
            target.normals.assign(vertices.size(), glm::vec3(0.f));
            for (usize v = 0; v < vertices.size(); ++v) {
                const glm::vec3 n = vertices[v].normal;
                const f32 cosine = glm::dot(n, center);
                const f32 x = std::acos(std::clamp(cosine, -1.f, 1.f)) / reach;
                if (x >= 1.f) continue;
                const f32 w = 1.f - x * x;
                target.positions[v] = n * (height * w * w);
                // The normal leans away from the center by the slope over the sphere's radius.
                const glm::vec3 away = n * cosine - center;
                const f32 len = glm::length(away);
                if (len > 1e-4f) target.normals[v] = away / len * (height * 4.f * x * w / (reach * 0.5f));
            }
            if (t % 2 == 1) {
                // Every other one names its vertices instead (MorphTarget::vertices).
                usize kept = 0;
                for (u32 v = 0; v < vertices.size(); ++v) {
                    if (target.positions[v] == glm::vec3(0.f)) continue;
                    target.vertices.push_back(v);
                    target.positions[kept] = target.positions[v];
                    target.normals[kept++] = target.normals[v];
                }
                target.positions.resize(kept);
                target.normals.resize(kept);
            }
        }
        auto mesh = gpu_->createMesh(vertices, indices, "face", {}, targets);
        auto material = gpu_->createMaterial({.name = "face", .baseColorFactor = {0.8f, 0.55f, 0.42f, 1.f}, .roughnessFactor = 0.45f});
        if (!mesh || !material) {
            log::error("--faces: {}", !mesh ? mesh.error().message : material.error().message);
            return;
        }
        const u32 n = options_.faces;
        for (u32 k = 0; k < n * n; ++k) {
            const glm::vec3 at(1.3f * (static_cast<f32>(k % n) - 0.5f * static_cast<f32>(n - 1)), 0.f,
                               1.3f * (static_cast<f32>(k / n) - 0.5f * static_cast<f32>(n - 1)));
            const Entity e = scene_->createEntity("face", kNullEntity, Transform{.position = kFacesPosition + at});
            scene_->setMesh(e, *mesh, *material);
            scene_->setMorphWeights(e, std::vector<f32>(kTargets, 0.f));
            faces_.push_back(e);
        }
        u64 moved = 0;
        for (const MorphTargetInfo& t : gpu_->meshMorphTargets(*mesh)) moved += t.vertices;
        log::info("Faces: {} heads of {} vertices, {} morph targets each moving {} of them on average; {:.2f} MiB of "
                  "morph targets",
                  n * n, vertices.size(), kTargets, moved / kTargets,
                  static_cast<f64>(gpu_->stats().morphBytes) / (1024.0 * 1024.0));
    }

    /// --vegetation: a meadow beyond the scene (-z), swaying with the global wind: a patch of
    /// grass (one mesh of tapered blades) on a dirt slab, and three trees whose trunk and
    /// canopy of leaf cards share their wind settings, so they bend together.
    void createMeadow() {
        if (scene_->valid(meadow_)) return;
        const MeshHandle box = boxMesh();
        if (!box.valid()) return;
        Aabb bounds = sceneBounds();
        if (bounds.empty()) bounds = Aabb{glm::vec3(-2.f, 0.f, -2.f), glm::vec3(2.f, 1.f, 2.f)};
        meadowPosition_ = glm::vec3(bounds.center().x, bounds.min.y, bounds.min.z - 7.f);
        meadow_ = scene_->createEntity("meadow", kNullEntity, Transform{.position = meadowPosition_});
        log::info("Meadow at ({:.1f}, {:.1f}, {:.1f})", meadowPosition_.x, meadowPosition_.y, meadowPosition_.z);
        std::mt19937 rng(29);
        std::uniform_real_distribution<f32> unit(0.f, 1.f);

        auto dirt = gpu_->createMaterial(Material{.name = "dirt", .baseColorFactor = {0.16f, 0.11f, 0.07f, 1.f},
                                                  .metallicFactor = 0.f, .roughnessFactor = 0.95f});
        const f32 fieldSize = static_cast<f32>(options_.field);
        const Entity slab = scene_->createEntity("meadow ground", meadow_,
                                                 Transform{.position = {0.f, -0.05f, -4.f * fieldSize + 4.f}, .scale = {10.f * fieldSize + 2.f, 0.1f, 8.f * fieldSize + 2.f}});
        scene_->setMesh(slab, box, dirt ? *dirt : MaterialHandle{});

        // Grass: tapered blades of three segments (7 vertices), leaning and turned at
        // random, over a 10 x 8 m patch. The mesh's origin is the ground, so each blade
        // bends by its own height, and each run of 7 vertices (Material::windGroup) sways
        // as a stem of its own.
        std::vector<Vertex> vertices;
        std::vector<u32> indices;
        constexpr u32 kBlades = 6000;
        for (u32 b = 0; b < kBlades; ++b) {
            const glm::vec3 root((unit(rng) - 0.5f) * 10.f, 0.f, (unit(rng) - 0.5f) * 8.f);
            const f32 height = 0.25f + 0.3f * unit(rng);
            const f32 width = 0.025f + 0.015f * unit(rng);
            const f32 yaw = unit(rng) * 6.2831853f;
            const glm::vec3 side(std::cos(yaw), 0.f, std::sin(yaw));
            const glm::vec3 facing(-side.z, 0.f, side.x);
            const glm::vec3 lean = facing * (0.15f * height * (unit(rng) - 0.3f));
            const glm::vec3 normal = glm::normalize(facing + glm::vec3(0.f, 0.6f, 0.f));
            const u32 base = static_cast<u32>(vertices.size());
            for (u32 k = 0; k < 4; ++k) {
                const f32 t = static_cast<f32>(k) / 3.f;
                const glm::vec3 center = root + glm::vec3(0.f, height * t, 0.f) + lean * (t * t);
                const f32 w = width * (1.f - t);
                const u32 count = k < 3 ? 2u : 1u;
                for (u32 e = 0; e < count; ++e) {
                    const f32 s = count == 1 ? 0.f : (e == 0 ? -0.5f : 0.5f);
                    vertices.push_back({.position = center + side * (w * s),
                                        .normal = normal,
                                        .tangent = glm::vec4(side, 1.f),
                                        .uv = {s + 0.5f, 1.f - t}});
                }
            }
            for (u32 k = 0; k < 2; ++k) {
                const u32 a = base + 2 * k;
                for (u32 i : {a, a + 1, a + 3, a, a + 3, a + 2}) indices.push_back(i);
            }
            for (u32 i : {base + 4, base + 5, base + 6}) indices.push_back(i);
        }
        auto grassMesh = gpu_->createMesh(vertices, indices, "grass");
        auto grass = gpu_->createMaterial(Material{.name = "grass",
                                                   .baseColorFactor = {0.16f, 0.36f, 0.06f, 1.f},
                                                   .metallicFactor = 0.f,
                                                   .roughnessFactor = 0.6f,
                                                   .doubleSided = true,
                                                   .diffuseTransmission = 0.35f,
                                                   .diffuseTransmissionColor = {0.7f, 1.f, 0.3f},
                                                   .windBend = 0.35f,
                                                   .windFlutter = 0.01f,
                                                   .windFrequency = 1.6f,
                                                   .windHeight = 0.5f,
                                                   .windGroup = 7}); // one stem per blade
        if (grassMesh && grass) {
            // --field N: N x N patches of it, going away from the scene.
            for (u32 k = 0; k < options_.field * options_.field; ++k) {
                const f32 x = static_cast<f32>(k % options_.field) - 0.5f * static_cast<f32>(options_.field - 1);
                const f32 z = -static_cast<f32>(k / options_.field);
                const Transform at{.position = {x * 10.f, 0.f, z * 8.f}};
                scene_->setMesh(scene_->createEntity("grass", meadow_, at), *grassMesh, *grass);
            }
        }

        // Trees: a tapered trunk and a canopy of small leaf cards around its crown.
        vertices.clear();
        indices.clear();
        constexpr u32 kSides = 10;
        for (u32 k = 0; k <= 4; ++k) {
            const f32 t = static_cast<f32>(k) / 4.f;
            const f32 radius = glm::mix(0.14f, 0.05f, t);
            for (u32 s = 0; s <= kSides; ++s) {
                const f32 a = static_cast<f32>(s) / kSides * 6.2831853f;
                const glm::vec3 n(std::cos(a), 0.f, std::sin(a));
                vertices.push_back({.position = n * radius + glm::vec3(0.f, 3.f * t, 0.f),
                                    .normal = n,
                                    .tangent = glm::vec4(-n.z, 0.f, n.x, 1.f),
                                    .uv = {static_cast<f32>(s) / kSides, t}});
            }
        }
        for (u32 k = 0; k < 4; ++k) {
            for (u32 s = 0; s < kSides; ++s) {
                const u32 a = k * (kSides + 1) + s, b = a + kSides + 1;
                for (u32 i : {a, b, a + 1, a + 1, b, b + 1}) indices.push_back(i);
            }
        }
        auto trunkMesh = gpu_->createMesh(vertices, indices, "trunk");
        vertices.clear();
        indices.clear();
        for (u32 l = 0; l < 500; ++l) {
            glm::vec3 d(unit(rng) * 2.f - 1.f, unit(rng) * 2.f - 1.f, unit(rng) * 2.f - 1.f);
            if (glm::dot(d, d) > 1.f || glm::dot(d, d) < 1e-3f) {
                --l;
                continue;
            }
            const glm::vec3 center = glm::vec3(0.f, 3.f, 0.f) + d * glm::vec3(1.3f, 1.f, 1.3f);
            const glm::vec3 n = glm::normalize(d + glm::vec3(0.f, 0.5f, 0.f));
            const glm::vec3 t = glm::normalize(glm::cross(n, std::abs(n.y) < 0.9f ? glm::vec3(0.f, 1.f, 0.f)
                                                                                  : glm::vec3(1.f, 0.f, 0.f)));
            const glm::vec3 bt = glm::cross(n, t);
            const u32 base = static_cast<u32>(vertices.size());
            for (int k = 0; k < 4; ++k) {
                const glm::vec2 st((k & 1) ? 0.12f : -0.12f, (k & 2) ? 0.16f : -0.16f);
                vertices.push_back({.position = center + t * st.x + bt * st.y,
                                    .normal = n,
                                    .tangent = glm::vec4(t, 1.f),
                                    .uv = st * 3.f + 0.5f});
            }
            for (u32 i : {0u, 1u, 3u, 0u, 3u, 2u}) indices.push_back(base + i);
        }
        auto canopyMesh = gpu_->createMesh(vertices, indices, "canopy");
        // Both parts bend with the same settings (the leaves also flutter).
        Material bark{.name = "bark", .baseColorFactor = {0.2f, 0.13f, 0.08f, 1.f}, .metallicFactor = 0.f,
                      .roughnessFactor = 0.9f, .windBend = 0.05f, .windFrequency = 0.35f, .windHeight = 4.f,
                      .windWhole = true};
        Material leaves = bark;
        leaves.name = "tree leaves";
        leaves.baseColorFactor = {0.1f, 0.3f, 0.05f, 1.f};
        leaves.roughnessFactor = 0.55f;
        leaves.doubleSided = true;
        leaves.diffuseTransmission = 0.4f;
        leaves.diffuseTransmissionColor = {0.75f, 1.f, 0.3f};
        leaves.windFlutter = 0.03f;
        auto barkMat = gpu_->createMaterial(bark);
        auto leafMat = gpu_->createMaterial(leaves);
        if (trunkMesh && canopyMesh && barkMat && leafMat) {
            const glm::vec3 spots[3] = {{-3.5f, 0.f, -2.5f}, {0.5f, 0.f, -3.f}, {4.f, 0.f, -1.5f}};
            for (int i = 0; i < 3; ++i) {
                const Entity tree = scene_->createEntity(
                    "tree " + std::to_string(i), meadow_,
                    Transform{.position = spots[i],
                              .rotation = glm::angleAxis(1.7f * static_cast<f32>(i), glm::vec3(0.f, 1.f, 0.f)),
                              .scale = glm::vec3(0.9f + 0.15f * static_cast<f32>(i))});
                scene_->setMesh(scene_->createEntity("trunk", tree), *trunkMesh, *barkMat);
                scene_->setMesh(scene_->createEntity("canopy", tree), *canopyMesh, *leafMat);
            }
        }
    }

    Entity addFogVolume(bool overScene) {
        glm::vec3 pos = fly_.position + fly_.forward() * 4.f;
        glm::vec3 size(3.f, 1.5f, 3.f);
        if (overScene) {
            Aabb box = sceneBounds();
            if (box.empty()) box = Aabb{glm::vec3(-2.f, 0.f, -2.f), glm::vec3(2.f, 1.f, 2.f)};
            pos = glm::vec3(box.center().x, box.min.y + 0.6f, box.center().z);
            size = glm::vec3(box.extent().x * 0.6f, 1.2f, box.extent().z * 0.6f);
        }
        // Emission in cd/m² per meter, scaled with the preset so it glows at any time of day.
        const f32 glow = kPresetValues[preset_].ambientIntensity * 0.02f;
        const Entity e = scene_->createFogVolume(
            "fog volume", FogVolume{.density = 0.6f, .albedo = {0.9f, 0.95f, 1.f}, .emission = glm::vec3(0.4f, 0.6f, 1.f) * glow},
            Transform{.position = pos, .scale = glm::max(size, glm::vec3(0.5f))});
        selected_ = e;
        return e;
    }

    void addRandomLights(u32 count) {
        Aabb box = sceneBounds();
        if (box.empty()) box = Aabb{glm::vec3(-10.f, 0.f, -10.f), glm::vec3(10.f, 2.f, 10.f)};
        if (!scene_->valid(randomLights_)) randomLights_ = scene_->createEntity("random lights");
        std::uniform_real_distribution<f32> unit(0.f, 1.f);
        const f32 height = std::min(box.extent().y, 3.f);
        for (u32 i = 0; i < count; ++i) {
            const glm::vec3 p(glm::mix(box.min.x, box.max.x, unit(rng_)), box.min.y + 0.3f + height * unit(rng_),
                              glm::mix(box.min.z, box.max.z, unit(rng_)));
            glm::vec3 color;
            ImGui::ColorConvertHSVtoRGB(unit(rng_), 0.75f, 1.f, color.r, color.g, color.b);
            scene_->createLight("random " + std::to_string(i),
                                Light{.type = LightType::Point,
                                      .color = color,
                                      .intensity = 2.f + 8.f * unit(rng_), // candela: small lamps
                                      .range = 2.5f + 2.5f * unit(rng_),
                                      .sourceRadius = options_.lightSourceRadius * 0.5f},
                                Transform{.position = p}, randomLights_);
        }
        log::info("Added {} random point lights", count);
    }

    // -- Exposure and presets -------------------------------------------------------------

    /// Aperture priority: change the f-stop and compensate with the shutter speed, so the
    /// exposure (EV100) stays the same.
    static void setApertureKeepExposure(Camera& c, f32 aperture) {
        const f32 ev = c.ev100();
        c.aperture = aperture;
        c.shutterSpeed = aperture * aperture / std::exp2(ev) * 100.f / std::max(c.iso, 1.f);
    }

    /// Post settings from the command line (also restored at the end of the self-test).
    [[nodiscard]] DisplaySettings optionDisplaySettings() const {
        DisplaySettings d;
        if (options_.paperWhite) d.paperWhiteNits = *options_.paperWhite;
        if (options_.peak) d.peakNits = *options_.peak;
        return d;
    }

    void applyOptionSettings(PostSettings& post) const {
        post.tonemapper = options_.tonemapper;
        post.antiAliasing = options_.antiAliasing;
        post.exposure.mode = options_.autoExposure ? ExposureMode::Auto : ExposureMode::Manual;
        post.depthOfField.enabled = options_.depthOfField;
        post.depthOfField.focus = options_.autoFocus ? FocusMode::Auto : FocusMode::Manual;
        post.motionBlur.enabled = options_.motionBlur;
        post.bloom.enabled = options_.bloom;
        post.lensFlare.enabled = options_.lensFlare;
        if (!options_.lensDirt) post.lensFlare.dirtIntensity = 0.f;
        if (options_.flareIntensity) post.lensFlare.ghostIntensity = *options_.flareIntensity;
        post.spikes.enabled = options_.spikes;
        post.quantization.mode = options_.quantize;
        if (options_.levels) post.quantization.levels = *options_.levels;
        post.quantization.palette = palette_;
        post.quantization.dither = options_.dither;
        post.quantization.bayerSize = options_.bayerSize;
        post.oklab = options_.oklab;
        if (options_.spikePoints) post.spikes.points = *options_.spikePoints;
    }

    /// Lens and exposure settings (glTF cameras have none).
    static void copyExposure(const Camera& src, Camera& dst) {
        dst.focusDistance = src.focusDistance;
        dst.aperture = src.aperture;
        dst.shutterSpeed = src.shutterSpeed;
        dst.iso = src.iso;
    }

    /// Sun, sky, ambient and the active camera's exposure for a time of day.
    void applyPreset(u32 index, bool aim = true) {
        const LightingPreset& p = kPresetValues[index];
        preset_ = index;
        sunElevation_ = p.sunElevation;
        if (scene_->valid(sun_) && scene_->registry().all_of<Light>(sun_)) {
            Light sun = scene_->registry().get<Light>(sun_);
            sun.color = p.sunColor;
            sun.intensity = p.sunLux;
            scene_->setLight(sun_, sun);
        }
        SceneEnvironment& env = scene_->settings.environment;
        env.skyIntensity = p.skyIntensity;
        env.ambientIntensity = p.ambientIntensity;
        env.emissiveLuminance = p.emissiveLuminance;
        scene_->settings.fog.density = p.fogDensity;
        const Entity cam = scene_->activeCamera();
        if (scene_->valid(cam)) {
            scene_->patch<Camera>(cam, [&](Camera& c) {
                c.aperture = p.aperture;
                c.shutterSpeed = p.shutter;
                c.iso = p.iso;
            });
        }
        if (aim) aimSun();
    }

    // -- Self test --------------------------------------------------------------------

    bool check(bool ok, std::string_view what) {
        if (ok) return true;
        log::error("Self-test failed: {}", what);
        requestQuit(4);
        return false;
    }

    /// --self-test: exercise the runtime paths a static scene never hits. Run it with
    /// --strict and a --frames count of at least 40.
    /// Self-test frames 33 to 41: ray-traced probes on (where the GPU can), with fewer and
    /// closer grids, over skinned and morphed instances being posed, then off again.
    void selfTestShadowCulling() {
        if (!options_.shadows) return;
        ShadowSettings& sh = scene_->settings.shadows;
        const GpuSceneStats st = gpu_->stats();
        if (selfTestFrame_ == 34) sh.reuse = false; // count the draws of every map
        if (selfTestFrame_ == 38) {
            check(st.shadowViews > 0 && st.shadowViewsDrawn == st.shadowViews, "without reuse every shadow view is drawn");
            check(gpu_->stats().shadowDraws > 0, "shadow maps have casters");
            testMinCasterTexels_ = sh.minCasterTexels;
            testShadowDraws_ = gpu_->stats().shadowDraws;
            sh.minCasterTexels = 1e7f; // every caster is too small
        } else if (selfTestFrame_ == 41) {
            // What surrounds a spot or point light always stays.
            log::info("Shadow culling self-test: {} -> {} draws", testShadowDraws_, gpu_->stats().shadowDraws);
            check(gpu_->stats().shadowDraws < testShadowDraws_ / 2, "casters under the texel limit are skipped");
            sh.minCasterTexels = testMinCasterTexels_;
            sh.reuse = options_.shadowReuse;
        }
    }

    void selfTestGlobalIllumination() {
        GlobalIlluminationSettings& gis = scene_->settings.globalIllumination;
        const bool expected = gpu_->globalIlluminationSupported() && options_.environmentLighting;
        const GpuSceneStats st = gpu_->stats();
        switch (selfTestFrame_) {
        case 33:
            testGi_ = gis;
            gis = GlobalIlluminationSettings{};
            gis.enabled = true;
            gis.cascades = 3;
            gis.raysPerProbe = 32;
            break;
        case 35:
            check(st.globalIllumination == expected, "global illumination: runs where the GPU has ray queries");
            if (expected) {
                check(st.rayInstances > 0 && st.rayGeometries > 0 && st.rayPending == 0, "global illumination: acceleration structures built");
                check(st.giRaysPerProbe == 64 && st.giProbesUpdated > 0, "global illumination: two grids of probes updated");
                // Two frames old: of the first frame that ran or none yet.
                check(st.giProbesLit <= st.giProbesUpdated && st.giRays <= u64(st.giProbesUpdated) * st.giRaysPerProbe,
                      "global illumination: counts of rays and probes");
            }
            gis.showProbes = true;
            gis.vegetation = true;
            break;
        case 37:
            // Everything starts over with another spacing; one grid per frame.
            gis.spacing = 0.5f;
            gis.cascadesPerFrame = 1;
            gis.cascades = 6;
            gis.halfResolution = false;
            break;
        case 39:
            if (expected) {
                check(st.globalIllumination, "global illumination: runs after a change of its grids");
                check(st.giProbesLit > 0 && st.giRays > 0, "global illumination: probes were lit");
            }
            log::info("Global illumination self-test: {} instances of {} meshes, {:.1f} MB, {} probes x {} rays", st.rayInstances,
                      st.rayGeometries, static_cast<f64>(st.rayBytes) / 1048576.0, st.giProbesUpdated, st.giRaysPerProbe);
            gis = testGi_;
            break;
        case 41:
            if (renderer()->device().info().limits.timestampComputeAndGraphics) {
                const auto& passes = renderer()->gpuTimings();
                check(std::ranges::find(passes, "scene: draw", &RenderGraph::PassTiming::name) != passes.end() &&
                          renderer()->stats().gpuMs > 0.0,
                      "GPU timings: the passes are timed");
            }
            if (!gis.enabled) check(!st.globalIllumination && st.rayBytes == 0, "global illumination: off again, memory freed");
            testSceneSoundEnd();
            break;
        default: break;
        }
    }

    void runSelfTestStep() {
        ++selfTestFrame_;
        PostSettings& post = post_->settings;
        selfTestGlobalIllumination();
        selfTestShadowCulling();
        switch (selfTestFrame_) {
        case 3:
            post.antiAliasing = AntiAliasing::Fxaa;
            post.tonemapper = Tonemapper::Aces;
            scene_->settings.fog.enabled = true;
            break;
        case 4: {
            // Shallow depth of field with auto focus, long shutter, few bloom levels.
            const Entity cam = scene_->activeCamera();
            scene_->patch<Camera>(cam, [](Camera& c) {
                setApertureKeepExposure(c, 1.4f);
                c.setFocalLength(0.085f);
            });
            post.depthOfField.focus = FocusMode::Auto;
            post.motionBlur.shutterScale = 4.f;
            post.bloom.levels = 3;
            break;
        }
        case 5:
            if (!options_.models.empty()) startLoad(options_.models.front());
            post.antiAliasing = AntiAliasing::None;
            post.tonemapper = Tonemapper::Reinhard;
            break;
        case 6:
            // Caustics ran on frame 5: the test scene has glass and water near the camera.
            if (options_.caustics) check(gpu_->stats().causticExtent > 0.f, "caustic region fitted");
            check(gpu_->stats().environmentLighting == options_.environmentLighting, "image-based ambient light");
            testEnvironmentUpdates_ = gpu_->stats().environmentUpdates;
            break;
        case 7:
            debugView_ = SceneDebugView::FogTransmittance;
            break;
        case 8:
            debugView_ = SceneDebugView::Lit;
            post.antiAliasing = AntiAliasing::Taa;
            post.tonemapper = Tonemapper::KhronosNeutral;
            post.exposure.mode = ExposureMode::Auto;
            break;
        case 9:
            // Screen-space reflections (frame 8: lit, TAA): traced at half resolution.
            if (options_.reflections) {
                const GpuSceneStats st = gpu_->stats();
                const VkExtent2D e = renderer()->swapchain().extent();
                check(st.reflectionsLastFrame, "reflections traced");
                check(st.reflectionSize == glm::uvec2((e.width + 1) / 2, (e.height + 1) / 2),
                      "reflections traced at half resolution");
                check(st.reflectionLevels >= 2, "depth pyramid built");
                testReflectionSize_ = st.reflectionSize;
                testReflectionLevels_ = st.reflectionLevels;
            }
            testReflections_ = scene_->settings.reflections;
            scene_->settings.reflections.halfResolution = false;
            scene_->settings.reflections.temporal = false;
            break;
        case 10:
            post.tonemapper = Tonemapper::None;
            debugView_ = SceneDebugView::Normals; // passthrough: no TAA, no exposure
            break;
        case 11:
            debugView_ = SceneDebugView::Lit;
            post.tonemapper = Tonemapper::AgX;
            applyPreset(2); // night
            break;
        case 12:
            // Frame 11 (lit again): reflections at full resolution without the history.
            if (options_.reflections) {
                const GpuSceneStats st = gpu_->stats();
                const VkExtent2D e = renderer()->swapchain().extent();
                check(st.reflectionsLastFrame && st.reflectionSize == glm::uvec2(e.width, e.height),
                      "reflections traced at full resolution");
            }
            testReflections_.rayTraced = false;
            scene_->settings.reflections.rayTraced = true; // for frames 12 to 14
            scene_->settings.reflections.temporal = true;
            break;
        case 14:
            check(gpu_->stats().rayTracedReflections == (options_.reflections && gpu_->rayTracingSupported()), "ray-traced reflections");
            debugView_ = SceneDebugView::Reflections;
            break;
        case 13: {
            // The night preset changed only the sky's intensity: a shading-time scale.
            check(gpu_->stats().environmentUpdates == testEnvironmentUpdates_, "sky intensity needs no refilter");
            const PostStats& st = post_->stats();
            check(st.valid && std::isfinite(st.ev100) && st.exposure > 0.f, "auto exposure read back");
            check(std::isfinite(st.focusDistance) && st.focusDistance > 0.f, "auto focus read back");
            post.depthOfField.enabled = false;
            post.motionBlur.enabled = false;
            post.bloom.enabled = false;
            applyPreset(0);
            post_->resetHistory();
            break;
        }
        case 15:
            check(gpu_->stats().reflectionsLastFrame == options_.reflections, "reflections in their debug view");
            debugView_ = SceneDebugView::Lit;
            scene_->settings.reflections.enabled = false;
            if (models_.size() > 1) removeModel(0);
            break;
        case 16:
            // Display output: ask for HDR10 (SDR fallback without an HDR display) and
            // encode HDR10 regardless through the preview, with FXAA on the PQ signal.
            renderer()->setDisplayMode(DisplayMode::Hdr10);
            hdrPreview_ = DisplayMode::Hdr10;
            // Sun shafts: level the editor camera and put a low sun in front of it.
            testSunAngles_ = {sunAzimuth_, sunElevation_};
            testCameraMatrix_ = fly_.worldMatrix();
            testActiveCamera_ = scene_->activeCamera();
            {
                const glm::vec3 eye(testCameraMatrix_[3]);
                glm::vec3 forward = -glm::vec3(testCameraMatrix_[2]);
                forward.y = 0.f;
                forward = glm::length(forward) > 1e-3f ? glm::normalize(forward) : glm::vec3(0.f, 0.f, -1.f);
                const glm::vec3 target = eye + forward + glm::vec3(0.f, 0.1f, 0.f);
                fly_.setFromTransform(glm::inverse(glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f))));
                scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
                scene_->setActiveCamera(editorCamera_);
                sunAzimuth_ = glm::degrees(std::atan2(forward.x, forward.z));
                sunElevation_ = 8.f;
                aimSun();
            }
            // A point light with a visible bulb in front of the camera (diffraction spikes).
            {
                const Entity selected = selected_;
                testLight_ = addLightAtView(LightType::Point);
                scene_->patch<Light>(testLight_, [](Light& l) { l.sourceRadius = 0.02f; });
                selected_ = selected;
            }
            post.antiAliasing = AntiAliasing::Fxaa;
            // Color quantization: 3-3-2 levels with blue-noise dithering, after FXAA and
            // through the HDR10 encoding.
            post.quantization.mode = QuantizeMode::Levels;
            post.quantization.levels = {8, 8, 4};
            post.quantization.dither = DitherPattern::VoidAndCluster;
            post.quantization.animateDither = true;
            // Oklab grading before it: more contrast and chroma, warmer, hues turned.
            post.oklab = OklabGradingSettings{.enabled = true,
                                              .contrast = 1.2f,
                                              .chroma = 1.3f,
                                              .hueShift = 20.f,
                                              .tint = {0.01f, 0.02f}};
            break;
        case 17: {
            check(!gpu_->stats().reflectionsLastFrame, "reflections skipped when off");
            scene_->settings.reflections = testReflections_;
            log::info("Reflections self-test: traced at {} x {}, {} depth pyramid levels",
                      testReflectionSize_.x, testReflectionSize_.y, testReflectionLevels_);
            Renderer& r = *renderer();
            check(r.displayMode() == (r.displayModeSupported(DisplayMode::Hdr10) ? DisplayMode::Hdr10 : DisplayMode::Sdr),
                  "HDR10 swapchain or SDR fallback");
            check(gpu_->stats().sunShafts == options_.sunShafts, "sun shafts drawn toward a low sun");
            scene_->settings.sunShafts.samples = 6;
            scene_->settings.sunShafts.length = 0.4f;
            // Lens flare toward the low sun: strong ghosts, no halo or color fringes.
            post.lensFlare.ghostIntensity = 1e-3f;
            post.lensFlare.haloIntensity = 0.f;
            post.lensFlare.chromaticAberration = 0.f;
            check(gpu_->stats().lightSources >= 1, "light source drawn");
            // Palettes: every text format, and errors.
            {
                auto hex = assets::parsePalette("#ff0000\n00FF00\n\n", assets::PaletteFormat::Hex);
                check(hex && hex->size() == 2 && (*hex)[0] == glm::vec3(1.f, 0.f, 0.f), "hex palette parsed");
                auto gpl = assets::parsePalette("GIMP Palette\nName: test\nColumns: 4\n# comment\n255 0 0 red\n0 0 255\n",
                                                assets::PaletteFormat::Gpl);
                check(gpl && gpl->size() == 2 && (*gpl)[1] == glm::vec3(0.f, 0.f, 1.f), "GIMP palette parsed");
                auto pdn = assets::parsePalette("; Paint.NET\nFF00FF00\n", assets::PaletteFormat::PaintNet);
                check(pdn && pdn->size() == 1 && (*pdn)[0] == glm::vec3(0.f, 1.f, 0.f), "Paint.NET palette parsed");
                check(!assets::parsePalette("12345\n", assets::PaletteFormat::Hex), "bad hex palette refused");
                check(!assets::parsePalette("255 0 0\n", assets::PaletteFormat::Gpl), "GIMP palette without header refused");
            }
            // Quantize to the test palette, nearest in sRGB, with a 4x4 Bayer matrix.
            post.quantization.mode = QuantizeMode::Palette;
            post.quantization.palette = palette_.empty() ? std::vector<glm::vec3>{{0.f, 0.f, 0.f}, {1.f, 1.f, 1.f}} : palette_;
            post.quantization.metric = PaletteMetric::Srgb;
            post.quantization.dither = DitherPattern::Bayer;
            post.quantization.bayerSize = 4;
            // Greyscale with split toning and clipping instead of gamut mapping.
            post.oklab.chroma = 0.f;
            post.oklab.vibrance = 0.5f;
            post.oklab.shadowTint = {-0.02f, -0.04f};
            post.oklab.highlightTint = {0.02f, 0.04f};
            post.oklab.gamutMapping = false;
            // Four rotated spikes of a fixed share, without the aperture.
            post.spikes.points = 4;
            post.spikes.rotation = 0.3f;
            post.spikes.scaleWithAperture = false;
            r.setDisplayMode(DisplayMode::ScRgb);
            r.setDisplaySettings({.paperWhiteNits = 300.f, .peakNits = 600.f});
            hdrPreview_ = DisplayMode::ScRgb;
            hdrPreviewStops_ = -1.f;
            post.tonemapper = Tonemapper::KhronosNeutral;
            break;
        }
        case 18: {
            Renderer& r = *renderer();
            check(r.displayMode() == (r.displayModeSupported(DisplayMode::ScRgb) ? DisplayMode::ScRgb : DisplayMode::Sdr),
                  "scRGB swapchain or SDR fallback");
            post.tonemapper = Tonemapper::Reinhard;
            r.setDisplaySettings({.paperWhiteNits = 100.f, .peakNits = 50.f}); // peak below white: clamped
            // Two colors in Oklab, no dithering (banding kept).
            post.quantization.palette = {{0.1f, 0.1f, 0.2f}, {0.9f, 0.85f, 0.7f}};
            post.quantization.metric = PaletteMetric::Oklab;
            post.quantization.dither = DitherPattern::None;
            // Brighter and oversaturated past the display's peak (below paper white here):
            // gamut mapping lowers chroma to fit.
            post.oklab.lightness = 1.3f;
            post.oklab.chroma = 2.f;
            post.oklab.gamutMapping = true;
            // Eight long spikes without color, a spot light seen from behind (dark bulb).
            post.spikes.points = 8;
            post.spikes.length = 0.3f;
            post.spikes.chromaticSpread = 0.f;
            scene_->patch<Light>(testLight_, [](Light& l) {
                l.type = LightType::Spot;
                l.castShadows = false;
            });
            // Lens dirt lit by bloom alone, from a user mask (a small checkerboard).
            post.lensFlare.ghostIntensity = 0.f;
            post.lensFlare.dirtIntensity = 2.f;
            post.lensFlare.dirtThreshold = 0.5f;
            if (auto img = r.device().createImage(
                    {.format = VK_FORMAT_R8_UNORM, .width = 8, .height = 8, .debugName = "test lens dirt"})) {
                std::array<u8, 64> pixels{};
                for (u32 i = 0; i < 64; ++i) pixels[i] = ((i % 8 + i / 8) & 1) ? 255 : 32;
                if (r.device().uploadImage(*img, pixels.data(), pixels.size())) {
                    testDirt_ = *img;
                    post.lensFlare.dirtTexture = testDirt_.sampledIndex;
                } else {
                    r.device().destroyImage(*img);
                }
            }
            check(r.displaySettings().peakNits >= r.displaySettings().paperWhiteNits, "peak clamped to paper white");
            break;
        }
        case 19:
            fly_.setFromTransform(testCameraMatrix_);
            scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
            if (scene_->valid(testActiveCamera_)) scene_->setActiveCamera(testActiveCamera_);
            sunAzimuth_ = testSunAngles_.x;
            sunElevation_ = testSunAngles_.y;
            aimSun();
            scene_->settings.sunShafts = SunShaftSettings{};
            scene_->settings.sunShafts.enabled = options_.sunShafts;
            if (options_.shaftIntensity) scene_->settings.sunShafts.intensity = *options_.shaftIntensity;
            renderer()->setDisplayMode(options_.display);
            renderer()->setDisplaySettings(optionDisplaySettings());
            hdrPreview_ = options_.hdrPreview;
            hdrPreviewStops_ = options_.hdrPreviewStops;
            post.antiAliasing = options_.antiAliasing;
            post.tonemapper = options_.tonemapper;
            post.lensFlare = LensFlareSettings{};
            post.spikes = DiffractionSpikeSettings{};
            post.quantization = ColorQuantizationSettings{};
            post.oklab = OklabGradingSettings{};
            applyOptionSettings(post);
            if (scene_->valid(testLight_)) scene_->destroyEntity(testLight_);
            renderer()->device().destroyImage(testDirt_);
            break;
        case 20:
            if (!models_.empty()) placeGrid(models_.front(), 2);
            if (auto mats = gpu_->materials(); !mats.empty()) {
                Material m = *gpu_->material(mats.back());
                m.baseColorFactor = glm::vec4(1.f, 0.2f, 0.2f, 1.f);
                gpu_->updateMaterial(mats.back(), m);
                // Make a material transmissive (moves its draws to the transmission
                // buckets) and another blended with transmission (OIT + background).
                Material t = *gpu_->material(mats.front());
                t.transmissionFactor = 1.f;
                t.ior = 1.33f;
                t.thicknessFactor = 0.2f;
                t.attenuationColor = glm::vec3(0.6f, 0.9f, 1.f);
                t.attenuationDistance = 0.5f;
                t.dispersion = 1.f;
                gpu_->updateMaterial(mats.front(), t);
                if (mats.size() > 2) {
                    Material b = *gpu_->material(mats[1]);
                    b.alphaMode = AlphaMode::Blend;
                    b.baseColorFactor.a = 0.5f;
                    b.transmissionFactor = 0.5f;
                    gpu_->updateMaterial(mats[1], b);
                }
            }
            break;
        case 21: {
            // Custom shaders: a module that is not there is refused and changes nothing;
            // then the app's surface shader and hook passes (frames 21 to 31).
            const std::string before = gpu_->surfaceShader();
            check(!gpu_->setSurfaceShader("sandbox/no_such_shader").has_value() && gpu_->surfaceShader() == before,
                  "missing surface shader refused");
            check(!renderer()->pipelines().findModule("sandbox/surface").empty(), "app shader module found");
            check(!renderer()->pipelines().addSearchPath("no/such/folder"), "missing search path refused");
            testCustomShaders_ = customShaders_;
            hookRuns_ = {};
            check(setCustomShaders(true) && gpu_->surfaceShader() == "sandbox/surface", "surface shader set");
            break;
        }
        case 22: {
            testPoint_ = addLightAtView(LightType::Point);
            testSpot_ = addLightAtView(LightType::Spot);
            if (!spinners_.empty()) check(scene_->setParent(testSpot_, spinners_.front().entity), "reparent spot");
            testCamera_ = scene_->createCamera("test camera", Camera{.fovY = glm::radians(45.f)},
                                               Transform{.position = {4.f, 3.f, 6.f}});
            scene_->lookAt(testCamera_, glm::vec3(0.f));
            scene_->setActiveCamera(testCamera_);
            const Entity a = scene_->createEntity("group a");
            const Entity b = scene_->createEntity("group b", a);
            check(!scene_->setParent(a, b), "cycle refused");
            scene_->destroyEntity(a);
            check(!scene_->valid(b), "children destroyed with their parent");
            addRandomLights(64);
            // Reflection probes (frames 22 to 28): a box around the scene and a ball near
            // the camera's target, two captures per frame.
            testProbeSettings_ = scene_->settings.probes;
            scene_->settings.probes.capturesPerFrame = 2;
            scene_->settings.probes.recaptureOnSkyChange = true;
            testProbeCaptures_ = gpu_->stats().probeCaptures;
            testProbeCount_ = gpu_->stats().reflectionProbes;
            testProbeRoom_ = scene_->createReflectionProbe("test probe box", ReflectionProbe{.captureDistance = 40.f},
                                                           Transform{.position = {0.f, 1.5f, 0.f}, .scale = {12.f, 4.f, 12.f}});
            testProbeBall_ = scene_->createReflectionProbe(
                "test probe ball", ReflectionProbe{.shape = ReflectionProbeShape::Ellipsoid, .blendDistance = 1.f, .priority = 1},
                Transform{.position = {0.5f, 1.f, 0.5f}, .scale = glm::vec3(3.f)});
            testFogBox_ = addFogVolume(true);
            testFogBall_ = addFogVolume(false);
            scene_->setParent(testFogBall_, testSpot_);
            break;
        }
        case 23: {
            // Both probes captured in frame 22 and blended (inside the box's volume).
            const GpuSceneStats pst = gpu_->stats();
            check(pst.reflectionProbes == testProbeCount_ + 2, "reflection probes added");
            check(pst.probeCaptures == testProbeCaptures_ + 2 && pst.probeCapturesLastFrame == 2,
                  "two probes captured in one frame");
            const auto& ball = scene_->registry().get<ReflectionProbe>(testProbeBall_);
            check(gpu_->reflectionProbeReady(ball.handle), "captured probe ready");
            if (options_.environmentLighting) check(pst.visibleReflectionProbes >= 1, "probes blended in the view");
            testProbeCaptures_ = pst.probeCaptures;
            // Moving a probe captures it again; its intensity does not.
            scene_->setPosition(testProbeBall_, glm::vec3(-0.5f, 1.f, 0.5f));
            scene_->patch<ReflectionProbe>(testProbeRoom_, [](ReflectionProbe& p) { p.intensity = 0.8f; });
        }
            // Caustics (the test camera is close to the glass): on surfaces only, brighter,
            // over a shorter range.
            scene_->settings.caustics.volumetric = false;
            scene_->settings.caustics.intensity = 2.f;
            scene_->settings.caustics.distance = 10.f;
            break;
        case 24:
            check(gpu_->stats().probeCaptures == testProbeCaptures_ + 1, "moved probe captured again");
            testProbeCaptures_ = gpu_->stats().probeCaptures;
            if (options_.caustics) check(gpu_->stats().causticExtent > 0.f, "caustic region fitted (short range)");
            if (options_.shadows) check(gpu_->stats().pointShadowMaps > 0, "point light cube shadow map drawn");
            // Orthographic view: fog froxels, clusters and the lens effects take another path.
            scene_->patch<Camera>(testCamera_, [](Camera& c) {
                c.projection = Projection::Orthographic;
                c.orthoHeight = 12.f;
            });
            break;
        case 25:
            scene_->settings.caustics.enabled = false;
            // Image-based lighting: a new sky color refilters the maps.
            scene_->settings.environment.zenithColor += glm::vec3(0.05f);
            debugView_ = SceneDebugView::Ambient;
            break;
        case 26: {
            if (options_.environmentLighting)
                check(gpu_->stats().environmentUpdates > testEnvironmentUpdates_, "sky color change refilters");
            check(gpu_->stats().probeCaptures == testProbeCaptures_, "probe intensity needs no capture");
            scene_->settings.environment.ambient = AmbientMode::Hemisphere;
            scene_->removeLight(testPoint_);
            const glm::vec3 before = scene_->worldPosition(testSpot_);
            check(scene_->setParent(testSpot_, kNullEntity), "unparent spot");
            check(glm::length(scene_->worldPosition(testSpot_) - before) < 1e-3f, "keep world transform");
            scene_->destroyEntity(testCamera_);
            check(scene_->activeCamera() == editorCamera_, "active camera falls back");
            scene_->destroyEntity(randomLights_);
            // Fog: edit a volume, hide one, toggle fog off and back on (history reset).
            scene_->patch<FogVolume>(testFogBox_, [](FogVolume& f) {
                f.shape = FogVolumeShape::Ellipsoid;
                f.density = 2.f;
            });
            scene_->patch<FogVolume>(testFogBall_, [](FogVolume& f) { f.visible = false; });
            scene_->settings.fog.enabled = false;
            scene_->settings.fog.shadows = false;
            // Plain alpha blending and no refraction.
            scene_->settings.transparency.orderIndependent = false;
            scene_->settings.transparency.refraction = false;
            break;
        }
        case 27: {
            // Frame 25 changed the sky: frame 26 captured both probes again.
            const GpuSceneStats pst = gpu_->stats();
            if (options_.environmentLighting) {
                check(pst.probeCaptures == testProbeCaptures_ + 2, "sky change recaptures the probes");
            }
            check(pst.visibleReflectionProbes == 0, "probes not blended under hemispheric ambient light");
            log::info("Reflection probe self-test: {} probes, {} captures", pst.reflectionProbes, pst.probeCaptures);
            scene_->destroyEntity(testProbeBall_);
            check(gpu_->stats().reflectionProbes == testProbeCount_ + 1, "probe removed with its entity");
            scene_->removeReflectionProbe(testProbeRoom_);
            check(gpu_->stats().reflectionProbes == testProbeCount_, "probe component removed");
            scene_->destroyEntity(testProbeRoom_);
            scene_->settings.probes = testProbeSettings_;
        }
            check(!gpu_->stats().environmentLighting, "hemispheric ambient light");
            scene_->settings.environment.ambient = options_.environmentLighting ? AmbientMode::Environment
                                                                                : AmbientMode::Hemisphere;
            testSky_ = scene_->settings.environment.sky;
            scene_->settings.environment.sky = SkyMode::None;
            scene_->settings.fog.enabled = true;
            scene_->settings.fog.localLights = false;
            scene_->destroyEntity(testFogBall_);
            break;
        case 28:
            check(!gpu_->stats().environmentLighting, "no sky: hemispheric fallback");
            scene_->settings.environment.sky = testSky_;
            scene_->settings.environment.zenithColor = SceneEnvironment{}.zenithColor;
            debugView_ = SceneDebugView::Lit;
            scene_->settings.fog = VolumetricFogSettings{};
            scene_->settings.fog.enabled = options_.fog;
            scene_->settings.fog.heightFalloff = 0.15f;
            scene_->settings.fog.density = options_.fogDensity.value_or(kPresetValues[preset_].fogDensity);
            scene_->settings.transparency.orderIndependent = options_.oit;
            scene_->settings.transparency.refraction = options_.refraction;
            scene_->settings.subsurface.enabled = options_.subsurface;
            scene_->settings.reflections.enabled = options_.reflections;
            scene_->settings.caustics = CausticSettings{};
            scene_->settings.caustics.enabled = options_.caustics;
#ifdef SANDBOX_ASSET_DIR
            // A KTX2 sky (Basis Universal, transcoded at load) refilters the environment.
            // (Skipped when --sky gave a panorama: loading replaces the app's texture.)
            testKtxSky_ = !scene_->settings.environment.skyTexture.valid();
            if (testKtxSky_) {
                testCompressed_ = gpu_->stats().compressedTextures;
                testEnvironmentUpdates_ = gpu_->stats().environmentUpdates;
                check(loadSky(std::filesystem::path(SANDBOX_ASSET_DIR) / "test_sky.ktx2"), "load the KTX2 sky");
            }
#endif
            break;
        case 29: {
            SceneEnvironment& env = scene_->settings.environment;
            if (testKtxSky_ && env.skyTexture.valid()) {
                const GpuSceneStats st = gpu_->stats();
                if (textureCompression() != TextureCompression::None)
                    check(st.compressedTextures > testCompressed_, "KTX2 sky is block-compressed");
                if (options_.environmentLighting)
                    check(st.environmentUpdates > testEnvironmentUpdates_, "KTX2 sky refilters");
                gpu_->destroyTexture(env.skyTexture);
                env.skyTexture = {};
                env.sky = testSky_;
                check(gpu_->stats().compressedTextures == testCompressed_, "sky texture freed");
            }
            break;
        }
        case 30: {
            post = PostSettings{};
            applyOptionSettings(post);
            const GpuSceneStats st = gpu_->stats();
            const auto lightEntities = static_cast<u32>(scene_->registry().view<Light>().size());
            check(st.lights == lightEntities, "GPU lights match Light components");
            check(st.instances == static_cast<u32>(scene_->registry().view<MeshRenderer>().size()),
                  "GPU instances match MeshRenderer components");
            u32 shownFog = 0;
            for (auto [e, f] : scene_->registry().view<FogVolume>().each()) shownFog += f.visible ? 1u : 0u;
            check(st.fogVolumes == shownFog, "GPU fog volumes match visible FogVolume components");
            // Shallow water: a small walled pond (no spring) that must keep its volume.
            if (createWater(48, glm::vec3(5.f, 0.f, 6.f))) {
                water_->removeSource(waterSpring_);
                testWaterVolume_ = water_->stats().volume;
                check(testWaterVolume_ > 0.0, "pond filled");
            }
            // And a flat basin with open edges, which must lose water.
            if (auto open = ShallowWater::create(*renderer(), *gpu_,
                                                 {.resolution = {16, 16}, .cellSize = 0.25f, .level = 0.5f,
                                                  .name = "open basin"})) {
                testOpenWater_ = std::move(*open);
                testOpenWater_->settings.boundary = ShallowWaterBoundary::Open;
                check(std::abs(testOpenWater_->stats().volume - 0.5 * 16.0) < 1e-4, "open basin filled");
                check(!ShallowWater::create(*renderer(), *gpu_, {.resolution = {1, 8}}).has_value(),
                      "bad resolution refused");
                check(!ShallowWater::create(*renderer(), *gpu_, {.bed = {1.f, 2.f}}).has_value(), "bad bed refused");
            }
            // A channel with a current: a source that brings momentum, open at +x alone, and a
            // jet pouring into its far end.
            if (auto flow = ShallowWater::create(*renderer(), *gpu_,
                                                 {.resolution = {48, 16}, .cellSize = 0.1f, .level = 0.2f, .name = "channel"})) {
                testChannel_ = std::move(*flow);
                testChannel_->settings.edges[1] = ShallowWaterBoundary::Open;
                testChannel_->addSource({.position = {-1.6f, 0.f}, .radius = 0.4f, .rate = 0.2f, .velocity = {2.5f, 0.f}});
                testProbes_[0] = testChannel_->addProbe({-1.05f, 0.f});
                testProbes_[1] = testChannel_->addProbe({50.f, 0.f}); // outside
                check(!testChannel_->probe(testProbes_[0]).valid, "a probe has no answer yet");
                check(!WaterStream::create(*renderer(), *gpu_, {.rings = 4}).has_value(), "bad ring count refused");
                if (auto jet = WaterStream::create(*renderer(), *gpu_, {.name = "test jet"})) {
                    testJet_ = std::move(*jet);
                    testJet_->settings.position = {30.f, 1.2f, 30.f};
                    testJet_->settings.direction = {2.f, 0.f, 0.f};
                    testJet_->settings.speed = 2.f;
                    testJet_->settings.radius = 0.02f;
                    testJet_->pourInto(testChannel_.get(), glm::translate(glm::mat4(1.f), glm::vec3(30.f, 0.f, 30.f)));
                }
            }
            // A ball over a tank of still water, 2.4 m square; it falls in three frames on.
            if (auto tank = ShallowWater::create(*renderer(), *gpu_, {.resolution = {24, 24}, .cellSize = 0.1f, .level = 0.5f, .name = "tank"})) {
                testTank_ = std::move(*tank);
                testTankFrame_ = 0;
                testBall_ = testTank_->addBody(testBallAt(1.3f, 0.f));
                if (audio()) {
                    if (auto sounds = WorldSounds::create(*audio())) testWorldSounds_ = std::move(*sounds);
                }
                check(!testTank_->body(testBall_).valid, "a body has no state yet");
                check(!WaterSpray::create(*renderer(), {.maxDrops = 0}).has_value(), "a spray without drops refused");
                if (auto spray = WaterSpray::create(*renderer(), {.maxDrops = 2000})) testSpray_ = std::move(*spray);
            }
            check(sandbox::testVehicleEffects(*renderer(), *gpu_, boxMesh()) == 0, "vehicles' lamps, tracks and dust");
            check(sandbox::testVehicleDamage(*renderer(), *gpu_) == 0, "vehicles' damage");
            check(sandbox::testRailScene(*gpu_, boxMesh()) == 0, "trains");
            startFloatTest();
            // Still water in walls: only the wind can move it.
            if (auto windy = ShallowWater::create(*renderer(), *gpu_,
                                                  {.resolution = {16, 16}, .cellSize = 0.25f, .level = 0.5f,
                                                   .name = "windy basin"})) {
                testWindWater_ = std::move(*windy);
            }
            log::info("Self-test: {} entities, {} models, {} instances, {} lights ({} visible), {} shadow maps, "
                      "{} meshes, {} materials, {} textures ({} block-compressed), {} / {} vertices",
                      scene_->entityCount(), st.models, st.instances, st.lights, st.visibleLights, st.shadowMaps,
                      st.meshes, st.materials, st.textures, st.compressedTextures, st.verticesUsed,
                      st.vertexCapacity);
            break;
        }
        case 31:
            // FFT ocean: small cascades and mesh, a 10 m/s wind toward 30°, followed at once.
            check(!Ocean::create(*renderer(), *gpu_, {.resolution = 100}).has_value(), "bad ocean resolution refused");
            check(!Ocean::create(*renderer(), *gpu_, {.cascadeCount = 5}).has_value(), "bad cascade count refused");
            check(!Ocean::create(*renderer(), *gpu_, {.patchSizes = {10.f, 20.f, 5.f, 1.f}}).has_value(),
                  "increasing patch sizes refused");
            check(!Ocean::create(*renderer(), *gpu_, {.meshResolution = 1}).has_value(), "bad mesh resolution refused");
            scene_->settings.wind = {.speed = 10.f, .direction = 30.f};
            if (check(createOcean(64, 2, 64), "ocean created")) {
                ocean_->settings.windResponse = 0.f;
                // A coast: a seabed with too few heights is refused, the sandbox's is not.
                const std::array<f32, 9> few{};
                check(!ocean_->setSeabed({.heights = few, .resolution = {4, 3}}).has_value(), "bad seabed refused");
                check(!ocean_->hasSeabed() && !ocean_->shoreAt({0.f, 0.f}), "no seabed yet");
                check(createShore() && ocean_->hasSeabed(), "shore created");
            }
            break;
        case 32: {
            // Frames 21 to 24 were lit: every hook point ran (BeforeTonemap is lit-only).
            check(hookRuns_[0] >= 4 && hookRuns_[1] >= 3 && hookRuns_[2] >= 4, "pass hooks run at their points");
            u32 custom = 0;
            for (MaterialHandle h : gpu_->materials()) {
                if (const Material* m = gpu_->material(h); m && m->customShader != 0) ++custom;
            }
            check(options_.models.empty() || custom >= 2, "custom shader materials assigned");
            log::info("Custom shader self-test: '{}', {} custom materials, hooks ran {} / {} / {} times",
                      gpu_->surfaceShader(), custom, hookRuns_[0], hookRuns_[1], hookRuns_[2]);
            setCustomShaders(testCustomShaders_);
            check(gpu_->surfaceShader() == (testCustomShaders_ ? "sandbox/surface" : "passes/mesh"),
                  "surface shader restored");
            break;
        }
        case 33:
            if (ocean_) {
                const OceanStats& os = ocean_->stats();
                const glm::vec2 expected = scene_->settings.wind.vector() * 10.f;
                check(os.spectrumUpdates >= 1 && os.time > 0.0, "ocean spectrum generated and advanced");
                check(glm::length(os.wind - expected) < 1e-3f, "ocean follows the global wind");
                // Fully developed sea at 10 m/s: Hs about 2 m (Pierson-Moskowitz: 0.21 U²/g).
                check(os.significantHeight > 0.5f && os.significantHeight < 5.f, "ocean wave height plausible");
                check(gpu_->oceanWaves().cascadeCount == 2, "ocean waves handed to the scene");
                // The coast: deep water off it, dry sand behind it, and a hollow below the
                // sea's level that the sea does not reach.
                const auto offshore = ocean_->shoreAt(kShorePosition + glm::vec2(-100.f, -30.f));
                const auto surf = ocean_->shoreAt(kShorePosition + glm::vec2(-35.f, -30.f));
                const auto dune = ocean_->shoreAt(kShorePosition + glm::vec2(35.f, -30.f));
                const auto hollow = ocean_->shoreAt(kShorePosition + glm::vec2(70.f, -25.f));
                if (check(offshore && surf && dune && hollow, "shore points inside the seabed")) {
                    check(offshore->reached && offshore->depth > surf->depth && surf->depth > 0.f, "sea deepens offshore");
                    check(offshore->travelTime > surf->travelTime && surf->travelTime > 0.f, "waves take longer from afar");
                    check(offshore->distance > surf->distance && surf->distance > 0.f, "distance to the shore");
                    check(dune->depth < 0.f && dune->distance < 0.f && dune->travelTime < 0.f, "land is above the sea");
                    check(hollow->depth > 1.f && !hollow->reached && os.dryBasinArea > 100.f, "hollow stays dry");
                    testShoreDistance_ = surf->distance;
                }
                check(!ocean_->shoreAt(kShorePosition + glm::vec2(kShoreSize)), "nothing outside the seabed");
                check(gpu_->oceanWaves().shore.field.texture.valid() && os.shoreWaveHeight > 0.3f && os.shoreDepth > 1.f,
                      "shore waves handed to the scene");
                ocean_->setLevel(kOceanLevel + 0.5f); // a tide: the shore moves inland
                testSignificantHeight_ = os.significantHeight;
                testSpectrumUpdates_ = os.spectrumUpdates;
                scene_->settings.wind = {.speed = 15.f, .direction = 120.f};
            }
            break;
        case 35:
            testAnimation();
            testFlowingWater();
            // Skinning (frame 36): the tentacle back in its default-scene pose.
            sway_ = false;
            for (const Swayer& w : swayers_) {
                if (scene_->valid(w.entity)) scene_->setRotation(w.entity, w.base);
            }
            for (const Morpher& m : morphers_) {
                if (scene_->valid(m.entity)) scene_->setMorphWeights(m.entity, m.base);
            }
            if (ocean_) {
                const OceanStats& os = ocean_->stats();
                check(os.spectrumUpdates > testSpectrumUpdates_, "wind change regenerates the spectrum");
                check(os.significantHeight > 1.2f * testSignificantHeight_, "stronger wind, higher waves");
                check(glm::length(os.wind - scene_->settings.wind.vector() * 15.f) < 1e-3f, "ocean turned with the wind");
                log::info("Ocean self-test: Hs {:.2f} m at 10 m/s, {:.2f} m at 15 m/s", testSignificantHeight_,
                          os.significantHeight);
                const auto surf = ocean_->shoreAt(kShorePosition + glm::vec2(-35.f, -30.f));
                check(surf && surf->distance > testShoreDistance_ + 1.f, "a higher sea moves the shore inland");
                destroyShore();
                check(!ocean_->hasSeabed(), "shore removed");
                const u32 instances = gpu_->stats().instances;
                destroyOcean();
                check(gpu_->stats().instances + 1 == instances, "ocean instance removed");
                check(gpu_->oceanWaves().cascadeCount == 0, "ocean waves cleared");
                scene_->settings.wind = options_.wind.value_or(Wind{});
            }
            break;
        case 34:
            if (testOpenWater_) {
                const ShallowWaterStats& os = testOpenWater_->stats();
                check(os.valid && os.volume < 0.5 * 16.0 - 0.05 && os.volume > 0.0, "open edges let water out");
                testOpenWater_.reset();
            }
            if (testWindWater_) {
                const ShallowWaterStats& ds = testWindWater_->stats();
                check(ds.valid && ds.maxSpeed > 1e-4f && ds.maxSpeed < 1.f, "wind drags still water along");
                check(std::abs(ds.volume - 0.5 * 16.0) < 1e-3, "and none is lost");
                testWindWater_.reset();
            }
            if (water_) {
                const ShallowWaterStats& ws = water_->stats();
                check(ws.valid && ws.substeps > 0, "shallow water stepped and read back");
                check(std::abs(ws.volume - testWaterVolume_) < 1e-3 * testWaterVolume_, "shallow water keeps its volume");
                check(ws.maxDepth > 0.f && ws.maxDepth < 2.f && ws.maxSpeed < 20.f, "shallow water stays stable");
                // A splash, a source, rain, open edges and a new bed.
                water_->addWater({0.f, 0.f}, 0.5f, 0.05f);
                water_->addSource({.position = {1.f, 1.f}, .radius = 0.3f, .rate = 0.1f});
                waterRain_ = true;
                std::vector<f32> bed(water_->bed().begin(), water_->bed().end());
                for (f32& b : bed) b += 0.01f;
                check(water_->setBed(bed).has_value(), "shallow water bed replaced");
                check(!water_->setBed(std::span<const f32>(bed.data(), 3)).has_value(), "wrong bed size refused");
            }
            break;
        case 36: {
            // Skinning: the test scene's tentacle, bent by its joints in the default scene.
            testSkinned_ = kNullEntity;
            for (auto [e, skin, mr] : scene_->registry().view<Skin, MeshRenderer>().each()) {
                if (mr.instance.valid() && skin.joints.size() == 4) testSkinned_ = e;
            }
            if (!check(testSkinned_ != kNullEntity, "skinned mesh instantiated with its skin")) break;
            const auto& mr = scene_->registry().get<MeshRenderer>(testSkinned_);
            const Skin& skin = scene_->registry().get<Skin>(testSkinned_);
            check(gpu_->meshJointCount(mr.mesh) == 4, "skinned mesh has 4 joints");
            const auto pose = gpu_->skinPose(mr.instance);
            check(pose.size() == 4 && pose[0] == glm::mat4(1.f) && pose[3] != glm::mat4(1.f),
                  "skin posed by its joints");
            const GpuSceneStats st = gpu_->stats();
            check(st.skinnedInstances >= 1, "skinned instance counted");
            // Bent about +Z, the tube leans toward -X of its root.
            const auto bounds = gpu_->instanceBounds(mr.instance);
            const auto bind = gpu_->meshBounds(mr.mesh);
            check(bounds && bind && bounds->x < bind->center().x - 0.05f, "skinned bounds follow the pose");
            testSkinBounds_ = bounds.value_or(Sphere(0.f));
            // Fold the second joint forward.
            scene_->setRotation(skin.joints[1], glm::angleAxis(1.2f, glm::vec3(1.f, 0.f, 0.f)));
            check(gpu_->meshMorphTargets(mr.mesh).size() == 1 && gpu_->meshMorphTargets(mr.mesh)[0].name == "swell",
                  "skinned mesh has its morph target");

            // Morph targets: the blob, with its node's weights (not the mesh's zeros).
            testMorphed_ = kNullEntity;
            for (auto [e, mw, mrb] : scene_->registry().view<MorphWeights, MeshRenderer>().each()) {
                if (mrb.instance.valid() && mw.weights.size() == 3) testMorphed_ = e;
            }
            if (!check(testMorphed_ != kNullEntity, "morphed mesh instantiated with its weights")) break;
            const auto& mrb = scene_->registry().get<MeshRenderer>(testMorphed_);
            const auto targets = gpu_->meshMorphTargets(mrb.mesh);
            check(targets.size() == 3 && targets[0].name == "squash" && targets[1].name == "spikes" &&
                      targets[2].name == "rest" && targets[2].maxOffset == 0.f && targets[1].maxOffset > 0.1f,
                  "morph targets loaded with their names");
            const usize blobVertices = 65 * 33;
            check(targets.size() == 3 && targets[2].vertices == 0 && targets[1].vertices > 100 &&
                      targets[1].vertices < blobVertices * 3 / 4 && targets[0].vertices > targets[1].vertices,
                  "morph targets keep only the vertices they move");
            {
                // The same target given for every vertex and for the moved ones; bad lists refused.
                std::vector<Vertex> strip(70);
                for (usize i = 0; i < strip.size(); ++i) strip[i].position = {static_cast<f32>(i), static_cast<f32>(i % 2), 0.f};
                const std::vector<u32> tris{0, 1, 2, 67, 68, 69};
                MorphTarget dense{.name = "dense", .positions = std::vector<glm::vec3>(70, glm::vec3(0.f, 1e-9f, 0.f))};
                dense.positions[3] = dense.positions[69] = {0.f, 2.f, 0.f};
                MorphTarget sparse{.name = "sparse", .positions = {{0.f, 2.f, 0.f}, {0.f, 2.f, 0.f}}, .vertices = {3, 69}};
                const std::array both{dense, sparse};
                auto made = gpu_->createMesh(strip, tris, "sparse test", {}, both);
                if (check(made.has_value(), "mesh with a sparse morph target created")) {
                    const auto info = gpu_->meshMorphTargets(*made);
                    check(info.size() == 2 && info[0].vertices == 2 && info[1].vertices == 2 && info[1].maxOffset == 2.f,
                          "dense and sparse morph targets keep the same vertices");
                    gpu_->destroyMesh(*made);
                }
                sparse.vertices = {69, 3};
                check(!gpu_->createMesh(strip, tris, "unsorted", {}, std::span(&sparse, 1)).has_value(), "unsorted morph vertices refused");
                sparse.vertices = {3, 70};
                check(!gpu_->createMesh(strip, tris, "outside", {}, std::span(&sparse, 1)).has_value(), "morph vertices outside the mesh refused");
                sparse.vertices = {3};
                check(!gpu_->createMesh(strip, tris, "uneven", {}, std::span(&sparse, 1)).has_value(), "too many morph offsets refused");
            }
            const auto weights = gpu_->morphWeights(mrb.instance);
            check(weights.size() == 3 && weights[0] == 0.3f && weights[1] == 0.6f, "node morph weights applied");
            testMorphBounds_ = gpu_->instanceBounds(mrb.instance).value_or(Sphere(0.f));
            scene_->setMorphWeights(testMorphed_, {0.f, 1.f, 0.f}); // full spikes, no squash

            // Subsurface scattering: the loader turns diffuse transmission inside a volume
            // into a scatter profile (wax, jade, tentacle); the leaves transmit, thin-walled.
            auto materialOf = [&](const char* name) -> const Material* {
                const Entity e = scene_->find(name);
                const auto* r = e != kNullEntity ? scene_->registry().try_get<MeshRenderer>(e) : nullptr;
                return r ? gpu_->material(r->material) : nullptr;
            };
            const Material* wax = materialOf("wax");
            check(wax && wax->subsurface == 1.f && wax->diffuseTransmission == 0.3f &&
                      std::abs(wax->subsurfaceRadius.r - 0.02f / -std::log(0.8f)) < 1e-4f &&
                      wax->subsurfaceRadius.r > wax->subsurfaceRadius.g &&
                      wax->subsurfaceRadius.g > wax->subsurfaceRadius.b,
                  "thick translucent material scatters with its volume's profile");
            const Material* leafMat = materialOf("leaf 0");
            check(leafMat && leafMat->subsurface == 0.f && leafMat->diffuseTransmission == 0.45f &&
                      leafMat->thicknessFactor == 0.f && leafMat->diffuseTransmissionColor.g == 1.f,
                  "thin leaves transmit without scattering");
            // Wind: the leaves sway, from their material's extras.iroha_wind.
            check(leafMat && leafMat->windBend == 0.15f && leafMat->windFlutter == 0.03f &&
                      leafMat->windFrequency == 1.2f && leafMat->windHeight == 0.f && leafMat->windGroup == 4,
                  "leaf wind settings loaded from extras");
            check(wax && wax->windBend == 0.f && wax->windFlutter == 0.f, "materials without extras do not sway");
            log::info("Wind self-test: leaves bend {:.2f}, flutter {:.3f} at {:.1f} Hz in stems of {} vertices, "
                      "in a {:.1f} m/s wind of turbulence {:.2f}",
                      leafMat ? leafMat->windBend : 0.f, leafMat ? leafMat->windFlutter : 0.f,
                      leafMat ? leafMat->windFrequency : 0.f, leafMat ? leafMat->windGroup : 0u,
                      scene_->settings.wind.speed, scene_->settings.wind.turbulence);
            const GpuSceneStats sst = gpu_->stats();
            check(sst.subsurfaceDraws >= 3, "subsurface draws counted");
            check(sst.subsurfaceLastFrame == (scene_->settings.subsurface.enabled && debugView_ == SceneDebugView::Lit),
                  "subsurface pass runs with subsurface materials");
            log::info("Subsurface self-test: {} draws, wax scatter distance {:.3f} / {:.3f} / {:.3f} m",
                      sst.subsurfaceDraws, wax ? wax->subsurfaceRadius.r : 0.f, wax ? wax->subsurfaceRadius.g : 0.f,
                      wax ? wax->subsurfaceRadius.b : 0.f);
            testSubsurface_ = scene_->settings.subsurface.enabled;
            scene_->settings.subsurface.enabled = false;

            // Cloth: KHR_materials_sheen factors, and one texture read as the sheen color
            // (sRGB) and the sheen roughness (linear alpha), uploaded once per color space.
            const Material* velvet = materialOf("velvet");
            check(velvet && velvet->sheenColor == glm::vec3(1.f, 0.35f, 0.45f) && velvet->sheenRoughness == 0.8f &&
                      !velvet->sheenColorTexture.texture.valid(),
                  "velvet loaded with its sheen");
            const Material* satin = materialOf("cushion");
            check(satin && satin->sheenColor == glm::vec3(1.f) && satin->sheenRoughness == 1.f &&
                      satin->sheenColorTexture.texture.valid() && satin->sheenRoughnessTexture.texture.valid() &&
                      satin->sheenColorTexture.texture != satin->sheenRoughnessTexture.texture,
                  "satin sheen color and roughness textures bound");
            check(gpu_->material(scene_->registry().get<MeshRenderer>(scene_->find("wax")).material)->sheenColor ==
                      glm::vec3(0.f),
                  "materials without the extension have no sheen");
            log::info("Sheen self-test: velvet {:.2f} / {:.2f} / {:.2f} at roughness {:.2f}",
                      velvet ? velvet->sheenColor.r : 0.f, velvet ? velvet->sheenColor.g : 0.f,
                      velvet ? velvet->sheenColor.b : 0.f, velvet ? velvet->sheenRoughness : 0.f);

            // Clear coat (KHR_materials_clearcoat): factors, a coat normal map with its
            // scale, and one linear texture read as the weight (R) and the roughness (G),
            // uploaded once. Shown alone for two frames (the clear coat debug view).
            const Material* paint = materialOf("car paint");
            check(paint && paint->clearcoat == 1.f && paint->clearcoatRoughness == 0.04f &&
                      !paint->clearcoatTexture.texture.valid() && !paint->clearcoatNormalTexture.texture.valid(),
                  "car paint loaded with its clear coat");
            const Material* peelMat = materialOf("orange peel");
            check(peelMat && peelMat->clearcoatNormalTexture.texture.valid() && peelMat->clearcoatNormalScale == 0.6f &&
                      !peelMat->normalTexture.texture.valid(),
                  "orange peel coat normal map bound");
            const Material* lacquer = materialOf("lacquered tiles");
            check(lacquer && lacquer->clearcoatTexture.texture.valid() &&
                      lacquer->clearcoatTexture.texture == lacquer->clearcoatRoughnessTexture.texture &&
                      lacquer->normalTexture.texture.valid() && !lacquer->clearcoatNormalTexture.texture.valid(),
                  "lacquer coat weight and roughness from one texture");
            check(velvet && velvet->clearcoat == 0.f, "materials without the extension have no clear coat");
            log::info("Clear coat self-test: car paint coat {:.2f} at roughness {:.2f}, orange peel scale {:.2f}",
                      paint ? paint->clearcoat : 0.f, paint ? paint->clearcoatRoughness : 0.f,
                      peelMat ? peelMat->clearcoatNormalScale : 0.f);
            testDebugView_ = debugView_;
            debugView_ = SceneDebugView::Clearcoat;

            // Anisotropy (KHR_materials_anisotropy) and hair: cards from the material's extras,
            // and the sandbox's strand mesh.
            const Material* steel = materialOf("brushed plate");
            check(steel && steel->anisotropyStrength == 0.9f && steel->anisotropyTexture.texture.valid() &&
                      steel->metallicFactor == 1.f && !steel->hair,
                  "brushed steel loaded with its anisotropy texture");
            const Material* goldMat = materialOf("brushed sphere");
            check(goldMat && goldMat->anisotropyStrength == 0.7f && !goldMat->anisotropyTexture.texture.valid(),
                  "brushed gold loaded with its anisotropy");
            const Material* card = materialOf("hair card 0");
            check(card && card->hair && card->hairShift == 0.04f && card->hairScatter == 0.6f &&
                      card->hairSpecular == 1.f && std::abs(card->anisotropyRotation - 1.5707964f) < 1e-5f &&
                      card->alphaMode == AlphaMode::Mask,
                  "hair cards loaded with the hair extras");
            if (check(hairBall_ != kNullEntity && scene_->valid(hairBall_), "hair ball created")) {
                const auto& hb = scene_->registry().get<MeshRenderer>(hairBall_);
                const auto width = gpu_->meshStrandWidth(hb.mesh);
                check(width && width->x == 0.0015f && width->y == 0.0004f, "hair ball is a strand mesh");
                check(gpu_->material(hb.material) && gpu_->material(hb.material)->hair, "hair ball has a hair material");
                const auto& plateRenderer = scene_->registry().get<MeshRenderer>(scene_->find("brushed plate"));
                check(!gpu_->meshStrandWidth(plateRenderer.mesh), "a triangle mesh is not a strand mesh");
            }
            const GpuSceneStats hst = gpu_->stats();
            check(hst.strandDraws >= 1 && hst.hairDraws >= 4, "hair and strand draws counted");
            const glm::vec3 strandPoints[3] = {glm::vec3(0.f), glm::vec3(0.f, 1.f, 0.f), glm::vec3(0.f, 2.f, 0.f)};
            const u32 tooShort[2] = {1, 2};
            const u32 tooMany[1] = {4};
            check(!gpu_->createStrandMesh({.points = strandPoints, .pointCounts = tooShort}) &&
                      !gpu_->createStrandMesh({.points = strandPoints, .pointCounts = tooMany}),
                  "strands of one point, or of more points than given, refused");
            log::info("Hair self-test: {} hair draws, {} strand draws", hst.hairDraws, hst.strandDraws);
            break;
        }
        case 38:
            testSceneSoundStart();
            testScenePhysics();
            testSceneRagdolls();
            check(sandbox::testSceneCloth(*scene_) == 0, "cloth in a scene");
            check(sandbox::testSceneClothes(*scene_) == 0, "clothes in a scene");
#if SANDBOX_HAS_LUA
            testSceneLua();
#endif
            check(!gpu_->stats().subsurfaceLastFrame, "subsurface pass skipped when off");
            debugView_ = testDebugView_;
            scene_->settings.subsurface.enabled = testSubsurface_;
            if (testSkinned_ != kNullEntity && scene_->valid(testSkinned_)) {
                const auto& mr = scene_->registry().get<MeshRenderer>(testSkinned_);
                const auto bounds = gpu_->instanceBounds(mr.instance);
                check(bounds && bounds->z > testSkinBounds_.z + 0.2f, "turning a joint re-poses the mesh");
                check(gpu_->stats().skinnedLastFrame >= 1, "re-posed instance skinned");
            }
            if (testMorphed_ != kNullEntity && scene_->valid(testMorphed_)) {
                const auto& mr = scene_->registry().get<MeshRenderer>(testMorphed_);
                const auto weights = gpu_->morphWeights(mr.instance);
                check(weights.size() == 3 && weights[1] == 1.f, "morph weights reach the instance");
                check(gpu_->stats().morphTargetsLastFrame >= 1 && gpu_->stats().morphBytes > 0, "morph targets with a weight blended");
                // Less squash, more spikes: the bounds follow (0.3 x the squash's offset fewer,
                // 0.4 x the spikes' more).
                const auto bounds = gpu_->instanceBounds(mr.instance);
                check(bounds && std::abs(bounds->w - testMorphBounds_.w) > 0.01f, "morph bounds follow the weights");
            }
            break;
        case 39:
            if (testSkinned_ != kNullEntity && scene_->valid(testSkinned_)) {
                // Two frames after the change, with nothing moving: no skinning work.
                check(gpu_->stats().skinnedLastFrame == 0, "a still pose is not re-skinned");
                const auto& mr = scene_->registry().get<MeshRenderer>(testSkinned_);
                scene_->removeSkin(testSkinned_);
                const auto pose = gpu_->skinPose(mr.instance);
                check(!pose.empty() && pose[3] == glm::mat4(1.f), "removing the skin restores the bind pose");
                if (testMorphed_ != kNullEntity && scene_->valid(testMorphed_)) {
                    const auto& mrb = scene_->registry().get<MeshRenderer>(testMorphed_);
                    check(!gpu_->setSkinPose(mrb.instance, pose), "a morph-only instance refuses a skin pose");
                    if (const Entity crate = scene_->find("crate"); crate != kNullEntity) {
                        const auto* plain = scene_->registry().try_get<MeshRenderer>(crate);
                        check(plain && !gpu_->setMorphWeights(plain->instance, std::vector<f32>{1.f}) &&
                                  gpu_->morphWeights(plain->instance).empty(),
                              "a mesh without targets refuses morph weights");
                    }
                }
                log::info("Skinning self-test: {} skinned or morphed instances, bounds radius {:.2f} m (tentacle), "
                          "{:.2f} m (blob)",
                          gpu_->stats().skinnedInstances, testSkinBounds_.w, testMorphBounds_.w);
            }
            break;
        case 37:
            check(!testJet_ || testJet_->landing().landing, "turned off, the last of it still falls");
            testWaterBody();
            endFloatTest();
            testJet_.reset();
            testChannel_.reset();
            if (water_) {
                const ShallowWaterStats& ws = water_->stats();
                check(ws.addedVolume > 0.05, "water added");
                check(ws.volume > testWaterVolume_, "pond gained water");
                water_->settings.boundary = ShallowWaterBoundary::Open;
                const u32 instances = gpu_->stats().instances;
                destroyWater();
                check(gpu_->stats().instances + 2 == instances, "pond meshes removed");
            }
            break;
        default: break;
        }
        if (selfTestFrame_ == 36) requestTestScreenshots();
        if (selfTestFrame_ == 39) checkTestScreenshots();
        if (selfTestFrame_ == 36) fillTestGuiTextures();
        // The masked depth prepass: on by default (the test scene has masked leaves and
        // hair cards), then off for one frame.
        if (selfTestFrame_ == 33) {
            check(gpu_->stats().maskedPrepassLastFrame, "masked depth prepass ran");
            check(gpu_->stats().opaquePrepassLastFrame, "opaque depth prepass ran");
            check(gpu_->stats().occlusionLastFrame == occlusion_, "occlusion culling ran");
            maskedPrepass_ = opaquePrepass_ = false;
        }
        if (selfTestFrame_ == 34) {
            check(!gpu_->stats().maskedPrepassLastFrame, "masked depth prepass skipped when off");
            check(!gpu_->stats().opaquePrepassLastFrame, "opaque depth prepass skipped when off");
            check(!gpu_->stats().occlusionLastFrame, "no occlusion culling without a depth prepass");
            opaquePrepass_ = options_.opaquePrepass;
            maskedPrepass_ = options_.maskedPrepass;
        }
        if (selfTestFrame_ == 39) checkTestGuiTextures();
        // Keep the async load from racing the frame limit.
        while (selfTestFrame_ == 6 && !pending_.empty()) {
            pending_.front().wait();
            pollPendingLoads();
        }
    }

    // -- GUI ----------------------------------------------------------------------------

    void guiRenderer() {
        Renderer& r = *renderer();
        const GpuInfo& gpu = r.device().info();
        const RendererStats& stats = r.stats();
        ImGui::Text("%s (%s)", gpu.name.c_str(), deviceTypeName(gpu.type));
        ImGui::Text("%.0f fps  |  CPU record %.2f ms, wait %.2f ms  |  %ux%u", fps_, stats.cpuRecordMs, stats.cpuWaitMs,
                    r.swapchain().extent().width, r.swapchain().extent().height);
        if (stats.gpuMs > 0.0 && ImGui::TreeNode("gpu", "GPU %.2f ms", stats.gpuMs)) {
            for (const auto& t : r.gpuTimings()) {
                if (t.meanMs >= 0.01) ImGui::Text("%7.2f ms  %s", t.meanMs, t.name.c_str());
            }
            ImGui::TreePop();
        }
        ImGui::PlotLines("frame ms", frameMs_.data(), static_cast<int>(frameMs_.size()),
                         static_cast<int>(frameMsCursor_), nullptr, 0.f, 50.f, ImVec2(0, 40));
        if (ImGui::BeginCombo("present", presentModeName(r.presentMode()))) {
            for (PresentMode m : {PresentMode::Fifo, PresentMode::Mailbox, PresentMode::Immediate}) {
                if (ImGui::Selectable(presentModeName(m), m == r.presentMode())) r.setPresentMode(m);
            }
            ImGui::EndCombo();
        }
        guiDisplay();
        if (ImGui::CollapsingHeader("Renderer")) {
            ImGui::Text("GUI textures: %u of %u", r.guiTextureCount(), r.guiTextureCapacity());
            ImGui::Text("%u passes, %u barriers, %u transient images (%.1f MiB)", stats.passes, stats.barriers,
                        stats.transientImages, static_cast<f64>(stats.transientBytes) / (1024.0 * 1024.0));
            const BindlessCapacity cap = r.device().bindless().capacity();
            ImGui::Text("bindless: %u/%u sampled, %u/%u storage, %u/%u samplers", stats.bindlessUsed.sampledImages,
                        cap.sampledImages, stats.bindlessUsed.storageImages, cap.storageImages,
                        stats.bindlessUsed.samplers, cap.samplers);
            ImGui::Text("pending deletions %zu  |  validation errors %u", stats.pendingDeletions,
                        r.device().validationErrorCount());
        }
    }

    void guiDisplay() {
        Renderer& r = *renderer();
        static constexpr const char* kModes[] = {"SDR", "HDR10 (PQ, BT.2020)", "scRGB (linear FP16)"};
        const auto requested = static_cast<u32>(r.requestedDisplayMode());
        if (ImGui::BeginCombo("display", kModes[requested])) {
            for (u32 i = 0; i < 3; ++i) {
                const auto m = static_cast<DisplayMode>(i);
                std::string label = kModes[i];
                if (!r.displayModeSupported(m)) label += " (not offered: SDR)";
                if (ImGui::Selectable(label.c_str(), i == requested)) r.setDisplayMode(m);
            }
            ImGui::EndCombo();
        }
        if (r.displayMode() != r.requestedDisplayMode())
            ImGui::TextDisabled("presenting %s: the display offers no HDR", displayModeName(r.displayMode()));
        DisplaySettings ds = r.displaySettings();
        bool changed = ImGui::SliderFloat("paper white (nits)", &ds.paperWhiteNits, 80.f, 500.f, "%.0f");
        changed |= ImGui::SliderFloat("peak (nits)", &ds.peakNits, 100.f, 4000.f, "%.0f",
                                      ImGuiSliderFlags_Logarithmic);
        if (changed) r.setDisplaySettings(ds);
        if (r.displayMode() == DisplayMode::Sdr) {
            int p = static_cast<int>(hdrPreview_);
            static constexpr const char* kPreview[] = {"off", "HDR10", "scRGB"};
            if (ImGui::Combo("HDR preview", &p, kPreview, IM_ARRAYSIZE(kPreview))) hdrPreview_ = static_cast<DisplayMode>(p);
            if (hdrPreview_ != DisplayMode::Sdr) {
                const f32 headroom = DisplayOutput{hdrPreview_, ds}.headroom();
                ImGui::SliderFloat("preview stops", &hdrPreviewStops_, -std::log2(headroom), 0.f, "%.2f");
                ImGui::TextDisabled("SDR view of the HDR signal; lower to see above paper white");
            }
        }
        ImGui::SeparatorText("screenshot (after post-processing, without this UI)");
        if (ImGui::Button("whole screen (F12)")) takeScreenshot(false);
        ImGui::SameLine();
        if (ImGui::Button("region")) takeScreenshot(true);
        int rect[4] = {static_cast<int>(screenshotRegion_.offset.x), static_cast<int>(screenshotRegion_.offset.y),
                       static_cast<int>(screenshotRegion_.size.x), static_cast<int>(screenshotRegion_.size.y)};
        if (ImGui::InputInt4("x, y, width, height", rect)) {
            screenshotRegion_ = {{static_cast<u32>(std::max(rect[0], 0)), static_cast<u32>(std::max(rect[1], 0))},
                                 {static_cast<u32>(std::max(rect[2], 1)), static_cast<u32>(std::max(rect[3], 1))}};
        }
        if (!lastScreenshot_.empty()) ImGui::TextDisabled("last: %s", lastScreenshot_.c_str());
    }

    void guiView() {
        if (!ImGui::CollapsingHeader("View", ImGuiTreeNodeFlags_DefaultOpen)) return;
        int dv = static_cast<int>(debugView_);
        if (ImGui::Combo("debug view", &dv, kDebugViews, static_cast<int>(kDebugViewCount))) {
            debugView_ = static_cast<SceneDebugView>(dv);
        }
        ImGui::Checkbox("frustum culling", &culling_);
        ImGui::Checkbox("occlusion culling", &occlusion_);
        ImGui::Checkbox("cluster culling", &clusters_);
        ImGui::SliderFloat("detail error (pixels)", &detail_, 0.f, 8.f);
        ImGui::SliderFloat("detail error (shadow texels)", &scene_->settings.shadows.detailError, 0.f, 8.f);
        ImGui::Checkbox("opaque depth prepass", &opaquePrepass_);
        ImGui::SameLine();
        ImGui::Checkbox("masked", &maskedPrepass_);
        ImGui::SameLine();
        ImGui::Checkbox("freeze frustum", &freezeCulling_);
        ImGui::TextUnformatted("preset");
        for (u32 i = 0; i < IM_ARRAYSIZE(kPresets); ++i) {
            ImGui::SameLine();
            if (ImGui::RadioButton(kPresets[i], preset_ == i)) applyPreset(i);
        }
        guiPost();
    }

    void guiPost() {
        PostSettings& ps = post_->settings;
        ImGui::SeparatorText("Post-processing");
        int aa = static_cast<int>(ps.antiAliasing);
        if (ImGui::Combo("anti-aliasing", &aa, kAntiAliasing, IM_ARRAYSIZE(kAntiAliasing))) {
            ps.antiAliasing = static_cast<AntiAliasing>(aa);
        }
        if (ps.antiAliasing == AntiAliasing::Taa) {
            ImGui::SliderFloat("history feedback", &ps.taa.feedback, 0.f, 0.98f, "%.2f");
            ImGui::SliderFloat("clip gamma", &ps.taa.clipGamma, 0.5f, 3.f, "%.2f sigma");
            int samples = static_cast<int>(ps.taa.jitterSamples);
            if (ImGui::SliderInt("jitter samples", &samples, 1, 32)) ps.taa.jitterSamples = static_cast<u32>(samples);
            if (ImGui::Button("reset history")) post_->resetHistory();
        }
        guiLensEffects(ps);
        int tm = static_cast<int>(ps.tonemapper);
        if (ImGui::Combo("tonemapper", &tm, kTonemappers, IM_ARRAYSIZE(kTonemappers))) {
            ps.tonemapper = static_cast<Tonemapper>(tm);
        }
        ImGui::Checkbox("dither", &ps.dither);
        ImGui::SameLine();
        ImGui::Checkbox("false color (stops from middle grey)", &falseColor_);

        ExposureSettings& e = ps.exposure;
        int mode = static_cast<int>(e.mode);
        const char* modes[] = {"manual (camera)", "auto (histogram)"};
        if (ImGui::Combo("exposure", &mode, modes, 2)) e.mode = static_cast<ExposureMode>(mode);
        ImGui::SliderFloat("compensation", &e.compensation, -5.f, 5.f, "%+.1f EV");
        if (e.mode == ExposureMode::Auto) {
            ImGui::DragFloatRange2("EV100 range", &e.minEv100, &e.maxEv100, 0.1f, -10.f, 20.f, "%.1f", "%.1f");
            ImGui::DragFloatRange2("percentiles", &e.lowPercentile, &e.highPercentile, 0.005f, 0.f, 1.f, "%.2f",
                                   "%.2f");
            ImGui::SliderFloat("speed up", &e.speedBrighter, 0.1f, 10.f, "%.1f /s", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("speed down", &e.speedDarker, 0.1f, 10.f, "%.1f /s", ImGuiSliderFlags_Logarithmic);
        }
        const PostStats& st = post_->stats();
        if (st.valid) {
            ImGui::Text("EV100 %.2f  |  average %.4g cd/m2", st.ev100, st.averageLuminance);
            std::array<f32, PostProcess::kHistogramBins> bins{};
            f32 peak = 1.f;
            for (u32 i = 1; i < bins.size(); ++i) { // bin 0 (below range) would dwarf the rest
                bins[i] = static_cast<f32>(st.histogram[i]);
                peak = std::max(peak, bins[i]);
            }
            const PostProcessConfig& pc = post_->config();
            const std::string label =
                std::format("log2 luminance {:.0f} .. {:.0f}", pc.histogramMinLog2, pc.histogramMaxLog2);
            ImGui::PlotHistogram("##histogram", bins.data(), static_cast<int>(bins.size()), 0, label.c_str(), 0.f,
                                 peak, ImVec2(-1, 60));
        }
    }

    void guiLensEffects(PostSettings& ps) {
        if (ImGui::TreeNode("Depth of field")) {
            ImGui::Checkbox("enabled##dof", &ps.depthOfField.enabled);
            int focus = static_cast<int>(ps.depthOfField.focus);
            const char* modes[] = {"manual (camera focus distance)", "auto (screen point)"};
            if (ImGui::Combo("focus", &focus, modes, 2)) ps.depthOfField.focus = static_cast<FocusMode>(focus);
            if (ps.depthOfField.focus == FocusMode::Auto) {
                ImGui::SliderFloat2("focus point", &ps.depthOfField.focusPoint.x, 0.f, 1.f, "%.2f");
                ImGui::SliderFloat("focus speed", &ps.depthOfField.focusSpeed, 0.5f, 30.f, "%.1f /s",
                                   ImGuiSliderFlags_Logarithmic);
            }
            ImGui::SliderFloat("max blur radius", &ps.depthOfField.maxCocRadius, 1.f, 48.f, "%.0f px");
            if (post_->stats().valid) ImGui::Text("focused at %.2f m", post_->stats().focusDistance);
            ImGui::TextDisabled("Aperture, focal length and focus distance are on the camera.");
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("Motion blur")) {
            ImGui::Checkbox("enabled##mb", &ps.motionBlur.enabled);
            ImGui::SliderFloat("shutter scale", &ps.motionBlur.shutterScale, 0.f, 4.f, "%.2f x");
            ImGui::SliderFloat("max radius", &ps.motionBlur.maxRadius, 4.f, 96.f, "%.0f px");
            int samples = static_cast<int>(ps.motionBlur.samples);
            if (ImGui::SliderInt("samples", &samples, 2, 32)) ps.motionBlur.samples = static_cast<u32>(samples);
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("Bloom")) {
            ImGui::Checkbox("enabled##bloom", &ps.bloom.enabled);
            ImGui::SliderFloat("intensity", &ps.bloom.intensity, 0.f, 0.3f, "%.3f");
            ImGui::SliderFloat("filter radius", &ps.bloom.filterRadius, 0.5f, 3.f, "%.2f texels");
            int levels = static_cast<int>(ps.bloom.levels);
            if (ImGui::SliderInt("levels", &levels, 1, 10)) ps.bloom.levels = static_cast<u32>(levels);
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("Lens flare")) {
            LensFlareSettings& lf = ps.lensFlare;
            ImGui::Checkbox("enabled##flare", &lf.enabled);
            ImGui::SliderFloat("ghosts", &lf.ghostIntensity, 0.f, 0.01f, "%.5f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("halo", &lf.haloIntensity, 0.f, 0.01f, "%.5f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("halo radius", &lf.haloRadius, 0.1f, 1.f, "%.2f");
            ImGui::SliderFloat("chromatic aberration", &lf.chromaticAberration, 0.f, 0.2f, "%.3f");
            ImGui::SliderFloat("lens dirt", &lf.dirtIntensity, 0.f, 4.f, "%.2f");
            ImGui::SliderFloat("dirt threshold", &lf.dirtThreshold, 0.f, 8.f, "%.2f");
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("Color quantization")) {
            ColorQuantizationSettings& q = ps.quantization;
            int mode = static_cast<int>(q.mode);
            if (ImGui::Combo("mode##quantize", &mode, kQuantizeModes, IM_ARRAYSIZE(kQuantizeModes))) {
                q.mode = static_cast<QuantizeMode>(mode);
                if (q.mode == QuantizeMode::Palette && q.palette.empty()) q.palette = palette_;
            }
            if (q.mode == QuantizeMode::Levels) {
                int levels[3] = {static_cast<int>(q.levels.r), static_cast<int>(q.levels.g), static_cast<int>(q.levels.b)};
                if (ImGui::SliderInt3("levels (R, G, B)", levels, 2, 64)) {
                    q.levels = glm::uvec3(levels[0], levels[1], levels[2]);
                }
                ImGui::TextDisabled("%u colors", q.levels.r * q.levels.g * q.levels.b);
            } else if (q.mode == QuantizeMode::Palette) {
                ImGui::Text("%zu colors", q.palette.size());
                for (usize i = 0; i < q.palette.size(); ++i) {
                    if (i % 16 != 0) ImGui::SameLine(0.f, 2.f);
                    const glm::vec3& c = q.palette[i];
                    ImGui::ColorButton(("##pal" + std::to_string(i)).c_str(), ImVec4(c.r, c.g, c.b, 1.f),
                                       ImGuiColorEditFlags_NoTooltip, ImVec2(12.f, 12.f));
                }
                static constexpr const char* kMetrics[] = {"Oklab (perceptual)", "sRGB"};
                int metric = static_cast<int>(q.metric);
                if (ImGui::Combo("nearest color in", &metric, kMetrics, 2)) q.metric = static_cast<PaletteMetric>(metric);
                ImGui::SliderFloat("spread", &q.paletteSpread, 0.f, 1.f, q.paletteSpread <= 0.f ? "auto" : "%.2f");
            }
            int dither = static_cast<int>(q.dither);
            if (ImGui::Combo("dither", &dither, kDitherNames, IM_ARRAYSIZE(kDitherNames))) {
                q.dither = static_cast<DitherPattern>(dither);
            }
            if (q.dither == DitherPattern::Bayer) {
                static constexpr const char* kSizes[] = {"2x2", "4x4", "8x8"};
                int size = q.bayerSize >= 8 ? 2 : q.bayerSize >= 4 ? 1 : 0;
                if (ImGui::Combo("matrix", &size, kSizes, 3)) q.bayerSize = 2u << size;
            }
            if (q.dither != DitherPattern::None) {
                ImGui::SliderFloat("dither strength", &q.ditherStrength, 0.f, 2.f, "%.2f");
            }
            if (q.dither == DitherPattern::VoidAndCluster) ImGui::Checkbox("animate", &q.animateDither);
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("Oklab grading")) {
            OklabGradingSettings& g = ps.oklab;
            ImGui::Checkbox("enabled##oklab", &g.enabled);
            ImGui::SliderFloat("lightness", &g.lightness, 0.5f, 1.5f, "%.3f");
            ImGui::SliderFloat("contrast##oklab", &g.contrast, 0.5f, 2.f, "%.3f");
            ImGui::SliderFloat("pivot", &g.pivot, 0.1f, 1.f, "%.3f");
            ImGui::SliderFloat("chroma", &g.chroma, 0.f, 2.f, "%.3f");
            ImGui::SliderFloat("vibrance", &g.vibrance, -1.f, 2.f, "%.3f");
            ImGui::SliderFloat("hue shift", &g.hueShift, -180.f, 180.f, "%.1f deg");
            ImGui::SliderFloat2("tint (a, b)", &g.tint.x, -0.1f, 0.1f, "%.3f");
            ImGui::SliderFloat2("shadows (a, b)", &g.shadowTint.x, -0.1f, 0.1f, "%.3f");
            ImGui::SliderFloat2("highlights (a, b)", &g.highlightTint.x, -0.1f, 0.1f, "%.3f");
            ImGui::Checkbox("gamut mapping", &g.gamutMapping);
            if (ImGui::Button("reset##oklab")) g = OklabGradingSettings{.enabled = g.enabled};
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("Diffraction spikes")) {
            DiffractionSpikeSettings& sp = ps.spikes;
            ImGui::Checkbox("enabled##spikes", &sp.enabled);
            int points = static_cast<int>(sp.points);
            if (ImGui::SliderInt("points", &points, 2, 8)) sp.points = static_cast<u32>(points & ~1);
            ImGui::SliderFloat("intensity##spikes", &sp.intensity, 0.f, 0.05f, "%.4f", ImGuiSliderFlags_Logarithmic);
            ImGui::Checkbox("scale with aperture", &sp.scaleWithAperture);
            ImGui::SliderFloat("length##spikes", &sp.length, 0.01f, 0.4f, "%.3f");
            ImGui::SliderAngle("rotation", &sp.rotation, -90.f, 90.f);
            ImGui::SliderFloat("chromatic spread", &sp.chromaticSpread, 0.f, 0.5f, "%.2f");
            ImGui::TreePop();
        }
    }

    /// Returns true if the camera was edited.
    static bool editCamera(Camera& c) {
        bool changed = false;
        int proj = static_cast<int>(c.projection);
        const char* projections[] = {"perspective", "orthographic"};
        if (ImGui::Combo("projection", &proj, projections, 2)) {
            c.projection = static_cast<Projection>(proj);
            changed = true;
        }
        if (c.projection == Projection::Perspective) {
            changed |= ImGui::SliderAngle("fov", &c.fovY, 10.f, 150.f, "%.0f deg");
        } else {
            changed |= ImGui::DragFloat("height", &c.orthoHeight, 0.1f, 0.01f, 10000.f, "%.2f m");
        }
        changed |= ImGui::DragFloat("near", &c.zNear, 0.001f, 0.001f, 100.f, "%.3f m");
        changed |= ImGui::DragFloat("far", &c.zFar, 1.f, 0.f, 100000.f, c.zFar <= 0.f ? "infinite" : "%.1f m");
        if (c.projection == Projection::Perspective) {
            f32 mm = c.focalLength() * 1000.f;
            if (ImGui::SliderFloat("focal length", &mm, 8.f, 400.f, "%.0f mm", ImGuiSliderFlags_Logarithmic)) {
                c.setFocalLength(mm / 1000.f);
                changed = true;
            }
        }
        ImGui::SeparatorText("Exposure");
        static bool aperturePriority = true;
        f32 aperture = c.aperture;
        if (ImGui::SliderFloat("aperture", &aperture, 1.f, 32.f, "f/%.1f", ImGuiSliderFlags_Logarithmic)) {
            if (aperturePriority) setApertureKeepExposure(c, aperture);
            else c.aperture = aperture;
            changed = true;
        }
        ImGui::SameLine();
        ImGui::Checkbox("keep EV", &aperturePriority);
        ImGui::SetItemTooltip("Aperture priority: the shutter speed follows the aperture so the exposure stays the same.");
        f32 denominator = 1.f / std::max(c.shutterSpeed, 1e-6f);
        if (ImGui::SliderFloat("shutter", &denominator, 1.f / 30.f, 8000.f, "1/%.0f s", ImGuiSliderFlags_Logarithmic)) {
            c.shutterSpeed = 1.f / denominator;
            changed = true;
        }
        changed |= ImGui::SliderFloat("ISO", &c.iso, 50.f, 102400.f, "%.0f", ImGuiSliderFlags_Logarithmic);
        ImGui::Text("EV100 %.2f", c.ev100());
        if (c.projection == Projection::Perspective) {
            ImGui::SeparatorText("Lens");
            changed |= ImGui::SliderFloat("focus distance", &c.focusDistance, 0.1f, 1000.f, "%.2f m",
                                          ImGuiSliderFlags_Logarithmic);
            ImGui::TextDisabled("aperture %.1f mm wide", c.focalLength() / std::max(c.aperture, 0.1f) * 1000.f);
        }
        return changed;
    }

    void guiCameras() {
        if (!ImGui::CollapsingHeader("Cameras", ImGuiTreeNodeFlags_DefaultOpen)) return;
        const Entity active = scene_->activeCamera();
        for (Entity cam : scene_->cameras()) {
            ImGui::PushID(static_cast<int>(entt::to_integral(cam)));
            if (ImGui::RadioButton(scene_->name(cam).c_str(), cam == active)) scene_->setActiveCamera(cam);
            ImGui::PopID();
        }
        ImGui::Text("pos %.2f %.2f %.2f  |  speed %.1f m/s (wheel)", fly_.position.x, fly_.position.y, fly_.position.z,
                    fly_.speed);
        if (scene_->valid(active)) {
            Camera c = scene_->registry().get<Camera>(active);
            if (editCamera(c)) scene_->patch<Camera>(active, [&](Camera& dst) { dst = c; });
        }
        if (ImGui::Button("add camera here")) {
            const Entity cam = scene_->createCamera("camera " + std::to_string(++cameraCounter_),
                                                    activeCameraComponent(), Transform::fromMatrix(fly_.worldMatrix()));
            scene_->setActiveCamera(cam);
        }
        ImGui::SameLine();
        if (ImGui::Button("next (C)")) cycleCamera();
        ImGui::SameLine();
        ImGui::BeginDisabled(scene_->cameras().size() < 2);
        if (ImGui::Button("delete active")) scene_->destroyEntity(active);
        ImGui::EndDisabled();
    }

    /// Returns true if the light was edited.
    static bool editLight(Light& l) {
        bool changed = false;
        int type = static_cast<int>(l.type);
        if (ImGui::Combo("type", &type, kLightTypes, 3)) {
            l.type = static_cast<LightType>(type);
            changed = true;
        }
        changed |= ImGui::ColorEdit3("color", &l.color.x);
        changed |= ImGui::DragFloat("intensity", &l.intensity, 0.05f, 0.f, 200000.f,
                                    l.type == LightType::Directional ? "%.2f lux" : "%.2f cd",
                                    ImGuiSliderFlags_Logarithmic);
        if (l.type != LightType::Directional) {
            changed |= ImGui::DragFloat("range", &l.range, 0.05f, 0.f, 1000.f, l.range <= 0.f ? "auto" : "%.2f m");
        }
        if (l.type == LightType::Spot) {
            changed |= ImGui::SliderAngle("outer cone", &l.outerConeAngle, 1.f, 89.f, "%.0f deg");
            changed |= ImGui::SliderAngle("inner cone", &l.innerConeAngle, 0.f, glm::degrees(l.outerConeAngle),
                                          "%.0f deg");
        }
        changed |= ImGui::Checkbox("cast shadows", &l.castShadows);
        if (l.type != LightType::Directional) {
            changed |= ImGui::DragFloat("source radius", &l.sourceRadius, 0.001f, 0.f, 1.f,
                                        l.sourceRadius <= 0.f ? "not drawn" : "%.3f m");
        }
        return changed;
    }

    void guiLighting() {
        if (!ImGui::CollapsingHeader("Lighting and sky", ImGuiTreeNodeFlags_DefaultOpen)) return;
        const GpuSceneStats st = gpu_->stats();
        ImGui::Text("%u lights, %u in view, %u shadow maps (%u point cubes, %u shadow draws)", st.lights,
                    st.visibleLights, st.shadowMaps, st.pointShadowMaps, st.shadowDraws);
        ImGui::Text("shadow views: %u of %u drawn, in %u more only what moves", st.shadowViewsDrawn, st.shadowViews,
                    st.shadowViewsSplit);
        if (ImGui::Button("+ point (L)")) addLightAtView(LightType::Point);
        ImGui::SameLine();
        if (ImGui::Button("+ spot")) addLightAtView(LightType::Spot);
        ImGui::SameLine();
        if (ImGui::Button("+ directional")) addLightAtView(LightType::Directional);
        if (ImGui::Button("+ 256 random point lights")) addRandomLights(256);
        ImGui::SameLine();
        ImGui::BeginDisabled(!scene_->valid(randomLights_));
        if (ImGui::Button("remove random")) scene_->destroyEntity(randomLights_);
        ImGui::EndDisabled();

        if (scene_->valid(sun_) && scene_->registry().all_of<Light>(sun_)) {
            ImGui::SeparatorText("Sun");
            ImGui::PushID("sun");
            bool aim = ImGui::SliderFloat("azimuth", &sunAzimuth_, -180.f, 180.f, "%.0f deg");
            aim |= ImGui::SliderFloat("elevation", &sunElevation_, -10.f, 90.f, "%.0f deg");
            if (aim) aimSun();
            Light sun = scene_->registry().get<Light>(sun_);
            if (editLight(sun)) scene_->setLight(sun_, sun);
            ImGui::PopID();
            ImGui::PushID("moon");
            bool shown = scene_->valid(moon_);
            f32 lux = shown ? scene_->registry().get<Light>(moon_).intensity : 0.25f;
            bool changed = ImGui::Checkbox("moon", &shown);
            if (shown) {
                changed |= ImGui::SliderFloat("azimuth", &moonAzimuth_, -180.f, 180.f, "%.0f deg");
                changed |= ImGui::SliderFloat("elevation", &moonElevation_, -10.f, 90.f, "%.0f deg");
                changed |= ImGui::SliderFloat("light", &lux, 0.01f, 10000.f, "%.2f lux", ImGuiSliderFlags_Logarithmic);
                ImGui::SliderFloat("size", &scene_->settings.environment.moonDiskAngle, 0.003f, 0.05f, "%.4f rad");
            }
            if (changed) setMoon(moonAzimuth_, moonElevation_, shown ? lux : 0.f);
            ImGui::PopID();
            ImGui::SliderFloat("a day takes (0 = stop)", &options_.day, 0.f, 600.f, "%.0f s", ImGuiSliderFlags_Logarithmic);
        } else {
            ImGui::TextDisabled("No sun: select a directional light and press 'use as sun'.");
        }

        SceneEnvironment& env = scene_->settings.environment;
        ImGui::SeparatorText("Sky and ambient");
        int sky = static_cast<int>(env.sky);
        const char* skies[] = {"none (clear color)", "procedural", "texture"};
        if (ImGui::Combo("sky", &sky, skies, 3)) env.sky = static_cast<SkyMode>(sky);
        if (env.sky == SkyMode::Texture && !env.skyTexture.valid()) {
            ImGui::TextDisabled("Drop an .hdr or .ktx2 panorama on the window (or use --sky).");
        }
        ImGui::SliderFloat("sky intensity", &env.skyIntensity, 0.001f, 100000.f, "%.4g cd/m2",
                           ImGuiSliderFlags_Logarithmic);
        ImGui::ColorEdit3("zenith", &env.zenithColor.x);
        ImGui::ColorEdit3("horizon", &env.horizonColor.x);
        ImGui::ColorEdit3("ground", &env.groundColor.x);
        ImGui::SliderAngle("sun disk", &env.sunDiskAngle, 0.f, 5.f, "%.2f deg");
        ImGui::SliderFloat("emissive", &env.emissiveLuminance, 0.1f, 100000.f, "%.4g cd/m2 per unit",
                           ImGuiSliderFlags_Logarithmic);
        int ambient = static_cast<int>(env.ambient);
        const char* ambients[] = {"image-based (sky)", "hemisphere"};
        if (ImGui::Combo("ambient light", &ambient, ambients, 2)) env.ambient = static_cast<AmbientMode>(ambient);
        if (env.ambient == AmbientMode::Environment) {
            ImGui::SliderFloat("environment", &env.environmentIntensity, 0.f, 4.f, "x %.2f");
            const GpuSceneStats gst = gpu_->stats();
            if (gst.environmentLighting) {
                ImGui::TextDisabled("Maps refiltered %u times (on sky color or texture changes).", gst.environmentUpdates);
            } else {
                ImGui::TextDisabled("No sky: using the hemisphere below.");
            }
        }
        if (env.ambient == AmbientMode::Hemisphere || env.sky == SkyMode::None) {
            ImGui::SliderFloat("ambient", &env.ambientIntensity, 0.001f, 100000.f, "%.4g cd/m2",
                               ImGuiSliderFlags_Logarithmic);
            ImGui::ColorEdit3("ambient sky", &env.ambientSkyColor.x);
            ImGui::ColorEdit3("ambient ground", &env.ambientGroundColor.x);
        }

        ShadowSettings& sh = scene_->settings.shadows;
        ImGui::SeparatorText("Shadows");
        ImGui::Checkbox("enabled", &sh.enabled);
        ImGui::SameLine();
        ImGui::Checkbox("keep while nothing moves", &sh.reuse);
        ImGui::Checkbox("draw moving casters apart", &sh.splitMoving);
        ImGui::SliderFloat("cascade margin", &sh.cascadeMargin, 0.f, 0.5f, "%.2f");
        ImGui::Checkbox("far cascades take turns", &sh.staggerCascades);
        ImGui::SliderFloat("sun step", &sh.sunStepDegrees, 0.f, 1.f, "%.2f deg");
        ImGui::SliderFloat("distance", &sh.distance, 5.f, 500.f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        int cascades = static_cast<int>(sh.cascadeCount);
        if (ImGui::SliderInt("cascades", &cascades, 1, 4)) sh.cascadeCount = static_cast<u32>(cascades);
        ImGui::SliderFloat("split lambda", &sh.splitLambda, 0.f, 1.f);
        ImGui::SliderFloat("normal bias", &sh.normalBias, 0.f, 4.f, "%.2f texels");
        ImGui::SliderFloat("filter radius", &sh.filterRadius, 0.f, 4.f, "%.2f texels");
        ImGui::SliderFloat("cascade fade", &sh.cascadeFade, 0.f, 0.5f);
        ImGui::SliderFloat("skip casters under", &sh.minCasterTexels, 0.f, 16.f, "%.1f texels");

        VolumetricFogSettings& fog = scene_->settings.fog;
        ImGui::SeparatorText("Volumetric fog");
        ImGui::PushID("fog");
        ImGui::Checkbox("enabled", &fog.enabled);
        ImGui::SameLine();
        ImGui::Checkbox("shadows", &fog.shadows);
        ImGui::SameLine();
        ImGui::Checkbox("local lights", &fog.localLights);
        ImGui::SliderFloat("density", &fog.density, 0.f, 1.f, "%.4f /m", ImGuiSliderFlags_Logarithmic);
        ImGui::TextDisabled("visibility about %.0f m at the base height", 3.f / std::max(fog.density, 1e-5f));
        ImGui::SliderFloat("base height", &fog.baseHeight, -50.f, 50.f, "%.1f m");
        ImGui::SliderFloat("height falloff", &fog.heightFalloff, 0.f, 2.f, "%.3f /m", ImGuiSliderFlags_Logarithmic);
        ImGui::ColorEdit3("albedo", &fog.albedo.x);
        ImGui::SliderFloat("anisotropy", &fog.anisotropy, -0.95f, 0.95f);
        ImGui::SliderFloat("ambient scale", &fog.ambientScale, 0.f, 4.f);
        ImGui::SliderFloat("range", &fog.range, 5.f, 500.f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("max distance", &fog.maxDistance, 10.f, 100000.f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("temporal blend", &fog.temporalBlend, 0.f, 0.98f);
        ImGui::Checkbox("skip hidden fog", &fog.skipHidden);
        const GpuSceneStats gst = gpu_->stats();
        ImGui::Text("%u fog volumes, %u in range", gst.fogVolumes, gst.visibleFogVolumes);
        ImGui::SameLine();
        if (ImGui::SmallButton("+ fog volume")) addFogVolume(false);
        ImGui::PopID();

        TransparencySettings& tr = scene_->settings.transparency;
        ImGui::SeparatorText("Transparency");
        ImGui::Checkbox("order independent", &tr.orderIndependent);
        ImGui::SameLine();
        ImGui::Checkbox("refraction", &tr.refraction);

        SubsurfaceSettings& ss = scene_->settings.subsurface;
        ImGui::SeparatorText("Subsurface scattering");
        ImGui::Checkbox("subsurface", &ss.enabled);
        ImGui::SameLine();
        int sssSamples = static_cast<int>(ss.samples);
        if (ImGui::SliderInt("samples", &sssSamples, 4, 128)) ss.samples = static_cast<u32>(sssSamples);

        ReflectionSettings& rfs = scene_->settings.reflections;
        ImGui::SeparatorText("Screen-space reflections");
        ImGui::Checkbox("reflections", &rfs.enabled);
        ImGui::SameLine();
        ImGui::Checkbox("half resolution", &rfs.halfResolution);
        ImGui::SameLine();
        ImGui::Checkbox("temporal##reflections", &rfs.temporal);
        int reflectionSteps = static_cast<int>(rfs.steps);
        if (ImGui::SliderInt("steps##reflections", &reflectionSteps, 8, 256)) rfs.steps = static_cast<u32>(reflectionSteps);
        ImGui::SliderFloat("max roughness", &rfs.maxRoughness, 0.05f, 1.f, "%.2f");
        ImGui::SliderFloat("thickness (m)", &rfs.thickness, 0.f, 2.f, "%.2f");
        ImGui::SliderFloat("feedback##reflections", &rfs.feedback, 0.f, 0.98f, "%.2f");
        if (gpu_->rayTracingSupported()) {
            ImGui::Checkbox("ray traced##reflections", &rfs.rayTraced);
            ImGui::SameLine();
            ImGui::Checkbox("reuse the screen", &rfs.reuseScreen);
            ImGui::SameLine();
            ImGui::Checkbox("vegetation##reflections", &rfs.vegetation);
            ImGui::SliderFloat("ray roughness", &rfs.rayRoughness, 0.f, 1.f, "%.2f");
            int bounces = static_cast<int>(rfs.bounces), shadowRays = static_cast<int>(rfs.shadowRays);
            if (ImGui::SliderInt("bounces", &bounces, 1, 8)) rfs.bounces = static_cast<u32>(bounces);
            if (ImGui::SliderInt("shadow rays per hit", &shadowRays, 0, 15)) rfs.shadowRays = static_cast<u32>(shadowRays);
        }
        if (mirrors_) mirrors_->gui();

        ImGui::SeparatorText("Reflection probes");
        ReflectionProbeSettings& rps = scene_->settings.probes;
        ImGui::Checkbox("enabled##probes", &rps.enabled);
        ImGui::SameLine();
        ImGui::Checkbox("recapture on sky change", &rps.recaptureOnSkyChange);
        int captures = static_cast<int>(rps.capturesPerFrame);
        if (ImGui::SliderInt("captures per frame", &captures, 0, 4)) rps.capturesPerFrame = static_cast<u32>(captures);
        if (ImGui::Button("capture all")) gpu_->captureReflectionProbes();
        ImGui::SameLine();
        if (!scene_->valid(probeRoom_) && ImGui::Button("add probe room")) createProbeRoom();
        if (ImGui::Button("add probe here")) {
            selected_ = scene_->createReflectionProbe("reflection probe", ReflectionProbe{},
                                                      Transform{.position = fly_.position, .scale = glm::vec3(6.f)});
        }

        ImGui::SeparatorText("Global illumination");
        if (gpu_->globalIlluminationSupported()) {
            GlobalIlluminationSettings& gis = scene_->settings.globalIllumination;
            ImGui::Checkbox("ray-traced probes", &gis.enabled);
            ImGui::SameLine();
            ImGui::Checkbox("show probes", &gis.showProbes);
            ImGui::Checkbox("occlude sky reflections", &gis.specularOcclusion);
            ImGui::SameLine();
            ImGui::Checkbox("vegetation blocks light", &gis.vegetation);
            ImGui::Checkbox("half-resolution lookup", &gis.halfResolution);
            ImGui::SliderFloat("intensity##gi", &gis.intensity, 0.f, 4.f, "%.2f");
            ImGui::SliderFloat("probe spacing (m)", &gis.spacing, 0.25f, 4.f, "%.2f");
            auto slider = [](const char* label, u32& value, int lo, int hi) {
                int v = static_cast<int>(value);
                if (ImGui::SliderInt(label, &v, lo, hi)) value = static_cast<u32>(v);
            };
            slider("grids", gis.cascades, 1, 6);
            slider("grids per frame", gis.cascadesPerFrame, 1, 6);
            slider("rays per probe", gis.raysPerProbe, 32, 512);
            ImGui::SliderFloat("hysteresis", &gis.hysteresis, 0.f, 0.995f, "%.3f");
        } else {
            ImGui::TextDisabled("needs a GPU with ray queries");
        }

        ImGui::SeparatorText("Custom shaders");
        bool custom = customShaders_;
        if (ImGui::Checkbox("app shaders", &custom)) setCustomShaders(custom);
        ImGui::SameLine();
        ImGui::TextDisabled("surface: %s", gpu_->surfaceShader().c_str());
        ImGui::SliderFloat("outline", &outlineStrength_, 0.f, 1.f, "%.2f");
        ImGui::SliderFloat("fringe", &fringeStrength_, 0.f, 4.f, "%.2f");
        ImGui::SliderFloat("vignette", &vignetteStrength_, 0.f, 1.f, "%.2f");

        CausticSettings& cs = scene_->settings.caustics;
        ImGui::SeparatorText("Caustics");
        ImGui::Checkbox("caustics", &cs.enabled);
        ImGui::SameLine();
        ImGui::Checkbox("shafts in fog", &cs.volumetric);
        ImGui::SliderFloat("caustic distance", &cs.distance, 2.f, 200.f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("caustic depth", &cs.depthRange, 0.5f, 50.f, "%.1f m", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("caustic intensity", &cs.intensity, 0.f, 4.f);
        const f32 extent = gpu_->stats().causticExtent;
        if (extent > 0.f) {
            ImGui::Text("region %.1f m across", extent);
        } else {
            ImGui::TextDisabled("inactive (no sun or no transmissive surface in range)");
        }

        SunShaftSettings& shafts = scene_->settings.sunShafts;
        ImGui::SeparatorText("Sun shafts");
        ImGui::Checkbox("sun shafts", &shafts.enabled);
        ImGui::SameLine();
        ImGui::TextDisabled(gpu_->stats().sunShafts ? "(drawn)" : "(sun behind, below the horizon or off screen)");
        ImGui::SliderFloat("haze", &shafts.intensity, 0.f, 0.2f, "%.3f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("haze anisotropy", &shafts.anisotropy, 0.f, 0.95f);
        ImGui::SliderFloat("shaft length", &shafts.length, 0.1f, 1.f);
        int samples = static_cast<int>(shafts.samples);
        if (ImGui::SliderInt("shaft samples", &samples, 4, 32)) shafts.samples = static_cast<u32>(samples);
    }

    void guiClouds() {
        if (!ImGui::CollapsingHeader("Clouds")) return;
        CloudSettings& c = scene_->settings.clouds;
        ImGui::Checkbox("clouds", &c.enabled);
        ImGui::SameLine();
        const glm::uvec2 size = gpu_->stats().cloudSize;
        ImGui::TextDisabled("%u layers, %u x %u", gpu_->stats().cloudLayers, size.x, size.y);
        for (u32 i = 0; i < kCloudSkyCount; ++i) {
            if (i % 5 != 0) ImGui::SameLine();
            if (ImGui::SmallButton(kSkies[i].data())) {
                // The new weather over a few seconds, with the quality as it is.
                cloudsFrom_ = c;
                cloudsTo_ = CloudSettings::sky(static_cast<CloudSky>(i));
                for (u32 CloudSettings::* m : {&CloudSettings::resolutionDivisor, &CloudSettings::steps, &CloudSettings::lightSteps}) cloudsTo_.*m = c.*m;
                cloudsTo_.interleaved = c.interleaved;
                cloudsTo_.stepGrowth = c.stepGrowth;
                cloudsTo_.response = c.response;
                cloudsTo_.timeScale = c.timeScale;
                cloudChange_ = 0.f;
            }
        }
        ImGui::SliderFloat("change takes", &cloudChangeTime_, 0.f, 30.f, "%.0f s");
        const char* qualities[] = {"low", "medium", "high", "cinematic"};
        for (int q = 0; q < 4; ++q) {
            if (q > 0) ImGui::SameLine();
            if (ImGui::SmallButton(qualities[q])) c.setQuality(static_cast<CloudQuality>(q));
        }
        ImGui::SliderFloat("time-lapse", &c.timeScale, 0.f, 200.f, "%.0f x", ImGuiSliderFlags_Logarithmic);
        ImGui::Checkbox("shadows", &c.shadows);
        ImGui::SameLine();
        ImGui::Checkbox("in the ambient light", &c.lightEnvironment);
        ImGui::SliderFloat("shadow strength", &c.shadowStrength, 0.f, 1.f);
        ImGui::Text("%.0f %% of the sunlight gets through", static_cast<f64>(100.f * gpu_->stats().cloudSunlight));
        ImGui::SliderFloat("haze distance", &c.hazeDistance, 5000.f, 200000.f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("sunlight in clouds", &c.sunScale, 0.f, 2.f);
        ImGui::SliderFloat("sky light in clouds", &c.ambientScale, 0.f, 2.f);
        ImGui::SliderFloat("silver lining", &c.anisotropy, 0.f, 0.95f);
        for (usize i = 0; i < c.layers.size(); ++i) {
            CloudLayer& l = c.layers[i];
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::TreeNode("layer")) {
                ImGui::SliderFloat("coverage", &l.coverage, 0.f, 1.f);
                ImGui::SliderFloat("variation", &l.variation, 0.f, 1.f);
                ImGui::SliderFloat("base", &l.base, 0.f, 8000.f, "%.0f m");
                ImGui::SliderFloat("thickness", &l.thickness, 50.f, 12000.f, "%.0f m", ImGuiSliderFlags_Logarithmic);
                ImGui::SliderFloat("size", &l.size, 200.f, 20000.f, "%.0f m", ImGuiSliderFlags_Logarithmic);
                ImGui::SliderFloat("density", &l.density, 0.001f, 0.2f, "%.4f 1/m", ImGuiSliderFlags_Logarithmic);
                ImGui::SliderFloat("relief", &l.relief, 0.f, 1.f);
                ImGui::SliderFloat("bottom fade", &l.bottomFade, 0.01f, 1.f);
                ImGui::SliderFloat("top fade", &l.topFade, 0.01f, 1.f);
                ImGui::SliderFloat("softness", &l.softness, 0.05f, 1.f);
                ImGui::SliderFloat("billows", &l.billows, 0.f, 1.f);
                ImGui::SliderFloat("detail", &l.detail, 0.f, 1.f);
                ImGui::SliderFloat("wisps", &l.wisps, 0.f, 1.f);
                ImGui::SliderFloat("anvil", &l.anvil, 0.f, 1.f);
                ImGui::SliderFloat("rain", &l.rain, 0.f, 1.f);
                ImGui::SliderFloat("lean", &l.lean, 0.f, 5000.f, "%.0f m");
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
        for (usize i = 0; i < c.sheets.size(); ++i) {
            CloudSheet& s = c.sheets[i];
            ImGui::PushID(static_cast<int>(i) + 100);
            if (ImGui::TreeNode("high sheet")) {
                ImGui::SliderFloat("coverage", &s.coverage, 0.f, 1.f);
                ImGui::SliderFloat("thickness", &s.thickness, 0.f, 3.f);
                ImGui::SliderFloat("height", &s.height, 3000.f, 14000.f, "%.0f m");
                ImGui::SliderFloat("size", &s.size, 1000.f, 50000.f, "%.0f m", ImGuiSliderFlags_Logarithmic);
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }

    /// The river and the tap.
    void guiSound() {
        if (!ImGui::CollapsingHeader("Sound")) return;
        Audio* a = audio();
        if (!a) {
            ImGui::TextUnformatted("off (--no-audio)");
            return;
        }
        const AudioStats s = a->stats();
        ImGui::Text("%s, %u Hz", s.device.empty() ? "no device" : s.device.c_str(), s.sampleRate);
        ImGui::Text("%u voices, %u sounds, %.1f MB", s.voices, s.sounds, static_cast<f64>(s.soundBytes) / 1e6);
        soundPeaks_ = glm::max(glm::vec2(s.peakLeft, s.peakRight), soundPeaks_ * 0.9f);
        ImGui::ProgressBar(soundPeaks_.x, ImVec2(-1.f, 6.f), "");
        ImGui::ProgressBar(soundPeaks_.y, ImVec2(-1.f, 6.f), "");
        if (s.limiterGain < 0.99f) ImGui::Text("limiter: %.1f dB", static_cast<f64>(gainToDecibels(s.limiterGain)));
        f32 v = a->masterVolume();
        if (ImGui::SliderFloat("master", &v, 0.f, 1.5f)) a->setMasterVolume(v);
        for (u32 i = 0; i < kAudioBusCount; ++i) {
            const auto bus = static_cast<AudioBus>(i);
            const std::string name(toString(bus));
            ImGui::PushID(static_cast<int>(i));
            bool paused = a->busPaused(bus);
            if (ImGui::Checkbox("##paused", &paused)) a->setBusPaused(bus, paused);
            ImGui::SetItemTooltip("pause");
            ImGui::SameLine();
            f32 b = a->busVolume(bus);
            if (ImGui::SliderFloat(name.c_str(), &b, 0.f, 1.5f)) a->setBusVolume(bus, b);
            ImGui::PopID();
        }
        ImGui::SeparatorText("world");
        static constexpr std::pair<const char*, ReverbSettings (*)()> kSpaces[] = {
            {"none", &ReverbSettings::none},           {"room", &ReverbSettings::room},   {"bathroom", &ReverbSettings::bathroom},
            {"hall", &ReverbSettings::hall},           {"cathedral", &ReverbSettings::cathedral}, {"cave", &ReverbSettings::cave},
            {"tunnel", &ReverbSettings::tunnel},       {"forest", &ReverbSettings::forest}};
        ReverbSettings& rv = scene_->settings.reverb;
        if (ImGui::BeginCombo("space", "preset")) {
            for (const auto& [name, preset] : kSpaces) {
                if (ImGui::Selectable(name, rv == preset())) rv = preset();
            }
            ImGui::EndCombo();
        }
        ImGui::SliderFloat("echo level", &rv.level, 0.f, 1.f);
        ImGui::SliderFloat("echo decay (s)", &rv.decay, 0.1f, 10.f, "%.2f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("echo damping", &rv.damping, 0.f, 1.f);
        ImGui::SliderFloat("echo pre-delay (s)", &rv.preDelay, 0.f, 0.2f, "%.3f");
        f32 w = a->underwater();
        if (ImGui::SliderFloat("underwater", &w, 0.f, 1.f)) a->setUnderwater(w);
        f32 dop = a->doppler();
        if (ImGui::SliderFloat("Doppler", &dop, 0.f, 4.f)) a->setDoppler(dop);
        f32 air = a->airAbsorption();
        if (ImGui::SliderFloat("air absorption", &air, 0.f, 4.f)) a->setAirAbsorption(air);
        ImGui::SeparatorText("the engine's sounds");
        guiWorldSounds();
        ImGui::SeparatorText("sounds");
        if (!chimeSound_.valid() && ImGui::Button("humming ball and music")) startSounds();
        if (chimeSound_.valid()) {
            if (ImGui::Button("chime")) a->play(chimeSound_, {.bus = AudioBus::Interface, .pitchVariation = 0.1f});
            ImGui::SameLine();
            if (ImGui::Button("chime at the origin")) a->play(chimeSound_, {.position = glm::vec3(0.f, 1.f, 0.f), .minDistance = 2.f});
            if (scene_->valid(hummer_)) {
                bool on = scene_->registry().get<SoundSource>(hummer_).playing;
                if (ImGui::Checkbox("hum", &on)) scene_->patch<SoundSource>(hummer_, [on](SoundSource& h) { h.playing = on; });
            }
            if (scene_->valid(hummer_)) {
                const f32 behind = a->occlusion(scene_->registry().get<SoundSource>(hummer_).voice);
                ImGui::Text("the ball is %s", behind > 0.5f ? "behind the wall" : "in the open");
            }
            bool music = a->playing(musicVoice_);
            if (ImGui::Checkbox("music", &music)) {
                if (music) playMusic();
                else a->stop(musicVoice_, 1.5f);
            }
        }
        static char path[512] = "";
        static bool stream = false, loop = false;
        ImGui::InputTextWithHint("##file", "sound file", path, sizeof(path));
        ImGui::SameLine();
        if (ImGui::Button("play")) {
            a->destroy(fileSound_);
            if (auto f = a->load(std::filesystem::path(path), {.stream = stream})) {
                fileSound_ = *f;
                a->play(fileSound_, {.bus = AudioBus::Music, .loop = loop});
            } else {
                log::error("{}", f.error().message);
            }
        }
        ImGui::Checkbox("stream", &stream);
        ImGui::SameLine();
        ImGui::Checkbox("loop##file", &loop);
    }

    /// The engine's own sounds: water, wind and steps.
    void startWorldSounds() {
        if (!audio() || worldSounds_) return;
        const auto begin = std::chrono::steady_clock::now();
        auto w = WorldSounds::create(*audio());
        if (!w) {
            log::error("World sounds: {}", w.error().message);
            return;
        }
        worldSounds_ = std::move(*w);
        log::info("World sounds made in {:.0f} ms", std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - begin).count());
    }

    /// After the water's passes.
    void playWorldSounds(const SceneView& view, f32 dt) {
        WorldSounds& w = *worldSounds_;
        if (water_) w.from(*water_, scene_->worldMatrix(waterSurface_));
        if (river_) w.from(*river_, scene_->worldMatrix(riverSurface_));
        if (sink_) w.from(*sink_, glm::translate(glm::mat4(1.f), kFaucetPosition));
        if (pool_) w.from(*pool_, glm::translate(glm::mat4(1.f), kPoolPosition));
        if (riverFall_) w.from(*riverFall_);
        if (tap_) w.from(*tap_);
        if (ocean_) w.from(*ocean_);
        w.wind(view.wind, view.time);
        if (yard_) yard_->walk(w);
        if (course_) course_->sound(w, static_cast<f32>(time().interpolationAlpha));
        if (cameraSteps_ >= 0) { // the camera walks: its feet are 1.7 m below
            const glm::vec3 eye = scene_->worldPosition(scene_->activeCamera());
            w.walk(0, {.position = eye - glm::vec3(0.f, 1.7f, 0.f), .surface = static_cast<StepSurface>(cameraSteps_)});
        }
        w.update(dt);
        const AudioStats heard = audio()->stats();
        soundPeak_ = glm::max(soundPeak_, glm::vec2(heard.peakLeft, heard.peakRight));
    }

    void guiWorldSounds() {
        if (!worldSounds_) {
            if (ImGui::Button("water, wind and steps")) startWorldSounds();
            return;
        }
        WorldSounds& w = *worldSounds_;
        const WorldSoundStats& s = w.stats();
        ImGui::Text("%u loops; %u splashes, %u breakers, %u steps; gust %.2f", s.loops, s.splashes, s.breakers, s.steps, static_cast<f64>(s.gust));
        ImGui::SliderFloat("splashes", &w.settings.splashes, 0.f, 2.f);
        ImGui::SliderFloat("streams", &w.settings.water, 0.f, 2.f);
        ImGui::SliderFloat("sea", &w.settings.sea, 0.f, 2.f);
        ImGui::SliderFloat("wind##sound", &w.settings.wind, 0.f, 2.f);
        ImGui::SliderFloat("leaves", &w.settings.leaves, 0.f, 1.f);
        ImGui::SliderFloat("shelter", &w.settings.shelter, 0.f, 1.f);
        ImGui::SliderFloat("footsteps", &w.settings.footsteps, 0.f, 2.f);
        ImGui::SliderFloat("engines", &w.settings.engines, 0.f, 2.f);
        ImGui::SliderFloat("tires", &w.settings.tires, 0.f, 2.f);
        const std::string on(cameraSteps_ < 0 ? "nothing" : toString(static_cast<StepSurface>(cameraSteps_)));
        if (ImGui::BeginCombo("the camera walks on", on.c_str())) {
            if (ImGui::Selectable("nothing", cameraSteps_ < 0)) cameraSteps_ = -1;
            for (int i = 0; i < static_cast<int>(kStepSurfaceCount); ++i) {
                if (ImGui::Selectable(std::string(toString(static_cast<StepSurface>(i))).c_str(), cameraSteps_ == i)) cameraSteps_ = i;
            }
            ImGui::EndCombo();
        }
        if (ImGui::TreeNode("listen to each")) {
            for (u32 i = 0; i < kNaturalSoundCount; ++i) {
                const auto kind = static_cast<NaturalSound>(i);
                if (ImGui::Button(std::string(toString(kind)).c_str())) {
                    const auto sounds = w.sounds(kind);
                    audio()->stop(auditioned_, 0.2f);
                    if (!sounds.empty()) auditioned_ = audio()->play(sounds[auditions_++ % sounds.size()], {.bus = AudioBus::Interface, .volume = 0.8f});
                }
                if (i % 4 != 3 && i + 1 < kNaturalSoundCount) ImGui::SameLine();
            }
            ImGui::TreePop();
        }
    }

    /// --sounds: a humming ball that circles the scene, and music.
    void startSounds() {
        Audio* a = audio();
        if (!a || chimeSound_.valid()) return;
        const auto make = [a](const SoundData& data, const char* name) { return a->create(data, name).value_or(SoundHandle{}); };
        chimeSound_ = make(sandbox::makeChime(), "chime");
        humSound_ = make(sandbox::makeHum(), "hum");
        musicSound_ = make(sandbox::makeMusic(), "music");
        hummer_ = scene_->createSoundSource("hummer", {.sound = humSound_, .minDistance = 1.5f, .maxDistance = 40.f},
                                            Transform{.position = {5.f, 1.6f, 0.f}, .scale = glm::vec3(0.2f)});
        if (auto m = gpu_->createMaterial({.name = "hummer", .baseColorFactor = {0.8f, 0.3f, 0.05f, 1.f}, .roughnessFactor = 0.4f})) {
            scene_->setMesh(hummer_, ballMesh(), *m);
        }
        // A wall that the ball passes behind.
        soundWall_ = scene_->createEntity("sound wall", kNullEntity, Transform{.position = {0.f, 1.5f, 3.6f}, .scale = {4.f, 3.f, 0.3f}});
        if (auto m = gpu_->createMaterial({.name = "sound wall", .baseColorFactor = {0.45f, 0.42f, 0.4f, 1.f}, .roughnessFactor = 0.9f})) {
            if (const MeshHandle box = boxMesh(); box.valid()) scene_->setMesh(soundWall_, box, *m);
        }
        a->setOcclusionQuery([this](const glm::vec3& sound, const glm::vec3& ears) {
            if (!scene_->valid(soundWall_)) return 0.f;
            // A real game casts a ray in its physics here.
            const glm::mat4 toWall = glm::inverse(scene_->worldMatrix(soundWall_));
            const glm::vec3 from = toWall * glm::vec4(ears, 1.f), to = toWall * glm::vec4(sound, 1.f);
            f32 enter = 0.f, leave = 1.f;
            for (int i = 0; i < 3; ++i) {
                const f32 along = to[i] - from[i];
                if (std::abs(along) < 1e-6f) {
                    if (std::abs(from[i]) > 0.5f) return 0.f;
                    continue;
                }
                const f32 t0 = (-0.5f - from[i]) / along, t1 = (0.5f - from[i]) / along;
                enter = std::max(enter, std::min(t0, t1));
                leave = std::min(leave, std::max(t0, t1));
            }
            return enter < leave ? 0.8f : 0.f;
        });
        playMusic();
    }

    void playMusic() { musicVoice_ = audio()->play(musicSound_, {.bus = AudioBus::Music, .volume = 0.6f, .loop = true, .fadeIn = 2.f}); }

    void guiFlowingWater() {
        if (!ImGui::CollapsingHeader("Flowing water")) return;
        if (!river_ && ImGui::Button("create river")) createRiver();
        if (!tap_ && ImGui::Button("create faucet")) createFaucet();
        if (!pool_ && ImGui::Button("create wading pool")) createPool();
        if (spray_) {
            WaterSpraySettings& ss = spray_->settings;
            ImGui::SeparatorText("spray");
            ImGui::Text("%u bursts, %u drops", spray_->stats().bursts, spray_->stats().drops);
            ImGui::SliderFloat("amount##spray", &ss.amount, 0.f, 3.f, "%.2f");
            ImGui::SliderFloat("mist##spray", &ss.mist, 0.f, 3.f, "%.2f");
            ImGui::SliderFloat("drop size (m)", &ss.dropSize, 0.001f, 0.03f, "%.4f");
            ImGui::SliderFloat("height##spray", &ss.height, 0.f, 2.f, "%.2f");
        }
        const auto controls = [](const char* id, WaterStream& stream, f32 fastest) {
            WaterStreamSettings& s = stream.settings;
            ImGui::PushID(id);
            ImGui::SeparatorText(id);
            ImGui::Checkbox("running", &s.running);
            ImGui::SliderFloat("speed (m/s)", &s.speed, 0.05f, fastest, "%.2f");
            ImGui::SliderFloat("turbulence", &s.turbulence, 0.f, 1.f, "%.2f");
            ImGui::SliderFloat("aeration", &s.aeration, 0.f, 1.f, "%.2f");
            ImGui::Text("%.3f l/s", stream.flowRate() * 1000.f);
            ImGui::PopID();
        };
        if (riverFall_) controls("waterfall", *riverFall_, 3.f);
        if (tap_) controls("tap", *tap_, 4.f);
        if (river_) {
            ImGui::SeparatorText("river");
            const ShallowWaterStats& st = river_->stats();
            ImGui::Text("%.1f m³, deepest %.2f m, fastest %.2f m/s", st.volume, st.maxDepth, st.maxSpeed);
            ImGui::SliderFloat("foam##river", &river_->settings.foam, 0.f, 3.f, "%.2f");
            ImGui::SliderFloat("foam decay (1/s)", &river_->settings.foamDecay, 0.f, 3.f, "%.2f");
        }
    }

    void guiWater() {
        if (!ImGui::CollapsingHeader("Shallow water")) return;
        if (!water_) {
            static int cells = 128;
            ImGui::SliderInt("cells", &cells, 32, 512);
            if (ImGui::Button("create pond")) createWater(static_cast<u32>(cells), kWaterPondPosition);
            return;
        }
        ShallowWaterSettings& ws = water_->settings;
        const ShallowWaterStats& st = water_->stats();
        ImGui::Text("%ux%u cells of %.1f cm, %.1f x %.1f m", water_->resolution().x, water_->resolution().y,
                    water_->cellSize() * 100.f, water_->size().x, water_->size().y);
        ImGui::Text("%.3f m³, deepest %.2f m, fastest %.2f m/s, %u wet cells", st.volume, st.maxDepth, st.maxSpeed,
                    st.wetCells);
        ImGui::Text("%u substeps of %.2f ms, %.1f s simulated, %+.3f m³ added", st.substeps, st.timeStep * 1000.f,
                    st.simulatedTime, st.addedVolume);
        ImGui::Checkbox("paused##water", &ws.paused);
        ImGui::SliderFloat("time scale##water", &ws.timeScale, 0.f, 4.f, "%.2f");
        ImGui::SliderFloat("friction", &ws.friction, 0.f, 2.f, "%.2f");
        ImGui::SliderFloat("gravity", &ws.gravity, 1.f, 30.f, "%.2f");
        ImGui::SliderFloat("wind drag", &ws.windDrag, 0.f, 100.f, "%.1f", ImGuiSliderFlags_Logarithmic);
        if (const Material* m = gpu_->material(water_->surfaceMaterial())) {
            Material edited = *m;
            if (ImGui::SliderFloat("wind ripples", &edited.windRipples, 0.f, 3.f, "%.2f"))
                gpu_->updateMaterial(water_->surfaceMaterial(), edited);
        }
        bool open = ws.boundary == ShallowWaterBoundary::Open;
        if (ImGui::Checkbox("open edges", &open))
            ws.boundary = open ? ShallowWaterBoundary::Open : ShallowWaterBoundary::Wall;
        static f32 springRate = 0.02f;
        if (ImGui::SliderFloat("spring (m³/s)", &springRate, -0.1f, 0.3f, "%.3f")) {
            const f32 half = 0.5f * water_->size().x;
            water_->updateSource(waterSpring_, {.position = {-0.6f * half, 0.6f * half}, .radius = 0.4f, .rate = springRate});
        }
        ImGui::Checkbox("rain", &waterRain_);
        if (ImGui::Button("splash")) {
            waterRng_ = waterRng_ * 1664525u + 1013904223u;
            const f32 a = static_cast<f32>(waterRng_ >> 8) / static_cast<f32>(1u << 24) * 6.2831853f;
            water_->addWater(glm::vec2(std::cos(a), std::sin(a)) * 1.5f, 0.4f, 0.15f);
        }
        ImGui::SameLine();
        if (ImGui::Button("dam break")) (void)water_->setDepth(waterStartDepth_);
        ImGui::SameLine();
        if (ImGui::Button("remove pond")) destroyWater();
    }

    void guiOcean() {
        if (!ImGui::CollapsingHeader("Wind and ocean")) return;
        Wind& wind = scene_->settings.wind;
        ImGui::SliderFloat("wind speed (m/s)", &wind.speed, 0.f, 30.f, "%.1f");
        ImGui::SliderFloat("wind direction", &wind.direction, -180.f, 180.f, "%.0f deg");
        ImGui::SliderFloat("gusts", &wind.gustStrength, 0.f, 1.f);
        ImGui::SliderFloat("gust size (m)", &wind.gustSize, 2.f, 100.f, "%.0f");
        ImGui::SliderFloat("turbulence", &wind.turbulence, 0.f, 1.f);
        ImGui::SliderFloat("sway detail (m)", &wind.detailDistance, 0.f, 200.f, "%.0f (0 = everywhere)");
        if (!scene_->valid(meadow_) && ImGui::Button("add meadow")) createMeadow();
        if (!ocean_) {
            static int resolution = 256;
            ImGui::SliderInt("cascade texels", &resolution, 64, 512);
            if (ImGui::Button("create ocean")) createOcean(std::bit_ceil(static_cast<u32>(resolution)));
            return;
        }
        OceanSettings& os = ocean_->settings;
        const OceanStats& st = ocean_->stats();
        ImGui::Text("%u cascades of %u texels, %.1f s", ocean_->desc().cascadeCount, ocean_->desc().resolution,
                    st.time);
        ImGui::Text("sea wind %.1f m/s: Hs %.2f m, peak %.1f m / %.1f s", glm::length(st.wind), st.significantHeight,
                    st.peakWavelength, st.peakPeriod);
        ImGui::Checkbox("paused##ocean", &os.paused);
        ImGui::SliderFloat("time scale##ocean", &os.timeScale, 0.f, 4.f, "%.2f");
        ImGui::SliderFloat("wind response (s)", &os.windResponse, 0.f, 20.f, "%.1f");
        f32 fetchKm = os.fetch / 1000.f;
        if (ImGui::SliderFloat("fetch (km)", &fetchKm, 0.1f, 1000.f, "%.1f", ImGuiSliderFlags_Logarithmic))
            os.fetch = std::max(fetchKm, 0.1f) * 1000.f;
        ImGui::SliderFloat("depth (m)", &os.depth, 1.f, 1000.f, "%.0f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("amplitude", &os.amplitude, 0.f, 3.f, "%.2f");
        ImGui::SliderFloat("choppiness", &os.choppiness, 0.f, 2.f, "%.2f");
        ImGui::SliderFloat("swell", &os.swell, 0.f, 2.f, "%.2f");
        ImGui::SliderFloat("peak enhancement", &os.peakEnhancement, 1.f, 7.f, "%.1f");
        ImGui::SliderFloat("foam threshold", &os.foamThreshold, 0.f, 1.5f, "%.2f");
        ImGui::SliderFloat("foam decay", &os.foamDecay, 0.05f, 5.f, "%.2f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("foam intensity", &os.foamIntensity, 0.f, 2.f, "%.2f");
        ImGui::ColorEdit3("foam color", &os.foamColor.x);
        ImGui::SliderFloat3("absorption (1/m)", &os.absorption.x, 0.f, 1.f, "%.3f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat3("scattering (1/m)", &os.scattering.x, 0.f, 0.2f, "%.4f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("crest glow", &os.crestGlow, 0.f, 3.f, "%.2f");
        f32 level = ocean_->level();
        if (ImGui::SliderFloat("sea level", &level, -20.f, 5.f, "%.2f m")) ocean_->setLevel(level);
        if (!ocean_->hasSeabed()) {
            if (ImGui::Button("add shore")) createShore();
        } else if (ImGui::TreeNode("shore")) {
            OceanShoreSettings& ss = os.shore;
            ImGui::Text("waves %.2f m high, from %.1f m of water", st.shoreWaveHeight, st.shoreDepth);
            ImGui::SliderFloat("wave height", &ss.waveHeight, 0.f, 3.f, "%.2f");
            ImGui::SliderFloat("from depth (m)", &ss.depth, 0.f, 20.f, "%.1f (0 = auto)");
            ImGui::SliderFloat("run-up", &ss.runup, 0.f, 3.f, "%.2f");
            ImGui::SliderFloat("variation", &ss.variation, 0.f, 1.5f, "%.2f");
            ImGui::SliderFloat("lee exposure", &ss.leeExposure, 0.f, 1.f, "%.2f");
            ImGui::SliderFloat("foam##shore", &ss.foamIntensity, 0.f, 2.f, "%.2f");
            ImGui::SliderFloat("foam decay##shore", &ss.foamDecay, 0.05f, 3.f, "%.2f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("foam cells (m)", &ss.foamScale, 0.1f, 3.f, "%.2f");
            if (ImGui::Button("remove shore")) destroyShore();
            ImGui::TreePop();
        }
        if (ImGui::Button("remove ocean")) destroyOcean();
    }

    void guiScene() {
        if (!ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) return;
        const GpuSceneStats st = gpu_->stats();
        ImGui::Text("%zu entities, %u instances (%u draw records), %u meshes, %u materials, %u textures",
                    scene_->entityCount(), st.instances, st.drawRecords, st.meshes, st.materials, st.textures);
        ImGui::Text("geometry: %.2f / %.2f M vertices, %.2f / %.2f M indices",
                    static_cast<f64>(st.verticesUsed) / 1e6, static_cast<f64>(st.vertexCapacity) / 1e6,
                    static_cast<f64>(st.indicesUsed) / 1e6, static_cast<f64>(st.indexCapacity) / 1e6);
        ImGui::Text("geometry memory: %.1f of %.1f MiB used, %s", static_cast<f64>(st.geometryBytesUsed) / (1024.0 * 1024.0),
                    static_cast<f64>(st.geometryBytes) / (1024.0 * 1024.0), st.sparseGeometry ? "in blocks" : "copied to grow");
        ImGui::Text("textures: %.1f MiB, %u block-compressed (KTX2 -> %s)",
                    static_cast<f64>(st.textureBytes) / (1024.0 * 1024.0), st.compressedTextures,
                    textureCompressionName(textureCompression()));
        ImGui::Text("GPU culling: %u of %u draws visible", st.totalVisibleDraws, st.drawRecords);
        if (st.clusters > 0)
            ImGui::Text("clusters: %u of %u drawn (%u meshes); %.2f M triangles, shadows %.2f M", st.clustersDrawn, st.clustersTested,
                        st.clusteredMeshes, static_cast<f64>(st.trianglesDrawn) / 1e6, static_cast<f64>(st.shadowTriangles) / 1e6);
        if (st.occlusionLastFrame) ImGui::Text("occlusion culling: %u hidden draws left out, %u drawn late", st.occludedDraws, st.lateDraws);
        ImGui::Text("skinning: %u skinned instances, %u posed last frame (%.1f k vertices)", st.skinnedInstances,
                    st.skinnedLastFrame, static_cast<f64>(st.skinnedVertices) / 1e3);
        ImGui::Text("morph targets: %.2f MiB, %u blended last frame", static_cast<f64>(st.morphBytes) / (1024.0 * 1024.0),
                    st.morphTargetsLastFrame);
        ImGui::Checkbox("animate the tentacle (joints, swell) and the blob (morph targets)", &sway_);
        animationGui();
        ImGui::Text("subsurface: %u draws, pass %s", st.subsurfaceDraws, st.subsurfaceLastFrame ? "ran" : "skipped");
        ImGui::Text("depth prepass: opaque %s, masked %s", st.opaquePrepassLastFrame ? "ran" : "skipped",
                    st.maskedPrepassLastFrame ? "ran" : "skipped");
        ImGui::Text("hair: %u draws, %u of strands", st.hairDraws, st.strandDraws);
        if (st.reflectionsLastFrame) {
            ImGui::Text("reflections: %s at %ux%u, %u pyramid levels", st.rayTracedReflections ? "ray traced" : "traced", st.reflectionSize.x, st.reflectionSize.y,
                        st.reflectionLevels);
        } else {
            ImGui::TextUnformatted("reflections: off");
        }
        ImGui::Text("reflection probes: %u (%u captured, %u blended), %u captures (%u last frame)", st.reflectionProbes,
                    st.readyReflectionProbes, st.visibleReflectionProbes, st.probeCaptures, st.probeCapturesLastFrame);
        if (st.globalIllumination) {
            ImGui::Text("global illumination: %u of %u probes lit, %.2f M rays, %u lights", st.giProbesLit, st.giProbesUpdated,
                        static_cast<f64>(st.giRays) / 1e6, st.giLights);
            ImGui::Text("ray tracing: %u instances of %u meshes (%u waiting), %.1f MB", st.rayInstances, st.rayGeometries,
                        st.rayPending, static_cast<f64>(st.rayBytes) / 1048576.0);
        }
        if (ImGui::TreeNode("per bucket")) {
            for (u32 b = 0; b < GpuScene::kBucketCount; ++b) ImGui::Text("%-16s %u", kBuckets[b], st.visibleDraws[b]);
            ImGui::TreePop();
        }

        ImGui::SeparatorText("Models");
        ImGui::TextDisabled("Drop a .gltf / .glb on the window to load it.");
        for (usize i = 0; i < models_.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            const ModelInfo* info = gpu_->model(models_[i].handle);
            ImGui::Text("%s: %zu copies, %zu triangles, %zu lights, %zu cameras", models_[i].name.c_str(),
                        models_[i].roots.size(), info ? info->triangles : 0, models_[i].lightCount,
                        models_[i].cameraCount);
            if (ImGui::SmallButton("+ 8x8 grid")) placeGrid(models_[i], 8);
            ImGui::SameLine();
            if (ImGui::SmallButton("remove")) {
                removeModel(i);
                ImGui::PopID();
                break;
            }
            ImGui::PopID();
        }
        if (!pending_.empty()) ImGui::Text("loading %zu model(s)...", pending_.size());
    }

    void outlinerNode(Entity e) {
        const std::vector<Entity> kids(scene_->children(e).begin(), scene_->children(e).end());
        ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth;
        if (kids.empty()) flags |= ImGuiTreeNodeFlags_Leaf;
        if (e == selected_) flags |= ImGuiTreeNodeFlags_Selected;
        const auto& reg = scene_->registry();
        const char* tag = reg.all_of<Camera>(e) ? "  [camera]"
                          : reg.all_of<Light>(e) ? "  [light]"
                          : reg.all_of<MeshRenderer>(e) ? "  [mesh]" : "";
        const std::string& name = scene_->name(e);
        const bool open = ImGui::TreeNodeEx(reinterpret_cast<void*>(static_cast<uintptr_t>(entt::to_integral(e))),
                                            flags, "%s%s", name.empty() ? "(unnamed)" : name.c_str(), tag);
        if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) selected_ = e;
        // Drag an entity onto another to re-parent it (onto the empty area: make it a root).
        if (ImGui::BeginDragDropSource()) {
            ImGui::SetDragDropPayload("iroha.entity", &e, sizeof(Entity));
            ImGui::Text("%s", name.c_str());
            ImGui::EndDragDropSource();
        }
        if (ImGui::BeginDragDropTarget()) {
            if (const ImGuiPayload* p = ImGui::AcceptDragDropPayload("iroha.entity")) {
                pendingReparent_ = {*static_cast<const Entity*>(p->Data), e};
            }
            ImGui::EndDragDropTarget();
        }
        if (open) {
            for (Entity c : kids) outlinerNode(c);
            ImGui::TreePop();
        }
    }

    void guiOutliner() {
        ImGui::BeginChild("tree", ImVec2(0, ImGui::GetContentRegionAvail().y * 0.45f), ImGuiChildFlags_Borders);
        for (Entity root : scene_->roots()) outlinerNode(root);
        ImGui::Dummy(ImGui::GetContentRegionAvail());
        if (ImGui::BeginDragDropTarget()) {
            if (const ImGuiPayload* p = ImGui::AcceptDragDropPayload("iroha.entity")) {
                pendingReparent_ = {*static_cast<const Entity*>(p->Data), kNullEntity};
            }
            ImGui::EndDragDropTarget();
        }
        ImGui::EndChild();
        if (pendingReparent_) {
            scene_->setParent(pendingReparent_->first, pendingReparent_->second);
            pendingReparent_.reset();
        }
        if (ImGui::Button("+ empty")) selected_ = scene_->createEntity("entity", scene_->valid(selected_) ? selected_ : kNullEntity);
        ImGui::SameLine();
        ImGui::TextDisabled("drag to re-parent");

        if (!scene_->valid(selected_)) return;
        const Entity e = selected_;
        ImGui::SeparatorText("Inspector");
        char name[128];
        std::snprintf(name, sizeof(name), "%s", scene_->name(e).c_str());
        if (ImGui::InputText("name", name, sizeof(name))) scene_->setName(e, name);
        const Entity parent = scene_->parent(e);
        ImGui::Text("parent: %s", parent == kNullEntity ? "(root)" : scene_->name(parent).c_str());
        if (parent != kNullEntity) {
            ImGui::SameLine();
            if (ImGui::SmallButton("make root")) scene_->setParent(e, kNullEntity);
        }

        Transform t = scene_->transform(e);
        bool moved = ImGui::DragFloat3("position", &t.position.x, 0.02f);
        if (eulerEntity_ != e || eulerQuat_ != t.rotation) {
            eulerDegrees_ = glm::degrees(Transform::toEuler(t.rotation));
            eulerEntity_ = e;
        }
        if (ImGui::DragFloat3("rotation", &eulerDegrees_.x, 0.5f, -360.f, 360.f, "%.1f deg")) {
            t.rotation = Transform::fromEuler(glm::radians(eulerDegrees_));
            moved = true;
        }
        moved |= ImGui::DragFloat3("scale", &t.scale.x, 0.01f);
        if (moved) scene_->setTransform(e, t);
        eulerQuat_ = scene_->transform(e).rotation;
        const glm::vec3 wp = scene_->worldPosition(e);
        ImGui::TextDisabled("world position %.2f %.2f %.2f", wp.x, wp.y, wp.z);

        auto& reg = scene_->registry();
        if (const MeshRenderer* mr = reg.try_get<MeshRenderer>(e)) {
            ImGui::SeparatorText("Mesh renderer");
            bool visible = mr->visible;
            bool shadows = mr->castShadows;
            if (ImGui::Checkbox("visible", &visible)) scene_->patch<MeshRenderer>(e, [&](MeshRenderer& m) { m.visible = visible; });
            ImGui::SameLine();
            if (ImGui::Checkbox("cast shadows##mesh", &shadows)) {
                scene_->patch<MeshRenderer>(e, [&](MeshRenderer& m) { m.castShadows = shadows; });
            }
            const Material* mat = gpu_->material(mr->material.valid() ? mr->material : gpu_->defaultMaterial());
            ImGui::TextDisabled("material: %s", mat ? mat->name.c_str() : "?");
        }
        if (reg.all_of<Light>(e)) {
            ImGui::SeparatorText("Light");
            Light l = reg.get<Light>(e);
            if (editLight(l)) scene_->setLight(e, l);
            if (l.type == LightType::Directional && e != sun_) {
                if (ImGui::Button("use as sun")) sun_ = e;
                ImGui::SameLine();
            }
            if (ImGui::Button("remove light")) scene_->removeLight(e);
        } else if (ImGui::Button("add light component")) {
            scene_->setLight(e, Light{});
        }
        if (reg.all_of<FogVolume>(e)) {
            ImGui::SeparatorText("Fog volume");
            FogVolume f = reg.get<FogVolume>(e);
            bool changed = false;
            int shape = static_cast<int>(f.shape);
            const char* shapes[] = {"box", "ellipsoid"};
            if (ImGui::Combo("shape", &shape, shapes, 2)) {
                f.shape = static_cast<FogVolumeShape>(shape);
                changed = true;
            }
            changed |= ImGui::Checkbox("visible##fog", &f.visible);
            changed |= ImGui::SliderFloat("density##fog", &f.density, 0.f, 20.f, "%.3f /m", ImGuiSliderFlags_Logarithmic);
            changed |= ImGui::ColorEdit3("albedo##fog", &f.albedo.x);
            changed |= ImGui::ColorEdit3("emission##fog", &f.emission.x, ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float);
            changed |= ImGui::SliderFloat("edge fade", &f.edgeFade, 0.f, 1.f);
            ImGui::TextDisabled("size = the entity's scale (meters)");
            if (changed) scene_->setFogVolume(e, f);
            if (ImGui::Button("remove fog volume")) scene_->removeFogVolume(e);
        } else if (ImGui::Button("add fog volume component")) {
            scene_->setFogVolume(e, FogVolume{});
        }
        if (reg.all_of<Camera>(e)) {
            ImGui::SeparatorText("Camera");
            Camera c = reg.get<Camera>(e);
            if (editCamera(c)) scene_->patch<Camera>(e, [&](Camera& dst) { dst = c; });
            ImGui::BeginDisabled(scene_->activeCamera() == e);
            if (ImGui::Button("make active")) scene_->setActiveCamera(e);
            ImGui::EndDisabled();
        }
        ImGui::Separator();
        if (ImGui::Button("delete entity (and children)")) {
            if (e == sun_) sun_ = kNullEntity;
            scene_->destroyEntity(e);
            selected_ = kNullEntity;
        }
    }

    void guiMaterials() {
        if (!ImGui::CollapsingHeader("Material editor")) return;
        const std::vector<MaterialHandle> mats = gpu_->materials();
        if (mats.empty()) return;
        selectedMaterial_ = std::min(selectedMaterial_, mats.size() - 1);
        const Material* current = gpu_->material(mats[selectedMaterial_]);
        if (ImGui::BeginCombo("material", current ? current->name.c_str() : "?")) {
            for (usize i = 0; i < mats.size(); ++i) {
                const Material* m = gpu_->material(mats[i]);
                ImGui::PushID(static_cast<int>(i));
                if (m && ImGui::Selectable(m->name.empty() ? "(unnamed)" : m->name.c_str(), i == selectedMaterial_)) {
                    selectedMaterial_ = i;
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        if (!current) return;
        Material m = *current;
        bool changed = ImGui::ColorEdit4("base color", &m.baseColorFactor.x);
        changed |= ImGui::SliderFloat("metallic", &m.metallicFactor, 0.f, 1.f);
        changed |= ImGui::SliderFloat("roughness", &m.roughnessFactor, 0.f, 1.f);
        changed |= ImGui::SliderFloat("normal scale", &m.normalScale, 0.f, 2.f);
        changed |= ImGui::SliderFloat("occlusion", &m.occlusionStrength, 0.f, 1.f);
        changed |= ImGui::ColorEdit3("emissive", &m.emissiveFactor.x);
        changed |= ImGui::SliderFloat("emissive strength", &m.emissiveStrength, 0.f, 20.f);
        int alpha = static_cast<int>(m.alphaMode);
        const char* modes[] = {"opaque", "mask", "blend"};
        if (ImGui::Combo("alpha mode", &alpha, modes, 3)) {
            m.alphaMode = static_cast<AlphaMode>(alpha);
            changed = true;
        }
        changed |= ImGui::SliderFloat("alpha cutoff", &m.alphaCutoff, 0.f, 1.f);
        changed |= ImGui::Checkbox("double sided", &m.doubleSided);
        ImGui::SameLine();
        changed |= ImGui::Checkbox("unlit", &m.unlit);
        ImGui::SeparatorText("transmission");
        changed |= ImGui::SliderFloat("transmission", &m.transmissionFactor, 0.f, 1.f);
        changed |= ImGui::SliderFloat("ior", &m.ior, 1.f, 2.5f);
        changed |= ImGui::SliderFloat("thickness", &m.thicknessFactor, 0.f, 2.f, "%.3f");
        changed |= ImGui::ColorEdit3("attenuation color", &m.attenuationColor.x);
        changed |= ImGui::SliderFloat("attenuation distance", &m.attenuationDistance, 0.f, 10.f, "%.2f m (0 = none)");
        changed |= ImGui::SliderFloat("dispersion", &m.dispersion, 0.f, 5.f, "%.2f (20 / Abbe)");
        ImGui::SeparatorText("subsurface");
        changed |= ImGui::SliderFloat("subsurface", &m.subsurface, 0.f, 1.f);
        changed |= ImGui::DragFloat3("scatter distance", &m.subsurfaceRadius.x, 0.0005f, 0.f, 0.5f, "%.4f");
        changed |= ImGui::SliderFloat("diffuse transmission", &m.diffuseTransmission, 0.f, 1.f);
        changed |= ImGui::ColorEdit3("transmission color", &m.diffuseTransmissionColor.x);
        ImGui::SeparatorText("sheen");
        changed |= ImGui::ColorEdit3("sheen color", &m.sheenColor.x);
        changed |= ImGui::SliderFloat("sheen roughness", &m.sheenRoughness, 0.f, 1.f);
        ImGui::SeparatorText("clear coat");
        changed |= ImGui::SliderFloat("clear coat", &m.clearcoat, 0.f, 1.f);
        changed |= ImGui::SliderFloat("coat roughness", &m.clearcoatRoughness, 0.f, 1.f);
        if (m.clearcoatNormalTexture.texture.valid()) {
            changed |= ImGui::SliderFloat("coat normal scale", &m.clearcoatNormalScale, 0.f, 2.f);
        }
        ImGui::SeparatorText("anisotropy and hair");
        changed |= ImGui::SliderFloat("anisotropy", &m.anisotropyStrength, 0.f, 1.f);
        changed |= ImGui::SliderAngle("direction", &m.anisotropyRotation, -180.f, 180.f);
        changed |= ImGui::Checkbox("hair", &m.hair);
        changed |= ImGui::SliderFloat("cuticle shift", &m.hairShift, -0.2f, 0.2f, "%.3f rad");
        changed |= ImGui::SliderFloat("scatter", &m.hairScatter, 0.f, 1.f);
        changed |= ImGui::SliderFloat("hair specular", &m.hairSpecular, 0.f, 2.f);
        ImGui::SeparatorText("wind");
        changed |= ImGui::SliderFloat("bend", &m.windBend, 0.f, 1.f);
        changed |= ImGui::SliderFloat("flutter", &m.windFlutter, 0.f, 0.1f, "%.3f");
        changed |= ImGui::SliderFloat("sway frequency", &m.windFrequency, 0.05f, 4.f, "%.2f Hz");
        changed |= ImGui::SliderFloat("bend height", &m.windHeight, 0.f, 10.f, "%.2f (0 = bounds)");
        int group = static_cast<int>(m.windGroup);
        if (ImGui::InputInt("vertices per stem", &group)) {
            m.windGroup = static_cast<u32>(std::max(group, 0));
            changed = true;
        }
        changed |= ImGui::Checkbox("one gust for the whole plant", &m.windWhole);
        ImGui::TextDisabled("textures: %s%s%s%s%s%s%s%s%s%s", m.baseColorTexture.texture.valid() ? "base " : "",
                            m.metallicRoughnessTexture.texture.valid() ? "mr " : "",
                            m.normalTexture.texture.valid() ? "normal " : "",
                            m.occlusionTexture.texture.valid() ? "occlusion " : "",
                            m.emissiveTexture.texture.valid() ? "emissive " : "",
                            m.transmissionTexture.texture.valid() ? "transmission " : "",
                            m.thicknessTexture.texture.valid() ? "thickness " : "",
                            m.sheenColorTexture.texture.valid() || m.sheenRoughnessTexture.texture.valid() ? "sheen "
                                                                                                             : "",
                            m.anisotropyTexture.texture.valid() ? "anisotropy " : "",
                            m.clearcoatTexture.texture.valid() || m.clearcoatRoughnessTexture.texture.valid() ||
                                    m.clearcoatNormalTexture.texture.valid()
                                ? "clear coat"
                                : "");
        if (changed) gpu_->updateMaterial(mats[selectedMaterial_], m);
    }

    void guiShaders() {
        if (!ImGui::CollapsingHeader("Shaders and time")) return;
        Renderer& r = *renderer();
        const auto ps = r.pipelines().stats();
        ImGui::Text("%u pipelines, %u modules", ps.pipelines, ps.modules);
        if (PipelineManager::hotReloadSupported()) {
            ImGui::Text("hot reload %s  |  %u reloads, %u failed", r.pipelines().hotReloadEnabled() ? "on" : "off",
                        ps.reloads, ps.failedReloads);
            if (ImGui::Button("Reload all (F5)")) r.pipelines().reloadAll();
            if (!lastReload_.empty()) ImGui::TextWrapped("last: %s", lastReload_.c_str());
        } else {
            ImGui::TextUnformatted("hot reload not compiled in");
        }
        if (ImGui::Checkbox("paused (P)", &paused_)) setTimeScale(paused_ ? 0.0 : 1.0);
        ImGui::Text("simulated %.1f s", simulatedSeconds_);
    }

    // -- Frame capture --------------------------------------------------------------------

    [[nodiscard]] u64 captureFrame() const {
        const u64 last = config().maxFrames ? config().maxFrames - 1 : 30;
        if (options_.captureFrame > 0) return std::min(options_.captureFrame, last);
        return options_.shadowTest ? last : std::min<u64>(30, last);
    }

    /// --world-offset: move every root entity and the camera, to check precision far from
    /// the world origin (shadows, sky). Content that is not an entity (water, ocean) stays.
    void offsetWorld(const glm::vec3& offset) {
        for (Entity e : scene_->roots()) {
            if (e == editorCamera_ || e == shoreEntity_) continue; // the coast stays with the ocean
            Transform t = scene_->transform(e);
            t.position += offset;
            scene_->setTransform(e, t);
        }
        fly_.setFromTransform(glm::translate(glm::mat4(1.f), offset) * fly_.worldMatrix());
        scene_->setWorldMatrix(editorCamera_, fly_.worldMatrix());
        log::info("World offset ({:.1f}, {:.1f}, {:.1f})", offset.x, offset.y, offset.z);
    }

    /// Self-test: GUI textures up to RendererConfig::guiMaxTextures, then one refused;
    /// removed slots come back once the GPU is done with them.
    void fillTestGuiTextures() {
        Renderer& r = *renderer();
        if (!r.guiEnabled()) {
            auto refused = r.addGuiTexture(VkImageView(VK_NULL_HANDLE));
            check(!refused && refused.error().code == ErrorCode::Unsupported && r.guiTextureCapacity() == 0,
                  "GUI textures refused without the debug UI");
            return;
        }
        auto img = r.device().createImage({.width = 4, .height = 4, .debugName = "test GUI texture"});
        if (!check(img.has_value(), "GUI test image")) return;
        testGuiImage_ = *img;
        std::array<u8, 64> pixels{};
        for (u32 i = 0; i < 64; ++i) pixels[i] = u8(i * 4);
        check(r.device().uploadImage(testGuiImage_, pixels.data(), pixels.size()).has_value(), "GUI test image upload");
        check(!r.addGuiTexture(VkImageView(VK_NULL_HANDLE)), "a GUI texture without a view refused");
        testGuiBaseline_ = r.guiTextureCount();
        const u32 capacity = r.guiTextureCapacity();
        std::vector<GuiTextureId> ids;
        bool added = true;
        while (r.guiTextureCount() < capacity && added) {
            auto id = r.addGuiTexture(testGuiImage_);
            added = id.has_value();
            if (added) ids.push_back(*id);
            else log::error("GUI texture {} refused: {}", ids.size(), id.error().message);
        }
        std::sort(ids.begin(), ids.end());
        check(added && ids.size() == capacity - testGuiBaseline_ &&
                  std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
              "GUI textures up to the limit, each its own id");
        auto over = r.addGuiTexture(testGuiImage_);
        check(!over && over.error().code == ErrorCode::OutOfMemory, "a GUI texture past the limit refused");
        if (!over) log::info("GUI texture past the limit: {}", over.error().message);
        for (GuiTextureId id : ids) r.removeGuiTexture(id);
        check(r.guiTextureCount() == capacity, "removed GUI textures wait for the GPU");
        log::info("GUI texture self-test: {} registered of {}", ids.size() + testGuiBaseline_, capacity);
    }

    void checkTestGuiTextures() {
        Renderer& r = *renderer();
        if (!testGuiImage_.image) return;
        check(r.guiTextureCount() == testGuiBaseline_, "removed GUI textures freed after their frames");
        auto again = r.addGuiTexture(testGuiImage_);
        check(again.has_value(), "a freed GUI texture slot is reused");
        if (again) r.removeGuiTexture(*again);
        r.device().destroyImage(testGuiImage_);
    }

    /// Self-test: screenshots of one frame (whole, a region, a region clipped by the
    /// screen's corner, one off screen, one to a file), and requests to refuse.
    void requestTestScreenshots() {
        Renderer& r = *renderer();
        const VkExtent2D e = r.swapchain().extent();
        testShotScreen_ = {e.width, e.height};
        check(!r.requestScreenshot({.path = "shot.jpg"}), "a screenshot to an unsupported file type refused");
        check(!r.requestScreenshot({}), "a screenshot with no file and no callback refused");
        check(!r.requestScreenshot({.path = "shot.png", .region = ScreenshotRegion{{0, 0}, {0, 8}}}),
              "an empty screenshot region refused");
        auto keep = [](std::optional<Expected<Screenshot>>& slot) {
            slot.reset();
            return [&slot](const Expected<Screenshot>& shot) { slot = shot; };
        };
        testShotFile_ = std::filesystem::temp_directory_path() / "iroha_self_test" / "shot.PNG";
        std::error_code ec;
        std::filesystem::remove(testShotFile_, ec);
        const glm::uvec2 corner = glm::max(testShotScreen_, glm::uvec2(32)) - glm::uvec2(32);
        const bool requested =
            r.requestScreenshot({.onComplete = keep(testShots_[0])}) &&
            r.requestScreenshot({.region = ScreenshotRegion{{10, 20}, {64, 48}}, .onComplete = keep(testShots_[1])}) &&
            r.requestScreenshot({.region = ScreenshotRegion{corner, {100, 100}}, .onComplete = keep(testShots_[2])}) &&
            r.requestScreenshot(
                {.region = ScreenshotRegion{{testShotScreen_.x + 8, 0}, {8, 8}}, .onComplete = keep(testShots_[3])}) &&
            r.requestScreenshot({.path = testShotFile_,
                                 .region = ScreenshotRegion{{0, 0}, {40, 30}},
                                 .onComplete = keep(testShots_[4])});
        check(requested && r.pendingScreenshots() == 5, "screenshots requested");
    }

    void checkTestScreenshots() {
        Renderer& r = *renderer();
        r.flushScreenshots();
        check(r.pendingScreenshots() == 0, "screenshots delivered");
        for (const auto& s : testShots_) {
            if (!check(s.has_value(), "every screenshot reports back")) return;
        }
        const Expected<Screenshot>& full = *testShots_[0];
        if (!check(full.has_value() && full->extent == testShotScreen_ &&
                       full->pixels.size() == usize(testShotScreen_.x) * testShotScreen_.y * 4,
                   "a whole-screen screenshot")) {
            return;
        }
        // The same frame's pixels, wherever the region is.
        auto matches = [&](const Screenshot& part) {
            if (part.frameIndex != full->frameIndex || part.pixels.size() != usize(part.extent.x) * part.extent.y * 4)
                return false;
            for (u32 y = 0; y < part.extent.y; ++y) {
                const u8* a = part.pixels.data() + usize(y) * part.extent.x * 4;
                const u8* b = full->pixels.data() +
                              ((usize(part.offset.y) + y) * testShotScreen_.x + part.offset.x) * 4;
                if (std::memcmp(a, b, usize(part.extent.x) * 4) != 0) return false;
            }
            return true;
        };
        bool varied = false;
        for (usize i = 4; i < full->pixels.size() && !varied; i += 4) varied = full->pixels[i] != full->pixels[0];
        check(varied && full->pixels[3] == 255, "the screenshot shows the frame (opaque, not one color)");
        const Expected<Screenshot>& region = *testShots_[1];
        check(region && region->offset == glm::uvec2(10, 20) && region->extent == glm::uvec2(64, 48) &&
                  matches(*region),
              "a region screenshot is that part of the screen");
        const Expected<Screenshot>& clipped = *testShots_[2];
        check(clipped && clipped->extent == glm::min(testShotScreen_, glm::uvec2(32)) && matches(*clipped),
              "a region past the screen's corner is clipped");
        check(!*testShots_[3], "a region off the screen fails");
        const Expected<Screenshot>& file = *testShots_[4];
        std::error_code ec;
        check(file && file->path == testShotFile_ && std::filesystem::file_size(testShotFile_, ec) > 8 && !ec &&
                  matches(*file),
              "a screenshot written to a new folder");
        std::filesystem::remove_all(testShotFile_.parent_path(), ec);
        log::info("Screenshot self-test: {} x {} screen of frame {}, regions {} x {} and {} x {} (clipped), file {}",
                  full->extent.x, full->extent.y, full->frameIndex, region ? region->extent.x : 0u,
                  region ? region->extent.y : 0u, clipped ? clipped->extent.x : 0u, clipped ? clipped->extent.y : 0u,
                  file ? "written" : "missing");
        for (auto& s : testShots_) s.reset();
    }

    /// --capture: a screenshot of this frame (the engine's, after post-processing and
    /// without the debug UI), logged with the scene's stats once written.
    void requestCapture() {
        captureRequested_ = true;
        auto requested = renderer()->requestScreenshot(
            {.path = options_.capturePath,
             .region = options_.captureRegion,
             .onComplete = [this](const Expected<Screenshot>& shot) {
                 if (!shot) {
                     log::error("Capture failed: {}", shot.error().message);
                     return;
                 }
                 const GpuSceneStats st = gpu_->stats();
                 log::info("Captured frame {} to '{}' ({} x {} at {}, {}; {} of {} draws visible, {} hidden, {} late, {} of {} lights "
                           "in view, {} shadow maps, {} of {} views drawn, {} split, with {} draws)",
                           shot->frameIndex, shot->path.string(), shot->extent.x, shot->extent.y, shot->offset.x,
                           shot->offset.y, st.totalVisibleDraws, st.drawRecords, st.occludedDraws, st.lateDraws, st.visibleLights, st.lights,
                           st.shadowMaps, st.shadowViewsDrawn, st.shadowViews, st.shadowViewsSplit, st.shadowDraws);
             }});
        if (!requested) log::error("Capture refused: {}", requested.error().message);
    }

    /// F12 and the Display panel: a PNG in screenshots/ named by the time, of the whole
    /// screen or of the panel's region.
    void takeScreenshot(bool region) {
        const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
        const std::filesystem::path path =
            std::filesystem::path("screenshots") /
            std::format("iroha-{:%Y%m%d-%H%M%S}-{}.png", now, renderer()->stats().framesRendered);
        ScreenshotRequest request{.path = path};
        if (region) request.region = screenshotRegion_;
        request.onComplete = [this](const Expected<Screenshot>& shot) {
            lastScreenshot_ = shot ? std::format("{} ({} x {})", shot->path.string(), shot->extent.x, shot->extent.y)
                                   : "failed: " + shot.error().message;
            if (shot) log::info("Screenshot written to '{}'", shot->path.string());
            else log::error("Screenshot failed: {}", shot.error().message);
        };
        if (auto requested = renderer()->requestScreenshot(std::move(request)); !requested) {
            lastScreenshot_ = "refused: " + requested.error().message;
            log::error("Screenshot refused: {}", requested.error().message);
        }
    }

    void togglePause() {
        paused_ = !paused_;
        setTimeScale(paused_ ? 0.0 : 1.0);
        log::info("Simulation {}", paused_ ? "paused" : "resumed");
    }

    SandboxOptions options_;
    std::unique_ptr<GpuScene> gpu_;
    std::unique_ptr<Scene> scene_;
    std::vector<LoadedModel> models_;
    std::vector<std::future<Expected<ModelData>>> pending_;
    std::vector<Spinner> spinners_;
    std::vector<Drifter> drifters_;
    std::vector<Swayer> swayers_;
    std::vector<Morpher> morphers_;
    static constexpr glm::vec3 kFacesPosition{0.f, 1.f, 40.f}; ///< --faces: clear of the test scene
    std::vector<Entity> faces_;
    static constexpr glm::vec3 kCharactersPosition{0.f, 0.f, 70.f}; ///< --characters
    struct Character {
        Entity root;
        i32 step;
    };
    std::vector<Character> characters_;
    bool sway_ = true;
    f64 lastAnimated_ = -1.0;

    FlyCamera fly_;
    Entity editorCamera_ = kNullEntity;
    Entity drivenCamera_ = kNullEntity;
    glm::mat4 lastCameraWorld_{1.f};
    u32 cameraCounter_ = 0;

    Entity sun_ = kNullEntity, moon_ = kNullEntity;
    f32 moonAzimuth_ = 0.f, moonElevation_ = 35.f;
    f32 dayTime_ = 0.f; ///< 0..1 from sunrise
    f32 sunAzimuth_ = 50.f;
    f32 sunElevation_ = 50.f;
    Entity randomLights_ = kNullEntity;
    std::mt19937 rng_{1234};

    Entity selected_ = kNullEntity;
    Entity eulerEntity_ = kNullEntity;
    glm::quat eulerQuat_{1.f, 0.f, 0.f, 0.f};
    glm::vec3 eulerDegrees_{0.f};
    std::optional<std::pair<Entity, Entity>> pendingReparent_;

    SceneDebugView debugView_ = SceneDebugView::Lit;
    SceneDebugView testDebugView_ = SceneDebugView::Lit; ///< restored after the self-test's clear coat view
    bool culling_ = true;
    bool occlusion_ = true;
    bool clusters_ = true;
    f32 detail_ = SceneView{}.detailError;
    std::unique_ptr<sandbox::Ruins> ruins_;
    std::unique_ptr<sandbox::MirrorDemo> mirrors_;
    u32 clusterFrame_ = 0, clusterLate_ = 0;
    bool clusterReported_ = false;
    u64 clustersTested_ = 0, clustersDrawn_ = 0;
    sandbox::GeometryTest geometryTest_; ///< --geometry-test
    std::vector<Screenshot> mirrorShots_; ///< --mirror-test: in the mirror, and from behind it
    u32 mirrorFrame_ = 0;
    bool mirrorsGood_ = true;
    std::array<std::array<u64, 2>, 3> clusterSums_{}; ///< --cluster-test: with, without, with detail levels: triangles of the camera, the shadows
    std::array<std::array<f64, 2>, 2> detailWorst_{}; ///< lit, normals: how far off the image is on average, share of pixels far off
    std::vector<std::vector<u8>> clusterImages_, clusterReference_;
    bool maskedPrepass_ = true;
    bool opaquePrepass_ = true;
    bool freezeCulling_ = false;
    std::optional<glm::mat4> frozenViewProj_;
    usize selectedMaterial_ = 0;

    PipelineHandle hdrPreviewPso_;
    glm::vec2 testSunAngles_{0.f};
    std::vector<glm::vec3> palette_; // loaded palette (--palette or the test palette)
    Image testDirt_;
    Image testGuiImage_;
    u32 testGuiBaseline_ = 0;
    f64 testWaterVolume_ = 0.0;
    Entity testSkinned_ = kNullEntity;
    Entity testMorphed_ = kNullEntity;
    Sphere testMorphBounds_{0.f};
    bool testSubsurface_ = true;
    ReflectionSettings testReflections_;
    glm::uvec2 testReflectionSize_{0};
    u32 testReflectionLevels_ = 0;
    Entity hairBall_ = kNullEntity; ///< strand mesh added with the test scene
    Sphere testSkinBounds_{0.f};
    f32 testMinCasterTexels_ = 0.f;
    u32 testShadowDraws_ = 0;
    std::unique_ptr<ShallowWater> testWindWater_; // simulated, not drawn
    std::unique_ptr<ShallowWater> testChannel_;   // simulated, not drawn
    std::unique_ptr<WaterStream> testJet_;
    std::unique_ptr<ShallowWater> testTank_;      // simulated, not drawn
    std::unique_ptr<WaterSpray> testSpray_;
    std::unique_ptr<ShallowWater> testFloatTank_; // simulated, not drawn
    std::unique_ptr<Physics> testFloatWorld_;
    std::unique_ptr<WaterPhysics> testFloatWater_;
    BodyHandle testFloater_;
    u32 testFloatSplashes_ = 0, testFloatFrame_ = 0;
    std::vector<WaterSplash> testSplashes_;
    u32 testTankFrame_ = 0, testBall_ = 0, testDrops_ = 0;
    u32 testProbes_[2]{};
    std::unique_ptr<ShallowWater> testOpenWater_; // simulated, not drawn      // user lens dirt mask (self-test)
    Entity testLight_{};  // point light with a visible bulb (self-test)
    glm::mat4 testCameraMatrix_{1.f};
    Entity testActiveCamera_ = kNullEntity;
    DisplayMode hdrPreview_ = DisplayMode::Sdr;
    f32 hdrPreviewStops_ = 0.f;

    u32 selfTestFrame_ = 0;
    bool testCustomShaders_ = false;
    Entity testPoint_ = kNullEntity;
    Entity testSpot_ = kNullEntity;
    Entity testFogBox_ = kNullEntity;
    Entity testFogBall_ = kNullEntity;
    Entity testProbeRoom_ = kNullEntity;
    Entity testProbeBall_ = kNullEntity;
    u32 testProbeCaptures_ = 0;
    u32 testProbeCount_ = 0;
    ReflectionProbeSettings testProbeSettings_;
    Entity hall_ = kNullEntity;
    glm::vec3 hallPosition_{0.f};
    std::vector<std::pair<std::string, f64>> passTimes_; ///< --timings: sums over timedFrames_
    u32 timedFrames_ = 0;
    Entity figure_ = kNullEntity; ///< paces up and down the hall
    Entity shadowTestProp_ = kNullEntity; ///< --shadow-test: the figure
    Entity shadowTestWall_ = kNullEntity;
    u32 shadowTestDrawn_ = 0;
    glm::u64vec3 walkViews_{0}; ///< shadow views in use, drawn and split
    std::vector<MeshHandle> churned_; ///< --churn
    i32 churnFrame_ = 0, churnFrames_ = 0;
    u32 churnWaits_ = 0;
    u64 churnBytes_ = 0;
    f64 churnMs_ = 0.0, churnWaitMs_ = 0.0;
    u64 shadowTestFrame_ = 0; ///< frames since the test began
    std::vector<Entity> candles_; ///< flames and lights of the hall
    std::vector<std::vector<f32>> patches_; ///< --steadiness: light of each patch, per frame
    GlobalIlluminationSettings testGi_;
    MeshHandle boxMesh_, ballMesh_;
    glm::vec3 townPosition_{0.f};
    std::vector<Entity> walkers_;
    u32 occlusionFrame_ = 0, occlusionShots_ = 0, occludedSeen_ = 0, orthoOccludedSeen_ = 0, lateSeen_ = 0;
    bool occlusionReported_ = false;
    std::vector<std::vector<u8>> occlusionImages_; ///< --occlusion-test: the frames with occlusion culling

    // --sounds
    SoundHandle chimeSound_, humSound_, musicSound_, fileSound_;
    VoiceHandle musicVoice_;
    Entity hummer_ = kNullEntity, soundWall_ = kNullEntity;
    std::unique_ptr<WorldSounds> worldSounds_, testWorldSounds_;
    int cameraSteps_ = -1; // StepSurface, -1 = no steps
    VoiceHandle auditioned_;
    glm::vec2 soundPeak_{0.f};
    usize auditions_ = 0;
    glm::vec2 soundPeaks_{0.f};
    // self-test
    SoundHandle testSoundLoop_, testSoundShort_;
    Entity testSpeaker_ = kNullEntity, testShot_ = kNullEntity;
    Entity probeRoom_ = kNullEntity;
    Entity meadow_ = kNullEntity;
    glm::vec3 meadowPosition_{0.f};
    glm::vec3 probeRoomPosition_{0.f};
    u32 testEnvironmentUpdates_ = 0;
    SkyMode testSky_ = SkyMode::Procedural;
    u32 testCompressed_ = 0;
    bool testKtxSky_ = false;
    Entity testCamera_ = kNullEntity;

    bool captureRequested_ = false;
    std::optional<Expected<Screenshot>> testShots_[5];
    glm::uvec2 testShotScreen_{0, 0};
    std::filesystem::path testShotFile_;
    ScreenshotRegion screenshotRegion_{{0, 0}, {640, 360}};
    std::string lastScreenshot_;

    std::unique_ptr<PostProcess> post_;
    // Flowing water (--river, --faucet).
    static constexpr glm::vec3 kRiverPosition{0.f, 0.f, 110.f}, kFaucetPosition{40.f, 0.8f, 0.f};
    std::unique_ptr<ShallowWater> river_, sink_;
    std::unique_ptr<WaterStream> riverFall_, tap_;
    std::unique_ptr<ShallowWater> pool_;
    std::unique_ptr<WaterSpray> spray_;
    TextureHandle poolBedTexture_;
    f32 poolTime_ = 0.f;
    struct Floater {
        Entity entity = kNullEntity;
        f32 rest = 0.f; ///< seconds since it was thrown
    };
    std::vector<Floater> floaters_;
    std::unique_ptr<Physics> physics_; ///< of the yard and the pool
    std::unique_ptr<WaterPhysics> waterPhysics_;
    std::unique_ptr<sandbox::PhysicsDemo> yard_;
    std::unique_ptr<sandbox::RagdollDemo> stage_;
    std::unique_ptr<sandbox::ClothDemo> linen_;
    std::unique_ptr<sandbox::GarmentDemo> wardrobe_;
    std::unique_ptr<sandbox::VehicleDemo> course_;
    std::unique_ptr<sandbox::RailDemo> rails_;
    std::unique_ptr<GroundEffects> groundEffects_;
    std::unique_ptr<sandbox::FloatDemo> afloat_;
    std::unique_ptr<sandbox::OceanTest> oceanTest_;
    std::unique_ptr<sandbox::CloudTest> cloudTest_;
    CloudSettings cloudsFrom_, cloudsTo_; ///< the weather turning, by hand
    f32 cloudChange_ = 1.f;
    f32 cloudChangeTime_ = 8.f;
    ModelHandle robot_;
#if SANDBOX_HAS_LUA
    std::unique_ptr<sandbox::ScriptDemo> script_;
#endif
    struct Limb {
        Entity joint = kNullEntity;
        u32 body = 0;
        glm::vec3 last{0.f};
        bool moved = false;
    };
    std::vector<Limb> limbs_;
    Entity wader_ = kNullEntity;
    Entity riverSurface_ = kNullEntity, sinkSurface_ = kNullEntity;
    TextureHandle riverBedTexture_;
    // Shallow water pond (--shallow-water, the GUI or the self-test).
    std::unique_ptr<ShallowWater> water_;
    Entity waterSurface_ = kNullEntity, waterBed_ = kNullEntity;
    u32 waterSpring_ = 0;
    bool waterRain_ = false;
    std::vector<f32> waterStartDepth_;
    u32 waterRng_ = 12345;
    TextureHandle waterBedTexture_;
    // FFT ocean (--ocean, the GUI or the self-test).
    std::unique_ptr<Ocean> ocean_;
    Entity oceanEntity_ = kNullEntity;
    // The coast in it (--shore).
    Entity shoreEntity_ = kNullEntity;
    MeshHandle shoreMesh_;
    MaterialHandle shoreMaterial_;
    TextureHandle shoreTexture_;
    f32 testSignificantHeight_ = 0.f;
    f32 testShoreDistance_ = 0.f;
    u32 testSpectrumUpdates_ = 0;
    PipelineHandle falseColorPso_;
    // Custom shaders (--custom-shaders): the surface shader and the hook passes.
    PipelineHandle outlinePso_, fringePso_, vignettePso_;
    bool customShaders_ = false;
    std::vector<u32> hookIds_;
    std::array<u32, kPassHookPointCount> hookRuns_{}; ///< hooks run per point (self-test)
    f32 outlineStrength_ = 0.8f, fringeStrength_ = 1.f, vignetteStrength_ = 0.45f;
    bool falseColor_ = false;
    Entity lastViewCamera_ = kNullEntity;
    u32 preset_ = 0;
    u32 reloadListener_ = 0;
    std::string lastReload_;

    f64 simulatedSeconds_ = 0.0;
    f64 fpsAccum_ = 0.0;
    u32 fpsFrames_ = 0;
    f64 fps_ = 0.0;
    std::array<f32, 120> frameMs_{};
    usize frameMsCursor_ = 0;
    bool paused_ = false;
};

int main(int argc, char** argv) {
    ApplicationConfig config;
    SandboxOptions options;
    config.window.title = "iroha sandbox";
#ifdef SANDBOX_SHADER_SOURCE_DIR
    config.renderer.shaderSourceDirs.emplace_back(SANDBOX_SHADER_SOURCE_DIR);
#endif

    auto parseNumber = [](std::string_view v, auto& out) { std::from_chars(v.data(), v.data() + v.size(), out); };
    // Index of `v` in a list of names.
    auto pick = [](std::string_view v, const auto& names, u32& out) {
        for (u32 i = 0; i < std::size(names); ++i) {
            if (v == names[i]) {
                out = i;
                return true;
            }
        }
        return false;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        bool known = true; // MSVC nests an else-if chain at most 128 deep, so there are two
        if (arg == "--frames" && i + 1 < argc) {
            parseNumber(argv[++i], config.maxFrames);
        } else if (arg == "--capture-frame" && i + 1 < argc) {
            parseNumber(argv[++i], options.captureFrame);
        } else if (arg == "--size" && i + 1 < argc) {
            const std::string_view v = argv[++i];
            const usize x = v.find('x');
            parseNumber(v.substr(0, x), config.window.width);
            if (x != std::string_view::npos) parseNumber(v.substr(x + 1), config.window.height);
        } else if (arg == "--model" && i + 1 < argc) {
            options.models.emplace_back(argv[++i]);
        } else if (arg == "--grid" && i + 1 < argc) {
            parseNumber(argv[++i], options.grid);
            options.grid = std::clamp(options.grid, 1u, 200u);
        } else if (arg == "--lights" && i + 1 < argc) {
            parseNumber(argv[++i], options.lights);
        } else if (arg == "--sky" && i + 1 < argc) {
            options.sky = argv[++i];
        } else if (arg == "--sun" && i + 1 < argc) {
            const std::string_view v = argv[++i];
            const usize comma = v.find(',');
            std::from_chars(v.data(), v.data() + std::min(comma, v.size()), options.sun.x);
            if (comma != std::string_view::npos) std::from_chars(v.data() + comma + 1, v.data() + v.size(), options.sun.y);
        } else if (arg == "--view" && i + 1 < argc) {
            std::array<f32, 6> v{};
            std::string_view rest = argv[++i];
            usize n = 0;
            while (n < 6 && !rest.empty()) {
                const usize comma = rest.find(',');
                std::from_chars(rest.data(), rest.data() + std::min(comma, rest.size()), v[n++]);
                rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
            }
            if (n == 6) options.view = v;
        } else if (arg == "--world-offset" && i + 1 < argc) {
            std::array<f32, 3> v{};
            std::string_view rest = argv[++i];
            usize n = 0;
            while (n < 3 && !rest.empty()) {
                const usize comma = rest.find(',');
                std::from_chars(rest.data(), rest.data() + std::min(comma, rest.size()), v[n++]);
                rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
            }
            if (n == 3) options.worldOffset = {v[0], v[1], v[2]};
            else log::warn("--world-offset wants X,Y,Z in metres");
        } else if (arg == "--debug-view" && i + 1 < argc) {
            parseNumber(argv[++i], options.debugView);
        } else if (arg == "--self-test") {
            options.selfTest = true;
        } else if (arg == "--no-occlusion") {
            options.occlusion = false;
        } else if (arg == "--no-cull") {
            options.culling = false;
        } else if (arg == "--no-masked-prepass") {
            options.maskedPrepass = false;
        } else if (arg == "--no-opaque-prepass") {
            options.opaquePrepass = false;
        } else if (arg == "--no-shadow-reuse") {
            options.shadowReuse = false;
        } else if (arg == "--max-frame-delta" && i + 1 < argc) {
            f32 seconds = 0.25f;
            parseNumber(argv[++i], seconds);
            config.maxFrameDelta = std::clamp(static_cast<f64>(seconds), 1e-4, 1.0);
        } else if (arg == "--walk" && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%f,%f", &options.walk.x, &options.walk.y) != 2) log::warn("--walk takes M,D");
        } else if (arg == "--churn" && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%d,%d", &options.churn.x, &options.churn.y) < 1) log::warn("--churn takes N or N,F");
        } else if (arg == "--no-shadow-stagger") {
            options.shadowStagger = false;
        } else if (arg == "--shadow-margin" && i + 1 < argc) {
            parseNumber(argv[++i], options.shadowMargin);
        } else if (arg == "--no-shadow-split") {
            options.shadowSplit = false;
        } else if (arg == "--paused") {
            options.paused = true;
        } else if (arg == "--no-shadows") {
            options.shadows = false;
        } else if (arg == "--min-caster-texels" && i + 1 < argc) {
            f32 texels = 2.f;
            parseNumber(argv[++i], texels);
            options.minCasterTexels = texels;
        } else if (arg == "--strict") {
            config.failOnValidationErrors = true;
        } else if (arg == "--capture" && i + 1 < argc) {
            options.capturePath = argv[++i];
        } else if (arg == "--capture-region" && i + 1 < argc) {
            std::string_view v = argv[++i];
            u32 values[4]{};
            bool ok = true;
            for (u32 k = 0; k < 4; ++k) {
                const usize comma = v.find(',');
                const std::string_view part = v.substr(0, comma);
                ok &= std::from_chars(part.data(), part.data() + part.size(), values[k]).ec == std::errc{};
                if (comma == std::string_view::npos) {
                    ok &= k == 3;
                    break;
                }
                v.remove_prefix(comma + 1);
            }
            if (ok) options.captureRegion = ScreenshotRegion{{values[0], values[1]}, {values[2], values[3]}};
            else log::warn("--capture-region wants X,Y,W,H in pixels");
        } else if (arg == "--no-gui") {
            config.renderer.enableGui = false;
        } else if (arg == "--gui-max-textures" && i + 1 < argc) {
            f32 v = 0.f;
            parseNumber(argv[++i], v);
            config.renderer.guiMaxTextures = static_cast<u32>(std::max(v, 1.f));
        } else if (arg == "--auto-exposure") {
            options.autoExposure = true;
        } else if (arg == "--false-color") {
            options.falseColor = true;
        } else if (arg == "--aperture" && i + 1 < argc) {
            f32 v = 0.f;
            parseNumber(argv[++i], v);
            options.aperture = v;
        } else if (arg == "--focus" && i + 1 < argc) {
            f32 v = 0.f;
            parseNumber(argv[++i], v);
            options.focus = v;
        } else if (arg == "--focal-length" && i + 1 < argc) {
            f32 v = 0.f;
            parseNumber(argv[++i], v);
            options.focalLength = v;
        } else if (arg == "--shutter" && i + 1 < argc) {
            f32 v = 0.f;
            parseNumber(argv[++i], v);
            options.shutter = v;
        } else if (arg == "--auto-focus") {
            options.autoFocus = true;
        } else if (arg == "--no-dof") {
            options.depthOfField = false;
        } else if (arg == "--no-motion-blur") {
            options.motionBlur = false;
        } else if (arg == "--no-bloom") {
            options.bloom = false;
        } else if (arg == "--quantize" && i + 1 < argc) {
            u32 m = 0;
            if (pick(argv[++i], kQuantizeModes, m)) options.quantize = static_cast<QuantizeMode>(m);
            else log::warn("Unknown quantization '{}'", argv[i]);
        } else if (arg == "--levels" && i + 1 < argc) {
            glm::uvec3 v(8u);
            std::string_view rest = argv[++i];
            for (u32 n = 0; n < 3 && !rest.empty(); ++n) {
                const usize comma = rest.find(',');
                std::from_chars(rest.data(), rest.data() + std::min(comma, rest.size()), v[n]);
                rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
            }
            options.levels = v;
            if (options.quantize == QuantizeMode::Off) options.quantize = QuantizeMode::Levels;
        } else if (arg == "--palette" && i + 1 < argc) {
            options.palette = argv[++i];
            options.quantize = QuantizeMode::Palette;
        } else if (arg == "--dither" && i + 1 < argc) {
            u32 d = 0;
            if (pick(argv[++i], kDitherArgs, d)) options.dither = static_cast<DitherPattern>(d);
            else log::warn("Unknown dither '{}'", argv[i]);
        } else if (arg == "--bayer-size" && i + 1 < argc) {
            parseNumber(argv[++i], options.bayerSize);
        } else if (arg == "--oklab") {
            options.oklab.enabled = true;
        } else if (arg == "--oklab-lightness" && i + 1 < argc) {
            parseNumber(argv[++i], options.oklab.lightness);
            options.oklab.enabled = true;
        } else if (arg == "--oklab-contrast" && i + 1 < argc) {
            parseNumber(argv[++i], options.oklab.contrast);
            options.oklab.enabled = true;
        } else if (arg == "--oklab-chroma" && i + 1 < argc) {
            parseNumber(argv[++i], options.oklab.chroma);
            options.oklab.enabled = true;
        } else if (arg == "--oklab-vibrance" && i + 1 < argc) {
            parseNumber(argv[++i], options.oklab.vibrance);
            options.oklab.enabled = true;
        } else if (arg == "--oklab-hue" && i + 1 < argc) {
            parseNumber(argv[++i], options.oklab.hueShift);
            options.oklab.enabled = true;
        } else if (arg == "--oklab-tint" && i + 1 < argc) {
            const std::string_view v = argv[++i];
            const usize comma = v.find(',');
            parseNumber(v.substr(0, comma), options.oklab.tint.x);
            if (comma != std::string_view::npos) parseNumber(v.substr(comma + 1), options.oklab.tint.y);
            options.oklab.enabled = true;
        } else if (arg == "--no-gamut-mapping") {
            options.oklab.gamutMapping = false;
        } else {
            known = false;
        }
        if (known) continue;
        if (arg == "--river") {
            options.river = true;
        } else if (arg == "--sounds") {
            options.sounds = true;
        } else if (arg == "--no-audio") {
            config.audio.enabled = false;
        } else if (arg == "--physics-test") {
            return sandbox::testPhysics() == 0 ? 0 : 4;
        } else if (arg == "--clothes-test") {
            return sandbox::testClothes() == 0 ? 0 : 4;
        } else if (arg == "--cloth-test") {
            return sandbox::testCloth() == 0 ? 0 : 4;
        } else if (arg == "--script-test" || (arg == "--script" && i + 1 < argc)) {
#if SANDBOX_HAS_LUA
            if (arg == "--script-test") return sandbox::testScripts() == 0 ? 0 : 4;
            options.script = argv[++i];
#else
            log::error("{}: this sandbox was built without Lua (IROHA_LUA)", arg);
            return 1;
#endif
        } else if (arg == "--sound-test") {
            return sandbox::testSound() == 0 ? 0 : 4;
        } else if (arg == "--sound-demo" && i + 1 < argc) {
            return sandbox::renderSoundDemo(argv[++i]);
        } else if (arg == "--vehicle-test" || arg == "--rail-test") {
            return (arg == "--rail-test" ? sandbox::testRailway() : sandbox::testVehicles()) == 0 ? 0 : 4;
        } else if (arg == "--cloth") {
            options.cloth = true;
        } else if (arg == "--clothes") {
            options.clothes = true;
        } else if (arg == "--ragdolls") {
            options.ragdolls = true;
        } else if (arg == "--vehicle-scene-test" || arg == "--rail-scene-test") {
            (arg == "--rail-scene-test" ? options.railSceneTest : options.vehicleSceneTest) = true;
        } else if (arg == "--clothes-scene-test") {
            options.clothesSceneTest = true;
        } else if (arg == "--cloth-scene-test") {
            options.clothSceneTest = true;
        } else if (arg == "--ragdoll-test") {
            options.ragdollTest = true;
        } else if (arg == "--drift") {
            options.vehicles = options.drift = true;
        } else if (arg == "--crash" && i + 1 < argc) {
            options.vehicles = true;
            parseNumber(argv[++i], options.crash);
        } else if (arg == "--track-samples") {
            options.vehicles = options.trackSamples = true;
        } else if (arg == "--vehicle-lights") {
            options.vehicles = options.vehicleLights = true;
        } else if (arg == "--no-ground-effects") {
            options.groundEffects = false;
        } else if (arg == "--wet") {
            options.wetness = 1.f;
        } else if (arg == "--vehicles") {
            options.vehicles = true;
        } else if (arg == "--trains" || arg == "--wreck") {
            options.trains = true;
            options.wreck |= arg == "--wreck";
        } else if ((arg == "--rush" || arg == "--train-time") && i + 1 < argc) {
            options.trains = true;
            parseNumber(argv[++i], arg == "--rush" ? options.rush : options.trainTime);
        } else if (arg == "--physics") {
            options.physics = true;
        } else if (arg == "--wading") {
            options.wading = true;
        } else if (arg == "--faucet") {
            options.faucet = true;
        } else if (arg == "--shallow-water") {
            options.shallowWater = true;
        } else if (arg == "--water-cells" && i + 1 < argc) {
            parseNumber(argv[++i], options.waterCells);
            options.shallowWater = true;
        } else if (arg == "--water-rain") {
            options.waterRain = true;
            options.shallowWater = true;
        } else if (arg == "--water-open") {
            options.waterOpen = true;
            options.shallowWater = true;
        } else if (arg == "--ocean") {
            options.ocean = true;
        } else if (arg == "--shore") {
            options.shore = true;
            options.ocean = true;
        } else if (arg == "--ocean-resolution" && i + 1 < argc) {
            parseNumber(argv[++i], options.oceanResolution);
            options.ocean = true;
        } else if (arg == "--wind" && i + 1 < argc) {
            const std::string_view v = argv[++i];
            const usize comma = v.find(',');
            Wind wind;
            parseNumber(v.substr(0, comma), wind.speed);
            if (comma != std::string_view::npos) {
                const std::string_view rest = v.substr(comma + 1);
                const usize second = rest.find(',');
                parseNumber(rest.substr(0, second), wind.direction);
                if (second != std::string_view::npos) parseNumber(rest.substr(second + 1), wind.turbulence);
            }
            options.wind = wind;
        } else if (arg == "--no-spikes") {
            options.spikes = false;
        } else if (arg == "--spike-points" && i + 1 < argc) {
            u32 v = 6;
            parseNumber(argv[++i], v);
            options.spikePoints = v;
        } else if (arg == "--light-source-radius" && i + 1 < argc) {
            parseNumber(argv[++i], options.lightSourceRadius);
        } else if (arg == "--no-lens-flare") {
            options.lensFlare = false;
        } else if (arg == "--no-lens-dirt") {
            options.lensDirt = false;
        } else if (arg == "--flare-intensity" && i + 1 < argc) {
            f32 v = 0.f;
            parseNumber(argv[++i], v);
            options.flareIntensity = v;
        } else if (arg == "--no-fog") {
            options.fog = false;
        } else if (arg == "--fog-density" && i + 1 < argc) {
            f32 v = 0.f;
            parseNumber(argv[++i], v);
            options.fogDensity = v;
        } else if (arg == "--fog-volume") {
            options.fogVolume = true;
        } else if (arg == "--no-fog-skip") {
            options.fogSkipHidden = false;
        } else if (arg == "--no-oit") {
            options.oit = false;
        } else if (arg == "--no-caustics") {
            options.caustics = false;
        } else if (arg == "--no-sun-shafts") {
            options.sunShafts = false;
        } else if (arg == "--no-subsurface") {
            options.subsurface = false;
        } else if (arg == "--ray-reflections") {
            options.rayReflections = true;
        } else if (arg == "--shade-reflections") {
            options.rayReflections = options.shadeReflections = true;
        } else if (arg == "--reflection-bounces" && i + 1 < argc) {
            options.reflectionBounces = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--mirrors") {
            options.mirrors = options.rayReflections = true;
        } else if (arg == "--mirrors-behind") {
            options.mirrors = options.mirrorsBehind = options.rayReflections = true;
        } else if (arg == "--no-reflections") {
            options.reflections = false;
        } else if (arg == "--custom-shaders") {
            options.customShaders = true;
        } else if (arg == "--probes") {
            options.probes = true;
        } else if (arg == "--vegetation") {
            options.vegetation = true;
        } else if (arg == "--field" && i + 1 < argc) {
            options.vegetation = true;
            parseNumber(argv[++i], options.field);
            options.field = std::clamp(options.field, 1u, 32u);
        } else if (arg == "--characters" && i + 1 < argc) {
            parseNumber(argv[++i], options.characters);
            options.characters = std::min(options.characters, 32u);
        } else if (arg == "--faces" && i + 1 < argc) {
            parseNumber(argv[++i], options.faces);
            options.faces = std::min(options.faces, 16u);
        } else if (arg == "--gi") {
            options.gi = true;
        } else if (arg == "--no-wind-map") {
            options.windMap = false;
        } else if (arg == "--gi-full") {
            options.giHalf = false;
        } else if (arg == "--gi-probes") {
            options.gi = true;
            options.giProbes = true;
        } else if (arg == "--gi-grids" && i + 1 < argc) {
            options.giGrids = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--gi-rays" && i + 1 < argc) {
            options.giRays = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--hall") {
            options.hall = true;
        } else if (arg == "--town") {
            options.town = true;
        } else if (arg == "--occlusion-test") {
            options.occlusionTest = options.town = options.paused = true;
            options.antiAliasing = AntiAliasing::None;
        } else if (arg == "--ruins") {
            options.ruins = true;
        } else if (arg == "--cluster-commands" && i + 1 < argc) {
            options.clusterCommands = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--shadow-detail" && i + 1 < argc) {
            options.shadowDetail = std::strtof(argv[++i], nullptr);
        } else if (arg == "--ruins-pose" && i + 1 < argc) {
            options.ruinsPose = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--detail" && i + 1 < argc) {
            options.detail = std::strtof(argv[++i], nullptr);
        } else if (arg == "--no-clusters") {
            options.clusters = false;
        } else if (arg == "--floaters") {
            options.floaters = options.ocean = true;
        } else if (arg == "--ocean-test") {
            options.oceanTest = options.floaters = options.ocean = options.shore = true;
        } else if (arg == "--clouds" && i + 1 < argc) {
            const std::string_view name = argv[++i];
            const auto* found = std::find(std::begin(kSkies), std::end(kSkies), name);
            if (found == std::end(kSkies)) {
                log::error("--clouds: no sky named {}", name);
            } else {
                options.clouds = static_cast<CloudSky>(found - std::begin(kSkies));
            }
        } else if (arg == "--cloud-test") {
            options.cloudTest = true;
        } else if (arg == "--cloud-gallery" && i + 1 < argc) {
            options.cloudGallery = argv[++i];
        } else if (arg == "--moon" && i + 1 < argc) {
            glm::vec3 m(0.f, 35.f, 0.25f);
            char* end = argv[++i];
            for (int k = 0; k < 3 && *end; ++k) {
                m[k] = std::strtof(end, &end);
                if (*end == ',') ++end;
                else break;
            }
            options.moon = m;
        } else if (arg == "--day" && i + 1 < argc) {
            char* end = nullptr;
            options.day = std::strtof(argv[++i], &end);
            if (*end == ',') options.dayStart = std::strtof(end + 1, nullptr);
            options.autoExposure = true;
        } else if (arg == "--cloud-quality" && i + 1 < argc) {
            options.cloudQuality = static_cast<CloudQuality>(std::min(std::strtoul(argv[++i], nullptr, 10), 3ul));
        } else if (arg == "--cluster-test") {
            options.clusterTest = options.ruins = options.paused = true;
            options.antiAliasing = AntiAliasing::None;
        } else if (arg == "--shadow-test") {
            options.shadowTest = options.hall = options.paused = true;
        } else if (arg == "--hall-dark" && i + 1 < argc) {
            options.hallDark = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--steadiness" && i + 1 < argc) {
            options.steadiness = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--timings") {
            options.timings = true;
            config.renderer.gpuCounters = true;
        } else if (arg == "--mirror-test") {
            options.mirrorTest = options.mirrors = options.rayReflections = true;
            options.antiAliasing = AntiAliasing::None;
        } else if (arg == "--geometry-test") {
            options.geometryTest = true;
        } else if (arg == "--no-sparse-geometry") {
            options.sparseGeometry = false;
        } else if (arg == "--no-ray-tracing") {
            options.rayTracing = false;
        } else if (arg == "--no-probes") {
            options.probesEnabled = false;
        } else if (arg == "--shaft-intensity" && i + 1 < argc) {
            f32 v = 0.f;
            parseNumber(argv[++i], v);
            options.shaftIntensity = v;
        } else if (arg == "--hemisphere-ambient") {
            options.environmentLighting = false;
        } else if (arg == "--no-refraction") {
            options.refraction = false;
        } else if (arg == "--preset" && i + 1 < argc) {
            if (!pick(argv[++i], kPresets, options.preset)) log::warn("Unknown preset '{}'", argv[i]);
        } else if (arg == "--tonemapper" && i + 1 < argc) {
            u32 t = 0;
            if (pick(argv[++i], kTonemapperArgs, t)) options.tonemapper = static_cast<Tonemapper>(t);
            else log::warn("Unknown tonemapper '{}'", argv[i]);
        } else if (arg == "--texture-compression" && i + 1 < argc) {
            static constexpr const char* kCompressionArgs[] = {"bc", "astc", "etc2", "none"};
            u32 c = 0;
            if (pick(argv[++i], kCompressionArgs, c)) options.textureCompression = static_cast<TextureCompression>(c);
            else log::warn("Unknown texture compression '{}'", argv[i]);
        } else if (arg == "--display" && i + 1 < argc) {
            u32 m = 0;
            if (pick(argv[++i], kDisplayModeArgs, m)) options.display = static_cast<DisplayMode>(m);
            else log::warn("Unknown display mode '{}'", argv[i]);
        } else if (arg == "--hdr-preview" && i + 1 < argc) {
            u32 m = 0;
            if (pick(argv[++i], kDisplayModeArgs, m)) options.hdrPreview = static_cast<DisplayMode>(m);
            else log::warn("Unknown display mode '{}'", argv[i]);
        } else if (arg == "--hdr-preview-stops" && i + 1 < argc) {
            parseNumber(argv[++i], options.hdrPreviewStops);
        } else if (arg == "--paper-white" && i + 1 < argc) {
            f32 v = 0.f;
            parseNumber(argv[++i], v);
            options.paperWhite = v;
        } else if (arg == "--peak" && i + 1 < argc) {
            f32 v = 0.f;
            parseNumber(argv[++i], v);
            options.peak = v;
        } else if (arg == "--aa" && i + 1 < argc) {
            u32 a = 0;
            if (pick(argv[++i], kAntiAliasingArgs, a)) options.antiAliasing = static_cast<AntiAliasing>(a);
            else log::warn("Unknown anti-aliasing mode '{}'", argv[i]);
        } else {
            log::warn("Unknown argument '{}'", arg);
        }
    }
#ifdef SANDBOX_ASSET_DIR
    if (options.models.empty()) {
        options.models.emplace_back(std::filesystem::path(SANDBOX_ASSET_DIR) / "test_scene.glb");
    }
#endif

    config.renderer.displayMode = options.display;
    if (options.paperWhite) config.renderer.display.paperWhiteNits = *options.paperWhite;
    if (options.peak) config.renderer.display.peakNits = *options.peak;
    config.renderer.device.rayTracing = options.rayTracing;

    Sandbox app(config, options);
    return app.run();
}
