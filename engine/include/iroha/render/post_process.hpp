#pragma once

/// @file post_process.hpp
/// @brief From the HDR scene target to the display: depth of field, temporal
/// anti-aliasing, motion blur, bloom, lens flare, lens dirt, diffraction spikes, physical
/// or histogram-based (auto) exposure, tonemapping, color grading in Oklab, display
/// encoding (SDR, HDR10 or scRGB), FXAA, color quantization and dithering.
///
/// The scene is rendered pre-exposed (radiance x SceneView::preExposure, so it fits in
/// FP16) with a sub-pixel jitter when TAA is on. PostProcess chooses both in prepare():
///
/// @code
/// // onInit
/// post_ = std::move(*iroha::PostProcess::create(*renderer()));
///
/// // onRender
/// iroha::SceneView view = scene_->view(aspect);       // ev100 from the active camera
/// post_->prepare(f, view, {w, h});                    // jitter, preExposure
/// auto hdr = ..., depth = ..., velocity = ...;
/// auto out = f.graph.createImage("display", {.format = f.renderer.displayTargetFormat(f.display.mode), ...});
/// gpu_->addPasses(f, view, hdr, depth, velocity);
/// post_->addPasses(f, view, hdr, depth, velocity, out); // encoded for f.display
/// f.renderer.addBlitPass(f.graph, "present", out, f.backbuffer);
/// @endcode
///
/// Display output follows FrameContext::display (display.hpp): sRGB for SDR, PQ with
/// BT.2020 primaries for HDR10, linear scRGB for scRGB. In HDR modes the tonemapper keeps
/// tonemapped 1.0 at the paper-white brightness and rolls highlights off toward the
/// display's peak (see tonemapHdr in shaders/iroha/tonemap.slang).
///
/// Passes (compute): "post: dof ..." (depth of field) -> "post: taa" (TAA) ->
/// "post: motion blur ..." -> "post: bloom ..." -> "post: flare ..." -> "post: spike ..." ->
/// "post: histogram" -> "post: exposure" ->
/// "post: tonemap" -> "post: oklab" (Oklab grading only) -> "post: fxaa" (FXAA only) ->
/// "post: quantize" (color quantization only) ->
/// "post: readback" (transfer).
///
/// Depth of field and motion blur follow the camera (SceneView::lens): the f-stop, focal
/// length and focus distance set the circle of confusion, and the shutter speed sets how
/// far moving things smear.
///
/// With a debug view other than Lit, the image is shown as is: no depth of field, TAA,
/// motion blur, bloom, lens flare, spikes, exposure, tonemapping curve, Oklab grading or
/// color quantization. Main thread only.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/display.hpp"
#include "iroha/render/render_graph.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace iroha {

class Renderer;
struct FrameContext;
struct SceneView;

enum class ExposureMode : u8 {
    Manual, ///< from the camera: SceneView::ev100 (aperture, shutter speed, ISO)
    Auto,   ///< from a luminance histogram of the frame, adapting over time
};

struct ExposureSettings {
    ExposureMode mode = ExposureMode::Manual;
    /// Exposure compensation in stops, in both modes: +1 doubles the brightness.
    f32 compensation = 0.f;
    // Auto exposure:
    f32 minEv100 = -6.f;            ///< darkest scene the camera adapts to (moonless night ~ -4)
    f32 maxEv100 = 18.f;            ///< brightest (sunlit snow ~ 16)
    f32 lowPercentile = 0.5f;       ///< ignore this fraction of the darkest pixels...
    f32 highPercentile = 0.95f;     ///< ...and everything brighter than this fraction
    f32 speedBrighter = 3.f;        ///< adaptation rate (1/s) when the scene gets brighter
    f32 speedDarker = 1.f;          ///< adaptation rate (1/s) when it gets darker
};

enum class Tonemapper : u8 {
    None,           ///< clamp to [0, 1]
    Reinhard,       ///< luminance Reinhard: x / (1 + L)
    Aces,           ///< ACES RRT + ODT, Stephen Hill's fit (sRGB display)
    AgX,            ///< Troy Sobotka's AgX (Benjamin Wrensch's polynomial fit), base look
    KhronosNeutral, ///< Khronos PBR Neutral: keeps material colors up to the highlights
};

enum class AntiAliasing : u8 { None, Fxaa, Taa };

struct TaaSettings {
    /// Weight of the history (0.9 = each frame contributes 10%). Higher is smoother and
    /// more stable, lower reacts faster.
    f32 feedback = 0.9f;
    /// Length of the Halton(2, 3) jitter sequence.
    u32 jitterSamples = 8;
    /// Width of the color box the history is clipped to, in standard deviations of the
    /// 3x3 neighborhood. Smaller ghosts less and flickers more.
    f32 clipGamma = 1.25f;
};

struct BloomSettings {
    bool enabled = true;
    /// Fraction of the image's light that is spread out (0.04 = 4%). Energy-conserving:
    /// the image is blended toward its blurred copy, not added to.
    f32 intensity = 0.04f;
    /// Radius of the upsampling tent filter, in texels of the smaller level.
    f32 filterRadius = 1.f;
    /// Number of half-size levels (each one doubles the reach). Fewer at small sizes.
    u32 levels = 6;
};

struct LensFlareSettings {
    /// Ghosts and a halo from light reflected between lens surfaces. Image-based: every
    /// pixel flares in proportion to its brightness (no threshold), so only very bright
    /// sources such as the sun or lamps at night leave visible ghosts, and an occluded
    /// source leaves none.
    bool enabled = true;
    /// Share of a source's light in a ghost of weight 1 (coated lenses: around 1e-4).
    f32 ghostIntensity = 2e-4f;
    /// Brightness of the halo ring relative to its source.
    f32 haloIntensity = 3e-4f;
    /// Radius of the halo, as a fraction of the image height.
    f32 haloRadius = 0.45f;
    /// Relative size difference between the red and blue copies of a ghost (color fringes).
    f32 chromaticAberration = 0.03f;
    /// Lens dirt: scattered light (flare, and bloom above `dirtThreshold`) lights up smudges
    /// on the front element. 0 turns it off.
    f32 dirtIntensity = 0.6f;
    /// Brightness, in exposed units (1 = scene white), above which bloom lights the dirt.
    f32 dirtThreshold = 1.f;
    /// Dirt mask (bindless sampled index of an R or RGB texture, stretched over the image);
    /// kInvalidBindlessIndex uses the built-in procedural mask.
    u32 dirtTexture = ~0u;
};

struct DiffractionSpikeSettings {
    /// Star-shaped spikes from diffraction at the aperture's straight blade edges, one
    /// pair per edge direction. Image-based like the lens flare, with no threshold: every
    /// pixel spikes by its brightness, so only very bright sources show them: the sun
    /// (crisp when only a sliver of it shows past an edge), and bulbs and lamps at night,
    /// where exposure makes them thousands of times scene white.
    bool enabled = true;
    /// Number of points: 4 (two pairs of parallel edges) or 6 (a hexagonal aperture).
    /// Any even number from 2 to 8 works.
    u32 points = 6;
    /// Share of a source's light in the spikes, at f/8.
    f32 intensity = 3e-3f;
    /// Stopped-down lenses spike more: multiply by sqrt(f-number / 8), from 0.5 (f/2 and
    /// wider) to 2 (f/32), with the f-number of SceneView::lens.
    bool scaleWithAperture = true;
    /// Falloff length, as a fraction of the image height: brightness drops by e over it.
    f32 length = 0.08f;
    /// Rotation of the star, radians. 0 puts a spike straight up.
    f32 rotation = 0.f;
    /// Red spikes reach farther than blue by this fraction (diffraction scales with
    /// wavelength), so the tips turn warm.
    f32 chromaticSpread = 0.2f;
};

enum class QuantizeMode : u8 {
    Off,
    Levels,  ///< a fixed number of evenly spaced levels per channel (ColorQuantizationSettings::levels)
    Palette, ///< the nearest of a list of colors (ColorQuantizationSettings::palette)
};

/// How the steps between quantized colors are hidden, or not.
enum class DitherPattern : u8 {
    None,           ///< keep the banding: every pixel rounds to its nearest color
    Bayer,          ///< ordered dithering with a Bayer matrix (regular cross-hatch texture)
    VoidAndCluster, ///< ordered dithering with a blue-noise threshold map (Ulichney's void-and-cluster)
};

enum class PaletteMetric : u8 {
    Oklab, ///< perceptual: the color that looks closest
    Srgb,  ///< distance between sRGB-encoded values (the classic choice; less even across hues)
};

struct ColorQuantizationSettings {
    /// Reduce the whole image to fewer colors after tonemapping (and FXAA), in the
    /// display's sRGB encoding at paper white: a 256-color or 16-color look. In HDR modes
    /// the image then stays at or below paper white. Off by default.
    QuantizeMode mode = QuantizeMode::Off;
    /// Levels: the number of levels of red, green and blue (2..256 each). 8, 8, 4 is the
    /// classic 256-color 3-3-2 cube; 32, 64, 32 is 16-bit color.
    glm::uvec3 levels{8, 8, 4};
    /// Palette: sRGB-encoded colors (0..1), at most kMaxPaletteColors (256); see
    /// assets/palette.hpp to load one. Empty = no quantization.
    std::vector<glm::vec3> palette;
    PaletteMetric metric = PaletteMetric::Oklab;
    DitherPattern dither = DitherPattern::Bayer;
    /// Bayer matrix size: 2, 4 or 8.
    u32 bayerSize = 8;
    /// Dither amplitude: 1 spreads each pixel over one step between neighboring colors.
    f32 ditherStrength = 1.f;
    /// Palette mode: the step between neighboring palette colors, in sRGB units, that the
    /// dither spreads over. 0 = estimated from the palette size (1 / (cbrt(n) - 1)).
    f32 paletteSpread = 0.f;
    /// Move the dither pattern every frame (blue noise only; with TAA-like temporal
    /// smoothing in the eye at high frame rates). Off: a pattern fixed to the screen.
    bool animateDither = false;
};

struct OklabGradingSettings {
    /// Color adjustments in Oklab, a perceptual color space, right after tonemapping
    /// (before FXAA and color quantization): lightness and contrast on L, chroma,
    /// vibrance and hue in LCh, tints on a and b. Changing one leaves the others as they
    /// look: more chroma does not brighten a color, a hue shift keeps its lightness.
    /// Colors pushed past the display (above its peak, outside sRGB) lose chroma at the
    /// same lightness and hue. Off by default; the defaults below change nothing.
    bool enabled = false;
    /// Multiplies Oklab lightness (L, 0 black to 1 paper white): 1.1 is about 33% more
    /// light (L is roughly the cube root of luminance).
    f32 lightness = 1.f;
    /// A power curve on L through `pivot`: above 1 darkens below the pivot and brightens
    /// above it; black stays black.
    f32 contrast = 1.f;
    /// The L that contrast keeps: 0.5646 is 18% grey (cube root of 0.18).
    f32 pivot = 0.5646f;
    /// Multiplies chroma (colorfulness): 0 = greyscale at the same lightness, 1 = as is.
    f32 chroma = 1.f;
    /// Extra chroma for muted colors only (fading out by chroma 0.25): positive livens
    /// dull colors without oversaturating vivid ones, negative mutes them.
    f32 vibrance = 0.f;
    /// Rotates every hue by this many degrees.
    f32 hueShift = 0.f;
    /// Oklab a (green -, red +) and b (blue -, yellow +) added everywhere, times L so black
    /// stays neutral: a white balance. Useful sizes are around 0.01 to 0.05.
    glm::vec2 tint{0.f, 0.f};
    /// Like tint, in the shadows and the highlights (split toning), blended by lightness.
    glm::vec2 shadowTint{0.f, 0.f};
    glm::vec2 highlightTint{0.f, 0.f};
    /// Bring colors past the display back by lowering chroma at the same lightness and
    /// hue. Off: clip each channel (hues shift where it clips).
    bool gamutMapping = true;
};

enum class FocusMode : u8 {
    Manual, ///< the camera's focus distance (SceneView::lens.focusDistance)
    Auto,   ///< the depth under DepthOfFieldSettings::focusPoint, adapting over time
};

struct DepthOfFieldSettings {
    /// Thin-lens depth of field from SceneView::lens (focal length, f-stop, focus
    /// distance, sensor). Wide apertures (small f-numbers) and long lenses blur more.
    bool enabled = true;
    FocusMode focus = FocusMode::Manual;
    glm::vec2 focusPoint{0.5f, 0.5f}; ///< auto focus: where to measure (UV, 0..1)
    f32 focusSpeed = 6.f;             ///< auto focus adaptation rate (1/s)
    /// Largest blur radius in pixels of the output; larger circles are clamped.
    f32 maxCocRadius = 16.f;
};

struct MotionBlurSettings {
    /// Smear moving pixels by their motion while the shutter is open: velocity x
    /// SceneView::lens.shutterSpeed / frame time.
    bool enabled = true;
    f32 shutterScale = 1.f; ///< multiplies the shutter time (0 = off, 2 = twice as long)
    f32 maxRadius = 32.f;   ///< largest half-length of a blur, in pixels
    u32 samples = 12;       ///< taps per pixel (even)
};

struct PostSettings {
    ExposureSettings exposure;
    DepthOfFieldSettings depthOfField;
    MotionBlurSettings motionBlur;
    BloomSettings bloom;
    LensFlareSettings lensFlare;
    DiffractionSpikeSettings spikes;
    ColorQuantizationSettings quantization;
    OklabGradingSettings oklab;
    Tonemapper tonemapper = Tonemapper::AgX;
    AntiAliasing antiAliasing = AntiAliasing::Taa;
    TaaSettings taa;
    /// Add +-0.5 LSB of noise before quantization (removes banding in gradients): 8-bit
    /// steps in SDR, 10-bit in HDR10, none in scRGB (FP16).
    bool dither = true;
};

struct PostProcessConfig {
    /// Format of the HDR scene target given to addPasses (also the TAA history format).
    VkFormat hdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    /// Histogram range in log2 luminance (cd/m²): 2^-12 to 2^18 covers starlight to sunlit snow.
    f32 histogramMinLog2 = -12.f;
    f32 histogramMaxLog2 = 18.f;
};

struct PostStats {
    f32 ev100 = 0.f;            ///< exposure value in use (after compensation)
    f32 exposure = 0.f;         ///< exposure factor in use
    f32 averageLuminance = 0.f; ///< percentile-filtered average scene luminance (cd/m²)
    f32 focusDistance = 0.f;    ///< depth of field focus in use, meters (auto focus)
    /// Pixel counts per log2-luminance bin, from histogramMinLog2 to histogramMaxLog2;
    /// bin 0 counts pixels below the range (and black).
    std::array<u32, 256> histogram{};
    bool valid = false;         ///< false until the first readback arrives (two frames)
};

class PostProcess {
public:
    static constexpr u32 kHistogramBins = 256;

    [[nodiscard]] static Expected<std::unique_ptr<PostProcess>> create(Renderer& renderer,
                                                                       const PostProcessConfig& config = {});
    ~PostProcess();
    PostProcess(const PostProcess&) = delete;
    PostProcess& operator=(const PostProcess&) = delete;

    /// @brief Fill the view's TAA jitter and pre-exposure for this frame. Call once per
    /// frame, before GpuScene::addPasses. `renderSize` is the size of the scene targets.
    void prepare(const FrameContext& frame, SceneView& view, glm::uvec2 renderSize);

    /// @brief Add the post passes: `hdr`, `depth` and `velocity` as rendered by
    /// GpuScene::addPasses with the prepared view; `output` (same size, storage usage is
    /// added by the graph) receives display values encoded for `display`, by default
    /// frame.display. Use Renderer::displayTargetFormat(mode) for its format: RGBA8 UNORM
    /// for SDR, A2B10G10R10 UNORM (or RGBA16F) for HDR10, RGBA16F for scRGB.
    void addPasses(FrameContext& frame, const SceneView& view, GraphImage hdr, GraphImage depth, GraphImage velocity,
                   GraphImage output, std::optional<DisplayOutput> display = std::nullopt);

    /// @brief Drop the TAA history and snap auto exposure and auto focus on the next frame
    /// (camera cuts).
    void resetHistory();

    /// @brief Exposure and histogram, read back from the GPU (two frames late).
    [[nodiscard]] const PostStats& stats() const;
    [[nodiscard]] const PostProcessConfig& config() const;

    PostSettings settings;

private:
    struct Impl;
    explicit PostProcess(std::unique_ptr<Impl> impl);
    GraphImage addDepthOfField(Impl& s, FrameContext& frame, const SceneView& view, GraphImage color,
                               GraphImage depth, GraphBuffer state, glm::uvec2 size, f32 p22, f32 p32, bool snap);
    GraphImage addMotionBlur(Impl& s, FrameContext& frame, GraphImage color, GraphImage depth, GraphImage velocity,
                             glm::uvec2 size, f32 shutterFraction, f32 p22, f32 p32);
    GraphImage addBloom(Impl& s, FrameContext& frame, GraphImage color, glm::uvec2 size, u32& levelsOut);
    GraphImage addLensFlare(Impl& s, FrameContext& frame, GraphImage color, glm::uvec2 size);
    GraphImage addSpikes(Impl& s, FrameContext& frame, const SceneView& view, GraphImage color, glm::uvec2 size);
    std::unique_ptr<Impl> impl_;
};

/// @brief Halton low-discrepancy sequence value (index >= 1) in [0, 1).
[[nodiscard]] f32 halton(u32 index, u32 base);

} // namespace iroha
