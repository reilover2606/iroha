#pragma once

/// @file post_process.hpp
/// @brief From the HDR scene target to the display: temporal anti-aliasing, physical or
/// histogram-based (auto) exposure, tonemapping, FXAA and dithering.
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
/// auto hdr = ..., depth = ..., velocity = ..., ldr = ...;
/// gpu_->addPasses(f, view, hdr, depth, velocity);
/// post_->addPasses(f, view, hdr, depth, velocity, ldr); // ldr: RGBA8 UNORM, sRGB-encoded
/// f.renderer.addBlitPass(f.graph, "present", ldr, f.backbuffer);
/// @endcode
///
/// Passes (compute): "post: taa" (TAA only) -> "post: histogram" -> "post: exposure" ->
/// "post: tonemap" -> "post: fxaa" (FXAA only) -> "post: readback" (transfer).
///
/// With a debug view other than Lit, the image is shown as is: no TAA, exposure or
/// tonemapping curve. Main thread only.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/render_graph.hpp"

#include <glm/vec2.hpp>

#include <array>
#include <memory>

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

struct PostSettings {
    ExposureSettings exposure;
    Tonemapper tonemapper = Tonemapper::AgX;
    AntiAliasing antiAliasing = AntiAliasing::Taa;
    TaaSettings taa;
    /// Add +-0.5 LSB of noise before 8-bit quantization (removes banding in gradients).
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
    /// GpuScene::addPasses with the prepared view; `output` must be an RGBA8 UNORM image
    /// (storage usage is added by the graph) of the same size, and receives sRGB-encoded
    /// display values.
    void addPasses(FrameContext& frame, const SceneView& view, GraphImage hdr, GraphImage depth, GraphImage velocity,
                   GraphImage output);

    /// @brief Drop the TAA history and snap auto exposure on the next frame (camera cuts).
    void resetHistory();

    /// @brief Exposure and histogram, read back from the GPU (two frames late).
    [[nodiscard]] const PostStats& stats() const;
    [[nodiscard]] const PostProcessConfig& config() const;

    PostSettings settings;

private:
    struct Impl;
    explicit PostProcess(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/// @brief Halton low-discrepancy sequence value (index >= 1) in [0, 1).
[[nodiscard]] f32 halton(u32 index, u32 base);

} // namespace iroha
