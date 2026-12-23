#pragma once

/// @file renderer.hpp
/// @brief Owns the device, swapchain, frames in flight, pipelines, render graph and
/// debug UI, and runs the per-frame submission.
///
/// Frame lifecycle (driven by Application):
///   1. beginFrame(): wait until the frame slot's previous GPU work is done (frame
///      timeline), run the deletion queue up to that point, poll shader hot reload,
///      acquire a swapchain image, and reset the render graph.
///   2. Application::onRender(FrameContext&): the app adds passes to the graph.
///   3. endFrame(): clear the backbuffer if no pass wrote it, copy what screenshots ask
///      for out of it (requestScreenshot), draw the debug UI into an RGBA8 layer and
///      composite it onto the backbuffer (encoded for the display mode), execute the graph
///      into the slot's command buffer, submit (signalling the frame timeline), and
///      present. Screenshots are delivered from a later beginFrame, once read back.
///
/// Display output (display.hpp): RendererConfig::displayMode asks for SDR, HDR10 or
/// scRGB; displayMode() is what the swapchain got (SDR when the display has no HDR).
/// FrameContext::display carries it, with the paper-white and peak settings, to
/// PostProcess. The backbuffer holds values encoded for that mode, so copy the post
/// output with addBlitPass, and SDR (sRGB-encoded) images with addSdrBlitPass.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/display.hpp"
#include "iroha/render/pass_hooks.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/render_graph.hpp"
#include "iroha/render/screenshot.hpp"
#include "iroha/render/swapchain.hpp"

#include <glm/vec2.hpp>

#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <vector>

union SDL_Event;

namespace iroha {

class Window;
class Renderer;
class GuiLayer;

/// @brief A texture registered for the debug UI (Renderer::addGuiTexture): an ImTextureID.
using GuiTextureId = u64;

struct RendererConfig {
    DeviceConfig device;
    PresentMode presentMode = PresentMode::Fifo;
    /// Requested display output; falls back to Sdr when the display does not offer it.
    DisplayMode displayMode = DisplayMode::Sdr;
    DisplaySettings display;
    /// Dear ImGui debug UI (Application::onGui).
    bool enableGui = true;
    /// Textures the debug UI can show at once (addGuiTexture); one descriptor each.
    u32 guiMaxTextures = 1024;
    /// Time every pass on the GPU with timestamps (Renderer::gpuTimings).
    bool gpuTimings = true;
    /// Also count each graphics pass's vertex and fragment shader runs (PassTiming::vertices,
    /// fragments), to see overdraw. Costs a little; off by default.
    bool gpuCounters = false;
#ifdef NDEBUG
    bool shaderHotReload = false;
#else
    bool shaderHotReload = true;
#endif
    /// Extra folders of application .slang sources to watch and import from.
    /// The engine's own shader folder is always included in development builds.
    std::vector<std::filesystem::path> shaderSourceDirs;
    /// Extra folders searched for compiled modules (`<module>.spv`) after the engine's
    /// shader folder (PipelineManager::addSearchPath), e.g. an iroha_add_shaders
    /// OUTPUT_DIR of the application's own.
    std::vector<std::filesystem::path> shaderSearchPaths;
};

/// @brief Passed to Application::onRender.
struct FrameContext {
    Renderer& renderer;
    RenderGraph& graph;
    GraphImage backbuffer;           ///< this frame's swapchain image (presented after onRender)
    VkFormat backbufferFormat;
    DisplayOutput display;           ///< how the backbuffer is encoded (mode, paper white, peak)
    glm::uvec2 extent;               ///< backbuffer size in pixels
    u64 frameIndex;                  ///< frames rendered before this one
    u32 frameSlot;                   ///< 0 .. kFramesInFlight-1, for per-frame CPU data
};

struct RendererStats {
    f64 cpuRecordMs = 0.0;           ///< time spent in endFrame (graph execute + submit)
    f64 cpuWaitMs = 0.0;             ///< time beginFrame waited for the GPU (large = the GPU limits the frame rate)
    Device::UploadStats uploads;     ///< uploads since the frame before, and what waiting for the GPU cost them
    f64 gpuMs = 0.0;                 ///< GPU time of the frame, smoothed (0 = not measured); gpuTimings() has the passes
    u32 passes = 0;
    u32 barriers = 0;
    u32 transientImages = 0;
    u64 transientBytes = 0;
    usize pendingDeletions = 0;
    BindlessCapacity bindlessUsed;
    u32 swapchainRecreations = 0;
    u64 framesRendered = 0;
};

class Renderer {
public:
    static constexpr u32 kFramesInFlight = 2;

    [[nodiscard]] static Expected<std::unique_ptr<Renderer>> create(const RendererConfig& config, Window& window);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    [[nodiscard]] Device& device() { return *device_; }
    [[nodiscard]] PipelineManager& pipelines() { return *pipelines_; }
    /// @brief Application passes at fixed points of the frame (pass_hooks.hpp), run by
    /// GpuScene::addPasses and PostProcess::addPasses.
    [[nodiscard]] PassHooks& passHooks() { return passHooks_; }
    [[nodiscard]] Swapchain& swapchain() { return *swapchain_; }
    [[nodiscard]] const RendererStats& stats() const { return stats_; }

    /// @brief GPU time per render graph pass (RenderGraph::timings), a few frames late.
    [[nodiscard]] const std::vector<RenderGraph::PassTiming>& gpuTimings() const { return graph_->timings(); }
    /// @brief Measure them or not (default: RendererConfig::gpuTimings).
    void setGpuTimings(bool on) { graph_->setTimingsEnabled(on); }
    /// @brief Count shader runs or not (default: RendererConfig::gpuCounters).
    void setGpuCounters(bool on) { graph_->setCountersEnabled(on); }

    void setPresentMode(PresentMode mode);
    [[nodiscard]] PresentMode presentMode() const { return presentMode_; }

    /// @brief Ask for a display mode; the swapchain is recreated before the next frame.
    void setDisplayMode(DisplayMode mode);
    [[nodiscard]] DisplayMode requestedDisplayMode() const { return requestedDisplayMode_; }
    /// @brief The mode the swapchain has (the requested one, or Sdr as the fallback).
    [[nodiscard]] DisplayMode displayMode() const { return swapchain_->displayMode(); }
    [[nodiscard]] bool displayModeSupported(DisplayMode mode) const { return swapchain_->supports(mode); }
    /// @brief Paper white and peak brightness (also sent as HDR metadata).
    void setDisplaySettings(const DisplaySettings& settings);
    [[nodiscard]] const DisplaySettings& displaySettings() const { return displaySettings_; }
    [[nodiscard]] DisplayOutput displayOutput() const { return {displayMode(), displaySettings_}; }
    /// @brief Storage-capable format for an image that receives values encoded for `mode`
    /// (PostProcess output): RGBA8 UNORM for Sdr, A2B10G10R10 UNORM for Hdr10 (RGBA16F if
    /// the GPU cannot store to it), RGBA16F for ScRgb.
    [[nodiscard]] VkFormat displayTargetFormat(DisplayMode mode) const;

    /// @brief Default samplers (see DefaultSampler).
    [[nodiscard]] const Sampler& sampler(DefaultSampler which) const;

    /// @brief Add a pass that copies `source` (any sampled 2D color image) into all of
    /// `target` with linear filtering, rescaling if the sizes differ. `target` is used as
    /// a color attachment; one blit pipeline is built per target format on first use.
    void addBlitPass(RenderGraph& graph, std::string_view name, GraphImage source, GraphImage target);

    /// @brief Like addBlitPass, for an sRGB-encoded SDR `source` (UI, debug overlays):
    /// `target` receives it encoded for the current display mode, white at paper white.
    /// In SDR this is a plain blit.
    void addSdrBlitPass(RenderGraph& graph, std::string_view name, GraphImage source, GraphImage target);

    /// @brief Capture the screen (screenshot.hpp): the backbuffer of the frame being
    /// recorded (or of the next one, between frames) as the application left it, after
    /// post-processing and anything it drew there, before the debug UI is composited.
    /// `request.region` picks a rectangle; nullopt = the whole screen. The pixels are read
    /// back without stalling; encoding and the file are done on a worker thread, and
    /// `onComplete` runs on the main thread a few frames later (from beginFrame).
    /// Refused: a path that is not .png or .ppm, no path and no onComplete, an empty
    /// region, or a swapchain that cannot be copied from (no TRANSFER_SRC usage).
    [[nodiscard]] Expected<void> requestScreenshot(ScreenshotRequest request);
    /// @brief Screenshots requested or in flight.
    [[nodiscard]] usize pendingScreenshots() const { return screenshotRequests_.size() + screenshots_.size(); }
    /// @brief Wait for the GPU and every screenshot in flight, and deliver them. Requests
    /// not yet recorded into a frame stay queued. Application calls it before onShutdown.
    void flushScreenshots();

    /// @brief Register an image for the debug UI: pass the id to ImGui::Image (it is an
    /// ImTextureID). `view` must stay alive until removeGuiTexture, and the image must be
    /// in `layout` whenever the UI is drawn (uploaded images are in SHADER_READ_ONLY_OPTIMAL).
    /// Refused (with a message) when the debug UI is off, `view` is null, or
    /// RendererConfig::guiMaxTextures textures are registered: an id is never handed out
    /// that would draw another texture.
    [[nodiscard]] Expected<GuiTextureId> addGuiTexture(VkImageView view,
                                                       VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    /// @brief addGuiTexture for an image's default view (all mips and layers).
    [[nodiscard]] Expected<GuiTextureId> addGuiTexture(const Image& image,
                                                       VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    /// @brief Unregister; the slot is reused once the GPU is done with the frames that
    /// drew it (it counts towards guiMaxTextures until then). Unknown ids are ignored with
    /// a warning.
    void removeGuiTexture(GuiTextureId id);
    /// @brief Registered textures, removed ones the GPU still uses included.
    [[nodiscard]] u32 guiTextureCount() const;
    /// @brief RendererConfig::guiMaxTextures (0 when the debug UI is off).
    [[nodiscard]] u32 guiTextureCapacity() const;

    // -- Engine internal (called by Application) ----------------------------------
    bool beginFrame();
    [[nodiscard]] FrameContext frameContext();
    void endFrame();
    [[nodiscard]] bool guiEnabled() const { return gui_ != nullptr; }
    /// @return true if the debug UI wants to consume this event
    bool guiProcessEvent(const SDL_Event& event);
    void guiBeginFrame();
    void guiEndFrame();

private:
    Renderer() = default;
    Expected<void> init(const RendererConfig& config, Window& window);
    Expected<void> recreateSwapchain();
    enum class BlitKind : u8 { Copy, SdrEncode, SdrEncodePremultiplied };
    Expected<PipelineHandle> blitPipeline(VkFormat format, BlitKind kind);
    void addSdrPass(RenderGraph& graph, std::string_view name, GraphImage source, GraphImage target, BlitKind kind);
    void recordScreenshots();
    void pollScreenshots(bool wait);

    struct PendingScreenshot {
        ScreenshotRequest request;
        std::optional<Error> failure; ///< refused when recorded: delivered as is
        Buffer readback;
        glm::uvec2 offset{0, 0};
        glm::uvec2 extent{0, 0};
        VkFormat format = VK_FORMAT_UNDEFINED;
        DisplayMode mode = DisplayMode::Sdr;
        f32 paperWhiteNits = 200.f;
        u64 frameIndex = 0;
        u64 timelineValue = 0; ///< frame timeline value after which the copy is done
        std::future<Expected<Screenshot>> encoding;
    };

    struct FrameSlot {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkSemaphore imageAcquired = VK_NULL_HANDLE;
        u64 timelineValue = 0; ///< value signalled by the last submit from this slot
    };

    Window* window_ = nullptr;
    std::unique_ptr<Device> device_;
    std::unique_ptr<Swapchain> swapchain_;
    std::unique_ptr<PipelineManager> pipelines_;
    PassHooks passHooks_;
    std::unique_ptr<RenderGraph> graph_;
    std::unique_ptr<GuiLayer> gui_;
    FrameSlot slots_[kFramesInFlight];
    Sampler defaultSamplers_[4];
    struct BlitPipeline {
        VkFormat format;
        BlitKind kind;
        PipelineHandle handle;
    };
    std::vector<BlitPipeline> blitPipelines_;
    std::vector<ScreenshotRequest> screenshotRequests_; ///< waiting for endFrame
    std::vector<PendingScreenshot> screenshots_;        ///< recorded, in request order
    DisplayMode requestedDisplayMode_ = DisplayMode::Sdr;
    DisplaySettings displaySettings_;
    bool hdr10Storage_ = false; ///< A2B10G10R10 UNORM supports storage writes

    PresentMode presentMode_ = PresentMode::Fifo;
    /// Set when present/acquire report OUT_OF_DATE or SUBOPTIMAL, or the present mode
    /// changes. Window resizes are detected by comparing the framebuffer size.
    bool swapchainDirty_ = false;
    bool frameActive_ = false;
    u32 slotIndex_ = 0;
    u32 imageIndex_ = 0;
    GraphImage backbuffer_;
    u64 frameIndex_ = 0;
    RendererStats stats_;
};

} // namespace iroha
