#include "iroha/render/renderer.hpp"

#include "gui_layer.hpp"
#include "iroha/core/log.hpp"
#include "iroha/core/time.hpp"
#include "iroha/platform/window.hpp"

#include <filesystem>

namespace iroha {

namespace {
constexpr VkFormat kGuiFormat = VK_FORMAT_R8G8B8A8_UNORM;
} // namespace

Expected<std::unique_ptr<Renderer>> Renderer::create(const RendererConfig& config, Window& window) {
    std::unique_ptr<Renderer> r(new Renderer());
    if (auto res = r->init(config, window); !res) return Unexpected(res.error());
    return r;
}

Expected<void> Renderer::init(const RendererConfig& config, Window& window) {
    window_ = &window;
    presentMode_ = config.presentMode;
    requestedDisplayMode_ = config.displayMode;
    displaySettings_ = config.display;

    auto device = Device::create(config.device, window);
    if (!device) return Unexpected(device.error());
    device_ = std::move(*device);

    swapchain_ = std::make_unique<Swapchain>(*device_);
    const auto fb = window.framebufferSize();
    if (auto r = swapchain_->recreate(std::max(fb.x, 1u), std::max(fb.y, 1u), presentMode_, requestedDisplayMode_);
        !r)
        return r;
    swapchain_->setHdrMetadata(displaySettings_);

    VkFormatProperties a2b10{};
    vkGetPhysicalDeviceFormatProperties(device_->physicalDevice(), VK_FORMAT_A2B10G10R10_UNORM_PACK32, &a2b10);
    hdr10Storage_ = (a2b10.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;

    pipelines_ = std::make_unique<PipelineManager>(*device_);
    for (const auto& dir : config.shaderSearchPaths) {
        if (!pipelines_->addSearchPath(dir)) log::warn("Shader search path '{}' is not a folder", dir.string());
    }
    for (const auto& dir : config.shaderSourceDirs) pipelines_->addSourcePath(dir);
    if (config.shaderHotReload) {
        std::vector<std::filesystem::path> dirs = config.shaderSourceDirs;
#ifdef IROHA_ENGINE_SHADER_SOURCE_DIR
        dirs.insert(dirs.begin(), std::filesystem::path(IROHA_ENGINE_SHADER_SOURCE_DIR));
#endif
        pipelines_->setHotReload(true, std::move(dirs));
    }

    graph_ = std::make_unique<RenderGraph>(*device_);

    for (u32 i = 0; i < kFramesInFlight; ++i) {
        auto& s = slots_[i];
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pi.queueFamilyIndex = device_->graphicsQueueFamily();
        IROHA_VK_TRY(vkCreateCommandPool(device_->handle(), &pi, nullptr, &s.pool));

        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = s.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        IROHA_VK_TRY(vkAllocateCommandBuffers(device_->handle(), &ai, &s.cmd));

        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        IROHA_VK_TRY(vkCreateSemaphore(device_->handle(), &si, nullptr, &s.imageAcquired));
    }

    // Default samplers, in DefaultSampler order (shaders hard-code these indices).
    auto makeDefault = [](VkFilter filter, VkSamplerAddressMode address, f32 anisotropy, const char* name) {
        SamplerDesc d = SamplerDesc::withAddressMode(address);
        d.magFilter = d.minFilter = filter;
        d.mipmapMode = filter == VK_FILTER_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
        d.maxAnisotropy = anisotropy;
        d.debugName = name;
        return d;
    };
    const SamplerDesc defaults[4] = {
        makeDefault(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, 16.f, "linear repeat"),
        makeDefault(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.f, "linear clamp"),
        makeDefault(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, 1.f, "nearest repeat"),
        makeDefault(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.f, "nearest clamp"),
    };
    for (u32 i = 0; i < 4; ++i) {
        auto s = device_->createSampler(defaults[i]);
        if (!s) return Unexpected(s.error());
        IROHA_VERIFY(s->index == i, "default sampler {} landed in bindless slot {}", i, s->index);
        defaultSamplers_[i] = *s;
    }

    if (config.enableGui) {
        // The UI is drawn into an RGBA8 layer and composited onto the backbuffer, which
        // works for every display mode (and mode changes) with one ImGui pipeline.
        auto gui = GuiLayer::create(*device_, window, kGuiFormat, swapchain_->imageCount());
        if (gui) gui_ = std::move(*gui);
        else log::warn("Debug UI disabled: {}", gui.error().message);
    }
    return {};
}

Renderer::~Renderer() {
    if (!device_) return;
    device_->waitIdle();
    gui_.reset();
    for (const BlitPipeline& b : blitPipelines_) pipelines_->destroy(b.handle);
    if (graph_) graph_->releaseAll();
    graph_.reset();
    pipelines_.reset();
    for (auto& s : defaultSamplers_) device_->destroySampler(s);
    for (auto& s : slots_) {
        if (s.imageAcquired) vkDestroySemaphore(device_->handle(), s.imageAcquired, nullptr);
        if (s.pool) vkDestroyCommandPool(device_->handle(), s.pool, nullptr);
    }
    swapchain_.reset();
    device_.reset(); // flushes the deletion queue
}

const Sampler& Renderer::sampler(DefaultSampler which) const {
    return defaultSamplers_[static_cast<u32>(which)];
}

void Renderer::setPresentMode(PresentMode mode) {
    if (mode == presentMode_) return;
    presentMode_ = mode;
    swapchainDirty_ = true;
}

void Renderer::setDisplayMode(DisplayMode mode) {
    if (mode == requestedDisplayMode_) return;
    requestedDisplayMode_ = mode;
    swapchainDirty_ = true;
}

void Renderer::setDisplaySettings(const DisplaySettings& settings) {
    displaySettings_ = settings;
    displaySettings_.paperWhiteNits = std::max(displaySettings_.paperWhiteNits, 1.f);
    displaySettings_.peakNits = std::max(displaySettings_.peakNits, displaySettings_.paperWhiteNits);
    displaySettings_.minNits = std::max(displaySettings_.minNits, 0.f);
    swapchain_->setHdrMetadata(displaySettings_);
}

VkFormat Renderer::displayTargetFormat(DisplayMode mode) const {
    switch (mode) {
    case DisplayMode::Hdr10: return hdr10Storage_ ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R16G16B16A16_SFLOAT;
    case DisplayMode::ScRgb: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case DisplayMode::Sdr: break;
    }
    return VK_FORMAT_R8G8B8A8_UNORM;
}

Expected<void> Renderer::recreateSwapchain() {
    const auto fb = window_->framebufferSize();
    if (fb.x == 0 || fb.y == 0) return makeError(ErrorCode::PlatformError, "zero-sized framebuffer");
    auto r = swapchain_->recreate(fb.x, fb.y, presentMode_, requestedDisplayMode_);
    if (r) {
        ++stats_.swapchainRecreations;
        swapchain_->setHdrMetadata(displaySettings_);
    }
    return r;
}

bool Renderer::beginFrame() {
    IROHA_ASSERT(!frameActive_, "beginFrame called twice");
    const auto fb = window_->framebufferSize();
    if (fb.x == 0 || fb.y == 0) return false;

    const VkExtent2D ext = swapchain_->extent();
    if (swapchainDirty_ || ext.width != fb.x || ext.height != fb.y) {
        if (auto r = recreateSwapchain(); !r) {
            log::warn("Swapchain recreation failed: {}", r.error().message);
            return false;
        }
        swapchainDirty_ = false;
    }

    FrameSlot& slot = slots_[slotIndex_];
    // Wait until the GPU has finished the last frame submitted from this slot; with two
    // slots, the CPU runs at most one frame ahead of the GPU.
    device_->waitFrameValue(slot.timelineValue);
    device_->collectGarbage();
    pipelines_->poll();

    auto index = swapchain_->acquire(slot.imageAcquired);
    if (!index) {
        swapchainDirty_ = true;
        return false;
    }
    imageIndex_ = *index;

    IROHA_VK_CHECK(vkResetCommandPool(device_->handle(), slot.pool, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    IROHA_VK_CHECK(vkBeginCommandBuffer(slot.cmd, &bi));

    graph_->reset();
    backbuffer_ = graph_->importSwapchainImage(swapchain_->image(imageIndex_), swapchain_->view(imageIndex_),
                                               swapchain_->format(), swapchain_->extent());
    frameActive_ = true;
    return true;
}

FrameContext Renderer::frameContext() {
    IROHA_ASSERT(frameActive_, "frameContext outside beginFrame/endFrame");
    const VkExtent2D ext = swapchain_->extent();
    return FrameContext{*this, *graph_, backbuffer_, swapchain_->format(), displayOutput(),
                        {ext.width, ext.height}, frameIndex_, slotIndex_};
}

void Renderer::endFrame() {
    IROHA_ASSERT(frameActive_, "endFrame without beginFrame");
    const f64 t0 = monotonicSeconds();
    FrameSlot& slot = slots_[slotIndex_];

    if (!graph_->isWritten(backbuffer_)) {
        const GraphImage bb = backbuffer_;
        graph_->addGraphicsPass(
            "clear backbuffer", [bb](PassBuilder& b) { b.color(bb, LoadOp::Clear, {0.02f, 0.02f, 0.025f, 1.f}); },
            nullptr);
    }
    if (gui_ && gui_->hasDrawData()) {
        // ImGui blends sRGB-encoded colors; drawn onto transparent black, the layer holds
        // premultiplied color and coverage, which composites onto any encoding.
        const VkExtent2D ext = swapchain_->extent();
        const GraphImage ui =
            graph_->createImage("debug ui layer", {.format = kGuiFormat, .width = ext.width, .height = ext.height});
        GuiLayer* gui = gui_.get();
        graph_->addGraphicsPass(
            "debug ui", [ui](PassBuilder& b) { b.color(ui, LoadOp::Clear, {0.f, 0.f, 0.f, 0.f}); },
            [gui](PassContext& ctx) { gui->record(ctx.cmd()); });
        addSdrPass(*graph_, "debug ui composite", ui, backbuffer_, BlitKind::SdrEncodePremultiplied);
    }

    graph_->execute(slot.cmd, *pipelines_);
    IROHA_VK_CHECK(vkEndCommandBuffer(slot.cmd));

    const u64 signalValue = device_->currentFrameValue();

    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = slot.imageAcquired;
    wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    VkSemaphoreSubmitInfo signals[2]{};
    signals[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signals[0].semaphore = swapchain_->renderFinished(imageIndex_);
    signals[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    signals[1] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signals[1].semaphore = device_->frameTimeline();
    signals[1].value = signalValue;
    signals[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = slot.cmd;

    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = 1;
    si.pWaitSemaphoreInfos = &wait;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 2;
    si.pSignalSemaphoreInfos = signals;
    IROHA_VK_CHECK(vkQueueSubmit2(device_->graphicsQueue(), 1, &si, VK_NULL_HANDLE));

    slot.timelineValue = signalValue;
    device_->advanceFrameValue();

    if (!swapchain_->present(imageIndex_)) swapchainDirty_ = true;

    frameActive_ = false;
    slotIndex_ = (slotIndex_ + 1) % kFramesInFlight;
    ++frameIndex_;

    const auto& gs = graph_->stats();
    stats_.cpuRecordMs = (monotonicSeconds() - t0) * 1000.0;
    stats_.passes = gs.passes;
    stats_.barriers = gs.barriers;
    stats_.transientImages = gs.transientImages;
    stats_.transientBytes = gs.transientBytes;
    stats_.pendingDeletions = device_->deletionQueue().pending();
    stats_.bindlessUsed = device_->bindless().used();
    stats_.framesRendered = frameIndex_;
}

Expected<PipelineHandle> Renderer::blitPipeline(VkFormat format, BlitKind kind) {
    for (const BlitPipeline& b : blitPipelines_) {
        if (b.format == format && b.kind == kind) return b.handle;
    }
    GraphicsPipelineDesc d;
    d.vertex = {"passes/fullscreen", "vsMain"};
    d.fragment = {"passes/blit", kind == BlitKind::Copy ? "psBlit" : "psBlitSdr"};
    d.colorFormats = {format};
    if (kind == BlitKind::SdrEncodePremultiplied) d.blend = {BlendState::premultipliedAlpha()};
    d.debugName = kind == BlitKind::Copy ? "blit" : kind == BlitKind::SdrEncode ? "blit sdr" : "composite sdr";
    auto h = pipelines_->createGraphics(d);
    if (!h) return h;
    blitPipelines_.push_back({format, kind, *h});
    return h;
}

void Renderer::addSdrBlitPass(RenderGraph& graph, std::string_view name, GraphImage source, GraphImage target) {
    if (displayMode() == DisplayMode::Sdr) {
        addBlitPass(graph, name, source, target);
        return;
    }
    addSdrPass(graph, name, source, target, BlitKind::SdrEncode);
}

void Renderer::addSdrPass(RenderGraph& graph, std::string_view name, GraphImage source, GraphImage target,
                          BlitKind kind) {
    auto pso = blitPipeline(graph.desc(target).format, kind);
    if (!pso) {
        log::error("{}: {}", name, pso.error().message);
        return;
    }
    const PipelineHandle handle = *pso;
    const BindlessIndex samplerIndex = sampler(DefaultSampler::LinearClamp).index;
    const u32 mode = static_cast<u32>(displayMode());
    const f32 nits = displaySettings_.paperWhiteNits;
    const u32 premultiplied = kind == BlitKind::SdrEncodePremultiplied ? 1u : 0u;
    graph.addGraphicsPass(
        name,
        [=](PassBuilder& b) {
            b.sampled(source, ShaderStages::Fragment);
            b.color(target, premultiplied ? LoadOp::Load : LoadOp::DontCare);
        },
        [=](PassContext& ctx) {
            struct {
                u32 source;
                u32 sampler;
                u32 mode;
                f32 paperWhiteNits;
                u32 premultiplied;
            } push{ctx.sampledIndex(source), samplerIndex, mode, nits, premultiplied};
            ctx.bindPipeline(handle);
            ctx.pushConstants(push);
            ctx.drawFullscreen();
        });
}

void Renderer::addBlitPass(RenderGraph& graph, std::string_view name, GraphImage source, GraphImage target) {
    auto pso = blitPipeline(graph.desc(target).format, BlitKind::Copy);
    if (!pso) {
        log::error("addBlitPass: {}", pso.error().message);
        return;
    }
    const PipelineHandle handle = *pso;
    const BindlessIndex samplerIndex = sampler(DefaultSampler::LinearClamp).index;
    graph.addGraphicsPass(
        name,
        [=](PassBuilder& b) {
            b.sampled(source, ShaderStages::Fragment);
            b.color(target, LoadOp::DontCare);
        },
        [=](PassContext& ctx) {
            struct {
                u32 source;
                u32 sampler;
            } push{ctx.sampledIndex(source), samplerIndex};
            ctx.bindPipeline(handle);
            ctx.pushConstants(push);
            ctx.drawFullscreen();
        });
}

bool Renderer::guiProcessEvent(const SDL_Event& event) { return gui_ ? gui_->processEvent(event) : false; }
void Renderer::guiBeginFrame() {
    if (gui_) gui_->beginFrame();
}
void Renderer::guiEndFrame() {
    if (gui_) gui_->endFrame();
}

} // namespace iroha
