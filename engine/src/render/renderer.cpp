#include "iroha/render/renderer.hpp"

#include "gui_layer.hpp"
#include "iroha/core/log.hpp"
#include "iroha/core/time.hpp"
#include "iroha/platform/window.hpp"

#include <filesystem>

namespace iroha {

Expected<std::unique_ptr<Renderer>> Renderer::create(const RendererConfig& config, Window& window) {
    std::unique_ptr<Renderer> r(new Renderer());
    if (auto res = r->init(config, window); !res) return Unexpected(res.error());
    return r;
}

Expected<void> Renderer::init(const RendererConfig& config, Window& window) {
    window_ = &window;
    presentMode_ = config.presentMode;

    auto device = Device::create(config.device, window);
    if (!device) return Unexpected(device.error());
    device_ = std::move(*device);

    swapchain_ = std::make_unique<Swapchain>(*device_);
    const auto fb = window.framebufferSize();
    if (auto r = swapchain_->recreate(std::max(fb.x, 1u), std::max(fb.y, 1u), presentMode_); !r) return r;

    pipelines_ = std::make_unique<PipelineManager>(*device_);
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
    const SamplerDesc defaults[4] = {
        {VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, 16.f,
         false, VK_COMPARE_OP_ALWAYS, VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, "linear repeat"},
        {VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.f,
         false, VK_COMPARE_OP_ALWAYS, VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, "linear clamp"},
        {VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, 1.f,
         false, VK_COMPARE_OP_ALWAYS, VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, "nearest repeat"},
        {VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         1.f, false, VK_COMPARE_OP_ALWAYS, VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, "nearest clamp"},
    };
    for (u32 i = 0; i < 4; ++i) {
        auto s = device_->createSampler(defaults[i]);
        if (!s) return Unexpected(s.error());
        IROHA_VERIFY(s->index == i, "default sampler {} landed in bindless slot {}", i, s->index);
        defaultSamplers_[i] = *s;
    }

    if (config.enableGui) {
        auto gui = GuiLayer::create(*device_, window, swapchain_->format(), swapchain_->imageCount());
        if (gui) gui_ = std::move(*gui);
        else log::warn("Debug UI disabled: {}", gui.error().message);
    }
    return {};
}

Renderer::~Renderer() {
    if (!device_) return;
    device_->waitIdle();
    gui_.reset();
    for (auto& [format, handle] : blitPipelines_) pipelines_->destroy(handle);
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

Expected<void> Renderer::recreateSwapchain() {
    const auto fb = window_->framebufferSize();
    if (fb.x == 0 || fb.y == 0) return makeError(ErrorCode::PlatformError, "zero-sized framebuffer");
    auto r = swapchain_->recreate(fb.x, fb.y, presentMode_);
    if (r) ++stats_.swapchainRecreations;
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
    return FrameContext{*this, *graph_, backbuffer_, swapchain_->format(), {ext.width, ext.height},
                        frameIndex_, slotIndex_};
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
        const GraphImage bb = backbuffer_;
        GuiLayer* gui = gui_.get();
        graph_->addGraphicsPass(
            "debug ui", [bb](PassBuilder& b) { b.color(bb, LoadOp::Load); },
            [gui](PassContext& ctx) { gui->record(ctx.cmd()); });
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

Expected<PipelineHandle> Renderer::blitPipeline(VkFormat format) {
    for (auto& [f, h] : blitPipelines_) {
        if (f == format) return h;
    }
    GraphicsPipelineDesc d;
    d.vertex = {"passes/fullscreen", "vsMain"};
    d.fragment = {"passes/blit", "psBlit"};
    d.colorFormats = {format};
    d.debugName = "blit";
    auto h = pipelines_->createGraphics(d);
    if (!h) return h;
    blitPipelines_.emplace_back(format, *h);
    return h;
}

void Renderer::addBlitPass(RenderGraph& graph, std::string_view name, GraphImage source, GraphImage target) {
    auto pso = blitPipeline(graph.desc(target).format);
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
