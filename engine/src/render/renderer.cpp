#include "iroha/render/renderer.hpp"

#include "gui_layer.hpp"
#include "screenshot_io.hpp"
#include "iroha/core/log.hpp"
#include "iroha/core/time.hpp"
#include "iroha/platform/window.hpp"

#include <glm/common.hpp>
#include <glm/ext/vector_uint2_sized.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <format>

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
    graph_->setTimingsEnabled(config.gpuTimings);
    graph_->setCountersEnabled(config.gpuCounters);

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
        auto gui = GuiLayer::create(*device_, window, kGuiFormat, swapchain_->imageCount(),
                                    std::max(config.guiMaxTextures, 1u));
        if (gui) gui_ = std::move(*gui);
        else log::warn("Debug UI disabled: {}", gui.error().message);
    }
    return {};
}

Renderer::~Renderer() {
    if (!device_) return;
    device_->waitIdle();
    // Finish files in flight; callbacks are not run (Application delivers them with
    // flushScreenshots before onShutdown, while the application still exists).
    for (PendingScreenshot& s : screenshots_) {
        if (s.encoding.valid()) s.encoding.wait();
        if (s.readback.valid()) device_->destroyBuffer(s.readback);
    }
    screenshots_.clear();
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
    const f64 waitStart = monotonicSeconds();
    device_->waitFrameValue(slot.timelineValue);
    stats_.cpuWaitMs = (monotonicSeconds() - waitStart) * 1000.0;
    device_->collectGarbage();
    if (gui_) gui_->collect(device_->completedFrameValue());
    pipelines_->poll();
    pollScreenshots(false);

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
    // After everything the application drew, before the debug UI.
    recordScreenshots();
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

    graph_->execute(slot.cmd, *pipelines_, slotIndex_);
    IROHA_VK_CHECK(vkEndCommandBuffer(slot.cmd));

    const u64 signalValue = device_->currentFrameValue();

    VkSemaphoreSubmitInfo waits[2]{};
    waits[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    waits[0].semaphore = slot.imageAcquired;
    waits[0].stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    waits[1] = device_->submitSparseBinds();

    VkSemaphoreSubmitInfo signals[2]{};
    signals[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signals[0].semaphore = swapchain_->renderFinished(imageIndex_);
    signals[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    signals[1] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signals[1].semaphore = device_->frameTimeline();
    signals[1].value = signalValue;
    signals[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    // Uploads since the last frame run first.
    VkCommandBufferSubmitInfo commands[2]{};
    u32 commandCount = 0;
    for (VkCommandBuffer cmd : {device_->takeUploads(), slot.cmd}) {
        if (!cmd) continue;
        commands[commandCount] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        commands[commandCount++].commandBuffer = cmd;
    }

    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = waits[1].semaphore ? 2 : 1;
    si.pWaitSemaphoreInfos = waits;
    si.commandBufferInfoCount = commandCount;
    si.pCommandBufferInfos = commands;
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
    stats_.uploads = device_->takeUploadStats();
    stats_.gpuMs = 0.0;
    for (const auto& t : graph_->timings()) stats_.gpuMs += t.meanMs;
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

Expected<GuiTextureId> Renderer::addGuiTexture(VkImageView view, VkImageLayout layout) {
    if (!gui_) return makeError(ErrorCode::Unsupported, "GUI texture: the debug UI is off");
    return gui_->addTexture(view, layout);
}

Expected<GuiTextureId> Renderer::addGuiTexture(const Image& image, VkImageLayout layout) {
    return addGuiTexture(image.view, layout);
}

void Renderer::removeGuiTexture(GuiTextureId id) {
    if (!gui_ || !gui_->removeTexture(id)) log::warn("removeGuiTexture: unknown GUI texture {:#x}", id);
}

u32 Renderer::guiTextureCount() const { return gui_ ? gui_->textureCount() : 0; }
u32 Renderer::guiTextureCapacity() const { return gui_ ? gui_->maxTextures() : 0; }

bool Renderer::guiProcessEvent(const SDL_Event& event) { return gui_ ? gui_->processEvent(event) : false; }
void Renderer::guiBeginFrame() {
    if (gui_) gui_->beginFrame();
}
void Renderer::guiEndFrame() {
    if (gui_) gui_->endFrame();
}

// -- Screenshots ------------------------------------------------------------------------

Expected<void> Renderer::requestScreenshot(ScreenshotRequest request) {
    if (request.path.empty() && !request.onComplete) {
        return makeError(ErrorCode::InvalidArgument, "Screenshot: no file and no callback to deliver it to");
    }
    if (!request.path.empty() && !detail::screenshotFileSupported(request.path)) {
        return makeError(ErrorCode::InvalidArgument, "Screenshot: '{}' is not a .png or .ppm file",
                         request.path.string());
    }
    if (request.region && (request.region->size.x == 0 || request.region->size.y == 0)) {
        return makeError(ErrorCode::InvalidArgument, "Screenshot: empty region ({} x {})", request.region->size.x,
                         request.region->size.y);
    }
    if ((swapchain_->usage() & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0) {
        return makeError(ErrorCode::Unsupported, "Screenshot: the swapchain's images cannot be copied from");
    }
    screenshotRequests_.push_back(std::move(request));
    return {};
}

void Renderer::recordScreenshots() {
    if (screenshotRequests_.empty()) return;
    const VkExtent2D ext = swapchain_->extent();
    const glm::u64vec2 screen{ext.width, ext.height};
    const VkFormat format = swapchain_->format();
    const u32 texel = detail::screenshotTexelSize(format);
    for (ScreenshotRequest& request : screenshotRequests_) {
        PendingScreenshot& s = screenshots_.emplace_back();
        s.request = std::move(request);
        s.frameIndex = frameIndex_;
        s.format = format;
        s.mode = displayMode();
        s.paperWhiteNits = displaySettings_.paperWhiteNits;
        // The region, clipped to the screen (in 64 bits: offset + size may overflow).
        glm::u64vec2 lo{0, 0};
        glm::u64vec2 hi = screen;
        if (s.request.region) {
            lo = glm::min(glm::u64vec2(s.request.region->offset), screen);
            hi = glm::min(glm::u64vec2(s.request.region->offset) + glm::u64vec2(s.request.region->size), screen);
        }
        if (texel == 0) {
            s.failure = Error{ErrorCode::Unsupported,
                              std::format("Screenshot: backbuffer format {} cannot be read", static_cast<int>(format))};
            continue;
        }
        if (hi.x <= lo.x || hi.y <= lo.y) {
            s.failure = Error{ErrorCode::InvalidArgument,
                              std::format("Screenshot: the region is off the {} x {} screen", screen.x, screen.y)};
            continue;
        }
        s.offset = glm::uvec2(lo);
        s.extent = glm::uvec2(hi - lo);
        auto buffer = device_->createBuffer({.size = u64(s.extent.x) * s.extent.y * texel,
                                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                             .memory = MemoryUsage::GpuToCpu,
                                             .debugName = "screenshot"});
        if (!buffer) {
            s.failure = buffer.error();
            continue;
        }
        s.readback = *buffer;
        s.timelineValue = device_->currentFrameValue();

        const GraphImage source = backbuffer_;
        const GraphBuffer target = graph_->importBuffer("screenshot", s.readback);
        const glm::uvec2 offset = s.offset;
        const glm::uvec2 extent = s.extent;
        graph_->addTransferPass(
            "screenshot",
            [&](PassBuilder& b) {
                b.transferSrc(source);
                b.buffer(target, BufferAccess::TransferDst);
            },
            [source, target, offset, extent](PassContext& ctx) {
                VkBufferImageCopy region{};
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageOffset = {static_cast<i32>(offset.x), static_cast<i32>(offset.y), 0};
                region.imageExtent = {extent.x, extent.y, 1};
                vkCmdCopyImageToBuffer(ctx.cmd(), ctx.image(source).image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       ctx.buffer(target).buffer, 1, &region);
                // Visible to the host once the frame's timeline value is reached.
                VkMemoryBarrier2 toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                toHost.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &toHost;
                vkCmdPipelineBarrier2(ctx.cmd(), &dep);
            });
    }
    screenshotRequests_.clear();
}

void Renderer::pollScreenshots(bool wait) {
    if (screenshots_.empty()) return;
    const u64 completed = device_->completedFrameValue();
    // Start encoding what the GPU has finished (a worker thread converts the texels and
    // writes the file), then deliver finished ones in request order.
    for (PendingScreenshot& s : screenshots_) {
        if (s.failure || s.encoding.valid() || s.timelineValue > completed) continue;
        vmaInvalidateAllocation(device_->allocator(), s.readback.allocation, 0, VK_WHOLE_SIZE);
        Screenshot shot;
        shot.offset = s.offset;
        shot.extent = s.extent;
        shot.source = s.mode;
        shot.frameIndex = s.frameIndex;
        shot.path = s.request.path;
        s.encoding = std::async(std::launch::async, [shot = std::move(shot), texels = s.readback.mapped,
                                                     format = s.format, paperWhite = s.paperWhiteNits]() mutable
                                -> Expected<Screenshot> {
            shot.pixels = detail::encodeScreenshot(texels, shot.extent, format, shot.source, paperWhite);
            if (!shot.path.empty()) {
                if (auto written = detail::writeScreenshot(shot.path, shot.extent, shot.pixels); !written) {
                    return Unexpected(written.error());
                }
            }
            return shot;
        });
    }
    while (!screenshots_.empty()) {
        PendingScreenshot& s = screenshots_.front();
        Expected<Screenshot> result = Unexpected(Error{});
        if (s.failure) {
            result = Unexpected(*s.failure);
        } else {
            if (!s.encoding.valid()) break; // the GPU is not done with it
            if (!wait && s.encoding.wait_for(std::chrono::seconds(0)) != std::future_status::ready) break;
            result = s.encoding.get();
        }
        if (s.readback.valid()) device_->destroyBuffer(s.readback);
        ScreenshotRequest request = std::move(s.request);
        screenshots_.erase(screenshots_.begin());
        if (request.onComplete) {
            request.onComplete(result);
        } else if (result) {
            log::info("Screenshot: {} x {} pixels of frame {} written to '{}'", result->extent.x, result->extent.y,
                      result->frameIndex, result->path.string());
        } else {
            log::error("{}", result.error().message);
        }
    }
}

void Renderer::flushScreenshots() {
    if (screenshots_.empty()) return;
    device_->waitIdle();
    pollScreenshots(true);
}

} // namespace iroha
