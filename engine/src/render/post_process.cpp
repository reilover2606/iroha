#include "iroha/render/post_process.hpp"

#include "iroha/core/log.hpp"
#include "iroha/core/math.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/renderer.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <optional>

namespace iroha {

namespace {

// Push constants of shaders/passes/post.slang (scalar layout).
struct TaaPush {
    u32 color, velocity, depth, history, output, linearClamp;
    f32 feedback, historyScale, clipGamma;
    u32 reset;
    glm::uvec2 size;
};
static_assert(sizeof(TaaPush) == 48);

struct HistogramPush {
    VkDeviceAddress histogram;
    u32 source;
    f32 invPreExposure, minLog2, rangeLog2;
    glm::uvec2 size;
};
static_assert(sizeof(HistogramPush) == 32);

struct ExposurePush {
    VkDeviceAddress state, histogram, lastHistogram;
    f32 minLog2, rangeLog2, lowPercentile, highPercentile, manualEv100, compensation, minEv100, maxEv100,
        deltaTime, speedBrighter, speedDarker;
    u32 mode, reset;
};
static_assert(offsetof(ExposurePush, reset) + sizeof(u32) == 76);

struct TonemapPush {
    VkDeviceAddress state;
    u32 source, target;
    f32 invPreExposure;
    u32 tonemapper, flags, frame;
    glm::uvec2 size;
};
static_assert(sizeof(TonemapPush) == 40);

struct FxaaPush {
    u32 source, target, linearClamp, pad;
    glm::uvec2 size;
};
static_assert(sizeof(FxaaPush) == 24);

constexpr u32 kFlagDither = 1;
constexpr u32 kFlagPassthrough = 2;
constexpr u32 kLinearClamp = 1; // DefaultSampler::LinearClamp

// GPU exposure buffer: ExposureState, the accumulating histogram, the last frame's copy.
constexpr u64 kStateBytes = 16;
constexpr u64 kHistogramBytes = PostProcess::kHistogramBins * sizeof(u32);
constexpr u64 kHistogramOffset = kStateBytes;
constexpr u64 kLastHistogramOffset = kStateBytes + kHistogramBytes;
constexpr u64 kExposureBytes = kStateBytes + 2 * kHistogramBytes;

} // namespace

f32 halton(u32 index, u32 base) {
    f32 f = 1.f;
    f32 r = 0.f;
    while (index > 0) {
        f /= static_cast<f32>(base);
        r += f * static_cast<f32>(index % base);
        index /= base;
    }
    return r;
}

struct PostProcess::Impl {
    Renderer& renderer;
    Device& device;
    PostProcessConfig config;

    PipelineHandle taaPso, histogramPso, exposurePso, tonemapPso, fxaaPso;
    Buffer exposure;                                  // GPU state + histograms
    Buffer readback[Renderer::kFramesInFlight];       // host copies of `exposure`
    bool readbackPending[Renderer::kFramesInFlight]{};
    bool exposureCleared = false;

    Image history[2];
    u32 historyIndex = 0; // the image written this frame
    glm::uvec2 historySize{0};
    bool historyValid = false;
    bool resetRequested = true;
    bool snapExposure = false; // resetHistory(): jump to the auto-exposure target

    f32 preExposure = 1.f;
    f32 lastPreExposure = 1.f;
    f32 deltaTime = 1.f / 60.f;
    std::optional<std::chrono::steady_clock::time_point> lastTime;
    bool taaActive = false; // this frame (set in prepare)

    PostStats stats;

    Impl(Renderer& r, const PostProcessConfig& c) : renderer(r), device(r.device()), config(c) {}

    ~Impl() {
        PipelineManager& pm = renderer.pipelines();
        for (PipelineHandle h : {taaPso, histogramPso, exposurePso, tonemapPso, fxaaPso}) {
            if (h.valid()) pm.destroy(h);
        }
        device.destroyBuffer(exposure);
        for (Buffer& b : readback) device.destroyBuffer(b);
        for (Image& img : history) device.destroyImage(img);
    }

    Expected<void> init() {
        PipelineManager& pm = renderer.pipelines();
        struct Entry {
            PipelineHandle* handle;
            const char* entry;
            const char* name;
        };
        for (const Entry& e : {Entry{&taaPso, "csTaa", "post taa"}, Entry{&histogramPso, "csHistogram", "post histogram"},
                               Entry{&exposurePso, "csExposure", "post exposure"},
                               Entry{&tonemapPso, "csTonemap", "post tonemap"}, Entry{&fxaaPso, "csFxaa", "post fxaa"}}) {
            auto p = pm.createCompute({.compute = {"passes/post", e.entry}, .debugName = e.name});
            if (!p) return Unexpected(p.error());
            *e.handle = *p;
        }
        auto b = device.createBuffer({kExposureBytes,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                      MemoryUsage::GpuOnly, "post exposure"});
        if (!b) return Unexpected(b.error());
        exposure = *b;
        for (Buffer& rb : readback) {
            auto r = device.createBuffer(
                {kExposureBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::GpuToCpu, "post exposure readback"});
            if (!r) return Unexpected(r.error());
            rb = *r;
        }
        return {};
    }

    Expected<void> ensureHistory(glm::uvec2 size) {
        if (historySize == size && history[0].valid()) return {};
        for (Image& img : history) device.destroyImage(img);
        for (Image& img : history) {
            auto made = device.createImage({.format = config.hdrFormat,
                                            .width = size.x,
                                            .height = size.y,
                                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                                            .debugName = "post taa history"});
            if (!made) return Unexpected(made.error());
            img = *made;
        }
        historySize = size;
        historyValid = false;
        return {};
    }

    void readStats(u32 slot) {
        if (!readbackPending[slot]) return;
        readbackPending[slot] = false;
        Buffer& rb = readback[slot];
        vmaInvalidateAllocation(device.allocator(), rb.allocation, 0, VK_WHOLE_SIZE);
        const auto* bytes = static_cast<const std::byte*>(rb.mapped);
        f32 st[3];
        std::memcpy(st, bytes, sizeof(st));
        stats.exposure = st[0];
        stats.ev100 = st[1];
        stats.averageLuminance = st[2];
        std::memcpy(stats.histogram.data(), bytes + kLastHistogramOffset, kHistogramBytes);
        stats.valid = true;
    }
};

PostProcess::PostProcess(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
PostProcess::~PostProcess() = default;

Expected<std::unique_ptr<PostProcess>> PostProcess::create(Renderer& renderer, const PostProcessConfig& config) {
    if (config.histogramMaxLog2 <= config.histogramMinLog2) {
        return makeError(ErrorCode::InvalidArgument, "PostProcess: empty histogram range");
    }
    auto impl = std::make_unique<Impl>(renderer, config);
    if (auto r = impl->init(); !r) return Unexpected(r.error());
    return std::unique_ptr<PostProcess>(new PostProcess(std::move(impl)));
}

void PostProcess::prepare(const FrameContext& frame, SceneView& view, glm::uvec2 renderSize) {
    Impl& s = *impl_;
    s.readStats(frame.frameSlot);

    const auto now = std::chrono::steady_clock::now();
    if (s.lastTime) {
        s.deltaTime = std::clamp(std::chrono::duration<f32>(now - *s.lastTime).count(), 0.f, 0.25f);
    }
    s.lastTime = now;

    const bool lit = view.debugView == SceneDebugView::Lit;
    const bool taa = lit && settings.antiAliasing == AntiAliasing::Taa && renderSize.x > 0 && renderSize.y > 0;
    if (taa != s.taaActive || view.resetHistory) s.resetRequested = true;
    s.taaActive = taa;

    view.jitter = glm::vec2(0.f);
    if (taa) {
        const u32 n = std::max(1u, settings.taa.jitterSamples);
        const u32 i = static_cast<u32>(frame.frameIndex % n) + 1;
        view.jitter = glm::vec2(halton(i, 2), halton(i, 3)) - 0.5f;
    }

    // Pre-exposure: the exposure this frame will most likely be displayed with. In auto
    // mode that is the last value read back (two frames old); the tonemap pass applies the
    // small difference to the current GPU value.
    s.lastPreExposure = s.preExposure;
    const ExposureSettings& e = settings.exposure;
    if (e.mode == ExposureMode::Auto && s.stats.valid && s.stats.exposure > 0.f) {
        s.preExposure = s.stats.exposure;
    } else {
        s.preExposure = exposureFromEv100(view.ev100 - e.compensation);
    }
    view.preExposure = s.preExposure;
}

void PostProcess::addPasses(FrameContext& frame, const SceneView& view, GraphImage hdr, GraphImage depth,
                            GraphImage velocity, GraphImage output) {
    Impl& s = *impl_;
    RenderGraph& graph = frame.graph;
    const GraphImageDesc& d = graph.desc(hdr);
    const glm::uvec2 size{d.width, d.height};
    const bool lit = view.debugView == SceneDebugView::Lit;
    const PostSettings& ps = settings;
    const f32 pre = s.preExposure > 0.f ? s.preExposure : 1.f;

    const GraphBuffer exposure = graph.importBuffer("post exposure", s.exposure);
    const VkBuffer exposureBuffer = s.exposure.buffer;
    const VkDeviceAddress base = s.exposure.address;

    if (!s.exposureCleared) {
        graph.addTransferPass(
            "post: clear exposure", [&](PassBuilder& b) { b.buffer(exposure, BufferAccess::TransferDst); },
            [exposureBuffer](PassContext& ctx) { vkCmdFillBuffer(ctx.cmd(), exposureBuffer, 0, kExposureBytes, 0); });
        s.exposureCleared = true;
    }

    // -- TAA.
    GraphImage resolved = hdr;
    if (s.taaActive && lit) {
        if (auto r = s.ensureHistory(size); !r) {
            log::error("PostProcess: {}", r.error().message);
        } else {
            const u32 write = s.historyIndex;
            const u32 read = 1 - write;
            const GraphImage historyIn = graph.importImage("post taa history", s.history[read]);
            const GraphImage historyOut = graph.importImage("post taa output", s.history[write]);
            TaaPush push{};
            push.linearClamp = kLinearClamp;
            push.feedback = std::clamp(ps.taa.feedback, 0.f, 0.99f);
            push.historyScale = s.lastPreExposure > 0.f ? pre / s.lastPreExposure : 1.f;
            push.clipGamma = std::max(ps.taa.clipGamma, 0.f);
            push.reset = (s.resetRequested || !s.historyValid) ? 1u : 0u;
            push.size = size;
            const PipelineHandle pso = s.taaPso;
            graph.addComputePass(
                "post: taa",
                [&](PassBuilder& b) {
                    b.sampled(hdr, ShaderStages::Compute);
                    b.sampled(velocity, ShaderStages::Compute);
                    b.sampled(depth, ShaderStages::Compute);
                    b.sampled(historyIn, ShaderStages::Compute);
                    b.storageWrite(historyOut, ShaderStages::Compute);
                },
                [=](PassContext& ctx) {
                    TaaPush p = push;
                    p.color = ctx.sampledIndex(hdr);
                    p.velocity = ctx.sampledIndex(velocity);
                    p.depth = ctx.sampledIndex(depth);
                    p.history = ctx.sampledIndex(historyIn);
                    p.output = ctx.storageIndex(historyOut);
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(p);
                    ctx.dispatchFor(size.x, size.y);
                });
            resolved = historyOut;
            s.historyIndex = read;
            s.historyValid = true;
            s.resetRequested = false;
        }
    }

    // -- Histogram and exposure (skipped for debug views: the state keeps its last value).
    const f32 minLog2 = s.config.histogramMinLog2;
    const f32 rangeLog2 = s.config.histogramMaxLog2 - s.config.histogramMinLog2;
    if (lit) {
        HistogramPush hp{};
        hp.histogram = base + kHistogramOffset;
        hp.invPreExposure = 1.f / pre;
        hp.minLog2 = minLog2;
        hp.rangeLog2 = rangeLog2;
        hp.size = size;
        const PipelineHandle histogramPso = s.histogramPso;
        graph.addComputePass(
            "post: histogram",
            [&](PassBuilder& b) {
                b.sampled(resolved, ShaderStages::Compute);
                b.buffer(exposure, BufferAccess::StorageReadWrite, ShaderStages::Compute);
            },
            [=](PassContext& ctx) {
                HistogramPush p = hp;
                p.source = ctx.sampledIndex(resolved);
                ctx.bindPipeline(histogramPso);
                ctx.pushConstants(p);
                ctx.dispatchFor(size.x, size.y, 1, 16, 16);
            });

        const ExposureSettings& e = ps.exposure;
        ExposurePush ep{};
        ep.state = base;
        ep.histogram = base + kHistogramOffset;
        ep.lastHistogram = base + kLastHistogramOffset;
        ep.minLog2 = minLog2;
        ep.rangeLog2 = rangeLog2;
        ep.lowPercentile = e.lowPercentile;
        ep.highPercentile = e.highPercentile;
        ep.manualEv100 = view.ev100 - e.compensation;
        ep.compensation = e.compensation;
        ep.minEv100 = e.minEv100;
        ep.maxEv100 = std::max(e.maxEv100, e.minEv100);
        ep.deltaTime = s.deltaTime;
        ep.speedBrighter = std::max(e.speedBrighter, 0.f);
        ep.speedDarker = std::max(e.speedDarker, 0.f);
        ep.mode = e.mode == ExposureMode::Auto ? 1u : 0u;
        ep.reset = (view.resetHistory || s.snapExposure) ? 1u : 0u;
        s.snapExposure = false;
        const PipelineHandle exposurePso = s.exposurePso;
        graph.addComputePass(
            "post: exposure",
            [&](PassBuilder& b) { b.buffer(exposure, BufferAccess::StorageReadWrite, ShaderStages::Compute); },
            [=](PassContext& ctx) {
                ctx.bindPipeline(exposurePso);
                ctx.pushConstants(ep);
                ctx.dispatch(1);
            });
    }

    // -- Tonemap (into `output`, or into an intermediate image when FXAA follows).
    const bool fxaa = ps.antiAliasing == AntiAliasing::Fxaa;
    const GraphImageDesc& od = graph.desc(output);
    const GraphImage ldr =
        fxaa ? graph.createImage("post ldr", {.format = od.format, .width = od.width, .height = od.height}) : output;
    TonemapPush tp{};
    tp.state = base;
    tp.invPreExposure = 1.f / pre;
    tp.tonemapper = static_cast<u32>(ps.tonemapper);
    tp.flags = (ps.dither ? kFlagDither : 0u) | (lit ? 0u : kFlagPassthrough);
    tp.frame = static_cast<u32>(frame.frameIndex);
    tp.size = size;
    const PipelineHandle tonemapPso = s.tonemapPso;
    graph.addComputePass(
        "post: tonemap",
        [&](PassBuilder& b) {
            b.sampled(resolved, ShaderStages::Compute);
            b.buffer(exposure, BufferAccess::StorageRead, ShaderStages::Compute);
            b.storageWrite(ldr, ShaderStages::Compute);
        },
        [=](PassContext& ctx) {
            TonemapPush p = tp;
            p.source = ctx.sampledIndex(resolved);
            p.target = ctx.storageIndex(ldr);
            ctx.bindPipeline(tonemapPso);
            ctx.pushConstants(p);
            ctx.dispatchFor(size.x, size.y);
        });

    if (fxaa) {
        const PipelineHandle fxaaPso = s.fxaaPso;
        graph.addComputePass(
            "post: fxaa",
            [&](PassBuilder& b) {
                b.sampled(ldr, ShaderStages::Compute);
                b.storageWrite(output, ShaderStages::Compute);
            },
            [=](PassContext& ctx) {
                FxaaPush p{};
                p.source = ctx.sampledIndex(ldr);
                p.target = ctx.storageIndex(output);
                p.linearClamp = kLinearClamp;
                p.size = size;
                ctx.bindPipeline(fxaaPso);
                ctx.pushConstants(p);
                ctx.dispatchFor(size.x, size.y);
            });
    }

    // -- Readback (read in prepare() once this slot comes around again).
    if (lit) {
        const u32 slot = frame.frameSlot;
        const GraphBuffer readback = graph.importBuffer("post exposure readback", s.readback[slot]);
        const VkBuffer readbackBuffer = s.readback[slot].buffer;
        graph.addTransferPass(
            "post: readback",
            [&](PassBuilder& b) {
                b.buffer(exposure, BufferAccess::TransferSrc);
                b.buffer(readback, BufferAccess::TransferDst);
            },
            [exposureBuffer, readbackBuffer](PassContext& ctx) {
                VkBufferCopy region{0, 0, kExposureBytes};
                vkCmdCopyBuffer(ctx.cmd(), exposureBuffer, readbackBuffer, 1, &region);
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
        s.readbackPending[slot] = true;
    }
}

void PostProcess::resetHistory() {
    impl_->resetRequested = true;
    impl_->historyValid = false;
    impl_->snapExposure = true;
}

const PostStats& PostProcess::stats() const { return impl_->stats; }
const PostProcessConfig& PostProcess::config() const { return impl_->config; }

} // namespace iroha
