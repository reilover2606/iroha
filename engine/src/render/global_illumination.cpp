#include "global_illumination.hpp"

#include "iroha/core/log.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>

namespace iroha {

namespace {
constexpr u32 kIrradianceTile = 8;  // passes/gi.slang: 6 texels and a border
constexpr u32 kDistanceTile = 16;   // 14 texels and a border
constexpr u32 kSettledTurns = 48;
} // namespace

GlobalIllumination::~GlobalIllumination() {
    reset();
    PipelineManager& pm = renderer_.pipelines();
    for (PipelineHandle* p : {&tracePso_, &irradiancePso_, &distancePso_, &classifyPso_, &probeLightPso_, &screenPso_, &debugPso_}) pm.destroy(*p);
}

void GlobalIllumination::reset() {
    device_.destroyImage(irradiance_);
    device_.destroyImage(distance_);
    device_.destroyBuffer(probes_);
    device_.destroyBuffer(probeLight_);
    for (Image& img : screen_) device_.destroyImage(img);
    screenSize_ = glm::uvec2(0);
    screenFailed_ = false;
    device_.destroyBuffer(stats_);
    device_.destroyBuffer(rays_);
    cleared_ = false;
    cascades_ = {};
    cascadeCount_ = 0;
    updates_.clear();
    settledTaken_ = false;
}

bool GlobalIllumination::ensure() {
    if (failed_) return false;
    auto fail = [&](const Error& e) {
        log::error("GpuScene: global illumination: {}", e.message);
        reset();
        failed_ = true;
        return false;
    };
    if (!tracePso_.valid()) {
        PipelineManager& pm = renderer_.pipelines();
        const std::pair<PipelineHandle*, const char*> psos[] = {{&irradiancePso_, "csIrradiance"},
                                                                {&distancePso_, "csDistance"},
                                                                {&classifyPso_, "csClassify"},
                                                                {&probeLightPso_, "csProbeLight"},
                                                                {&screenPso_, "csScreen"},
                                                                {&tracePso_, "csTrace"}};
        for (const auto& [pso, entry] : psos) {
            if (pso->valid()) continue;
            auto made = pm.createCompute({.compute = {"passes/gi", entry}, .debugName = std::string("scene gi ") + entry});
            if (!made) return fail(made.error());
            *pso = *made;
        }
        GraphicsPipelineDesc debug;
        debug.vertex = {"passes/gi", "vsProbe"};
        debug.fragment = {"passes/gi", "psProbe"};
        debug.colorFormats = {colorFormat_};
        debug.depthFormat = GpuScene::kDepthFormat;
        debug.cullMode = VK_CULL_MODE_NONE;
        debug.depthTest = true;
        debug.depthWrite = true;
        debug.debugName = "scene gi probes";
        auto made = pm.createGraphics(debug);
        if (!made) return fail(made.error());
        debugPso_ = *made;
    }
    if (irradiance_.valid()) return true;

    // The atlases: x by z tiles across, y by every cascade down.
    const u32 limit = device_.info().limits.maxImageDimension2D;
    while (counts_.x * counts_.z * kDistanceTile > limit || counts_.y * gpu::kGiMaxCascades * kDistanceTile > limit) {
        counts_ = glm::max(counts_ - glm::uvec3(1), glm::uvec3(4));
    }
    const u32 across = counts_.x * counts_.z, down = counts_.y * gpu::kGiMaxCascades;
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    auto irradiance = device_.createImage({.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                           .width = across * kIrradianceTile,
                                           .height = down * kIrradianceTile,
                                           .usage = usage,
                                           .debugName = "gi irradiance"});
    if (!irradiance) return fail(irradiance.error());
    irradiance_ = *irradiance;
    auto distance = device_.createImage({.format = VK_FORMAT_R16G16_SFLOAT,
                                         .width = across * kDistanceTile,
                                         .height = down * kDistanceTile,
                                         .usage = usage,
                                         .debugName = "gi distance"});
    if (!distance) return fail(distance.error());
    distance_ = *distance;
    auto probes = device_.createBuffer({u64(probeCount()) * gpu::kGiMaxCascades * sizeof(gpu::GiProbe),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuOnly, "gi probes"});
    if (!probes) return fail(probes.error());
    probes_ = *probes;
    auto stats = device_.createBuffer({u64(probeCount()) * gpu::kGiMaxCascades * gpu::kGiStatsSize + kCountsBytes,
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       MemoryUsage::GpuOnly, "gi probe stats"});
    if (!stats) return fail(stats.error());
    stats_ = *stats;
    auto light = device_.createBuffer({u64(probeCount()) * gpu::kGiMaxCascades * gpu::kGiProbeLightSize,
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuOnly, "gi probe light"});
    if (!light) return fail(light.error());
    probeLight_ = *light;
    return true;
}

void GlobalIllumination::prepare(const FrameInput& in, gpu::Gi out[2]) {
    const GlobalIlluminationSettings& set = in.settings;
    const u32 cascadeCount = std::clamp(set.cascades, 1u, gpu::kGiMaxCascades);
    const f32 spacing = std::max(set.spacing, 0.05f);
    if (cascadeCount != cascadeCount_ || spacing != spacing_) {
        cascades_ = {};
        cascadeCount_ = cascadeCount;
        spacing_ = spacing;
        next_ = 1;
        settledTaken_ = false;
    }
    rayCount_ = std::clamp((set.raysPerProbe + 31) / 32 * 32, 32u, 512u);

    // The finest cascade every frame, the others in turn.
    const u32 perFrame = std::clamp(set.cascadesPerFrame, 1u, cascadeCount);
    updates_.clear();
    if (perFrame == 1) {
        next_ %= cascadeCount;
        updates_.push_back(cascades_[0].valid ? next_ : 0u);
        next_ = (next_ + 1) % cascadeCount;
    } else {
        updates_.push_back(0);
        for (u32 k = 1; k < perFrame; ++k) {
            if (next_ == 0 || next_ >= cascadeCount) next_ = 1;
            updates_.push_back(next_++);
        }
    }
    const u64 rays = u64(updates_.size()) * probeCount() * (kFixedRays + rayCount_) * sizeof(glm::uvec2);
    if (!rays_.valid() || rays_.size < rays) {
        device_.destroyBuffer(rays_);
        auto made = device_.createBuffer({rays, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuOnly, "gi rays"});
        if (!made) {
            log::error("GpuScene: global illumination rays: {}", made.error().message);
            updates_.clear();
        } else {
            rays_ = *made;
        }
    }

    gpu::Gi g{};
    g.counts = counts_;
    g.cascadeCount = cascadeCount;
    g.irradiance = irradiance_.sampledIndex;
    g.distance = distance_.sampledIndex;
    g.irradianceOut = irradiance_.storageIndex;
    g.distanceOut = distance_.storageIndex;
    g.irradianceTexel = 1.f / glm::vec2(irradiance_.extent.width, irradiance_.extent.height);
    g.distanceTexel = 1.f / glm::vec2(distance_.extent.width, distance_.extent.height);
    g.probes = probes_.address;
    g.indices = in.indices;
    g.lights = in.lights;
    g.rays = rays_.address;
    g.stats = stats_.address;
    g.probeLight = probeLight_.address;
    g.tlas = in.tlas;
    g.rayCount = rayCount_;
    g.fixedRayCount = kFixedRays;
    g.localLightCount = in.localLights;
    g.frame = in.frame;
    g.intensity = std::max(set.intensity, 0.f);
    g.hysteresis = std::clamp(set.hysteresis, 0.f, 0.995f);
    g.rayDistance = std::max(set.rayDistance, 1.f);
    g.normalBias = std::max(set.normalBias, 0.f);
    g.viewBias = std::max(set.viewBias, 0.f);
    g.maxRadiance = 100.f;
    g.specularOcclusion = set.specularOcclusion ? 1u : 0u;

    auto writeWindow = [&](gpu::Gi& to, u32 c) {
        const f64 step = static_cast<f64>(spacing) * static_cast<f64>(1u << c);
        const Cascade& k = cascades_[c];
        to.origin[c] = glm::vec4(glm::vec3(glm::dvec3(k.cell) * step), static_cast<f32>(step));
        to.cell[c] = glm::ivec4(k.cell, k.valid ? 1 : 0);
        to.scale[c].x = in.preExposure / std::max(k.preExposure, 1e-30f);
    };
    for (u32 c = 0; c < cascadeCount; ++c) writeWindow(g, c);
    out[1] = g; // the grids as they are: what this frame's rays read

    for (usize k = 0; k < updates_.size(); ++k) {
        const u32 c = updates_[k];
        Cascade& cascade = cascades_[c];
        g.oldCell[c] = glm::ivec4(cascade.cell, cascade.valid ? 1 : 0);
        const f64 step = static_cast<f64>(spacing) * static_cast<f64>(1u << c);
        cascade.cell = glm::ivec3(glm::floor(in.camera / step - 0.5 * glm::dvec3(counts_ - 1u) + 0.5));
        // The light stays in the pre-exposure it was stored in until this frame's is far from
        // it: then every probe is updated, resting ones too, and rescaled.
        const f32 before = cascade.preExposure;
        const f32 drift = in.preExposure / std::max(before, 1e-30f);
        const bool rescale = !cascade.valid || drift > 1.5f || drift < 1.f / 1.5f;
        if (rescale) cascade.preExposure = in.preExposure;
        cascade.valid = true;
        ++cascade.turn;
        writeWindow(g, c);
        g.scale[c].y = cascade.preExposure / std::max(before, 1e-30f);
        g.scale[c].z = rescale ? 1.f : 0.f;
        g.scale[c].w = cascade.preExposure / std::max(in.preExposure, 1e-30f);
        g.turn[c] = glm::uvec4(cascade.turn, static_cast<u32>(k) * probeCount() * (kFixedRays + rayCount_), 0, 0);
    }
    out[0] = g;
}

bool GlobalIllumination::takeSettled() {
    if (settledTaken_ || cascades_[0].turn < kSettledTurns) return false;
    settledTaken_ = true;
    return true;
}

void GlobalIllumination::addPasses(RenderGraph& graph, u64 globals, VkBuffer readback, u64 readbackOffset) {
    if (updates_.empty()) return;
    constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    constexpr VkPipelineStageFlags2 kReaders =
        kCompute | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    constexpr VkAccessFlags2 kStorageRead = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    constexpr VkAccessFlags2 kStorageWrite = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

    // The atlases and buffers live outside the graph: these passes order their own work and
    // leave the atlases readable by every later shader.
    struct Barrier {
        VkCommandBuffer cmd;
        std::array<VkImage, 2> images;
        void memory(VkPipelineStageFlags2 src, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dst,
                    VkAccessFlags2 dstAccess) const {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = src;
            mb.srcAccessMask = srcAccess;
            mb.dstStageMask = dst;
            mb.dstAccessMask = dstAccess;
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &di);
        }
        void layouts(VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 src, VkAccessFlags2 srcAccess,
                     VkPipelineStageFlags2 dst, VkAccessFlags2 dstAccess) const {
            std::array<VkImageMemoryBarrier2, 2> b{};
            for (usize i = 0; i < 2; ++i) {
                b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b[i].srcStageMask = src;
                b[i].srcAccessMask = srcAccess;
                b[i].dstStageMask = dst;
                b[i].dstAccessMask = dstAccess;
                b[i].oldLayout = from;
                b[i].newLayout = to;
                b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b[i].image = images[i];
                b[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.imageMemoryBarrierCount = static_cast<u32>(b.size());
            di.pImageMemoryBarriers = b.data();
            vkCmdPipelineBarrier2(cmd, &di);
        }
    };
    const std::array<VkImage, 2> images{irradiance_.image, distance_.image};
    const u64 countsOffset = u64(probeCount()) * gpu::kGiMaxCascades * gpu::kGiStatsSize;
    const VkBuffer stats = stats_.buffer;
    const bool clear = !cleared_;
    cleared_ = true;

    graph.addComputePass(
        "scene: gi trace", [](PassBuilder&) {},
        [=, updates = updates_, pso = tracePso_, probes = probeCount(),
         groups = (kFixedRays + rayCount_) / 32](PassContext& ctx) {
            const Barrier barrier{ctx.cmd(), images};
            if (clear) {
                barrier.layouts(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE,
                                0, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                const VkClearColorValue black{};
                const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                for (VkImage image : images)
                    vkCmdClearColorImage(ctx.cmd(), image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &all);
                barrier.layouts(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kReaders,
                                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            }
            barrier.memory(kCompute | VK_PIPELINE_STAGE_2_COPY_BIT, kStorageWrite, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdFillBuffer(ctx.cmd(), stats, countsOffset, kCountsBytes, 0);
            barrier.memory(VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute,
                           kStorageRead | kStorageWrite);
            // The rays buffer: the last frame's update has read it.
            barrier.memory(kCompute, kStorageWrite, kCompute, kStorageRead | kStorageWrite);
            ctx.bindPipeline(pso);
            for (u32 c : updates) {
                ctx.pushConstants(gpu::GiPush{globals, c, 0});
                ctx.dispatch(groups, probes);
            }
            barrier.memory(kCompute, kStorageWrite, kCompute, kStorageRead);
        });
    graph.addComputePass(
        "scene: gi update", [](PassBuilder&) {},
        [=, updates = updates_, irradiance = irradiancePso_, distance = distancePso_, classify = classifyPso_, light = probeLightPso_,
         counts = counts_, probes = probeCount()](PassContext& ctx) {
            const Barrier barrier{ctx.cmd(), images};
            barrier.layouts(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, kReaders, 0, kCompute,
                            kStorageRead | kStorageWrite);
            for (PipelineHandle pso : {irradiance, distance}) {
                ctx.bindPipeline(pso);
                for (u32 c : updates) {
                    ctx.pushConstants(gpu::GiPush{globals, c, 0});
                    ctx.dispatch(counts.x * counts.z, counts.y);
                }
            }
            // Placement last: the blending read the probes' ages and positions.
            barrier.memory(kReaders, 0, kCompute, kStorageRead | kStorageWrite);
            ctx.bindPipeline(classify);
            for (u32 c : updates) {
                ctx.pushConstants(gpu::GiPush{globals, c, 0});
                ctx.dispatch((probes + 63) / 64);
            }
            ctx.bindPipeline(light); // from the irradiance alone, which the barrier above covers
            for (u32 c : updates) {
                ctx.pushConstants(gpu::GiPush{globals, c, 0});
                ctx.dispatch((probes + 63) / 64);
            }
            barrier.memory(kCompute, kStorageWrite, kReaders, kStorageRead);
            barrier.layouts(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kCompute, kStorageWrite,
                            kReaders, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            barrier.memory(kCompute, kStorageWrite, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            const VkBufferCopy region{countsOffset, readbackOffset, kCountsBytes};
            vkCmdCopyBuffer(ctx.cmd(), stats, readback, 1, &region);
            barrier.memory(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                           VK_ACCESS_2_HOST_READ_BIT);
        });
}

bool GlobalIllumination::ensureScreen(glm::uvec2 full) {
    const glm::uvec2 size = glm::max((full + 1u) / 2u, glm::uvec2(1));
    if (screenFailed_) return false;
    if (screen_[0].valid() && screenSize_ == size) return true;
    for (Image& img : screen_) device_.destroyImage(img);
    for (Image& img : screen_) {
        auto made = device_.createImage({.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                         .width = size.x,
                                         .height = size.y,
                                         .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                         .debugName = "gi screen light"});
        if (!made) {
            log::error("GpuScene: global illumination at half resolution: {}", made.error().message);
            for (Image& other : screen_) device_.destroyImage(other);
            screenFailed_ = true;
            return false;
        }
        img = *made;
    }
    screenSize_ = size;
    return true;
}

gpu::GiScreen GlobalIllumination::screen() const {
    gpu::GiScreen s{};
    for (usize i = 0; i < 6; ++i) {
        s.light[i] = screen_[i].sampledIndex;
        s.lightOut[i] = screen_[i].storageIndex;
    }
    s.surface = screen_[6].sampledIndex;
    s.surfaceOut = screen_[6].storageIndex;
    s.size = screenSize_;
    return s;
}

std::array<GraphImage, 7> GlobalIllumination::addScreenPass(RenderGraph& graph, u64 globals, GraphImage depth) {
    std::array<GraphImage, 7> images;
    for (usize i = 0; i < images.size(); ++i) images[i] = graph.importImage("gi screen light", screen_[i]);
    graph.addComputePass(
        "scene: gi screen",
        [&](PassBuilder& b) {
            b.sampled(depth, ShaderStages::Compute);
            for (GraphImage img : images) b.storageWrite(img, ShaderStages::Compute);
        },
        [=, pso = screenPso_, size = screenSize_](PassContext& ctx) {
            ctx.bindPipeline(pso);
            ctx.pushConstants(gpu::GiPush{globals, 0, ctx.sampledIndex(depth)});
            ctx.dispatchFor(size.x, size.y);
        });
    return images;
}

void GlobalIllumination::addDebugPass(RenderGraph& graph, u64 globals, GraphImage color, GraphImage depth) {
    graph.addGraphicsPass(
        "scene: gi probes",
        [&](PassBuilder& b) {
            b.color(color, LoadOp::Load);
            b.depth(depth, LoadOp::Load, 0.f, true);
        },
        [=, pso = debugPso_, cascades = cascadeCount_, probes = probeCount()](PassContext& ctx) {
            ctx.bindPipeline(pso);
            for (u32 c = 0; c < cascades; ++c) {
                ctx.pushConstants(gpu::GiPush{globals, c, 0});
                vkCmdDraw(ctx.cmd(), 6, probes, 0, 0);
            }
        });
}

} // namespace iroha
