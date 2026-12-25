#include "cloud_renderer.hpp"

#include "iroha/core/log.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/pipeline.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace iroha {

namespace {

constexpr VkFormat kLightFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
// The weather texture's patterns repeat this many times per tile (csWeather).
constexpr f64 kCellsPerTile = 16.0;
constexpr f64 kRegionTile = 29.3; ///< cloud widths; no simple multiple of the cells' tile, so the two together hardly repeat

/// The fraction of a tile, for a pattern origin.
f32 wrapped(f64 v) { return static_cast<f32>(v - std::floor(v)); }

/// Meters (x, z) to meters along (over the stretch) and across the streaks.
glm::vec4 patternMatrix(f32 stretch, f32 degrees) {
    const f32 a = glm::radians(degrees), s = std::max(stretch, 0.05f);
    return {std::cos(a) / s, std::sin(a) / s, -std::sin(a), std::cos(a)};
}
glm::dvec2 toPattern(const glm::vec4& m, const glm::dvec2& xz) {
    return {static_cast<f64>(m.x) * xz.x + static_cast<f64>(m.y) * xz.y, static_cast<f64>(m.z) * xz.x + static_cast<f64>(m.w) * xz.y};
}

/// The whole mip chain from level 0. The image is in TRANSFER_DST_OPTIMAL before and after.
void recordMips(VkCommandBuffer cmd, const Image& img) {
    auto barrier = [&](u32 base, u32 count, VkImageLayout from, VkImageLayout to, VkAccessFlags2 before, VkAccessFlags2 after) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.srcAccessMask = before;
        b.dstAccessMask = after;
        b.oldLayout = from;
        b.newLayout = to;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base, count, 0, 1};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &di);
    };
    glm::ivec3 size(static_cast<i32>(img.extent.width), static_cast<i32>(img.extent.height), static_cast<i32>(img.extent.depth));
    for (u32 m = 1; m < img.mipLevels; ++m) {
        barrier(m - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT);
        const glm::ivec3 next = glm::max(size / 2, glm::ivec3(1));
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
        blit.srcOffsets[1] = {size.x, size.y, size.z};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
        blit.dstOffsets[1] = {next.x, next.y, next.z};
        vkCmdBlitImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                       VK_FILTER_LINEAR);
        size = next;
    }
    if (img.mipLevels > 1) {
        barrier(0, img.mipLevels - 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_2_NONE,
                VK_ACCESS_2_NONE);
    }
}

} // namespace

CloudRenderer::~CloudRenderer() {
    PipelineManager& pm = renderer_.pipelines();
    for (const PipelineHandle& p : {weatherPso_, shapePso_, detailPso_, tracePso_, resolvePso_, compositePso_}) {
        if (p.valid()) pm.destroy(p);
    }
    for (Image* img : {&weather_, &shape_, &detail_, &history_[0], &history_[1], &historyPlace_[0], &historyPlace_[1]}) device_.destroyImage(*img);
    for (Buffer& b : params_) device_.destroyBuffer(b);
}

bool CloudRenderer::ensure() {
    if (failed_) return false;
    if (weather_.valid()) return true;
    auto fail = [&](const Error& e) {
        log::error("GpuScene: clouds: {}", e.message);
        failed_ = true;
        return false;
    };
    PipelineManager& pm = renderer_.pipelines();
    for (const auto& [pso, entry] : {std::pair{&weatherPso_, "csWeather"}, std::pair{&shapePso_, "csShape"}, std::pair{&detailPso_, "csDetail"},
                                     std::pair{&tracePso_, "csTrace"}, std::pair{&resolvePso_, "csResolve"}}) {
        auto made = pm.createCompute({.compute = {"passes/clouds", entry}, .debugName = std::string("scene clouds ") + entry});
        if (!made) return fail(made.error());
        *pso = *made;
    }
    GraphicsPipelineDesc d;
    d.vertex = {"passes/fullscreen", "vsMain"};
    d.fragment = {"passes/clouds", "psComposite"};
    d.colorFormats = {colorFormat_, velocityFormat_};
    BlendState over; // light added to what is left of the color behind
    over.enable = true;
    over.srcColor = VK_BLEND_FACTOR_ONE;
    over.dstColor = VK_BLEND_FACTOR_SRC_ALPHA;
    over.srcAlpha = VK_BLEND_FACTOR_ZERO;
    over.dstAlpha = VK_BLEND_FACTOR_ONE;
    BlendState motion = over;
    motion.srcColor = VK_BLEND_FACTOR_SRC_ALPHA;
    motion.dstColor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    d.blend = {over, motion};
    d.debugName = "scene clouds composite";
    auto composite = pm.createGraphics(d);
    if (!composite) return fail(composite.error());
    compositePso_ = *composite;

    for (Buffer& b : params_) {
        auto made = device_.createBuffer({sizeof(gpu::Clouds), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu, "clouds"});
        if (!made) return fail(made.error());
        b = *made;
    }
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    struct Noise {
        Image* image;
        VkFormat format;
        u32 size;
        bool volume;
        const char* name;
    };
    // The weather texture last: having it means having everything.
    for (const Noise& n : {Noise{&shape_, VK_FORMAT_R8_UNORM, kShapeSize, true, "cloud shapes"},
                           Noise{&detail_, VK_FORMAT_R8G8_UNORM, kDetailSize, true, "cloud detail"},
                           Noise{&weather_, VK_FORMAT_R16G16B16A16_SFLOAT, kWeatherSize, false, "cloud weather"}}) {
        auto made = device_.createImage({.dimension = n.volume ? ImageDimension::Tex3D : ImageDimension::Tex2D,
                                         .format = n.format,
                                         .width = n.size,
                                         .height = n.size,
                                         .depth = n.volume ? n.size : 1u,
                                         .mipLevels = 0,
                                         .usage = usage,
                                         .debugName = n.name});
        if (!made) return fail(made.error());
        *n.image = *made;
    }
    return true;
}

bool CloudRenderer::ensureImages(glm::uvec2 size) {
    if (size == size_ && history_[0].valid()) return true;
    historyValid_ = false;
    size_ = size;
    for (Image& img : history_) device_.destroyImage(img);
    for (Image& img : historyPlace_) device_.destroyImage(img);
    for (Image* img : {&history_[0], &history_[1], &historyPlace_[0], &historyPlace_[1]}) {
        auto made = device_.createImage({.format = kLightFormat,
                                         .width = size.x,
                                         .height = size.y,
                                         .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                         .debugName = "clouds gathered"});
        if (!made) {
            log::error("GpuScene: clouds: {}", made.error().message);
            failed_ = true;
            return false;
        }
        *img = *made;
    }
    return true;
}

void CloudRenderer::drift(const FrameInput& in) {
    const f64 now = static_cast<f64>(in.time);
    // A jump in time (a level loaded, a clock set back) does not move the clouds.
    const f64 dt = timeKnown_ ? std::clamp(now - lastTime_, 0.0, 1.0) * static_cast<f64>(in.settings.timeScale) : 0.0;
    lastTime_ = now;
    timeKnown_ = true;
    step_ = glm::dvec2(in.wind.vector()) * static_cast<f64>(std::max(in.wind.speed, 0.f)) * dt;
    age_ += dt * static_cast<f64>(in.settings.evolution);
}

u64 CloudRenderer::prepare(const FrameInput& in) {
    const CloudSettings& set = in.settings;
    layers_ = 0;
    gpu::Clouds c{};
    std::array<u32, kCloudTypeCount> layerOf{};
    std::array<u32, kCloudSheetTypeCount> sheetOf{};
    drift(in);
    const glm::dvec2 camera(static_cast<f64>(in.camera.x), static_cast<f64>(in.camera.z));
    const glm::dvec2 shifted = camera + glm::dvec2(set.offset);
    const f32 windy = std::clamp(in.wind.speed / 5.f, 0.f, 2.f);

    std::vector<glm::vec2> shells;
    for (usize i = 0; i < std::min<usize>(set.layers.size(), CloudSettings::kMaxLayers); ++i) {
        const CloudLayer& l = set.layers[i];
        const usize type = std::min<usize>(static_cast<usize>(l.type), kCloudTypeCount - 1);
        glm::dvec2& blown = layerDrift_[type][layerOf[type]++];
        const glm::dvec2 step = step_ * static_cast<f64>(l.windScale);
        blown += step;
        // With a map, a layer without coverage of its own can still have clouds.
        const bool mapped = l.followsMap && in.map != gpu::kNoIndex;
        if ((l.coverage <= 0.f && !mapped) || l.density <= 0.f || l.thickness <= 0.f) continue;
        gpu::CloudLayerData& o = c.layers[c.layerCount++];
        const f64 size = std::max(static_cast<f64>(l.size), 1.0);
        o.shape = {l.base, l.thickness, std::clamp(l.coverage, 0.f, 1.f), l.density};
        o.form = {std::clamp(l.relief, 0.f, 1.f), std::max(l.bottomFade, 1e-3f), std::max(l.topFade, 1e-3f), std::clamp(l.softness, 0.02f, 1.f)};
        o.detail = {std::clamp(l.billows, 0.f, 1.f), std::clamp(l.detail, 0.f, 1.f), std::clamp(l.wisps, 0.f, 1.f), std::clamp(l.anvil, 0.f, 1.f)};
        o.pattern = patternMatrix(l.stretch, l.streakDirection);
        const glm::dvec2 at = toPattern(o.pattern, shifted - blown);
        const f64 cells = 1.0 / (kCellsPerTile * size), regions = 1.0 / (kRegionTile * size);
        o.cells = {wrapped(at.x * cells), wrapped(at.y * cells), static_cast<f32>(cells), std::clamp(l.variation, 0.f, 1.f)};
        o.regions = {wrapped(at.x * regions), wrapped(at.y * regions), static_cast<f32>(regions), std::clamp(l.rain, 0.f, 1.f)};
        // The bulges are some fraction of the cloud, but never larger than nature's.
        const f64 billow = 1.0 / std::clamp(2.0 * std::min(size, 1.5 * static_cast<f64>(l.thickness)), 1200.0, 9000.0);
        const f64 fine = billow * 9.0;
        o.billow = {wrapped(at.x * billow), wrapped(-age_ * 0.8 * billow), wrapped(at.y * billow), static_cast<f32>(billow)};
        o.fine = {wrapped(at.x * fine), wrapped(-age_ * 2.0 * fine), wrapped(at.y * fine), static_cast<f32>(fine)};
        o.motion = {static_cast<f32>(step.x), 0.f, static_cast<f32>(step.y), mapped ? 1.f : 0.f};
        o.lean = glm::vec4(in.wind.vector() * l.lean * windy, 0.f, 0.f);
        shells.emplace_back(l.base, l.base + l.thickness);
    }
    std::sort(shells.begin(), shells.end(), [](const glm::vec2& a, const glm::vec2& b) { return a.x < b.x; });
    for (const glm::vec2& s : shells) {
        if (c.shellCount > 0 && s.x <= c.shells[c.shellCount - 1].y) {
            c.shells[c.shellCount - 1].y = std::max(c.shells[c.shellCount - 1].y, s.y);
        } else {
            c.shells[c.shellCount++] = glm::vec4(s, 0.f, 0.f);
        }
    }
    for (usize i = 0; i < std::min<usize>(set.sheets.size(), CloudSettings::kMaxSheets); ++i) {
        const CloudSheet& s = set.sheets[i];
        const usize type = std::min<usize>(static_cast<usize>(s.type), kCloudSheetTypeCount - 1);
        glm::dvec2& blown = sheetDrift_[type][sheetOf[type]++];
        const glm::dvec2 step = step_ * static_cast<f64>(s.windScale);
        blown += step;
        if (s.coverage <= 0.f || s.thickness <= 0.f) continue;
        gpu::CloudSheetData& o = c.sheets[c.sheetCount++];
        const f64 size = std::max(static_cast<f64>(s.size), 1.0);
        o.shape = {s.height, std::clamp(s.coverage, 0.f, 1.f), s.thickness, static_cast<f32>(type)};
        o.pattern = patternMatrix(s.stretch, s.streakDirection);
        const glm::dvec2 at = toPattern(o.pattern, shifted - blown);
        const f64 cells = 1.0 / ((s.type == CloudSheetType::Cirrocumulus ? 2.0 : 4.0) * size), regions = 1.0 / (7.3 * size);
        o.cells = {wrapped(at.x * cells), wrapped(at.y * cells), static_cast<f32>(cells), 0.f};
        o.regions = {wrapped(at.x * regions), wrapped(at.y * regions), static_cast<f32>(regions), 0.f};
        o.motion = {static_cast<f32>(step.x), 0.f, static_cast<f32>(step.y), 0.f};
    }
    if (c.layerCount + c.sheetCount == 0) {
        historyValid_ = false;
        return 0;
    }

    const u32 divisor = set.resolutionDivisor <= 1 ? 1u : set.resolutionDivisor <= 3 ? 2u : 4u;
    const glm::uvec2 size = glm::max((in.screen + divisor - 1u) / divisor, glm::uvec2(1));
    if (!ensure() || !ensureImages(size)) return 0;
    traceSize_ = set.interleaved ? (size + 1u) / 2u : size;
    layers_ = c.layerCount + c.sheetCount;

    c.invViewProjNoJitter = in.invViewProjNoJitter;
    c.map = in.map;
    c.mapRegion = {set.map.center - 0.5f * set.map.size, 1.f / glm::max(set.map.size, glm::vec2(1.f))};
    c.albedo = {glm::clamp(set.albedo, 0.f, 1.f), std::max(set.sunScale, 0.f)};
    c.ambientScale = std::max(set.ambientScale, 0.f);
    c.anisotropy = std::clamp(set.anisotropy, 0.f, 0.95f);
    c.invHaze = set.hazeDistance > 0.f ? 1.f / set.hazeDistance : 0.f;
    c.maxDistance = std::max(set.maxDistance, 100.f);
    c.invDiameter = 0.5f / std::max(set.planetRadius, 1000.f);
    c.groundLevel = set.groundLevel;
    c.stepGrowth = std::clamp(set.stepGrowth, 0.001f, 0.2f);
    c.response = std::clamp(set.response, 0.02f, 1.f);
    c.shapeNoise = shape_.sampledIndex;
    c.detailNoise = detail_.sampledIndex;
    c.weather = weather_.sampledIndex;
    c.steps = std::clamp(set.steps, 8u, 1024u);
    c.lightSteps = std::clamp(set.lightSteps, 1u, 12u);
    c.frame = in.frame;
    constexpr std::array<u32, 4> kOrder{0, 3, 1, 2};
    c.phase = kOrder[in.frame & 3u];
    c.interleaved = set.interleaved ? 1u : 0u;
    c.size = size_;
    c.traceSize = traceSize_;
    c.fullSize = in.screen;
    c.divisor = divisor;
    c.historyValid = historyValid_ && !in.cut ? 1u : 0u;
    c.historyScale = in.preExposure / std::max(lastPreExposure_, 1e-30f);
    write_ ^= 1u;
    const Image &light = history_[write_], &place = historyPlace_[write_];
    c.color = light.sampledIndex;
    c.place = place.sampledIndex;
    c.colorOut = light.storageIndex;
    c.placeOut = place.storageIndex;
    c.prevColor = history_[write_ ^ 1u].sampledIndex;
    c.prevPlace = historyPlace_[write_ ^ 1u].sampledIndex;
    lastPreExposure_ = in.preExposure;
    historyValid_ = true;
    Buffer& b = params_[in.slot];
    std::memcpy(b.mapped, &c, sizeof(c));
    vmaFlushAllocation(device_.allocator(), b.allocation, 0, VK_WHOLE_SIZE);
    return b.address;
}

void CloudRenderer::addNoise(RenderGraph& graph, u64 globals) {
    struct Work {
        const Image* image;
        PipelineHandle pso;
    };
    for (const Work& w : {Work{&weather_, weatherPso_}, Work{&shape_, shapePso_}, Work{&detail_, detailPso_}}) {
        const GraphImage img = graph.importImage("cloud noise", *w.image);
        const u32 size = w.image->extent.width;
        const bool volume = w.image->dimension == ImageDimension::Tex3D;
        graph.addComputePass(
            "scene: cloud noise", [&](PassBuilder& b) { b.storageWrite(img, ShaderStages::Compute); },
            [=, pso = w.pso](PassContext& ctx) {
                ctx.bindPipeline(pso);
                ctx.pushConstants(gpu::CloudPush{globals, 0, 0, 0, ctx.storageIndex(img), size, 0});
                if (volume) {
                    ctx.dispatchFor(size, size, size, 4, 4, 4);
                } else {
                    ctx.dispatchFor(size, size);
                }
            });
        graph.addTransferPass(
            "scene: cloud noise", [&](PassBuilder& b) { b.transferDst(img); },
            [=](PassContext& ctx) { recordMips(ctx.cmd(), ctx.image(img)); });
    }
}

void CloudRenderer::addPasses(RenderGraph& graph, u64 globals, GraphImage color, GraphImage velocity, GraphImage depth, GraphImage fog) {
    if (!noiseMade_) addNoise(graph, globals);
    noiseMade_ = true;
    const std::array<GraphImage, 3> noise{graph.importImage("cloud noise", weather_), graph.importImage("cloud noise", shape_),
                                          graph.importImage("cloud noise", detail_)};
    const GraphImage traced = graph.createImage("clouds traced", {.format = kLightFormat, .width = traceSize_.x, .height = traceSize_.y});
    const GraphImage tracedPlace = graph.createImage("clouds traced place", {.format = kLightFormat, .width = traceSize_.x, .height = traceSize_.y});
    color_ = graph.importImage("clouds", history_[write_]);
    place_ = graph.importImage("clouds place", historyPlace_[write_]);
    const GraphImage before = graph.importImage("clouds before", history_[write_ ^ 1u]);
    const GraphImage beforePlace = graph.importImage("clouds place before", historyPlace_[write_ ^ 1u]);

    graph.addComputePass(
        "scene: clouds",
        [&](PassBuilder& b) {
            b.sampled(depth, ShaderStages::Compute);
            for (GraphImage n : noise) b.sampled(n, ShaderStages::Compute);
            b.storageWrite(traced, ShaderStages::Compute);
            b.storageWrite(tracedPlace, ShaderStages::Compute);
        },
        [=, pso = tracePso_, size = traceSize_](PassContext& ctx) {
            ctx.bindPipeline(pso);
            ctx.pushConstants(gpu::CloudPush{globals, ctx.sampledIndex(depth), ctx.storageIndex(traced), ctx.storageIndex(tracedPlace), 0, 0, 0});
            ctx.dispatchFor(size.x, size.y);
        });
    graph.addComputePass(
        "scene: clouds resolve",
        [&](PassBuilder& b) {
            b.sampled(depth, ShaderStages::Compute);
            b.sampled(traced, ShaderStages::Compute);
            b.sampled(tracedPlace, ShaderStages::Compute);
            b.sampled(before, ShaderStages::Compute);
            b.sampled(beforePlace, ShaderStages::Compute);
            b.storageWrite(color_, ShaderStages::Compute);
            b.storageWrite(place_, ShaderStages::Compute);
        },
        [=, pso = resolvePso_, size = size_](PassContext& ctx) {
            ctx.bindPipeline(pso);
            ctx.pushConstants(gpu::CloudPush{globals, ctx.sampledIndex(depth), ctx.sampledIndex(traced), ctx.sampledIndex(tracedPlace), 0, 0, 0});
            ctx.dispatchFor(size.x, size.y);
        });
    graph.addGraphicsPass(
        "scene: clouds composite",
        [&](PassBuilder& b) {
            b.color(color, LoadOp::Load);
            b.color(velocity, LoadOp::Load);
            b.sampled(depth, ShaderStages::Fragment);
            b.sampled(color_, ShaderStages::Fragment);
            b.sampled(place_, ShaderStages::Fragment);
            if (fog.valid()) b.sampled(fog, ShaderStages::Fragment);
        },
        [=, pso = compositePso_](PassContext& ctx) {
            ctx.bindPipeline(pso);
            ctx.pushConstants(gpu::CloudPush{globals, ctx.sampledIndex(depth), 0, 0, 0, 0, 0});
            ctx.drawFullscreen();
        });
}

} // namespace iroha
