#include "iroha/render/post_process.hpp"

#include "iroha/assets/palette.hpp"
#include "iroha/core/log.hpp"
#include "iroha/core/math.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/renderer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <optional>
#include <vector>

#include <glm/common.hpp>
#include <glm/exponential.hpp>
#include <glm/trigonometric.hpp>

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
    u32 bloom, linearClamp;
    f32 bloomWeight, bloomIntensity;
    u32 display;
    f32 paperWhiteNits, headroom, ditherScale;
    u32 flare, dirt;
    f32 dirtIntensity, dirtThreshold;
    u32 spikes, pad;
};
static_assert(sizeof(TonemapPush) == 96);

// passes/post_dof.slang
struct FocusPush {
    VkDeviceAddress state;
    u32 depth, autoFocus;
    glm::uvec2 size;
    glm::vec2 focusPoint;
    f32 p22, p32, manualFocus, deltaTime, speed;
    u32 reset;
};
static_assert(sizeof(FocusPush) == 56);

struct CocPush {
    VkDeviceAddress state;
    u32 color, depth, target;
    f32 p22, p32, focalLength, aperture, pixelsPerMeter, maxCoc;
    u32 pad; // push constants follow std430: vectors of two are 8-byte aligned
    glm::uvec2 fullSize, halfSize;
};
static_assert(offsetof(CocPush, fullSize) == 48 && sizeof(CocPush) == 64);

struct DofTilePush {
    u32 source, target;
    glm::uvec2 sourceSize, tileCount;
};
static_assert(sizeof(DofTilePush) == 24);

struct GatherPush {
    u32 source, tiles, far, near;
    glm::uvec2 size;
    u32 frame, pad;
};
static_assert(sizeof(GatherPush) == 32);

struct CompositePush {
    VkDeviceAddress state;
    u32 color, depth, far, near, target, linearClamp;
    f32 p22, p32, focalLength, aperture, pixelsPerMeter, maxCoc;
    glm::uvec2 size;
};
static_assert(sizeof(CompositePush) == 64);

// passes/post_motion_blur.slang
struct MotionTilePush {
    u32 velocity, source, target, pad;
    glm::vec2 scale;
    f32 maxRadius, pad2;
    glm::uvec2 size, tileCount;
};
static_assert(sizeof(MotionTilePush) == 48);

struct BlurPush {
    u32 color, velocity, depth, neighbor, target, samples;
    glm::vec2 scale;
    f32 maxRadius, p22, p32;
    u32 frame;
    glm::uvec2 size;
};
static_assert(sizeof(BlurPush) == 56);

// passes/post_bloom.slang
struct DownPush {
    u32 source, target, linearClamp, karis;
    glm::vec2 sourceTexel;
    glm::uvec2 size;
};
static_assert(sizeof(DownPush) == 32);

struct UpPush {
    u32 lower, current, target, linearClamp;
    glm::vec2 lowerTexel;
    f32 radius, pad;
    glm::uvec2 size;
};
static_assert(sizeof(UpPush) == 40);

constexpr u32 kDofTile = 8;     // half-res pixels (post_dof.slang TILE)
constexpr u32 kMotionTile = 16; // full-res pixels (post_motion_blur.slang TILE)

// passes/post_flare.slang
struct FlarePush {
    u32 source, target;
    glm::uvec2 size;
    glm::vec2 texel;
    u32 levels[4];
    f32 aspect, ghostIntensity, haloIntensity, haloRadius, chromaticAberration;
    u32 direction;
};
static_assert(sizeof(FlarePush) == 64);

// passes/post_spikes.slang
struct SpikePush {
    u32 source, target;
    glm::uvec2 size;
    glm::vec2 texel, direction;
    f32 step;
    u32 lines;
    f32 weight;
    u32 pad;
    glm::vec4 decay, center; // rgb
    u32 streaks[4];
};
static_assert(offsetof(SpikePush, decay) == 48 && sizeof(SpikePush) == 96);

// passes/post_quantize.slang
struct QuantizePush {
    VkDeviceAddress palette;
    u32 source, target;
    glm::uvec2 size;
    u32 mode, count, dither, display, metric, bayerBits;
    glm::vec4 levels; // xyz: levels - 1, w: dither strength
    f32 spread, paperWhiteNits;
    u32 noise, noiseSize;
    glm::uvec2 noiseOffset;
};
static_assert(offsetof(QuantizePush, levels) == 48 && sizeof(QuantizePush) == 88);

// passes/post_oklab.slang
struct OklabPush {
    u32 source, target;
    glm::uvec2 size;
    u32 display, flags, frame;
    f32 paperWhiteNits, lightness, contrast, pivot, chroma, vibrance, hueShift, maxValue, ditherScale;
    glm::vec4 tint;      // xy
    glm::vec4 splitTone; // xy shadows, zw highlights
};
static_assert(offsetof(OklabPush, tint) == 64 && sizeof(OklabPush) == 96);
constexpr u32 kOklabFlagDither = 1;
constexpr u32 kOklabFlagGamutMap = 2;

struct FxaaPush {
    u32 source, target, linearClamp, display;
    glm::uvec2 size;
};
static_assert(sizeof(FxaaPush) == 24);

constexpr u32 kFlagDither = 1;
constexpr u32 kFlagPassthrough = 2;
constexpr u32 kFlagBloom = 4;
constexpr u32 kFlagFlare = 8;
constexpr u32 kFlagDirt = 16;
constexpr u32 kFlagSpikes = 32;
constexpr u32 kLinearClamp = 1; // DefaultSampler::LinearClamp
constexpr VkFormat kWorkFormat = VK_FORMAT_R16G16B16A16_SFLOAT; // intermediate images

// GPU state buffer: PostState (iroha/postfx.slang), the accumulating histogram, the last
// frame's copy.
constexpr u64 kStateBytes = 32;
constexpr u64 kFocusOffset = 16;
constexpr u64 kHistogramBytes = PostProcess::kHistogramBins * sizeof(u32);
constexpr u64 kHistogramOffset = kStateBytes;
constexpr u64 kLastHistogramOffset = kStateBytes + kHistogramBytes;
constexpr u64 kExposureBytes = kStateBytes + 2 * kHistogramBytes;

constexpr u32 kNoiseSize = 64;
constexpr u64 kPaletteEntryBytes = 32; // PaletteEntry: sRGB and Oklab, as float4s

/// A blue-noise threshold map by Ulichney's void-and-cluster method: every pixel gets a
/// rank, such that the pixels below any rank are spread as evenly as possible (no
/// clumps, no regular grid). Returns thresholds (rank + 0.5) / n² as UNORM16, toroidal.
std::vector<u16> makeVoidAndCluster(u32 n) {
    const u32 total = n * n;
    constexpr f32 kSigma = 1.5f;
    constexpr i32 kRadius = 6; // the Gaussian is negligible beyond 4 sigma
    std::vector<f32> kernel((2 * kRadius + 1) * (2 * kRadius + 1));
    for (i32 y = -kRadius; y <= kRadius; ++y) {
        for (i32 x = -kRadius; x <= kRadius; ++x) {
            kernel[(y + kRadius) * (2 * kRadius + 1) + (x + kRadius)] =
                std::exp(-static_cast<f32>(x * x + y * y) / (2.f * kSigma * kSigma));
        }
    }
    std::vector<f32> energy(total, 0.f);
    std::vector<u8> bits(total, 0);
    auto splat = [&](u32 index, f32 sign) {
        const i32 cx = static_cast<i32>(index % n), cy = static_cast<i32>(index / n);
        const i32 size = static_cast<i32>(n);
        for (i32 y = -kRadius; y <= kRadius; ++y) {
            const i32 py = ((cy + y) % size + size) % size;
            for (i32 x = -kRadius; x <= kRadius; ++x) {
                const i32 px = ((cx + x) % size + size) % size;
                energy[static_cast<u32>(py) * n + static_cast<u32>(px)] +=
                    sign * kernel[(y + kRadius) * (2 * kRadius + 1) + (x + kRadius)];
            }
        }
    };
    // Tightest cluster: the set pixel with the most energy; largest void: the empty pixel
    // with the least.
    auto tightest = [&] {
        u32 best = 0;
        f32 e = -1e30f;
        for (u32 i = 0; i < total; ++i) {
            if (bits[i] && energy[i] > e) e = energy[i], best = i;
        }
        return best;
    };
    auto largestVoid = [&] {
        u32 best = 0;
        f32 e = 1e30f;
        for (u32 i = 0; i < total; ++i) {
            if (!bits[i] && energy[i] < e) e = energy[i], best = i;
        }
        return best;
    };

    // Initial pattern: 10% of the pixels at random, then relaxed by moving the tightest
    // cluster into the largest void until that changes nothing.
    u32 state = 0x2545f491u;
    u32 ones = 0;
    while (ones < total / 10) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const u32 i = state % total;
        if (bits[i]) continue;
        bits[i] = 1;
        splat(i, 1.f);
        ++ones;
    }
    for (u32 iteration = 0; iteration < total; ++iteration) {
        const u32 cluster = tightest();
        bits[cluster] = 0;
        splat(cluster, -1.f);
        const u32 hole = largestVoid();
        bits[hole] = 1;
        splat(hole, 1.f);
        if (hole == cluster) break;
    }
    const std::vector<u8> prototype = bits;
    const std::vector<f32> prototypeEnergy = energy;

    std::vector<u32> rank(total, 0);
    // Ranks below the prototype's count: remove the tightest clusters one by one.
    for (u32 r = ones; r > 0; --r) {
        const u32 cluster = tightest();
        bits[cluster] = 0;
        splat(cluster, -1.f);
        rank[cluster] = r - 1;
    }
    // Ranks above: fill the largest voids (past half full, the largest void of the set
    // pixels is the tightest cluster of the empty ones, so one rule covers both phases).
    bits = prototype;
    energy = prototypeEnergy;
    for (u32 r = ones; r < total; ++r) {
        const u32 hole = largestVoid();
        bits[hole] = 1;
        splat(hole, 1.f);
        rank[hole] = r;
    }
    std::vector<u16> out(total);
    for (u32 i = 0; i < total; ++i) {
        out[i] = static_cast<u16>(std::lround((static_cast<f32>(rank[i]) + 0.5f) / static_cast<f32>(total) * 65535.f));
    }
    return out;
}

f32 srgbToLinear(f32 c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }

/// CPU twin of linearSrgbToOklab in shaders/iroha/oklab.slang.
glm::vec3 linearSrgbToOklab(glm::vec3 c) {
    const f32 l = std::cbrt(0.4122214708f * c.r + 0.5363325363f * c.g + 0.0514459929f * c.b);
    const f32 m = std::cbrt(0.2119034982f * c.r + 0.6806995451f * c.g + 0.1073969566f * c.b);
    const f32 s = std::cbrt(0.0883024619f * c.r + 0.2817188376f * c.g + 0.6299787005f * c.b);
    return {0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s,
            1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s,
            0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s};
}

constexpr u32 kDirtWidth = 640;
constexpr u32 kDirtHeight = 360;

/// The built-in lens dirt mask: soft dust spots with brighter rims (out-of-focus specks),
/// large faint smudges and a few wipe streaks, from a fixed seed.
std::vector<u8> makeLensDirt() {
    std::vector<f32> m(static_cast<size_t>(kDirtWidth) * kDirtHeight, 0.02f);
    u32 state = 0x9e3779b9u;
    auto rnd = [&state] { // xorshift32 -> [0, 1)
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<f32>(state >> 8) / 16777216.f;
    };
    auto splat = [&](f32 cx, f32 cy, f32 rx, f32 ry, f32 angle, f32 value, f32 rim, f32 hardness) {
        const f32 ca = std::cos(angle), sa = std::sin(angle);
        const f32 extent = std::max(rx, ry) + 1.f;
        const i32 x0 = std::max(0, static_cast<i32>(cx - extent));
        const i32 x1 = std::min(static_cast<i32>(kDirtWidth) - 1, static_cast<i32>(cx + extent));
        const i32 y0 = std::max(0, static_cast<i32>(cy - extent));
        const i32 y1 = std::min(static_cast<i32>(kDirtHeight) - 1, static_cast<i32>(cy + extent));
        for (i32 y = y0; y <= y1; ++y) {
            for (i32 x = x0; x <= x1; ++x) {
                const f32 dx = static_cast<f32>(x) + 0.5f - cx, dy = static_cast<f32>(y) + 0.5f - cy;
                const f32 u = (dx * ca + dy * sa) / rx, v = (-dx * sa + dy * ca) / ry;
                const f32 r = std::sqrt(u * u + v * v);
                if (r >= 1.f) continue;
                // Flat body fading out at the edge, plus a ring just inside it.
                const f32 body = 1.f - std::pow(r, hardness);
                const f32 ring = std::exp(-std::pow((r - 0.85f) / 0.1f, 2.f));
                m[static_cast<size_t>(y) * kDirtWidth + x] += value * (body + rim * ring);
            }
        }
    };
    const f32 w = static_cast<f32>(kDirtWidth), h = static_cast<f32>(kDirtHeight);
    for (int i = 0; i < 14; ++i) { // smudges
        const f32 r = 40.f + rnd() * 90.f;
        splat(rnd() * w, rnd() * h, r, r * (0.5f + rnd() * 0.5f), rnd() * 3.14159f, 0.08f + rnd() * 0.12f, 0.f, 1.f);
    }
    for (int i = 0; i < 5; ++i) { // streaks
        const f32 len = 60.f + rnd() * 120.f;
        splat(rnd() * w, rnd() * h, len, 2.f + rnd() * 4.f, rnd() * 3.14159f, 0.12f + rnd() * 0.1f, 0.f, 2.f);
    }
    for (int i = 0; i < 90; ++i) { // dust
        const f32 r = 2.5f + std::pow(rnd(), 2.f) * 12.f;
        splat(rnd() * w, rnd() * h, r, r, 0.f, 0.2f + rnd() * 0.5f, 0.6f, 6.f);
    }
    std::vector<u8> out(m.size());
    for (size_t i = 0; i < m.size(); ++i) {
        out[i] = static_cast<u8>(std::clamp(m[i], 0.f, 1.f) * 255.f + 0.5f);
    }
    return out;
}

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
    PipelineHandle focusPso, cocPso, dofTilesPso, dofDilatePso, gatherPso, compositePso;
    PipelineHandle motionTilesPso, motionNeighborPso, motionBlurPso;
    PipelineHandle bloomDownPso, bloomUpPso;
    PipelineHandle flareDownPso, flareGhostsPso, flareBlurPso;
    PipelineHandle spikeDownPso, spikeStreakPso, spikeCombinePso;
    PipelineHandle quantizePso, oklabPso;
    Image ditherNoise;                                // void-and-cluster map, made on first use
    Buffer palette[Renderer::kFramesInFlight];        // PaletteEntry per color, per frame slot
    Image dirt;                                       // built-in lens dirt mask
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
        for (PipelineHandle h : {taaPso, histogramPso, exposurePso, tonemapPso, fxaaPso, focusPso, cocPso, dofTilesPso,
                                 dofDilatePso, gatherPso, compositePso, motionTilesPso, motionNeighborPso,
                                 motionBlurPso, bloomDownPso, bloomUpPso, flareDownPso, flareGhostsPso,
                                 flareBlurPso, spikeDownPso, spikeStreakPso, spikeCombinePso, quantizePso, oklabPso}) {
            if (h.valid()) pm.destroy(h);
        }
        device.destroyImage(dirt);
        device.destroyImage(ditherNoise);
        for (Buffer& b : palette) device.destroyBuffer(b);
        device.destroyBuffer(exposure);
        for (Buffer& b : readback) device.destroyBuffer(b);
        for (Image& img : history) device.destroyImage(img);
    }

    Expected<void> init() {
        PipelineManager& pm = renderer.pipelines();
        struct Entry {
            PipelineHandle* handle;
            const char* module;
            const char* entry;
            const char* name;
        };
        const Entry entries[] = {
            {&taaPso, "passes/post", "csTaa", "post taa"},
            {&histogramPso, "passes/post", "csHistogram", "post histogram"},
            {&exposurePso, "passes/post", "csExposure", "post exposure"},
            {&tonemapPso, "passes/post", "csTonemap", "post tonemap"},
            {&fxaaPso, "passes/post", "csFxaa", "post fxaa"},
            {&focusPso, "passes/post_dof", "csFocus", "post dof focus"},
            {&cocPso, "passes/post_dof", "csPrefilter", "post dof prefilter"},
            {&dofTilesPso, "passes/post_dof", "csTiles", "post dof tiles"},
            {&dofDilatePso, "passes/post_dof", "csDilate", "post dof dilate"},
            {&gatherPso, "passes/post_dof", "csGather", "post dof gather"},
            {&compositePso, "passes/post_dof", "csComposite", "post dof composite"},
            {&motionTilesPso, "passes/post_motion_blur", "csTiles", "post motion tiles"},
            {&motionNeighborPso, "passes/post_motion_blur", "csNeighbor", "post motion neighbor"},
            {&motionBlurPso, "passes/post_motion_blur", "csBlur", "post motion blur"},
            {&bloomDownPso, "passes/post_bloom", "csDownsample", "post bloom down"},
            {&bloomUpPso, "passes/post_bloom", "csUpsample", "post bloom up"},
            {&flareDownPso, "passes/post_flare", "csDownsample", "post flare down"},
            {&flareGhostsPso, "passes/post_flare", "csGhosts", "post flare ghosts"},
            {&flareBlurPso, "passes/post_flare", "csBlur", "post flare blur"},
            {&spikeDownPso, "passes/post_spikes", "csDownsample", "post spike down"},
            {&spikeStreakPso, "passes/post_spikes", "csStreak", "post spike streak"},
            {&spikeCombinePso, "passes/post_spikes", "csCombine", "post spike combine"},
            {&quantizePso, "passes/post_quantize", "csQuantize", "post quantize"},
            {&oklabPso, "passes/post_oklab", "csOklab", "post oklab"},
        };
        for (const Entry& e : entries) {
            auto p = pm.createCompute({.compute = {e.module, e.entry}, .debugName = e.name});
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
        for (Buffer& pb : palette) {
            auto r = device.createBuffer({kMaxPaletteColors * kPaletteEntryBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          MemoryUsage::CpuToGpu, "post palette"});
            if (!r) return Unexpected(r.error());
            pb = *r;
        }
        auto img = device.createImage({.format = VK_FORMAT_R8_UNORM,
                                       .width = kDirtWidth,
                                       .height = kDirtHeight,
                                       .debugName = "post lens dirt"});
        if (!img) return Unexpected(img.error());
        dirt = *img;
        const std::vector<u8> pixels = makeLensDirt();
        if (auto r = device.uploadImage(dirt, pixels.data(), pixels.size()); !r) return Unexpected(r.error());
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

    /// The void-and-cluster threshold map, generated and uploaded the first time it is needed.
    bool ensureDitherNoise() {
        if (ditherNoise.valid()) return true;
        const auto start = std::chrono::steady_clock::now();
        const std::vector<u16> noise = makeVoidAndCluster(kNoiseSize);
        auto img = device.createImage(
            {.format = VK_FORMAT_R16_UNORM, .width = kNoiseSize, .height = kNoiseSize, .debugName = "post dither noise"});
        if (!img) {
            log::error("PostProcess: {}", img.error().message);
            return false;
        }
        if (auto r = device.uploadImage(*img, noise.data(), noise.size() * sizeof(u16)); !r) {
            log::error("PostProcess: {}", r.error().message);
            device.destroyImage(*img);
            return false;
        }
        ditherNoise = *img;
        log::info("PostProcess: void-and-cluster dither map ({0}x{0}) in {1:.0f} ms", kNoiseSize,
                  std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - start).count());
        return true;
    }

    /// Write the palette (sRGB and Oklab per color) into this frame slot's buffer.
    u32 writePalette(u32 slot, const std::vector<glm::vec3>& colors) {
        const u32 count = static_cast<u32>(std::min<usize>(colors.size(), kMaxPaletteColors));
        auto* out = static_cast<f32*>(palette[slot].mapped);
        for (u32 i = 0; i < count; ++i) {
            const glm::vec3 s = glm::clamp(colors[i], glm::vec3(0.f), glm::vec3(1.f));
            const glm::vec3 lab = linearSrgbToOklab({srgbToLinear(s.r), srgbToLinear(s.g), srgbToLinear(s.b)});
            const f32 entry[8] = {s.r, s.g, s.b, 1.f, lab.x, lab.y, lab.z, 0.f};
            std::memcpy(out + i * 8, entry, sizeof(entry));
        }
        vmaFlushAllocation(device.allocator(), palette[slot].allocation, 0, VK_WHOLE_SIZE);
        return count;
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
        std::memcpy(&stats.focusDistance, bytes + kFocusOffset, sizeof(f32));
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
                            GraphImage velocity, GraphImage output, std::optional<DisplayOutput> displayOverride) {
    Impl& s = *impl_;
    const DisplayOutput display = displayOverride.value_or(frame.display);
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

    const bool snap = view.resetHistory || s.snapExposure;
    s.snapExposure = false;
    // Perspective projections only: depth of field and motion blur need view distances.
    const bool perspective = view.proj[3][3] == 0.f;
    const f32 p22 = view.proj[2][2];
    const f32 p32 = view.proj[3][2];

    // -- Depth of field.
    GraphImage resolved = hdr;
    if (lit && perspective && ps.depthOfField.enabled && view.lens.aperture > 0.f) {
        resolved = addDepthOfField(s, frame, view, hdr, depth, exposure, size, p22, p32, snap);
    }

    // -- TAA.
    const GraphImage taaInput = resolved;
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
                    b.sampled(taaInput, ShaderStages::Compute);
                    b.sampled(velocity, ShaderStages::Compute);
                    b.sampled(depth, ShaderStages::Compute);
                    b.sampled(historyIn, ShaderStages::Compute);
                    b.storageWrite(historyOut, ShaderStages::Compute);
                },
                [=](PassContext& ctx) {
                    TaaPush p = push;
                    p.color = ctx.sampledIndex(taaInput);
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

    // -- Motion blur and bloom.
    const f32 shutter = view.lens.shutterSpeed * std::max(ps.motionBlur.shutterScale, 0.f);
    if (lit && perspective && ps.motionBlur.enabled && shutter > 0.f) {
        // The blur covers the motion during the exposure: velocity (per frame) times
        // shutter time over frame time.
        const f32 fraction = std::min(shutter / std::max(s.deltaTime, 1.f / 1000.f), 4.f);
        resolved = addMotionBlur(s, frame, resolved, depth, velocity, size, fraction, p22, p32);
    }
    // -- Application passes before tonemapping (Renderer::passHooks), on a copy: the image
    // here may be the TAA history, which must not take them in.
    if (PassHooks& hooks = frame.renderer.passHooks(); lit && !hooks.empty(PassHookPoint::BeforeTonemap)) {
        PassHookContext hc{frame, view, PassHookPoint::BeforeTonemap, resolved, depth, velocity, size,
                           graph.desc(resolved).format, display};
        hc.color = hc.copyColor("post: hook input");
        hooks.run(hc);
        resolved = hc.color;
    }

    GraphImage bloom{};
    u32 bloomLevels = 0;
    if (lit && ps.bloom.enabled && ps.bloom.intensity > 0.f) {
        bloom = addBloom(s, frame, resolved, size, bloomLevels);
    }
    GraphImage flare{};
    const LensFlareSettings& lf = ps.lensFlare;
    if (lit && lf.enabled && (lf.ghostIntensity > 0.f || lf.haloIntensity > 0.f) && size.x >= 32 && size.y >= 32) {
        flare = addLensFlare(s, frame, resolved, size);
    }
    GraphImage spikes{};
    if (lit && ps.spikes.enabled && ps.spikes.intensity > 0.f && ps.spikes.length > 0.f && size.x >= 16 &&
        size.y >= 16) {
        spikes = addSpikes(s, frame, view, resolved, size);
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
        ep.reset = snap ? 1u : 0u;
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
    const ColorQuantizationSettings& qs = ps.quantization;
    const bool quantize = lit && ((qs.mode == QuantizeMode::Levels) ||
                                  (qs.mode == QuantizeMode::Palette && !qs.palette.empty()));
    const OklabGradingSettings& og = ps.oklab;
    const bool grade = lit && og.enabled;
    const GraphImageDesc& od = graph.desc(output);
    // The image the tonemap pass, then the Oklab pass (it replaces it), hands on.
    const GraphImage ldr = (fxaa || quantize)
                               ? graph.createImage("post ldr", {.format = od.format, .width = od.width, .height = od.height})
                               : output;
    // Oklab grading reads the tonemapped image at FP16, so stretching it does not show
    // the target's 8-bit steps.
    const GraphImage tonemapped =
        grade ? graph.createImage("post tonemapped", {.format = kWorkFormat, .width = od.width, .height = od.height})
              : ldr;
    // The image FXAA writes: the output, or the quantization pass's input.
    const GraphImage antiAliased =
        fxaa && quantize ? graph.createImage("post ldr fxaa", {.format = od.format, .width = od.width, .height = od.height})
        : fxaa           ? output
                         : ldr;
    TonemapPush tp{};
    tp.state = base;
    tp.invPreExposure = 1.f / pre;
    tp.tonemapper = static_cast<u32>(ps.tonemapper);
    // Quantization replaces the anti-banding dither with its own; with Oklab grading,
    // the grading pass dithers instead.
    const bool dither = ps.dither && !quantize;
    tp.flags = (dither && !grade ? kFlagDither : 0u) | (lit ? 0u : kFlagPassthrough);
    tp.frame = static_cast<u32>(frame.frameIndex);
    tp.size = size;
    tp.linearClamp = kLinearClamp;
    tp.display = static_cast<u32>(display.mode);
    tp.paperWhiteNits = std::max(display.settings.paperWhiteNits, 1.f);
    tp.headroom = lit ? display.headroom() : 1.f;
    // One step of the target's quantization: 8 bits for SDR, 10 for HDR10 (the swapchain
    // is 10-bit even when the target is FP16), none for FP16 scRGB.
    tp.ditherScale = display.mode == DisplayMode::Sdr     ? 1.f / 255.f
                     : display.mode == DisplayMode::Hdr10 ? 1.f / 1023.f
                                                          : 0.f;
    if (bloom.valid()) {
        tp.flags |= kFlagBloom;
        tp.bloomIntensity = std::clamp(ps.bloom.intensity, 0.f, 1.f);
        tp.bloomWeight = tp.bloomIntensity / static_cast<f32>(bloomLevels);
    }
    if (flare.valid()) tp.flags |= kFlagFlare;
    if (spikes.valid()) tp.flags |= kFlagSpikes;
    const bool dirt = lit && lf.enabled && lf.dirtIntensity > 0.f && (bloom.valid() || flare.valid() || spikes.valid());
    if (dirt) {
        tp.flags |= kFlagDirt;
        tp.dirt = lf.dirtTexture != kInvalidBindlessIndex ? lf.dirtTexture : s.dirt.sampledIndex;
        tp.dirtIntensity = lf.dirtIntensity;
        tp.dirtThreshold = std::max(lf.dirtThreshold, 0.f);
    }
    const PipelineHandle tonemapPso = s.tonemapPso;
    graph.addComputePass(
        "post: tonemap",
        [&](PassBuilder& b) {
            b.sampled(resolved, ShaderStages::Compute);
            if (bloom.valid()) b.sampled(bloom, ShaderStages::Compute);
            if (flare.valid()) b.sampled(flare, ShaderStages::Compute);
            if (spikes.valid()) b.sampled(spikes, ShaderStages::Compute);
            b.buffer(exposure, BufferAccess::StorageRead, ShaderStages::Compute);
            b.storageWrite(tonemapped, ShaderStages::Compute);
        },
        [=](PassContext& ctx) {
            TonemapPush p = tp;
            p.source = ctx.sampledIndex(resolved);
            p.bloom = bloom.valid() ? ctx.sampledIndex(bloom) : 0u;
            p.flare = flare.valid() ? ctx.sampledIndex(flare) : 0u;
            p.spikes = spikes.valid() ? ctx.sampledIndex(spikes) : 0u;
            p.target = ctx.storageIndex(tonemapped);
            ctx.bindPipeline(tonemapPso);
            ctx.pushConstants(p);
            ctx.dispatchFor(size.x, size.y);
        });

    if (grade) {
        OklabPush op{};
        op.size = size;
        op.display = tp.display;
        op.flags = (dither ? kOklabFlagDither : 0u) | (og.gamutMapping ? kOklabFlagGamutMap : 0u);
        op.frame = tp.frame;
        op.paperWhiteNits = tp.paperWhiteNits;
        op.lightness = std::max(og.lightness, 0.f);
        op.contrast = std::max(og.contrast, 0.01f);
        op.pivot = std::max(og.pivot, 0.01f);
        op.chroma = std::max(og.chroma, 0.f);
        op.vibrance = std::clamp(og.vibrance, -1.f, 4.f);
        op.hueShift = glm::radians(og.hueShift);
        op.maxValue = tp.headroom;
        op.ditherScale = tp.ditherScale;
        op.tint = glm::vec4(og.tint, 0.f, 0.f);
        op.splitTone = glm::vec4(og.shadowTint, og.highlightTint);
        graph.addComputePass(
            "post: oklab",
            [&](PassBuilder& b) {
                b.sampled(tonemapped, ShaderStages::Compute);
                b.storageWrite(ldr, ShaderStages::Compute);
            },
            [=, pso = s.oklabPso](PassContext& ctx) {
                OklabPush p = op;
                p.source = ctx.sampledIndex(tonemapped);
                p.target = ctx.storageIndex(ldr);
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(size.x, size.y);
            });
    }

    if (fxaa) {
        const PipelineHandle fxaaPso = s.fxaaPso;
        graph.addComputePass(
            "post: fxaa",
            [&](PassBuilder& b) {
                b.sampled(ldr, ShaderStages::Compute);
                b.storageWrite(antiAliased, ShaderStages::Compute);
            },
            [=](PassContext& ctx) {
                FxaaPush p{};
                p.source = ctx.sampledIndex(ldr);
                p.target = ctx.storageIndex(antiAliased);
                p.linearClamp = kLinearClamp;
                p.display = static_cast<u32>(display.mode);
                p.size = size;
                ctx.bindPipeline(fxaaPso);
                ctx.pushConstants(p);
                ctx.dispatchFor(size.x, size.y);
            });
    }

    if (quantize) {
        QuantizePush qp{};
        qp.size = size;
        qp.mode = qs.mode == QuantizeMode::Levels ? 1u : 2u;
        qp.display = static_cast<u32>(display.mode);
        qp.paperWhiteNits = std::max(display.settings.paperWhiteNits, 1.f);
        qp.metric = qs.metric == PaletteMetric::Oklab ? 0u : 1u;
        const glm::uvec3 levels = glm::clamp(qs.levels, glm::uvec3(2u), glm::uvec3(256u));
        const f32 strength = std::max(qs.ditherStrength, 0.f);
        qp.levels = glm::vec4(glm::vec3(levels - 1u), strength);
        if (qs.mode == QuantizeMode::Palette) {
            qp.count = s.writePalette(frame.frameSlot, qs.palette);
            qp.palette = s.palette[frame.frameSlot].address;
            const f32 spread = qs.paletteSpread > 0.f
                                   ? qs.paletteSpread
                                   : std::min(1.f / std::max(std::cbrt(static_cast<f32>(qp.count)) - 1.f, 1e-3f), 1.f);
            qp.spread = spread * strength;
        }
        qp.dither = qs.dither == DitherPattern::Bayer ? 1u : qs.dither == DitherPattern::VoidAndCluster ? 2u : 0u;
        if (strength <= 0.f) qp.dither = 0u;
        u32 bayer = 3;
        while (bayer > 1 && (1u << bayer) > qs.bayerSize) --bayer;
        qp.bayerBits = bayer;
        if (qp.dither == 2u && !s.ensureDitherNoise()) qp.dither = 1u;
        if (qp.dither == 2u) {
            qp.noise = s.ditherNoise.sampledIndex;
            qp.noiseSize = kNoiseSize;
            if (qs.animateDither) {
                // R2 low-discrepancy offsets: every frame lands on a fresh part of the map.
                const u64 f = frame.frameIndex;
                qp.noiseOffset = {static_cast<u32>(static_cast<f64>(f) * 0.7548776662 * kNoiseSize) % kNoiseSize,
                                  static_cast<u32>(static_cast<f64>(f) * 0.5698402910 * kNoiseSize) % kNoiseSize};
            }
        }
        const GraphImage input = antiAliased;
        graph.addComputePass(
            "post: quantize",
            [&](PassBuilder& b) {
                b.sampled(input, ShaderStages::Compute);
                b.storageWrite(output, ShaderStages::Compute);
            },
            [=, pso = s.quantizePso](PassContext& ctx) {
                QuantizePush p = qp;
                p.source = ctx.sampledIndex(input);
                p.target = ctx.storageIndex(output);
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(size.x, size.y);
            });
    }

    // -- Application passes after tonemapping (Renderer::passHooks), on the output.
    if (PassHooks& hooks = frame.renderer.passHooks(); !hooks.empty(PassHookPoint::AfterTonemap)) {
        PassHookContext hc{frame, view, PassHookPoint::AfterTonemap, output, depth, velocity, size, od.format, display};
        hooks.run(hc);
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

// -- Effect pass chains ---------------------------------------------------------------------

namespace {

glm::uvec2 divideUp(glm::uvec2 v, u32 d) { return (v + (d - 1)) / d; }

} // namespace

GraphImage PostProcess::addDepthOfField(Impl& s, FrameContext& frame, const SceneView& view, GraphImage color,
                                        GraphImage depth, GraphBuffer state, glm::uvec2 size, f32 p22, f32 p32,
                                        bool snap) {
    RenderGraph& graph = frame.graph;
    const DepthOfFieldSettings& dof = settings.depthOfField;
    const CameraLens& lens = view.lens;
    const VkDeviceAddress base = s.exposure.address;
    const glm::uvec2 half = divideUp(size, 2);
    const glm::uvec2 tiles = divideUp(half, kDofTile);
    const f32 focal = std::max(lens.focalLength, 1e-3f);
    const f32 aperture = focal / std::max(lens.aperture, 0.1f); // diameter = f / N
    const f32 pixelsPerMeter = static_cast<f32>(size.y) / std::max(lens.sensorHeight, 1e-4f);
    const f32 maxCoc = std::max(dof.maxCocRadius, 0.5f);

    FocusPush fp{};
    fp.state = base;
    fp.autoFocus = dof.focus == FocusMode::Auto ? 1u : 0u;
    fp.size = size;
    fp.focusPoint = glm::clamp(dof.focusPoint, glm::vec2(0.f), glm::vec2(1.f));
    fp.p22 = p22;
    fp.p32 = p32;
    fp.manualFocus = std::max(lens.focusDistance, focal * 1.01f);
    fp.deltaTime = s.deltaTime;
    fp.speed = std::max(dof.focusSpeed, 0.f);
    fp.reset = snap ? 1u : 0u;
    graph.addComputePass(
        "post: dof focus",
        [&](PassBuilder& b) {
            b.sampled(depth, ShaderStages::Compute);
            b.buffer(state, BufferAccess::StorageReadWrite, ShaderStages::Compute);
        },
        [=, pso = s.focusPso](PassContext& ctx) {
            FocusPush p = fp;
            p.depth = ctx.sampledIndex(depth);
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatch(1);
        });

    const GraphImage prefiltered =
        graph.createImage("post dof prefilter", {.format = kWorkFormat, .width = half.x, .height = half.y});
    CocPush cp{};
    cp.state = base;
    cp.p22 = p22;
    cp.p32 = p32;
    cp.focalLength = focal;
    cp.aperture = aperture;
    cp.pixelsPerMeter = pixelsPerMeter;
    cp.maxCoc = maxCoc;
    cp.fullSize = size;
    cp.halfSize = half;
    graph.addComputePass(
        "post: dof prefilter",
        [&](PassBuilder& b) {
            b.sampled(color, ShaderStages::Compute);
            b.sampled(depth, ShaderStages::Compute);
            b.buffer(state, BufferAccess::StorageRead, ShaderStages::Compute);
            b.storageWrite(prefiltered, ShaderStages::Compute);
        },
        [=, pso = s.cocPso](PassContext& ctx) {
            CocPush p = cp;
            p.color = ctx.sampledIndex(color);
            p.depth = ctx.sampledIndex(depth);
            p.target = ctx.storageIndex(prefiltered);
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatchFor(half.x, half.y);
        });

    const GraphImage tileMax =
        graph.createImage("post dof tiles", {.format = kWorkFormat, .width = tiles.x, .height = tiles.y});
    const GraphImage tileDilated =
        graph.createImage("post dof tiles dilated", {.format = kWorkFormat, .width = tiles.x, .height = tiles.y});
    auto tilePass = [&](const char* name, PipelineHandle pso, GraphImage src, GraphImage dst, glm::uvec2 srcSize) {
        graph.addComputePass(
            name,
            [&](PassBuilder& b) {
                b.sampled(src, ShaderStages::Compute);
                b.storageWrite(dst, ShaderStages::Compute);
            },
            [=](PassContext& ctx) {
                const DofTilePush p{ctx.sampledIndex(src), ctx.storageIndex(dst), srcSize, tiles};
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(tiles.x, tiles.y);
            });
    };
    tilePass("post: dof tiles", s.dofTilesPso, prefiltered, tileMax, half);
    tilePass("post: dof dilate", s.dofDilatePso, tileMax, tileDilated, tiles);

    const GraphImage far = graph.createImage("post dof far", {.format = kWorkFormat, .width = half.x, .height = half.y});
    const GraphImage near =
        graph.createImage("post dof near", {.format = kWorkFormat, .width = half.x, .height = half.y});
    const u32 frameIndex = static_cast<u32>(frame.frameIndex);
    graph.addComputePass(
        "post: dof gather",
        [&](PassBuilder& b) {
            b.sampled(prefiltered, ShaderStages::Compute);
            b.sampled(tileDilated, ShaderStages::Compute);
            b.storageWrite(far, ShaderStages::Compute);
            b.storageWrite(near, ShaderStages::Compute);
        },
        [=, pso = s.gatherPso](PassContext& ctx) {
            const GatherPush p{ctx.sampledIndex(prefiltered), ctx.sampledIndex(tileDilated), ctx.storageIndex(far),
                               ctx.storageIndex(near), half, frameIndex, 0};
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatchFor(half.x, half.y);
        });

    const GraphImage result =
        graph.createImage("post dof", {.format = s.config.hdrFormat, .width = size.x, .height = size.y});
    CompositePush op{};
    op.state = base;
    op.linearClamp = kLinearClamp;
    op.p22 = p22;
    op.p32 = p32;
    op.focalLength = focal;
    op.aperture = aperture;
    op.pixelsPerMeter = pixelsPerMeter;
    op.maxCoc = maxCoc;
    op.size = size;
    graph.addComputePass(
        "post: dof composite",
        [&](PassBuilder& b) {
            b.sampled(color, ShaderStages::Compute);
            b.sampled(depth, ShaderStages::Compute);
            b.sampled(far, ShaderStages::Compute);
            b.sampled(near, ShaderStages::Compute);
            b.buffer(state, BufferAccess::StorageRead, ShaderStages::Compute);
            b.storageWrite(result, ShaderStages::Compute);
        },
        [=, pso = s.compositePso](PassContext& ctx) {
            CompositePush p = op;
            p.color = ctx.sampledIndex(color);
            p.depth = ctx.sampledIndex(depth);
            p.far = ctx.sampledIndex(far);
            p.near = ctx.sampledIndex(near);
            p.target = ctx.storageIndex(result);
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatchFor(size.x, size.y);
        });
    return result;
}

GraphImage PostProcess::addMotionBlur(Impl& s, FrameContext& frame, GraphImage color, GraphImage depth,
                                      GraphImage velocity, glm::uvec2 size, f32 shutterFraction, f32 p22, f32 p32) {
    RenderGraph& graph = frame.graph;
    const MotionBlurSettings& mb = settings.motionBlur;
    const glm::uvec2 tiles = divideUp(size, kMotionTile);
    // Velocity is in UV units; half of the blur goes each way from the pixel.
    const glm::vec2 scale = glm::vec2(size) * shutterFraction * 0.5f;
    const f32 maxRadius = std::max(mb.maxRadius, 1.f);

    const GraphImage tileMax =
        graph.createImage("post motion tiles", {.format = kWorkFormat, .width = tiles.x, .height = tiles.y});
    const GraphImage neighborMax =
        graph.createImage("post motion neighbors", {.format = kWorkFormat, .width = tiles.x, .height = tiles.y});
    graph.addComputePass(
        "post: motion blur tiles",
        [&](PassBuilder& b) {
            b.sampled(velocity, ShaderStages::Compute);
            b.storageWrite(tileMax, ShaderStages::Compute);
        },
        [=, pso = s.motionTilesPso](PassContext& ctx) {
            const MotionTilePush p{ctx.sampledIndex(velocity), 0, ctx.storageIndex(tileMax), 0, scale, maxRadius, 0.f,
                                   size, tiles};
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatchFor(tiles.x, tiles.y);
        });
    graph.addComputePass(
        "post: motion blur neighbors",
        [&](PassBuilder& b) {
            b.sampled(tileMax, ShaderStages::Compute);
            b.storageWrite(neighborMax, ShaderStages::Compute);
        },
        [=, pso = s.motionNeighborPso](PassContext& ctx) {
            const MotionTilePush p{0, ctx.sampledIndex(tileMax), ctx.storageIndex(neighborMax), 0, scale, maxRadius,
                                   0.f, size, tiles};
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatchFor(tiles.x, tiles.y);
        });

    const GraphImage result =
        graph.createImage("post motion blur", {.format = s.config.hdrFormat, .width = size.x, .height = size.y});
    const u32 samples = std::clamp(mb.samples + (mb.samples & 1u), 2u, 64u);
    const u32 frameIndex = static_cast<u32>(frame.frameIndex);
    graph.addComputePass(
        "post: motion blur",
        [&](PassBuilder& b) {
            b.sampled(color, ShaderStages::Compute);
            b.sampled(velocity, ShaderStages::Compute);
            b.sampled(depth, ShaderStages::Compute);
            b.sampled(neighborMax, ShaderStages::Compute);
            b.storageWrite(result, ShaderStages::Compute);
        },
        [=, pso = s.motionBlurPso](PassContext& ctx) {
            const BlurPush p{ctx.sampledIndex(color),       ctx.sampledIndex(velocity), ctx.sampledIndex(depth),
                             ctx.sampledIndex(neighborMax), ctx.storageIndex(result),   samples,
                             scale,                         maxRadius,                  p22,
                             p32,                           frameIndex,                 size};
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatchFor(size.x, size.y);
        });
    return result;
}

GraphImage PostProcess::addBloom(Impl& s, FrameContext& frame, GraphImage color, glm::uvec2 size, u32& levelsOut) {
    RenderGraph& graph = frame.graph;
    const BloomSettings& bs = settings.bloom;
    // Stop before a level would be smaller than 2 pixels.
    u32 levels = std::clamp(bs.levels, 1u, 12u);
    while (levels > 1 && std::min(size.x, size.y) >> levels < 2) --levels;
    levelsOut = levels;

    std::vector<GraphImage> down(levels + 1);
    std::vector<glm::uvec2> sizes(levels + 1);
    down[0] = color;
    sizes[0] = size;
    for (u32 i = 1; i <= levels; ++i) {
        sizes[i] = glm::max(divideUp(sizes[i - 1], 2), glm::uvec2(1));
        down[i] = graph.createImage("post bloom down", {.format = kWorkFormat, .width = sizes[i].x, .height = sizes[i].y});
        const GraphImage src = down[i - 1];
        const GraphImage dst = down[i];
        const glm::vec2 texel = 1.f / glm::vec2(sizes[i - 1]);
        const glm::uvec2 dstSize = sizes[i];
        const u32 karis = i == 1 ? 1u : 0u;
        graph.addComputePass(
            "post: bloom downsample",
            [&](PassBuilder& b) {
                b.sampled(src, ShaderStages::Compute);
                b.storageWrite(dst, ShaderStages::Compute);
            },
            [=, pso = s.bloomDownPso](PassContext& ctx) {
                const DownPush p{ctx.sampledIndex(src), ctx.storageIndex(dst), kLinearClamp, karis, texel, dstSize};
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(dstSize.x, dstSize.y);
            });
    }
    // Up: each level = tent(next smaller level) + its own down level.
    GraphImage lower = down[levels];
    const f32 radius = std::max(bs.filterRadius, 0.f);
    for (u32 i = levels - 1; i >= 1; --i) {
        const GraphImage up =
            graph.createImage("post bloom up", {.format = kWorkFormat, .width = sizes[i].x, .height = sizes[i].y});
        const GraphImage current = down[i];
        const GraphImage low = lower;
        const glm::vec2 texel = 1.f / glm::vec2(sizes[i + 1]);
        const glm::uvec2 dstSize = sizes[i];
        graph.addComputePass(
            "post: bloom upsample",
            [&](PassBuilder& b) {
                b.sampled(low, ShaderStages::Compute);
                b.sampled(current, ShaderStages::Compute);
                b.storageWrite(up, ShaderStages::Compute);
            },
            [=, pso = s.bloomUpPso](PassContext& ctx) {
                const UpPush p{ctx.sampledIndex(low), ctx.sampledIndex(current), ctx.storageIndex(up), kLinearClamp,
                               texel, radius, 0.f, dstSize};
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(dstSize.x, dstSize.y);
            });
        lower = up;
    }
    return lower; // half resolution: the sum of `levels` blurred levels
}

GraphImage PostProcess::addLensFlare(Impl& s, FrameContext& frame, GraphImage color, glm::uvec2 size) {
    RenderGraph& graph = frame.graph;
    const LensFlareSettings& lf = settings.lensFlare;
    const glm::uvec2 quarter = glm::max(divideUp(size, 4), glm::uvec2(1));

    // Quarter resolution, then three halvings: the copies the ghosts are blurred from.
    GraphImage levels[4];
    glm::uvec2 sizes[4];
    sizes[0] = quarter;
    levels[0] = graph.createImage("post flare level", {.format = kWorkFormat, .width = quarter.x, .height = quarter.y});
    {
        const GraphImage dst = levels[0];
        const glm::vec2 texel = 1.f / glm::vec2(size);
        graph.addComputePass(
            "post: flare downsample",
            [&](PassBuilder& b) {
                b.sampled(color, ShaderStages::Compute);
                b.storageWrite(dst, ShaderStages::Compute);
            },
            [=, pso = s.flareDownPso](PassContext& ctx) {
                FlarePush p{};
                p.source = ctx.sampledIndex(color);
                p.target = ctx.storageIndex(dst);
                p.size = quarter;
                p.texel = texel;
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(quarter.x, quarter.y);
            });
    }
    for (u32 i = 1; i < 4; ++i) {
        sizes[i] = glm::max(divideUp(sizes[i - 1], 2), glm::uvec2(1));
        levels[i] =
            graph.createImage("post flare level", {.format = kWorkFormat, .width = sizes[i].x, .height = sizes[i].y});
        const GraphImage src = levels[i - 1];
        const GraphImage dst = levels[i];
        const glm::vec2 texel = 1.f / glm::vec2(sizes[i - 1]);
        const glm::uvec2 dstSize = sizes[i];
        graph.addComputePass(
            "post: flare downsample",
            [&](PassBuilder& b) {
                b.sampled(src, ShaderStages::Compute);
                b.storageWrite(dst, ShaderStages::Compute);
            },
            [=, pso = s.bloomDownPso](PassContext& ctx) {
                const DownPush p{ctx.sampledIndex(src), ctx.storageIndex(dst), kLinearClamp, 0u, texel, dstSize};
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(dstSize.x, dstSize.y);
            });
    }

    FlarePush base{};
    base.size = quarter;
    base.texel = 1.f / glm::vec2(quarter);
    base.aspect = static_cast<f32>(size.x) / static_cast<f32>(size.y);
    base.ghostIntensity = std::max(lf.ghostIntensity, 0.f);
    base.haloIntensity = std::max(lf.haloIntensity, 0.f);
    base.haloRadius = std::max(lf.haloRadius, 0.f);
    base.chromaticAberration = std::clamp(lf.chromaticAberration, 0.f, 0.5f);

    const GraphImage ghosts =
        graph.createImage("post flare ghosts", {.format = kWorkFormat, .width = quarter.x, .height = quarter.y});
    graph.addComputePass(
        "post: flare ghosts",
        [&](PassBuilder& b) {
            for (const GraphImage& l : levels) b.sampled(l, ShaderStages::Compute);
            b.storageWrite(ghosts, ShaderStages::Compute);
        },
        [=, pso = s.flareGhostsPso](PassContext& ctx) {
            FlarePush p = base;
            for (u32 i = 0; i < 4; ++i) p.levels[i] = ctx.sampledIndex(levels[i]);
            p.target = ctx.storageIndex(ghosts);
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatchFor(quarter.x, quarter.y);
        });

    GraphImage result = ghosts;
    for (u32 direction = 0; direction < 2; ++direction) {
        const GraphImage src = result;
        const GraphImage dst =
            graph.createImage("post flare blur", {.format = kWorkFormat, .width = quarter.x, .height = quarter.y});
        graph.addComputePass(
            "post: flare blur",
            [&](PassBuilder& b) {
                b.sampled(src, ShaderStages::Compute);
                b.storageWrite(dst, ShaderStages::Compute);
            },
            [=, pso = s.flareBlurPso](PassContext& ctx) {
                FlarePush p = base;
                p.source = ctx.sampledIndex(src);
                p.target = ctx.storageIndex(dst);
                p.direction = direction;
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(quarter.x, quarter.y);
            });
        result = dst;
    }
    return result; // quarter resolution, added by the tonemap pass
}

GraphImage PostProcess::addSpikes(Impl& s, FrameContext& frame, const SceneView& view, GraphImage color,
                                  glm::uvec2 size) {
    RenderGraph& graph = frame.graph;
    const DiffractionSpikeSettings& ds = settings.spikes;
    const glm::uvec2 half = glm::max(divideUp(size, 2), glm::uvec2(1));
    const glm::vec2 halfTexel = 1.f / glm::vec2(half);

    const GraphImage source =
        graph.createImage("post spike source", {.format = kWorkFormat, .width = half.x, .height = half.y});
    graph.addComputePass(
        "post: spike downsample",
        [&](PassBuilder& b) {
            b.sampled(color, ShaderStages::Compute);
            b.storageWrite(source, ShaderStages::Compute);
        },
        [=, pso = s.spikeDownPso](PassContext& ctx) {
            SpikePush p{};
            p.source = ctx.sampledIndex(color);
            p.target = ctx.storageIndex(source);
            p.size = half;
            p.texel = halfTexel;
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatchFor(half.x, half.y);
        });

    // Falloff length in half-resolution pixels, per channel (red longest).
    const f32 length = std::max(ds.length, 1e-3f) * static_cast<f32>(half.y);
    const f32 spread = std::clamp(ds.chromaticSpread, 0.f, 0.9f);
    const glm::vec3 lengths = length * glm::vec3(1.f + spread, 1.f, 1.f - spread);
    const glm::vec3 decay = 1.f / glm::max(lengths, glm::vec3(0.25f));
    // Passes with steps 1, 4, 16, ...: n passes reach 4^n - 1 pixels; go to ~4 lengths.
    u32 passes = 1;
    while (passes < 6 && static_cast<f32>((1u << (2 * passes)) - 1) < 4.f * lengths.r) ++passes;
    // Weight of the center tap in the composed kernel: the product of each pass's.
    glm::vec3 center(1.f);
    for (u32 p = 0; p < passes; ++p) {
        const f32 step = static_cast<f32>(1u << (2 * p));
        glm::vec3 sum(0.f);
        for (int t = -3; t <= 3; ++t) sum += glm::exp(-std::abs(static_cast<f32>(t)) * step * decay);
        center /= sum;
    }

    const u32 lines = std::clamp(ds.points / 2, 1u, 4u);
    GraphImage streaks[4];
    for (u32 line = 0; line < lines; ++line) {
        // One spike straight up at rotation 0, the others evenly spaced.
        const f32 angle = 1.5707963f + ds.rotation + static_cast<f32>(line) * 3.14159265f / static_cast<f32>(lines);
        const glm::vec2 direction(std::cos(angle), -std::sin(angle)); // pixels: y down
        GraphImage current = source;
        for (u32 p = 0; p < passes; ++p) {
            const GraphImage src = current;
            const GraphImage dst =
                graph.createImage("post spike streak", {.format = kWorkFormat, .width = half.x, .height = half.y});
            const f32 step = static_cast<f32>(1u << (2 * p));
            graph.addComputePass(
                "post: spike streak",
                [&](PassBuilder& b) {
                    b.sampled(src, ShaderStages::Compute);
                    b.storageWrite(dst, ShaderStages::Compute);
                },
                [=, pso = s.spikeStreakPso](PassContext& ctx) {
                    SpikePush q{};
                    q.source = ctx.sampledIndex(src);
                    q.target = ctx.storageIndex(dst);
                    q.size = half;
                    q.texel = halfTexel;
                    q.direction = direction;
                    q.step = step;
                    q.decay = glm::vec4(decay, 0.f);
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(q);
                    ctx.dispatchFor(half.x, half.y);
                });
            current = dst;
        }
        streaks[line] = current;
    }

    f32 share = std::max(ds.intensity, 0.f);
    if (ds.scaleWithAperture && view.lens.aperture > 0.f) {
        share *= std::clamp(std::sqrt(view.lens.aperture / 8.f), 0.5f, 2.f);
    }
    const GraphImage result =
        graph.createImage("post spikes", {.format = kWorkFormat, .width = half.x, .height = half.y});
    graph.addComputePass(
        "post: spike combine",
        [&](PassBuilder& b) {
            b.sampled(source, ShaderStages::Compute);
            for (u32 i = 0; i < lines; ++i) b.sampled(streaks[i], ShaderStages::Compute);
            b.storageWrite(result, ShaderStages::Compute);
        },
        [=, pso = s.spikeCombinePso](PassContext& ctx) {
            SpikePush q{};
            q.source = ctx.sampledIndex(source);
            q.target = ctx.storageIndex(result);
            q.size = half;
            q.texel = halfTexel;
            q.lines = lines;
            q.weight = share / static_cast<f32>(lines);
            q.center = glm::vec4(center, 0.f);
            for (u32 i = 0; i < lines; ++i) q.streaks[i] = ctx.sampledIndex(streaks[i]);
            ctx.bindPipeline(pso);
            ctx.pushConstants(q);
            ctx.dispatchFor(half.x, half.y);
        });
    return result; // half resolution, added by the tonemap pass
}

void PostProcess::resetHistory() {
    impl_->resetRequested = true;
    impl_->historyValid = false;
    impl_->snapExposure = true;
}

const PostStats& PostProcess::stats() const { return impl_->stats; }
const PostProcessConfig& PostProcess::config() const { return impl_->config; }

} // namespace iroha
