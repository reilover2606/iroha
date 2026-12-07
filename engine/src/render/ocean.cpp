#include "iroha/render/ocean.hpp"
#include "iroha/core/log.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/renderer.hpp"

#include <glm/common.hpp>
#include <glm/exponential.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>
#include <tuple>
#include <vector>

namespace iroha {

namespace {

// passes/ocean.slang
struct OceanParams {
    glm::vec4 patchSize;
    glm::vec4 cutLow;
    glm::vec4 cutHigh;
    glm::uvec4 displacement;
    glm::uvec4 derivatives;
    f32 windSpeed, windAngle, fetch, depth;
    f32 gravity, alpha, peakOmega, gamma;
    f32 swell, shortWavesFade, amplitude, choppiness;
    f32 time, dt, omegaQuantum;
    u32 seed;
    f32 foamThreshold, foamDecay, foamIntensity;
    u32 size;
    u32 logSize, cascadeCount, spectrum, fft;
    f32 tailOmega;
    u32 pad[3];
};
static_assert(sizeof(OceanParams) == 192);

struct OceanPush {
    VkDeviceAddress params;
    u32 direction;
    u32 pad;
};
static_assert(sizeof(OceanPush) == 16);

constexpr f32 kGravity = 9.81f;
constexpr VkFormat kComplexFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
constexpr VkFormat kFieldFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr f32 kPi = std::numbers::pi_v<f32>;

/// JONSWAP energy scale and peak angular frequency for a wind speed (m/s) and fetch (m).
f32 jonswapAlpha(f32 wind, f32 fetch) { return 0.076f * std::pow(kGravity * fetch / (wind * wind), -0.22f); }
f32 jonswapPeak(f32 wind, f32 fetch) { return 22.f * std::pow(wind * fetch / (kGravity * kGravity), -0.33f); }

/// The variance of the sea surface (m²): the JONSWAP spectrum integrated over frequency.
/// Short waves: past `tailOmega` the spectrum follows Toba's equilibrium range,
/// beta g u* w^-4 (beta = 0.08, u* = 0.036 U for a drag coefficient of 1.3e-3), which
/// grows with the wind where the w^-5 tail of a fully developed sea does not: stronger wind
/// roughens the ripples. It meets the JONSWAP tail (alpha g² w^-5) at w = alpha g / (beta u*).
f32 tobaOmega(f32 wind, f32 alpha) { return alpha * kGravity / (0.08f * 0.036f * wind); }

f32 spectrumVariance(f32 alpha, f32 peak, f32 gamma, f32 tailOmega) {
    f64 sum = 0.0;
    const f64 lo = 0.2 * peak, hi = 12.0 * peak;
    constexpr u32 steps = 2000;
    const f64 dw = (hi - lo) / steps;
    for (u32 i = 0; i < steps; ++i) {
        const f64 w = lo + (i + 0.5) * dw;
        const f64 sigma = w <= peak ? 0.07 : 0.09;
        const f64 r = std::exp(-(w - peak) * (w - peak) / (2.0 * sigma * sigma * peak * peak));
        const f64 ratio = peak / w;
        sum += alpha * kGravity * kGravity / std::pow(w, 5.0) * std::exp(-1.25 * std::pow(ratio, 4.0)) *
               std::pow(std::max<f64>(gamma, 1.0), r) * std::max(1.0, w / tailOmega) * dw;
    }
    return static_cast<f32>(sum);
}

/// Record a box-filtered mip chain of `img` from its level 0 (blits). The graph sees the
/// image in TRANSFER_DST_OPTIMAL before and after.
void recordMips(VkCommandBuffer cmd, const Image& img) {
    auto barrier = [&](u32 base, u32 count, VkImageLayout from, VkImageLayout to, VkAccessFlags2 srcAccess,
                       VkAccessFlags2 dstAccess) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.srcAccessMask = srcAccess;
        b.dstAccessMask = dstAccess;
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
    i32 w = static_cast<i32>(img.extent.width), h = static_cast<i32>(img.extent.height);
    for (u32 m = 1; m < img.mipLevels; ++m) {
        barrier(m - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        const i32 nw = std::max(1, w / 2), nh = std::max(1, h / 2);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
        blit.srcOffsets[1] = {w, h, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
        blit.dstOffsets[1] = {nw, nh, 1};
        vkCmdBlitImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        w = nw;
        h = nh;
    }
    if (img.mipLevels > 1) {
        barrier(0, img.mipLevels - 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_ACCESS_2_NONE, VK_ACCESS_2_NONE);
    }
}

/// Grid coordinate of vertex offset u (in vertex steps from the center) of the stretched
/// ocean mesh: spacing s0 at the center, growing by `growth` per meter.
f32 stretched(f32 u, f32 s0, f32 growth) {
    if (growth <= 0.f) return u * s0;
    return std::copysign(s0 / growth * (std::exp(growth * std::abs(u)) - 1.f), u);
}

} // namespace

struct Ocean::Impl {
    Renderer& renderer;
    Device& device;
    GpuScene& scene;
    OceanDesc desc;
    u32 logSize = 0;
    f32 growth = 0.f; ///< mesh spacing growth per meter

    Image spectrum, fft;
    std::array<Image, 4> displacement{}, derivatives{};
    std::array<TextureHandle, 4> displacementTex{}, derivativesTex{};
    Buffer params[Renderer::kFramesInFlight];
    PipelineHandle spectrumPso, evolvePso, fftPso, assemblePso;
    MeshHandle mesh;
    MaterialHandle material;

    glm::vec2 wind{0.f}; ///< current wind vector the sea follows (m/s)
    bool windValid = false;
    std::array<f32, 12> spectrumKey{};
    bool spectrumValid = false;
    glm::vec3 materialAbsorption{-1.f};
    f64 time = 0.0;
    OceanStats stats;

    Impl(Renderer& r, GpuScene& s, const OceanDesc& d) : renderer(r), device(r.device()), scene(s), desc(d) {}

    ~Impl() {
        scene.setOceanWaves({});
        for (u32 c = 0; c < 4; ++c) {
            scene.destroyTexture(displacementTex[c]);
            scene.destroyTexture(derivativesTex[c]);
        }
        scene.destroyMesh(mesh);
        scene.destroyMaterial(material);
        device.destroyImage(spectrum);
        device.destroyImage(fft);
        for (u32 c = 0; c < 4; ++c) {
            device.destroyImage(displacement[c]);
            device.destroyImage(derivatives[c]);
        }
        for (Buffer& b : params) device.destroyBuffer(b);
        PipelineManager& pm = renderer.pipelines();
        for (PipelineHandle h : {spectrumPso, evolvePso, fftPso, assemblePso}) {
            if (h.valid()) pm.destroy(h);
        }
    }

    Expected<void> init() {
        const u32 n = desc.resolution;
        logSize = static_cast<u32>(std::countr_zero(n));
        PipelineManager& pm = renderer.pipelines();
        struct Entry {
            PipelineHandle* handle;
            const char* entry;
        };
        for (const Entry& e : {Entry{&spectrumPso, "csSpectrum"}, Entry{&evolvePso, "csEvolve"},
                               Entry{&fftPso, "csFft"}, Entry{&assemblePso, "csAssemble"}}) {
            auto p = pm.createCompute({.compute = {"passes/ocean", e.entry}, .debugName = desc.name + " " + e.entry});
            if (!p) return Unexpected(p.error());
            *e.handle = *p;
        }
        for (u32 i = 0; i < Renderer::kFramesInFlight; ++i) {
            auto b = device.createBuffer(
                {sizeof(OceanParams), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu, "ocean params"});
            if (!b) return Unexpected(b.error());
            params[i] = *b;
        }

        // Frequency-space images: written before they are read, every frame (the
        // spectrum when it changes). Arrays of at least two layers, so their storage
        // views are 2D arrays.
        const u32 cascades = desc.cascadeCount;
        const std::string specName = desc.name + " spectrum", fftName = desc.name + " fft";
        auto sp = device.createImage({.format = kComplexFormat,
                                      .width = n,
                                      .height = n,
                                      .arrayLayers = std::max(cascades, 2u),
                                      .usage = VK_IMAGE_USAGE_STORAGE_BIT,
                                      .debugName = specName.c_str()});
        if (!sp) return Unexpected(sp.error());
        spectrum = *sp;
        auto ff = device.createImage({.format = kComplexFormat,
                                      .width = n,
                                      .height = n,
                                      .arrayLayers = 2 * cascades,
                                      .usage = VK_IMAGE_USAGE_STORAGE_BIT,
                                      .debugName = fftName.c_str()});
        if (!ff) return Unexpected(ff.error());
        fft = *ff;

        // The fields the scene samples: mipmapped, starting flat and without foam.
        const std::vector<u16> zeros(static_cast<usize>(n) * n * 4, 0);
        const u64 bytes = zeros.size() * sizeof(u16);
        for (u32 c = 0; c < cascades; ++c) {
            for (auto [img, tex, suffix] : {std::tuple{&displacement[c], &displacementTex[c], " displacement "},
                                            std::tuple{&derivatives[c], &derivativesTex[c], " derivatives "}}) {
                const std::string dn = desc.name + suffix + std::to_string(c);
                auto im = device.createImage({.format = kFieldFormat,
                                              .width = n,
                                              .height = n,
                                              .mipLevels = 0,
                                              .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                              .debugName = dn.c_str()});
                if (!im) return Unexpected(im.error());
                *img = *im;
                if (auto up = device.uploadImage(*img, zeros.data(), bytes, true); !up) return up;
                auto t = scene.importTexture(*img);
                if (!t) return Unexpected(t.error());
                *tex = *t;
            }
        }

        if (auto r = createMesh(); !r) return r;
        Material water;
        water.name = desc.name + " water";
        water.baseColorFactor = glm::vec4(1.f);
        water.roughnessFactor = 0.04f;
        water.metallicFactor = 0.f;
        water.transmissionFactor = 1.f;
        water.ior = 1.33f;
        water.thicknessFactor = 1.f; // one interface: photons continue in the water
        water.attenuationDistance = 1.f;
        water.oceanSurface = true;
        water.displacementBound = 30.f;
        auto m = scene.createMaterial(water);
        if (!m) return Unexpected(m.error());
        material = *m;
        return {};
    }

    Expected<void> createMesh() {
        const u32 n = desc.meshResolution;
        const f32 s0 = desc.meshSpacing;
        const f32 half = 0.5f * static_cast<f32>(n - 1);
        // Growth that reaches the extent at the edge (bisection; 0 = uniform when the
        // uniform grid already reaches it).
        growth = 0.f;
        if (s0 * half < desc.meshExtent) {
            f32 lo = 1e-7f, hi = 1.f;
            for (int i = 0; i < 80; ++i) {
                const f32 mid = 0.5f * (lo + hi);
                (stretched(half, s0, mid) < desc.meshExtent ? lo : hi) = mid;
            }
            growth = 0.5f * (lo + hi);
        }
        std::vector<Vertex> vertices(static_cast<usize>(n) * n);
        for (u32 j = 0; j < n; ++j) {
            const f32 z = stretched(static_cast<f32>(j) - half, s0, growth);
            for (u32 i = 0; i < n; ++i) {
                Vertex& v = vertices[static_cast<usize>(j) * n + i];
                v.position = {stretched(static_cast<f32>(i) - half, s0, growth), 0.f, z};
                v.normal = {0.f, 1.f, 0.f};
                v.tangent = {1.f, 0.f, 0.f, 1.f};
                v.uv = {static_cast<f32>(i) / static_cast<f32>(n - 1), static_cast<f32>(j) / static_cast<f32>(n - 1)};
            }
        }
        std::vector<u32> indices;
        indices.reserve(static_cast<usize>(n - 1) * (n - 1) * 6);
        for (u32 j = 0; j + 1 < n; ++j) {
            for (u32 i = 0; i + 1 < n; ++i) {
                const u32 a = j * n + i, b = a + n, c = a + 1, d = b + 1; // b: +z, c: +x
                for (u32 k : {a, b, c, c, b, d}) indices.push_back(k);
            }
        }
        auto m = scene.createMesh(vertices, indices, desc.name + " surface");
        if (!m) return Unexpected(m.error());
        mesh = *m;
        return {};
    }

    /// Wavenumber band of cascade c: from 6 cycles per tile of its own size (0 for the
    /// first) up to 6 cycles per tile of the next one (no limit for the last).
    [[nodiscard]] glm::vec2 band(u32 c) const {
        const f32 lo = c == 0 ? 0.f : 2.f * kPi / desc.patchSizes[static_cast<int>(c)] * 6.f;
        const f32 hi = c + 1 < desc.cascadeCount ? 2.f * kPi / desc.patchSizes[static_cast<int>(c + 1)] * 6.f : 1e9f;
        return {lo, hi};
    }
};

Ocean::Ocean(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Ocean::~Ocean() = default;

Expected<std::unique_ptr<Ocean>> Ocean::create(Renderer& renderer, GpuScene& scene, const OceanDesc& desc) {
    const u32 n = desc.resolution;
    if (n < 64 || n > 512 || (n & (n - 1)) != 0)
        return makeError(ErrorCode::InvalidArgument, "Ocean '{}': resolution must be 64, 128, 256 or 512", desc.name);
    if (desc.cascadeCount < 1 || desc.cascadeCount > 4)
        return makeError(ErrorCode::InvalidArgument, "Ocean '{}': cascadeCount must be 1 to 4", desc.name);
    for (u32 c = 0; c < desc.cascadeCount; ++c) {
        if (!(desc.patchSizes[static_cast<int>(c)] > 0.f) ||
            (c > 0 && !(desc.patchSizes[static_cast<int>(c)] < desc.patchSizes[static_cast<int>(c - 1)])))
            return makeError(ErrorCode::InvalidArgument, "Ocean '{}': patch sizes must be positive and decreasing",
                             desc.name);
    }
    if (desc.meshResolution < 2 || desc.meshResolution > 1024 || !(desc.meshSpacing > 0.f) ||
        !(desc.meshExtent > 0.f))
        return makeError(ErrorCode::InvalidArgument,
                         "Ocean '{}': mesh resolution must be 2 to 1024, spacing and extent positive", desc.name);
    auto impl = std::make_unique<Impl>(renderer, scene, desc);
    if (auto r = impl->init(); !r) return Unexpected(r.error());
    return std::unique_ptr<Ocean>(new Ocean(std::move(impl)));
}

glm::mat4 Ocean::meshTransform(glm::vec3 cameraPosition) const {
    const f32 step = impl_->desc.meshSpacing;
    const glm::vec2 snapped = glm::floor(glm::vec2(cameraPosition.x, cameraPosition.z) / step + 0.5f) * step;
    return glm::translate(glm::mat4(1.f), glm::vec3(snapped.x, impl_->desc.level, snapped.y));
}

f32 Ocean::level() const { return impl_->desc.level; }
void Ocean::setLevel(f32 level) { impl_->desc.level = level; }
MeshHandle Ocean::mesh() const { return impl_->mesh; }
MaterialHandle Ocean::material() const { return impl_->material; }
const OceanDesc& Ocean::desc() const { return impl_->desc; }
const OceanStats& Ocean::stats() const { return impl_->stats; }

void Ocean::addPasses(FrameContext& frame, f32 deltaTime, const Wind& wind) {
    Impl& s = *impl_;
    const OceanSettings& st = settings;
    RenderGraph& graph = frame.graph;
    const u32 slot = frame.frameSlot;
    const u32 n = s.desc.resolution;
    const u32 cascades = s.desc.cascadeCount;

    // -- Time and wind.
    const f32 dt = st.paused ? 0.f : std::clamp(deltaTime, 0.f, 0.25f) * std::max(st.timeScale, 0.f);
    const f64 period = std::max<f64>(st.repeatPeriod, 1.0);
    s.time = std::fmod(s.time + dt, period);
    s.stats.time += dt;
    const glm::vec2 target = wind.vector() * std::max(wind.speed, 0.f);
    if (!s.windValid || st.windResponse <= 0.f) {
        s.wind = target;
        s.windValid = true;
    } else if (dt > 0.f) {
        s.wind += (target - s.wind) * (1.f - std::exp(-dt / st.windResponse));
        if (glm::length(target - s.wind) < 1e-3f) s.wind = target;
    }
    s.stats.wind = s.wind;
    const f32 speed = std::max(glm::length(s.wind), 0.1f); // a flat calm still has ripples
    const f32 angle = glm::length(s.wind) > 1e-4f ? std::atan2(s.wind.y, s.wind.x) : 0.f;
    // Past a dimensionless fetch gF/U² of about 1.7e4 the sea is fully developed: the
    // JONSWAP fetch laws reach the Pierson-Moskowitz peak (wU/g = 0.855), and a longer fetch
    // adds nothing.
    const f32 fetch = std::clamp(st.fetch, 10.f, std::max(1.7e4f * speed * speed / kGravity, 10.f));
    const f32 alpha = jonswapAlpha(speed, fetch);
    const f32 peak = jonswapPeak(speed, fetch);
    const f32 gamma = std::max(st.peakEnhancement, 1.f);
    const f32 tailOmega = tobaOmega(speed, alpha);

    // -- Spectrum: regenerated when anything it depends on changed.
    const std::array<f32, 12> key{speed, angle, fetch, std::max(st.depth, 0.1f), std::max(st.amplitude, 0.f), gamma,
                                  std::max(st.swell, 0.f), std::max(st.shortWavesFade, 0.f),
                                  static_cast<f32>(period), 0.f, 0.f, 0.f};
    bool regenerate = !s.spectrumValid;
    for (usize i = 0; i < key.size() && !regenerate; ++i) {
        regenerate = std::abs(key[i] - s.spectrumKey[i]) > 1e-5f * std::max(1.f, std::abs(key[i]));
    }
    if (regenerate) {
        s.spectrumKey = key;
        s.spectrumValid = true;
        ++s.stats.spectrumUpdates;
    }
    const f32 variance = spectrumVariance(alpha, peak, gamma, tailOmega);
    s.stats.significantHeight = 4.f * std::sqrt(variance) * std::max(st.amplitude, 0.f);
    s.stats.peakPeriod = 2.f * kPi / peak;
    s.stats.peakWavelength = 2.f * kPi * kGravity / (peak * peak);

    OceanParams p{};
    for (u32 c = 0; c < cascades; ++c) {
        const int ci = static_cast<int>(c);
        p.patchSize[ci] = s.desc.patchSizes[ci];
        const glm::vec2 b = s.band(c);
        p.cutLow[ci] = b.x;
        p.cutHigh[ci] = b.y;
        p.displacement[ci] = s.displacement[c].storageIndex;
        p.derivatives[ci] = s.derivatives[c].storageIndex;
    }
    p.windSpeed = speed;
    p.windAngle = angle;
    p.fetch = fetch;
    p.depth = std::max(st.depth, 0.1f);
    p.gravity = kGravity;
    p.alpha = alpha;
    p.peakOmega = peak;
    p.tailOmega = tailOmega;
    p.gamma = gamma;
    p.swell = std::max(st.swell, 0.f);
    p.shortWavesFade = std::max(st.shortWavesFade, 0.f);
    p.amplitude = std::max(st.amplitude, 0.f);
    p.choppiness = std::clamp(st.choppiness, 0.f, 2.f);
    p.time = static_cast<f32>(s.time);
    p.dt = dt;
    p.omegaQuantum = static_cast<f32>(2.0 * std::numbers::pi / period);
    p.seed = s.desc.seed;
    p.foamThreshold = st.foamThreshold;
    p.foamDecay = std::max(st.foamDecay, 0.f);
    p.foamIntensity = std::max(st.foamIntensity, 0.f);
    p.size = n;
    p.logSize = s.logSize;
    p.cascadeCount = cascades;
    p.spectrum = s.spectrum.storageIndex;
    p.fft = s.fft.storageIndex;
    std::memcpy(s.params[slot].mapped, &p, sizeof(p));
    vmaFlushAllocation(s.device.allocator(), s.params[slot].allocation, 0, VK_WHOLE_SIZE);

    // -- Passes.
    constexpr VkImageLayout kRead = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const GraphBuffer paramsBuffer = graph.importBuffer("ocean params", s.params[slot]);
    const GraphImage spectrum = graph.importImage("ocean spectrum", s.spectrum);
    const GraphImage fft = graph.importImage("ocean fft", s.fft);
    std::array<GraphImage, 4> disp{}, deriv{};
    for (u32 c = 0; c < cascades; ++c) {
        disp[c] = graph.importImage("ocean displacement", s.displacement[c], kRead);
        deriv[c] = graph.importImage("ocean derivatives", s.derivatives[c], kRead);
    }
    const OceanPush base{s.params[slot].address, 0, 0};

    if (regenerate) {
        graph.addComputePass(
            "ocean: spectrum",
            [&](PassBuilder& b) {
                b.buffer(paramsBuffer, BufferAccess::StorageRead, ShaderStages::Compute);
                b.storageWrite(spectrum, ShaderStages::Compute);
            },
            [=, pso = s.spectrumPso](PassContext& ctx) {
                ctx.bindPipeline(pso);
                ctx.pushConstants(base);
                ctx.dispatchFor(n, n, cascades, 8, 8, 1);
            });
    }
    graph.addComputePass(
        "ocean: evolve",
        [&](PassBuilder& b) {
            b.buffer(paramsBuffer, BufferAccess::StorageRead, ShaderStages::Compute);
            b.storageRead(spectrum, ShaderStages::Compute);
            b.storageWrite(fft, ShaderStages::Compute);
        },
        [=, pso = s.evolvePso](PassContext& ctx) {
            ctx.bindPipeline(pso);
            ctx.pushConstants(base);
            ctx.dispatchFor(n, n, cascades, 8, 8, 1);
        });
    for (u32 direction : {0u, 1u}) {
        graph.addComputePass(
            direction == 0 ? "ocean: fft rows" : "ocean: fft columns",
            [&](PassBuilder& b) {
                b.buffer(paramsBuffer, BufferAccess::StorageRead, ShaderStages::Compute);
                b.storageReadWrite(fft, ShaderStages::Compute);
            },
            [=, pso = s.fftPso](PassContext& ctx) {
                OceanPush push = base;
                push.direction = direction;
                ctx.bindPipeline(pso);
                ctx.pushConstants(push);
                ctx.dispatch(n, 2 * cascades, 1);
            });
    }
    graph.addComputePass(
        "ocean: assemble",
        [&](PassBuilder& b) {
            b.buffer(paramsBuffer, BufferAccess::StorageRead, ShaderStages::Compute);
            b.storageRead(fft, ShaderStages::Compute);
            for (u32 c = 0; c < cascades; ++c) {
                b.storageReadWrite(disp[c], ShaderStages::Compute);
                b.storageWrite(deriv[c], ShaderStages::Compute);
            }
        },
        [=, pso = s.assemblePso](PassContext& ctx) {
            ctx.bindPipeline(pso);
            ctx.pushConstants(base);
            ctx.dispatchFor(n, n, cascades, 8, 8, 1);
        });
    graph.addTransferPass(
        "ocean: mips",
        [&](PassBuilder& b) {
            for (u32 c = 0; c < cascades; ++c) {
                b.transferDst(disp[c]);
                b.transferDst(deriv[c]);
            }
        },
        [=](PassContext& ctx) {
            for (u32 c = 0; c < cascades; ++c) {
                recordMips(ctx.cmd(), ctx.image(disp[c]));
                recordMips(ctx.cmd(), ctx.image(deriv[c]));
            }
        });
    // Hand the fields to the scene passes (vertex and fragment shaders, every pass).
    graph.addComputePass(
        "ocean: publish",
        [&](PassBuilder& b) {
            for (u32 c = 0; c < cascades; ++c) {
                b.sampled(disp[c], ShaderStages::All);
                b.sampled(deriv[c], ShaderStages::All);
            }
        },
        [](PassContext&) {});

    // -- The scene's view of the waves, and the material's absorption (caustics).
    const BindlessIndex sampler = static_cast<BindlessIndex>(DefaultSampler::LinearRepeat);
    OceanWaves waves;
    waves.cascadeCount = cascades;
    for (u32 c = 0; c < cascades; ++c) {
        waves.displacement[c] = {s.displacementTex[c], sampler};
        waves.derivatives[c] = {s.derivativesTex[c], sampler};
        waves.patchSize[c] = s.desc.patchSizes[static_cast<int>(c)];
    }
    waves.texels = n;
    waves.level = s.desc.level;
    waves.absorption = st.absorption;
    waves.scattering = st.scattering;
    waves.foamColor = st.foamColor;
    waves.crestGlow = st.crestGlow;
    waves.lodSpacing = s.desc.meshSpacing;
    waves.lodGrowth = s.growth;
    s.scene.setOceanWaves(waves);
    if (st.absorption != s.materialAbsorption) {
        s.materialAbsorption = st.absorption;
        if (const Material* m = s.scene.material(s.material)) {
            Material updated = *m;
            updated.attenuationDistance = 1.f;
            updated.attenuationColor = glm::exp(-glm::max(st.absorption, glm::vec3(0.f)));
            s.scene.updateMaterial(s.material, updated);
        }
    }
}

} // namespace iroha
