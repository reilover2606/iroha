#include "iroha/render/ocean.hpp"
#include "iroha/core/log.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/renderer.hpp"
#include "ocean_shore.hpp"
#include "ocean_surface.hpp"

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

// passes/ocean_shore.slang
struct ShoreParams {
    glm::vec4 region;
    glm::ivec2 base, previousBase;
    glm::vec2 wind, center;
    glm::vec2 lean;
    f32 texel;
    u32 size;
    u32 historyValid;
    f32 phase, frequency, height;
    f32 wavelength, depth, runup, variation;
    f32 leeExposure, foam, foamDecay, dt;
    u32 waves, surface, displacement, derivatives;
    u32 seaDisplacement;
    f32 seaPatch, seaHeight;
};
static_assert(sizeof(ShoreParams) == 140);

struct ShorePush {
    VkDeviceAddress params;
};

/// Waves the shore's phase counts before it wraps (kPhaseWrap in the shader).
constexpr f64 kShorePhaseWrap = 1024.0;
/// Seconds for the direction and rhythm of the shore's waves to follow the sea's: slow,
/// because a change moves every crest between the shore and the open sea.
constexpr f32 kShoreResponse = 20.f;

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
    const OceanSettings* settings = nullptr; ///< the owner's

    // The shore (setSeabed). The window's images exist from the first seabed on.
    std::vector<f32> seabedHeights;
    glm::uvec2 seabedResolution{0};
    f32 seabedCell = 1.f;
    glm::vec2 seabedCenter{0.f};
    f32 shoreLevel = 0.f; ///< the sea level the fields were computed at
    shore::Fields shoreFields;
    Image shoreWaves, shoreSurface;
    TextureHandle shoreSurfaceTex;
    Image shoreDisplacement, shoreDerivatives;
    TextureHandle shoreDisplacementTex, shoreDerivativesTex;
    PipelineHandle shorePso, shoreDerivePso;
    Buffer shoreParams[Renderer::kFramesInFlight];
    glm::ivec2 shoreBase{0};
    bool shoreHistory = false;
    f64 shorePhase = 0.0;
    glm::vec2 shoreLean{0.f}; ///< the wind direction their crests lean with offshore
    f32 shoreFrequency = 0.f; ///< waves per second, 0 = not set yet
    f32 shoreWavelength = 0.f;
    mutable glm::vec2 cameraXz{0.f}; ///< from the last meshTransform
    std::unique_ptr<sea::Waves> seaWaves; ///< surfaceAt's
    sea::Shore shoreNow;

    Impl(Renderer& r, GpuScene& s, const OceanDesc& d) : renderer(r), device(r.device()), scene(s), desc(d) {}

    ~Impl() {
        scene.setOceanWaves({});
        destroySeabed();
        scene.destroyTexture(shoreDisplacementTex);
        scene.destroyTexture(shoreDerivativesTex);
        device.destroyImage(shoreDisplacement);
        device.destroyImage(shoreDerivatives);
        for (Buffer& b : shoreParams) device.destroyBuffer(b);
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
        for (PipelineHandle h : {spectrumPso, evolvePso, fftPso, assemblePso, shorePso, shoreDerivePso}) {
            if (h.valid()) pm.destroy(h);
        }
    }

    Expected<void> init() {
        const u32 n = desc.resolution;
        logSize = static_cast<u32>(std::countr_zero(n));
        // surfaceAt: the cascades of the waves that move things.
        std::vector<sea::Tile> tiles;
        for (u32 c = 0; c < desc.cascadeCount; ++c) {
            const f32 size = desc.patchSizes[static_cast<int>(c)];
            const glm::vec2 b = band(c);
            tiles.push_back({size, b.x, b.y, n, c});
            if (size <= 5.f * 64.f || tiles.size() == 2) break; // sea::Waves has 128 texels: down to 5 m
        }
        seaWaves = std::make_unique<sea::Waves>(std::move(tiles));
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

        for (u32 c = 0; c < cascades; ++c) {
            for (auto [img, tex, suffix] : {std::tuple{&displacement[c], &displacementTex[c], " displacement "},
                                            std::tuple{&derivatives[c], &derivativesTex[c], " derivatives "}}) {
                if (auto r = createField(desc.name + suffix + std::to_string(c), n, *img, *tex); !r) return r;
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

    /// A field the scene samples: mipmapped, starting flat and without foam.
    Expected<void> createField(const std::string& name, u32 n, Image& img, TextureHandle& tex) {
        auto im = device.createImage({.format = kFieldFormat,
                                      .width = n,
                                      .height = n,
                                      .mipLevels = 0,
                                      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                      .debugName = name.c_str()});
        if (!im) return Unexpected(im.error());
        img = *im;
        const std::vector<u16> zeros(static_cast<usize>(n) * n * 4, 0);
        if (auto up = device.uploadImage(img, zeros.data(), zeros.size() * sizeof(u16), true); !up) return up;
        auto t = scene.importTexture(img);
        if (!t) return Unexpected(t.error());
        tex = *t;
        return {};
    }

    /// The shore's window, pipelines and parameters: made with the first seabed.
    Expected<void> createShore() {
        PipelineManager& pm = renderer.pipelines();
        for (auto [handle, entry] :
             {std::pair{&shorePso, "csShore"}, std::pair{&shoreDerivePso, "csShoreDerive"}}) {
            if (handle->valid()) continue;
            auto p = pm.createCompute({.compute = {"passes/ocean_shore", entry}, .debugName = desc.name + " " + entry});
            if (!p) return Unexpected(p.error());
            *handle = *p;
        }
        for (Buffer& b : shoreParams) {
            if (b.buffer != VK_NULL_HANDLE) continue;
            auto r = device.createBuffer({sizeof(ShoreParams), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          MemoryUsage::CpuToGpu, "ocean shore params"});
            if (!r) return Unexpected(r.error());
            b = *r;
        }
        for (auto [img, tex, suffix] :
             {std::tuple{&shoreDisplacement, &shoreDisplacementTex, " shore displacement"},
              std::tuple{&shoreDerivatives, &shoreDerivativesTex, " shore derivatives"}}) {
            if (img->image != VK_NULL_HANDLE) continue;
            if (auto r = createField(desc.name + suffix, desc.shoreResolution, *img, *tex); !r) return r;
        }
        return {};
    }

    void destroySeabed() {
        scene.destroyTexture(shoreSurfaceTex);
        shoreSurfaceTex = {};
        device.destroyImage(shoreWaves);
        device.destroyImage(shoreSurface);
        shoreWaves = {};
        shoreSurface = {};
    }

    /// The shore's fields for the seabed at the current sea level, on the GPU.
    Expected<void> updateShore() {
        shore::Fields fields = shore::computeFields(seabedHeights, seabedResolution, seabedCell, desc.level,
                                                    settings->shore.minIslandArea);
        auto upload = [&](const std::vector<glm::vec4>& data, const std::string& name) -> Expected<Image> {
            auto im = device.createImage({.format = kComplexFormat,
                                          .width = seabedResolution.x,
                                          .height = seabedResolution.y,
                                          .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                          .debugName = name.c_str()});
            if (!im) return Unexpected(im.error());
            Image img = *im;
            if (auto up = device.uploadImage(img, data.data(), data.size() * sizeof(glm::vec4), false); !up) {
                device.destroyImage(img);
                return Unexpected(up.error());
            }
            return img;
        };
        auto waves = upload(fields.waves, desc.name + " shore waves");
        if (!waves) return Unexpected(waves.error());
        auto surface = upload(fields.surface, desc.name + " shore surface");
        if (!surface) {
            device.destroyImage(*waves);
            return Unexpected(surface.error());
        }
        auto tex = scene.importTexture(*surface);
        if (!tex) {
            device.destroyImage(*waves);
            device.destroyImage(*surface);
            return Unexpected(tex.error());
        }
        destroySeabed(); // deferred: frames in flight may still read them
        shoreWaves = *waves;
        shoreSurface = *surface;
        shoreSurfaceTex = *tex;
        shoreFields = std::move(fields);
        shoreLevel = desc.level;
        stats.dryBasinArea = shoreFields.dryBasinArea;
        return {};
    }

    [[nodiscard]] bool hasSeabed() const { return !seabedHeights.empty(); }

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
        const MeshClusters whole; // the waves move its triangles too far for clusters
        auto m = scene.createMesh(vertices, indices, desc.name + " surface", {}, {}, &whole);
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

Ocean::Ocean(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) { impl_->settings = &settings; }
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
    if (desc.shoreResolution < 64 || desc.shoreResolution > 2048 || !std::has_single_bit(desc.shoreResolution) ||
        !(desc.shoreWindow > 0.f))
        return makeError(ErrorCode::InvalidArgument,
                         "Ocean '{}': shoreResolution must be a power of 2 from 64 to 2048, shoreWindow positive",
                         desc.name);
    auto impl = std::make_unique<Impl>(renderer, scene, desc);
    if (auto r = impl->init(); !r) return Unexpected(r.error());
    return std::unique_ptr<Ocean>(new Ocean(std::move(impl)));
}

glm::mat4 Ocean::meshTransform(glm::vec3 cameraPosition) const {
    const f32 step = impl_->desc.meshSpacing;
    impl_->cameraXz = {cameraPosition.x, cameraPosition.z}; // the shore's window follows too
    const glm::vec2 snapped = glm::floor(glm::vec2(cameraPosition.x, cameraPosition.z) / step + 0.5f) * step;
    return glm::translate(glm::mat4(1.f), glm::vec3(snapped.x, impl_->desc.level, snapped.y));
}

f32 Ocean::level() const { return impl_->desc.level; }
void Ocean::setLevel(f32 level) { impl_->desc.level = level; }

Expected<void> Ocean::setSeabed(const OceanSeabed& seabed) {
    Impl& s = *impl_;
    const glm::uvec2 n = seabed.resolution;
    if (n.x < 3 || n.y < 3 || n.x > 4096 || n.y > 4096 || seabed.heights.size() != static_cast<usize>(n.x) * n.y ||
        !(seabed.cellSize > 0.f))
        return makeError(ErrorCode::InvalidArgument,
                         "Ocean '{}': a seabed needs 3 to 4096 samples per side, as many heights and a positive cell size",
                         s.desc.name);
    if (!std::all_of(seabed.heights.begin(), seabed.heights.end(), [](f32 h) { return std::isfinite(h); }))
        return makeError(ErrorCode::InvalidArgument, "Ocean '{}': the seabed's heights must be finite", s.desc.name);
    if (auto r = s.createShore(); !r) return r;
    auto heights = std::exchange(s.seabedHeights, std::vector<f32>(seabed.heights.begin(), seabed.heights.end()));
    const auto resolution = std::exchange(s.seabedResolution, n);
    const auto cell = std::exchange(s.seabedCell, seabed.cellSize);
    const auto center = std::exchange(s.seabedCenter, seabed.center);
    if (auto r = s.updateShore(); !r) {
        s.seabedHeights = std::move(heights);
        s.seabedResolution = resolution;
        s.seabedCell = cell;
        s.seabedCenter = center;
        return r;
    }
    return {};
}

void Ocean::clearSeabed() {
    impl_->destroySeabed();
    impl_->seabedHeights.clear();
    impl_->shoreFields = {};
    impl_->shoreHistory = false;
    impl_->stats.dryBasinArea = impl_->stats.shoreDepth = impl_->stats.shoreWaveHeight = 0.f;
}

bool Ocean::hasSeabed() const { return impl_->hasSeabed(); }

std::optional<OceanShorePoint> Ocean::shoreAt(glm::vec2 xz) const {
    const Impl& s = *impl_;
    if (!s.hasSeabed()) return std::nullopt;
    const glm::vec2 last = glm::vec2(s.seabedResolution) - 1.f;
    const glm::vec2 q = (xz - s.seabedCenter) / s.seabedCell + 0.5f * last;
    if (!(q.x >= 0.f && q.y >= 0.f && q.x <= last.x && q.y <= last.y)) return std::nullopt;
    const glm::uvec2 i = glm::min(glm::uvec2(q), s.seabedResolution - 2u);
    const glm::vec2 f = q - glm::vec2(i);
    auto sample = [&](const std::vector<glm::vec4>& v) {
        const usize a = static_cast<usize>(i.y) * s.seabedResolution.x + i.x, b = a + s.seabedResolution.x;
        return glm::mix(glm::mix(v[a], v[a + 1], f.x), glm::mix(v[b], v[b + 1], f.x), f.y);
    };
    const glm::vec4 w = sample(s.shoreFields.waves);
    return OceanShorePoint{.depth = w.w,
                           .distance = w.y,
                           .travelTime = w.x,
                           .slope = w.z,
                           .reached = sample(s.shoreFields.surface).y > -0.5f};
}

OceanSurfacePoint Ocean::surfaceAt(glm::vec2 xz, f32 ahead) const {
    const Impl& s = *impl_;
    OceanSurfacePoint out;
    out.height = s.desc.level;
    out.depth = std::max(settings.depth, 0.1f);
    if (!std::isfinite(xz.x) || !std::isfinite(xz.y) || !s.spectrumValid) return out;
    const f32 later = settings.paused || !std::isfinite(ahead) ? 0.f : ahead * std::max(settings.timeScale, 0.f);
    s.seaWaves->setTime(s.time + static_cast<f64>(later));
    const f32 choppiness = std::clamp(settings.choppiness, 0.f, 2.f);
    const bool coast = s.hasSeabed() && !s.shoreFields.surface.empty();
    const glm::vec2 cells = glm::vec2(s.seabedResolution);
    const glm::vec2 extent = cells * s.seabedCell;
    const bool shoreWaves = coast && s.shoreNow.frequency > 0.f;

    // oceanShore of scene.slang.
    struct Ground {
        f32 depth;
        glm::vec4 field;
    };
    const auto ground = [&](glm::vec2 at) {
        const glm::vec2 uv = (at - s.seabedCenter) / extent + 0.5f;
        Ground g{0.f, sea::sampleField(s.shoreFields.surface, s.seabedResolution, uv)};
        const glm::vec2 beyond = glm::max(glm::abs(uv - 0.5f) - 0.5f, glm::vec2(0.f)) * extent;
        g.depth = g.field.x > 0.f ? g.field.x + 0.1f * glm::length(beyond) : g.field.x;
        return g;
    };
    // oceanDisplacement: the water that rests at `at`.
    const auto moved = [&](glm::vec2 at) {
        sea::Motion sum;
        const Ground g = coast ? ground(at) : Ground{};
        for (usize i = 0; i < s.seaWaves->tileCount(); ++i) {
            sea::Motion m = s.seaWaves->sample(i, at);
            f32 share = 1.f;
            if (coast) {
                const u32 c = s.seaWaves->tile(i).index;
                const f32 fade = c == 0 ? s.stats.shoreDepth : std::min(s.stats.shoreDepth, s.desc.patchSizes[static_cast<int>(c)] / 12.f);
                share = glm::smoothstep(0.f, std::max(fade, 1e-3f), g.depth);
            }
            const glm::vec3 scale = share * glm::vec3(choppiness, 1.f, choppiness);
            sum.offset += m.offset * scale;
            sum.velocity += m.velocity * scale;
        }
        if (!coast) return sum;
        // Solid shores: the water rises against them instead of moving through them.
        const glm::vec2 blocked(g.field.z, g.field.w);
        const f32 share = glm::length(blocked), gain = 1.f + std::max(g.field.y, 0.f);
        for (glm::vec3* v : {&sum.offset, &sum.velocity}) {
            v->y *= gain;
            if (share <= 1e-4f) continue;
            const glm::vec2 stopped = blocked * (glm::dot(glm::vec2(v->x, v->z), blocked) / share);
            *v -= glm::vec3(stopped.x, 0.f, stopped.y);
        }
        if (shoreWaves) {
            constexpr f32 kStep = 0.05f;
            const glm::vec3 now = sea::shoreOffset(s.shoreNow, s.shoreFields, s.seabedResolution, at, later * s.shoreNow.frequency);
            sum.offset += now;
            if (now != glm::vec3(0.f) && !settings.paused) {
                const glm::vec3 before =
                    sea::shoreOffset(s.shoreNow, s.shoreFields, s.seabedResolution, at, (later - kStep) * s.shoreNow.frequency);
                // A crest that jumps from wave to wave is not a current.
                sum.velocity += glm::clamp((now - before) / kStep, glm::vec3(-10.f), glm::vec3(10.f));
            }
        }
        return sum;
    };
    // The water at xz rests elsewhere: the one that the waves have moved here. Converges where they do not fold over.
    const auto heightAt = [&](glm::vec2 at, glm::vec2& rest, sea::Motion& m) {
        for (int i = 0; i < 4; ++i) {
            m = moved(rest);
            const glm::vec2 off = rest + glm::vec2(m.offset.x, m.offset.z) - at;
            if (glm::dot(off, off) < 1e-6f) break;
            rest -= off;
        }
        return m.offset.y;
    };
    glm::vec2 rest = xz;
    sea::Motion here;
    out.height += heightAt(xz, rest, here);
    out.velocity = here.velocity * (settings.paused ? 0.f : std::max(settings.timeScale, 0.f));
    constexpr f32 kApart = 0.5f;
    glm::vec2 restX = rest + glm::vec2(kApart, 0.f), restZ = rest + glm::vec2(0.f, kApart);
    sea::Motion unused;
    const f32 dx = heightAt(xz + glm::vec2(kApart, 0.f), restX, unused) - here.offset.y;
    const f32 dz = heightAt(xz + glm::vec2(0.f, kApart), restZ, unused) - here.offset.y;
    out.normal = glm::normalize(glm::vec3(-dx, kApart, -dz));
    if (coast) {
        const Ground g = ground(xz);
        out.depth = std::max(out.height - s.desc.level + g.depth, 0.f);
        out.wet = out.depth > 0.f && g.field.y > -0.5f;
    }
    return out;
}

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
        bool jump = !s.spectrumValid || dt <= 0.f;
        for (usize i = 0; i < key.size() && !jump; ++i) jump = std::abs(key[i] - s.spectrumKey[i]) > 0.02f * std::max(1.f, std::abs(key[i]));
        s.seaWaves->setSpectrum({.windSpeed = speed,
                              .windAngle = angle,
                              .depth = std::max(st.depth, 0.1f),
                              .alpha = alpha,
                              .peakOmega = peak,
                              .tailOmega = tailOmega,
                              .gamma = gamma,
                              .swell = std::max(st.swell, 0.f),
                              .shortWavesFade = std::max(st.shortWavesFade, 0.f),
                              .amplitude = std::max(st.amplitude, 0.f),
                              .period = period,
                              .seed = s.desc.seed},
                             jump);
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

    // -- The shore: its waves, in a window around the camera.
    const bool coast = s.hasSeabed();
    if (coast && std::abs(s.desc.level - s.shoreLevel) > 0.02f) {
        if (auto r = s.updateShore(); !r) {
            log::error("Ocean '{}': shore update failed: {}", s.desc.name, r.error().message);
            s.shoreLevel = s.desc.level; // once
        }
    }
    GraphImage shoreDisp, shoreDeriv;
    glm::vec2 windowCenter(0.f);
    if (coast) {
        const OceanShoreSettings& ss = st.shore;
        const u32 size = s.desc.shoreResolution;
        const f32 texel = s.desc.shoreWindow / static_cast<f32>(size);
        const f32 significant = s.stats.significantHeight;
        // Very long swells are capped: at the shore they would leave minutes between waves.
        const f32 frequency = 1.f / std::clamp(s.stats.peakPeriod, 1.f, 14.f);
        const f32 wavelength = kGravity / (2.f * kPi * frequency * frequency);
        const glm::vec2 heading(std::cos(angle), std::sin(angle));
        if (s.shoreFrequency <= 0.f) {
            s.shoreFrequency = frequency;
            s.shoreWavelength = wavelength;
            s.shoreLean = heading;
        } else {
            const f32 follow = 1.f - std::exp(-dt / kShoreResponse);
            s.shoreFrequency += (frequency - s.shoreFrequency) * follow;
            s.shoreWavelength += (wavelength - s.shoreWavelength) * follow;
            s.shoreLean += (heading - s.shoreLean) * follow;
        }
        s.shorePhase = std::fmod(s.shorePhase + static_cast<f64>(dt) * s.shoreFrequency, kShorePhaseWrap);
        s.stats.shoreDepth =
            ss.depth > 0.f ? ss.depth : std::clamp(std::max(0.15f * s.stats.peakWavelength, 3.f * significant), 0.5f, 15.f);
        s.stats.shoreWaveHeight = 0.7f * significant * std::max(ss.waveHeight, 0.f);

        const glm::vec2 eye = s.cameraXz;
        const glm::ivec2 corner = glm::ivec2(glm::floor(eye / texel)) - static_cast<i32>(size / 2);
        windowCenter = (glm::vec2(corner) + 0.5f * static_cast<f32>(size)) * texel;
        ShoreParams sp{};
        const glm::vec2 extent = glm::vec2(s.seabedResolution) * s.seabedCell;
        sp.region = glm::vec4(s.seabedCenter - 0.5f * extent, 1.f / extent);
        sp.base = corner;
        sp.previousBase = s.shoreBase;
        sp.wind = heading;
        sp.center = s.seabedCenter;
        sp.lean = s.shoreLean;
        sp.texel = texel;
        sp.size = size;
        sp.historyValid = s.shoreHistory ? 1 : 0;
        sp.phase = static_cast<f32>(s.shorePhase);
        sp.frequency = s.shoreFrequency;
        sp.height = s.stats.shoreWaveHeight;
        sp.wavelength = s.shoreWavelength;
        sp.depth = s.stats.shoreDepth;
        sp.runup = std::max(ss.runup, 0.f);
        sp.variation = std::clamp(ss.variation, 0.f, 1.5f);
        sp.leeExposure = std::clamp(ss.leeExposure, 0.f, 1.f);
        sp.foam = std::max(ss.foamIntensity, 0.f);
        sp.foamDecay = std::max(ss.foamDecay, 0.f);
        sp.dt = dt;
        sp.waves = s.shoreWaves.sampledIndex;
        sp.surface = s.shoreSurface.sampledIndex;
        sp.displacement = s.shoreDisplacement.storageIndex;
        sp.derivatives = s.shoreDerivatives.storageIndex;
        sp.seaDisplacement = s.displacement[0].sampledIndex;
        sp.seaPatch = s.desc.patchSizes[0];
        sp.seaHeight = significant;
        std::memcpy(s.shoreParams[slot].mapped, &sp, sizeof(sp));
        vmaFlushAllocation(s.device.allocator(), s.shoreParams[slot].allocation, 0, VK_WHOLE_SIZE);
        s.shoreBase = corner;
        s.shoreHistory = true;
        s.shoreNow = {.region = sp.region,
                      .wind = sp.wind,
                      .center = sp.center,
                      .lean = sp.lean,
                      .phase = sp.phase,
                      .frequency = sp.frequency,
                      .height = sp.height,
                      .wavelength = sp.wavelength,
                      .depth = sp.depth,
                      .runup = sp.runup,
                      .variation = sp.variation,
                      .leeExposure = sp.leeExposure};

        const GraphBuffer shoreBuffer = graph.importBuffer("ocean shore params", s.shoreParams[slot]);
        shoreDisp = graph.importImage("ocean shore displacement", s.shoreDisplacement, kRead);
        shoreDeriv = graph.importImage("ocean shore derivatives", s.shoreDerivatives, kRead);
        const ShorePush push{s.shoreParams[slot].address};
        graph.addComputePass(
            "ocean: shore waves",
            [&](PassBuilder& b) {
                b.buffer(shoreBuffer, BufferAccess::StorageRead, ShaderStages::Compute);
                b.sampled(disp[0], ShaderStages::Compute);
                b.storageReadWrite(shoreDisp, ShaderStages::Compute);
            },
            [=, pso = s.shorePso](PassContext& ctx) {
                ctx.bindPipeline(pso);
                ctx.pushConstants(push);
                ctx.dispatchFor(size, size, 1, 8, 8, 1);
            });
        graph.addComputePass(
            "ocean: shore slopes",
            [&](PassBuilder& b) {
                b.buffer(shoreBuffer, BufferAccess::StorageRead, ShaderStages::Compute);
                b.storageRead(shoreDisp, ShaderStages::Compute);
                b.storageWrite(shoreDeriv, ShaderStages::Compute);
            },
            [=, pso = s.shoreDerivePso](PassContext& ctx) {
                ctx.bindPipeline(pso);
                ctx.pushConstants(push);
                ctx.dispatchFor(size, size, 1, 8, 8, 1);
            });
        graph.addTransferPass(
            "ocean: shore mips",
            [&](PassBuilder& b) {
                b.transferDst(shoreDisp);
                b.transferDst(shoreDeriv);
            },
            [=](PassContext& ctx) {
                recordMips(ctx.cmd(), ctx.image(shoreDisp));
                recordMips(ctx.cmd(), ctx.image(shoreDeriv));
            });
    }

    // Hand the fields to the scene passes (vertex and fragment shaders, every pass).
    graph.addComputePass(
        "ocean: publish",
        [&](PassBuilder& b) {
            for (u32 c = 0; c < cascades; ++c) {
                b.sampled(disp[c], ShaderStages::All);
                b.sampled(deriv[c], ShaderStages::All);
            }
            if (coast) {
                b.sampled(shoreDisp, ShaderStages::All);
                b.sampled(shoreDeriv, ShaderStages::All);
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
    if (coast) {
        OceanShoreWaves& sw = waves.shore;
        const glm::vec2 extent = glm::vec2(s.seabedResolution) * s.seabedCell;
        sw.field = {s.shoreSurfaceTex, static_cast<BindlessIndex>(DefaultSampler::LinearClamp)};
        sw.fieldMin = s.seabedCenter - 0.5f * extent;
        sw.fieldSize = extent;
        sw.displacement = {s.shoreDisplacementTex, sampler};
        sw.derivatives = {s.shoreDerivativesTex, sampler};
        sw.windowCenter = windowCenter;
        sw.windowSize = s.desc.shoreWindow;
        // The long waves hand over to the shore's; shorter ones go on into water about half
        // their (longest) wavelength deep, where they would touch the ground.
        for (u32 c = 0; c < 4; ++c) {
            sw.fadeDepth[static_cast<int>(c)] =
                c == 0 ? s.stats.shoreDepth
                       : std::min(s.stats.shoreDepth, s.desc.patchSizes[static_cast<int>(c)] / 12.f);
        }
        sw.foamScale = st.shore.foamScale;
    }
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
