#include "iroha/render/shallow_water.hpp"
#include "iroha/core/log.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/renderer.hpp"

#include <glm/common.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numbers>

namespace iroha {

namespace {

// passes/shallow_water.slang
struct WaterSource {
    glm::vec2 center; // cells
    f32 radius;       // cells
    f32 scale;        // meters of depth per unit weight
    u32 once;
    f32 foam;
    glm::vec2 velocity;
    f32 spread;
    f32 pad[3];
};
static_assert(sizeof(WaterSource) == 48);

struct WaterStats {
    f32 volume, maxDepth, maxSpeed, wetCells, noise;
};
static_assert(sizeof(WaterStats) == 20);

struct WaterWind {
    glm::vec4 wind;
    glm::vec2 origin, axisX, axisZ;
    f32 gustSize, turbulence, time, drag, foam, foamDecay;
};
static_assert(sizeof(WaterWind) == 64);

struct WaterQuery {
    glm::vec2 center; // cells
    f32 inner, outer;
};
static_assert(sizeof(WaterQuery) == 16);

struct WaterAnswer {
    f32 surface, depth;
    glm::vec2 velocity;
    f32 wet, bed;
    glm::vec2 pad;
};
static_assert(sizeof(WaterAnswer) == 32);

constexpr u32 kNone = 0xffffffffu;

struct WaterSolid {
    glm::vec4 rows[3];
    glm::vec4 shape, velocity, cells;
};
static_assert(sizeof(WaterSolid) == 96);

struct WaterPush {
    VkDeviceAddress sources, stats;
    u32 source, target, bed, sourceCount;
    glm::uvec2 cells;
    f32 dt, cellSize, gravity, friction, dryDepth, maxSpeed;
    u32 openEdges, first, normal, thickness;
    f32 hideDepth;
    u32 coverage;
    VkDeviceAddress wind;
    u32 motion;
    u32 bodiesBefore = kNone, bodies = kNone;
    f32 bodyBlend;
};
static_assert(offsetof(WaterPush, cells) == 32 && offsetof(WaterPush, wind) == 88 && sizeof(WaterPush) == 112);

constexpr u32 kMaxSources = 256; // entries per frame: instant additions plus continuous sources
constexpr u64 kWindOffset = kMaxSources * sizeof(WaterSource); // the wind, after the sources
constexpr u32 kMaxProbes = 128;
constexpr u32 kMaxBodies = 64;
constexpr u32 kMaxQueries = kMaxProbes + kMaxBodies;
constexpr u64 kQueryOffset = kWindOffset + sizeof(WaterWind); // the queries, after the wind
constexpr u64 kBodyOffset = kQueryOffset + kMaxQueries * sizeof(WaterQuery); // the bodies, after the queries
constexpr u32 kStatsGroup = 16;  // csStats group size
constexpr f32 kCourant = 0.4f;   // cells a wave may cross per substep
constexpr VkFormat kStateFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
constexpr VkFormat kOffsetFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
constexpr VkFormat kBodyFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kNormalFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

u32 groups(u32 n, u32 size) { return (n + size - 1) / size; }

std::vector<u16> halfPixels(usize count, glm::vec4 value) {
    const u16 h[4] = {glm::packHalf1x16(value.x), glm::packHalf1x16(value.y), glm::packHalf1x16(value.z),
                      glm::packHalf1x16(value.w)};
    std::vector<u16> out(count * 4);
    for (usize i = 0; i < count; ++i) std::memcpy(out.data() + i * 4, h, sizeof(h));
    return out;
}

/// Where the vertical line through (x, z) runs through a body (see solidColumn in
/// passes/shallow_water.slang): lowest and highest height, empty if x > y.
glm::vec2 solidColumn(const WaterSolid& s, glm::vec2 p) {
    const glm::vec4 at(p.x, 0.f, p.y, 1.f);
    const glm::vec3 o(glm::dot(s.rows[0], at), glm::dot(s.rows[1], at), glm::dot(s.rows[2], at));
    const glm::vec3 d(s.rows[0].y, s.rows[1].y, s.rows[2].y);
    const glm::vec2 none(1.f, 0.f);
    const auto shape = static_cast<WaterBodyShape>(static_cast<u32>(s.shape.w));
    if (shape == WaterBodyShape::Box) {
        glm::vec2 r(-1e9f, 1e9f);
        for (int k = 0; k < 3; ++k) {
            if (std::abs(d[k]) < 1e-6f) {
                if (std::abs(o[k]) > s.shape[k]) return none;
                continue;
            }
            const f32 a = (-s.shape[k] - o[k]) / d[k], b = (s.shape[k] - o[k]) / d[k];
            r = {std::max(r.x, std::min(a, b)), std::min(r.y, std::max(a, b))};
        }
        return r;
    }
    const auto join = [](glm::vec2 a, glm::vec2 b) {
        return a.x > a.y ? b : glm::vec2(std::min(a.x, b.x), std::max(a.y, b.y));
    };
    const f32 radius = s.shape.x, half = shape == WaterBodyShape::Capsule ? s.shape.y : 0.f;
    glm::vec2 r = none;
    for (const f32 side : {-1.f, 1.f}) {
        const glm::vec3 q = o - glm::vec3(0.f, half * side, 0.f);
        const f32 b = glm::dot(q, d), dd = glm::dot(d, d);
        const f32 det = b * b - dd * (glm::dot(q, q) - radius * radius);
        if (det >= 0.f) r = join(r, glm::vec2(-b - std::sqrt(det), -b + std::sqrt(det)) / dd);
    }
    if (half <= 0.f) return r;
    glm::vec2 c(-1e9f, 1e9f);
    const f32 a = d.x * d.x + d.z * d.z, b = o.x * d.x + o.z * d.z, e = o.x * o.x + o.z * o.z - radius * radius;
    if (a < 1e-8f) {
        if (e > 0.f) return r;
    } else {
        const f32 det = b * b - a * e;
        if (det < 0.f) return r;
        c = glm::vec2(-b - std::sqrt(det), -b + std::sqrt(det)) / a;
    }
    if (std::abs(d.y) < 1e-6f) {
        if (std::abs(o.y) > half) return r;
    } else {
        const f32 lo = (-half - o.y) / d.y, hi = (half - o.y) / d.y;
        c = {std::max(c.x, std::min(lo, hi)), std::min(c.y, std::max(lo, hi))};
    }
    return c.x > c.y ? r : join(r, c);
}

} // namespace

struct ShallowWater::Impl {
    Renderer& renderer;
    Device& device;
    GpuScene& scene;
    glm::uvec2 res;
    f32 cell;
    std::string name;

    std::vector<f32> bedCpu;
    f32 bedMin = 0.f, bedMax = 0.f;
    Image state[2];
    u32 current = 0;
    Image bedImage;
    Image displacement, normal, flow, coverage, bedDisplacement, bedNormal, motion;
    Image bodyImages[2]; ///< what the bodies displace: this frame's and the last one's
    u32 bodyCurrent = 0;
    u32 bodyFrames = 0;  ///< frames until both images are empty again
    bool bedDirty = true;
    Buffer sourceBuffers[Renderer::kFramesInFlight];
    Buffer statsBuffers[Renderer::kFramesInFlight];
    bool statsPending[Renderer::kFramesInFlight]{};
    Buffer answerBuffers[Renderer::kFramesInFlight];
    std::vector<u32> asked[Renderer::kFramesInFlight]; ///< the probe behind each query of the slot

    PipelineHandle advectPso, heightPso, velocityPso, sourcesPso, surfacePso, bedPso, statsPso, queryPso, bodiesPso;

    struct Pending {
        glm::vec2 position;
        f32 radius, volume;
    };
    std::vector<Pending> pending;
    std::map<u32, ShallowWaterSource> sources;
    u32 nextSourceId = 1;
    struct Probe {
        glm::vec2 position;
        ShallowWaterSample sample;
    };
    std::map<u32, Probe> probes;
    u32 nextProbeId = 1;
    struct Body {
        WaterBody desc;
        WaterBodyState state;
        ShallowWaterSample around; ///< the water around it (domain space)
        f32 sinceWade = 0.f;
    };
    std::map<u32, Body> bodies;
    u32 nextBodyId = 1;
    static constexpr u32 kBodyQuery = 0x80000000u; ///< in `asked`: a body's, not a probe's
    std::vector<WaterSplash> splashes;
    std::vector<WaterNoise> noise;

    Textures textures;
    MeshHandle surfaceMesh, bedMesh;
    MaterialHandle surfaceMaterial, bedMaterial;

    ShallowWaterStats stats;
    f32 depthHint = 0.f; // deepest water expected (readback, or the initial state)
    f32 speedHint = 0.f;
    f64 windTime = 0.0; // the gusts' clock (s)

    Impl(Renderer& r, GpuScene& s, const ShallowWaterDesc& d)
        : renderer(r), device(r.device()), scene(s), res(d.resolution), cell(d.cellSize), name(d.name) {}

    ~Impl() {
        for (TextureHandle t : {textures.displacement, textures.normal, textures.flow, textures.coverage,
                                textures.bedDisplacement, textures.bedNormal, textures.motion}) {
            scene.destroyTexture(t);
        }
        scene.destroyMesh(surfaceMesh);
        scene.destroyMesh(bedMesh);
        scene.destroyMaterial(surfaceMaterial);
        scene.destroyMaterial(bedMaterial);
        for (Image* img : {&state[0], &state[1], &bedImage, &displacement, &normal, &flow, &coverage, &bedDisplacement,
                            &bedNormal, &motion, &bodyImages[0], &bodyImages[1]}) {
            device.destroyImage(*img);
        }
        for (Buffer& b : sourceBuffers) device.destroyBuffer(b);
        for (Buffer& b : statsBuffers) device.destroyBuffer(b);
        for (Buffer& b : answerBuffers) device.destroyBuffer(b);
        PipelineManager& pm = renderer.pipelines();
        for (PipelineHandle h : {advectPso, heightPso, velocityPso, sourcesPso, surfacePso, bedPso, statsPso, queryPso,
                                 bodiesPso}) {
            if (h.valid()) pm.destroy(h);
        }
    }

    [[nodiscard]] usize cellCount() const { return static_cast<usize>(res.x) * res.y; }
    [[nodiscard]] glm::vec2 size() const { return glm::vec2(res) * cell; }

    Expected<Image> makeImage(VkFormat format, glm::uvec2 extent, const char* suffix, const void* data, u64 bytes) {
        const std::string debug = name + " " + suffix;
        auto img = device.createImage({.format = format,
                                       .width = extent.x,
                                       .height = extent.y,
                                       .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                       .debugName = debug.c_str()});
        if (!img) return img;
        // Every image starts defined and in SHADER_READ_ONLY_OPTIMAL, so the scene can draw
        // the meshes even before the first addPasses.
        if (auto up = device.uploadImage(*img, data, bytes); !up) {
            device.destroyImage(*img);
            return Unexpected(up.error());
        }
        return img;
    }

    Expected<void> init(const ShallowWaterDesc& d) {
        PipelineManager& pm = renderer.pipelines();
        struct Entry {
            PipelineHandle* handle;
            const char* entry;
        };
        for (const Entry& e : {Entry{&advectPso, "csAdvect"}, Entry{&heightPso, "csHeight"},
                               Entry{&velocityPso, "csVelocity"}, Entry{&sourcesPso, "csSources"},
                               Entry{&surfacePso, "csSurface"}, Entry{&bedPso, "csBed"}, Entry{&statsPso, "csStats"},
                               Entry{&queryPso, "csQuery"}, Entry{&bodiesPso, "csBodies"}}) {
            auto p = pm.createCompute({.compute = {"passes/shallow_water", e.entry}, .debugName = name + " " + e.entry});
            if (!p) return Unexpected(p.error());
            *e.handle = *p;
        }
        for (u32 i = 0; i < Renderer::kFramesInFlight; ++i) {
            auto b = device.createBuffer({kBodyOffset + kMaxBodies * sizeof(WaterSolid), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          MemoryUsage::CpuToGpu, "shallow water sources"});
            if (!b) return Unexpected(b.error());
            sourceBuffers[i] = *b;
            const u64 statsBytes = static_cast<u64>(groups(res.x, kStatsGroup)) * groups(res.y, kStatsGroup) *
                                   sizeof(WaterStats);
            auto r = device.createBuffer(
                {statsBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuToCpu, "shallow water stats"});
            if (!r) return Unexpected(r.error());
            statsBuffers[i] = *r;
            auto q = device.createBuffer({kMaxQueries * sizeof(WaterAnswer), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          MemoryUsage::GpuToCpu, "shallow water answers"});
            if (!q) return Unexpected(q.error());
            answerBuffers[i] = *q;
        }

        // Bed and water.
        if (auto r = uploadBed(d.bed); !r) return r;
        if (auto r = uploadDepth(d.depth, d.level); !r) return r;

        // Surface textures.
        const usize n = cellCount();
        std::vector<glm::vec4> zeros(n, glm::vec4(0.f));
        const std::vector<u16> flat = halfPixels(n, glm::vec4(0.5f, 0.5f, 1.f, 1.f));
        const std::vector<u16> none = halfPixels(n, glm::vec4(0.f));
        auto mk = [&](Image& out, VkFormat format, const char* suffix, const void* data, u64 bytes) -> Expected<void> {
            auto img = makeImage(format, res, suffix, data, bytes);
            if (!img) return Unexpected(img.error());
            out = *img;
            return {};
        };
        const u64 offsetBytes = n * sizeof(glm::vec4), halfBytes = n * 4 * sizeof(u16);
        if (auto r = mk(displacement, kOffsetFormat, "surface", zeros.data(), offsetBytes); !r) return r;
        if (auto r = mk(normal, kNormalFormat, "normals", flat.data(), halfBytes); !r) return r;
        if (auto r = mk(flow, kNormalFormat, "flow", none.data(), halfBytes); !r) return r;
        const std::vector<u16> hidden = halfPixels(n, glm::vec4(1.f, 1.f, 1.f, 0.f));
        if (auto r = mk(coverage, kNormalFormat, "coverage", hidden.data(), halfBytes); !r) return r;
        if (auto r = mk(bedDisplacement, kOffsetFormat, "bed surface", zeros.data(), offsetBytes); !r) return r;
        if (auto r = mk(bedNormal, kNormalFormat, "bed normals", flat.data(), halfBytes); !r) return r;

        if (auto r = mk(motion, kNormalFormat, "motion", none.data(), halfBytes); !r) return r;

        for (Image& img : bodyImages) {
            if (auto r = mk(img, kBodyFormat, "bodies", none.data(), halfBytes); !r) return r;
        }

        auto imp = [&](TextureHandle& out, const Image& img) -> Expected<void> {
            auto t = scene.importTexture(img);
            if (!t) return Unexpected(t.error());
            out = *t;
            return {};
        };
        for (auto [handle, img] : {std::pair{&textures.displacement, &displacement}, std::pair{&textures.normal, &normal},
                                   std::pair{&textures.flow, &flow}, std::pair{&textures.coverage, &coverage},
                                   std::pair{&textures.bedDisplacement, &bedDisplacement},
                                   std::pair{&textures.bedNormal, &bedNormal}, std::pair{&textures.motion, &motion}}) {
            if (auto r = imp(*handle, *img); !r) return r;
        }

        // Meshes: one vertex per cell center, each sampling exactly its texel.
        const glm::vec2 half = 0.5f / glm::vec2(res);
        const glm::vec2 span = (glm::vec2(res) - 1.f) * cell;
        auto surface = scene.createGridMesh(res, span, half, 1.f - half, name + " surface");
        if (!surface) return Unexpected(surface.error());
        surfaceMesh = *surface;
        auto bed = scene.createGridMesh(res, span, half, 1.f - half, name + " bed");
        if (!bed) return Unexpected(bed.error());
        bedMesh = *bed;

        const BindlessIndex nearest = static_cast<BindlessIndex>(DefaultSampler::NearestClamp);
        const BindlessIndex linear = static_cast<BindlessIndex>(DefaultSampler::LinearClamp);
        Material water;
        water.name = name + " water";
        water.baseColorFactor = glm::vec4(1.f);
        // Alpha-tested coverage: films too thin to show are cut away along a smooth contour
        // (the coverage interpolated between cells) instead of fighting the bed for depth.
        water.baseColorTexture = {textures.coverage, linear};
        water.alphaMode = AlphaMode::Mask;
        water.alphaCutoff = 0.5f;
        water.roughnessFactor = 0.04f;
        water.transmissionFactor = 1.f;
        water.ior = 1.33f;
        water.thicknessFactor = 1.f;
        water.thicknessTexture = {textures.flow, linear};      // G: depth
        water.attenuationColor = glm::vec3(0.45f, 0.78f, 0.8f); // clear, turning green-blue with depth
        water.attenuationDistance = 1.f;
        water.normalTexture = {textures.normal, linear};
        water.displacementTexture = {textures.displacement, nearest};
        water.windRipples = 1.f;  // SceneView::wind roughens it
        water.flowTexture = {textures.motion, linear}; // the current carries ripples and foam
        water.doubleSided = true; // seen from under water too
        water.displacementBound = displacementBound();
        auto wm = scene.createMaterial(water);
        if (!wm) return Unexpected(wm.error());
        surfaceMaterial = *wm;

        Material ground;
        ground.name = name + " bed";
        ground.baseColorFactor = glm::vec4(0.42f, 0.36f, 0.27f, 1.f);
        ground.roughnessFactor = 0.9f;
        ground.normalTexture = {textures.bedNormal, linear};
        ground.displacementTexture = {textures.bedDisplacement, nearest};
        ground.displacementBound = displacementBound();
        auto gm = scene.createMaterial(ground);
        if (!gm) return Unexpected(gm.error());
        bedMaterial = *gm;
        return {};
    }

    /// Generous: the bed's extremes plus room for the water piling up.
    [[nodiscard]] f32 displacementBound() const {
        return std::max(std::abs(bedMin), std::abs(bedMax)) + depthHint * 2.f + 2.f;
    }

    void refreshBounds() {
        for (MaterialHandle h : {surfaceMaterial, bedMaterial}) {
            if (const Material* m = scene.material(h)) {
                Material copy = *m;
                copy.displacementBound = displacementBound();
                scene.updateMaterial(h, copy);
            }
        }
    }

    Expected<void> uploadBed(std::span<const f32> heights) {
        const usize n = cellCount();
        if (!heights.empty() && heights.size() != n)
            return makeError(ErrorCode::InvalidArgument, "ShallowWater '{}': bed needs {} heights, got {}", name, n,
                             heights.size());
        bedCpu.assign(n, 0.f);
        if (!heights.empty()) std::copy(heights.begin(), heights.end(), bedCpu.begin());
        const auto [lo, hi] = std::minmax_element(bedCpu.begin(), bedCpu.end());
        bedMin = *lo;
        bedMax = *hi;
        // A new image (the old one may still be read by frames in flight).
        auto img = makeImage(VK_FORMAT_R32_SFLOAT, res, "bed", bedCpu.data(), n * sizeof(f32));
        if (!img) return Unexpected(img.error());
        device.destroyImage(bedImage);
        bedImage = *img;
        bedDirty = true;
        return {};
    }

    Expected<void> uploadDepth(std::span<const f32> depth, f32 level) {
        const usize n = cellCount();
        if (!depth.empty() && depth.size() != n)
            return makeError(ErrorCode::InvalidArgument, "ShallowWater '{}': depth needs {} values, got {}", name, n,
                             depth.size());
        const glm::uvec2 ext = res + 1u;
        std::vector<glm::vec4> texels(static_cast<usize>(ext.x) * ext.y, glm::vec4(0.f));
        f64 volume = 0.0;
        f32 deepest = 0.f;
        for (u32 j = 0; j < res.y; ++j) {
            for (u32 i = 0; i < res.x; ++i) {
                const usize c = static_cast<usize>(j) * res.x + i;
                const f32 h = std::max(depth.empty() ? level - bedCpu[c] : depth[c], 0.f);
                texels[static_cast<usize>(j) * ext.x + i].x = h;
                volume += h;
                deepest = std::max(deepest, h);
            }
        }
        Image fresh[2];
        for (u32 k = 0; k < 2; ++k) {
            auto img = makeImage(kStateFormat, ext, k == 0 ? "state 0" : "state 1", texels.data(),
                                 texels.size() * sizeof(glm::vec4));
            if (!img) {
                if (k == 1) device.destroyImage(fresh[0]);
                return Unexpected(img.error());
            }
            fresh[k] = *img;
        }
        for (u32 k = 0; k < 2; ++k) {
            device.destroyImage(state[k]);
            state[k] = fresh[k];
        }
        current = 0;
        depthHint = deepest;
        speedHint = 0.f;
        stats = {};
        stats.volume = volume * cell * cell;
        noise.clear();
        for (bool& p : statsPending) p = false; // readbacks of the old water are stale
        return {};
    }

    void readStats(u32 slot) {
        if (!statsPending[slot]) return;
        statsPending[slot] = false;
        Buffer& b = statsBuffers[slot];
        vmaInvalidateAllocation(device.allocator(), b.allocation, 0, VK_WHOLE_SIZE);
        const usize count = static_cast<usize>(groups(res.x, kStatsGroup)) * groups(res.y, kStatsGroup);
        const auto* groupStats = static_cast<const WaterStats*>(b.mapped);
        f64 volume = 0.0, wet = 0.0;
        f32 deepest = 0.f, fastest = 0.f;
        noise.clear();
        for (usize i = 0; i < count; ++i) {
            const WaterStats& g = groupStats[i];
            if (g.noise > 0.f && g.wetCells > 0.f) {
                const u32 across = groups(res.x, kStatsGroup);
                const glm::uvec2 first(static_cast<u32>(i) % across * kStatsGroup, static_cast<u32>(i) / across * kStatsGroup);
                const glm::uvec2 middle = (first + glm::min(first + kStatsGroup, res)) / 2u;
                const glm::vec2 at = glm::vec2(middle) * cell - 0.5f * size();
                noise.push_back({.position = {at.x, bedCpu[static_cast<usize>(middle.y) * res.x + middle.x] + g.volume / g.wetCells, at.y},
                                 .amount = g.noise * cell * cell});
            }
            volume += groupStats[i].volume;
            deepest = std::max(deepest, groupStats[i].maxDepth);
            fastest = std::max(fastest, groupStats[i].maxSpeed);
            wet += groupStats[i].wetCells;
        }
        stats.valid = true;
        stats.volume = volume * cell * cell;
        stats.maxDepth = deepest;
        stats.maxSpeed = fastest;
        stats.wetCells = static_cast<u32>(wet);
        depthHint = deepest;
        speedHint = fastest;
    }

    void readAnswers(u32 slot) {
        if (asked[slot].empty()) return;
        Buffer& b = answerBuffers[slot];
        vmaInvalidateAllocation(device.allocator(), b.allocation, 0, VK_WHOLE_SIZE);
        const auto* answers = static_cast<const WaterAnswer*>(b.mapped);
        for (usize i = 0; i < asked[slot].size(); ++i) {
            const WaterAnswer& a = answers[i];
            ShallowWaterSample* sample = nullptr;
            if (const u32 id = asked[slot][i]; id & kBodyQuery) {
                if (const auto it = bodies.find(id & ~kBodyQuery); it != bodies.end()) sample = &it->second.around;
            } else if (const auto it = probes.find(id); it != probes.end()) {
                sample = &it->second.sample;
            }
            if (!sample) continue;
            *sample = {.valid = true, .wet = a.wet > 0.f, .surface = a.surface, .depth = a.depth, .bed = a.bed,
                                 .velocity = a.velocity};
        }
        asked[slot].clear();
    }

    /// Domain meters to cells.
    [[nodiscard]] glm::vec2 toCells(glm::vec2 position) const { return (position + 0.5f * size()) / cell; }

    /// The body in domain space, and the box around it (domain meters).
    [[nodiscard]] WaterSolid solid(const WaterBody& b, const glm::mat4& toDomain, glm::vec3& lo, glm::vec3& hi) const {
        const glm::mat4 m = toDomain * b.transform;
        const glm::mat4 inv = glm::inverse(m);
        WaterSolid s{};
        for (int k = 0; k < 3; ++k) s.rows[k] = {inv[0][k], inv[1][k], inv[2][k], inv[3][k]};
        const glm::vec3 he = glm::max(glm::abs(b.halfExtents), glm::vec3(1e-4f));
        s.shape = glm::vec4(he, static_cast<f32>(b.shape));
        s.velocity = glm::vec4(glm::mat3(toDomain) * b.velocity, 0.f);
        glm::vec3 reach(0.f);
        for (int k = 0; k < 3; ++k) {
            const glm::vec3 axis = glm::abs(glm::vec3(m[k]));
            // A ball reaches its radius along every axis.
            const glm::vec3 row(m[0][k], m[1][k], m[2][k]);
            if (b.shape == WaterBodyShape::Box) reach += axis * he[k];
            else reach[k] += glm::length(row) * he.x;
        }
        if (b.shape == WaterBodyShape::Capsule) reach += glm::abs(glm::vec3(m[1])) * he.y;
        lo = glm::vec3(m[3]) - reach;
        hi = glm::vec3(m[3]) + reach;
        return s;
    }

    /// How a body lies in the water around it, and what it throws up. `s`, `lo`, `hi`: solid().
    void updateBody(u32 id, Body& b, const WaterSolid& s, const glm::vec3& lo, const glm::vec3& hi,
                    const glm::mat4& transform, f32 gravity, f32 dt) {
        const WaterBodyState before = b.state;
        b.state = {};
        if (!b.around.valid) return;
        WaterBodyState& now = b.state;
        now.valid = true;
        now.wet = b.around.wet;
        const glm::vec3 center = 0.5f * (lo + hi);
        now.surface = (transform * glm::vec4(center.x, b.around.surface, center.z, 1.f)).y;
        now.flow = glm::mat3(transform) * glm::vec3(b.around.velocity.x, 0.f, b.around.velocity.y);

        // Its volume under the surface, in columns.
        constexpr int kColumns = 12;
        f64 under = 0.0, all = 0.0;
        glm::dvec3 moment(0.0);
        for (int j = 0; j < kColumns; ++j) {
            for (int i = 0; i < kColumns; ++i) {
                const glm::vec2 p = glm::mix(glm::vec2(lo.x, lo.z), glm::vec2(hi.x, hi.z), (glm::vec2(i, j) + 0.5f) / static_cast<f32>(kColumns));
                const glm::vec2 c = solidColumn(s, p);
                if (c.x >= c.y) continue;
                all += c.y - c.x;
                const f32 top = std::min(c.y, b.around.surface);
                if (!b.around.wet || top <= c.x) continue;
                under += top - c.x;
                moment += glm::dvec3(p.x, 0.5f * (top + c.x), p.y) * static_cast<f64>(top - c.x);
            }
        }
        const glm::vec3 he = glm::vec3(s.shape);
        constexpr f32 kPi = std::numbers::pi_v<f32>;
        f32 volume = 4.f / 3.f * kPi * he.x * he.x * he.x;
        if (b.desc.shape == WaterBodyShape::Box) volume = 8.f * he.x * he.y * he.z;
        if (b.desc.shape == WaterBodyShape::Capsule) volume += 2.f * kPi * he.x * he.x * he.y;
        volume *= std::abs(glm::determinant(glm::mat3(b.desc.transform)));
        now.submergedFraction = all > 0.0 ? static_cast<f32>(under / all) : 0.f;
        now.submergedVolume = volume * now.submergedFraction;
        now.inWater = under > 0.0;
        const glm::vec3 relative = b.desc.velocity - now.flow;
        if (now.inWater) {
            now.centerOfBuoyancy = glm::vec3(transform * glm::vec4(glm::vec3(moment / under), 1.f));
            const f32 area = std::pow(volume, 2.f / 3.f) * now.submergedFraction;
            now.force = 1000.f * (glm::vec3(0.f, gravity * now.submergedVolume, 0.f) -
                                  0.5f * std::max(b.desc.drag, 0.f) * area * glm::length(relative) * relative);
        }

        // -- What it throws up.
        if (dt <= 0.f || !before.valid) return;
        const f32 scale = glm::length(glm::vec3(transform[0]));
        const f32 radius = 0.25f * scale * (hi.x - lo.x + hi.z - lo.z);
        const glm::vec3 at(b.desc.transform[3].x, now.surface, b.desc.transform[3].z);
        const f32 falling = -relative.y;
        const f32 level = glm::length(glm::vec2(relative.x, relative.z));
        if (now.inWater && !before.inWater && falling > 0.3f) {
            b.sinceWade = 0.f;
            splashes.push_back({.kind = WaterSplash::Kind::Entry,
                                .position = at,
                                .velocity = relative,
                                .radius = 0.8f * radius,
                                .volume = 0.25f * std::min(volume, 6.f * radius * radius * radius) * glm::smoothstep(0.2f, 5.f, falling),
                                .duration = std::clamp(0.7f * radius / falling, 0.02f, 0.25f),
                                .body = id});
        } else if (!now.inWater && before.inWater && b.desc.velocity.y > 0.05f) {
            splashes.push_back({.kind = WaterSplash::Kind::Exit,
                                .position = {at.x, (transform * glm::vec4(center.x, lo.y, center.z, 1.f)).y, at.z},
                                .velocity = b.desc.velocity,
                                .radius = 0.6f * radius,
                                .volume = 2.5e-4f * 4.f * radius * radius * kPi, // a film a quarter of a millimeter thin
                                .duration = 0.6f,
                                .body = id});
        } else if (now.inWater && hi.y > b.around.surface && level > 0.45f) {
            // It stands out of the water and cuts through it.
            constexpr f32 kEvery = 1.f / 15.f;
            b.sinceWade += dt;
            if (b.sinceWade >= kEvery) {
                const f32 draft = std::min(scale * (b.around.surface - lo.y), 2.f * radius);
                splashes.push_back({.kind = WaterSplash::Kind::Wade,
                                    .position = at,
                                    .velocity = relative,
                                    .radius = radius,
                                    .volume = 0.03f * 2.f * radius * draft * level * b.sinceWade * glm::smoothstep(0.4f, 2.2f, level),
                                    .duration = b.sinceWade,
                                    .body = id});
                b.sinceWade = 0.f;
            }
        }
    }

    /// One source entry: a cosine bump over a disk, scaled so its cells add `volume` m³.
    /// Returns false (and adds nothing) if the disk misses the domain.
    bool makeEntry(glm::vec2 position, f32 radius, f32 volume, bool once, WaterSource& out) const {
        const glm::vec2 center = (position + 0.5f * size()) / cell;
        const f32 r = std::max(radius / cell, 0.75f);
        const glm::ivec2 lo = glm::max(glm::ivec2(glm::floor(center - r)), glm::ivec2(0));
        const glm::ivec2 hi = glm::min(glm::ivec2(glm::ceil(center + r)), glm::ivec2(res) - 1);
        f64 sum = 0.0;
        for (i32 j = lo.y; j <= hi.y; ++j) {
            for (i32 i = lo.x; i <= hi.x; ++i) {
                const f32 d = glm::length(glm::vec2(i, j) + 0.5f - center);
                if (d < r) sum += 0.5 + 0.5 * std::cos(std::numbers::pi * d / r);
            }
        }
        if (sum <= 0.0) return false;
        out = {};
        out.center = center;
        out.radius = r;
        out.scale = static_cast<f32>(volume / (sum * cell * cell));
        out.once = once ? 1u : 0u;
        return true;
    }
};

ShallowWater::ShallowWater(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ShallowWater::~ShallowWater() = default;

Expected<std::unique_ptr<ShallowWater>> ShallowWater::create(Renderer& renderer, GpuScene& scene,
                                                             const ShallowWaterDesc& desc) {
    if (desc.resolution.x < 2 || desc.resolution.y < 2 || desc.resolution.x > 4096 || desc.resolution.y > 4096)
        return makeError(ErrorCode::InvalidArgument, "ShallowWater '{}': resolution must be 2 to 4096 cells", desc.name);
    if (!(desc.cellSize > 0.f))
        return makeError(ErrorCode::InvalidArgument, "ShallowWater '{}': cellSize must be positive", desc.name);
    auto impl = std::make_unique<Impl>(renderer, scene, desc);
    if (auto r = impl->init(desc); !r) return Unexpected(r.error());
    return std::unique_ptr<ShallowWater>(new ShallowWater(std::move(impl)));
}

void ShallowWater::addWater(glm::vec2 position, f32 radius, f32 volume) {
    if (volume != 0.f && radius >= 0.f) impl_->pending.push_back({position, radius, volume});
}

u32 ShallowWater::addSource(const ShallowWaterSource& source) {
    const u32 id = impl_->nextSourceId++;
    impl_->sources[id] = source;
    return id;
}

void ShallowWater::updateSource(u32 id, const ShallowWaterSource& source) {
    if (auto it = impl_->sources.find(id); it != impl_->sources.end()) it->second = source;
}

void ShallowWater::removeSource(u32 id) { impl_->sources.erase(id); }

Expected<void> ShallowWater::setBed(std::span<const f32> heights) {
    auto r = impl_->uploadBed(heights);
    if (r) impl_->refreshBounds();
    return r;
}

Expected<void> ShallowWater::setDepth(std::span<const f32> depth, f32 level) {
    auto r = impl_->uploadDepth(depth, level);
    if (r) impl_->refreshBounds();
    return r;
}

u32 ShallowWater::addProbe(glm::vec2 position) {
    const u32 id = impl_->nextProbeId++;
    impl_->probes[id] = {position, {}};
    return id;
}

void ShallowWater::moveProbe(u32 id, glm::vec2 position) {
    if (auto it = impl_->probes.find(id); it != impl_->probes.end()) it->second.position = position;
}

void ShallowWater::removeProbe(u32 id) { impl_->probes.erase(id); }

ShallowWaterSample ShallowWater::probe(u32 id) const {
    const auto it = impl_->probes.find(id);
    return it != impl_->probes.end() ? it->second.sample : ShallowWaterSample{};
}

u32 ShallowWater::addBody(const WaterBody& body) {
    if (impl_->bodies.size() == kMaxBodies)
        log::warn("ShallowWater '{}': more than {} bodies; the rest do not touch the water", impl_->name, kMaxBodies);
    const u32 id = impl_->nextBodyId++;
    impl_->bodies[id].desc = body;
    return id;
}

void ShallowWater::updateBody(u32 id, const WaterBody& body) {
    if (auto it = impl_->bodies.find(id); it != impl_->bodies.end()) it->second.desc = body;
}

void ShallowWater::removeBody(u32 id) { impl_->bodies.erase(id); }

WaterBodyState ShallowWater::body(u32 id) const {
    const auto it = impl_->bodies.find(id);
    return it != impl_->bodies.end() ? it->second.state : WaterBodyState{};
}

std::span<const WaterSplash> ShallowWater::splashes() const { return impl_->splashes; }

glm::uvec2 ShallowWater::resolution() const { return impl_->res; }
f32 ShallowWater::cellSize() const { return impl_->cell; }
glm::vec2 ShallowWater::size() const { return impl_->size(); }
std::span<const f32> ShallowWater::bed() const { return impl_->bedCpu; }
std::span<const WaterNoise> ShallowWater::noise() const { return impl_->noise; }

const ShallowWaterStats& ShallowWater::stats() const { return impl_->stats; }
MeshHandle ShallowWater::surfaceMesh() const { return impl_->surfaceMesh; }
MaterialHandle ShallowWater::surfaceMaterial() const { return impl_->surfaceMaterial; }
MeshHandle ShallowWater::bedMesh() const { return impl_->bedMesh; }
MaterialHandle ShallowWater::bedMaterial() const { return impl_->bedMaterial; }
const ShallowWater::Textures& ShallowWater::textures() const { return impl_->textures; }

void ShallowWater::addPasses(FrameContext& frame, f32 deltaTime, const Wind& wind, const glm::mat4& transform) {
    Impl& s = *impl_;
    const ShallowWaterSettings& st = settings;
    RenderGraph& graph = frame.graph;
    const u32 slot = frame.frameSlot;
    s.readStats(slot);
    s.readAnswers(slot);

    // -- Substeps: as long as stability allows, as many as the frame needs.
    const f32 elapsed = st.paused ? 0.f : std::clamp(deltaTime, 0.f, 0.1f) * std::max(st.timeScale, 0.f);
    const f32 gravity = std::max(st.gravity, 0.f);
    f32 pendingDepth = 0.f; // the deepest bump the pending additions raise
    u32 steps = 0;
    f32 dt = 0.f;
    if (elapsed > 0.f) {
        for (const Impl::Pending& p : s.pending) {
            const f32 r = std::max(p.radius / s.cell, 0.75f) * s.cell;
            pendingDepth = std::max(pendingDepth, 2.f * std::abs(p.volume) / (std::numbers::pi_v<f32> * r * r));
        }
        const f32 waveSpeed = std::sqrt(gravity * (s.depthHint + pendingDepth) * 1.2f) + s.speedHint;
        const f32 stable = waveSpeed > 0.f ? kCourant * s.cell / waveSpeed : st.maxTimeStep;
        const f32 dtMax = std::max(std::min(std::max(st.maxTimeStep, 1e-5f), stable), 1e-5f);
        steps = static_cast<u32>(std::ceil(elapsed / dtMax));
        const u32 cap = std::max(st.maxSubsteps, 1u);
        if (steps > cap) {
            steps = cap;
            dt = dtMax;
        } else {
            dt = elapsed / static_cast<f32>(steps);
        }
    }
    s.stats.substeps = steps;
    s.stats.timeStep = dt;
    s.stats.simulatedTime += static_cast<f64>(dt) * steps;

    // -- Source entries: instant additions (first substep) and continuous sources.
    u32 entryCount = 0;
    bool continuous = false;
    if (steps > 0) {
        auto* entries = static_cast<WaterSource*>(s.sourceBuffers[slot].mapped);
        auto push = [&](glm::vec2 position, f32 radius, f32 volume, bool once, glm::vec2 velocity = {}, f32 foam = 0.f,
                        f32 spread = 0.f) {
            if (entryCount == kMaxSources) {
                log::warn("ShallowWater '{}': more than {} sources and additions in one frame; the rest skipped",
                          s.name, kMaxSources);
                return;
            }
            WaterSource e;
            if (!s.makeEntry(position, radius, volume, once, e)) return;
            e.velocity = velocity;
            e.foam = std::clamp(foam, 0.f, 1.f);
            e.spread = spread;
            entries[entryCount++] = e;
            s.stats.addedVolume += once ? volume : static_cast<f64>(volume) * steps;
            continuous |= !once;
        };
        for (const Impl::Pending& p : s.pending) push(p.position, p.radius, p.volume, true);
        s.pending.clear();
        for (const auto& [id, src] : s.sources) {
            if (src.rate != 0.f) push(src.position, src.radius, src.rate * dt, false, src.velocity, src.foam, src.spread);
        }
        s.windTime += static_cast<f64>(dt) * steps;
        const glm::vec2 to = wind.vector();
        const glm::vec2 axisX(transform[0].x, transform[0].z), axisZ(transform[2].x, transform[2].z);
        // A domain stood on edge has no level surface for the wind to pull on.
        const bool level = glm::length(axisX) > 1e-4f && glm::length(axisZ) > 1e-4f;
        WaterWind w{};
        w.wind = glm::vec4(to, std::max(wind.speed, 0.f), std::clamp(wind.gustStrength, 0.f, 1.f));
        w.origin = glm::vec2(transform[3].x, transform[3].z);
        w.axisX = axisX;
        w.axisZ = axisZ;
        w.gustSize = std::max(wind.gustSize, 0.1f);
        w.turbulence = std::clamp(wind.turbulence, 0.f, 1.f);
        w.time = static_cast<f32>(s.windTime);
        w.drag = level && wind.speed > 0.f ? std::max(st.windDrag, 0.f) : 0.f;
        w.foam = std::max(st.foam, 0.f);
        w.foamDecay = std::max(st.foamDecay, 0.f);
        std::memcpy(static_cast<u8*>(s.sourceBuffers[slot].mapped) + kWindOffset, &w, sizeof(w));
    }

    // -- What the CPU wants to know of the water.
    u32 queryCount = 0;
    auto* queries = reinterpret_cast<WaterQuery*>(static_cast<u8*>(s.sourceBuffers[slot].mapped) + kQueryOffset);
    for (auto& [id, p] : s.probes) {
        const glm::vec2 at = s.toCells(p.position);
        if (glm::any(glm::lessThan(at, glm::vec2(0.f))) || glm::any(glm::greaterThanEqual(at, glm::vec2(s.res)))) {
            p.sample = {};
            continue;
        }
        if (queryCount == kMaxProbes) break;
        queries[queryCount++] = {at, 0.f, 0.75f};
        s.asked[slot].push_back(id);
    }

    // -- The bodies: how they lie in the water, and the question for next time.
    s.splashes.clear();
    u32 solidCount = 0;
    const glm::mat4 toDomain = s.bodies.empty() ? glm::mat4(1.f) : glm::inverse(transform);
    auto* solids = reinterpret_cast<WaterSolid*>(static_cast<u8*>(s.sourceBuffers[slot].mapped) + kBodyOffset);
    u32 asked = 0;
    for (auto& [id, body] : s.bodies) {
        if (asked == kMaxBodies) break;
        glm::vec3 lo, hi;
        WaterSolid solid = s.solid(body.desc, toDomain, lo, hi);
        const glm::vec2 at = s.toCells(0.5f * glm::vec2(lo.x + hi.x, lo.z + hi.z));
        if (glm::any(glm::lessThan(at, glm::vec2(0.f))) || glm::any(glm::greaterThanEqual(at, glm::vec2(s.res)))) {
            body.around = {};
            body.state = {};
            continue;
        }
        s.updateBody(id, body, solid, lo, hi, transform, gravity, dt * static_cast<f32>(steps));
        const f32 inner = 0.5f * std::max(hi.x - lo.x, hi.z - lo.z) / s.cell + 1.f;
        queries[queryCount++] = {at, inner, inner + std::max(3.f, 0.5f * inner)};
        s.asked[slot].push_back(id | Impl::kBodyQuery);
        ++asked;
        if (!body.state.inWater) continue;
        solid.velocity.w = body.around.surface;
        const glm::vec2 a = glm::floor(s.toCells({lo.x, lo.z})), b = glm::floor(s.toCells({hi.x, hi.z}));
        solid.cells = {a, b};
        solids[solidCount++] = solid;
    }
    vmaFlushAllocation(s.device.allocator(), s.sourceBuffers[slot].allocation, 0, VK_WHOLE_SIZE);

    WaterPush base{};
    base.sources = s.sourceBuffers[slot].address;
    base.stats = s.statsBuffers[slot].address;
    base.wind = s.sourceBuffers[slot].address + kWindOffset;
    base.sourceCount = entryCount;
    base.cells = s.res;
    base.dt = dt;
    base.cellSize = s.cell;
    base.gravity = gravity;
    base.friction = std::max(st.friction, 0.f);
    base.dryDepth = std::max(st.dryDepth, 1e-6f);
    base.maxSpeed = dt > 0.f ? 0.5f * s.cell / dt : 0.f;
    for (u32 k = 0; k < 4; ++k) {
        if (st.edges[k].value_or(st.boundary) == ShallowWaterBoundary::Open) base.openEdges |= 1u << k;
    }
    base.hideDepth = std::max(0.05f, 0.5f * s.cell);

    constexpr VkImageLayout kRead = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    GraphImage state[2] = {graph.importImage("shallow water state 0", s.state[0], kRead),
                           graph.importImage("shallow water state 1", s.state[1], kRead)};
    const GraphImage bed = graph.importImage("shallow water bed", s.bedImage, kRead);
    const GraphBuffer sourceBuffer = graph.importBuffer("shallow water sources", s.sourceBuffers[slot]);
    const glm::uvec2 faces = s.res + 1u;

    // -- What the bodies displace. Gone, they leave empty images behind: two more frames.
    if (solidCount > 0) s.bodyFrames = 3;
    const bool bodies = s.bodyFrames > 0 && steps > 0;
    const bool showBodies = s.bodyFrames > 0;
    GraphImage bodiesBefore, bodiesNow;
    if (showBodies) {
        if (bodies) {
            --s.bodyFrames;
            s.bodyCurrent = 1 - s.bodyCurrent;
        }
        bodiesNow = graph.importImage("shallow water bodies", s.bodyImages[s.bodyCurrent], kRead);
        bodiesBefore = graph.importImage("shallow water bodies before", s.bodyImages[1 - s.bodyCurrent], kRead);
    }
    if (bodies) {
        graph.addComputePass(
            "shallow water: bodies",
            [&](PassBuilder& b) {
                b.sampled(bed, ShaderStages::Compute);
                b.buffer(sourceBuffer, BufferAccess::StorageRead, ShaderStages::Compute);
                b.storageWrite(bodiesNow, ShaderStages::Compute);
            },
            [=, pso = s.bodiesPso, res = s.res, in = s.sourceBuffers[slot].address + kBodyOffset](PassContext& ctx) {
                WaterPush p = base;
                p.sources = in;
                p.motion = solidCount;
                p.bed = ctx.sampledIndex(bed);
                p.target = ctx.storageIndex(bodiesNow);
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(res.x, res.y);
            });
    }
    // The kernels that see the bodies: declare their images, and pass them on.
    auto readBodies = [=](PassBuilder& b) {
        if (!showBodies) return;
        b.sampled(bodiesBefore, ShaderStages::Compute);
        b.sampled(bodiesNow, ShaderStages::Compute);
    };
    auto setBodies = [=](PassContext& ctx, WaterPush& p, f32 blend) {
        if (!showBodies) return;
        p.bodiesBefore = ctx.sampledIndex(bodiesBefore);
        p.bodies = ctx.sampledIndex(bodiesNow);
        p.bodyBlend = blend;
    };

    // `pass` runs one kernel from image `in` (sampled) to `out` (storage).
    auto pass = [&](const char* label, PipelineHandle pso, GraphImage in, GraphImage out, f32 blend) {
        graph.addComputePass(
            label,
            [&](PassBuilder& b) {
                b.sampled(in, ShaderStages::Compute);
                b.sampled(bed, ShaderStages::Compute);
                b.buffer(sourceBuffer, BufferAccess::StorageRead, ShaderStages::Compute); // the wind
                b.storageWrite(out, ShaderStages::Compute);
                readBodies(b);
            },
            [=](PassContext& ctx) {
                WaterPush p = base;
                p.source = ctx.sampledIndex(in);
                p.bed = ctx.sampledIndex(bed);
                p.target = ctx.storageIndex(out);
                p.first = steps;
                setBodies(ctx, p, blend);
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(faces.x, faces.y);
            });
    };
    for (u32 step = 0; step < steps; ++step) {
        const GraphImage a = state[s.current], b = state[1 - s.current];
        if (entryCount > 0 && (step == 0 || continuous)) {
            const u32 first = step == 0 ? 1u : 0u;
            graph.addComputePass(
                "shallow water: sources",
                [&](PassBuilder& pb) {
                    pb.storageReadWrite(a, ShaderStages::Compute);
                    pb.buffer(sourceBuffer, BufferAccess::StorageRead, ShaderStages::Compute);
                },
                [=, pso = s.sourcesPso, res = s.res](PassContext& ctx) {
                    WaterPush p = base;
                    p.target = ctx.storageIndex(a);
                    p.first = first;
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(p);
                    ctx.dispatchFor(res.x, res.y);
                });
        }
        const f32 blend = static_cast<f32>(step + 1) / static_cast<f32>(steps);
        pass("shallow water: advect", s.advectPso, a, b, blend);
        pass("shallow water: height", s.heightPso, b, a, blend);
        pass("shallow water: velocity", s.velocityPso, a, b, blend);
        s.current = 1 - s.current;
    }

    // -- The meshes' textures.
    const GraphImage cur = state[s.current];
    const GraphImage disp = graph.importImage("shallow water surface", s.displacement, kRead);
    const GraphImage norm = graph.importImage("shallow water normals", s.normal, kRead);
    const GraphImage flow = graph.importImage("shallow water flow", s.flow, kRead);
    const GraphImage cover = graph.importImage("shallow water coverage", s.coverage, kRead);
    const GraphImage motion = graph.importImage("shallow water motion", s.motion, kRead);
    const GraphImage bedDisp = graph.importImage("shallow water bed surface", s.bedDisplacement, kRead);
    const GraphImage bedNorm = graph.importImage("shallow water bed normals", s.bedNormal, kRead);
    graph.addComputePass(
        "shallow water: surface",
        [&](PassBuilder& b) {
            b.sampled(cur, ShaderStages::Compute);
            b.sampled(bed, ShaderStages::Compute);
            b.storageWrite(disp, ShaderStages::Compute);
            b.storageWrite(norm, ShaderStages::Compute);
            b.storageWrite(flow, ShaderStages::Compute);
            b.storageWrite(cover, ShaderStages::Compute);
            b.storageWrite(motion, ShaderStages::Compute);
            readBodies(b);
        },
        [=, pso = s.surfacePso, res = s.res](PassContext& ctx) {
            WaterPush p = base;
            p.source = ctx.sampledIndex(cur);
            p.bed = ctx.sampledIndex(bed);
            p.target = ctx.storageIndex(disp);
            p.normal = ctx.storageIndex(norm);
            p.thickness = ctx.storageIndex(flow);
            p.coverage = ctx.storageIndex(cover);
            p.motion = ctx.storageIndex(motion);
            setBodies(ctx, p, 1.f);
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatchFor(res.x, res.y);
        });
    if (s.bedDirty) {
        s.bedDirty = false;
        graph.addComputePass(
            "shallow water: bed",
            [&](PassBuilder& b) {
                b.sampled(bed, ShaderStages::Compute);
                b.storageWrite(bedDisp, ShaderStages::Compute);
                b.storageWrite(bedNorm, ShaderStages::Compute);
            },
            [=, pso = s.bedPso, res = s.res](PassContext& ctx) {
                WaterPush p = base;
                p.bed = ctx.sampledIndex(bed);
                p.target = ctx.storageIndex(bedDisp);
                p.normal = ctx.storageIndex(bedNorm);
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(res.x, res.y);
            });
    }

    // -- Statistics, written straight into host memory and read when this slot returns.
    const GraphBuffer statsBuffer = graph.importBuffer("shallow water stats", s.statsBuffers[slot]);
    graph.addComputePass(
        "shallow water: stats",
        [&](PassBuilder& b) {
            b.sampled(cur, ShaderStages::Compute);
            b.buffer(statsBuffer, BufferAccess::StorageWrite, ShaderStages::Compute);
        },
        [=, pso = s.statsPso, res = s.res](PassContext& ctx) {
            WaterPush p = base;
            p.source = ctx.sampledIndex(cur);
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatch(groups(res.x, kStatsGroup), groups(res.y, kStatsGroup));
            VkMemoryBarrier2 toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            toHost.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            toHost.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &toHost;
            vkCmdPipelineBarrier2(ctx.cmd(), &dep);
        });
    s.statsPending[slot] = true;

    if (queryCount > 0) {
        const GraphBuffer answers = graph.importBuffer("shallow water answers", s.answerBuffers[slot]);
        graph.addComputePass(
            "shallow water: queries",
            [&](PassBuilder& b) {
                b.sampled(cur, ShaderStages::Compute);
                b.sampled(bed, ShaderStages::Compute);
                b.buffer(sourceBuffer, BufferAccess::StorageRead, ShaderStages::Compute);
                b.buffer(answers, BufferAccess::StorageWrite, ShaderStages::Compute);
                readBodies(b);
            },
            [=, pso = s.queryPso, in = s.sourceBuffers[slot].address + kQueryOffset,
             out = s.answerBuffers[slot].address](PassContext& ctx) {
                WaterPush p = base;
                p.source = ctx.sampledIndex(cur);
                p.bed = ctx.sampledIndex(bed);
                p.sources = in;
                p.stats = out;
                setBodies(ctx, p, 1.f);
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatch(queryCount, 1);
                VkMemoryBarrier2 toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                toHost.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                toHost.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &toHost;
                vkCmdPipelineBarrier2(ctx.cmd(), &dep);
            });
    }

    // -- Hand the textures to the scene passes: their writes visible to every shader stage,
    // in SHADER_READ_ONLY_OPTIMAL (the scene samples them through the materials).
    graph.addComputePass(
        "shallow water: publish",
        [&](PassBuilder& b) {
            for (GraphImage img : {disp, norm, flow, cover, motion, bedDisp, bedNorm}) b.sampled(img, ShaderStages::All);
        },
        [](PassContext&) {});
}

} // namespace iroha
