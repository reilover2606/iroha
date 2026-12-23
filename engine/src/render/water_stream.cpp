#include "iroha/render/water_stream.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/renderer.hpp"
#include "iroha/render/shallow_water.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <deque>
#include <numbers>

namespace iroha {

namespace {

// passes/water_stream.slang
struct StreamRing {
    f32 left, distance, radius, halfWidth, age, speed;
    glm::vec2 pad;
};
static_assert(sizeof(StreamRing) == 32);

struct StreamPush {
    VkDeviceAddress rings;
    u32 ringCount, sheet;
    glm::uvec2 size;
    f32 turbulence, aeration;
    u32 normal, look, coverage, pad;
};
static_assert(sizeof(StreamPush) == 48);

constexpr VkFormat kTextureFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr f32 kLongestFlight = 8.f; ///< s in the air at most

/// Slow noise of time, -1 to 1: sines without a common period.
f32 wobble(f64 t, f32 seed) {
    const f64 s = seed;
    return static_cast<f32>(0.5 * std::sin(t * 6.1 + s) + 0.3 * std::sin(t * 13.7 + 2.3 * s) + 0.2 * std::sin(t * 29.3 + 4.1 * s));
}

} // namespace

struct WaterStream::Impl {
    Renderer& renderer;
    Device& device;
    GpuScene& scene;
    WaterStreamDesc desc;
    glm::uvec2 size{48, 256}; ///< of the textures

    Image images[3]; ///< normals, look, coverage
    TextureHandle textures[3];
    Buffer rings[Renderer::kFramesInFlight];
    PipelineHandle pso;
    MeshHandle mesh;
    MaterialHandle material;
    InstanceHandle instance;

    /// What left the nozzle, frame by frame, newest last.
    struct Emission {
        f64 time;
        f64 path; ///< meters of water sent out so far
        glm::vec3 position, velocity, across;
        f32 radius, halfWidth;
        bool running;
    };
    std::deque<Emission> history;
    f64 time = 0.0, path = 0.0;

    ShallowWater* water = nullptr;
    glm::mat4 waterTransform{1.f};
    u32 source = 0, probe = 0;

    WaterStreamLanding landing;
    std::vector<glm::mat4> pose;

    Impl(Renderer& r, GpuScene& s, const WaterStreamDesc& d) : renderer(r), device(r.device()), scene(s), desc(d) {}

    ~Impl() {
        leaveWater();
        scene.destroyMesh(mesh); // and its instance
        scene.destroyMaterial(material);
        for (TextureHandle t : textures) scene.destroyTexture(t);
        for (Image& i : images) device.destroyImage(i);
        for (Buffer& b : rings) device.destroyBuffer(b);
        if (pso.valid()) renderer.pipelines().destroy(pso);
    }

    void leaveWater() {
        if (water) {
            water->removeSource(source);
            water->removeProbe(probe);
        }
        water = nullptr;
        source = probe = 0;
    }

    Expected<void> init() {
        auto p = renderer.pipelines().createCompute({.compute = {"passes/water_stream", "csStream"}, .debugName = desc.name});
        if (!p) return Unexpected(p.error());
        pso = *p;
        for (Buffer& b : rings) {
            auto r = device.createBuffer({desc.rings * sizeof(StreamRing), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          MemoryUsage::CpuToGpu, "water stream rings"});
            if (!r) return Unexpected(r.error());
            b = *r;
        }
        const char* suffixes[3] = {" normals", " look", " coverage"};
        const glm::vec4 fills[3] = {{0.5f, 0.5f, 1.f, 1.f}, {1.f, 0.f, 0.f, 1.f}, {1.f, 1.f, 1.f, 0.f}};
        if (desc.sheet) size = {160, 256};
        for (u32 i = 0; i < 3; ++i) {
            const std::string debug = desc.name + suffixes[i];
            auto img = device.createImage({.format = kTextureFormat,
                                           .width = size.x,
                                           .height = size.y,
                                           .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                           .debugName = debug.c_str()});
            if (!img) return Unexpected(img.error());
            images[i] = *img;
            const std::vector<u64> texels(static_cast<usize>(size.x) * size.y, glm::packHalf4x16(fills[i]));
            if (auto up = device.uploadImage(images[i], texels.data(), texels.size() * sizeof(u64)); !up)
                return Unexpected(up.error());
            auto t = scene.importTexture(images[i]);
            if (!t) return Unexpected(t.error());
            textures[i] = *t;
        }

        // A tube of unit rings, one joint each, which scales it to the stream there and puts it
        // in its place: joint space is x across, -y down the stream, z out of the sheet.
        const u32 sides = desc.sheet ? 40 : 20;
        std::vector<Vertex> vertices;
        std::vector<SkinVertex> skin;
        std::vector<u32> indices;
        for (u32 ring = 0; ring < desc.rings; ++ring) {
            for (u32 k = 0; k <= sides; ++k) {
                const f32 a = 2.f * std::numbers::pi_v<f32> * static_cast<f32>(k) / static_cast<f32>(sides);
                const f32 c = std::cos(a), sn = std::sin(a);
                Vertex v;
                v.position = {c, 0.f, sn};
                v.normal = {c, 0.f, sn};
                v.tangent = {-sn, 0.f, c, 1.f};
                if (desc.sheet) {
                    // Flat front and back, rounded sides.
                    const f32 out = sn < 0.f ? -1.f : 1.f;
                    v.position.z = out * std::min(4.f * std::abs(sn), 1.f);
                    const bool flat = std::abs(sn) > 0.2f;
                    v.normal = flat ? glm::vec3(0.f, 0.f, out) : glm::vec3(c < 0.f ? -1.f : 1.f, 0.f, 0.f);
                    v.tangent = flat ? glm::vec4(-out, 0.f, 0.f, 1.f) : glm::vec4(0.f, 0.f, c < 0.f ? -1.f : 1.f, 1.f);
                }
                v.uv = {static_cast<f32>(k) / static_cast<f32>(sides),
                        static_cast<f32>(ring) / static_cast<f32>(desc.rings - 1)};
                vertices.push_back(v);
                SkinVertex sv;
                sv.joints = glm::u16vec4(static_cast<u16>(ring), 0, 0, 0);
                sv.weights = {1.f, 0.f, 0.f, 0.f};
                skin.push_back(sv);
            }
        }
        for (u32 ring = 0; ring + 1 < desc.rings; ++ring) {
            for (u32 k = 0; k < sides; ++k) {
                const u32 i = ring * (sides + 1) + k, below = i + sides + 1;
                // Counterclockwise from outside, `below` being at lower y.
                for (u32 t : {i, i + 1, below, i + 1, below + 1, below}) indices.push_back(t);
            }
        }
        auto m = scene.createMesh(vertices, indices, desc.name, skin);
        if (!m) return Unexpected(m.error());
        mesh = *m;

        const BindlessIndex linear = static_cast<BindlessIndex>(DefaultSampler::LinearClamp);
        Material mat;
        mat.name = desc.name;
        mat.baseColorTexture = {textures[2], linear}; // holes and frayed edges
        mat.alphaMode = AlphaMode::Mask;
        mat.alphaCutoff = 0.5f;
        mat.normalTexture = {textures[0], linear};
        mat.roughnessFactor = 0.05f;
        mat.transmissionFactor = 1.f;
        mat.transmissionTexture = {textures[1], linear};
        mat.ior = 1.33f;
        mat.thicknessFactor = 1.f;
        mat.thicknessTexture = {textures[1], linear};
        mat.attenuationColor = {0.45f, 0.78f, 0.8f};
        mat.attenuationDistance = desc.sheet ? 1.f : 8.f; // its thickness counts 8 times (water_stream.slang)
        auto created = scene.createMaterial(mat);
        if (!created) return Unexpected(created.error());
        material = *created;
        auto inst = scene.addInstance(mesh, material, glm::mat4(1.f));
        if (!inst) return Unexpected(inst.error());
        instance = *inst;
        scene.setVisible(instance, false);
        pose.resize(desc.rings);
        return {};
    }

    /// What left the nozzle `age` seconds ago, between two frames' emissions.
    [[nodiscard]] Emission emitted(f32 age) const {
        const f64 t = time - age;
        if (t >= history.back().time) return history.back();
        if (t <= history.front().time) {
            Emission e = history.front();
            e.running = e.running && t >= e.time - 1e-6;
            return e;
        }
        const auto after = std::upper_bound(history.begin(), history.end(), t, [](f64 v, const Emission& e) { return v < e.time; });
        const Emission &a = *(after - 1), &b = *after;
        const f32 k = static_cast<f32>((t - a.time) / std::max(b.time - a.time, 1e-9));
        Emission e = b;
        e.time = t;
        e.path = a.path + (b.path - a.path) * k;
        e.position = glm::mix(a.position, b.position, k);
        e.velocity = glm::mix(a.velocity, b.velocity, k);
        e.across = glm::mix(a.across, b.across, k);
        e.radius = glm::mix(a.radius, b.radius, k);
        e.halfWidth = glm::mix(a.halfWidth, b.halfWidth, k);
        return e;
    }
};

WaterStream::WaterStream(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
WaterStream::~WaterStream() = default;

Expected<std::unique_ptr<WaterStream>> WaterStream::create(Renderer& renderer, GpuScene& scene, const WaterStreamDesc& desc) {
    if (desc.rings < 8 || desc.rings > 256)
        return makeError(ErrorCode::InvalidArgument, "WaterStream '{}': rings must be 8 to 256", desc.name);
    auto impl = std::make_unique<Impl>(renderer, scene, desc);
    if (auto r = impl->init(); !r) return Unexpected(r.error());
    return std::unique_ptr<WaterStream>(new WaterStream(std::move(impl)));
}

void WaterStream::pourInto(ShallowWater* water, const glm::mat4& transform) {
    Impl& s = *impl_;
    if (water != s.water) {
        s.leaveWater();
        s.water = water;
        if (water) {
            s.source = water->addSource({.rate = 0.f});
            s.probe = water->addProbe({});
        }
    }
    s.waterTransform = transform;
}

f32 WaterStream::flowRate() const {
    if (!settings.running) return 0.f;
    const f32 r = std::max(settings.radius, 0.f);
    const f32 area = impl_->desc.sheet ? 2.f * r * std::max(settings.width, 0.f) : std::numbers::pi_v<f32> * r * r;
    return area * std::max(settings.speed, 0.f);
}

const WaterStreamLanding& WaterStream::landing() const { return impl_->landing; }
InstanceHandle WaterStream::instance() const { return impl_->instance; }
MaterialHandle WaterStream::material() const { return impl_->material; }

void WaterStream::addPasses(FrameContext& frame, f32 deltaTime) {
    Impl& s = *impl_;
    const WaterStreamSettings& st = settings;
    const f64 dt = std::max(deltaTime, 0.f) * std::max(st.timeScale, 0.f);
    s.time += dt;

    // -- The nozzle now.
    const f32 length = glm::length(st.direction);
    const glm::vec3 direction = length > 1e-6f ? st.direction / length : glm::vec3(0.f, -1.f, 0.f);
    const f32 speed = std::max(st.speed, 0.01f);
    s.path += speed * dt;
    Impl::Emission e{.time = s.time,
                     .path = s.path,
                     .position = st.position,
                     .velocity = direction * speed,
                     .across = st.across,
                     .radius = std::max(st.radius, 1e-4f),
                     .halfWidth = 0.5f * std::max(st.width, 0.f),
                     .running = st.running};
    if (!s.history.empty() && s.history.back().time >= s.time) s.history.pop_back(); // paused: the newest wins
    s.history.push_back(e);
    while (s.history.size() > 2 && s.history[1].time < s.time - kLongestFlight) s.history.pop_front();

    const glm::vec3 g(0.f, -st.gravity, 0.f);
    auto at = [&](f32 age) {
        const Impl::Emission m = s.emitted(age);
        return m.position + m.velocity * age + 0.5f * g * age * age;
    };

    // -- Where it lands: the first moment below the floor, or the water's surface there.
    auto land = [&](f32 floor) {
        constexpr u32 kSteps = 96;
        f32 before = 0.f;
        for (u32 i = 1; i <= kSteps; ++i) {
            // Short steps first: most streams are short.
            const f32 x = static_cast<f32>(i) / kSteps;
            const f32 age = kLongestFlight * x * x;
            if (at(age).y < floor) {
                f32 lo = before, hi = age;
                for (int k = 0; k < 16; ++k) {
                    const f32 mid = 0.5f * (lo + hi);
                    (at(mid).y < floor ? hi : lo) = mid;
                }
                return hi;
            }
            before = age;
        }
        return kLongestFlight;
    };
    f32 floor = st.floor;
    f32 flight = land(floor);
    bool inWater = false;
    glm::vec2 local(0.f);
    if (s.water) {
        // The probe answers a few frames late, and moves along with the stream.
        const glm::mat4 toLocal = glm::inverse(s.waterTransform);
        const ShallowWaterSample w = s.water->probe(s.probe);
        if (w.valid) {
            const glm::vec3 here = glm::vec3(toLocal * glm::vec4(at(flight), 1.f));
            floor = (s.waterTransform * glm::vec4(here.x, w.surface, here.z, 1.f)).y;
            flight = land(floor);
        }
        const glm::vec3 p = glm::vec3(toLocal * glm::vec4(at(flight), 1.f));
        local = {p.x, p.z};
        inWater = glm::all(glm::lessThan(glm::abs(local), 0.5f * s.water->size()));
        s.water->moveProbe(s.probe, local);
        if (!inWater) {
            floor = st.floor;
            flight = land(floor);
        }
    }

    // -- The rings, evenly spaced in time.
    auto* rings = static_cast<StreamRing*>(s.rings[frame.frameSlot].mapped);
    const glm::vec3 origin = at(0.f);
    const f32 rough = std::max(st.turbulence, 0.f);
    bool any = false;
    glm::vec3 before = origin;
    f32 distance = 0.f;
    glm::vec3 side(0.f);
    for (u32 i = 0; i < s.desc.rings; ++i) {
        const f32 v = static_cast<f32>(i) / static_cast<f32>(s.desc.rings - 1);
        const f32 age = flight * v;
        const Impl::Emission m = s.emitted(age);
        const glm::vec3 p = at(age);
        const glm::vec3 velocity = m.velocity + g * age;
        const f32 now = std::max(glm::length(velocity), 1e-3f), then = std::max(glm::length(m.velocity), 1e-3f);
        distance += glm::length(p - before);
        before = p;

        // The same flow through every ring: thinner where it is faster. Turned off: none.
        f32 radius = m.radius, halfWidth = m.halfWidth;
        if (s.desc.sheet) {
            radius *= then / now;
            // Surface tension draws the sides in, unevenly.
            halfWidth *= std::max(1.f - 0.12f * age - 0.05f * rough * wobble(m.time, 1.f) * std::min(age * 3.f, 1.f), 0.2f);
        } else {
            radius *= std::sqrt(then / now);
            // Beads 9 radii apart (Plateau and Rayleigh) grow by themselves, the faster the
            // thinner the stream.
            const f32 growth = 0.34f * std::sqrt(7.3e-5f / (m.radius * m.radius * m.radius));
            const f32 amount = std::min(0.05f * rough * std::exp(std::min(growth * age, 8.f)) + 0.12f * rough * std::min(age * 4.f, 1.f), 0.6f);
            const f64 rate = 2.0 * std::numbers::pi * then / (9.0 * m.radius);
            const f32 bead = 0.6f * static_cast<f32>(std::sin(m.time * rate)) + 0.4f * wobble(m.time * rate * 0.11, 3.f);
            radius *= 1.f + amount * bead;
        }
        if (!m.running) radius = 1e-5f;
        else any = true;
        if (!s.desc.sheet) halfWidth = radius;
        rings[i] = {static_cast<f32>(std::fmod(m.path, 4096.0)), distance, radius, halfWidth, age, now, {}};

        // Axes: down the stream, across it, and out of it.
        const glm::vec3 down = velocity / now;
        glm::vec3 x = s.desc.sheet || i == 0 ? m.across : side; // round: no twist along the way
        x -= down * glm::dot(x, down);
        if (glm::dot(x, x) < 1e-6f) x = std::abs(down.x) < 0.9f ? glm::cross(down, glm::vec3(1.f, 0.f, 0.f)) : glm::cross(down, glm::vec3(0.f, 0.f, 1.f));
        x = glm::normalize(x);
        side = x;
        const glm::vec3 z = glm::cross(x, -down);
        const f32 up = 0.5f * radius; // unit y is not used by the vertices; it keeps the matrix regular
        s.pose[i] = glm::mat4(glm::vec4(x * std::max(halfWidth, 1e-5f), 0.f), glm::vec4(-down * up, 0.f),
                              glm::vec4(z * radius, 0.f), glm::vec4(p - origin, 1.f));
    }
    vmaFlushAllocation(s.device.allocator(), s.rings[frame.frameSlot].allocation, 0, VK_WHOLE_SIZE);
    s.scene.setTransform(s.instance, glm::translate(glm::mat4(1.f), origin));
    s.scene.setSkinPose(s.instance, s.pose);
    s.scene.setVisible(s.instance, any);

    // -- The landing, and the water it feeds.
    const Impl::Emission last = s.emitted(flight);
    const f32 area = s.desc.sheet ? 4.f * last.radius * last.halfWidth : std::numbers::pi_v<f32> * last.radius * last.radius;
    s.landing.landing = last.running && flight < kLongestFlight;
    s.landing.position = at(flight);
    s.landing.velocity = last.velocity + g * flight;
    s.landing.radius = rings[s.desc.rings - 1].halfWidth;
    s.landing.across = s.desc.sheet ? side * s.landing.radius : glm::vec3(0.f);
    s.landing.flow = s.landing.landing ? area * glm::length(last.velocity) : 0.f;
    if (s.water) {
        ShallowWaterSource source{.position = local, .rate = 0.f};
        if (inWater && s.landing.landing) {
            source.radius = std::max(s.landing.radius * 1.5f, 1.2f * s.water->cellSize());
            source.rate = s.landing.flow;
            const glm::vec3 v = glm::vec3(glm::inverse(s.waterTransform) * glm::vec4(s.landing.velocity, 0.f));
            source.velocity = {v.x, v.z};
            source.spread = std::abs(v.y);
            // The stream's beads arrive one by one and send out rings.
            if (!s.desc.sheet) {
                const f32 mean = last.radius * std::sqrt(glm::length(last.velocity) / std::max(glm::length(s.landing.velocity), 1e-3f));
                const f32 k = s.landing.radius / std::max(mean, 1e-5f);
                source.rate *= std::clamp(k * k, 0.2f, 3.f);
            }
            source.foam = std::clamp(st.aeration + 0.1f + glm::length(v) * 0.12f * rough * (s.desc.sheet ? 2.f : 1.f), 0.f, 1.f);
        }
        s.water->updateSource(s.source, source);
    }

    if (!any) return;
    RenderGraph& graph = frame.graph;
    constexpr VkImageLayout kRead = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const GraphImage normal = graph.importImage("water stream normals", s.images[0], kRead);
    const GraphImage look = graph.importImage("water stream look", s.images[1], kRead);
    const GraphImage coverage = graph.importImage("water stream coverage", s.images[2], kRead);
    StreamPush push{};
    push.rings = s.rings[frame.frameSlot].address;
    push.ringCount = s.desc.rings;
    push.sheet = s.desc.sheet ? 1u : 0u;
    push.size = s.size;
    push.turbulence = rough;
    push.aeration = std::clamp(st.aeration, 0.f, 1.f);
    graph.addComputePass(
        "water stream",
        [&](PassBuilder& b) {
            for (GraphImage img : {normal, look, coverage}) b.storageWrite(img, ShaderStages::Compute);
        },
        [=, pso = s.pso](PassContext& ctx) {
            StreamPush p = push;
            p.normal = ctx.storageIndex(normal);
            p.look = ctx.storageIndex(look);
            p.coverage = ctx.storageIndex(coverage);
            ctx.bindPipeline(pso);
            ctx.pushConstants(p);
            ctx.dispatchFor(p.size.x, p.size.y);
        });
    graph.addComputePass(
        "water stream: publish",
        [&](PassBuilder& b) {
            for (GraphImage img : {normal, look, coverage}) b.sampled(img, ShaderStages::All);
        },
        [](PassContext&) {});
}

} // namespace iroha
