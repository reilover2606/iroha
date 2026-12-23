#include "iroha/render/water_spray.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/render/pass_hooks.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/renderer.hpp"
#include "iroha/render/water_stream.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <numbers>

namespace iroha {

namespace {

// passes/water_spray.slang
struct SprayBurst {
    glm::vec3 origin;
    f32 age; // s since it began
    glm::vec3 velocity;
    f32 radius;
    glm::vec3 across;
    f32 outward;
    glm::vec3 wind;
    f32 up;
    glm::vec2 heading;
    f32 arc;
    f32 jitter;
    f32 duration, size, life, floor;
    u32 seed, count;
    f32 mistShare;
    f32 gravity;
};
static_assert(sizeof(SprayBurst) == 112);

struct SprayPush {
    VkDeviceAddress globals, bursts;
    u32 burst;
    f32 streak, mist;
    u32 pad;
};
static_assert(sizeof(SprayPush) == 32);

constexpr u32 kMaxBursts = 512;
constexpr u32 kMaxPerBurst = 1200;

} // namespace

struct WaterSpray::Impl {
    Renderer& renderer;
    WaterSprayDesc desc;
    PipelineHandle pso;
    Buffer buffers[Renderer::kFramesInFlight];
    u32 slot = 0;
    u32 hook = 0;
    std::deque<SprayBurst> bursts; ///< oldest first
    u32 seed = 1;
    f32 owed = 0.f; ///< the fraction of a drop left over
    f32 streak = 0.f, mist = 0.f;
    WaterSprayStats stats;

    Impl(Renderer& r, const WaterSprayDesc& d) : renderer(r), desc(d) {}
    ~Impl() {
        if (hook) renderer.passHooks().remove(hook);
        for (Buffer& b : buffers) renderer.device().destroyBuffer(b);
        if (pso.valid()) renderer.pipelines().destroy(pso);
    }

    Expected<void> init() {
        GraphicsPipelineDesc p;
        p.vertex = {"passes/water_spray", "vsSpray"};
        p.fragment = {"passes/water_spray", "psSpray"};
        p.colorFormats = {GpuSceneConfig{}.colorFormat};
        p.depthFormat = GpuScene::kDepthFormat;
        p.cullMode = VK_CULL_MODE_NONE;
        p.depthTest = true;
        p.depthWrite = false;
        p.blend = {BlendState::premultipliedAlpha()};
        p.debugName = desc.name;
        auto made = renderer.pipelines().createGraphics(p);
        if (!made) return Unexpected(made.error());
        pso = *made;
        for (Buffer& b : buffers) {
            auto r = renderer.device().createBuffer({kMaxBursts * sizeof(SprayBurst), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                     MemoryUsage::CpuToGpu, "water spray bursts"});
            if (!r) return Unexpected(r.error());
            b = *r;
        }
        hook = renderer.passHooks().add(PassHookPoint::AfterTransparency, [this](PassHookContext& c) { draw(c); });
        return {};
    }

    void draw(PassHookContext& c) {
        if (bursts.empty() || c.view.debugView != SceneDebugView::Lit || c.colorFormat != GpuSceneConfig{}.colorFormat) return;
        std::vector<u32> counts;
        for (const SprayBurst& b : bursts) counts.push_back(b.count);
        SprayPush push{};
        push.globals = c.sceneGlobals;
        push.bursts = buffers[slot].address;
        push.streak = streak;
        push.mist = mist;
        c.frame.graph.addGraphicsPass(
            "water spray",
            [&](PassBuilder& b) {
                b.color(c.color, LoadOp::Load);
                b.depth(c.depth, LoadOp::Load, 0.f, false);
            },
            [push, counts = std::move(counts), handle = pso](PassContext& ctx) {
                SprayPush p = push;
                ctx.bindPipeline(handle);
                for (u32 i = 0; i < counts.size(); ++i) {
                    p.burst = i;
                    ctx.pushConstants(p);
                    vkCmdDraw(ctx.cmd(), 6, counts[i], 0, 0);
                }
            });
    }

    void add(SprayBurst b, f32 volume, f32 amount) {
        // Most drops are smaller than `size`: the mean volume of the lot.
        const f32 one = 0.2f * 4.f / 3.f * std::numbers::pi_v<f32> * b.size * b.size * b.size;
        const f32 wanted = std::min(std::max(volume, 0.f) / std::max(one, 1e-12f), static_cast<f32>(kMaxPerBurst)) *
                               std::max(amount, 0.f) + owed;
        const u32 count = static_cast<u32>(std::min(wanted, 4.f * kMaxPerBurst));
        owed = std::min(wanted - static_cast<f32>(count), 1.f);
        if (count == 0) return;
        b.count = std::min(count, desc.maxDrops);
        b.seed = seed++;
        // As long as the highest of them needs to come back down.
        const f32 rise = std::max(b.velocity.y + b.up + b.jitter, 0.f);
        const f32 height = std::max(b.origin.y - b.floor, 0.f);
        const f32 g = std::max(b.gravity, 0.1f);
        b.life = std::min((rise + std::sqrt(rise * rise + 2.f * g * height)) / g + 0.3f, 5.f);
        bursts.push_back(b);
        stats.drops += b.count;
        while (stats.drops > desc.maxDrops || bursts.size() > kMaxBursts) {
            stats.drops -= bursts.front().count;
            bursts.pop_front();
        }
        stats.bursts = static_cast<u32>(bursts.size());
    }
};

WaterSpray::WaterSpray(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
WaterSpray::~WaterSpray() = default;

Expected<std::unique_ptr<WaterSpray>> WaterSpray::create(Renderer& renderer, const WaterSprayDesc& desc) {
    if (desc.maxDrops == 0) return makeError(ErrorCode::InvalidArgument, "WaterSpray '{}': maxDrops must not be 0", desc.name);
    auto impl = std::make_unique<Impl>(renderer, desc);
    if (auto r = impl->init(); !r) return Unexpected(r.error());
    return std::unique_ptr<WaterSpray>(new WaterSpray(std::move(impl)));
}

void WaterSpray::splash(const WaterSplash& w) {
    const f32 r = std::max(w.radius, 1e-3f);
    SprayBurst b{};
    b.origin = w.position;
    b.floor = w.position.y;
    b.radius = r;
    b.across = w.across;
    b.gravity = std::max(settings.gravity, 0.f);
    b.duration = std::max(w.duration, 1e-3f);
    // Fine drops from small things, large ones from large things.
    b.size = std::max(settings.dropSize, 1e-4f) * std::clamp(std::sqrt(r / 0.15f), 0.2f, 2.f);
    b.arc = std::numbers::pi_v<f32>;
    b.heading = {1.f, 0.f};
    b.mistShare = 0.12f;
    const glm::vec2 level(w.velocity.x, w.velocity.z);
    const f32 along = glm::length(level), down = std::max(-w.velocity.y, 0.f);
    if (along > 1e-4f) b.heading = level / along;
    const f32 lift = std::max(settings.height, 0.f);
    switch (w.kind) {
        case WaterSplash::Kind::Entry: // a crown: out and up all around
            b.velocity = 0.25f * glm::vec3(w.velocity.x, 0.f, w.velocity.z);
            b.up = std::min(0.75f * down, 2.2f * std::sqrt(9.81f * (r + 0.05f)) + 0.3f * down) * lift;
            b.outward = 0.35f * down;
            b.jitter = 0.12f * down;
            break;
        case WaterSplash::Kind::Wade: // off the front, to both sides
            b.velocity = 0.55f * glm::vec3(w.velocity.x, 0.f, w.velocity.z);
            b.arc = 1.75f;
            b.up = (0.9f * along + 0.3f) * lift;
            b.outward = 0.5f * along;
            b.jitter = 0.22f * along;
            b.mistShare = 0.08f;
            break;
        case WaterSplash::Kind::Exit: // drips
            b.floor = -1e9f;
            b.velocity = 0.5f * w.velocity;
            b.jitter = 0.08f;
            b.mistShare = 0.f;
            break;
        case WaterSplash::Kind::Pour: // it bounces back up, and the air it drags along blows mist out
            b.velocity = 0.12f * glm::vec3(w.velocity.x, 0.f, w.velocity.z);
            b.up = 0.32f * down * lift;
            b.outward = 0.14f * down;
            b.jitter = 0.08f * down;
            b.mistShare = down > 3.f ? 0.25f : 0.03f;
            break;
    }
    impl_->add(b, w.volume, settings.amount);
    if (w.kind == WaterSplash::Kind::Exit && !impl_->bursts.empty()) impl_->bursts.back().life = 1.2f;
}

void WaterSpray::from(const ShallowWater& water) {
    for (const WaterSplash& s : water.splashes()) splash(s);
}

void WaterSpray::from(const WaterStream& stream, f32 deltaTime) {
    const WaterStreamLanding& l = stream.landing();
    if (!l.landing || deltaTime <= 0.f) return;
    // The harder it hits, the more of it jumps.
    const f32 speed2 = glm::dot(l.velocity, l.velocity);
    const f32 share = std::min(0.002f * speed2, 0.15f);
    splash({.kind = WaterSplash::Kind::Pour,
            .position = l.position,
            .velocity = l.velocity,
            .radius = glm::dot(l.across, l.across) > 0.f ? 0.12f : l.radius, // a sheet: a strip along `across`
            .across = l.across,
            .volume = std::min(l.flow * share, 0.004f) * deltaTime,
            .duration = deltaTime});
}

void WaterSpray::clear() {
    impl_->bursts.clear();
    impl_->stats = {};
}

void WaterSpray::addPasses(FrameContext& frame, f32 deltaTime, const Wind& wind) {
    Impl& s = *impl_;
    const f32 dt = std::max(deltaTime, 0.f) * std::max(settings.timeScale, 0.f);
    const glm::vec2 blow = wind.vector() * std::max(wind.speed, 0.f);
    s.streak = std::max(settings.streak, 0.f);
    s.mist = std::max(settings.mist, 0.f);
    s.stats = {};
    std::deque<SprayBurst> alive;
    for (SprayBurst& b : s.bursts) {
        b.age += dt;
        if (b.age > b.life + b.duration) continue;
        // Near the water the wind is weaker.
        b.wind = 0.5f * glm::vec3(blow.x, 0.f, blow.y);
        s.stats.drops += b.count;
        alive.push_back(b);
    }
    s.bursts = std::move(alive);
    s.stats.bursts = static_cast<u32>(s.bursts.size());
    s.slot = frame.frameSlot;
    auto* out = static_cast<SprayBurst*>(s.buffers[s.slot].mapped);
    for (usize i = 0; i < s.bursts.size(); ++i) out[i] = s.bursts[i];
    if (!s.bursts.empty()) vmaFlushAllocation(s.renderer.device().allocator(), s.buffers[s.slot].allocation, 0, VK_WHOLE_SIZE);
}

const WaterSprayStats& WaterSpray::stats() const { return impl_->stats; }

} // namespace iroha
