#include "iroha/render/ground_effects.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/render/pass_hooks.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/renderer.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

namespace iroha {

namespace {

// passes/ground_tracks.slang
struct GpuTrackPoint {
    glm::vec3 position;
    f32 strength;
    glm::vec3 across;
    f32 along; ///< meters since the band began
    glm::vec3 normal;
    f32 depth;
    glm::vec3 color;
    f32 cover;
    f32 darken, tread;
    glm::vec2 pad;
};
static_assert(sizeof(GpuTrackPoint) == 80);

struct GpuTrackPiece {
    u32 from, to;
    f32 fadeFrom, fadeTo;
};
static_assert(sizeof(GpuTrackPiece) == 16);

struct TrackPush {
    VkDeviceAddress globals, points, pieces;
    u32 depth;
    f32 reach, distance, grooveDistance;
};
static_assert(sizeof(TrackPush) == 40);

// passes/ground_puffs.slang
struct GpuPuffBurst {
    glm::vec3 origin;
    f32 age;
    glm::vec3 path;
    f32 duration;
    glm::vec3 velocity;
    f32 spread;
    glm::vec3 color;
    f32 opacity;
    glm::vec3 wind;
    f32 life;
    f32 radius, floor;
    u32 seed, kind;
};
static_assert(sizeof(GpuPuffBurst) == 96);

struct PuffPush {
    VkDeviceAddress globals, bursts, list;
    u32 depth, pad;
};
static_assert(sizeof(PuffPush) == 32);

constexpr u32 kMaxBursts = 4096;
constexpr u32 kMaxPerBurst = 1024;
constexpr f32 kSpacing = 0.3f;     ///< meters between two points of a band
constexpr f32 kEmitEvery = 0.04f;  ///< seconds between the bursts of a wheel

f32 smooth(f32 a, f32 b, f32 x) {
    const f32 t = std::clamp((x - a) / (b - a), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

bool finite(const glm::vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

f32 lifeOf(PuffKind kind) {
    switch (kind) {
        case PuffKind::Smoke: return 2.8f;
        case PuffKind::Dust: return 2.4f;
        case PuffKind::Powder: return 1.3f;
        case PuffKind::Spray: return 0.8f;
        case PuffKind::Stones: return 1.6f;
        case PuffKind::Sparks: return 0.6f;
    }
    return 1.f;
}

/// `b` over `a`.
TrackLook over(const TrackLook& a, const TrackLook& b, f32 strength) {
    TrackLook o;
    o.darken = 1.f - (1.f - a.darken) * (1.f - b.darken * strength);
    const f32 top = b.cover * strength;
    o.cover = 1.f - (1.f - a.cover) * (1.f - top);
    o.color = o.cover > 1e-4f ? (b.color * top + a.color * (a.cover * (1.f - top))) / o.cover : a.color;
    o.depth = a.depth + b.depth * strength;
    o.tread = glm::mix(a.tread, b.tread, strength);
    return o;
}

} // namespace

std::array<GroundLook, kStepSurfaceCount> GroundEffectsSettings::defaultLooks() {
    std::array<GroundLook, kStepSurfaceCount> out{};
    const auto look = [&](StepSurface s) -> GroundLook& { return out[static_cast<usize>(s)]; };
    const TrackLook rubber{.darken = 0.62f};
    look(StepSurface::Grass) = {.track = {.darken = 0.16f, .depth = 0.008f, .tread = 0.4f},
                                .skid = {.color = {0.09f, 0.06f, 0.035f}, .cover = 0.7f, .depth = 0.02f},
                                .dust = {0.16f, 0.12f, 0.08f}, .dustSliding = 0.25f, .stones = 0.7f, .carry = 0.25f};
    look(StepSurface::Dirt) = {.track = {.darken = 0.2f, .depth = 0.018f, .tread = 1.f},
                               .skid = {.darken = 0.2f, .depth = 0.02f},
                               .dust = {0.36f, 0.27f, 0.18f}, .dustRolling = 1.6f, .dustSliding = 1.2f, .stones = 0.6f, .carry = 0.6f};
    look(StepSurface::Sand) = {.track = {.darken = 0.12f, .depth = 0.04f, .tread = 0.7f},
                               .skid = {.darken = 0.08f, .depth = 0.04f},
                               .dust = {0.55f, 0.44f, 0.3f}, .dustRolling = 0.5f, .dustSliding = 1.f, .stones = 0.4f, .powder = 0.4f, .carry = 0.2f};
    look(StepSurface::Gravel) = {.track = {.darken = 0.1f, .depth = 0.012f},
                                 .skid = {.darken = 0.18f, .depth = 0.025f},
                                 .dust = {0.42f, 0.38f, 0.32f}, .dustRolling = 1.2f, .dustSliding = 1.1f, .stones = 1.f, .carry = 0.12f};
    look(StepSurface::Stone) = {.skid = rubber, .dust = {0.4f, 0.39f, 0.37f}, .smoke = 1.f};
    look(StepSurface::Wood) = {.skid = {.darken = 0.45f}, .dust = {0.4f, 0.34f, 0.26f}, .smoke = 0.5f};
    look(StepSurface::Metal) = {.skid = {.darken = 0.4f}, .dust = {0.4f, 0.4f, 0.4f}, .smoke = 0.6f};
    look(StepSurface::Snow) = {.track = {.darken = 0.07f, .depth = 0.06f, .tread = 1.f},
                               .skid = {.darken = 0.05f, .depth = 0.02f},
                               .dust = {0.85f, 0.88f, 0.92f}, .dustRolling = 0.6f, .dustSliding = 1.f, .stones = 0.5f, .powder = 1.f, .carry = 0.3f};
    return out;
}

struct GroundEffects::Impl {
    struct Point {
        GpuTrackPoint gpu{};
        u64 id = 0, previous = 0; ///< serial of the one before it on its band, ~0 = it begins one
        f64 made = 0.0;
        bool used = false;
    };
    struct Trail {
        u64 live = 0;       ///< serial of the point that still moves along
        glm::vec3 settled{0.f}; ///< where the last fixed point is
        f32 along = 0.f;    ///< there
        f32 strength = 0.f;
        bool begun = false; ///< there is a fixed point before the live one
    };
    struct WheelMemory {
        glm::vec3 color{0.f};  ///< of what sticks to it
        f32 carried = 0.f;
        f32 owedTime = 0.f;
        glm::vec3 last{0.f};
        bool known = false;
        f32 smoke = 0.f, dust = 0.f, stones = 0.f, spray = 0.f; ///< parts of a puff still owed
        u64 frame = 0;
    };

    Renderer& renderer;
    GroundEffectsDesc desc;
    PipelineHandle tracksPso, puffsPso;
    struct Frame {
        Buffer points, pieces, bursts, list;
        std::vector<u32> stale; ///< points this copy does not have yet
    } frames[Renderer::kFramesInFlight];
    u32 slot = 0;
    u32 hooks[2]{};

    std::vector<Point> points; ///< a ring
    u64 next = 0;              ///< serial of the next point
    std::unordered_map<u64, Trail> trails;
    std::unordered_map<u64, std::vector<u64>> cells; ///< points by square meter
    std::unordered_map<u64, WheelMemory> wheels;
    f64 time = 0.0;
    u64 frame = 0;
    glm::vec3 eye{0.f};
    bool seen = false;
    u32 pieceCount = 0, listCount = 0;
    f32 reach = 0.1f, distance = 100.f, grooveDistance = 30.f;

    std::deque<GpuPuffBurst> bursts;
    std::deque<u32> counts;
    f32 owed[6]{};
    u32 seed = 1;
    GroundEffectsStats stats;

    Impl(Renderer& r, const GroundEffectsDesc& d) : renderer(r), desc(d) {}
    ~Impl() {
        for (const u32 h : hooks) {
            if (h) renderer.passHooks().remove(h);
        }
        for (Frame& f : frames) {
            for (Buffer* b : {&f.points, &f.pieces, &f.bursts, &f.list}) renderer.device().destroyBuffer(*b);
        }
        if (tracksPso.valid()) renderer.pipelines().destroy(tracksPso);
        if (puffsPso.valid()) renderer.pipelines().destroy(puffsPso);
    }

    Expected<void> init() {
        points.resize(desc.maxTrackPoints);
        GraphicsPipelineDesc p;
        p.vertex = {"passes/ground_tracks", "vsTrack"};
        p.fragment = {"passes/ground_tracks", "psTrack"};
        p.colorFormats = {GpuSceneConfig{}.colorFormat};
        p.cullMode = VK_CULL_MODE_FRONT_BIT; // the far side of each box: the camera may be inside
        BlendState blend = BlendState::premultipliedAlpha();
        blend.writeMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
        p.blend = {blend};
        p.debugName = desc.name + " tracks";
        auto made = renderer.pipelines().createGraphics(p);
        if (!made) return Unexpected(made.error());
        tracksPso = *made;
        p.vertex = {"passes/ground_puffs", "vsPuff"};
        p.fragment = {"passes/ground_puffs", "psPuff"};
        p.cullMode = VK_CULL_MODE_NONE;
        p.blend = {BlendState::premultipliedAlpha()};
        p.debugName = desc.name + " puffs";
        made = renderer.pipelines().createGraphics(p);
        if (!made) return Unexpected(made.error());
        puffsPso = *made;
        for (Frame& f : frames) {
            const std::pair<Buffer*, usize> wanted[] = {{&f.points, desc.maxTrackPoints * sizeof(GpuTrackPoint)},
                                                        {&f.pieces, desc.maxTrackPoints * sizeof(GpuTrackPiece)},
                                                        {&f.bursts, kMaxBursts * sizeof(GpuPuffBurst)},
                                                        {&f.list, desc.maxPuffs * sizeof(u32)}};
            for (const auto& [buffer, size] : wanted) {
                auto r = renderer.device().createBuffer({size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu, "ground effects"});
                if (!r) return Unexpected(r.error());
                *buffer = *r;
            }
        }
        hooks[0] = renderer.passHooks().add(PassHookPoint::AfterOpaque, [this](PassHookContext& c) { drawTracks(c); });
        hooks[1] = renderer.passHooks().add(PassHookPoint::AfterTransparency, [this](PassHookContext& c) { drawPuffs(c); });
        return {};
    }

    static bool draws(const PassHookContext& c) {
        return c.view.debugView == SceneDebugView::Lit && c.colorFormat == GpuSceneConfig{}.colorFormat;
    }

    void drawTracks(PassHookContext& c) {
        if (pieceCount == 0 || !draws(c)) return;
        const Frame& f = frames[slot];
        TrackPush push{c.sceneGlobals, f.points.address, f.pieces.address, 0, reach, distance, grooveDistance};
        c.frame.graph.addGraphicsPass(
            "ground tracks",
            [&](PassBuilder& b) {
                b.color(c.color, LoadOp::Load);
                b.sampled(c.depth, ShaderStages::Fragment);
            },
            [push, count = pieceCount, depth = c.depth, pso = tracksPso](PassContext& ctx) {
                TrackPush p = push;
                p.depth = ctx.sampledIndex(depth);
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                vkCmdDraw(ctx.cmd(), 36, count, 0, 0);
            });
    }

    void drawPuffs(PassHookContext& c) {
        if (listCount == 0 || !draws(c)) return;
        const Frame& f = frames[slot];
        PuffPush push{c.sceneGlobals, f.bursts.address, f.list.address, 0, 0};
        c.frame.graph.addGraphicsPass(
            "ground puffs",
            [&](PassBuilder& b) {
                b.color(c.color, LoadOp::Load);
                b.sampled(c.depth, ShaderStages::Fragment);
            },
            [push, count = listCount, depth = c.depth, pso = puffsPso](PassContext& ctx) {
                PuffPush p = push;
                p.depth = ctx.sampledIndex(depth);
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                vkCmdDraw(ctx.cmd(), 6, count, 0, 0);
            });
    }

    // -- Tracks ---------------------------------------------------------------------------

    [[nodiscard]] bool alive(u64 serial) const { return serial < next && next - serial <= points.size(); }
    Point& at(u64 serial) { return points[serial % points.size()]; }

    static u64 cellOf(const glm::vec3& p) {
        const auto cut = [](f32 v) { return static_cast<u64>(static_cast<i64>(std::floor(v)) & 0xFFFFFFFFll); };
        return cut(p.x) << 32 | cut(p.z);
    }
    void uncell(u64 serial) {
        const auto cell = cells.find(cellOf(at(serial).gpu.position));
        if (cell == cells.end()) return;
        std::erase(cell->second, serial);
        if (cell->second.empty()) cells.erase(cell);
    }
    void write(u64 serial) {
        const u32 index = static_cast<u32>(serial % points.size());
        for (Frame& f : frames) f.stale.push_back(index);
    }

    u64 add(u64 id, u64 previous) {
        const u64 serial = next;
        if (next >= points.size() && at(serial).used) uncell(serial - points.size());
        ++next;
        stats.trackPoints = static_cast<u32>(std::min<u64>(next, points.size()));
        at(serial) = {.id = id, .previous = previous, .made = time, .used = true};
        return serial;
    }

    /// How strong a band may be here so that it does not count twice: rear wheels run in the tracks of the
    /// front ones, and many cars on the same line.
    f32 fresh(u64 id, const TrackPoint& p, f32 along, const glm::vec3& ahead) {
        const f32 half = glm::length(p.across);
        const glm::vec3 side = p.across / half;
        f32 there = 0.f;
        for (int k = 0; k < 9; ++k) {
            const auto cell = cells.find(cellOf(p.position + glm::vec3(static_cast<f32>(k % 3 - 1), 0.f, static_cast<f32>(k / 3 - 1))));
            if (cell == cells.end()) continue;
            for (const u64 s : cell->second) {
                const Point& o = at(s);
                if (o.id == id && std::abs(o.gpu.along - along) < 3.f) continue;
                const glm::vec3 to = o.gpu.position - p.position;
                if (std::abs(glm::dot(to, ahead)) > 0.6f * kSpacing || std::abs(to.y) > 0.3f) continue;
                if (std::abs(glm::dot(glm::normalize(o.gpu.across), side)) < 0.97f) continue; // it crosses
                const f32 same = 1.f - smooth(0.5f * half, 1.8f * half, std::abs(glm::dot(to, side)));
                // Only as far as it did as much: rubber over a dry track still shows.
                const f32 mine = p.look.darken + p.look.cover + 10.f * p.look.depth, its = o.gpu.darken + o.gpu.cover + 10.f * o.gpu.depth;
                there = std::max(there, same * o.gpu.strength * std::min(its / std::max(mine, 1e-3f), 1.f));
            }
        }
        return std::max(p.strength - there, 0.f);
    }

    void fill(u64 serial, const TrackPoint& p, f32 strength, f32 along) {
        Point& to = at(serial);
        if (to.gpu.across != glm::vec3(0.f)) uncell(serial);
        to.gpu = {.position = p.position, .strength = strength, .across = p.across, .along = along, .normal = p.normal, .depth = std::max(p.look.depth, 0.f),
                  .color = p.look.color, .cover = std::clamp(p.look.cover, 0.f, 1.f), .darken = std::clamp(p.look.darken, 0.f, 1.f),
                  .tread = std::clamp(p.look.tread, 0.f, 1.f), .pad = {}};
        to.made = time;
        cells[cellOf(p.position)].push_back(serial);
        write(serial);
    }

    void track(u64 id, TrackPoint p) {
        if (!finite(p.position) || !finite(p.across) || !finite(p.normal)) return;
        const f32 length = glm::length(p.normal);
        if (length < 1e-4f || glm::length(p.across) < 1e-3f) return;
        p.normal /= length;
        p.across -= p.normal * glm::dot(p.across, p.normal);
        if (glm::length(p.across) < 1e-3f) return;
        p.strength = std::clamp(p.strength, 0.f, 1.f);

        auto found = trails.find(id);
        if (found != trails.end() && (!alive(found->second.live) || at(found->second.live).id != id ||
                                      glm::distance(at(found->second.live).gpu.position, p.position) > 3.f)) {
            trails.erase(found);
            found = trails.end();
        }
        if (found == trails.end()) {
            const u64 s = add(id, ~0ull);
            fill(s, p, p.strength, 0.f);
            trails[id] = {.live = s, .settled = p.position, .along = 0.f, .strength = p.strength, .begun = false};
            return;
        }
        Trail& t = found->second;
        const glm::vec3 way = p.position - t.settled;
        const f32 gone = glm::length(way);
        if (!t.begun) {
            if (gone < 0.05f) return;
            const u64 s = add(id, t.live);
            fill(s, p, fresh(id, p, gone, way / gone), gone);
            t.live = s;
            t.begun = true;
            return;
        }
        if (gone < 1e-3f) return;
        // The live point goes along with the wheel until it is far enough, or something changes.
        const Point& live = at(t.live);
        const glm::vec3 a = glm::normalize(live.gpu.across), b = glm::normalize(p.across);
        const f32 before = glm::distance(live.gpu.position, t.settled);
        const f32 bend = before > 0.05f ? glm::length(way / gone - (live.gpu.position - t.settled) / before) : 0.f;
        const bool changed = std::abs(p.strength - t.strength) > 0.2f || std::abs(p.look.darken - live.gpu.darken) > 0.15f || glm::dot(a, b) < 0.995f || bend > 0.08f;
        if (before >= kSpacing || (before > 0.1f && changed)) {
            t.settled = live.gpu.position;
            t.along = live.gpu.along;
            t.strength = p.strength;
            const u64 s = add(id, t.live);
            t.live = s;
            const glm::vec3 on = p.position - t.settled;
            const f32 step = glm::length(on);
            fill(s, p, fresh(id, p, t.along + step, step > 1e-4f ? on / step : way / gone), t.along + step);
        } else {
            fill(t.live, p, fresh(id, p, t.along + gone, way / gone), t.along + gone);
        }
    }

    // -- Puffs ----------------------------------------------------------------------------

    void puff(const GroundPuff& p, f32 amount, f32& rest) {
        if (!finite(p.position) || !finite(p.velocity) || !finite(p.path) || !(p.count > 0.f)) return;
        const f32 wanted = std::min(p.count * std::max(amount, 0.f), static_cast<f32>(kMaxPerBurst)) + rest;
        const u32 count = std::min(static_cast<u32>(wanted), desc.maxPuffs);
        rest = std::min(wanted - static_cast<f32>(count), 1.f);
        if (count == 0) return;
        const bool solid = p.kind == PuffKind::Stones || p.kind == PuffKind::Sparks;
        bursts.push_back({.origin = p.position, .age = 0.f, .path = p.path, .duration = std::max(p.duration, 1e-3f), .velocity = p.velocity,
                          .spread = std::max(p.spread, 0.f), .color = p.color, .opacity = solid ? 1.f : std::clamp(p.opacity, 0.f, 1.f), .wind = glm::vec3(0.f),
                          .life = p.life > 0.f ? p.life : lifeOf(p.kind), .radius = std::max(p.radius, 1e-3f), .floor = p.position.y - (solid ? 0.02f : 0.f),
                          .seed = seed++, .kind = static_cast<u32>(p.kind)});
        counts.push_back(count);
        stats.puffs += count;
        while (stats.puffs > desc.maxPuffs || bursts.size() > kMaxBursts) {
            stats.puffs -= counts.front();
            counts.pop_front();
            bursts.pop_front();
        }
        stats.bursts = static_cast<u32>(bursts.size());
    }

    void wheel(const GroundEffectsSettings& s, const Physics& physics, VehicleHandle vehicle, u32 index, const BodyPose& now, const BodyPose& drawn,
               const glm::vec3& forward, const glm::vec3& velocity, f32 alpha, f32 dt);
};

/// One wheel for one frame. `now`: the body after the last step, `drawn`: as it is shown.
void GroundEffects::Impl::wheel(const GroundEffectsSettings& s, const Physics& physics, VehicleHandle vehicle, u32 index, const BodyPose& now,
                                const BodyPose& drawn, const glm::vec3& forward, const glm::vec3& velocity, f32 alpha, f32 dt) {
    const WheelState w = physics.wheel(vehicle, index, alpha);
    const WheelDesc& shape = physics.description(vehicle)->wheels[index];
    const u64 id = 1ull << 63 | static_cast<u64>(vehicle.generation & 0xFFFFFFu) << 34 | static_cast<u64>(vehicle.index & 0xFFFFFFu) << 8 | index;
    WheelMemory& m = wheels[id];
    m.frame = frame;
    const bool ground = w.onGround && physics.type(w.ground) == BodyType::Static && w.surface != StepSurface::Water;
    if (!w.onGround) {
        trails.erase(id);
        m.known = false;
        return;
    }
    // The state is that of the last step, the picture somewhat before it.
    const glm::vec3 hub = drawn.position + drawn.rotation * w.pose.position;
    const glm::vec3 contact = hub - w.normal * glm::dot(hub - w.contact, w.normal);
    const glm::vec3 upward = w.normal;
    const glm::vec3 axle = glm::angleAxis(-w.steer, now.rotation * glm::vec3(0.f, 1.f, 0.f)) * (now.rotation * glm::cross(forward, glm::vec3(0.f, 1.f, 0.f)));
    glm::vec3 right = axle - upward * glm::dot(axle, upward);
    if (glm::length(right) < 1e-3f) return;
    right = glm::normalize(right);

    const GroundLook look = s.lookAt ? s.lookAt(contact, w.surface) : s.looks[static_cast<usize>(w.surface)];
    const f32 wet = std::clamp(s.wetness, 0.f, 1.f);
    const bool soft = look.track.depth > 0.f;
    const f32 pressed = std::clamp(w.load / std::max(shape.width * 16000.f, 1.f), 0.f, 1.5f);
    const f32 slide = smooth(1.2f, 5.f, w.slide) * std::min(pressed, 1.f);
    const f32 speed = glm::length(velocity), moved = m.known ? glm::distance(contact, m.last) : 0.f;

    // What sticks to the tire comes off within some 15 meters of hard ground.
    if (soft) {
        const f32 more = std::clamp(moved * 0.4f, 0.f, 1.f);
        m.color = glm::mix(m.color, look.dust * 0.8f, m.carried > 0.01f ? more : 1.f);
        m.carried += (look.carry - m.carried) * more;
    } else {
        m.carried *= std::exp(-moved / 6.f);
    }

    if (s.tracks && ground) {
        TrackLook band = over(look.track, look.skid, slide);
        if (w.sink > 0.f) band.depth = std::max(band.depth, w.sink);
        if (!soft && m.carried > 0.02f) band = over(band, {.color = m.color, .cover = 0.8f, .tread = 1.f}, m.carried);
        if (!soft) band.darken *= 1.f - 0.6f * wet;
        const f32 strength = soft ? std::clamp(0.35f + 0.65f * pressed, 0.f, 1.f) : 1.f;
        // A tire that slides sideways leaves a mark as wide as it is long there.
        const glm::vec3 way = velocity - upward * glm::dot(velocity, upward);
        const f32 going = glm::length(way);
        glm::vec3 across = right * (0.5f * shape.width);
        if (going > 0.5f) {
            const glm::vec3 side = glm::cross(way / going, upward);
            const f32 slant = std::abs(glm::dot(side, right));
            across = side * (std::copysign(1.f, glm::dot(side, right)) * 0.5f * glm::mix(0.8f * shape.radius, shape.width, slant));
        }
        if (band.darken + band.cover + band.depth > 0.01f) {
            track(id, {.position = contact, .normal = upward, .across = across, .strength = strength, .look = band});
        } else if (trails.contains(id)) {
            track(id, {.position = contact, .normal = upward, .across = across, .strength = 0.f, .look = band});
            trails.erase(id);
        }
    } else {
        trails.erase(id);
    }

    m.owedTime += dt;
    const bool close = !seen || glm::distance(eye, contact) < s.puffDistance;
    if (!s.puffs || !close || !m.known) {
        m.last = contact;
        m.known = true;
        m.owedTime = 0.f;
        return;
    }
    if (m.owedTime < kEmitEvery) return; // m.last stays: the path since
    const f32 span = std::min(m.owedTime, 0.2f);
    m.owedTime = 0.f;
    const glm::vec3 path = moved < 6.f ? contact - m.last : glm::vec3(0.f);
    m.last = contact;

    // The rubber's own motion over the ground throws things: backward when it spins, forward when it is locked.
    const glm::vec3 ahead = glm::cross(upward, right);
    const glm::vec3 thrown = ahead * (glm::dot(velocity, ahead) - w.spin * shape.radius);
    const f32 wide = shape.width, dry = 1.f - wet;
    const f32 slides = std::max(w.slide - 2.f, 0.f);
    const f32 smoke = look.smoke * dry * std::min(slides / 4.f, 2.f) * std::min(pressed, 1.f);
    if (smoke > 0.02f) {
        puff({.kind = PuffKind::Smoke, .position = contact + upward * (0.4f * wide), .path = path, .velocity = 0.15f * velocity + 0.12f * thrown + upward * 0.5f,
              .spread = 0.5f, .radius = 0.8f * wide, .color = glm::vec3(0.72f), .opacity = std::min(0.16f + 0.1f * smoke, 0.34f) * s.opacity,
              .count = 32.f * smoke * span, .duration = span}, s.amount, m.smoke);
    }
    const f32 rolls = look.dustRolling * std::pow(std::clamp((speed - 3.f) / 15.f, 0.f, 2.f), 1.4f);
    const f32 dust = dry * (rolls + look.dustSliding * std::min(slides / 4.f, 2.f)) * std::min(pressed, 1.f);
    if (dust > 0.02f) {
        const bool falls = look.powder > 0.5f;
        puff({.kind = falls ? PuffKind::Powder : PuffKind::Dust, .position = contact + upward * (0.5f * wide), .path = path,
              .velocity = 0.25f * velocity + 0.2f * thrown + upward * (falls ? 1.4f : 0.7f), .spread = falls ? 1.1f : 0.7f, .radius = 1.1f * wide, .color = look.dust,
              .opacity = std::min(0.16f + 0.14f * dust, 0.36f) * s.opacity, .count = 45.f * std::min(dust, 3.f) * span,
              .life = glm::mix(2.6f, 1.2f, look.powder), .duration = span}, s.amount, m.dust);
    }
    const f32 stones = look.stones * (std::min(slides / 3.f, 3.f) + 0.05f * rolls);
    if (stones > 0.02f) {
        puff({.kind = PuffKind::Stones, .position = contact + upward * 0.03f, .path = path, .velocity = 0.3f * velocity + 0.35f * thrown + upward * 2.2f, .spread = 1.6f,
              .radius = 0.018f, .color = look.dust * 0.7f, .count = 40.f * stones * span, .duration = span}, s.amount, m.stones);
    }
    const f32 spray = w.surface == StepSurface::Water ? 1.f : soft ? 0.f : wet;
    if (spray > 0.f && speed > 3.f) {
        const f32 fast = std::min((speed - 3.f) / 12.f, 2.f);
        puff({.kind = PuffKind::Spray, .position = contact + upward * (0.6f * wide), .path = path, .velocity = 0.45f * velocity + upward * (0.8f + 0.9f * fast),
              .spread = 0.9f, .radius = 0.9f * wide, .color = glm::vec3(0.85f), .opacity = std::min(0.1f + 0.1f * fast, 0.3f) * s.opacity,
              .count = 34.f * spray * fast * span, .duration = span}, s.amount, m.spray);
    }
}

GroundEffects::GroundEffects(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GroundEffects::~GroundEffects() = default;

Expected<std::unique_ptr<GroundEffects>> GroundEffects::create(Renderer& renderer, const GroundEffectsDesc& desc) {
    if (desc.maxTrackPoints < 2 || desc.maxPuffs == 0)
        return makeError(ErrorCode::InvalidArgument, "GroundEffects '{}': maxTrackPoints must be at least 2 and maxPuffs 1", desc.name);
    auto impl = std::make_unique<Impl>(renderer, desc);
    if (auto r = impl->init(); !r) return Unexpected(r.error());
    return std::unique_ptr<GroundEffects>(new GroundEffects(std::move(impl)));
}

void GroundEffects::from(const Physics& physics, VehicleHandle vehicle, f32 alpha, f32 deltaTime) {
    if (!physics.valid(vehicle) || !(deltaTime > 0.f)) return;
    const BodyHandle body = physics.bodyOf(vehicle);
    if (!body.valid()) return;
    const VehicleDesc& desc = *physics.description(vehicle);
    const glm::vec3 f = std::abs(desc.forward.x) > std::abs(desc.forward.z) ? glm::vec3(std::copysign(1.f, desc.forward.x), 0.f, 0.f)
                                                                            : glm::vec3(0.f, 0.f, std::copysign(1.f, desc.forward.z));
    const BodyPose now = physics.pose(body), drawn = physics.pose(body, alpha);
    const glm::vec3 center = physics.velocity(body), spin = physics.angularVelocity(body);
    const glm::vec3 middle = physics.centerOfMass(body);
    for (u32 k = 0; k < desc.wheels.size(); ++k) {
        const glm::vec3 at = now.position + now.rotation * desc.wheels[k].position;
        impl_->wheel(settings, physics, vehicle, k, now, drawn, f, center + glm::cross(spin, at - middle), alpha, deltaTime);
    }
}

void GroundEffects::from(const Physics& physics, f32 alpha, f32 deltaTime) {
    for (const VehicleHandle v : physics.vehicles()) from(physics, v, alpha, deltaTime);
}

void GroundEffects::track(u64 id, const TrackPoint& point) { impl_->track(id & ~(1ull << 63), point); }
void GroundEffects::endTrack(u64 id) { impl_->trails.erase(id & ~(1ull << 63)); }

void GroundEffects::puff(const GroundPuff& p) {
    GroundPuff q = p;
    q.opacity *= std::max(settings.opacity, 0.f);
    impl_->puff(q, settings.amount, impl_->owed[static_cast<usize>(p.kind)]);
}

void GroundEffects::clear() {
    Impl& s = *impl_;
    s.trails.clear();
    s.cells.clear();
    s.wheels.clear();
    s.bursts.clear();
    s.counts.clear();
    for (Impl::Point& p : s.points) p = {};
    s.next = 0;
    s.pieceCount = s.listCount = 0;
    s.stats = {};
}

void GroundEffects::addPasses(FrameContext& frame, const SceneView& view, f32 deltaTime) {
    Impl& s = *impl_;
    const f32 dt = std::max(deltaTime, 0.f);
    s.time += static_cast<f64>(dt);
    ++s.frame;
    // Wheels that nobody asked about for a while are gone.
    if (s.frame % 256 == 0) std::erase_if(s.wheels, [&](const auto& w) { return s.frame - w.second.frame > 256; });
    const glm::mat4 toWorld = glm::inverse(view.view);
    s.eye = glm::vec3(toWorld[3]);
    s.seen = true;
    s.slot = frame.frameSlot;
    s.reach = std::clamp(settings.reach, 0.01f, 2.f);
    s.distance = std::max(settings.trackDistance, 1.f);
    s.grooveDistance = std::max(settings.grooveDistance, 0.f);
    Impl::Frame& f = s.frames[s.slot];
    VmaAllocator allocator = s.renderer.device().allocator();

    // -- Tracks: what has changed since this copy was last used, and the pieces in view.
    if (!f.stale.empty()) {
        auto* out = static_cast<GpuTrackPoint*>(f.points.mapped);
        for (const u32 k : f.stale) out[k] = s.points[k].gpu;
        f.stale.clear();
        vmaFlushAllocation(allocator, f.points.allocation, 0, VK_WHOLE_SIZE);
    }
    s.pieceCount = 0;
    s.stats.trackPoints = static_cast<u32>(std::min<u64>(s.next, s.points.size()));
    if (settings.tracks) {
        const glm::mat4 m = view.proj * view.view;
        const glm::vec4 rows[4] = {{m[0][0], m[1][0], m[2][0], m[3][0]}, {m[0][1], m[1][1], m[2][1], m[3][1]}, {m[0][2], m[1][2], m[2][2], m[3][2]},
                                   {m[0][3], m[1][3], m[2][3], m[3][3]}};
        glm::vec4 planes[4] = {rows[3] + rows[0], rows[3] - rows[0], rows[3] + rows[1], rows[3] - rows[1]};
        for (glm::vec4& p : planes) p /= std::max(glm::length(glm::vec3(p)), 1e-9f);
        const f32 size = static_cast<f32>(s.points.size());
        const auto fade = [&](u64 serial, const Impl::Point& p) {
            f32 a = p.gpu.strength * (1.f - smooth(0.85f, 1.f, static_cast<f32>(s.next - serial) / size));
            if (settings.trackLife > 0.f) a *= 1.f - smooth(0.4f, 1.f, static_cast<f32>(s.time - p.made) / settings.trackLife);
            return a * (1.f - smooth(0.7f, 1.f, glm::distance(p.gpu.position, s.eye) / s.distance));
        };
        auto* out = static_cast<GpuTrackPiece*>(f.pieces.mapped);
        for (u64 serial = s.next > s.points.size() ? s.next - s.points.size() : 0; serial < s.next; ++serial) {
            const Impl::Point& b = s.at(serial);
            if (!s.alive(b.previous)) continue;
            const Impl::Point& a = s.at(b.previous);
            if (a.gpu.strength + b.gpu.strength <= 0.f) continue;
            const glm::vec3 middle = 0.5f * (a.gpu.position + b.gpu.position);
            const f32 radius = 0.5f * glm::distance(a.gpu.position, b.gpu.position) + 2.f * glm::length(b.gpu.across) + s.reach;
            bool out_ = false;
            for (const glm::vec4& p : planes) out_ = out_ || glm::dot(glm::vec3(p), middle) + p.w < -radius;
            if (out_) continue;
            const f32 fa = fade(b.previous, a), fb = fade(serial, b);
            if (fa + fb <= 0.004f) continue;
            out[s.pieceCount++] = {static_cast<u32>(b.previous % s.points.size()), static_cast<u32>(serial % s.points.size()), fa, fb};
        }
        if (s.pieceCount) vmaFlushAllocation(allocator, f.pieces.allocation, 0, VK_WHOLE_SIZE);
    }
    s.stats.tracksDrawn = s.pieceCount;

    // -- Puffs: the farthest bursts first.
    const glm::vec2 blow = view.wind.vector() * std::max(view.wind.speed, 0.f);
    s.stats.puffs = 0;
    std::deque<GpuPuffBurst> alive;
    std::deque<u32> counts;
    for (usize k = 0; k < s.bursts.size(); ++k) {
        GpuPuffBurst& b = s.bursts[k];
        b.age += dt;
        if (b.age > b.life + b.duration) continue;
        b.wind = 0.6f * glm::vec3(blow.x, 0.f, blow.y); // weaker near the ground
        s.stats.puffs += s.counts[k];
        alive.push_back(b);
        counts.push_back(s.counts[k]);
    }
    s.bursts = std::move(alive);
    s.counts = std::move(counts);
    s.stats.bursts = static_cast<u32>(s.bursts.size());
    s.listCount = 0;
    if (settings.puffs && !s.bursts.empty()) {
        std::vector<std::pair<f32, u32>> order;
        const glm::vec3 look = -glm::vec3(toWorld[2]);
        for (u32 k = 0; k < s.bursts.size(); ++k) {
            const GpuPuffBurst& b = s.bursts[k];
            order.push_back({glm::dot(b.origin + 0.3f * b.velocity + b.wind * (0.5f * b.age) - s.eye, look), k});
        }
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        auto* out = static_cast<GpuPuffBurst*>(f.bursts.mapped);
        auto* list = static_cast<u32*>(f.list.mapped);
        for (u32 n = 0; n < order.size(); ++n) {
            const u32 k = order[n].second;
            out[n] = s.bursts[k];
            for (u32 i = 0; i < s.counts[k] && s.listCount < s.desc.maxPuffs; ++i) list[s.listCount++] = n << 16 | i;
        }
        vmaFlushAllocation(allocator, f.bursts.allocation, 0, VK_WHOLE_SIZE);
        vmaFlushAllocation(allocator, f.list.allocation, 0, VK_WHOLE_SIZE);
    }
}

const GroundEffectsStats& GroundEffects::stats() const { return impl_->stats; }

} // namespace iroha
