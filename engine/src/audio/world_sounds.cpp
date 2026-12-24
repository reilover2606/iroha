#include "iroha/audio/world_sounds.hpp"

#include "iroha/core/log.hpp"
#include "iroha/physics/physics.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/render/ocean.hpp"
#include "iroha/render/shallow_water.hpp"
#include "iroha/render/water_stream.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <optional>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace iroha {

namespace {

constexpr usize kLayers = 3;
constexpr f32 kSilent = 0.002f;
constexpr u32 kQuietFrames = 90;     // a silent loop is stopped after this many
constexpr f32 kFadeSeconds = 0.25f;  // of loops, as their loudness changes
constexpr usize kImpactsAtOnce = 6;  // in one frame
constexpr f32 kEverywhere = 1e5f;    // m: maxDistance of loops whose loudness is worked out here

u32 variations(NaturalSound s) { return loops(s) ? 1u : s == NaturalSound::Breaker ? 3u : 4u; }

/// Weights for three layers, equally loud together: `x` = 0, 1, 2 is the first, second, third alone.
std::array<f32, kLayers> blend(f32 x) {
    std::array<f32, kLayers> w{};
    x = std::clamp(x, 0.f, 2.f);
    const auto i = std::min(static_cast<usize>(x), kLayers - 2);
    const f32 t = (x - static_cast<f32>(i)) * glm::half_pi<f32>();
    w[i] = std::cos(t);
    w[i + 1] = std::sin(t);
    return w;
}

NaturalSound impactOf(StepSurface s) {
    switch (s) {
        case StepSurface::Stone:
        case StepSurface::Gravel: return NaturalSound::ImpactStone;
        case StepSurface::Wood: return NaturalSound::ImpactWood;
        case StepSurface::Metal: return NaturalSound::ImpactMetal;
        default: return NaturalSound::ImpactSoft;
    }
}

/// Louder without end, but never above `most`.
f32 soften(f32 x, f32 most) { return most * std::tanh(x / most); }

struct Loops {
    std::array<NaturalSound, kLayers> layers{};
    std::array<f32, kLayers> levels{}; // what they should be now
    std::array<VoiceHandle, kLayers> voices{};
    std::array<u32, kLayers> quiet{};
    std::optional<glm::vec3> position; // none: all around
    std::optional<glm::vec3> target;   // where it moves smoothly, as parts of it come and go
    f32 minDistance = 1.f, maxDistance = kEverywhere, rolloff = 1.f;
    f32 pitch = 1.f;
    std::array<f32, kLayers> pitches{1.f, 1.f, 1.f}; // of the layers, times that
    AudioBus bus = AudioBus::Ambience;
    f32 doppler = 0.f;    // water does not move, only the middle of what is heard of it
    f32 occlusion = -1.f; // >= 0: set here, not by the query
    bool seen = false;
};

/// Many noisy points heard as one: how loud they are together, and from where.
struct Chorus {
    f32 power = 0.f;
    glm::vec3 sum{0.f};
    f32 squares = 0.f;

    void add(const glm::vec3& to, f32 p) {
        power += p;
        sum += to * p;
        squares += glm::dot(to, to) * p;
    }
    /// From the listener to the middle of it.
    [[nodiscard]] glm::vec3 center() const { return power > 0.f ? sum / power : glm::vec3(0.f); }
    /// How far it is spread out around that.
    [[nodiscard]] f32 spread() const {
        const glm::vec3 c = center();
        return power > 0.f ? std::sqrt(std::max(squares / power - glm::dot(c, c), 0.f)) : 0.f;
    }
};

/// Power (amplitude squared) that arrives from a point `distance` away.
f32 arriving(f32 power, f32 distance, f32 reach) {
    const f32 t = std::min(distance / reach, 1.f);
    const f32 window = 1.f - t * t;
    return power * window * window / std::max(distance * distance, 1.f);
}

} // namespace

struct WorldSounds::Impl {
    struct Bank {
        std::vector<SoundHandle> own, given;
        bool replaced = false;
        usize last = ~usize{0};
        [[nodiscard]] const std::vector<SoundHandle>& now() const { return replaced ? given : own; }
    };
    struct Walking {
        Walker walker;
        glm::vec3 before{0.f};
        f32 covered = 0.f;  // since the last step
        f32 speed = 0.f;    // smoothed
        f32 air = 0.f;      // seconds off the ground
        f32 fall = 0.f;     // m/s downward, the last seen in the air
        bool known = false, seen = false;
        u32 absent = 0;
    };

    Audio& audio;
    const WorldSoundSettings* settings = nullptr;
    std::array<Bank, kNaturalSoundCount> banks;
    std::map<std::pair<u32, u64>, Loops> loopsBySource; // (what it is, whose)
    std::unordered_map<u32, Walking> walkers;
    std::unordered_map<u64, f32> sloshed; // body -> seconds until it may slosh again
    struct Knock {
        Impact what;
        f32 loudness = 0.f; // where it is
        f32 heard = 0.f;    // at the listener
    };
    std::vector<Knock> knocks;            // since the last update
    std::unordered_map<u64, f32> knocked; // pair of bodies -> seconds until they may be heard again
    std::minstd_rand random{20};
    f32 nextBreaker = 1.f;
    // The sea near the listener, looked up now and then.
    struct SeaPoint {
        glm::vec3 position;
        f32 power;
        bool breaking;
    };
    std::vector<SeaPoint> seaPoints;
    const void* seaOf = nullptr;
    glm::vec3 seaFrom{0.f};
    f32 seaAge = 1e9f;
    f32 breakerHeight = 0.f; // 0: no shore near
    f32 breakerEvery = 6.f;
    WorldSoundStats stats;

    explicit Impl(Audio& a) : audio(a) {}

    ~Impl() {
        for (Bank& b : banks) {
            for (const SoundHandle s : b.own) audio.destroy(s); // stops their voices
        }
        for (auto& [key, l] : loopsBySource) {
            for (const VoiceHandle v : l.voices) audio.stop(v);
        }
    }

    f32 chance() { return static_cast<f32>(random() - std::minstd_rand::min()) / static_cast<f32>(std::minstd_rand::max() - std::minstd_rand::min()); }

    SoundHandle pick(NaturalSound sound) {
        Bank& b = banks[static_cast<usize>(sound)];
        const auto& from = b.now();
        if (from.empty()) return {};
        if (loops(sound) || from.size() == 1) return from[0];
        // Any but the last one.
        const usize others = from.size() - (b.last < from.size() ? 1 : 0);
        usize i = std::min(static_cast<usize>(chance() * static_cast<f32>(others)), others - 1);
        if (b.last < from.size() && i >= b.last) ++i;
        b.last = i;
        return from[i];
    }

    /// Its loops play something else now.
    void restart(NaturalSound sound) {
        for (auto& [key, l] : loopsBySource) {
            for (usize i = 0; i < kLayers; ++i) {
                if (l.layers[i] != sound) continue;
                audio.stop(l.voices[i], kFadeSeconds);
                l.voices[i] = {};
            }
        }
    }

    [[nodiscard]] f32 reach() const { return std::max(settings->reach, 0.01f); }

    /// `loudness`: amplitude it has at 1 m; full volume is near it, the louder the farther.
    VoiceHandle once(NaturalSound sound, const glm::vec3& position, f32 loudness, f32 pitch, f32 delay = 0.f) {
        if (loudness <= kSilent) return {};
        const f32 near_ = std::max(loudness / 0.9f, 1.f);
        const f32 far_ = std::clamp(80.f * loudness, 10.f, 400.f) * reach();
        if (glm::distance(audio.listener().position, position) >= far_) return {};
        const SoundHandle what = pick(sound);
        if (!audio.valid(what)) return {}; // silenced
        return audio.play(what, {.volume = std::min(loudness, 0.9f),
                                 .pitch = pitch,
                                 .pitchVariation = 0.06f,
                                 .volumeVariation = 0.15f,
                                 .delay = delay,
                                 .position = position,
                                 .minDistance = near_,
                                 .maxDistance = std::max(far_, near_ + 1.f)});
    }

    Loops& loopsOf(u32 what, u64 whose, std::array<NaturalSound, kLayers> layers) {
        Loops& l = loopsBySource[{what, whose}];
        l.layers = layers;
        l.seen = true;
        return l;
    }

    void apply(Loops& l, bool running) {
        for (usize i = 0; i < kLayers; ++i) {
            const f32 level = l.seen && running ? l.levels[i] : 0.f;
            VoiceHandle& v = l.voices[i];
            const SoundHandle sound = pick(l.layers[i]);
            if (level > kSilent) {
                l.quiet[i] = 0;
                if (!audio.playing(v) && audio.valid(sound)) {
                    v = audio.play(sound, {.bus = l.bus,
                                           .volume = level,
                                           .pitch = l.pitch * l.pitches[i],
                                           .loop = true,
                                           .fadeIn = 2.f * kFadeSeconds,
                                           .startAt = chance() * static_cast<f32>(audio.duration(sound)),
                                           .position = l.position,
                                           .minDistance = l.minDistance,
                                           .maxDistance = l.maxDistance,
                                           .rolloff = l.rolloff,
                                           .doppler = l.doppler,
                                           .occlusion = std::max(l.occlusion, 0.f),
                                           .occludable = l.occlusion < 0.f});
                    continue;
                }
            } else if (audio.playing(v) && ++l.quiet[i] > kQuietFrames) {
                audio.stop(v);
                v = {};
            }
            if (!audio.playing(v)) continue;
            audio.setVolume(v, level > kSilent ? level : 0.f, kFadeSeconds);
            if (!l.seen) continue;
            audio.setPitch(v, l.pitch * l.pitches[i]);
            if (l.position) {
                audio.setPosition(v, *l.position);
                audio.setDistances(v, l.minDistance, l.maxDistance, l.rolloff);
            }
            if (l.occlusion >= 0.f) audio.setOcclusion(v, l.occlusion);
        }
    }

    /// Place a chorus around the listener: its loudness is worked out, the voice only pans.
    void place(Loops& l, const Chorus& c) {
        const glm::vec3 ears = audio.listener().position;
        const glm::vec3 to = ears + c.center();
        l.target = to;
        if (!l.position || glm::distance(*l.position, to) > 60.f) l.position = to;
        l.minDistance = std::max(c.spread(), 0.5f);
        l.maxDistance = kEverywhere;
        l.rolloff = 0.f;
    }

    void stepWalker(Walking& w, f32 dt) {
        const Walker& now = w.walker;
        if (!w.known) {
            w.before = now.position;
            w.known = true;
            return;
        }
        const glm::vec3 moved = now.position - w.before;
        w.before = now.position;
        const f32 along = glm::length(glm::vec2(moved.x, moved.z));
        if (along / dt > 30.f || std::abs(moved.y) / dt > 60.f) { // a teleport
            w.covered = w.speed = w.air = w.fall = 0.f;
            return;
        }
        w.speed += (along / dt - w.speed) * (1.f - std::exp(-dt / 0.12f));
        if (!now.onGround) {
            w.air += dt;
            w.fall = std::max(-moved.y / dt, 0.f);
            return;
        }
        if (w.air > 0.12f) { // it lands, on both feet
            stepAt({now.position, now.surface, std::max(w.speed, 1.4f + 0.8f * w.fall), now.weight});
            w.covered = 0.f;
        }
        w.air = w.fall = 0.f;
        if (w.speed < 0.25f) {
            w.covered = std::max(w.covered - dt, 0.f); // stands: the next walk begins with a step soon
            return;
        }
        w.covered += along;
        const f32 stride = now.stride > 0.f ? now.stride : std::clamp(0.48f + 0.2f * w.speed, 0.5f, 2.2f);
        if (w.covered >= stride) {
            w.covered = std::fmod(w.covered, stride);
            stepAt({now.position, now.surface, w.speed, now.weight});
        }
    }

    void stepAt(const Footstep& s) {
        const f32 weight = std::clamp(s.weight, 0.02f, 50.f);
        const f32 loudness = 0.32f * std::pow(std::clamp(s.speed, 0.3f, 12.f) / 1.4f, 0.75f) * std::pow(weight, 0.4f) * settings->footsteps;
        const auto sound = static_cast<NaturalSound>(static_cast<u32>(NaturalSound::StepGrass) + static_cast<u32>(s.surface));
        // Under one's own ears it is as loud as 1 m away.
        if (once(sound, s.position, loudness, std::pow(weight, -0.15f)).valid()) ++stats.steps;
    }

    void playKnock(const Knock& k) {
        const f32 pitch = std::clamp(std::pow(std::max(k.what.mass, 0.01f) / 15.f, -0.11f), 0.55f, 1.8f);
        // Both ring; the same stuff twice would only be the one, louder.
        const NaturalSound a = impactOf(k.what.a), b = impactOf(k.what.b);
        bool any = once(a, k.what.position, a == b ? k.loudness : 0.7f * k.loudness, pitch).valid();
        if (a != b) any = once(b, k.what.position, 0.7f * k.loudness, pitch).valid() || any;
        stats.impacts += any ? 1 : 0;
    }
};

WorldSounds::WorldSounds(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) { impl_->settings = &settings; }
WorldSounds::~WorldSounds() = default;

Expected<std::unique_ptr<WorldSounds>> WorldSounds::create(Audio& audio) {
    auto impl = std::make_unique<Impl>(audio);
    // Over a second of work: on a few threads.
    constexpr u32 kThreads = 4;
    std::vector<std::pair<NaturalSound, u32>> jobs;
    for (u32 i = 0; i < kNaturalSoundCount; ++i) {
        const auto s = static_cast<NaturalSound>(i);
        for (u32 v = 0; v < variations(s); ++v) jobs.emplace_back(s, v);
    }
    std::vector<SoundData> made(jobs.size());
    {
        std::array<std::future<void>, kThreads> workers;
        std::atomic<usize> next{jobs.size()}; // the loops, at the end, take longest: they go first
        for (auto& w : workers) {
            w = std::async(std::launch::async, [&] {
                for (usize i = next.fetch_sub(1); i > 0 && i <= jobs.size(); i = next.fetch_sub(1)) {
                    made[i - 1] = synthesizeSound(jobs[i - 1].first, jobs[i - 1].second);
                }
            });
        }
        for (auto& w : workers) w.get();
    }
    for (usize i = 0; i < jobs.size(); ++i) {
        auto s = audio.create(made[i], toString(jobs[i].first));
        if (!s) return Unexpected(s.error());
        impl->banks[static_cast<usize>(jobs[i].first)].own.push_back(*s);
    }
    return std::unique_ptr<WorldSounds>(new WorldSounds(std::move(impl)));
}

// -- Water ------------------------------------------------------------------------------------

void WorldSounds::from(const ShallowWater& water, const glm::mat4& transform) {
    for (const WaterSplash& s : water.splashes()) splash(s);
    std::vector<WaterNoise> points(water.noise().begin(), water.noise().end());
    const f32 area = glm::length(glm::vec3(transform[0])) * glm::length(glm::vec3(transform[2]));
    for (WaterNoise& n : points) {
        n.position = glm::vec3(transform * glm::vec4(n.position, 1.f));
        n.amount *= area;
    }
    if (!water.settings.paused && water.settings.timeScale > 0.f) flow(reinterpret_cast<std::uintptr_t>(&water), points);
}

void WorldSounds::from(const WaterStream& stream) {
    if (stream.settings.timeScale > 0.f) fall(reinterpret_cast<std::uintptr_t>(&stream), stream.landing());
}

void WorldSounds::flow(u64 id, std::span<const WaterNoise> points) {
    Impl& d = *impl_;
    const glm::vec3 ears = d.audio.listener().position;
    const f32 reach = 150.f * d.reach();
    Chorus chorus;
    f32 near_ = 0.f, all = 0.f; // m² x m/s, by how much one hears of it
    for (const WaterNoise& n : points) {
        const glm::vec3 to = n.position - ears;
        const f32 distance = glm::length(to);
        const f32 p = arriving(std::max(n.amount, 0.f), distance, reach);
        chorus.add(to, p);
        near_ += p * std::max(n.amount, 0.f);
        all += p;
    }
    if (all <= 0.f) return;
    Loops& l = d.loopsOf(0, id, {NaturalSound::Brook, NaturalSound::Rapids, NaturalSound::Waterfall});
    // 1 m²·m/s at 1 m: a brook at the feet. The loudest water heard sets the character.
    const f32 loudness = soften(0.32f * std::sqrt(chorus.power), 1.3f) * settings.water;
    const auto w = blend(0.6f * std::log10(std::max(near_ / all, 1e-3f)) + 0.6f); // 0.1: brook, 5: rapids
    // Even great rapids are no waterfall: only half of that layer.
    l.levels = {loudness * w[0], loudness * std::sqrt(w[1] * w[1] + 0.5f * w[2] * w[2]), loudness * std::sqrt(0.5f) * w[2]};
    d.place(l, chorus);
}

void WorldSounds::fall(u64 id, const WaterStreamLanding& landing) {
    Impl& d = *impl_;
    if (!landing.landing || landing.flow <= 0.f) return;
    const f32 power = 500.f * landing.flow * glm::dot(landing.velocity, landing.velocity); // W
    if (power <= 1e-3f) return;
    Loops& l = d.loopsOf(1, id, {NaturalSound::Trickle, NaturalSound::Pour, NaturalSound::Waterfall});
    // A wide sheet is heard from its nearest part.
    glm::vec3 at = landing.position;
    if (const f32 wide = glm::dot(landing.across, landing.across); wide > 0.f) {
        at += landing.across * std::clamp(glm::dot(d.audio.listener().position - at, landing.across) / wide, -1.f, 1.f);
    }
    const f32 atOneMeter = 0.13f * std::pow(power, 0.35f);
    l.position = at;
    l.minDistance = std::max(atOneMeter, 0.25f);
    l.maxDistance = std::max(std::clamp(80.f * atOneMeter, 8.f, 400.f) * d.reach(), l.minDistance + 1.f);
    l.rolloff = 1.f;
    const f32 loudness = std::min(atOneMeter / l.minDistance, 1.f) * settings.water;
    const auto w = blend(0.6f * std::log10(power) - 0.1f); // 1.5 W: a trickle, 70 W: pouring, 3 kW: a waterfall
    for (usize i = 0; i < kLayers; ++i) l.levels[i] = loudness * w[i];
}

void WorldSounds::from(const Ocean& ocean) {
    Impl& d = *impl_;
    if (ocean.settings.paused || ocean.settings.timeScale <= 0.f) return;
    const OceanStats& sea = ocean.stats();
    const glm::vec3 ears = d.audio.listener().position;
    const f32 height = std::max(sea.significantHeight, 0.f);
    const f32 reach = 400.f * d.reach();
    if (d.seaAge > 0.5f || d.seaOf != &ocean || glm::distance(ears, d.seaFrom) > 2.f) {
        d.seaAge = 0.f;
        d.seaOf = &ocean;
        d.seaFrom = ears;
        d.seaPoints.clear();
        // Rings around the listener, each standing for the area up to the next.
        constexpr u32 kAround = 24, kRings = 10;
        f32 radius = 1.5f;
        for (u32 ring = 0; ring < kRings; ++ring, radius *= 1.6f) {
            const f32 area = glm::two_pi<f32>() / static_cast<f32>(kAround) * radius * radius * 0.48f;
            for (u32 i = 0; i < kAround; ++i) {
                const f32 angle = glm::two_pi<f32>() * (static_cast<f32>(i) + 0.5f * static_cast<f32>(ring % 2)) / static_cast<f32>(kAround);
                const glm::vec3 at(ears.x + radius * std::cos(angle), ocean.level(), ears.z + radius * std::sin(angle));
                const auto shore = ocean.hasSeabed() ? ocean.shoreAt({at.x, at.z}) : std::nullopt;
                if (shore && (!shore->reached || shore->depth <= 0.f)) continue;
                // Waves break where the water is hardly deeper than they are high.
                const f32 breaks = shore ? 1.f - glm::smoothstep(0.8f, 2.f, shore->depth / std::max(sea.shoreWaveHeight, 0.05f)) : 0.f;
                if (breaks > 0.05f) d.seaPoints.push_back({at, 0.05f * std::min(sea.shoreWaveHeight, 3.f) * breaks * area, true});
                // The open sea: whitecaps come with the wind.
                const f32 deep = shore ? glm::smoothstep(0.3f, 3.f, shore->depth) : 1.f;
                d.seaPoints.push_back({at, 0.0012f * std::min(height, 8.f) * deep * area, false});
            }
        }
    }
    Chorus surf, open;
    f32 nearest = 1e9f;
    for (const Impl::SeaPoint& p : d.seaPoints) {
        const glm::vec3 to = p.position - ears;
        const f32 distance = glm::length(to);
        (p.breaking ? surf : open).add(to, arriving(p.power, distance, reach));
        if (p.breaking) nearest = std::min(nearest, distance);
    }
    const u64 id = reinterpret_cast<std::uintptr_t>(&ocean);
    if (surf.power > 0.f) {
        Loops& l = d.loopsOf(2, id, {NaturalSound::Surf, NaturalSound::Surf, NaturalSound::Surf});
        l.levels = {soften(0.9f * std::sqrt(surf.power), 1.1f) * settings.sea, 0.f, 0.f};
        d.place(l, surf);
    }
    if (open.power > 0.f) {
        Loops& l = d.loopsOf(3, id, {NaturalSound::OpenSea, NaturalSound::OpenSea, NaturalSound::OpenSea});
        l.levels = {soften(1.3f * std::sqrt(open.power), 1.f) * settings.sea, 0.f, 0.f};
        d.place(l, open);
    }
    if (nearest < 80.f * d.reach()) {
        d.breakerHeight = std::clamp(sea.shoreWaveHeight, 0.05f, 4.f);
        d.breakerEvery = std::clamp(sea.peakPeriod, 2.f, 12.f);
    }
}

void WorldSounds::splash(const WaterSplash& s) {
    Impl& d = *impl_;
    if (settings.splashes <= 0.f) return;
    const f32 speed = glm::length(s.velocity);
    const f32 pitch = std::clamp(std::pow(0.15f / std::max(s.radius, 0.005f), 0.12f), 0.75f, 1.35f);
    switch (s.kind) {
        case WaterSplash::Kind::Entry: {
            const f32 moved = s.radius * s.radius * speed; // about the water it pushes aside, m³/s
            const f32 loudness = std::min(1.1f * std::pow(moved, 0.3f), 1.8f) * settings.splashes;
            const NaturalSound sound = moved < 0.008f  ? NaturalSound::SplashSmall
                                       : moved < 0.15f ? NaturalSound::SplashMedium
                                                       : NaturalSound::SplashLarge;
            if (d.once(sound, s.position, loudness, pitch).valid()) ++d.stats.splashes;
            break;
        }
        case WaterSplash::Kind::Wade: {
            // They come many times a second: one slosh a stride.
            const u64 body = s.body;
            if (d.sloshed.contains(body)) break;
            const f32 loudness = std::min(0.55f * std::sqrt(s.radius) * speed, 0.9f) * settings.splashes;
            if (d.once(NaturalSound::Slosh, s.position, loudness, pitch).valid()) {
                ++d.stats.splashes;
                d.sloshed[body] = std::clamp(0.65f / std::sqrt(std::max(speed, 0.2f)), 0.25f, 0.8f) * (0.85f + 0.3f * d.chance());
            }
            break;
        }
        case WaterSplash::Kind::Exit:
            if (d.once(NaturalSound::Drip, s.position, std::min(0.6f * std::sqrt(s.radius), 0.6f) * settings.splashes, 1.f).valid()) ++d.stats.splashes;
            break;
        case WaterSplash::Kind::Pour: break; // the stream's own loop
    }
}

// -- Wind -------------------------------------------------------------------------------------

void WorldSounds::wind(const Wind& wind, f32 time) {
    Impl& d = *impl_;
    const glm::vec3 ears = d.audio.listener().position;
    d.stats.gust = windAt(wind, {ears.x, ears.z}, time).gust;
    const f32 speed = std::max(wind.speed, 0.f) * std::sqrt(d.stats.gust); // the push goes with the square
    Loops& l = d.loopsOf(4, 0, {NaturalSound::Wind, NaturalSound::WindHowl, NaturalSound::Leaves});
    const f32 blow = std::pow(speed / 13.f, 1.6f);
    const f32 howl = glm::smoothstep(8.f, 22.f, speed);
    const f32 rustle = std::max(settings.leaves, 0.f) * std::pow(std::min(speed, 20.f) / 9.f, 1.3f) * glm::smoothstep(0.5f, 2.5f, speed);
    l.levels = {soften(0.7f * blow, 1.3f) * settings.wind, 0.6f * howl * settings.wind, soften(0.6f * rustle, 1.1f) * settings.wind};
    l.pitch = std::clamp(0.88f + 0.018f * speed, 0.85f, 1.25f);
    l.occlusion = std::clamp(settings.shelter, 0.f, 1.f);
    // A door keeps out more than its dullness.
    for (f32& level : l.levels) level *= 1.f - 0.6f * l.occlusion;
}

// -- Footsteps --------------------------------------------------------------------------------

void WorldSounds::walk(u32 id, const Walker& walker) {
    Impl::Walking& w = impl_->walkers[id];
    w.walker = walker;
    w.seen = true;
}

void WorldSounds::step(const Footstep& step) { impl_->stepAt(step); }

// -- Vehicles ---------------------------------------------------------------------------------

void WorldSounds::drive(u32 id, const Driving& driving) {
    Impl& d = *impl_;
    const f32 size = std::clamp(driving.size, 0.05f, 20.f), loud = std::pow(size, 0.25f);
    const auto place = [&](Loops& l, f32 reach) {
        l.position = driving.position;
        l.bus = AudioBus::Effects;
        l.doppler = 1.f;
        l.minDistance = 2.5f * std::cbrt(size);
        l.maxDistance = std::max(reach * loud * d.reach(), l.minDistance + 1.f);
    };
    if (driving.rpm > 0.f) {
        Loops& l = d.loopsOf(5, id, {NaturalSound::EngineIdle, NaturalSound::EngineCoast, NaturalSound::EnginePull});
        place(l, 250.f);
        // Large engines turn slowly by themselves: only their voice is a little deeper.
        l.pitch = std::pow(size, -0.08f);
        const f32 rpm = std::max(driving.rpm, 100.f), throttle = std::clamp(driving.throttle, 0.f, 1.f);
        l.pitches = {rpm / 1000.f, rpm / 3000.f, rpm / 3000.f};
        const f32 fast = std::clamp((rpm - 1100.f) / 1300.f, 0.f, 1.f) * glm::half_pi<f32>();
        const f32 pull = std::sqrt(throttle) * glm::half_pi<f32>();
        const f32 level = loud * std::min(0.2f + 0.3f * throttle + 0.09f * rpm / 1000.f, 1.f) * settings.engines;
        l.levels = {level * std::cos(fast), 0.7f * level * std::sin(fast) * std::cos(pull), level * std::sin(fast) * std::sin(pull)};
    }
    const f32 speed = std::abs(driving.speed), slide = std::max(driving.slide, 0.f), touches = std::clamp(driving.onGround, 0.f, 1.f);
    if (touches > 0.f && speed + slide > 0.3f) {
        Loops& l = d.loopsOf(6, id, {NaturalSound::TireRoll, NaturalSound::TireCrunch, NaturalSound::TireSqueal});
        place(l, 120.f);
        const bool hard = driving.surface == StepSurface::Stone || driving.surface == StepSurface::Wood || driving.surface == StepSurface::Metal;
        const f32 crunch = driving.surface == StepSurface::Gravel ? 1.f : driving.surface == StepSurface::Grass ? 0.35f : hard ? 0.f : 0.6f;
        const f32 level = loud * std::sqrt(touches) * settings.tires;
        const f32 rolling = std::min(speed / 30.f, 1.3f), sliding = std::clamp((slide - 1.5f) / 5.f, 0.f, 1.f);
        l.pitches = {std::clamp(0.6f + speed / 50.f, 0.6f, 1.6f), std::clamp(0.7f + (speed + slide) / 50.f, 0.7f, 1.5f), std::clamp(0.88f + slide / 60.f, 0.88f, 1.2f)};
        l.levels = {0.5f * level * rolling, crunch * level * std::min(0.75f * std::sqrt(speed / 15.f) + 0.5f * sliding, 1.f), hard ? 0.5f * level * std::sqrt(sliding) : 0.f};
    }
}

void WorldSounds::drive(u32 id, const Physics& physics, VehicleHandle vehicle, f32 alpha) {
    if (!physics.valid(vehicle)) return;
    const BodyHandle body = physics.bodyOf(vehicle);
    const VehicleState s = physics.state(vehicle);
    const BodyPose pose = physics.pose(body, alpha);
    const u32 count = physics.wheelCount(vehicle);
    glm::vec3 middle(0.f);
    f32 most = -1.f;
    Driving now{.rpm = s.rpm, .throttle = s.throttle, .speed = s.speed, .slide = s.slide, .onGround = static_cast<f32>(s.wheelsOnGround) / static_cast<f32>(count)};
    for (u32 k = 0; k < count; ++k) {
        const WheelState w = physics.wheel(vehicle, k, alpha);
        middle += w.pose.position / static_cast<f32>(count);
        if (w.onGround && w.load > most) {
            most = w.load;
            now.surface = w.surface;
        }
    }
    now.position = pose.position + pose.rotation * middle;
    now.size = physics.mass(body) / 1300.f;
    drive(id, now);
}

// -- Knocks -----------------------------------------------------------------------------------

void WorldSounds::impact(const Impact& impact) {
    Impl& d = *impl_;
    constexpr f32 kSoftest = 0.25f; // m/s: below, things settle rather than knock
    if (!(impact.speed > kSoftest) || !(impact.mass > 0.f) || settings.impacts <= 0.f || d.knocks.size() >= 1024) return;
    // By the energy: a crate of 20 kg from 1 m is about as loud as a slammed door.
    const f32 speed = impact.speed - kSoftest;
    const f32 loudness = soften(0.17f * std::pow(impact.mass * speed * speed, 0.32f), 2.2f) * settings.impacts;
    const f32 distance = glm::distance(d.audio.listener().position, impact.position);
    d.knocks.push_back({impact, loudness, loudness / std::max(distance, 1.f)});
}

void WorldSounds::from(const Physics& physics) {
    Impl& d = *impl_;
    for (const Contact& c : physics.contacts()) {
        if (!c.began || c.sensor || physics.characterOf(c.a).valid() || physics.characterOf(c.b).valid()) continue;
        const u64 pair = static_cast<u64>(c.a.index) << 32 | c.b.index;
        if (d.knocked.contains(pair)) continue; // it rattles
        const usize before = d.knocks.size();
        impact({.position = c.position, .speed = c.speed, .mass = c.mass, .a = c.surfaceA, .b = c.surfaceB});
        if (d.knocks.size() > before) d.knocked[pair] = 0.08f;
    }
}

// -- Frame ------------------------------------------------------------------------------------

void WorldSounds::update(f32 deltaTime) {
    Impl& d = *impl_;
    const f32 dt = std::max(deltaTime, 0.f);
    d.stats.loops = 0;
    for (auto it = d.loopsBySource.begin(); it != d.loopsBySource.end();) {
        Loops& l = it->second;
        if (l.target) l.position = glm::mix(*l.position, *l.target, 1.f - std::exp(-dt / 0.15f));
        d.apply(l, dt > 0.f);
        const auto playing = static_cast<u32>(std::ranges::count_if(l.voices, [&](VoiceHandle v) { return d.audio.playing(v); }));
        d.stats.loops += playing;
        const bool over = !l.seen && playing == 0;
        l.seen = false;
        it = over ? d.loopsBySource.erase(it) : std::next(it);
    }
    if (dt <= 0.f) return;
    const usize most = std::min(d.knocks.size(), kImpactsAtOnce);
    std::ranges::partial_sort(d.knocks, d.knocks.begin() + static_cast<std::ptrdiff_t>(most), std::ranges::greater{}, &Impl::Knock::heard);
    for (usize i = 0; i < most; ++i) d.playKnock(d.knocks[i]);
    d.knocks.clear();
    std::erase_if(d.knocked, [&](auto& k) { return (k.second -= dt) <= 0.f; });
    for (auto it = d.walkers.begin(); it != d.walkers.end();) {
        Impl::Walking& w = it->second;
        if (w.seen) d.stepWalker(w, dt);
        w.absent = w.seen ? 0 : w.absent + 1;
        w.seen = false;
        it = w.absent > 2 ? d.walkers.erase(it) : std::next(it);
    }
    std::erase_if(d.sloshed, [&](auto& s) { return (s.second -= dt) <= 0.f; });
    d.seaAge += dt;
    // Waves break one by one somewhere along the shore.
    if (d.breakerHeight > 0.f && (d.nextBreaker -= dt) <= 0.f) {
        d.nextBreaker = d.breakerEvery * (0.35f + 0.6f * d.chance());
        const glm::vec3 ears = d.audio.listener().position;
        std::vector<const Impl::SeaPoint*> near_;
        for (const Impl::SeaPoint& p : d.seaPoints) {
            if (p.breaking && glm::distance(p.position, ears) < 60.f) near_.push_back(&p);
        }
        if (!near_.empty()) {
            const Impl::SeaPoint& p = *near_[std::min(static_cast<usize>(d.chance() * static_cast<f32>(near_.size())), near_.size() - 1)];
            const f32 loudness = 1.5f * std::sqrt(d.breakerHeight) * settings.sea;
            if (d.once(NaturalSound::Breaker, p.position, loudness, std::clamp(1.15f - 0.12f * d.breakerHeight, 0.7f, 1.15f)).valid()) ++d.stats.breakers;
        }
    }
    d.breakerHeight = 0.f; // until the ocean says so again
}

void WorldSounds::clear() {
    Impl& d = *impl_;
    for (auto& [key, l] : d.loopsBySource) {
        for (const VoiceHandle v : l.voices) d.audio.stop(v, kFadeSeconds);
    }
    d.loopsBySource.clear();
    d.walkers.clear();
    d.sloshed.clear();
    d.knocks.clear();
    d.knocked.clear();
    d.stats.loops = 0;
}

void WorldSounds::setSounds(NaturalSound sound, std::span<const SoundHandle> sounds) {
    Impl::Bank& b = impl_->banks[static_cast<usize>(sound)];
    b.given.assign(sounds.begin(), sounds.end());
    b.replaced = true;
    b.last = ~usize{0};
    impl_->restart(sound);
}

void WorldSounds::resetSounds(NaturalSound sound) {
    Impl::Bank& b = impl_->banks[static_cast<usize>(sound)];
    b.given.clear();
    b.replaced = false;
    b.last = ~usize{0};
    impl_->restart(sound);
}

std::span<const SoundHandle> WorldSounds::sounds(NaturalSound sound) const { return impl_->banks[static_cast<usize>(sound)].now(); }

const WorldSoundStats& WorldSounds::stats() const { return impl_->stats; }

} // namespace iroha
