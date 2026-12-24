#include "sound_demo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <numbers>
#include <random>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace sandbox {

using namespace iroha;

namespace {

constexpr u32 kRate = 48000;
constexpr f64 kTau = 2.0 * std::numbers::pi;

SoundData silence(f64 seconds, u32 channels = 1, u32 rate = kRate) {
    SoundData d;
    d.channels = channels;
    d.sampleRate = rate;
    d.samples.resize(static_cast<usize>(seconds * rate + 0.5) * channels);
    return d;
}

SoundData sine(f64 frequency, f64 seconds, f32 amplitude, u32 rate = kRate) {
    SoundData d = silence(seconds, 1, rate);
    for (usize i = 0; i < d.samples.size(); ++i) {
        d.samples[i] = amplitude * static_cast<f32>(std::sin(kTau * frequency * static_cast<f64>(i) / rate));
    }
    return d;
}

/// Mix `seconds` in 10 ms steps with an update after each, like frames do.
std::vector<f32> run(Audio& audio, f64 seconds) {
    const usize step = audio.stats().sampleRate / 100;
    const auto steps = static_cast<usize>(seconds * 100.0 + 0.5);
    std::vector<f32> out(steps * step * 2);
    for (usize i = 0; i < steps; ++i) {
        audio.mix(std::span(out).subspan(i * step * 2, step * 2));
        audio.update(0.01);
    }
    return out;
}

struct Level {
    f32 left = 0.f, right = 0.f; // RMS
    f32 peak = 0.f;
    f32 jump = 0.f; // largest step from one sample to the next, to find clicks
    f32 frequency = 0.f; // left ear, from its zero crossings
};

Level measure(std::span<const f32> s, f64 from = 0.0, f64 to = 1e9) {
    const usize frames = s.size() / 2;
    const usize a = std::min(static_cast<usize>(from * kRate), frames);
    const usize b = std::min(static_cast<usize>(std::min(to, 1e6) * kRate), frames);
    Level l;
    f64 left = 0.0, right = 0.0;
    usize rising = 0;
    for (usize i = a; i < b; ++i) {
        left += static_cast<f64>(s[i * 2]) * s[i * 2];
        right += static_cast<f64>(s[i * 2 + 1]) * s[i * 2 + 1];
        l.peak = std::max({l.peak, std::abs(s[i * 2]), std::abs(s[i * 2 + 1])});
        if (i > a) {
            l.jump = std::max(l.jump, std::abs(s[i * 2] - s[i * 2 - 2]));
            rising += s[i * 2 - 2] < 0.f && s[i * 2] >= 0.f ? 1 : 0;
        }
    }
    const f64 n = std::max<f64>(static_cast<f64>(b - a), 1.0);
    l.left = static_cast<f32>(std::sqrt(left / n));
    l.right = static_cast<f32>(std::sqrt(right / n));
    l.frequency = static_cast<f32>(static_cast<f64>(rising) * kRate / n);
    return l;
}

bool close(f32 a, f32 b, f32 tolerance) { return std::abs(a - b) <= tolerance; }

} // namespace

SoundData makeChime(f32 frequency) {
    SoundData d = silence(1.8);
    // Partials of a struck bar: not multiples of each other, the high ones die first.
    constexpr f64 kPartials[][3] = {{1.0, 0.30, 2.5}, {2.76, 0.14, 4.5}, {5.40, 0.07, 9.0}};
    for (usize i = 0; i < d.samples.size(); ++i) {
        const f64 t = static_cast<f64>(i) / kRate;
        f64 v = 0.0;
        for (const auto& p : kPartials) v += p[1] * std::exp(-t * p[2]) * std::sin(kTau * frequency * p[0] * t);
        const f64 ends = std::min({1.0, t / 0.002, (1.8 - t) / 0.05});
        d.samples[i] = static_cast<f32>(v * ends);
    }
    return d;
}

SoundData makeHum() {
    SoundData d = silence(2.0);
    for (usize i = 0; i < d.samples.size(); ++i) {
        const f64 t = static_cast<f64>(i) / kRate;
        // Whole periods in two seconds.
        const f64 wobble = 1.0 + 0.25 * std::sin(kTau * 3.0 * t);
        f64 v = 0.0;
        for (int h = 1; h <= 7; ++h) v += std::sin(kTau * 70.0 * h * t) / (h * (h % 2 ? 1.0 : 2.0));
        d.samples[i] = static_cast<f32>(0.16 * v * wobble);
    }
    return d;
}

SoundData makeNoise() {
    constexpr f64 kLength = 4.0, kOverlap = 0.5;
    std::minstd_rand random(7);
    std::uniform_real_distribution<f32> white(-1.f, 1.f);
    SoundData raw = silence(kLength + kOverlap);
    f32 low = 0.f;
    for (f32& s : raw.samples) {
        low += (white(random) - low) * 0.08f;
        s = low * 1.2f;
    }
    // Fade the end into the start.
    SoundData d = silence(kLength);
    const auto overlap = static_cast<usize>(kOverlap * kRate);
    for (usize i = 0; i < d.samples.size(); ++i) {
        d.samples[i] = raw.samples[i];
        if (i < overlap) {
            const f32 t = static_cast<f32>(i) / static_cast<f32>(overlap);
            d.samples[i] = raw.samples[i] * std::sqrt(t) + raw.samples[d.samples.size() + i] * std::sqrt(1.f - t);
        }
    }
    return d;
}

SoundData makeMusic() {
    constexpr f64 kChords[4][3] = {{220.0, 261.63, 329.63}, {174.61, 220.0, 261.63}, {196.0, 246.94, 293.66}, {164.81, 207.65, 246.94}};
    SoundData d = silence(8.0, 2);
    for (usize i = 0; i < d.frames(); ++i) {
        const f64 t = static_cast<f64>(i) / kRate;
        const f64 in = std::fmod(t, 2.0);
        const f64 envelope = std::min({1.0, in / 0.3, (2.0 - in) / 0.5});
        for (usize c = 0; c < 2; ++c) {
            f64 v = 0.0;
            for (const f64 note : kChords[static_cast<usize>(t / 2.0)]) {
                const f64 f = note * (c == 0 ? 0.999 : 1.001);
                v += std::sin(kTau * f * t) + 0.3 * std::sin(kTau * 2.0 * f * t);
            }
            d.samples[i * 2 + c] = static_cast<f32>(0.06 * v * envelope);
        }
    }
    return d;
}

bool writeWav(const std::filesystem::path& path, const SoundData& data) {
    std::ofstream f(path, std::ios::binary);
    const auto put = [&](u32 v, u32 bytes) {
        for (u32 i = 0; i < bytes; ++i) f.put(static_cast<char>((v >> (8 * i)) & 0xffu));
    };
    const auto bytes = static_cast<u32>(data.samples.size() * 2);
    f << "RIFF";
    put(36 + bytes, 4);
    f << "WAVEfmt ";
    put(16, 4);
    put(1, 2);
    put(data.channels, 2);
    put(data.sampleRate, 4);
    put(data.sampleRate * data.channels * 2, 4);
    put(data.channels * 2, 2);
    put(16, 2);
    f << "data";
    put(bytes, 4);
    for (const f32 s : data.samples) put(static_cast<u32>(static_cast<i32>(std::lround(std::clamp(s, -1.f, 1.f) * 32767.f))) & 0xffffu, 2);
    f.flush();
    return f.good();
}

/// Mix `seconds` in 10 ms steps, with `frame(time)` before each and the world sounds' update after it.
template <class Frame>
static std::vector<f32> live(Audio& audio, WorldSounds& world, f64 seconds, Frame&& frame) {
    std::vector<f32> out;
    const auto steps = static_cast<int>(seconds * 100.0 + 0.5);
    for (int i = 0; i < steps; ++i) {
        frame(static_cast<f32>(i) / 100.f);
        world.update(0.01f);
        const auto part = run(audio, 0.01);
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

/// The engine's own sounds: how they are made, and when and how loud they play.
template <class Check>
static void testWorldSounds(Audio& a, Check&& check) {
    bool sane = true, seamless = true;
    for (u32 i = 0; i < kNaturalSoundCount; ++i) {
        const auto kind = static_cast<NaturalSound>(i);
        const SoundData d = synthesizeSound(kind, 1);
        const usize c = d.channels, n = d.samples.size();
        f32 peak = 0.f, jump = 0.f;
        for (usize k = 0; k < n; ++k) {
            sane = sane && std::isfinite(d.samples[k]);
            peak = std::max(peak, std::abs(d.samples[k]));
            if (k >= c) jump = std::max(jump, std::abs(d.samples[k] - d.samples[k - c]));
        }
        sane = sane && peak > 0.3f && peak <= 1.f && d.duration() > 0.3;
        // From the end to the start it steps no further than within.
        for (usize k = 0; k < c; ++k) seamless = seamless && std::abs(d.samples[k] - d.samples[n - c + k]) <= (loops(kind) ? jump : 0.01f);
    }
    check(sane, "every built-in sound is finite, audible and in range");
    check(seamless, "loops without a seam, the others from silence to silence");
    check(synthesizeSound(NaturalSound::StepGravel, 2).samples == synthesizeSound(NaturalSound::StepGravel, 2).samples &&
              synthesizeSound(NaturalSound::StepGravel, 2).samples != synthesizeSound(NaturalSound::StepGravel, 3).samples,
          "the same for the same variation, others for others");

    a.setAirAbsorption(0.f);
    auto made = WorldSounds::create(a);
    check(made.has_value(), "world sounds");
    if (!made) return;
    WorldSounds& w = **made;
    const auto nothing = [](f32) {};
    const auto quiet = [&] {
        w.clear();
        a.stopAll();
        live(a, w, 0.4, nothing);
    };

    // -- Splashes.
    const auto splash = [&](f32 radius, f32 speed, glm::vec3 at) {
        w.splash({.position = at, .velocity = {0.f, -speed, 0.f}, .radius = radius});
        const Level l = measure(live(a, w, 1.0, nothing));
        quiet();
        return l;
    };
    const Level pebble = splash(0.02f, 3.f, {0.f, 0.f, -2.f}), person = splash(0.25f, 5.f, {0.f, 0.f, -2.f}), beside = splash(0.25f, 5.f, {4.f, 0.f, 0.f});
    check(pebble.left > 1e-4f && person.left > 3.f * pebble.left, "a person splashes louder than a pebble");
    check(beside.right > 2.f * beside.left, "from where it is");
    check(w.stats().splashes == 3, "one sound for each splash");
    for (int i = 0; i < 15; ++i) {
        w.splash({.kind = WaterSplash::Kind::Wade, .position = {0.f, 0.f, -1.f}, .velocity = {1.5f, 0.f, 0.f}, .radius = 0.2f, .body = 7});
        live(a, w, 0.07, nothing);
    }
    check(w.stats().splashes >= 5 && w.stats().splashes <= 7, "wading sloshes about twice a second, not fifteen times");
    quiet();

    // -- Falling water.
    const WaterStreamLanding tap{.landing = true, .position = {0.f, 0.f, -2.f}, .velocity = {0.f, -4.f, 0.f}, .radius = 0.006f, .flow = 2e-4f};
    const WaterStreamLanding cliff{.landing = true, .position = {0.f, 0.f, -2.f}, .velocity = {0.f, -8.f, 0.f}, .radius = 3.f, .across = {3.f, 0.f, 0.f}, .flow = 1.f};
    const auto falling = [&](WaterStreamLanding l, glm::vec3 at) {
        l.position = at;
        const auto out = live(a, w, 2.0, [&](f32) { w.fall(1, l); });
        const Level level = measure(out, 1.0);
        quiet();
        return level;
    };
    const Level small = falling(tap, {0.f, 0.f, -2.f}), great = falling(cliff, {0.f, 0.f, -2.f}), distant = falling(cliff, {0.f, 0.f, -30.f});
    check(small.left > 1e-3f && great.left > 4.f * small.left, "a waterfall is louder than a tap");
    check(distant.left < 0.35f * great.left && distant.left > 1e-3f, "and heard from afar, quieter");
    check(falling(tap, {0.f, 0.f, -40.f}).peak == 0.f, "a tap is not");
    const Level along = falling(cliff, {2.5f, 0.f, -2.f});
    check(close(along.left / along.right, 1.f, 0.05f), "a wide fall is heard from its nearest part");
    live(a, w, 1.0, [&](f32) { w.fall(1, tap); });
    check(w.stats().loops >= 1, "it plays");
    const auto off = live(a, w, 2.5, nothing);
    check(measure(off, 2.0).peak < 1e-4f && w.stats().loops == 0, "turned off, it fades and stops");
    check(measure(off).jump < 0.3f, "without a click");
    live(a, w, 1.0, [&](f32) { w.fall(1, tap); });
    for (int i = 0; i < 100; ++i) {
        w.fall(1, tap);
        w.update(0.f);
        run(a, 0.01);
    }
    check(measure(run(a, 0.1)).peak < 2e-3f, "silent while time stands still");
    quiet();

    // -- A river.
    const auto river = [&](f32 amount, glm::vec3 offset) {
        std::vector<WaterNoise> points;
        for (int i = -10; i <= 10; ++i) points.push_back({.position = offset + glm::vec3(0.f, 0.f, 2.f * static_cast<f32>(i)), .amount = amount});
        const Level l = measure(live(a, w, 2.0, [&](f32) { w.flow(5, points); }), 1.0);
        quiet();
        return l;
    };
    const Level right = river(1.f, {6.f, 0.f, 0.f}), inside = river(1.f, {0.f, -1.f, 0.f}), wild = river(30.f, {6.f, 0.f, 0.f});
    check(right.right > 1.5f * right.left, "a river on the right");
    check(close(inside.left / inside.right, 1.f, 0.15f) && inside.left > right.left, "all around when one stands in it, and louder");
    check(wild.right > 2.f * right.right && wild.peak < 1.f, "louder where it is wild");
    check(river(1.f, {400.f, 0.f, 0.f}).peak == 0.f, "not heard from far away");

    // -- Wind.
    const auto blow = [&](f32 speed) {
        const Wind wind{.speed = speed, .gustStrength = 0.f};
        const Level l = measure(live(a, w, 2.5, [&](f32 t) { w.wind(wind, t); }), 1.0);
        quiet();
        return l;
    };
    const f32 breeze = blow(3.f).left, gale = blow(18.f).left;
    check(breeze > 1e-3f && gale > 5.f * breeze, "a gale is louder than a breeze");
    check(blow(0.f).peak < 1e-4f, "no wind, no sound");
    w.settings.shelter = 1.f;
    check(blow(18.f).left < 0.2f * gale, "indoors it is outside");
    w.settings.shelter = 0.f;
    w.settings.leaves = 1.f;
    check(blow(3.f).left > 1.5f * breeze, "leaves rustle");
    w.settings.leaves = 0.f;
    f32 calmest = 9.f, strongest = 0.f, mean = 0.f, turned = 0.f;
    const Wind gusty{.speed = 8.f, .direction = 30.f};
    for (int i = 0; i < 2000; ++i) {
        const WindSample s = windAt(gusty, {3.f, 5.f}, static_cast<f32>(i) * 0.1f);
        calmest = std::min(calmest, s.gust);
        strongest = std::max(strongest, s.gust);
        mean += s.gust / 2000.f;
        turned = std::max(turned, std::acos(std::min(glm::dot(s.direction, gusty.vector()), 1.f)));
        if (std::abs(glm::length(s.direction) - 1.f) > 1e-4f) strongest = 99.f;
    }
    check(calmest > 0.2f && calmest < 0.85f && strongest > 1.15f && strongest < 2.f && close(mean, 1.f, 0.1f), "gusts around the mean wind");
    check(turned > 0.02f && turned < 0.8f, "that turn it a little");

    // -- Footsteps.
    const auto steps = [&] { return w.stats().steps; };
    u32 before = steps();
    live(a, w, 10.0, [&](f32 t) { w.walk(0, {.position = {1.4f * t, -1.7f, 0.f}, .surface = StepSurface::Gravel}); });
    check(steps() - before >= 16 && steps() - before <= 19, "a walk of 14 m takes some 18 steps");
    quiet();
    before = steps();
    live(a, w, 1.0, [&](f32) { w.walk(0, {.position = {0.f, -1.7f, 0.f}}); });
    live(a, w, 1.0, [&](f32) { w.walk(0, {.position = {50.f, -1.7f, 0.f}}); });
    check(steps() == before, "none while standing, or for a teleport");
    a.setListener({.position = {50.f, 0.f, 0.f}});
    live(a, w, 0.6, [&](f32 t) { w.walk(0, {.position = {50.f, -1.7f + 3.f * t - 4.9f * t * t, 0.f}, .onGround = false}); });
    live(a, w, 0.3, [&](f32) { w.walk(0, {.position = {50.f, -1.7f, 0.f}}); });
    check(steps() == before + 1, "a jump lands");
    a.setListener({});
    quiet();
    const auto stepLevel = [&](f32 speed) {
        f32 sum = 0.f;
        for (int i = 0; i < 6; ++i) {
            w.step({.position = {0.f, -1.7f, 0.f}, .surface = StepSurface::Stone, .speed = speed});
            sum += measure(live(a, w, 0.5, nothing)).left;
        }
        return sum;
    };
    check(stepLevel(5.f) > 1.6f * stepLevel(1.4f), "running is louder than walking");

    // -- Knocks.
    const auto knock = [&](f32 mass, f32 speed, StepSurface of, glm::vec3 at) {
        w.impact({.position = at, .speed = speed, .mass = mass, .a = of, .b = of});
        const Level l = measure(live(a, w, 1.0, nothing));
        quiet();
        return l;
    };
    const Level crash = knock(50.f, 6.f, StepSurface::Wood, {0.f, 0.f, -2.f}), tick = knock(0.5f, 1.f, StepSurface::Wood, {0.f, 0.f, -2.f});
    check(tick.left > 1e-4f && crash.left > 3.f * tick.left, "a heavy crate lands louder than a small one");
    check(knock(50.f, 0.1f, StepSurface::Wood, {0.f, 0.f, -2.f}).peak == 0.f, "one put down gently makes no sound");
    before = w.stats().impacts;
    for (int i = 0; i < 200; ++i) w.impact({.position = {0.f, 0.f, -3.f}, .speed = 2.f, .mass = 5.f});
    const Level many = measure(live(a, w, 0.5, nothing));
    check(w.stats().impacts - before == 6 && many.peak < 1.f, "of two hundred at once six are heard");
    quiet();
    if (auto physics = Physics::create({.threads = 0})) {
        Physics& p = **physics;
        (void)p.createBody({.shapes = {PhysicsShape::box({5.f, 0.5f, 5.f})}, .position = {0.f, -2.f, 0.f}, .surface = StepSurface::Stone});
        (void)p.createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box(glm::vec3(0.2f))}, .position = {0.f, -0.8f, -2.f}, .bounce = 0.f, .surface = StepSurface::Metal});
        before = w.stats().impacts;
        for (int i = 0; i < 120; ++i) {
            p.step(1.f / 60.f);
            w.from(p);
            live(a, w, 1.0 / 60.0, nothing);
        }
        check(w.stats().impacts - before >= 1 && w.stats().impacts - before <= 3, "a box that falls is heard as it lands, then lies still");
    }
    quiet();

    // -- Vehicles.
    const auto drive = [&](Driving v, glm::vec3 at) {
        v.position = at;
        const auto out = live(a, w, 1.6, [&](f32) { w.drive(3, v); });
        const Level l = measure(out, 0.8);
        quiet();
        return l;
    };
    const glm::vec3 there(0.f, 0.f, -4.f);
    const Level idle = drive({.rpm = 900.f}, there), full = drive({.rpm = 5000.f, .throttle = 1.f}, there), coast = drive({.rpm = 5000.f}, there);
    check(idle.left > 2e-3f && full.left > 2.f * idle.left && full.left > 1.2f * coast.left, "an engine: idling, coasting and pulling, each louder than the last");
    check(drive({.rpm = 0.f}, there).peak < 1e-5f, "turned off it is silent");
    check(drive({.rpm = 5000.f, .throttle = 1.f}, {0.f, 0.f, -40.f}).left < 0.3f * full.left, "quieter from afar");
    check(drive({.rpm = 2000.f, .size = 6.f}, there).left > 1.2f * drive({.rpm = 2000.f, .size = 0.3f}, there).left, "a truck is louder than a motorcycle");
    const Level rolls = drive({.speed = 25.f}, there), skids = drive({.speed = 10.f, .slide = 8.f}, there);
    check(rolls.left > 2e-3f && skids.left > drive({.speed = 10.f}, there).left * 1.5f, "tires roll, and squeal when they slide");
    check(drive({.speed = 15.f, .surface = StepSurface::Gravel}, there).left > 1.3f * drive({.speed = 15.f}, there).left, "gravel is loud");
    check(drive({.speed = 25.f, .slide = 8.f, .onGround = 0.f}, there).peak < 1e-5f, "in the air they make no sound");
    if (auto physics = Physics::create({.threads = 0})) {
        Physics& p = **physics;
        (void)p.createBody({.shapes = {PhysicsShape::box({50.f, 0.5f, 50.f})}, .position = {0.f, -2.5f, 0.f}});
        const auto body = p.createBody({.type = BodyType::Dynamic, .shapes = {PhysicsShape::box({0.8f, 0.3f, 2.f}, {0.f, 0.6f, 0.f})}, .position = {0.f, -2.f, -4.f}, .mass = 1200.f});
        VehicleDesc car;
        for (const f32 x : {-0.8f, 0.8f}) {
            for (const f32 z : {-1.3f, 1.3f}) car.wheels.push_back({.position = {x, 0.35f, z}, .drive = 1.f});
        }
        const auto v = body ? p.createVehicle(*body, car) : Expected<VehicleHandle>(Unexpected(body.error()));
        check(v.has_value(), "a car to listen to");
        if (v) {
            p.setInput(*v, {.throttle = 0.6f});
            const Level heard = measure(live(a, w, 1.5, [&](f32) {
                p.step(1.f / 60.f);
                w.drive(4, p, *v);
            }), 0.5);
            check(heard.left > 2e-3f && w.stats().loops >= 1, "a car of the physics is heard");
            w.drive(4, p, {}); // nobody
        }
    }
    quiet();

    // -- Sounds of one's own.
    const SoundHandle beep = *a.create(sine(1000.0, 0.5, 0.25f));
    w.setSounds(NaturalSound::StepWood, std::span(&beep, 1));
    w.step({.position = {0.f, 0.f, -1.f}, .surface = StepSurface::Wood});
    check(close(measure(live(a, w, 0.4, nothing), 0.05).frequency, 1000.f, 80.f), "a sound of one's own instead");
    quiet();
    w.setSounds(NaturalSound::StepWood, {});
    w.step({.position = {0.f, 0.f, -1.f}, .surface = StepSurface::Wood});
    check(measure(live(a, w, 0.2, nothing)).peak == 0.f, "or none");
    w.resetSounds(NaturalSound::StepWood);
    w.step({.position = {0.f, 0.f, -1.f}, .surface = StepSurface::Wood});
    check(measure(live(a, w, 0.2, nothing)).peak > 0.01f, "and back");
    quiet();

    live(a, w, 0.5, [&](f32) { w.fall(1, cliff); });
    const u32 sounds = a.stats().sounds;
    made->reset();
    run(a, 0.1);
    check(a.stats().voices == 0 && a.stats().sounds < sounds - 50, "it takes its sounds with it");
}

int testSound() {
    int failures = 0, checks = 0;
    const auto check = [&](bool ok, std::string_view what) {
        ++checks;
        if (ok) return;
        ++failures;
        log::error("Sound test failed: {}", what);
    };
    const auto fresh = [&](u32 maxVoices = 32) {
        auto a = Audio::create({.device = false, .sampleRate = kRate, .maxVoices = maxVoices});
        if (!a) {
            log::fatal("{}", a.error().message);
            std::exit(1);
        }
        return std::move(*a);
    };
    constexpr f32 kSine = 0.5f;
    const f32 rms = kSine / std::numbers::sqrt2_v<f32>;
    const f32 step = kSine * static_cast<f32>(kTau * 440.0 / kRate); // the steepest a 440 Hz sine gets

    check(!Audio::create({.device = false, .maxVoices = 0}).has_value(), "no voices refused");
    check(!Audio::create({.device = false, .sampleRate = 100}).has_value(), "a strange sample rate refused");
    check(close(decibelsToGain(-6.f), 0.501f, 1e-3f) && close(gainToDecibels(0.1f), -20.f, 1e-3f), "decibels");

    { // Playing, ending.
        auto a = fresh();
        const SoundHandle s = *a->create(sine(440.0, 0.5, kSine));
        check(a->valid(s) && std::abs(a->duration(s) - 0.5) < 1e-3 && a->stats().sounds == 1, "a sound from samples");
        int ended = 0;
        const VoiceHandle v = a->play(s, {.onFinished = [&] { ++ended; }});
        auto out = run(*a, 0.4);
        const Level l = measure(out, 0.05);
        check(close(l.left, rms, 0.005f) && close(l.right, rms, 0.005f), "a mono sound plays in both ears as it is");
        check(close(l.frequency, 440.f, 3.f) && l.jump < step * 1.05f, "undistorted");
        check(a->playing(v) && std::abs(a->time(v) - 0.4) < 0.02, "it knows its time");
        check(close(a->stats().peakLeft, kSine, 0.02f), "the meter");
        out = run(*a, 0.3);
        check(!a->playing(v) && ended == 1 && a->stats().voices == 0, "it ends by itself, once");
        check(measure(out, 0.15).peak == 0.f, "then silence");
        a->stop(v);
        a->setVolume(v, 1.f); // a voice that is gone: nothing happens
        check(!a->play({}).valid(), "no sound, no voice");
    }
    { // Loops, fades, stopping, pausing: without clicks.
        auto a = fresh();
        const SoundHandle s = *a->create(sine(440.0, 0.5, kSine));
        VoiceHandle v = a->play(s, {.loop = true, .fadeIn = 0.2f});
        auto out = run(*a, 1.6);
        check(measure(out, 0.0, 0.05).left < rms * 0.2f && close(measure(out, 0.09, 0.11).left, rms * 0.5f, 0.03f), "fades in");
        check(a->playing(v) && measure(out).jump < step * 1.05f && close(measure(out, 0.3).left, rms, 0.005f), "loops without a seam");
        a->stop(v, 0.2f);
        check(!a->playing(v), "a stopped voice is no longer playing");
        out = run(*a, 0.4);
        check(measure(out).jump < step * 1.1f && close(measure(out, 0.09, 0.11).left, rms * 0.5f, 0.03f), "fades out");
        check(measure(out, 0.22).peak == 0.f && a->stats().voices == 0, "and is gone");

        v = a->play(s, {.loop = true});
        run(*a, 0.203);
        a->setPaused(v, true);
        out = run(*a, 0.3);
        check(a->paused(v) && a->playing(v) && measure(out, 0.03).peak == 0.f, "a paused voice is silent");
        check(measure(out).jump < step * 2.f, "no click as it pauses");
        const f64 at = a->time(v);
        run(*a, 0.2);
        check(a->time(v) == at, "its time stands still");
        a->setPaused(v, false);
        out = run(*a, 0.3);
        check(close(measure(out, 0.05).left, rms, 0.005f) && measure(out).jump < step * 2.f, "it goes on without a click");
        a->setVolume(v, 0.25f, 0.2f);
        out = run(*a, 0.4);
        check(close(measure(out, 0.09, 0.12).left, rms * 0.62f, 0.05f) && close(measure(out, 0.3).left, rms * 0.25f, 0.005f), "a volume ramp");
        a->stopAll();
        out = run(*a, 0.1);
        check(a->stats().voices == 0 && measure(out).jump < step * 2.f, "all stopped, no click");
        v = a->play(s, {.paused = true});
        check(measure(run(*a, 0.1)).peak == 0.f && a->playing(v), "started paused");
        a->setPaused(v, false);
        check(close(measure(run(*a, 0.1), 0.02).left, rms, 0.01f), "then let go");
    }
    { // Pitch, delay, start.
        auto a = fresh();
        const SoundHandle s = *a->create(sine(440.0, 0.5, kSine));
        const VoiceHandle waiting = a->play(s, {.delay = 0.2f});
        run(*a, 0.05);
        a->setPaused(waiting, true);
        run(*a, 0.05);
        a->setPaused(waiting, false);
        check(close(measure(run(*a, 0.3), 0.15).left, rms, 0.01f), "paused before it started, it still starts");
        a->stopAll();
        run(*a, 0.05);
        VoiceHandle v = a->play(s, {.pitch = 2.f});
        auto out = run(*a, 0.4);
        check(close(measure(out, 0.02, 0.22).frequency, 880.f, 10.f) && !a->playing(v) && measure(out, 0.28).peak == 0.f, "twice the pitch, half as long");
        a->play(s, {.delay = 0.1f});
        out = run(*a, 0.3);
        check(measure(out, 0.0, 0.095).peak == 0.f && close(measure(out, 0.12).left, rms, 0.01f), "starts later");
        a->stopAll();
        run(*a, 0.05);
        v = a->play(s, {.startAt = 0.3f});
        run(*a, 0.1);
        check(std::abs(a->time(v) - 0.4) < 0.02, "starts in the middle");
        run(*a, 0.15);
        check(!a->playing(v), "and ends sooner");
        const SoundHandle cd = *a->create(sine(440.0, 0.5, kSine, 44100));
        check(std::abs(a->duration(cd) - 0.5) < 1e-3, "44.1 kHz: as long");
        a->play(cd);
        out = run(*a, 0.4);
        check(close(measure(out, 0.02).frequency, 440.f, 4.f) && close(measure(out, 0.05).left, rms, 0.01f), "at its pitch and volume");
    }
    { // Positions.
        auto a = fresh();
        const SoundHandle s = *a->create(sine(440.0, 1.0, kSine));
        a->setListener({.position = {5.f, 1.f, 0.f}}); // facing -Z
        VoiceHandle v = a->play(s, {.loop = true, .position = glm::vec3(5.f, 1.f, -1.f)});
        Level l = measure(run(*a, 0.2), 0.05);
        check(close(l.left, rms, 0.005f) && close(l.right, rms, 0.005f), "right in front, at minDistance: as it is");
        a->setPosition(v, {15.f, 1.f, 0.f});
        l = measure(run(*a, 0.3), 0.15);
        const f32 power = std::sqrt(0.5f * (l.left * l.left + l.right * l.right));
        check(l.right > 2.5f * l.left && l.left > 0.f, "from the right");
        check(close(power, rms * Audio::distanceGain(10.f, 1.f, 60.f), 0.002f) && power < 0.12f * rms, "quieter ten meters away");
        a->setListener({.position = {5.f, 1.f, 0.f}, .forward = {0.f, 0.f, 1.f}});
        l = measure(run(*a, 0.3), 0.15);
        check(l.left > 2.5f * l.right, "turning around swaps the ears");
        a->setPosition(v, {70.f, 1.f, 0.f});
        check(measure(run(*a, 0.4), 0.3).peak < 1e-4f && a->playing(v) && a->audibility(v) == 0.f, "silent beyond maxDistance, still playing");
        a->setPosition(v, {5.f, 1.f, 0.f});
        l = measure(run(*a, 0.3), 0.15);
        check(close(l.left, rms, 0.005f) && close(l.right, rms, 0.005f), "inside the listener's head");
        a->stopAll();

        f32 last = 1.f;
        bool falls = true;
        for (f32 d = 0.f; d < 61.f; d += 0.5f) {
            const f32 g = Audio::distanceGain(d, 2.f, 60.f);
            falls &= g <= last && g >= 0.f;
            last = g;
        }
        check(falls && last == 0.f && Audio::distanceGain(2.f, 2.f, 60.f) == 1.f && close(Audio::distanceGain(4.f, 2.f, 1000.f), 0.5f, 1e-3f),
              "the distance curve");

        SoundData stereo = silence(0.5, 2);
        const SoundData tone = sine(440.0, 0.5, kSine);
        for (usize i = 0; i < tone.samples.size(); ++i) stereo.samples[i * 2] = tone.samples[i]; // left only
        const SoundHandle st = *a->create(stereo);
        run(*a, 0.05);
        a->play(st);
        l = measure(run(*a, 0.3), 0.05);
        check(close(l.left, rms, 0.005f) && l.right == 0.f, "stereo stays stereo");
        a->stopAll();
        run(*a, 0.05);
        a->play(st, {.position = glm::vec3(5.f, 1.f, 1.f)});
        l = measure(run(*a, 0.3), 0.05);
        check(close(l.left, rms * 0.5f, 0.005f) && close(l.right, rms * 0.5f, 0.005f), "unless it has a position");
        a->stopAll();
        run(*a, 0.05);
        a->play(s, {.pan = 1.f});
        l = measure(run(*a, 0.3), 0.05);
        check(l.left < 1e-4f && l.right > rms, "pan");
    }
    { // Buses, master, limiter.
        auto a = fresh();
        const SoundHandle s = *a->create(sine(440.0, 1.0, kSine));
        a->play(s, {.bus = AudioBus::Music, .loop = true});
        a->setBusVolume(AudioBus::Effects, 0.f);
        a->setBusVolume(AudioBus::Music, 0.5f);
        a->setMasterVolume(0.5f);
        Level l = measure(run(*a, 0.3), 0.15);
        check(close(l.left, rms * 0.25f, 0.005f), "bus and master volume");
        a->setBusPaused(AudioBus::Music, true);
        l = measure(run(*a, 0.3), 0.1);
        check(l.peak == 0.f && a->busPaused(AudioBus::Music) && a->stats().voices == 1, "a paused bus");
        a->setBusPaused(AudioBus::Music, false);
        l = measure(run(*a, 0.2), 0.05);
        check(close(l.left, rms * 0.25f, 0.005f), "goes on");
        a->setSuspended(true);
        check(measure(run(*a, 0.1)).peak == 0.f && a->suspended(), "suspended");
        a->setSuspended(false);
        a->setMasterVolume(1.f);
        a->setBusVolume(AudioBus::Music, 1.f);
        for (int i = 0; i < 12; ++i) a->play(s, {.bus = AudioBus::Music, .loop = true});
        l = measure(run(*a, 0.4));
        check(l.peak <= 1.f && l.peak > 0.9f && a->stats().limiterGain < 0.5f, "the limiter holds a loud mix below full scale");
        a->stopAll(AudioBus::Effects);
        check(a->stats().voices == 13, "stopping another bus");
        a->destroy(s);
        check(a->stats().voices == 0 && !a->valid(s) && a->stats().soundBytes == 0, "a destroyed sound takes its voices along");
        check(measure(run(*a, 0.1), 0.02).peak == 0.f, "silence");
    }
    { // More voices than there is room for.
        auto a = fresh(4);
        const SoundHandle s = *a->create(sine(440.0, 1.0, 0.1f));
        const VoiceHandle quiet = a->play(s, {.volume = 0.1f, .loop = true});
        const VoiceHandle important = a->play(s, {.volume = 0.05f, .loop = true, .priority = 1});
        for (int i = 0; i < 2; ++i) a->play(s, {.loop = true});
        check(!a->play(s, {.volume = 0.01f}).valid(), "no room for a quieter one");
        check(a->play(s, {}).valid() && !a->playing(quiet) && a->playing(important), "the quietest gives way, not the important one");
        check(a->stats().voices == 4 && a->stats().stolen == 1, "never more than maxVoices");
        // Callbacks may play.
        int chain = 0;
        a->stopAll();
        run(*a, 0.05);
        std::function<void()> next = [&] {
            if (++chain < 3) a->play(s, {.pitch = 8.f, .onFinished = next});
        };
        a->play(s, {.pitch = 8.f, .onFinished = next});
        run(*a, 0.6);
        check(chain == 3, "a sound started by the end of another");
    }
    { // The echo of a space.
        auto a = fresh();
        SoundData burst = sine(1000.0, 0.02, kSine);
        const SoundHandle b = *a->create(burst);
        a->play(b);
        check(measure(run(*a, 0.5), 0.05).peak == 0.f, "no echo without a space");
        a->setReverb({.level = 0.5f, .decay = 1.f, .damping = 0.f});
        a->play(b);
        auto out = run(*a, 1.5);
        const Level early = measure(out, 0.25, 0.4), late = measure(out, 0.75, 0.9);
        const f32 lost = gainToDecibels(early.left / late.left);
        check(early.left > 1e-4f && close(lost, 30.f, 5.f), "an echo of one second loses 30 dB in half a second");
        f64 both = 0.0;
        for (usize i = 12000; i < 24000; ++i) both += static_cast<f64>(out[i * 2]) * out[i * 2 + 1];
        const Level half = measure(out, 0.25, 0.5);
        check(std::abs(both / 12000.0) < 0.7 * static_cast<f64>(half.left * half.right), "different in each ear");
        run(*a, 4.0);
        check(measure(run(*a, 0.2)).peak == 0.f, "it dies away completely");
        a->setReverb({.level = 0.5f, .decay = 1.f, .damping = 1.f});
        run(*a, 0.6);
        const SoundHandle high = *a->create(sine(9000.0, 0.02, kSine));
        a->play(high);
        out = run(*a, 1.0);
        const f32 dull = gainToDecibels(measure(out, 0.1, 0.2).left / std::max(measure(out, 0.4, 0.5).left, 1e-9f));
        check(dull > 40.f, "damping takes the high frequencies first");

        // A steady sound: its echo is `level` times as loud, whatever the decay.
        std::minstd_rand random(3);
        std::uniform_real_distribution<f32> white(-0.2f, 0.2f);
        SoundData noise = silence(3.0);
        for (f32& s : noise.samples) s = white(random);
        const SoundHandle n = *a->create(noise);
        for (const f32 decay : {0.4f, 3.f}) {
            auto c = fresh();
            const SoundHandle cn = *c->create(noise);
            c->play(cn, {.loop = true});
            const f32 dry = measure(run(*c, 0.5), 0.1).left;
            c->setReverb({.level = 1.f, .decay = decay, .damping = 0.f});
            const f32 all = measure(run(*c, 6.0), 5.0).left;
            const f32 wet = std::sqrt(std::max(all * all - dry * dry, 0.f));
            check(close(gainToDecibels(wet / dry), 0.f, 3.f), "a steady echo as loud as its level says");
        }
        // Extremes stay in bounds.
        a->setReverb({.level = 4.f, .decay = 30.f, .damping = 0.f});
        a->play(n, {.volume = 5.f, .loop = true});
        const Level loud = measure(run(*a, 5.0));
        check(std::isfinite(loud.left) && loud.peak <= 1.f, "the longest, loudest echo stays in bounds");
        a->stopAll();

        auto m = fresh();
        m->setReverb(ReverbSettings::cathedral());
        const SoundHandle mb = *m->create(burst);
        run(*m, 0.5);
        m->play(mb, {.bus = AudioBus::Music});
        m->play(mb, {.reverb = 0.f});
        check(measure(run(*m, 0.5), 0.08).peak == 0.f, "music has no echo, nor what asks for none");
        m->setBusReverb(AudioBus::Music, 1.f);
        run(*m, 0.1);
        m->play(mb, {.bus = AudioBus::Music});
        check(measure(run(*m, 0.5), 0.08).peak > 1e-3f, "unless it is given one");
        // Changes of the space do not click.
        auto t = fresh();
        t->setReverb(ReverbSettings::room());
        const SoundHandle ts = *t->create(sine(440.0, 0.5, 0.2f));
        t->play(ts, {.loop = true});
        run(*t, 1.0);
        t->setReverb(ReverbSettings::cave());
        const f32 before = measure(run(*t, 1.0)).jump;
        t->setReverb({});
        const Level after = measure(run(*t, 1.0));
        check(before < 0.03f && after.jump < 0.03f, "from room to cave to nothing without a click");
        check(close(measure(run(*t, 2.0), 1.8).left, 0.2f / std::numbers::sqrt2_v<f32>, 0.002f), "and nothing is left");
        const ReverbSettings mixed = mix(ReverbSettings{}, ReverbSettings::hall(), 0.5f);
        check(close(mixed.level, 0.5f * ReverbSettings::hall().level, 1e-5f) && close(mixed.decay, ReverbSettings::hall().decay, 1e-5f), "blending spaces");
    }
    { // Things in the way, water, air.
        auto a = fresh();
        a->setAirAbsorption(0.f);
        const SoundHandle low = *a->create(sine(220.0, 1.0, kSine));
        const SoundHandle high = *a->create(sine(6000.0, 1.0, kSine));
        const glm::vec3 front(0.f, 0.f, -1.f);
        const auto level = [&](SoundHandle s, const SoundPlay& how) {
            const VoiceHandle v = a->play(s, how);
            const f32 l = measure(run(*a, 0.3), 0.15).left;
            a->stop(v);
            run(*a, 0.05);
            return l / rms;
        };
        check(close(level(low, {.position = front}), 1.f, 0.01f) && close(level(high, {.position = front}), 1.f, 0.01f), "nothing in the way");
        const f32 lowWall = level(low, {.position = front, .occlusion = 1.f});
        const f32 highWall = level(high, {.position = front, .occlusion = 1.f});
        check(lowWall > 0.15f && lowWall < 0.4f && highWall < 0.01f, "a wall keeps the high sounds back more than the low ones");
        const f32 half = level(high, {.position = front, .occlusion = 0.5f});
        check(half > 3.f * highWall && half < 0.7f, "half a wall, less so");

        f32 wall = 1.f;
        u32 asked = 0;
        a->setOcclusionQuery([&](const glm::vec3& sound, const glm::vec3& ears) {
            ++asked;
            return sound == glm::vec3(0.f, 0.f, -1.f) && ears == glm::vec3(0.f) ? wall : 0.f;
        }, 2);
        VoiceHandle v = a->play(low, {.loop = true, .position = front});
        check(asked == 1 && a->occlusion(v) == 1.f, "asked at once");
        Level l = measure(run(*a, 0.2), 0.05);
        check(close(l.left / rms, lowWall, 0.02f), "muffled from the start");
        wall = 0.f;
        auto out = run(*a, 0.5);
        l = measure(out, 0.4);
        check(close(l.left, rms, 0.005f) && measure(out).jump < 1.2f * kSine * static_cast<f32>(kTau * 220.0 / kRate), "a door opens, no click");
        a->setOcclusion(v, 0.7f);
        run(*a, 0.3);
        check(close(a->occlusion(v), 0.7f, 1e-4f), "set by hand, the query no longer counts");
        a->stopAll();
        run(*a, 0.05);
        for (int i = 0; i < 6; ++i) a->play(low, {.volume = 0.1f, .loop = true, .position = front});
        a->play(low, {.volume = 0.1f, .loop = true}); // no position: never asked
        a->play(low, {.volume = 0.1f, .loop = true, .position = front, .occludable = false});
        asked = 0;
        run(*a, 0.1); // 10 updates
        check(asked == 20, "at most so many questions per update");
        a->setOcclusionQuery({});
        a->stopAll();
        run(*a, 0.05);

        a->setUnderwater(1.f);
        run(*a, 0.1);
        check(level(high, {}) < 0.01f && close(level(high, {.bus = AudioBus::Music}), 1.f, 0.01f), "under water the world is dull, music is not");
        a->setUnderwater(0.f);
        run(*a, 0.1);
        check(close(level(high, {}), 1.f, 0.01f), "and clear again above");
        a->setBusMuffle(AudioBus::Music, 1.f);
        run(*a, 0.1);
        check(level(high, {.bus = AudioBus::Music}) < 0.01f, "a muffled bus");
        a->setBusMuffle(AudioBus::Music, 0.f);

        const SoundPlay distant{.position = glm::vec3(0.f, 0.f, -40.f), .minDistance = 10.f, .maxDistance = 1000.f};
        const f32 dryHigh = level(high, distant), dryLow = level(low, distant);
        a->setAirAbsorption(1.f);
        const f32 airHigh = level(high, distant), airLow = level(low, distant);
        check(airHigh < 0.75f * dryHigh && airHigh > 0.2f * dryHigh && airLow > 0.98f * dryLow, "air dulls what is far away");
    }
    { // Doppler.
        auto a = fresh();
        const SoundHandle s = *a->create(sine(440.0, 1.0, kSine));
        // 34.3 m/s, a tenth of the speed of sound.
        const auto heard = [&](f32 soundSpeed, f32 earSpeed, f32 factor) {
            const VoiceHandle v = a->play(s, {.loop = true, .position = glm::vec3(0.f, 0.f, -60.f), .minDistance = 20.f, .maxDistance = 500.f, .doppler = factor});
            std::vector<f32> out;
            for (int i = 0; i < 100; ++i) {
                const f32 t = static_cast<f32>(i) / 100.f;
                a->setPosition(v, {0.f, 0.f, -60.f + soundSpeed * t});
                a->setListener({.position = {0.f, 0.f, -earSpeed * t}});
                const auto part = run(*a, 0.01);
                out.insert(out.end(), part.begin(), part.end());
            }
            a->stop(v);
            a->setListener({});
            run(*a, 0.5);
            return measure(out, 0.5);
        };
        check(close(heard(34.3f, 0.f, 1.f).frequency, 440.f / 0.9f, 4.f), "higher as it comes");
        check(close(heard(-34.3f, 0.f, 1.f).frequency, 440.f / 1.1f, 4.f), "lower as it goes");
        check(close(heard(0.f, 34.3f, 1.f).frequency, 440.f * 1.1f, 4.f), "higher as the listener comes");
        check(close(heard(34.3f, 0.f, 0.f).frequency, 440.f, 4.f), "or not at all");
        a->setDoppler(0.f);
        check(close(heard(34.3f, 0.f, 1.f).frequency, 440.f, 4.f), "off for everything");
        a->setDoppler(1.f);
        const VoiceHandle v = a->play(s, {.loop = true, .position = glm::vec3(0.f, 0.f, -10.f), .minDistance = 20.f});
        run(*a, 0.1);
        a->setPosition(v, {0.f, 0.f, 10.f});
        check(close(measure(run(*a, 0.2)).frequency, 440.f, 6.f), "a teleport is not a motion");
    }
    {
        auto a = fresh();
        testWorldSounds(*a, check);
    }
    { // Files.
        auto a = fresh();
        const auto dir = std::filesystem::temp_directory_path();
        const auto file = dir / "iroha_sound_test.wav";
        const auto junk = dir / "iroha_sound_test_junk.wav";
        check(writeWav(file, sine(440.0, 3.0, kSine)), "a test file written");
        std::ofstream(junk) << "this is not a sound";
        const auto data = assets::loadSound(file);
        check(data && data->channels == 1 && data->sampleRate == kRate && data->frames() == 3 * kRate, "a WAV file");
        const auto whole = a->load(file);
        const auto stream = a->load(file, {.stream = true});
        check(whole && stream && std::abs(a->duration(*stream) - 3.0) < 1e-3, "loaded and streamed");
        check(!a->load(junk) && !a->load(junk, {.stream = true}) && !a->load(dir / "iroha_no_such_file.ogg") &&
                  !a->load(dir / "iroha_no_such_file.ogg", {.stream = true}),
              "bad and missing files refused");
        if (whole && stream) {
            const VoiceHandle v = a->play(*stream, {.loop = true, .startAt = 2.f});
            std::vector<f32> out;
            for (int i = 0; i < 25; ++i) { // the stream's thread reads ahead in real time
                const auto part = run(*a, 0.1);
                out.insert(out.end(), part.begin(), part.end());
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
            const Level l = measure(out, 0.5); // after the first pages arrived
            check(a->playing(v) && close(l.left, rms, 0.01f) && close(l.frequency, 440.f, 3.f), "a stream plays and loops");
            check(a->stats().soundBytes == 3u * kRate * 2u, "without its samples in memory");
        }
        a.reset();
        std::error_code ec;
        std::filesystem::remove(file, ec);
        std::filesystem::remove(junk, ec);
    }
    log::info("Sound test: {} of {} checks passed", checks - failures, checks);
    return failures;
}

int renderSoundDemo(const std::filesystem::path& path) {
    auto created = Audio::create({.device = false, .sampleRate = kRate});
    if (!created) {
        log::error("{}", created.error().message);
        return 1;
    }
    Audio& a = **created;
    const SoundHandle chime = *a.create(makeChime(), "chime");
    const SoundHandle hum = *a.create(makeHum(), "hum");
    const SoundHandle noise = *a.create(makeNoise(), "noise");
    const SoundHandle music = *a.create(makeMusic(), "music");
    SoundData out;
    out.channels = 2;
    const auto add = [&](f64 seconds) {
        const auto part = run(a, seconds);
        out.samples.insert(out.samples.end(), part.begin(), part.end());
    };
    // A chime in the middle, left and right.
    for (const f32 x : {0.f, -2.f, 2.f}) {
        a.play(chime, {.position = glm::vec3(x, 0.f, x == 0.f ? -1.f : 0.f), .minDistance = 2.f});
        add(1.2);
    }
    // A hum that circles the listener twice, then flies off.
    const VoiceHandle h = a.play(hum, {.loop = true, .fadeIn = 0.3f, .position = glm::vec3(0.f, 0.f, -2.f), .minDistance = 2.f});
    for (int i = 0; i < 1000; ++i) {
        const f32 t = static_cast<f32>(i) / 100.f;
        const f32 angle = t * glm::two_pi<f32>() / 4.f;
        const f32 r = t < 8.f ? 2.5f : 2.5f + (t - 8.f) * 25.f;
        a.setPosition(h, {std::sin(angle) * r, 0.f, -std::cos(angle) * r});
        add(0.01);
    }
    a.stop(h, 0.3f);
    // Walking up to the water and past it.
    const VoiceHandle w = a.play(noise, {.loop = true, .fadeIn = 0.5f, .position = glm::vec3(3.f, 0.f, -20.f), .minDistance = 3.f, .maxDistance = 40.f});
    for (int i = 0; i < 700; ++i) {
        a.setListener({.position = {0.f, 0.f, -static_cast<f32>(i) * 0.055f}});
        add(0.01);
    }
    a.stop(w, 1.f);
    a.setListener({});
    // The same chime in a room, a hall, a cathedral and a cave.
    for (const ReverbSettings& space : {ReverbSettings::room(), ReverbSettings::hall(), ReverbSettings::cathedral(), ReverbSettings::cave()}) {
        a.setReverb(space);
        add(0.8);
        a.play(chime, {.position = glm::vec3(0.5f, 0.f, -2.f), .minDistance = 2.f});
        add(2.4);
    }
    a.setReverb(ReverbSettings::room());
    // Music from the next room: the door opens, and shuts again.
    const VoiceHandle door = a.play(music, {.loop = true, .fadeIn = 0.5f, .position = glm::vec3(-3.f, 0.f, -3.f), .minDistance = 4.f, .occlusion = 1.f});
    add(2.5);
    a.setOcclusion(door, 0.f);
    add(2.5);
    a.setOcclusion(door, 1.f);
    add(1.5);
    a.stop(door, 0.5f);
    a.setReverb({});
    add(0.8);
    // A humming car drives by from left to right at 100 km/h.
    const VoiceHandle car = a.play(hum, {.pitch = 1.5f, .loop = true, .fadeIn = 0.3f, .position = glm::vec3(-70.f, 0.f, -4.f), .minDistance = 4.f, .maxDistance = 90.f});
    for (int i = 0; i < 500; ++i) {
        a.setPosition(car, {-70.f + 28.f * static_cast<f32>(i) / 100.f, 0.f, -4.f});
        add(0.01);
    }
    a.stop(car, 0.2f);
    // Head under water for two seconds, by a waterfall.
    const VoiceHandle fall = a.play(noise, {.volume = 1.5f, .loop = true, .fadeIn = 0.3f});
    add(1.5);
    a.setUnderwater(1.f);
    a.play(chime);
    add(2.0);
    a.setUnderwater(0.f);
    a.play(chime);
    add(1.5);
    a.stop(fall, 0.5f);
    add(0.5);
    // Music that fades in, ducks under three chimes, and fades out.
    const VoiceHandle m = a.play(music, {.bus = AudioBus::Music, .loop = true, .fadeIn = 1.5f});
    add(3.0);
    a.setVolume(m, 0.3f, 0.5f);
    add(0.5);
    for (int i = 0; i < 3; ++i) {
        a.play(chime, {.volume = 0.8f, .pitchVariation = 0.15f});
        add(0.6);
    }
    a.setVolume(m, 1.f, 1.f);
    add(2.0);
    a.stop(m, 2.f);
    add(2.2);

    // The engine's own sounds.
    auto created2 = WorldSounds::create(a);
    if (!created2) return 1;
    WorldSounds& world = **created2;
    const auto play = [&](f64 seconds, auto&& frame) {
        const auto part = live(a, world, seconds, frame);
        out.samples.insert(out.samples.end(), part.begin(), part.end());
    };
    const auto rest = [](f32) {};
    log::info("The engine's sounds from {:.1f} s: splashes", out.duration());
    a.setListener({.position = {0.f, 1.7f, 0.f}});
    for (const auto& [radius, speed] : {std::pair{0.015f, 3.f}, std::pair{0.02f, 4.f}, std::pair{0.08f, 4.f}, std::pair{0.15f, 5.f}, std::pair{0.3f, 6.f}}) {
        world.splash({.position = {-1.f + 8.f * radius, 0.f, -2.5f}, .velocity = {0.f, -speed, 0.f}, .radius = radius});
        play(radius > 0.1f ? 1.9 : 1.1, rest);
    }
    log::info("{:.1f} s: wading, and out of the water", out.duration());
    play(3.5, [&](f32 t) {
        if (static_cast<int>(t * 100.f) % 7 == 0) {
            world.splash({.kind = WaterSplash::Kind::Wade, .position = {0.f, 0.5f, -1.f}, .velocity = {1.1f + 0.5f * t, 0.f, 0.f}, .radius = 0.2f, .body = 1});
        }
    });
    world.splash({.kind = WaterSplash::Kind::Exit, .position = {0.f, 0.5f, -1.f}, .velocity = {0.f, 1.f, 0.f}, .radius = 0.4f});
    play(1.5, rest);
    log::info("{:.1f} s: a tap turned up to a waterfall", out.duration());
    play(12.0, [&](f32 t) {
        const f32 up = std::clamp((t - 2.f) / 9.f, 0.f, 1.f);
        world.fall(1, {.landing = true, .position = {0.f, 0.5f, -1.5f - 4.f * up}, .velocity = {0.f, -3.f - 6.f * up, 0.f}, .radius = 0.01f, .flow = 1.5e-4f * std::pow(1e4f, up)});
    });
    play(1.5, rest);
    log::info("{:.1f} s: walking on grass to a river, and past its rapids", out.duration());
    play(14.0, [&](f32 t) {
        const glm::vec3 feet(0.f, 0.f, -1.5f * t);
        a.setListener({.position = feet + glm::vec3(0.f, 1.7f, 0.f)});
        world.walk(0, {.position = feet, .surface = StepSurface::Grass});
        std::vector<WaterNoise> river;
        for (int i = 0; i < 30; ++i) {
            const f32 z = -4.f - static_cast<f32>(i);
            river.push_back({.position = {3.f + 6.f * std::exp(-0.2f * static_cast<f32>(i)), 0.f, z}, .amount = 0.1f + 25.f * std::exp(-0.05f * (z + 17.f) * (z + 17.f))});
        }
        world.flow(2, river);
        world.wind({.speed = 3.f}, t);
    });
    play(1.5, rest);
    log::info("{:.1f} s: steps on dirt, sand, gravel, stone, wood, metal, snow, in water; then running on gravel", out.duration());
    a.setListener({.position = {0.f, 1.7f, 0.f}});
    for (const StepSurface s : {StepSurface::Dirt, StepSurface::Sand, StepSurface::Gravel, StepSurface::Stone, StepSurface::Wood, StepSurface::Metal,
                                StepSurface::Snow, StepSurface::Water}) {
        for (int i = 0; i < 4; ++i) {
            world.step({.position = {i % 2 ? 0.15f : -0.15f, 0.f, 0.f}, .surface = s});
            play(0.52, rest);
        }
    }
    for (int i = 0; i < 8; ++i) {
        world.step({.position = {i % 2 ? 0.15f : -0.15f, 0.f, 0.f}, .surface = StepSurface::Gravel, .speed = 5.f});
        play(0.3, rest);
    }
    log::info("{:.1f} s: things of 1, 15 and 150 kg fall on earth, stone, wood, metal", out.duration());
    for (const StepSurface s : {StepSurface::Dirt, StepSurface::Stone, StepSurface::Wood, StepSurface::Metal}) {
        for (const f32 mass : {1.f, 15.f, 150.f}) {
            world.impact({.position = {0.f, 0.f, -2.f}, .speed = 4.f, .mass = mass, .a = s, .b = s});
            play(0.8, rest);
        }
    }
    play(1.0, rest);
    log::info("{:.1f} s: a car starts, shifts twice and passes; brakes with locked wheels; drives off on gravel", out.duration());
    {
        f32 x = -45.f, speed = 0.f;
        constexpr f32 kFrame = 0.01f;
        a.setListener({.position = {0.f, 1.7f, 0.f}});
        play(9.f, [&](f32 t) {
            const f32 ratio = speed < 9.f ? 95.f : speed < 16.f ? 55.f : 37.f; // rpm per m/s x 3.8
            const bool pulls = t > 1.2f && t < 7.2f, brakes = t >= 7.2f;
            speed = std::max(speed + kFrame * (pulls ? 4.2f - 0.1f * speed : brakes ? -8.5f : 0.f), 0.f);
            x += speed * kFrame;
            world.drive(9, {.position = {x, 0.5f, -5.f}, .rpm = std::max(900.f, speed * ratio * 3.8f), .throttle = pulls ? 0.9f : 0.f, .speed = speed, .slide = brakes ? speed : 0.f});
        });
        play(5.f, [&](f32 t) {
            speed = 3.f * t;
            x -= speed * kFrame;
            world.drive(9, {.position = {x, 0.5f, -5.f}, .rpm = 1200.f + 260.f * speed, .throttle = 0.7f, .speed = speed, .slide = 2.f, .surface = StepSurface::Gravel});
        });
    }
    play(1.0, rest);
    log::info("{:.1f} s: the wind freshens to a gale; trees from the middle on", out.duration());
    play(16.0, [&](f32 t) {
        world.settings.leaves = glm::smoothstep(6.f, 8.f, t);
        world.wind({.speed = 2.f + 1.1f * t, .gustStrength = 0.6f}, t);
    });
    play(1.5, rest);
    log::info("{:.1f} s: on the beach", out.duration());
    const VoiceHandle beach = a.play(world.sounds(NaturalSound::Surf)[0], {.volume = 0.6f, .loop = true, .fadeIn = 1.f});
    for (int i = 0; i < 4; ++i) {
        const auto breakers = world.sounds(NaturalSound::Breaker);
        a.play(breakers[static_cast<usize>(i) % breakers.size()], {.volume = 0.8f, .position = glm::vec3(i % 2 ? 8.f : -8.f, 0.f, -6.f), .minDistance = 8.f});
        play(3.2, rest);
    }
    a.stop(beach, 1.f);
    play(1.5, rest);
    if (!writeWav(path, out)) {
        log::error("Could not write '{}'", path.string());
        return 1;
    }
    log::info("Wrote {:.1f} s of sound to '{}'", out.duration(), path.string());
    return 0;
}

} // namespace sandbox
