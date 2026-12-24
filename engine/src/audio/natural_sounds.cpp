// The built-in sounds of WorldSounds, made from filtered noise and bubbles.
//
// Water sounds are mostly bubbles: air caught under the surface rings like a bell at about
// 3 / radius Hz and dies in milliseconds (Minnaert 1933; van den Doel, "Physically based models for
// liquid sounds", 2005). Everything else here is noise through moving filters.

#include "iroha/audio/world_sounds.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>
#include <vector>

namespace iroha {

namespace {

constexpr f32 kTwoPi = 2.f * std::numbers::pi_v<f32>;
constexpr u32 kRate = 48000;
constexpr u32 kWindRate = 24000; // nothing in it above 5 kHz

struct Random {
    std::minstd_rand engine;
    /// 0..1
    f32 next() { return static_cast<f32>(engine() - std::minstd_rand::min()) / static_cast<f32>(std::minstd_rand::max() - std::minstd_rand::min()); }
    f32 range(f32 lo, f32 hi) { return lo + (hi - lo) * next(); }
    /// Evenly over the octaves between.
    f32 octaves(f32 lo, f32 hi) { return lo * std::pow(hi / lo, next()); }
    f32 white() { return next() * 2.f - 1.f; }
};

// Where layers of the same noise overlap, a low-pass and the band above it have opposite phases, so
// the middle band is subtracted below; added, they would leave a hole between them.

/// State variable filter (Zavalishin's topology-preserving one): stable while its frequency moves.
struct Filter {
    f32 s1 = 0.f, s2 = 0.f;
    f32 low = 0.f, band = 0.f, high = 0.f; // band: gain 1 at its peak

    void next(f32 x, f32 frequency, f32 q, f32 rate) {
        const f32 g = std::tan(0.5f * kTwoPi * std::min(frequency, 0.45f * rate) / rate);
        const f32 k = 1.f / q;
        const f32 a = 1.f / (1.f + g * (g + k));
        const f32 v1 = a * (s1 + g * (x - s2));
        const f32 v2 = s2 + g * v1;
        s1 = 2.f * v1 - s1;
        s2 = 2.f * v2 - s2;
        low = v2;
        band = k * v1;
        high = x - k * v1 - v2;
    }
};

struct Track {
    std::vector<f32> samples;
    f32 rate = static_cast<f32>(kRate);
    bool loop = false;

    Track(f32 seconds, bool loops, u32 sampleRate = kRate)
        : samples(static_cast<usize>(seconds * static_cast<f32>(sampleRate) + 0.5f), 0.f), rate(static_cast<f32>(sampleRate)), loop(loops) {}

    [[nodiscard]] f32 seconds() const { return static_cast<f32>(samples.size()) / rate; }

    /// White noise through `shape(noise, seconds)`. In a loop the noise repeats and the filters in
    /// `shape` run a second in advance, so that the end leads into the start.
    template <class Shape>
    void noise(Random& random, Shape&& shape) {
        std::vector<f32> white(samples.size());
        for (f32& w : white) w = random.white();
        if (loop) {
            const usize ahead = std::min(static_cast<usize>(rate), white.size());
            for (usize i = white.size() - ahead; i < white.size(); ++i) static_cast<void>(shape(white[i], static_cast<f32>(i) / rate));
        }
        for (usize i = 0; i < white.size(); ++i) samples[i] += shape(white[i], static_cast<f32>(i) / rate);
    }

    /// A damped sine from `at` on.
    void ring(f32 at, f32 frequency, f32 decay, f32 gain, f32 rise = 0.f) {
        if (frequency > 0.45f * rate) return;
        const auto first = static_cast<usize>(std::max(at, 0.f) * rate);
        const auto length = static_cast<usize>(6.9f / decay * rate); // to -60 dB
        const f32 fade = std::exp(-decay / rate);
        f32 phase = 0.f, level = gain;
        for (usize i = 0; i < length; ++i) {
            usize to = first + i;
            if (to >= samples.size()) {
                if (!loop) return;
                to %= samples.size();
            }
            samples[to] += level * std::sin(phase);
            const f32 t = static_cast<f32>(i) / rate;
            phase += kTwoPi * std::min(frequency * (1.f + rise * decay * t), 2.f * frequency) / rate;
            if (phase > kTwoPi) phase -= kTwoPi;
            level *= fade;
        }
    }

    /// An air bubble of `radius` meters. `rise`: how much its pitch climbs as it nears the surface.
    void bubble(f32 at, f32 radius, f32 gain, f32 rise = 0.f) {
        ring(at, 3.f / radius, 0.13f / radius + 0.0072f / (radius * std::sqrt(radius)), gain, rise);
    }

    /// `perSecond` bubbles all over the track; small ones are quieter and more frequent.
    void bubbles(Random& random, f32 perSecond, f32 smallest, f32 largest, f32 gain, f32 from = 0.f, f32 to = 1e9f) {
        to = std::min(to, seconds());
        const auto count = static_cast<u32>(perSecond * std::max(to - from, 0.f));
        for (u32 i = 0; i < count; ++i) {
            const f32 radius = random.octaves(smallest, largest);
            const f32 loud = random.next();
            bubble(random.range(from, to), radius, gain * loud * loud * std::sqrt(radius / largest), random.next() < 0.4f ? random.range(0.f, 0.1f) : 0.f);
        }
    }

    /// Scale to an RMS (loops) or a peak (the others), and keep peaks below full scale.
    void level(f32 target) {
        f32 peak = 1e-6f, sum = 0.f;
        for (const f32 s : samples) {
            peak = std::max(peak, std::abs(s));
            sum += s * s;
        }
        const f32 now = loop ? std::sqrt(sum / static_cast<f32>(samples.size())) + 1e-9f : peak;
        const f32 gain = target / now;
        for (f32& s : samples) {
            s *= gain;
            if (const f32 a = std::abs(s); a > 0.6f) s = std::copysign(0.6f + 0.35f * std::tanh((a - 0.6f) / 0.35f), s); // round off
        }
    }

    /// Silence at both ends.
    void ends(f32 in, f32 out) {
        const auto n = samples.size();
        const auto a = std::min(static_cast<usize>(in * rate), n), b = std::min(static_cast<usize>(out * rate), n);
        for (usize i = 0; i < a; ++i) samples[i] *= static_cast<f32>(i) / static_cast<f32>(a);
        for (usize i = 0; i < b; ++i) samples[n - 1 - i] *= static_cast<f32>(i) / static_cast<f32>(b);
    }
};

/// A slow, uneven swell around 0, about -1..1, that repeats after `seconds`.
struct Swell {
    f32 seconds;
    f32 phase[4];
    f32 times;

    Swell(Random& random, f32 length, f32 repeats) : seconds(length), phase{}, times(repeats) {
        for (f32& p : phase) p = random.range(0.f, kTwoPi);
    }
    [[nodiscard]] f32 at(f32 t) const {
        const f32 x = kTwoPi * t / seconds;
        return 0.45f * std::sin(x * times + phase[0]) + 0.3f * std::sin(x * (times * 2.f + 1.f) + phase[1]) +
               0.2f * std::sin(x * (times * 3.f + 1.f) + phase[2]) + 0.12f * std::sin(x * (times * 7.f + 2.f) + phase[3]);
    }
};

SoundData finish(const Track& track) {
    SoundData d;
    d.sampleRate = static_cast<u32>(track.rate);
    d.samples = track.samples;
    return d;
}

SoundData finish(const Track& left, const Track& right) {
    SoundData d;
    d.channels = 2;
    d.sampleRate = static_cast<u32>(left.rate);
    d.samples.resize(left.samples.size() * 2);
    for (usize i = 0; i < left.samples.size(); ++i) {
        d.samples[i * 2] = left.samples[i];
        d.samples[i * 2 + 1] = right.samples[i];
    }
    return d;
}

/// Rises in `attack` seconds, then falls by exp(-t / decay).
f32 burst(f32 t, f32 attack, f32 decay) { return t < 0.f ? 0.f : t < attack ? t / attack : std::exp(-(t - attack) / decay); }

// -- Once ---------------------------------------------------------------------------------------

/// The closing cavity's "plop", the crash of the surface, thrown drops falling back.
SoundData splash(Random& r, f32 size) { // 0 = a pebble, 1 = a person
    Track t(0.5f + 1.7f * size, false);
    const f32 deep = 0.007f * std::pow(6.f, size); // radius of the cavity's bubble
    if (size < 0.8f) {
        t.bubble(r.range(0.015f, 0.04f) * (1.f + 2.f * size), deep * r.range(0.8f, 1.2f), 0.5f, 0.12f);
        if (r.next() < 0.6f) t.bubble(r.range(0.06f, 0.12f), deep * r.range(0.4f, 0.7f), 0.25f, 0.1f);
    }
    if (size > 0.6f) t.ring(0.f, r.range(60.f, 75.f), 16.f, 0.7f, -0.05f); // the body hits
    Filter low, high;
    const f32 crash = 0.02f + 0.16f * size, spray = 0.05f + 0.4f * size;
    const f32 bright = r.range(0.85f, 1.2f);
    t.noise(r, [&](f32 x, f32 s) {
        low.next(x, bright * (500.f + 3200.f * std::exp(-s / (0.4f * crash))), 0.7f, t.rate);
        high.next(x, 2600.f * bright, 0.7f, t.rate);
        return 1.1f * size * low.low * burst(s, 0.003f + 0.01f * size, crash) + (0.03f + 0.16f * size) * high.high * burst(s - 0.02f, 0.02f + 0.04f * size, spray);
    });
    t.bubbles(r, 60.f + 260.f * size, 0.0012f, 0.003f + 0.009f * size, 0.3f, 0.02f, 0.12f + 0.7f * size);
    t.bubbles(r, 15.f + 45.f * size, 0.0009f, 0.0025f, 0.22f, 0.15f, 0.35f + 1.3f * size); // drops
    t.level(0.9f);
    t.ends(0.001f, 0.1f);
    return finish(t);
}

SoundData slosh(Random& r, f32 seconds, f32 depth) {
    Track t(seconds, false);
    Filter a, b;
    const f32 middle = r.range(0.3f, 0.45f) * seconds;
    t.noise(r, [&](f32 x, f32 s) {
        const f32 swing = std::exp(-(s - middle) * (s - middle) / (0.03f * seconds * seconds));
        a.next(x, 250.f + 900.f * swing, 1.1f, t.rate);
        b.next(x, 2800.f, 0.8f, t.rate);
        return swing * (0.8f * depth * a.band + 0.13f * b.band);
    });
    t.bubbles(r, 130.f, 0.0015f, 0.004f + 0.006f * depth, 0.35f, 0.15f * seconds, 0.85f * seconds);
    t.level(0.8f);
    t.ends(0.01f, 0.08f);
    return finish(t);
}

SoundData drip(Random& r) {
    Track t(1.f, false);
    const u32 count = 9 + static_cast<u32>(r.next() * 6.f);
    for (u32 i = 0; i < count; ++i) {
        const f32 at = 0.75f * r.next() * r.next();
        t.bubble(at, r.octaves(0.0012f, 0.0035f), r.range(0.1f, 0.5f), r.range(0.02f, 0.12f));
    }
    t.level(0.7f);
    t.ends(0.001f, 0.05f);
    return finish(t);
}

SoundData breaker(Random& r) {
    Track t(5.f, false);
    Filter low, mid, high;
    const f32 crash = r.range(0.75f, 1.f), bright = r.range(0.85f, 1.2f);
    t.noise(r, [&](f32 x, f32 s) {
        // It rears up, falls over, and runs up the beach, fizzing.
        const f32 fall = s < crash ? std::pow(s / crash, 3.f) : std::exp(-(s - crash) / 0.55f);
        const f32 run = burst(s - 0.6f * crash, 0.5f, 1.1f);
        low.next(x, 90.f + 330.f * fall, 0.8f, t.rate);
        mid.next(x, bright * (400.f + 900.f * fall), 0.7f, t.rate);
        high.next(x, bright * (1800.f + 900.f * s), 0.6f, t.rate);
        return 1.6f * fall * low.low - 0.8f * fall * mid.band + 0.16f * run * high.band;
    });
    t.bubbles(r, 90.f, 0.001f, 0.004f, 0.05f, crash, 3.6f);
    t.level(0.85f);
    t.ends(0.05f, 0.8f);
    return finish(t);
}

/// Something solid of about 15 kg knocks once: its own tones, and the crack of the surfaces.
SoundData impact(Random& r, NaturalSound kind) {
    const f32 tone = r.range(0.9f, 1.12f);
    Track t(kind == NaturalSound::ImpactMetal ? 1.4f : 0.55f, false);
    const f32 rate = t.rate;
    Filter a, b;
    const auto tones = [&](const auto& modes) {
        for (const auto& m : modes) t.ring(0.0008f, m[0] * tone * r.range(0.985f, 1.015f), m[1], m[2] * r.range(0.6f, 1.f));
    };
    switch (kind) {
        case NaturalSound::ImpactStone: {
            constexpr f32 kModes[][3] = {{105.f, 60.f, 0.55f}, {890.f, 150.f, 0.25f}, {1730.f, 210.f, 0.2f}, {3140.f, 300.f, 0.12f}};
            tones(kModes);
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, 1500.f * tone, 0.8f, rate);
                b.next(x, 4200.f, 0.7f, rate);
                return 1.1f * a.band * burst(s, 0.0008f, 0.011f) + 0.35f * b.high * burst(s, 0.0005f, 0.004f);
            });
            for (u32 i = 0; i < 14; ++i) { // chips
                const f32 loud = r.next();
                t.ring(0.01f + 0.16f * r.next() * r.next(), r.octaves(2200.f, 6000.f), r.range(700.f, 1300.f), 0.14f * loud * loud);
            }
            break;
        }
        case NaturalSound::ImpactWood: {
            constexpr f32 kModes[][3] = {{128.f, 30.f, 0.75f}, {236.f, 38.f, 0.6f}, {418.f, 52.f, 0.42f}, {690.f, 75.f, 0.28f}, {1130.f, 120.f, 0.16f}};
            tones(kModes);
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, 1300.f * tone, 0.8f, rate);
                return 0.7f * a.band * burst(s, 0.0008f, 0.009f);
            });
            break;
        }
        case NaturalSound::ImpactMetal: {
            // A plate's modes are out of tune with each other; the high ones die first.
            constexpr f32 kModes[][3] = {{183.f, 6.f, 0.3f},  {412.f, 6.5f, 0.38f}, {731.f, 8.f, 0.32f},  {1165.f, 9.f, 0.26f},
                                         {1687.f, 12.f, 0.2f}, {2390.f, 16.f, 0.15f}, {3350.f, 24.f, 0.1f}, {4720.f, 36.f, 0.07f}};
            tones(kModes);
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, 3400.f * tone, 0.8f, rate);
                return 0.6f * a.band * burst(s, 0.0005f, 0.006f);
            });
            break;
        }
        default: // soft
            t.ring(0.002f, 62.f * tone, 28.f, 0.9f);
            t.ring(0.002f, 97.f * tone, 45.f, 0.35f);
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, 330.f * tone, 0.7f, rate);
                b.next(x, 1900.f * tone, 0.7f, rate);
                return 1.3f * a.low * burst(s, 0.004f, 0.04f) + 0.12f * b.band * burst(s, 0.008f, 0.05f);
            });
            break;
    }
    t.level(0.9f);
    t.ends(0.0005f, 0.08f);
    return finish(t);
}

/// A foot comes down heel first, then rolls onto the toes.
SoundData footstep(Random& r, StepSurface surface) {
    const f32 toe = r.range(0.07f, 0.11f), toeGain = r.range(0.45f, 0.7f);
    const auto both = [&](f32 s, f32 attack, f32 decay) { return burst(s, attack, decay) + toeGain * burst(s - toe, attack, decay); };
    Filter a, b;
    Track t(surface == StepSurface::Metal ? 0.7f : 0.45f, false);
    const f32 rate = t.rate;
    const f32 tone = r.range(0.88f, 1.14f);
    const auto thud = [&](f32 frequency, f32 gain) {
        t.ring(0.002f, frequency * tone, 45.f, gain);
        t.ring(toe, 1.25f * frequency * tone, 55.f, gain * 0.6f * toeGain);
    };
    const auto grains = [&](u32 count, f32 lo, f32 hi, f32 decay, f32 gain, f32 length) {
        for (u32 i = 0; i < count; ++i) {
            const f32 at = (r.next() < 0.6f ? 0.f : toe) + length * r.next() * r.next();
            const f32 loud = r.next();
            t.ring(at, r.octaves(lo, hi), decay * r.range(0.7f, 1.5f), gain * loud * loud * loud);
        }
    };
    switch (surface) {
        case StepSurface::Grass:
            thud(80.f, 0.35f);
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, 3400.f * tone, 0.8f, rate);
                b.next(x, 700.f * tone, 0.8f, rate);
                return 0.5f * a.band * both(s, 0.025f, 0.05f) + 0.35f * b.band * both(s, 0.01f, 0.035f);
            });
            grains(25, 2500.f, 7000.f, 900.f, 0.18f, 0.14f);
            break;
        case StepSurface::Dirt:
            thud(75.f, 0.8f);
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, 420.f * tone, 0.8f, rate);
                b.next(x, 2200.f * tone, 0.8f, rate);
                return 1.3f * a.low * both(s, 0.004f, 0.03f) + 0.12f * b.band * both(s, 0.008f, 0.03f);
            });
            grains(10, 1200.f, 4000.f, 900.f, 0.25f, 0.1f);
            break;
        case StepSurface::Sand:
            thud(70.f, 0.3f);
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, (1500.f + 900.f * std::exp(-s / 0.05f)) * tone, 0.7f, rate);
                return a.band * both(s, 0.02f, 0.06f);
            });
            break;
        case StepSurface::Gravel:
            thud(90.f, 0.4f);
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, 2600.f * tone, 0.7f, rate);
                return 0.35f * a.band * both(s, 0.008f, 0.045f);
            });
            grains(130, 1300.f, 6500.f, 550.f, 0.75f, 0.17f);
            break;
        case StepSurface::Stone:
            thud(130.f, 0.35f);
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, 1700.f * tone, 1.2f, rate);
                b.next(x, 5000.f, 0.7f, rate);
                return 1.2f * a.band * both(s, 0.001f, 0.009f) + 0.25f * b.high * both(s, 0.001f, 0.004f);
            });
            grains(8, 2500.f, 6000.f, 900.f, 0.15f, 0.12f); // grit under the sole
            break;
        case StepSurface::Wood: {
            constexpr f32 kModes[][3] = {{165.f, 38.f, 0.8f}, {310.f, 50.f, 0.5f}, {545.f, 75.f, 0.3f}, {980.f, 120.f, 0.15f}};
            for (const auto& m : kModes) {
                t.ring(0.001f, m[0] * tone, m[1], m[2] * r.range(0.7f, 1.f));
                t.ring(toe, m[0] * tone * 1.04f, m[1], m[2] * toeGain * r.range(0.6f, 1.f));
            }
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, 1100.f * tone, 0.8f, rate);
                return 0.55f * a.band * both(s, 0.001f, 0.01f);
            });
            break;
        }
        case StepSurface::Metal: {
            constexpr f32 kModes[][3] = {{235.f, 11.f, 0.4f}, {607.f, 13.f, 0.35f}, {1180.f, 17.f, 0.22f}, {1905.f, 24.f, 0.16f}, {2870.f, 33.f, 0.1f}};
            for (const auto& m : kModes) {
                t.ring(0.001f, m[0] * tone, m[1], m[2] * r.range(0.6f, 1.f));
                t.ring(toe, m[0] * tone * 0.985f, m[1], m[2] * toeGain * r.range(0.5f, 1.f));
            }
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, 2500.f, 0.8f, rate);
                return 0.5f * a.band * both(s, 0.001f, 0.008f);
            });
            break;
        }
        case StepSurface::Snow:
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, (650.f + 500.f * s / 0.25f) * tone, 1.3f, rate);
                b.next(x, 2800.f * tone, 0.8f, rate);
                // It gives way bit by bit.
                const f32 crunch = 0.55f + 0.45f * std::sin(kTwoPi * 95.f * tone * s + 6.f * std::sin(kTwoPi * 7.f * s));
                return (a.band * crunch + 0.25f * b.band * crunch) * (burst(s, 0.04f, 0.07f) + 0.7f * burst(s - 1.3f * toe, 0.03f, 0.05f));
            });
            grains(60, 700.f, 2600.f, 700.f, 0.3f, 0.2f);
            break;
        case StepSurface::Water:
            thud(85.f, 0.3f);
            t.noise(r, [&](f32 x, f32 s) {
                a.next(x, (600.f + 2200.f * std::exp(-s / 0.03f)) * tone, 0.8f, rate);
                b.next(x, 3500.f, 0.7f, rate);
                return 0.8f * a.band * both(s, 0.006f, 0.05f) + 0.12f * b.high * both(s, 0.02f, 0.08f);
            });
            t.bubbles(r, 160.f, 0.0013f, 0.006f, 0.35f, 0.01f, 0.32f);
            break;
    }
    t.level(0.8f);
    t.ends(0.0005f, 0.06f);
    return finish(t);
}

// -- Loops --------------------------------------------------------------------------------------

constexpr f32 kLoopLevel = 0.18f; // RMS

SoundData trickle(Random& r) {
    Track t(6.f, true);
    Filter a;
    t.noise(r, [&](f32 x, f32) {
        a.next(x, 3200.f, 0.7f, t.rate);
        return 0.02f * a.band;
    });
    t.bubbles(r, 55.f, 0.0014f, 0.006f, 0.6f);
    t.level(0.6f * kLoopLevel); // spiky
    return finish(t);
}

SoundData pour(Random& r) {
    Track t(6.f, true);
    Filter a, b;
    const Swell swell(r, 6.f, 4.f);
    t.noise(r, [&](f32 x, f32 s) {
        a.next(x, 1900.f + 500.f * swell.at(s), 0.6f, t.rate);
        b.next(x, 500.f, 0.7f, t.rate);
        return 0.22f * a.band + 0.2f * b.band;
    });
    t.bubbles(r, 420.f, 0.0013f, 0.008f, 0.35f);
    t.level(kLoopLevel);
    return finish(t);
}

SoundData waterfall(Random& r) {
    Track t(8.f, true);
    Filter rumble, body, hiss;
    const Swell swell(r, 8.f, 3.f), other(r, 8.f, 9.f);
    t.noise(r, [&](f32 x, f32 s) {
        rumble.next(x, 130.f, 0.7f, t.rate);
        body.next(x, 750.f + 120.f * swell.at(s), 0.45f, t.rate);
        hiss.next(x, 3000.f, 0.5f, t.rate);
        return 2.6f * rumble.low * (1.f + 0.25f * other.at(s)) - body.band * (1.f + 0.1f * swell.at(s)) + 0.12f * hiss.band;
    });
    t.bubbles(r, 120.f, 0.004f, 0.02f, 0.16f);
    t.level(kLoopLevel);
    return finish(t);
}

SoundData brook(Random& r) {
    Track t(8.f, true);
    Filter a, b;
    const Swell swell(r, 8.f, 5.f);
    t.noise(r, [&](f32 x, f32 s) {
        a.next(x, 650.f + 200.f * swell.at(s), 0.7f, t.rate);
        b.next(x, 2600.f, 0.7f, t.rate);
        return 0.07f * a.band * (1.f + 0.4f * swell.at(s)) + 0.03f * b.band;
    });
    // Water gurgles in the same places: runs of like bubbles.
    for (u32 i = 0; i < 60; ++i) {
        const f32 at = r.range(0.f, 8.f), radius = r.octaves(0.0025f, 0.009f), gain = r.range(0.1f, 0.4f);
        const u32 count = 4 + static_cast<u32>(r.next() * 9.f);
        for (u32 k = 0; k < count; ++k) t.bubble(at + r.range(0.f, 0.4f), radius * r.range(0.8f, 1.25f), gain * r.next(), r.range(0.f, 0.1f));
    }
    t.bubbles(r, 70.f, 0.0015f, 0.005f, 0.3f);
    t.level(0.8f * kLoopLevel);
    return finish(t);
}

SoundData rapids(Random& r) {
    Track t(8.f, true);
    Filter low, mid, high;
    const Swell swell(r, 8.f, 4.f), other(r, 8.f, 11.f);
    t.noise(r, [&](f32 x, f32 s) {
        low.next(x, 260.f + 60.f * swell.at(s), 0.7f, t.rate);
        mid.next(x, 900.f + 250.f * other.at(s), 0.6f, t.rate);
        high.next(x, 3400.f, 0.6f, t.rate);
        return 1.1f * low.low * (1.f + 0.4f * swell.at(s)) - 0.65f * mid.band * (1.f + 0.35f * other.at(s)) + 0.09f * high.band;
    });
    t.bubbles(r, 260.f, 0.002f, 0.013f, 0.3f);
    t.level(kLoopLevel);
    return finish(t);
}

SoundData surf(Random& r) {
    Track t(12.f, true);
    Filter low, mid, high;
    const Swell waves(r, 12.f, 2.f), wash(r, 12.f, 3.f);
    t.noise(r, [&](f32 x, f32 s) {
        const f32 w = 0.5f + 0.5f * std::clamp(waves.at(s), -1.f, 1.f), f = 0.5f + 0.5f * std::clamp(wash.at(s), -1.f, 1.f);
        low.next(x, 160.f + 180.f * w, 0.7f, t.rate);
        mid.next(x, 600.f + 500.f * w, 0.5f, t.rate);
        high.next(x, 2600.f + 900.f * f, 0.5f, t.rate);
        return low.low * (0.5f + w) - 0.5f * mid.band * (0.35f + w) + 0.08f * high.band * (0.4f + 0.9f * f);
    });
    t.level(kLoopLevel);
    return finish(t);
}

SoundData openSea(Random& r) {
    Track t(12.f, true);
    Filter low, high;
    const Swell waves(r, 12.f, 2.f), wash(r, 12.f, 5.f);
    t.noise(r, [&](f32 x, f32 s) {
        const f32 w = 0.5f + 0.5f * std::clamp(waves.at(s), -1.f, 1.f), f = 0.5f + 0.5f * std::clamp(wash.at(s), -1.f, 1.f);
        low.next(x, 240.f + 260.f * w, 0.8f, t.rate);
        high.next(x, 1800.f, 0.6f, t.rate);
        return low.band * (0.4f + w) + 0.09f * high.band * f * f;
    });
    t.bubbles(r, 14.f, 0.003f, 0.01f, 0.05f);
    t.level(kLoopLevel);
    return finish(t);
}

SoundData wind(Random& r) {
    Track ears[2] = {Track(14.f, true, kWindRate), Track(14.f, true, kWindRate)};
    const Swell slow(r, 14.f, 2.f);
    for (Track& t : ears) {
        Filter low, mid, air;
        const Swell own(r, 14.f, 5.f);
        t.noise(r, [&](f32 x, f32 s) {
            const f32 push = 0.7f * slow.at(s) + 0.3f * own.at(s);
            low.next(x, 170.f + 60.f * push, 0.7f, t.rate);
            mid.next(x, 480.f * std::exp2(0.7f * push), 1.1f, t.rate);
            air.next(x, 1700.f * std::exp2(0.5f * push), 0.6f, t.rate);
            return 1.5f * low.low * (1.f + 0.4f * push) - 0.45f * mid.band * (1.f + 0.6f * push) + 0.04f * air.band * (1.f + 0.6f * push);
        });
        t.level(kLoopLevel);
    }
    return finish(ears[0], ears[1]);
}

SoundData windHowl(Random& r) {
    Track ears[2] = {Track(14.f, true, kWindRate), Track(14.f, true, kWindRate)};
    const Swell pitch(r, 14.f, 2.f), force(r, 14.f, 3.f);
    for (Track& t : ears) {
        Filter one, two;
        const Swell own(r, 14.f, 4.f);
        t.noise(r, [&](f32 x, f32 s) {
            const f32 p = pitch.at(s) + 0.15f * own.at(s);
            const f32 loud = 0.5f + 0.5f * std::clamp(force.at(s), -1.f, 1.f);
            one.next(x, 420.f * std::exp2(0.5f * p), 14.f, t.rate);
            two.next(x, 710.f * std::exp2(0.6f * own.at(s)), 18.f, t.rate);
            return one.band * loud * loud + 0.45f * two.band * (1.f - 0.7f * loud);
        });
        t.level(0.7f * kLoopLevel);
    }
    return finish(ears[0], ears[1]);
}

SoundData leaves(Random& r) {
    Track ears[2] = {Track(10.f, true), Track(10.f, true)};
    const Swell slow(r, 10.f, 2.f);
    for (Track& t : ears) {
        Filter high, soft, flicker;
        const Swell own(r, 10.f, 7.f);
        t.noise(r, [&](f32 x, f32 s) {
            const f32 stir = std::max(0.75f + 0.45f * slow.at(s) + 0.3f * own.at(s), 0.1f);
            high.next(x, 4300.f + 900.f * own.at(s), 0.6f, t.rate);
            soft.next(x, 1900.f, 0.7f, t.rate);
            // Leaves that touch, some tens of times a second.
            flicker.next(x, 35.f, 0.7f, t.rate);
            return (0.8f * high.band + 0.25f * soft.band) * stir * std::min(0.35f + 9.f * std::abs(flicker.low), 1.6f);
        });
        t.level(0.8f * kLoopLevel);
    }
    return finish(ears[0], ears[1]);
}

/// Four cylinders, two of which fire in each turn. Each firing knocks at the exhaust, which rings; no
/// two cylinders sound alike, which is what makes it an engine and not a buzzer. `load`: 0 to 1.
SoundData engine(Random& r, f32 rpm, f32 load) {
    const f32 cycles = std::round(4.f * rpm / 120.f); // of two turns: as many as fit in 4 s
    Track t(cycles * 120.f / rpm, true);
    const f32 firing = 30.f / rpm; // seconds from one to the next
    const f32 slow = std::sqrt(rpm / 3000.f);
    f32 strength[4], late[4];
    for (int k = 0; k < 4; ++k) {
        strength[k] = r.range(0.78f, 1.15f);
        late[k] = r.range(-0.05f, 0.05f);
    }
    const auto count = static_cast<u32>(cycles * 4.f + 0.5f);
    for (u32 k = 0; k < count; ++k) {
        const f32 at = firing * (static_cast<f32>(k) + 0.1f + late[k % 4] + r.range(-0.02f, 0.02f));
        const f32 s = strength[k % 4] * r.range(0.9f, 1.1f);
        t.ring(at, 72.f * slow, 45.f, 0.8f * s, 0.f);
        t.ring(at, 155.f * slow, 75.f, 0.7f * s, 0.f);
        t.ring(at, 330.f * slow, 140.f, (0.25f + 0.35f * load) * s, 0.f);
        t.ring(at, 690.f * slow, 260.f, (0.06f + 0.4f * load) * s, 0.f);
        t.ring(at, 1450.f * slow, 520.f, (0.02f + 0.25f * load) * s, 0.f);
    }
    if (load > 0.5f) { // the pipe cannot take it all
        t.level(0.45f);
        for (f32& s : t.samples) s = std::tanh(2.2f * s + 0.25f);
    }
    // Breath and valves, in the rhythm of the firings.
    Filter breath, ticks, rumble;
    const f32 gain = load > 0.5f ? 0.35f : 0.12f;
    t.noise(r, [&](f32 x, f32 s) {
        const f32 beat = 0.5f + 0.5f * std::cos(kTwoPi * s / firing);
        breath.next(x, 900.f * slow, 0.6f, t.rate);
        ticks.next(x, 3800.f * slow, 1.2f, t.rate);
        return gain * (breath.band * (0.4f + 0.8f * beat) + 0.35f * ticks.band * beat * beat * beat);
    });
    // Without what a loudspeaker cannot play: the mean, and all below 30 Hz.
    const usize ahead = t.samples.size() / 2;
    const std::vector<f32> raw = t.samples;
    for (usize i = raw.size() - ahead; i < raw.size(); ++i) rumble.next(raw[i], 30.f, 0.7f, t.rate);
    for (usize i = 0; i < raw.size(); ++i) {
        rumble.next(raw[i], 30.f, 0.7f, t.rate);
        t.samples[i] = rumble.high;
    }
    t.level(1.3f * kLoopLevel);
    return finish(t);
}

SoundData tireRoll(Random& r) {
    Track t(6.f, true);
    Filter low, tread, air;
    const Swell swell(r, 6.f, 3.f);
    t.noise(r, [&](f32 x, f32 s) {
        low.next(x, 160.f, 0.7f, t.rate);
        tread.next(x, 780.f + 60.f * swell.at(s), 0.8f, t.rate);
        air.next(x, 2600.f, 0.5f, t.rate);
        return 1.6f * low.low - tread.band + 0.14f * air.band;
    });
    t.level(kLoopLevel);
    return finish(t);
}

SoundData tireCrunch(Random& r) {
    Track t(6.f, true);
    Filter low, body;
    const Swell swell(r, 6.f, 7.f);
    t.noise(r, [&](f32 x, f32 s) {
        low.next(x, 190.f, 0.7f, t.rate);
        body.next(x, 1300.f, 0.5f, t.rate);
        return 1.3f * low.low * (1.f + 0.3f * swell.at(s)) - 0.35f * body.band;
    });
    // Stones pressed against each other.
    const auto stones = static_cast<u32>(420.f * t.seconds());
    for (u32 k = 0; k < stones; ++k) {
        const f32 loud = r.next();
        t.ring(r.range(0.f, t.seconds()), r.octaves(900.f, 5200.f), r.range(350.f, 900.f), 0.55f * loud * loud * loud);
    }
    t.level(kLoopLevel);
    return finish(t);
}

/// Rubber that sticks and slips some hundred times a second, several patches of it at once.
SoundData tireSqueal(Random& r) {
    Track t(5.f, true);
    constexpr int kPatches = 3;
    for (int p = 0; p < kPatches; ++p) {
        const Swell pitch(r, 5.f, 6.f), loud(r, 5.f, 5.f);
        const f32 base = 760.f * (1.f + 0.17f * static_cast<f32>(p)) * r.range(0.97f, 1.03f);
        const auto wobble = [&](f32 s) { return base * (1.f + 0.035f * pitch.at(s)); };
        f64 whole = 0.0; // turns in the track, made a whole number so that it closes
        for (usize i = 0; i < t.samples.size(); ++i) whole += static_cast<f64>(wobble(static_cast<f32>(i) / t.rate) / t.rate);
        const f64 fit = std::round(whole) / whole;
        f64 phase = 0.0;
        for (usize i = 0; i < t.samples.size(); ++i) {
            const f32 s = static_cast<f32>(i) / t.rate, a = kTwoPi * static_cast<f32>(phase);
            t.samples[i] += (0.55f + 0.4f * loud.at(s)) * (std::sin(a) + 0.45f * std::sin(2.f * a) + 0.22f * std::sin(3.f * a) + 0.1f * std::sin(5.f * a));
            phase += fit * static_cast<f64>(wobble(s) / t.rate);
            phase -= std::floor(phase);
        }
    }
    Filter rub;
    t.noise(r, [&](f32 x, f32) {
        rub.next(x, 1500.f, 0.6f, t.rate);
        return 0.9f * rub.band;
    });
    t.level(0.8f * kLoopLevel);
    return finish(t);
}

} // namespace

std::string_view toString(NaturalSound sound) {
    constexpr std::string_view kNames[kNaturalSoundCount] = {
        "small splash", "splash",       "large splash", "slosh",     "drip",         "breaker", "step on grass", "step on dirt", "step on sand",
        "step on gravel", "step on stone", "step on wood", "step on metal", "step on snow", "step in water", "soft thud", "stone knock", "wood knock", "metal clang", "trickle", "pour", "waterfall",
        "brook", "rapids", "surf", "open sea", "wind", "howling wind", "leaves",
        "idling engine", "coasting engine", "pulling engine", "rolling tires", "crunching tires", "squealing tires"};
    const auto i = static_cast<usize>(sound);
    return i < kNaturalSoundCount ? kNames[i] : "?";
}

std::string_view toString(StepSurface surface) {
    constexpr std::string_view kNames[kStepSurfaceCount] = {"grass", "dirt", "sand", "gravel", "stone", "wood", "metal", "snow", "water"};
    const auto i = static_cast<usize>(surface);
    return i < kStepSurfaceCount ? kNames[i] : "?";
}

SoundData synthesizeSound(NaturalSound sound, u32 variation) {
    // The knocks came later: the loops keep the seeds they had.
    const u32 seed = static_cast<u32>(sound) - (loops(sound) ? 4u : 0u) + (sound >= NaturalSound::ImpactSoft && !loops(sound) ? 100u : 0u);
    Random r{std::minstd_rand(1 + seed * 7919u + variation * 104729u)};
    r.engine.discard(8); // near seeds start alike
    switch (sound) {
        case NaturalSound::SplashSmall: return splash(r, r.range(0.f, 0.12f));
        case NaturalSound::SplashMedium: return splash(r, r.range(0.4f, 0.55f));
        case NaturalSound::SplashLarge: return splash(r, r.range(0.9f, 1.f));
        case NaturalSound::Slosh: return slosh(r, r.range(0.55f, 0.75f), 1.f);
        case NaturalSound::Drip: return drip(r);
        case NaturalSound::Breaker: return breaker(r);
        case NaturalSound::StepGrass:
        case NaturalSound::StepDirt:
        case NaturalSound::StepSand:
        case NaturalSound::StepGravel:
        case NaturalSound::StepStone:
        case NaturalSound::StepWood:
        case NaturalSound::StepMetal:
        case NaturalSound::StepSnow:
        case NaturalSound::StepWater:
            return footstep(r, static_cast<StepSurface>(static_cast<u32>(sound) - static_cast<u32>(NaturalSound::StepGrass)));
        case NaturalSound::ImpactSoft:
        case NaturalSound::ImpactStone:
        case NaturalSound::ImpactWood:
        case NaturalSound::ImpactMetal: return impact(r, sound);
        case NaturalSound::Trickle: return trickle(r);
        case NaturalSound::Pour: return pour(r);
        case NaturalSound::Waterfall: return waterfall(r);
        case NaturalSound::Brook: return brook(r);
        case NaturalSound::Rapids: return rapids(r);
        case NaturalSound::Surf: return surf(r);
        case NaturalSound::OpenSea: return openSea(r);
        case NaturalSound::Wind: return wind(r);
        case NaturalSound::WindHowl: return windHowl(r);
        case NaturalSound::Leaves: return leaves(r);
        case NaturalSound::EngineIdle: return engine(r, 1000.f, 0.15f);
        case NaturalSound::EngineCoast: return engine(r, 3000.f, 0.f);
        case NaturalSound::EnginePull: return engine(r, 3000.f, 1.f);
        case NaturalSound::TireRoll: return tireRoll(r);
        case NaturalSound::TireCrunch: return tireCrunch(r);
        case NaturalSound::TireSqueal: return tireSqueal(r);
    }
    return {};
}

} // namespace iroha
