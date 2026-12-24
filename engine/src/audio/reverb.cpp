#include "audio/reverb.hpp"

#include <algorithm>
#include <cmath>

namespace iroha::audio {

namespace {

// Seconds. Lines of unrelated lengths, so that their echoes do not pile up into a ring.
constexpr std::array<f32, 8> kLineSeconds = {0.0297f, 0.0371f, 0.0411f, 0.0437f, 0.0533f, 0.0599f, 0.0673f, 0.0739f};
constexpr std::array<std::array<f32, 4>, 2> kDiffuserSeconds = {{{0.0047f, 0.0036f, 0.0127f, 0.0093f}, {0.0051f, 0.0033f, 0.0121f, 0.0098f}}};
constexpr f32 kDiffusion = 0.62f;
constexpr f32 kMaxPreDelay = 0.2f;
constexpr f32 kFollow = 0.15f; // seconds to follow a change of the settings
constexpr f32 kInaudible = 1e-5f;

bool isPrime(usize n) {
    for (usize i = 2; i * i <= n; ++i) {
        if (n % i == 0) return false;
    }
    return n > 1;
}

usize primeLength(f32 seconds, f32 rate) {
    auto n = static_cast<usize>(seconds * rate);
    while (!isPrime(n)) ++n;
    return n;
}

} // namespace

void Reverb::init(u32 sampleRate) {
    rate_ = static_cast<f32>(sampleRate);
    for (u32 i = 0; i < kLines; ++i) lines_[i].samples.assign(primeLength(kLineSeconds[i], rate_), 0.f);
    for (u32 c = 0; c < 2; ++c) {
        for (u32 i = 0; i < kDiffusers; ++i) diffusers_[c][i].samples.assign(primeLength(kDiffuserSeconds[c][i], rate_), 0.f);
        before_[c].assign(static_cast<usize>(kMaxPreDelay * rate_) + 2, 0.f);
    }
}

void Reverb::set(const ReverbSettings& s) {
    target_.level = std::clamp(s.level, 0.f, 4.f);
    target_.decay = std::clamp(s.decay, 0.1f, 30.f);
    target_.damping = std::clamp(s.damping, 0.f, 1.f);
    target_.preDelay = std::clamp(s.preDelay, 0.f, kMaxPreDelay);
}

void Reverb::clear() {
    for (Delay& d : lines_) std::ranges::fill(d.samples, 0.f);
    for (auto& channel : diffusers_) {
        for (Delay& d : channel) std::ranges::fill(d.samples, 0.f);
    }
    for (auto& b : before_) std::ranges::fill(b, 0.f);
    low_ = {};
    idle_ = true;
}

/// Gains for the current decay and damping.
void Reverb::update() {
    f32 kept = 0.f;
    for (u32 i = 0; i < kLines; ++i) {
        const f32 length = static_cast<f32>(lines_[i].samples.size()) / rate_;
        // -60 dB after `decay`; the highest frequencies after a part of it.
        feedback_[i] = std::pow(10.f, -3.f * length / decay_);
        const f32 high = std::pow(10.f, -3.f * length / (decay_ * (1.f - 0.92f * damping_)));
        const f32 ratio = high / feedback_[i];
        pole_[i] = (1.f - ratio) / (1.f + ratio);
        kept += feedback_[i] * feedback_[i];
    }
    // A steady sound is as loud in the echo for any decay: `level` alone says how loud.
    // The lines return `kept` of what goes in, again and again: kept / (1 - kept) in all.
    kept = std::clamp(kept / static_cast<f32>(kLines), 1e-3f, 1.f - 1e-4f);
    normalize_ = std::sqrt((1.f - kept) / kept);
}

void Reverb::process(const f32* in, f32* out, u32 frames) {
    if (idle_ && target_.level <= 0.f) {
        for (u32 i = 0; i < frames; ++i) {
            out[i * 2] = in[i * 4];
            out[i * 2 + 1] = in[i * 4 + 1];
        }
        level_ = 0.f;
        return;
    }
    if (idle_ && level_ <= 0.f) { // nothing to blend from
        decay_ = target_.decay;
        damping_ = target_.damping;
        preDelay_ = target_.preDelay;
    }
    const f32 follow = 1.f - std::exp(-static_cast<f32>(frames) / (kFollow * rate_));
    decay_ += (target_.decay - decay_) * follow;
    damping_ += (target_.damping - damping_) * follow;
    update();
    const f32 perSample = 1.f - std::exp(-1.f / (kFollow * rate_));

    f32 loudest = 0.f;
    const usize span = before_[0].size();
    for (u32 n = 0; n < frames; ++n) {
        const f32* s = in + static_cast<usize>(n) * 4;
        level_ += (target_.level - level_) * perSample;
        preDelay_ += (target_.preDelay - preDelay_) * perSample;

        // Pre-delay, read between samples while it changes.
        const f32 back = preDelay_ * rate_;
        const auto whole = static_cast<usize>(back);
        const f32 part = back - static_cast<f32>(whole);
        std::array<f32, 2> x{};
        for (u32 c = 0; c < 2; ++c) {
            before_[c][beforeAt_] = s[2 + c];
            loudest = std::max(loudest, std::abs(s[2 + c]));
            const f32 a = before_[c][(beforeAt_ + span - whole) % span];
            const f32 b = before_[c][(beforeAt_ + span - whole - 1) % span];
            x[c] = a + (b - a) * part;
            for (Delay& d : diffusers_[c]) { // all-pass: smears a click into a rustle
                const f32 old = d.samples[d.at];
                const f32 v = x[c] - kDiffusion * old;
                x[c] = old + kDiffusion * v;
                d.swap(v);
            }
        }
        beforeAt_ = beforeAt_ + 1 == span ? 0 : beforeAt_ + 1;

        std::array<f32, kLines> y{};
        f32 sum = 0.f;
        for (u32 i = 0; i < kLines; ++i) {
            Delay& d = lines_[i];
            low_[i] = (d.samples[d.at] * feedback_[i]) * (1.f - pole_[i]) + low_[i] * pole_[i];
            y[i] = low_[i];
            sum += y[i];
        }
        sum *= 2.f / static_cast<f32>(kLines);
        std::array<f32, 2> wet{};
        for (u32 i = 0; i < kLines; ++i) {
            lines_[i].swap(y[i] - sum + x[i & 1u] * 0.5f); // Householder: every line feeds all others
            wet[(i >> 1u) & 1u] += (i & 4u) != 0 ? -y[i] : y[i];
            loudest = std::max(loudest, std::abs(y[i]));
        }
        const f32 g = level_ * normalize_;
        out[n * 2] = s[0] + wet[0] * g;
        out[n * 2 + 1] = s[1] + wet[1] * g;
    }
    // Rest once the tail has died away.
    quiet_ = loudest < kInaudible ? quiet_ + frames : 0;
    if (static_cast<f32>(quiet_) > 0.4f * rate_ || (target_.level <= 0.f && level_ < kInaudible)) {
        if (!idle_) clear();
        quiet_ = 0;
        if (target_.level <= 0.f) level_ = 0.f;
    } else if (loudest > 0.f) {
        idle_ = false;
    }
}

} // namespace iroha::audio
