#pragma once

// A feedback delay network: the diffuse echo of a room. Runs on the mixer thread.

#include "iroha/audio/audio.hpp"
#include "iroha/core/types.hpp"

#include <array>
#include <vector>

namespace iroha::audio {

class Reverb {
public:
    void init(u32 sampleRate);
    /// Takes effect smoothly over the next blocks.
    void set(const ReverbSettings& settings);
    /// Adds the echo of `in` (interleaved: dry left, dry right, send left, send right) and the
    /// dry signal into `out` (interleaved stereo).
    void process(const f32* in, f32* out, u32 frames);

private:
    static constexpr u32 kLines = 8;
    static constexpr u32 kDiffusers = 4;

    struct Delay {
        std::vector<f32> samples;
        usize at = 0;
        /// The oldest sample; replaces it with `x`.
        f32 swap(f32 x) {
            const f32 old = samples[at];
            samples[at] = x;
            at = at + 1 == samples.size() ? 0 : at + 1;
            return old;
        }
    };

    void update();
    void clear();

    f32 rate_ = 48000.f;
    ReverbSettings target_;
    f32 decay_ = 1.f, damping_ = 0.5f, preDelay_ = 0.f, level_ = 0.f; // on their way to target_
    std::array<f32, kLines> feedback_{}, pole_{}, low_{};
    f32 normalize_ = 1.f;
    std::array<Delay, kLines> lines_;
    std::array<std::array<Delay, kDiffusers>, 2> diffusers_;
    std::array<std::vector<f32>, 2> before_; // pre-delay
    usize beforeAt_ = 0;
    u32 quiet_ = 0;    // samples in a row with nothing to hear
    bool idle_ = true; // the network is empty
};

} // namespace iroha::audio
