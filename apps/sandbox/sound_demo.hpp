#pragma once

// Sounds made in code, and tests of the mixer that run without a sound device or a window.

#include <iroha/iroha.hpp>

#include <filesystem>

namespace sandbox {

/// A bell-like note that rings out.
[[nodiscard]] iroha::SoundData makeChime(iroha::f32 frequency = 660.f);
/// A low machine hum that loops without a seam.
[[nodiscard]] iroha::SoundData makeHum();
/// Soft noise that loops without a seam, like distant water.
[[nodiscard]] iroha::SoundData makeNoise();
/// Four slow stereo chords that loop, as stand-in music.
[[nodiscard]] iroha::SoundData makeMusic();

/// 16-bit WAV.
bool writeWav(const std::filesystem::path& path, const iroha::SoundData& data);

/// --sound-test: play, mix and measure. Returns the number of failures.
int testSound();
/// --sound-demo: two and a half minutes of examples, mixed into a WAV file. Returns the exit code.
int renderSoundDemo(const std::filesystem::path& path);

} // namespace sandbox
