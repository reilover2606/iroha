#pragma once

/// @file sound.hpp
/// @brief Decoded sound data on the CPU: loaded from WAV, FLAC, MP3 or Ogg Vorbis files, or
/// made by the application. Audio::create turns it into a playable sound.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"

#include <filesystem>
#include <span>
#include <vector>

namespace iroha {

struct SoundData {
    std::vector<f32> samples; ///< interleaved, -1..1
    u32 channels = 1;
    u32 sampleRate = 48000;

    [[nodiscard]] usize frames() const { return channels > 0 ? samples.size() / channels : 0; }
    [[nodiscard]] f64 duration() const { return sampleRate > 0 ? static_cast<f64>(frames()) / sampleRate : 0.0; } ///< seconds
};

namespace assets {

/// @brief Decode a whole sound file (WAV, FLAC, MP3, Ogg Vorbis). Safe from any thread, so
/// large files can be decoded in the background.
[[nodiscard]] Expected<SoundData> loadSound(const std::filesystem::path& path);
/// @brief The same from a file's bytes in memory.
[[nodiscard]] Expected<SoundData> decodeSound(std::span<const u8> bytes);

} // namespace assets
} // namespace iroha
