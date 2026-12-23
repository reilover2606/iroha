#pragma once

/// @file audio.hpp
/// @brief Sound: loading, playing and mixing, with positions in the world.
///
/// The Application owns one (`audio()`), updated once per frame. A *sound* is the data
/// (SoundHandle); a *voice* is one playing instance of it (VoiceHandle).
///
/// @code
/// iroha::SoundHandle shot = *audio()->load("shot.wav");
/// iroha::SoundHandle song = *audio()->load("song.ogg", {.stream = true});
///
/// audio()->play(shot);                                                   // plain
/// audio()->play(shot, {.position = muzzle, .pitchVariation = 0.05f});    // in the world
/// music_ = audio()->play(song, {.bus = iroha::AudioBus::Music, .loop = true, .fadeIn = 2.f});
/// audio()->stop(music_, 2.f);                                            // fade out
/// @endcode
///
/// The mixer runs on a thread of its own. Every method here is for the main thread; a
/// slow frame does not interrupt the sound. Without a sound device everything works the same, silently.

#include "iroha/assets/sound.hpp"
#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"

#include <glm/vec3.hpp>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace iroha {

struct SoundHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const SoundHandle&, const SoundHandle&) = default;
};

struct VoiceHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const VoiceHandle&, const VoiceHandle&) = default;
};

/// @brief Groups of voices with a volume and a pause of their own (the sliders of an
/// options menu).
enum class AudioBus : u8 { Effects, Music, Ambience, Speech, Interface };
inline constexpr u32 kAudioBusCount = 5;
[[nodiscard]] std::string_view toString(AudioBus bus);

struct AudioConfig {
    bool enabled = true;     ///< false: Application::audio() is null
    /// Play through the system's default sound device. false: nothing plays; call mix() for
    /// the samples (tests, rendering a video's sound).
    bool device = true;
    u32 sampleRate = 48000;  ///< of the mix, Hz
    u32 maxVoices = 128;     ///< at once; beyond it, the least important voice stops
    f32 masterVolume = 1.f;
};

struct SoundLoad {
    /// Read from disk while playing, instead of decoding it all into memory: for music and
    /// long ambience. The file must stay where it is.
    bool stream = false;
    std::string name; ///< for the log; empty = the file's name
};

/// @brief How to play a sound.
struct SoundPlay {
    AudioBus bus = AudioBus::Effects;
    f32 volume = 1.f;          ///< linear gain (see decibelsToGain)
    f32 pitch = 1.f;           ///< playback speed: 2 = an octave up, twice as fast
    f32 pitchVariation = 0.f;  ///< up to this much random change of pitch (0.05 = 5 %), so repeats differ
    f32 volumeVariation = 0.f; ///< up to this much random loss of volume (0..1)
    f32 pan = 0.f;             ///< -1 left .. 1 right; without a position only
    bool loop = false;
    f32 fadeIn = 0.f;          ///< seconds
    f32 delay = 0.f;           ///< seconds until it starts
    f32 startAt = 0.f;         ///< seconds into the sound
    bool paused = false;       ///< start paused (setPaused(voice, false) starts it)

    /// Where it is in the world (meters): it gets quieter with distance from the listener
    /// and comes from its direction. Stereo sounds are mixed down to one channel. Unset:
    /// heard as it is, everywhere.
    std::optional<glm::vec3> position;
    f32 minDistance = 1.f;     ///< full volume up to here, m (the size of the source)
    f32 maxDistance = 60.f;    ///< silent from here on, m
    f32 rolloff = 1.f;         ///< how fast it drops in between: 1 = natural, less = carries further

    i32 priority = 0;          ///< with maxVoices playing, lower ones give way first, then quieter ones
    /// Called from Audio::update when it has played to its end (not when stopped).
    std::function<void()> onFinished;
};

struct AudioListener {
    glm::vec3 position{0.f};
    glm::vec3 forward{0.f, 0.f, -1.f};
    glm::vec3 up{0.f, 1.f, 0.f};
};

struct AudioStats {
    u32 voices = 0;          ///< playing or paused
    u32 sounds = 0;          ///< loaded
    u64 soundBytes = 0;      ///< their samples in memory
    u32 stolen = 0;          ///< voices that gave way to others, since the start
    f32 peakLeft = 0.f;      ///< loudest sample of the mix since the last update (1 = full scale)
    f32 peakRight = 0.f;
    f32 limiterGain = 1.f;   ///< below 1: the mix was too loud and is being held down
    u32 sampleRate = 0;
    std::string device;      ///< the sound device's name ("" without)
};

/// @brief Decibels to linear gain: 0 dB = 1, -6 dB = 0.5, -60 dB = 0.001.
[[nodiscard]] f32 decibelsToGain(f32 decibels);
[[nodiscard]] f32 gainToDecibels(f32 gain);

class Audio {
public:
    static Expected<std::unique_ptr<Audio>> create(const AudioConfig& config = {});
    ~Audio();
    Audio(const Audio&) = delete;
    Audio& operator=(const Audio&) = delete;

    // -- Sounds ---------------------------------------------------------------------------
    /// @brief Load a WAV, FLAC, MP3 or Ogg Vorbis file.
    [[nodiscard]] Expected<SoundHandle> load(const std::filesystem::path& path, const SoundLoad& how = {});
    /// @brief A sound from decoded or generated samples (copied; 1 or 2 channels).
    [[nodiscard]] Expected<SoundHandle> create(const SoundData& data, std::string_view name = "sound");
    /// @brief Stop its voices and free it.
    void destroy(SoundHandle sound);
    [[nodiscard]] bool valid(SoundHandle sound) const;
    /// @brief Length in seconds (0 = unknown: some streamed files).
    [[nodiscard]] f64 duration(SoundHandle sound) const;

    // -- Voices ---------------------------------------------------------------------------
    /// @brief Play a sound. An invalid handle if it could not: a bad sound, or maxVoices
    /// more important ones play. The handle may be ignored; the voice frees itself.
    VoiceHandle play(SoundHandle sound, const SoundPlay& how = {});
    /// @brief Stop, fading out over `fade` seconds (0: just long enough not to click).
    void stop(VoiceHandle voice, f32 fade = 0.f);
    /// @brief Stop every voice, or those of one bus.
    void stopAll(f32 fade = 0.f);
    void stopAll(AudioBus bus, f32 fade = 0.f);
    /// @brief False once it finished or was stopped (also while it fades out).
    [[nodiscard]] bool playing(VoiceHandle voice) const;
    void setPaused(VoiceHandle voice, bool paused);
    [[nodiscard]] bool paused(VoiceHandle voice) const;
    /// @brief Change the volume over `seconds`.
    void setVolume(VoiceHandle voice, f32 volume, f32 seconds = 0.f);
    void setPitch(VoiceHandle voice, f32 pitch);
    void setPan(VoiceHandle voice, f32 pan);
    /// @brief Move it (gives it a position if it had none).
    void setPosition(VoiceHandle voice, const glm::vec3& position);
    void setDistances(VoiceHandle voice, f32 minDistance, f32 maxDistance, f32 rolloff = 1.f);
    void setLoop(VoiceHandle voice, bool loop);
    /// @brief Jump to a time in the sound (seconds).
    void seek(VoiceHandle voice, f64 seconds);
    /// @brief Current time in the sound (seconds).
    [[nodiscard]] f64 time(VoiceHandle voice) const;
    /// @brief How loud it is at the listener: volume x distance, without its bus.
    [[nodiscard]] f32 audibility(VoiceHandle voice) const;

    // -- Mix ------------------------------------------------------------------------------
    void setListener(const AudioListener& listener);
    [[nodiscard]] const AudioListener& listener() const;
    void setMasterVolume(f32 volume);
    [[nodiscard]] f32 masterVolume() const;
    void setBusVolume(AudioBus bus, f32 volume);
    [[nodiscard]] f32 busVolume(AudioBus bus) const;
    /// @brief Pause every voice of a bus where it is (e.g. all but Interface and Music in a
    /// pause menu).
    void setBusPaused(AudioBus bus, bool paused);
    [[nodiscard]] bool busPaused(AudioBus bus) const;
    /// @brief Freeze everything. The Application does it while the window is minimized.
    void setSuspended(bool suspended);
    [[nodiscard]] bool suspended() const;

    /// @brief Once per frame: distances and directions, volume changes, finished voices.
    /// The Application calls it after onRender.
    void update(f64 dt);
    /// @brief Without a device: mix the next samples (interleaved stereo) into `out`.
    void mix(std::span<f32> out);
    [[nodiscard]] AudioStats stats() const;

    /// @brief The gain at a distance (see SoundPlay): 1 up to minDistance, 0 from maxDistance.
    [[nodiscard]] static f32 distanceGain(f32 distance, f32 minDistance, f32 maxDistance, f32 rolloff = 1.f);

private:
    Audio();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
