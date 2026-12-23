#include "iroha/audio/audio.hpp"

#include "audio/miniaudio.hpp"
#include "iroha/core/log.hpp"
#include "iroha/core/paths.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <random>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace iroha {

namespace {

constexpr u32 kChannels = 2;
constexpr f32 kClickFade = 0.01f;     // seconds: shortest fade that does not click
constexpr f32 kGainSmoothing = 0.01f; // seconds: how fast a voice follows its gains
constexpr f32 kLimit = 0.98f;         // the limiter keeps the mix below this
constexpr f32 kLimiterRelease = 0.2f; // seconds
constexpr f32 kPanWidth = 0.8f;       // of a sound right beside the listener: about 10 dB between the ears

struct EarGains {
    f32 left = 1.f;
    f32 right = 1.f;
};

// Constant power (left² + right² = 2); in the middle both are 1, like a sound without a position.
EarGains panGains(f32 pan, f32 width) {
    const f32 p = std::clamp(pan, -1.f, 1.f) * width;
    return {std::sqrt(1.f - p), std::sqrt(1.f + p)};
}

/// A gain for each ear, smoothed per sample: the last step of every voice, and every bus.
/// (Not miniaudio's groups: their fades cut off a mix of voices above full scale, which is
/// for the limiter to bring down.)
struct EarNode {
    ma_node_base base{}; // must be first
    std::atomic<f32> left{1.f};
    std::atomic<f32> right{1.f};
    std::atomic<bool> mono{false}; // positioned: both ears hear the same signal

    // Mixer thread.
    f32 currentLeft = 0.f;
    f32 currentRight = 0.f;
    f32 follow = 1.f; // share of the way to the target per sample
    bool fresh = true;
};

void processEars(ma_node* node, const float** framesIn, ma_uint32* frameCountIn, float** framesOut, ma_uint32* frameCountOut) {
    auto& e = *static_cast<EarNode*>(node);
    const f32 l = e.left.load(std::memory_order_relaxed);
    const f32 r = e.right.load(std::memory_order_relaxed);
    const bool mono = e.mono.load(std::memory_order_relaxed);
    if (e.fresh) {
        e.currentLeft = l;
        e.currentRight = r;
        e.fresh = false;
    }
    const u32 frames = std::min(*frameCountIn, *frameCountOut);
    const f32* in = framesIn[0];
    f32* out = framesOut[0];
    for (u32 i = 0; i < frames; ++i) {
        e.currentLeft += (l - e.currentLeft) * e.follow;
        e.currentRight += (r - e.currentRight) * e.follow;
        f32 a = in[i * 2];
        f32 b = in[i * 2 + 1];
        if (mono) a = b = 0.5f * (a + b);
        out[i * 2] = a * e.currentLeft;
        out[i * 2 + 1] = b * e.currentRight;
    }
    *frameCountIn = frames;
    *frameCountOut = frames;
}

ma_node_vtable kEarVtable = {processEars, nullptr, 1, 1, 0};

ma_result initEars(EarNode& e, ma_engine& engine, u32 sampleRate) {
    const ma_uint32 channels = kChannels;
    ma_node_config nc = ma_node_config_init();
    nc.vtable = &kEarVtable;
    nc.pInputChannels = &channels;
    nc.pOutputChannels = &channels;
    e.follow = 1.f - std::exp(-1.f / (kGainSmoothing * static_cast<f32>(sampleRate)));
    return ma_node_init(ma_engine_get_node_graph(&engine), &nc, nullptr, &e);
}

std::string describe(ma_result r) { return ma_result_description(r); }

} // namespace

// -- Decoding ---------------------------------------------------------------------------------

namespace assets {

Expected<SoundData> decodeSound(std::span<const u8> bytes) {
    if (bytes.empty()) return makeError(ErrorCode::InvalidArgument, "decodeSound: no data");
    ma_decoder_config config = ma_decoder_config_init(ma_format_f32, 0, 0);
    ma_uint64 frames = 0;
    void* pcm = nullptr;
    const ma_result r = ma_decode_memory(bytes.data(), bytes.size(), &config, &frames, &pcm);
    if (r != MA_SUCCESS) return makeError(ErrorCode::ParseError, "not a WAV, FLAC, MP3 or Ogg Vorbis sound ({})", describe(r));
    SoundData data;
    data.channels = config.channels;
    data.sampleRate = config.sampleRate;
    const auto* samples = static_cast<const f32*>(pcm);
    data.samples.assign(samples, samples + frames * config.channels);
    ma_free(pcm, nullptr);
    if (data.samples.empty()) return makeError(ErrorCode::ParseError, "the sound is empty");
    return data;
}

Expected<SoundData> loadSound(const std::filesystem::path& path) {
    auto bytes = paths::readBinaryFile(path);
    if (!bytes) return tl::unexpected(bytes.error());
    auto data = decodeSound(*bytes);
    if (!data) return makeError(data.error().code, "'{}': {}", path.string(), data.error().message);
    return data;
}

} // namespace assets

std::string_view toString(AudioBus bus) {
    switch (bus) {
        case AudioBus::Effects: return "effects";
        case AudioBus::Music: return "music";
        case AudioBus::Ambience: return "ambience";
        case AudioBus::Speech: return "speech";
        case AudioBus::Interface: return "interface";
    }
    return "?";
}

f32 decibelsToGain(f32 decibels) { return std::pow(10.f, decibels / 20.f); }
f32 gainToDecibels(f32 gain) { return 20.f * std::log10(std::max(gain, 1e-6f)); }

// -- Implementation ---------------------------------------------------------------------------

struct Audio::Impl {
    struct Sound {
        u32 generation = 0;
        bool used = false;
        std::string name;
        std::vector<ma_int16> samples; // at the mix's rate; empty: streamed from `path`
        u32 channels = 1;
        std::filesystem::path path;
        f64 duration = 0.0;
        [[nodiscard]] bool streamed() const { return samples.empty(); }
    };

    struct Voice {
        ma_audio_buffer_ref buffer{}; // reads the sound's samples (not streamed)
        ma_sound sound{};
        EarNode ears;
        SoundHandle source;
        SoundPlay how;
        f32 volume = 1.f; // now, on its way to how.volume
        f32 volumeRate = 0.f; // per second, 0 = at once
        f32 audible = 0.f;
        bool paused = false;
        bool halted = false; // paused after its start: it has a stop time to take back
        bool stopping = false;
        ma_uint64 stopFrame = 0;
        u64 order = 0;
    };

    struct Slot {
        u32 generation = 0;
        std::unique_ptr<Voice> voice;
    };

    AudioConfig config;
    ma_engine engine{};
    bool engineReady = false;
    std::array<EarNode, kAudioBusCount> buses;
    u32 busesReady = 0;
    std::array<f32, kAudioBusCount> busVolumes{};
    std::array<bool, kAudioBusCount> busPauses{};
    std::vector<Sound> sounds;
    std::vector<Slot> slots;
    AudioListener listener;
    bool suspended = false;
    u32 stolen = 0;
    u64 started = 0;
    f32 peakLeft = 0.f, peakRight = 0.f;
    std::minstd_rand random{20231};
    std::string deviceName;

    // Shared with the mixer thread.
    std::atomic<f32> master{1.f};
    std::atomic<f32> mixPeakLeft{0.f}, mixPeakRight{0.f}, limiter{1.f};
    // Mixer thread.
    f32 currentMaster = 1.f;
    f32 limiterGain = 1.f;

    [[nodiscard]] ma_uint64 frames(f64 seconds) const {
        return static_cast<ma_uint64>(std::max(seconds, 0.0) * config.sampleRate + 0.5);
    }
    [[nodiscard]] ma_uint64 now() const { return ma_engine_get_time_in_pcm_frames(&engine); }
    [[nodiscard]] Sound* sound(SoundHandle h) {
        return h.index < sounds.size() && sounds[h.index].used && sounds[h.index].generation == h.generation ? &sounds[h.index] : nullptr;
    }
    /// The voice, unless it is gone or on its way out.
    [[nodiscard]] Voice* voice(VoiceHandle h) const {
        if (h.index >= slots.size() || slots[h.index].generation != h.generation) return nullptr;
        Voice* v = slots[h.index].voice.get();
        return v && !v->stopping ? v : nullptr;
    }

    static void onProcess(void* user, float* out, ma_uint64 frameCount) { static_cast<Impl*>(user)->finishMix(out, frameCount); }

    /// Master volume, limiter and meters.
    void finishMix(f32* out, ma_uint64 frameCount) {
        const f32 target = master.load(std::memory_order_relaxed);
        const f32 follow = 1.f - std::exp(-1.f / (kGainSmoothing * static_cast<f32>(config.sampleRate)));
        const f32 release = 1.f - std::exp(-1.f / (kLimiterRelease * static_cast<f32>(config.sampleRate)));
        f32 pl = 0.f, pr = 0.f, lowest = 1.f;
        for (ma_uint64 i = 0; i < frameCount; ++i) {
            currentMaster += (target - currentMaster) * follow;
            f32& l = out[i * 2];
            f32& r = out[i * 2 + 1];
            l *= currentMaster;
            r *= currentMaster;
            const f32 loud = std::max(std::abs(l), std::abs(r));
            limiterGain += (1.f - limiterGain) * release;
            if (loud * limiterGain > kLimit) limiterGain = kLimit / loud;
            l *= limiterGain;
            r *= limiterGain;
            lowest = std::min(lowest, limiterGain);
            pl = std::max(pl, std::abs(l));
            pr = std::max(pr, std::abs(r));
        }
        limiter.store(lowest, std::memory_order_relaxed);
        // update() takes these and sets them back to 0; losing one block's peak in between is harmless.
        if (pl > mixPeakLeft.load(std::memory_order_relaxed)) mixPeakLeft.store(pl, std::memory_order_relaxed);
        if (pr > mixPeakRight.load(std::memory_order_relaxed)) mixPeakRight.store(pr, std::memory_order_relaxed);
    }

    void setBusGain(usize bus) {
        const f32 g = busPauses[bus] ? 0.f : busVolumes[bus];
        buses[bus].left.store(g, std::memory_order_relaxed);
        buses[bus].right.store(g, std::memory_order_relaxed);
    }

    void setEars(Voice& v) {
        EarGains g;
        f32 volume = v.volume;
        if (v.how.position) {
            const glm::vec3 to = *v.how.position - listener.position;
            const f32 distance = glm::length(to);
            volume *= distanceGain(distance, v.how.minDistance, v.how.maxDistance, v.how.rolloff);
            const glm::vec3 side = glm::cross(listener.forward, listener.up);
            const f32 sideLength = glm::length(side);
            if (distance > 1e-4f && sideLength > 1e-6f) {
                // Inside the source it comes from all around.
                const f32 beside = std::min(distance / std::max(v.how.minDistance, 1e-3f), 1.f);
                g = panGains(glm::dot(to, side) / (distance * sideLength) * beside, kPanWidth);
            }
        } else {
            g = panGains(v.how.pan, 1.f);
        }
        v.audible = volume;
        v.ears.mono.store(v.how.position.has_value(), std::memory_order_relaxed);
        v.ears.left.store(g.left * volume, std::memory_order_relaxed);
        v.ears.right.store(g.right * volume, std::memory_order_relaxed);
    }

    [[nodiscard]] SoundHandle add(Sound s) {
        u32 index = 0;
        while (index < sounds.size() && sounds[index].used) ++index;
        if (index == sounds.size()) sounds.emplace_back();
        s.generation = sounds[index].generation;
        s.used = true;
        sounds[index] = std::move(s);
        return {index, sounds[index].generation};
    }

    void release(Slot& slot) {
        if (!slot.voice) return;
        Voice& v = *slot.voice;
        ma_sound_uninit(&v.sound); // waits until the mixer is done with it
        ma_node_uninit(&v.ears, nullptr);
        if (const Sound* s = sound(v.source); s && !s->streamed()) ma_audio_buffer_ref_uninit(&v.buffer);
        slot.voice.reset();
        ++slot.generation;
    }

    void stop(Voice& v, f32 fade) {
        if (v.stopping) return;
        v.stopping = true;
        const ma_uint64 length = v.paused ? 0 : frames(std::max(fade, kClickFade));
        v.stopFrame = now() + length;
        if (!v.paused) ma_sound_stop_with_fade_in_pcm_frames(&v.sound, length);
    }

    /// A free slot, taking the least important voice's if there is none.
    [[nodiscard]] Slot* freeSlot(i32 priority, f32 audible) {
        Slot* least = nullptr;
        for (Slot& s : slots) {
            if (!s.voice) return &s;
            const auto rank = [](const Voice& v) { return std::tuple(!v.stopping, v.how.priority, v.audible, v.order); };
            if (!least || rank(*s.voice) < rank(*least->voice)) least = &s;
        }
        if (!least) return nullptr;
        const Voice& v = *least->voice;
        if (!v.stopping && std::pair(v.how.priority, v.audible) > std::pair(priority, audible)) return nullptr;
        ++stolen;
        release(*least);
        return least;
    }

    ~Impl() {
        // Sound memory outlives the voices, and the voices the buses and the engine.
        if (engineReady) ma_engine_stop(&engine);
        for (Slot& s : slots) release(s);
        for (u32 i = 0; i < busesReady; ++i) ma_node_uninit(&buses[i], nullptr);
        if (engineReady) ma_engine_uninit(&engine);
    }
};

Audio::Audio() : impl_(std::make_unique<Impl>()) {}
Audio::~Audio() = default;

Expected<std::unique_ptr<Audio>> Audio::create(const AudioConfig& config) {
    if (config.sampleRate < 8000 || config.sampleRate > 192000) {
        return makeError(ErrorCode::InvalidArgument, "AudioConfig::sampleRate {} is outside 8000 to 192000 Hz", config.sampleRate);
    }
    if (config.maxVoices == 0) return makeError(ErrorCode::InvalidArgument, "AudioConfig::maxVoices is 0");
    std::unique_ptr<Audio> audio(new Audio());
    Impl& d = *audio->impl_;
    d.config = config;
    d.master = d.currentMaster = std::max(config.masterVolume, 0.f);

    ma_engine_config ec = ma_engine_config_init();
    ec.channels = kChannels;
    ec.sampleRate = config.sampleRate;
    ec.noDevice = config.device ? MA_FALSE : MA_TRUE;
    ec.noAutoStart = MA_TRUE;
    ec.onProcess = &Impl::onProcess;
    ec.pProcessUserData = &d;
    if (const ma_result r = ma_engine_init(&ec, &d.engine); r != MA_SUCCESS) {
        return makeError(ErrorCode::PlatformError, "could not start the sound mixer: {}", describe(r));
    }
    d.engineReady = true;
    for (u32 i = 0; i < kAudioBusCount; ++i) {
        ma_result r = initEars(d.buses[i], d.engine, config.sampleRate);
        if (r == MA_SUCCESS) r = ma_node_attach_output_bus(&d.buses[i], 0, ma_engine_get_endpoint(&d.engine), 0);
        if (r != MA_SUCCESS) {
            return makeError(ErrorCode::PlatformError, "could not create the {} bus: {}", toString(static_cast<AudioBus>(i)), describe(r));
        }
        ++d.busesReady;
        d.busVolumes[i] = 1.f;
    }
    d.slots.resize(config.maxVoices);

    if (config.device) {
        if (const ma_result r = ma_engine_start(&d.engine); r != MA_SUCCESS) {
            return makeError(ErrorCode::PlatformError, "could not start the sound device: {}", describe(r));
        }
        ma_device* device = ma_engine_get_device(&d.engine);
        const ma_backend backend = device->pContext->backend;
        if (backend == ma_backend_null) {
            log::warn("Sound: no device found, playing silently");
        } else {
            std::array<char, MA_MAX_DEVICE_NAME_LENGTH + 1> name{};
            ma_device_get_name(device, ma_device_type_playback, name.data(), name.size(), nullptr);
            d.deviceName = name.data();
            log::info("Sound: '{}' ({}), {} Hz", d.deviceName, ma_get_backend_name(backend), config.sampleRate);
        }
    }
    return audio;
}

// -- Sounds -----------------------------------------------------------------------------------

Expected<SoundHandle> Audio::load(const std::filesystem::path& path, const SoundLoad& how) {
    const std::string name = how.name.empty() ? path.filename().string() : how.name;
    if (!how.stream) {
        auto data = assets::loadSound(path);
        if (!data) return tl::unexpected(data.error());
        return create(*data, name);
    }
    ma_decoder decoder;
    ma_decoder_config config = ma_decoder_config_init(ma_format_unknown, 0, 0);
#if defined(_WIN32)
    const ma_result r = ma_decoder_init_file_w(path.c_str(), &config, &decoder);
#else
    const ma_result r = ma_decoder_init_file(path.c_str(), &config, &decoder);
#endif
    if (r != MA_SUCCESS) {
        std::error_code ec;
        const bool exists = std::filesystem::exists(path, ec);
        return makeError(exists ? ErrorCode::ParseError : ErrorCode::NotFound, "cannot stream '{}': {}", path.string(), describe(r));
    }
    Impl::Sound s;
    s.name = name;
    s.path = path;
    s.channels = decoder.outputChannels;
    ma_uint64 length = 0;
    if (ma_decoder_get_length_in_pcm_frames(&decoder, &length) == MA_SUCCESS && decoder.outputSampleRate > 0) {
        s.duration = static_cast<f64>(length) / decoder.outputSampleRate;
    }
    ma_decoder_uninit(&decoder);
    return impl_->add(std::move(s));
}

Expected<SoundHandle> Audio::create(const SoundData& data, std::string_view name) {
    if (data.channels == 0 || data.channels > 2) {
        return makeError(ErrorCode::InvalidArgument, "sound '{}' has {} channels; 1 or 2 are supported", name, data.channels);
    }
    if (data.frames() == 0 || data.sampleRate == 0) return makeError(ErrorCode::InvalidArgument, "sound '{}' is empty", name);
    Impl& d = *impl_;
    Impl::Sound s;
    s.name = name;
    s.channels = data.channels;
    s.duration = data.duration();
    const ma_uint64 framesIn = data.frames();
    const ma_uint64 framesOut =
        ma_convert_frames(nullptr, 0, ma_format_s16, data.channels, d.config.sampleRate, data.samples.data(), framesIn, ma_format_f32, data.channels, data.sampleRate);
    s.samples.resize(framesOut * data.channels);
    const ma_uint64 written = ma_convert_frames(s.samples.data(), framesOut, ma_format_s16, data.channels, d.config.sampleRate, data.samples.data(), framesIn,
                                                ma_format_f32, data.channels, data.sampleRate);
    s.samples.resize(written * data.channels);
    if (s.samples.empty()) return makeError(ErrorCode::InvalidArgument, "sound '{}' could not be converted to {} Hz", name, d.config.sampleRate);
    return d.add(std::move(s));
}

void Audio::destroy(SoundHandle sound) {
    Impl& d = *impl_;
    Impl::Sound* s = d.sound(sound);
    if (!s) return;
    for (Impl::Slot& slot : d.slots) {
        if (slot.voice && slot.voice->source == sound) d.release(slot);
    }
    const u32 generation = s->generation + 1;
    *s = {};
    s->generation = generation;
}

bool Audio::valid(SoundHandle sound) const { return impl_->sound(sound) != nullptr; }

f64 Audio::duration(SoundHandle sound) const {
    const Impl::Sound* s = impl_->sound(sound);
    return s ? s->duration : 0.0;
}

// -- Voices -----------------------------------------------------------------------------------

VoiceHandle Audio::play(SoundHandle sound, const SoundPlay& how) {
    Impl& d = *impl_;
    const Impl::Sound* s = d.sound(sound);
    if (!s) {
        log::warn("Audio::play: not a sound");
        return {};
    }
    auto voice = std::make_unique<Impl::Voice>();
    Impl::Voice& v = *voice;
    v.source = sound;
    v.how = how;
    std::uniform_real_distribution<f32> unit(0.f, 1.f);
    if (how.pitchVariation > 0.f) v.how.pitch *= 1.f + how.pitchVariation * (2.f * unit(d.random) - 1.f);
    if (how.volumeVariation > 0.f) v.how.volume *= 1.f - std::min(how.volumeVariation, 1.f) * unit(d.random);
    v.volume = v.how.volume;
    v.order = ++d.started;
    d.setEars(v);
    Impl::Slot* slot = d.freeSlot(how.priority, v.audible);
    if (!slot) return {};

    if (const ma_result r = initEars(v.ears, d.engine, d.config.sampleRate); r != MA_SUCCESS) {
        log::warn("Could not play '{}': {}", s->name, describe(r));
        return {};
    }
    ma_node_attach_output_bus(&v.ears, 0, &d.buses[static_cast<usize>(how.bus)], 0);

    ma_sound_config sc = ma_sound_config_init_2(&d.engine);
    sc.flags = MA_SOUND_FLAG_NO_SPATIALIZATION | (how.loop ? static_cast<ma_uint32>(MA_SOUND_FLAG_LOOPING) : 0u);
    sc.pInitialAttachment = &v.ears;
    ma_result r = MA_SUCCESS;
    if (s->streamed()) {
        sc.flags |= MA_SOUND_FLAG_STREAM;
#if defined(_WIN32)
        sc.pFilePathW = s->path.c_str();
#else
        sc.pFilePath = s->path.c_str();
#endif
    } else {
        r = ma_audio_buffer_ref_init(ma_format_s16, s->channels, s->samples.data(), s->samples.size() / s->channels, &v.buffer);
        v.buffer.sampleRate = d.config.sampleRate;
        sc.pDataSource = &v.buffer;
    }
    if (r == MA_SUCCESS) r = ma_sound_init_ex(&d.engine, &sc, &v.sound);
    if (r != MA_SUCCESS) {
        log::warn("Could not play '{}': {}", s->name, describe(r));
        ma_node_uninit(&v.ears, nullptr);
        return {};
    }
    ma_sound_set_pitch(&v.sound, std::max(v.how.pitch, 0.01f));
    slot->voice = std::move(voice);
    const VoiceHandle handle{static_cast<u32>(slot - d.slots.data()), slot->generation};
    if (how.startAt > 0.f) seek(handle, how.startAt);
    if (how.fadeIn > 0.f) {
        ma_sound_set_fade_in_pcm_frames(&v.sound, 0.f, 1.f, d.frames(how.fadeIn));
    }
    if (how.delay > 0.f) ma_sound_set_start_time_in_pcm_frames(&v.sound, d.now() + d.frames(how.delay));
    v.paused = how.paused;
    if (!v.paused) ma_sound_start(&v.sound);
    return handle;
}

void Audio::stop(VoiceHandle voice, f32 fade) {
    if (Impl::Voice* v = impl_->voice(voice)) impl_->stop(*v, fade);
}

void Audio::stopAll(f32 fade) {
    for (Impl::Slot& s : impl_->slots) {
        if (s.voice) impl_->stop(*s.voice, fade);
    }
}

void Audio::stopAll(AudioBus bus, f32 fade) {
    for (Impl::Slot& s : impl_->slots) {
        if (s.voice && s.voice->how.bus == bus) impl_->stop(*s.voice, fade);
    }
}

bool Audio::playing(VoiceHandle voice) const { return impl_->voice(voice) != nullptr; }

void Audio::setPaused(VoiceHandle voice, bool paused) {
    Impl::Voice* v = impl_->voice(voice);
    if (!v || v->paused == paused) return;
    v->paused = paused;
    const ma_uint64 fade = impl_->frames(kClickFade);
    if (paused) {
        ma_sound_stop_with_fade_in_pcm_frames(&v->sound, fade);
        v->halted = true;
        return;
    }
    if (v->halted) {
        const bool begun = ma_sound_get_time_in_pcm_frames(&v->sound) > 0; // else its delay is not over
        ma_sound_reset_stop_time_and_fade(&v->sound);
        ma_sound_set_fade_in_pcm_frames(&v->sound, 0.f, 1.f, begun ? fade : std::max(fade, impl_->frames(v->how.fadeIn)));
        v->halted = false;
    }
    ma_sound_start(&v->sound);
}

bool Audio::paused(VoiceHandle voice) const {
    const Impl::Voice* v = impl_->voice(voice);
    return v && v->paused;
}

void Audio::setVolume(VoiceHandle voice, f32 volume, f32 seconds) {
    Impl::Voice* v = impl_->voice(voice);
    if (!v) return;
    v->how.volume = std::max(volume, 0.f);
    v->volumeRate = seconds > 0.f ? std::abs(v->how.volume - v->volume) / seconds : 0.f;
}

void Audio::setPitch(VoiceHandle voice, f32 pitch) {
    Impl::Voice* v = impl_->voice(voice);
    if (!v) return;
    v->how.pitch = std::max(pitch, 0.01f);
    ma_sound_set_pitch(&v->sound, v->how.pitch);
}

void Audio::setPan(VoiceHandle voice, f32 pan) {
    if (Impl::Voice* v = impl_->voice(voice)) v->how.pan = pan;
}

void Audio::setPosition(VoiceHandle voice, const glm::vec3& position) {
    if (Impl::Voice* v = impl_->voice(voice)) v->how.position = position;
}

void Audio::setDistances(VoiceHandle voice, f32 minDistance, f32 maxDistance, f32 rolloff) {
    Impl::Voice* v = impl_->voice(voice);
    if (!v) return;
    v->how.minDistance = minDistance;
    v->how.maxDistance = maxDistance;
    v->how.rolloff = rolloff;
}

void Audio::setLoop(VoiceHandle voice, bool loop) {
    Impl::Voice* v = impl_->voice(voice);
    if (!v) return;
    v->how.loop = loop;
    ma_sound_set_looping(&v->sound, loop ? MA_TRUE : MA_FALSE);
}

void Audio::seek(VoiceHandle voice, f64 seconds) {
    if (Impl::Voice* v = impl_->voice(voice)) ma_sound_seek_to_second(&v->sound, static_cast<f32>(std::max(seconds, 0.0)));
}

f64 Audio::time(VoiceHandle voice) const {
    const Impl::Voice* v = impl_->voice(voice);
    f32 seconds = 0.f;
    if (v) ma_sound_get_cursor_in_seconds(&v->sound, &seconds);
    return seconds;
}

f32 Audio::audibility(VoiceHandle voice) const {
    const Impl::Voice* v = impl_->voice(voice);
    return v ? v->audible : 0.f;
}

// -- Mix --------------------------------------------------------------------------------------

void Audio::setListener(const AudioListener& listener) { impl_->listener = listener; }
const AudioListener& Audio::listener() const { return impl_->listener; }
void Audio::setMasterVolume(f32 volume) { impl_->master = std::max(volume, 0.f); }
f32 Audio::masterVolume() const { return impl_->master; }

void Audio::setBusVolume(AudioBus bus, f32 volume) {
    const auto i = static_cast<usize>(bus);
    impl_->busVolumes[i] = std::max(volume, 0.f);
    impl_->setBusGain(i);
}

f32 Audio::busVolume(AudioBus bus) const { return impl_->busVolumes[static_cast<usize>(bus)]; }

void Audio::setBusPaused(AudioBus bus, bool paused) {
    const auto i = static_cast<usize>(bus);
    if (impl_->busPauses[i] == paused) return;
    impl_->busPauses[i] = paused;
    impl_->setBusGain(i);
    // Its voices are not read while it is stopped: they wait where they are. It stops once its
    // gain has faded out.
    EarNode& node = impl_->buses[i];
    ma_node_set_state_time(&node, ma_node_state_stopped, paused ? impl_->now() + impl_->frames(8.0 * kGainSmoothing) : ~ma_uint64{0});
}

bool Audio::busPaused(AudioBus bus) const { return impl_->busPauses[static_cast<usize>(bus)]; }

void Audio::setSuspended(bool suspended) {
    Impl& d = *impl_;
    if (d.suspended == suspended) return;
    d.suspended = suspended;
    if (!d.config.device) return;
    if (suspended) {
        const f32 master = d.master.exchange(0.f);
        std::this_thread::sleep_for(std::chrono::milliseconds(40)); // fade out, no click
        ma_engine_stop(&d.engine);
        d.master = master;
    } else {
        ma_engine_start(&d.engine);
    }
}

bool Audio::suspended() const { return impl_->suspended; }

void Audio::update(f64 dt) {
    Impl& d = *impl_;
    std::vector<std::function<void()>> finished;
    const ma_uint64 now = d.now();
    for (Impl::Slot& slot : d.slots) {
        if (!slot.voice) continue;
        Impl::Voice& v = *slot.voice;
        if (v.stopping ? now >= v.stopFrame : ma_sound_at_end(&v.sound) == MA_TRUE) {
            if (!v.stopping && v.how.onFinished) finished.push_back(std::move(v.how.onFinished));
            d.release(slot);
            continue;
        }
        if (v.volumeRate > 0.f && v.volume != v.how.volume) {
            const f32 step = v.volumeRate * static_cast<f32>(dt);
            v.volume += std::clamp(v.how.volume - v.volume, -step, step);
        } else {
            v.volume = v.how.volume;
        }
        d.setEars(v);
    }
    d.peakLeft = d.mixPeakLeft.exchange(0.f, std::memory_order_relaxed);
    d.peakRight = d.mixPeakRight.exchange(0.f, std::memory_order_relaxed);
    for (auto& f : finished) f(); // last: they may play and stop voices
}

void Audio::mix(std::span<f32> out) {
    Impl& d = *impl_;
    std::fill(out.begin(), out.end(), 0.f);
    if (d.config.device) {
        log::warn("Audio::mix: the sound device does the mixing (AudioConfig::device)");
        return;
    }
    if (!d.suspended) ma_engine_read_pcm_frames(&d.engine, out.data(), out.size() / kChannels, nullptr);
}

AudioStats Audio::stats() const {
    const Impl& d = *impl_;
    AudioStats s;
    for (const Impl::Slot& slot : d.slots) s.voices += slot.voice ? 1 : 0;
    for (const Impl::Sound& sound : d.sounds) {
        s.sounds += sound.used ? 1 : 0;
        s.soundBytes += sound.samples.size() * sizeof(ma_int16);
    }
    s.stolen = d.stolen;
    s.peakLeft = d.peakLeft;
    s.peakRight = d.peakRight;
    s.limiterGain = d.limiter;
    s.sampleRate = d.config.sampleRate;
    s.device = d.deviceName;
    return s;
}

f32 Audio::distanceGain(f32 distance, f32 minDistance, f32 maxDistance, f32 rolloff) {
    const f32 nearest = std::max(minDistance, 1e-3f);
    if (distance <= nearest) return 1.f;
    if (distance >= maxDistance) return 0.f;
    const f32 inverse = nearest / (nearest + std::max(rolloff, 0.f) * (distance - nearest));
    const f32 t = (distance - nearest) / (maxDistance - nearest);
    const f32 window = 1.f - t * t * t * t; // down to nothing at maxDistance
    return inverse * window * window;
}

} // namespace iroha
