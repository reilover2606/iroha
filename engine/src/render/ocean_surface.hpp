#pragma once

// The sea on the CPU: the same waves as passes/ocean.slang and passes/ocean_shore.slang draw, for whoever has to know
// where the water is (Ocean::surfaceAt). Same spectrum, same random numbers, but only the waves long enough to move
// things. Internal to the renderer.

#include "iroha/core/types.hpp"
#include "ocean_shore.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <memory>
#include <vector>

namespace iroha::sea {

/// What the open sea's waves depend on: a copy of what the GPU gets.
struct Spectrum {
    f32 windSpeed = 5.f, windAngle = 0.f, depth = 500.f, alpha = 0.f, peakOmega = 1.f, tailOmega = 1.f, gamma = 3.3f, swell = 0.f;
    f32 shortWavesFade = 0.f, amplitude = 1.f;
    f64 period = 200.0;
    u32 seed = 1;
};

/// One cascade.
struct Tile {
    f32 patchSize = 250.f;
    f32 cutLow = 0.f, cutHigh = 1e9f; ///< rad/m
    u32 resolution = 256;             ///< of the GPU's
    u32 index = 0;                    ///< cascade
};

struct Motion {
    glm::vec3 offset{0.f};
    glm::vec3 velocity{0.f};
};

/// The open sea's waves longer than about 4 m. They are transformed a few times per second of sea time and interpolated.
class Waves {
public:
    explicit Waves(std::vector<Tile> tiles);
    ~Waves();
    Waves(const Waves&) = delete;
    Waves& operator=(const Waves&) = delete;

    /// `jump`: use it at once, rather than from the next transform on.
    void setSpectrum(const Spectrum& spectrum, bool jump);
    /// The time to sample at, in seconds within the period.
    void setTime(f64 time);
    [[nodiscard]] usize tileCount() const { return tiles_.size(); }
    [[nodiscard]] const Tile& tile(usize i) const { return tiles_[i]; }
    /// The water that rests at `xz`. The horizontal part is for a choppiness of 1.
    [[nodiscard]] Motion sample(usize tile, glm::vec2 xz) const;

private:
    struct Grid;
    void prepare();
    void transform(Grid& grid, i64 step);

    std::vector<Tile> tiles_;
    Spectrum spectrum_;
    u32 version_ = 0, amplitudesVersion_ = 0;
    f64 stepLength_ = 0.125;
    i64 stepCount_ = 1600;
    std::array<f32, 4> weights_{}, slopes_{}; ///< of the four grids around the time, and their change per second
    std::array<const Grid*, 4> around_{};
    std::vector<std::unique_ptr<Grid>> grids_;
    std::vector<std::vector<glm::vec4>> amplitudes_; ///< per tile and wavevector: h0, conj(h0(-k))
    std::vector<std::vector<f32>> omegas_;
};

/// The waves at the shore now: ShoreParams of the shader.
struct Shore {
    glm::vec4 region{0.f};
    glm::vec2 wind{1.f, 0.f}, center{0.f}, lean{0.f};
    f32 phase = 0.f, frequency = 0.f, height = 0.f, wavelength = 1.f, depth = 1.f, runup = 1.f, variation = 1.f, leeExposure = 0.25f;
};

/// A field's value at `uv`, as the sampler LinearClamp gives it.
[[nodiscard]] glm::vec4 sampleField(const std::vector<glm::vec4>& field, glm::uvec2 size, glm::vec2 uv);

/// The offset csShore gives the water at `xz`, `phase` waves later than `shore` says.
[[nodiscard]] glm::vec3 shoreOffset(const Shore& shore, const shore::Fields& fields, glm::uvec2 size, glm::vec2 xz, f32 later);

} // namespace iroha::sea
