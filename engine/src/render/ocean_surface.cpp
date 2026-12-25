#include "ocean_surface.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <utility>

namespace iroha::sea {
namespace {

constexpr f32 kPi = std::numbers::pi_v<f32>;
constexpr f32 kTwoPi = 2.f * kPi;
constexpr f32 kGravity = 9.81f;
/// Texels per side of the grids here. A tile of 250 m then holds waves from 3.9 m on.
constexpr u32 kResolution = 128;
/// Transforms per second of the sea's time: over ten in the period of the shortest of those waves.
constexpr f64 kRate = 8.0;

f32 saturate(f32 x) { return std::clamp(x, 0.f, 1.f); }
f32 smooth(f32 a, f32 b, f32 x) {
    const f32 t = saturate((x - a) / (b - a));
    return t * t * (3.f - 2.f * t);
}

// -- passes/ocean.slang ---------------------------------------------------------------------

u32 hash(u32 x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

glm::vec2 gaussian(u32 x, u32 y, u32 cascade, u32 seed) {
    const u32 h = hash(x + hash(y + hash(cascade + hash(seed))));
    const u32 h2 = hash(h ^ 0x9e3779b9u);
    const f32 u1 = (static_cast<f32>(h >> 8) + 1.f) / 16777217.f;
    const f32 u2 = static_cast<f32>(h2 >> 8) / 16777216.f;
    const f32 r = std::sqrt(-2.f * std::log(u1));
    return {r * std::cos(kTwoPi * u2), r * std::sin(kTwoPi * u2)};
}

f32 tmaCorrection(f32 omega, f32 depth) {
    const f32 o = omega * std::sqrt(depth / kGravity);
    if (o <= 1.f) return 0.5f * o * o;
    if (o < 2.f) return 1.f - 0.5f * (2.f - o) * (2.f - o);
    return 1.f;
}

f32 jonswap(const Spectrum& p, f32 omega) {
    const f32 sigma = omega <= p.peakOmega ? 0.07f : 0.09f;
    const f32 d = omega - p.peakOmega;
    const f32 r = std::exp(-d * d / (2.f * sigma * sigma * p.peakOmega * p.peakOmega));
    const f32 inv = 1.f / omega, ratio = p.peakOmega * inv, inv2 = inv * inv, ratio2 = ratio * ratio;
    return tmaCorrection(omega, p.depth) * p.alpha * kGravity * kGravity * inv2 * inv2 * inv * std::exp(-1.25f * ratio2 * ratio2) *
           std::pow(std::max(p.gamma, 1.f), r) * std::max(1.f, omega / p.tailOmega);
}

f32 spreadNormalization(f32 s) {
    const f32 s2 = s * s, s3 = s2 * s, s4 = s3 * s;
    if (s < 5.f) return -0.000564f * s4 + 0.00776f * s3 - 0.044f * s2 + 0.192f * s + 0.163f;
    return -4.80e-08f * s4 + 1.07e-05f * s3 - 9.53e-04f * s2 + 5.90e-02f * s + 3.93e-01f;
}

f32 directionalSpread(const Spectrum& p, f32 theta, f32 omega) {
    const f32 ratio = omega / p.peakOmega;
    f32 s = omega > p.peakOmega ? 9.77f * std::pow(ratio, -2.5f) : 6.97f * std::pow(ratio, 5.f);
    s += 16.f * std::tanh(std::min(ratio, 20.f)) * p.swell * p.swell;
    return spreadNormalization(s) * std::pow(std::abs(std::cos(0.5f * theta)), 2.f * s);
}

/// Two complex numbers, transformed together.
using Pair = std::array<f32, 4>;

struct Fourier {
    std::array<u32, kResolution> reversed{};
    std::array<glm::vec2, kResolution / 2> roots{};
    Fourier() {
        constexpr int kBits = std::countr_zero(kResolution);
        for (u32 i = 0; i < kResolution; ++i) {
            for (int b = 0; b < kBits; ++b) reversed[i] |= ((i >> b) & 1u) << (kBits - 1 - b);
        }
        for (u32 i = 0; i < kResolution / 2; ++i) {
            const f32 a = kTwoPi * static_cast<f32>(i) / static_cast<f32>(kResolution);
            roots[i] = {std::cos(a), std::sin(a)};
        }
    }
    /// The inverse transform of a line, in place.
    void inverse(std::array<Pair, kResolution>& line) const {
        for (u32 i = 0; i < kResolution; ++i) {
            if (reversed[i] > i) std::swap(line[i], line[reversed[i]]);
        }
        for (u32 half = 1; half < kResolution; half *= 2) {
            const u32 stride = kResolution / (2 * half);
            for (u32 start = 0; start < kResolution; start += 2 * half) {
                for (u32 k = 0; k < half; ++k) {
                    const glm::vec2 w = roots[k * stride];
                    Pair& a = line[start + k];
                    Pair& b = line[start + k + half];
                    const Pair t{w.x * b[0] - w.y * b[1], w.x * b[1] + w.y * b[0], w.x * b[2] - w.y * b[3], w.x * b[3] + w.y * b[2]};
                    for (u32 c = 0; c < 4; ++c) {
                        b[c] = a[c] - t[c];
                        a[c] += t[c];
                    }
                }
            }
        }
    }
};

const Fourier& fourier() {
    static const Fourier f;
    return f;
}

/// Weights of a Catmull-Rom spline's four values at t in 0..1, and their derivative.
std::array<f32, 4> splineWeights(f32 t) {
    const f32 t2 = t * t, t3 = t2 * t;
    return {0.5f * (-t3 + 2.f * t2 - t), 0.5f * (3.f * t3 - 5.f * t2 + 2.f), 0.5f * (-3.f * t3 + 4.f * t2 + t), 0.5f * (t3 - t2)};
}
std::array<f32, 4> splineSlopes(f32 t) {
    const f32 t2 = t * t;
    return {0.5f * (-3.f * t2 + 4.f * t - 1.f), 0.5f * (9.f * t2 - 10.f * t), 0.5f * (-9.f * t2 + 8.f * t + 1.f), 0.5f * (3.f * t2 - 2.f * t)};
}

// -- passes/ocean_shore.slang ---------------------------------------------------------------

constexpr u32 kPhaseWrap = 1024;

f32 hash21(int x, int y) {
    u32 h = static_cast<u32>(x) * 0x8da6b343u ^ static_cast<u32>(y) * 0xd8163841u;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    h *= 0x297a2d39u;
    h ^= h >> 15;
    return static_cast<f32>(h >> 8) / 16777216.f;
}

f32 noise(glm::vec2 p) {
    const glm::vec2 f = glm::floor(p);
    glm::vec2 t = p - f;
    t = t * t * (3.f - 2.f * t);
    const int x = static_cast<int>(f.x), y = static_cast<int>(f.y);
    return glm::mix(glm::mix(hash21(x, y), hash21(x + 1, y), t.x), glm::mix(hash21(x, y + 1), hash21(x + 1, y + 1), t.x), t.y);
}

glm::vec4 smoothField(const std::vector<glm::vec4>& field, glm::uvec2 size, glm::vec2 uv) {
    const glm::vec2 n(size);
    const glm::vec2 f = glm::fract(uv * n), c = (f * (f - 1.f) + 0.5f) / n;
    const glm::vec2 a = uv - c, b = uv + c;
    return 0.25f * (sampleField(field, size, {a.x, a.y}) + sampleField(field, size, {a.x, b.y}) + sampleField(field, size, {b.x, b.y}) +
                    sampleField(field, size, {b.x, a.y}));
}

f32 waveAmplitude(const Shore& p, int i, glm::vec2 xz, f32 along) {
    const int n = i & static_cast<int>(kPhaseWrap - 1);
    const f32 single = hash21(n, 17);
    const glm::vec2 offset = glm::vec2(hash21(n, 5), hash21(n, 11)) * 512.f;
    const f32 stretch = noise(xz / along + offset);
    return std::max(1.f + p.variation * (0.6f * (single - 0.5f) + 1.3f * (stretch - 0.5f)), 0.05f);
}

} // namespace

struct Waves::Grid {
    i64 step = -1;   ///< of the period; -1 = nothing yet
    std::vector<std::vector<glm::vec4>> tiles; ///< Dx, Dz, height, -
};

Waves::Waves(std::vector<Tile> tiles) : tiles_(std::move(tiles)) {
    for (u32 i = 0; i < 5; ++i) {
        auto& g = grids_.emplace_back(std::make_unique<Grid>());
        g->tiles.assign(tiles_.size(), std::vector<glm::vec4>(kResolution * kResolution, glm::vec4(0.f)));
    }
    around_.fill(grids_[0].get());
    amplitudes_.resize(tiles_.size());
    omegas_.resize(tiles_.size());
}
Waves::~Waves() = default;

void Waves::setSpectrum(const Spectrum& spectrum, bool jump) {
    jump = jump || version_ == 0 || spectrum.period != spectrum_.period;
    spectrum_ = spectrum;
    ++version_;
    stepCount_ = std::max<i64>(static_cast<i64>(std::ceil(spectrum.period * kRate)), 4);
    stepLength_ = spectrum.period / static_cast<f64>(stepCount_);
    if (jump) {
        for (auto& g : grids_) g->step = -1;
    }
}

/// The amplitudes of every wavevector, when the spectrum changed.
void Waves::prepare() {
    if (amplitudesVersion_ == version_) return;
    amplitudesVersion_ = version_;
    const Spectrum& p = spectrum_;
    const f32 quantum = static_cast<f32>(2.0 * std::numbers::pi / p.period);
    constexpr usize kCells = static_cast<usize>(kResolution) * kResolution;
    std::vector<glm::vec2> h0(kCells);
    for (usize t = 0; t < tiles_.size(); ++t) {
        const Tile& tile = tiles_[t];
        const f32 deltaK = kTwoPi / tile.patchSize;
        const u32 skip = (tile.resolution - kResolution) / 2; // the middle of the GPU's spectrum
        auto& omegas = omegas_[t];
        omegas.assign(kCells, 0.f);
        std::fill(h0.begin(), h0.end(), glm::vec2(0.f));
        // Without the first row and column, whose opposites are not in the grid.
        for (u32 y = 1; y < kResolution; ++y) {
            for (u32 x = 1; x < kResolution; ++x) {
                const glm::vec2 k = (glm::vec2(x, y) - static_cast<f32>(kResolution / 2)) * deltaK;
                const f32 kl = glm::length(k);
                if (kl < tile.cutLow || kl >= tile.cutHigh || kl <= 1e-6f) continue;
                const f32 kd = std::min(kl * p.depth, 20.f), th = std::tanh(kd), ch = std::cosh(kd);
                const f32 omega = std::sqrt(kGravity * kl * th);
                const f32 slope = kGravity * (p.depth * kl / (ch * ch) * (kd < 20.f ? 1.f : 0.f) + th) / (2.f * omega);
                const f32 theta = std::atan2(k.y, k.x) - p.windAngle;
                const f32 spectrum = jonswap(p, omega) * directionalSpread(p, theta, omega) * std::exp(-p.shortWavesFade * p.shortWavesFade * kl * kl);
                const f32 amplitude = 0.5f * std::sqrt(spectrum * std::abs(slope) / kl * deltaK * deltaK) * p.amplitude;
                const usize i = static_cast<usize>(y) * kResolution + x;
                h0[i] = gaussian(x + skip, y + skip, tile.index, p.seed) * amplitude;
                omegas[i] = std::floor(omega / quantum) * quantum;
            }
        }
        auto& out = amplitudes_[t];
        out.resize(kCells);
        for (u32 y = 0; y < kResolution; ++y) {
            for (u32 x = 0; x < kResolution; ++x) {
                const usize i = static_cast<usize>(y) * kResolution + x;
                const usize j = static_cast<usize>((kResolution - y) % kResolution) * kResolution + (kResolution - x) % kResolution;
                out[i] = {h0[i].x, h0[i].y, h0[j].x, -h0[j].y};
            }
        }
    }
}

/// csEvolve, csFft and csAssemble, for the displacement alone.
void Waves::transform(Grid& grid, i64 step) {
    prepare();
    grid.step = step;
    const f32 time = static_cast<f32>(static_cast<f64>(step) * stepLength_);
    const Fourier& f = fourier();
    std::vector<Pair> cells(static_cast<usize>(kResolution) * kResolution);
    std::array<Pair, kResolution> line;
    for (usize t = 0; t < tiles_.size(); ++t) {
        for (u32 y = 0; y < kResolution; ++y) {
            bool any = false;
            for (u32 x = 0; x < kResolution; ++x) {
                const usize i = static_cast<usize>(y) * kResolution + x;
                const glm::vec4 a = amplitudes_[t][i];
                if (a == glm::vec4(0.f)) {
                    line[x] = {};
                    continue;
                }
                any = true;
                const f32 phase = omegas_[t][i] * time, c = std::cos(phase), s = std::sin(phase);
                const glm::vec2 h(a.x * c + a.y * s + a.z * c - a.w * s, a.y * c - a.x * s + a.z * s + a.w * c);
                const glm::vec2 k = glm::vec2(x, y) - static_cast<f32>(kResolution / 2);
                const glm::vec2 u = k / std::max(glm::length(k), 1e-6f);
                // Dx + i Dz of ih k/|k|, and the height.
                line[x] = {-h.y * u.x - h.x * u.y, h.x * u.x - h.y * u.y, h.x, h.y};
            }
            if (any) f.inverse(line);
            for (u32 x = 0; x < kResolution; ++x) cells[static_cast<usize>(y) * kResolution + x] = line[x];
        }
        for (u32 x = 0; x < kResolution; ++x) {
            for (u32 y = 0; y < kResolution; ++y) line[y] = cells[static_cast<usize>(y) * kResolution + x];
            f.inverse(line);
            for (u32 y = 0; y < kResolution; ++y) {
                const f32 sign = ((x + y) & 1u) != 0 ? -1.f : 1.f; // the zero frequency sits in the middle
                grid.tiles[t][static_cast<usize>(y) * kResolution + x] = glm::vec4(line[y][0], line[y][1], line[y][2], 0.f) * sign;
            }
        }
    }
}

void Waves::setTime(f64 time) {
    const f64 at = time / stepLength_;
    const f64 whole = std::floor(at);
    const auto wrapped = [&](i64 step) { return ((step % stepCount_) + stepCount_) % stepCount_; };
    std::array<i64, 4> wanted{};
    for (int i = 0; i < 4; ++i) wanted[static_cast<usize>(i)] = wrapped(static_cast<i64>(whole) + i - 1);
    for (usize i = 0; i < 4; ++i) {
        auto it = std::ranges::find(grids_, wanted[i], [](const auto& g) { return g->step; });
        if (it == grids_.end()) {
            it = std::ranges::find_if(grids_, [&](const auto& g) { return g->step < 0 || std::ranges::find(wanted, g->step) == wanted.end(); });
            transform(**it, wanted[i]);
        }
        around_[i] = it->get();
    }
    const f32 t = static_cast<f32>(at - whole);
    weights_ = splineWeights(t);
    slopes_ = splineSlopes(t);
    for (f32& s : slopes_) s /= static_cast<f32>(stepLength_);
}

Motion Waves::sample(usize tile, glm::vec2 xz) const {
    const Tile& t = tiles_[tile];
    // The GPU reads texel i of its grid at (i + 0.5) / N of the tile, though it holds the waves at i / N.
    const glm::vec2 q = (glm::fract(xz / t.patchSize) - 0.5f / static_cast<f32>(t.resolution)) * static_cast<f32>(kResolution);
    const glm::vec2 whole = glm::floor(q);
    const std::array<f32, 4> wx = splineWeights(q.x - whole.x), wy = splineWeights(q.y - whole.y);
    const int x0 = static_cast<int>(whole.x) - 1 + static_cast<int>(kResolution), y0 = static_cast<int>(whole.y) - 1 + static_cast<int>(kResolution);
    std::array<glm::vec4, 4> values{};
    for (usize g = 0; g < 4; ++g) {
        const glm::vec4* cells = around_[g]->tiles[tile].data();
        glm::vec4 sum(0.f);
        for (int j = 0; j < 4; ++j) {
            const glm::vec4* row = cells + (static_cast<usize>(y0 + j) % kResolution) * kResolution;
            glm::vec4 r(0.f);
            for (int i = 0; i < 4; ++i) r += row[static_cast<usize>(x0 + i) % kResolution] * wx[static_cast<usize>(i)];
            sum += r * wy[static_cast<usize>(j)];
        }
        values[g] = sum;
    }
    glm::vec4 at(0.f), change(0.f);
    for (usize g = 0; g < 4; ++g) {
        at += values[g] * weights_[g];
        change += values[g] * slopes_[g];
    }
    return {{at.x, at.z, at.y}, {change.x, change.z, change.y}};
}

glm::vec4 sampleField(const std::vector<glm::vec4>& field, glm::uvec2 size, glm::vec2 uv) {
    const glm::vec2 last = glm::vec2(size) - 1.f;
    const glm::vec2 q = glm::clamp(uv * glm::vec2(size) - 0.5f, glm::vec2(0.f), last);
    const glm::uvec2 i = glm::min(glm::uvec2(q), size - 2u);
    const glm::vec2 f = q - glm::vec2(i);
    const usize a = static_cast<usize>(i.y) * size.x + i.x, b = a + size.x;
    return glm::mix(glm::mix(field[a], field[a + 1], f.x), glm::mix(field[b], field[b + 1], f.x), f.y);
}

glm::vec3 shoreOffset(const Shore& p, const shore::Fields& fields, glm::uvec2 size, glm::vec2 xz, f32 later) {
    const glm::vec2 uv = (xz - glm::vec2(p.region)) * glm::vec2(p.region.z, p.region.w);
    const glm::vec2 edge = glm::min(uv, 1.f - uv);
    if (edge.x <= 0.f || edge.y <= 0.f) return glm::vec3(0.f);
    const f32 depth = sampleField(fields.waves, size, uv).w;
    const f32 highest = 2.f * p.runup * p.height;
    if (depth >= p.depth || depth <= -(highest + 2.f)) return glm::vec3(0.f);
    const glm::vec4 field = smoothField(fields.waves, size, uv);
    const f32 time = field.x, slope = field.z;
    const f32 reflecting = smooth(0.35f, 1.2f, slope) * std::exp(-std::max(time, 0.f) / 1.5f);
    const f32 weight = (1.f - smooth(0.3f * p.depth, p.depth, depth)) * smooth(0.f, 0.08f, std::min(edge.x, edge.y)) * (1.f - smooth(60.f, 120.f, time));
    if (weight <= 0.f) return glm::vec3(0.f);

    const glm::vec2 stride = 1.5f / glm::vec2(size);
    glm::vec2 gradient(smoothField(fields.waves, size, uv + glm::vec2(stride.x, 0.f)).x - smoothField(fields.waves, size, uv - glm::vec2(stride.x, 0.f)).x,
                       smoothField(fields.waves, size, uv + glm::vec2(0.f, stride.y)).x - smoothField(fields.waves, size, uv - glm::vec2(0.f, stride.y)).x);
    gradient *= glm::vec2(p.region.z, p.region.w) / (2.f * stride);
    glm::vec2 toward = -gradient * std::sqrt(9.81f * std::clamp(depth, 0.25f, 20.f));
    toward /= std::max(glm::length(toward), 1.f);

    const f32 along = 1.3f * 4.4f / std::max(p.frequency, 0.02f);
    const f32 lean = 0.6f * glm::dot(xz - p.center, p.lean) / std::max(p.wavelength * p.frequency, 1.f);
    const f32 x = p.phase + later + p.frequency * (std::max(time, 0.f) - lean) +
                  0.7f * p.variation * (noise(xz / along + 91.7f) + 0.35f * noise(xz * 3.1f / along + 7.3f));
    const int i = static_cast<int>(std::floor(x));
    const f32 f = x - static_cast<f32>(i);

    const f32 exposure = glm::mix(p.leeExposure, 1.f, smooth(-0.5f, 0.6f, glm::dot(toward, p.wind)));
    const f32 a0 = waveAmplitude(p, i, xz, along), a1 = waveAmplitude(p, i + 1, xz, along);
    const f32 amplitude = glm::mix(a0, a1, smooth(0.3f, 0.7f, f));
    const f32 water = std::max(depth, 0.f);
    const f32 unbroken = p.height * exposure * amplitude * std::clamp(std::pow(p.depth / std::max(water, 0.05f), 0.25f), 1.f, 1.6f);
    const f32 ratio = unbroken / std::max(0.78f * water, 1e-3f), r2 = ratio * ratio;
    const f32 height = unbroken / std::pow(1.f + r2 * r2, 0.25f);
    const f32 steep = saturate(ratio);

    const f32 sharp = glm::mix(1.f, 5.f, steep * steep);
    const f32 th = kTwoPi * f;
    const f32 c = 0.5f + 0.5f * std::cos(th - 0.75f * steep * (1.f - std::cos(th)));
    const f32 profile = std::pow(std::max(c, 1e-5f), sharp);
    const f32 mean = 1.f / std::sqrt(kPi * (sharp + 0.25f));
    const f32 beach = 1.f - reflecting;
    glm::vec3 offset(0.f);
    offset.y = height * (profile - mean) * weight * (1.f - 0.5f * reflecting);
    const glm::vec2 forward = toward * (height * steep * 0.8f * profile * weight * beach);
    offset.x = forward.x;
    offset.z = forward.y;

    const f32 surf = slope * std::sqrt(p.wavelength / std::max(p.height, 0.01f));
    const f32 reach = std::min(p.runup * p.height * exposure * a0 * std::clamp(surf, 0.25f, 1.1f), highest);
    const f32 back = (f - 0.35f) / 0.65f;
    const f32 level = reach * (f < 0.35f ? std::sin(0.5f * kPi * f / 0.35f) : 1.f - back * back);
    constexpr f32 kSheet = 0.5f;
    const f32 swash = depth > 0.f ? kSheet * level * (1.f - smooth(0.f, 1.f, depth / (1.5f * reach + 0.05f)))
                                  : std::min((1.f - kSheet) * -depth + kSheet * level, reach);
    offset.y += swash * weight * beach;
    return offset;
}

} // namespace iroha::sea
