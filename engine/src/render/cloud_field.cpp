#include "cloud_field.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

namespace iroha {

namespace {

f32 saturate(f32 v) { return std::clamp(v, 0.f, 1.f); }
f32 smoothstep(f32 a, f32 b, f32 v) {
    const f32 t = saturate((v - a) / (b - a));
    return t * t * (3.f - 2.f * t);
}
u32 wrap(i32 v, u32 size) { return static_cast<u32>(v) & (size - 1u); } // sizes are powers of two

} // namespace

void CloudField::setNoise(const u8* shape, u32 shapeSize, const u8* detail, u32 detailSize, const u16* weather, u32 weatherSize) {
    shapeSize_ = shapeSize;
    detailSize_ = detailSize;
    weatherSize_ = weatherSize;
    const usize shapes = static_cast<usize>(shapeSize) * shapeSize * shapeSize, details = static_cast<usize>(detailSize) * detailSize * detailSize;
    shape_.resize(shapes);
    for (usize i = 0; i < shapes; ++i) shape_[i] = {shape[i], 0};
    detail_.resize(details);
    for (usize i = 0; i < details; ++i) detail_[i] = {detail[2 * i], detail[2 * i + 1]};
    const usize cells = static_cast<usize>(weatherSize) * weatherSize;
    weather_.resize(cells);
    for (usize i = 0; i < cells; ++i) {
        for (int c = 0; c < 4; ++c) weather_[i][c] = glm::unpackHalf1x16(weather[4 * i + static_cast<usize>(c)]);
    }
}

void CloudField::setFrame(const gpu::Clouds& clouds, const glm::vec3& camera, const u32* map) {
    clouds_ = clouds;
    camera_ = camera;
    active_ = true;
    if (clouds.map == gpu::kNoIndex) {
        map_.clear();
    } else if (map) {
        map_.resize(static_cast<usize>(kMapSize) * kMapSize);
        for (usize i = 0; i < map_.size(); ++i)
            map_[i] = glm::vec3(static_cast<f32>(map[i] & 255u), static_cast<f32>((map[i] >> 8) & 255u), static_cast<f32>((map[i] >> 16) & 255u)) / 255.f;
    }
}

glm::vec4 CloudField::weather(glm::vec2 uv) const {
    const glm::vec2 p = uv * static_cast<f32>(weatherSize_) - 0.5f;
    const glm::vec2 base = glm::floor(p), f = p - base;
    const i32 x = static_cast<i32>(base.x), y = static_cast<i32>(base.y);
    auto at = [&](i32 i, i32 j) { return weather_[static_cast<usize>(wrap(y + j, weatherSize_)) * weatherSize_ + wrap(x + i, weatherSize_)]; };
    return glm::mix(glm::mix(at(0, 0), at(1, 0), f.x), glm::mix(at(0, 1), at(1, 1), f.x), f.y);
}

glm::vec2 CloudField::noise(const std::vector<glm::u8vec2>& texels, u32 size, glm::vec3 uvw) const {
    const glm::vec3 p = uvw * static_cast<f32>(size) - 0.5f;
    const glm::vec3 base = glm::floor(p), f = p - base;
    const glm::ivec3 b(base);
    glm::vec2 sum(0.f);
    for (int k = 0; k < 8; ++k) {
        const glm::ivec3 o(k & 1, (k >> 1) & 1, k >> 2);
        const glm::vec3 w = glm::mix(1.f - f, f, glm::vec3(o));
        const usize i = (static_cast<usize>(wrap(b.z + o.z, size)) * size + wrap(b.y + o.y, size)) * size + wrap(b.x + o.x, size);
        sum += glm::vec2(texels[i]) * (w.x * w.y * w.z);
    }
    return sum / 255.f;
}

// cloudLayerAt in the shader, step by step.
f32 CloudField::layerAt(const gpu::CloudLayerData& l, const glm::vec3& rel, f32 altitude, f32 width) const {
    f32 h = (altitude - l.shape.x) / l.shape.y;
    if (h <= 0.f || h >= 1.f) return 0.f;
    const glm::vec2 xz = glm::vec2(rel.x, rel.z) - glm::vec2(l.lean) * h;
    const glm::vec2 q(l.pattern.x * xz.x + l.pattern.y * xz.y, l.pattern.z * xz.x + l.pattern.w * xz.y);
    f32 coverage = l.shape.z, tall = 1.f, rain = l.regions.w;
    if (l.cells.w > 0.f) {
        const f32 region = weather(glm::vec2(l.regions) + q * l.regions.z).y;
        coverage += l.cells.w * (region * 2.f - 1.f) * std::min(coverage, 1.f - coverage);
    }
    if (l.motion.w > 0.f && !map_.empty()) {
        const glm::vec2 uv = (glm::vec2(camera_.x + rel.x, camera_.z + rel.z) - glm::vec2(clouds_.mapRegion)) *
                             glm::vec2(clouds_.mapRegion.z, clouds_.mapRegion.w);
        const f32 weight = smoothstep(0.f, 0.05f, 0.5f - std::abs(uv.x - 0.5f)) * smoothstep(0.f, 0.05f, 0.5f - std::abs(uv.y - 0.5f));
        if (weight > 0.f) {
            const glm::vec2 p = glm::clamp(uv * static_cast<f32>(kMapSize) - 0.5f, 0.f, static_cast<f32>(kMapSize - 1));
            const glm::uvec2 a(p), b = glm::min(a + 1u, glm::uvec2(kMapSize - 1));
            const glm::vec2 f = p - glm::vec2(a);
            auto at = [&](u32 x, u32 y) { return map_[static_cast<usize>(y) * kMapSize + x]; };
            const glm::vec3 m = glm::mix(glm::mix(at(a.x, a.y), at(b.x, a.y), f.x), glm::mix(at(a.x, b.y), at(b.x, b.y), f.x), f.y);
            coverage = glm::mix(coverage, m.x, weight);
            tall = glm::mix(1.f, m.y, weight);
            rain = saturate(rain + m.z * weight);
        }
    }
    if (coverage <= 0.f || tall <= 0.01f) return 0.f;
    h /= tall;
    if (h >= 1.f) return 0.f;

    const f32 soft = std::max(l.form.w, 0.02f);
    const f32 pattern = weather(glm::vec2(l.cells) + q * l.cells.z).x;
    auto cellsWith = [&](f32 spread) { return saturate((pattern + spread - (1.f - coverage - 0.85f * soft * std::pow(coverage, 0.7f))) / soft); };
    const f32 cells = cellsWith(0.f);
    const f32 top = glm::mix(1.f, std::pow(cells, 0.7f), l.form.x);
    const f32 hh = h / std::max(top, 0.02f);
    f32 profile = cells * smoothstep(0.f, l.form.y, h) * saturate((1.f - hh) / l.form.z);
    if (l.detail.w > 0.f) {
        const f32 lid = smoothstep(0.66f, 0.84f, h) * (1.f - smoothstep(0.93f, 1.f, h));
        if (lid > 0.f) profile = std::max(profile, cellsWith(0.3f * l.detail.w * lid) * lid * 0.7f);
    }
    if (profile <= 0.f) return 0.f;

    const glm::vec3 p(q.x, altitude, q.y);
    const f32 cut = (1.f - noise(shape_, shapeSize_, glm::vec3(l.billow) + p * l.billow.w).x) * l.detail.x;
    f32 d = saturate((profile - cut) / std::max(1.f - cut, 0.05f));
    if (d <= 0.f) return 0.f;
    if (l.detail.y > 0.f) {
        f32 bite = 0.45f;
        if (width < 50.f) {
            const glm::vec2 fine = noise(detail_, detailSize_, glm::vec3(l.fine) + p * l.fine.w);
            bite = glm::mix(1.f - fine.x, fine.y, saturate(l.detail.z + 0.6f * saturate(1.f - hh * 4.f)));
        }
        bite *= l.detail.y * 0.7f;
        d = saturate((d - bite) / std::max(1.f - bite, 0.05f));
    }
    return l.shape.w * d * glm::mix(0.6f, 1.2f, saturate(hh)) * (1.f + rain);
}

f32 CloudField::extinction(const glm::vec3& rel, f32 width) const {
    const f32 altitude = camera_.y + rel.y + (rel.x * rel.x + rel.z * rel.z) * clouds_.invDiameter;
    f32 sum = 0.f;
    for (u32 i = 0; i < clouds_.layerCount; ++i) sum += layerAt(clouds_.layers[i], rel, altitude, width);
    return sum;
}

f32 CloudField::sheet(const gpu::CloudSheetData& s, const glm::vec3& rel) const {
    const glm::vec2 q(s.pattern.x * rel.x + s.pattern.y * rel.z, s.pattern.z * rel.x + s.pattern.w * rel.z);
    const glm::vec4 cells = weather(glm::vec2(s.cells) + q * s.cells.z);
    const f32 region = weather(glm::vec2(s.regions) + q * s.regions.z).y;
    const u32 kind = static_cast<u32>(s.shape.w);
    const f32 coverage = s.shape.y;
    const f32 local = saturate(coverage + (region * 2.f - 1.f) * std::min(coverage, 1.f - coverage) * 1.2f);
    const f32 v = kind == 0 ? cells.z : kind == 1 ? cells.w : 0.5f + 0.5f * cells.z;
    const f32 soft = kind == 1 ? 0.45f : 0.8f;
    const f32 d = saturate((v - (1.f - local * (1.f + soft))) / soft);
    return s.shape.z * d * d;
}

f32 CloudField::march(const glm::vec3& rel, const glm::vec3& direction, f32 length) const {
    // Over a round planet a straight line's height is y + b t + a t²: the spans inside the layers.
    const f32 y = camera_.y + rel.y + (rel.x * rel.x + rel.z * rel.z) * clouds_.invDiameter;
    const f32 b = direction.y + 2.f * clouds_.invDiameter * (rel.x * direction.x + rel.z * direction.z);
    const f32 a = std::max(clouds_.invDiameter * (direction.x * direction.x + direction.z * direction.z), 1e-14f);
    auto lower = [&](f32 height, glm::vec2& span) {
        const f32 c = y - height, disc = b * b - 4.f * a * c;
        if (disc <= 0.f) return false;
        const f32 q = -0.5f * (b + (b >= 0.f ? 1.f : -1.f) * std::sqrt(disc));
        const f32 r1 = q / a, r2 = c / (std::abs(q) > 1e-12f ? q : 1e-12f);
        span = {std::min(r1, r2), std::max(r1, r2)};
        return true;
    };
    f32 tau = 0.f;
    auto cross = [&](f32 from, f32 to) {
        from = std::max(from, 0.f);
        to = std::min(to, length);
        if (to <= from) return;
        // Steps of some tens of meters; long ways in fewer, longer ones.
        const u32 steps = static_cast<u32>(std::clamp((to - from) / 40.f, 4.f, 96.f));
        const f32 ds = (to - from) / static_cast<f32>(steps);
        for (u32 i = 0; i < steps && tau < 12.f; ++i) tau += extinction(rel + direction * (from + (static_cast<f32>(i) + 0.5f) * ds), ds) * ds;
    };
    for (u32 i = 0; i < clouds_.shellCount && tau < 12.f; ++i) {
        glm::vec2 below, under;
        if (!lower(clouds_.shells[i].y, below)) continue;
        if (lower(clouds_.shells[i].x, under)) {
            cross(below.x, under.x);
            cross(under.y, below.y);
        } else {
            cross(below.x, below.y);
        }
    }
    for (u32 i = 0; i < clouds_.sheetCount; ++i) {
        glm::vec2 below;
        if (!lower(clouds_.sheets[i].shape.x, below)) continue;
        for (const f32 t : {below.x, below.y}) {
            if (t <= 0.f || t >= length) continue;
            const f32 slope = std::abs(b + 2.f * a * t);
            tau += sheet(clouds_.sheets[i], rel + direction * t) / std::max(slope, 0.125f);
        }
    }
    return std::exp(-tau);
}

f32 CloudField::density(const glm::vec3& position) const { return active() ? extinction(position - camera_, 0.f) : 0.f; }

f32 CloudField::transmittance(const glm::vec3& from, const glm::vec3& to) const {
    const glm::vec3 d = to - from;
    const f32 length = glm::length(d);
    if (!active() || !(length > 0.f)) return 1.f;
    return march(from - camera_, d / length, length);
}

f32 CloudField::transmittanceToward(const glm::vec3& from, const glm::vec3& direction) const {
    const f32 length = glm::length(direction);
    if (!active() || !(length > 0.f)) return 1.f;
    return march(from - camera_, direction / length, 200000.f);
}

f32 CloudField::sunlight(const glm::vec3& position) const {
    if (!active() || clouds_.lightCount == 0) return 1.f;
    return transmittanceToward(position, glm::vec3(clouds_.toLight[0]));
}

} // namespace iroha
