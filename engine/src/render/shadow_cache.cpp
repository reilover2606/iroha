#include "shadow_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>

namespace iroha {

namespace {

/// Past this many changed casters in a frame, testing them costs more than it saves.
constexpr usize kMaxChanges = 4096;
/// Casters that never rest are tested by cells of this size (m).
constexpr f32 kCellSize = 8.f;
/// The render graph forgets the layout (and with it the contents) of images it has not
/// seen for 240 frames: let go of maps well before.
constexpr u64 kMaxIdleFrames = 120;

} // namespace

void ShadowCache::casterChanged(const Sphere& bounds) {
    if (allChanged_) return;
    if (changed_.size() >= kMaxChanges) {
        invalidate();
        return;
    }
    changed_.push_back(bounds);
}

void ShadowCache::invalidate() {
    allChanged_ = true;
    changed_.clear();
}

std::vector<ShadowCache::Cell> ShadowCache::gather(std::span<const Sphere> casters) {
    struct Bounds {
        glm::vec3 lo{std::numeric_limits<f32>::max()};
        glm::vec3 hi{std::numeric_limits<f32>::lowest()};
        f32 largest = 0.f;
    };
    std::map<std::tuple<i64, i64, i64>, Bounds> cells;
    for (const Sphere& s : casters) {
        const glm::vec3 c(s);
        const glm::dvec3 k = glm::floor(glm::dvec3(c) / f64(kCellSize));
        Bounds& b = cells[{static_cast<i64>(k.x), static_cast<i64>(k.y), static_cast<i64>(k.z)}];
        b.lo = glm::min(b.lo, c - s.w);
        b.hi = glm::max(b.hi, c + s.w);
        b.largest = std::max(b.largest, s.w);
    }
    std::vector<Cell> out;
    out.reserve(cells.size());
    for (const auto& [key, b] : cells) out.push_back({(b.lo + b.hi) * 0.5f, (b.hi - b.lo) * 0.5f, b.largest});
    return out;
}

void ShadowCache::setAnimated(std::span<const Sphere> vegetation, std::span<const Sphere> displaced) {
    vegetation_ = gather(vegetation);
    displaced_ = gather(displaced);
}

/// The tests of passes/cull.slang, with a margin for their rounding.
bool ShadowCache::sees(const gpu::View& view, const Cell& cell) {
    const f32 margin = 1e-3f + 1e-5f * (glm::length(cell.center) + glm::length(cell.half));
    for (u32 p = 0; p < 6; ++p) {
        if (p == 4 && (view.flags & gpu::kViewNoNear) != 0) continue;
        const glm::vec3 n(view.frustum[p]);
        if (glm::dot(n, cell.center) + view.frustum[p].w < -(glm::dot(glm::abs(n), cell.half) + margin)) return false;
    }
    const f32 nearest =
        view.eye.w > 0.5f
            ? std::max(glm::length(cell.center - glm::vec3(view.eye)) - glm::length(cell.half) - margin, 0.f)
            : 1.f;
    return 2.f * cell.largest * 1.001f + margin >= view.origin.w * view.texelSize * nearest;
}

void ShadowCache::applyChanges() {
    if (!allChanged_ && changed_.empty()) return;
    for (std::vector<Map>* maps : {&cascades, &spots, &points}) {
        for (Map& map : *maps) {
            if (allChanged_) {
                map.valid = 0;
                continue;
            }
            for (u32 f = 0; f < 6; ++f) {
                if ((map.valid & (1u << f)) == 0) continue;
                const bool touched = std::any_of(changed_.begin(), changed_.end(), [&](const Sphere& s) {
                    return sees(map.views[f], {glm::vec3(s), glm::vec3(s.w), s.w});
                });
                if (touched) map.valid &= ~(1u << f);
            }
        }
    }
    allChanged_ = false;
    changed_.clear();
}

u32 ShadowCache::update(Map& map, std::span<const gpu::View> views, const WindState& wind, u64 frame) {
    if (frame - map.lastUsed > kMaxIdleFrames) map.valid = 0;
    map.lastUsed = frame;
    const bool windChanged = !(map.wind == wind);
    map.wind = wind;
    u32 draw = 0;
    for (u32 f = 0; f < views.size(); ++f) {
        const u32 bit = 1u << f;
        const gpu::View& view = views[f];
        auto visible = [&](const std::vector<Cell>& cells) {
            return std::any_of(cells.begin(), cells.end(), [&](const Cell& c) { return sees(view, c); });
        };
        bool keep = (map.valid & bit) != 0 && std::memcmp(&map.views[f], &view, sizeof(view)) == 0;
        if (keep && windChanged && visible(vegetation_)) keep = false;
        if (keep && visible(displaced_)) keep = false;
        if (!keep) draw |= bit;
        map.views[f] = view;
        map.valid |= bit;
    }
    return draw;
}

std::vector<u32> ShadowCache::assign(std::vector<Map>& maps, std::span<const u64> lights, u32 capacity) {
    constexpr u32 kNone = ~0u;
    std::vector<u32> out(lights.size(), kNone);
    std::vector<bool> taken(capacity, false);
    for (usize i = 0; i < lights.size(); ++i) {
        for (u32 m = 0; m < maps.size() && m < capacity; ++m) {
            if (!taken[m] && maps[m].light == lights[i]) {
                out[i] = m;
                taken[m] = true;
                break;
            }
        }
    }
    for (usize i = 0; i < lights.size(); ++i) {
        if (out[i] != kNone) continue;
        u32 best = kNone;
        if (maps.size() < capacity) {
            best = static_cast<u32>(maps.size());
            maps.emplace_back();
        } else {
            for (u32 m = 0; m < capacity; ++m) {
                if (!taken[m] && (best == kNone || maps[m].lastUsed < maps[best].lastUsed)) best = m;
            }
        }
        maps[best].light = lights[i];
        maps[best].valid = 0;
        out[i] = best;
        taken[best] = true;
    }
    return out;
}

} // namespace iroha
