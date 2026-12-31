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
/// Split a face once it was drawn this many frames in a row from the same place,
constexpr u32 kSplitAfter = 2;
/// or at once when its view moves on after resting this long (the sun's steps).
constexpr u32 kRestedFrames = 6;

} // namespace

void ShadowCache::casterChanged(const Sphere& bounds, bool resting) { add({bounds, true, resting}); }

void ShadowCache::casterSettled(const Sphere& bounds) { add({bounds, false, true}); }

void ShadowCache::add(const Change& change) {
    if (changed_.size() < kMaxChanges) {
        changed_.push_back(change);
        return;
    }
    allChanged_ |= change.map;
    allBaseChanged_ |= change.base;
}

void ShadowCache::invalidate() {
    allChanged_ = allBaseChanged_ = true;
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
    for (std::vector<Map>* maps : {&cascades, &spots, &points}) {
        for (Map& map : *maps) {
            if (allChanged_) map.valid = 0;
            if (allBaseChanged_) map.baseValid = 0;
            for (u32 f = 0; f < 6; ++f) {
                const u32 bit = 1u << f;
                for (const Change& c : changed_) {
                    if (((map.valid | map.baseValid) & bit) == 0) break;
                    if (!(c.map && (map.valid & bit)) && !(c.base && (map.baseValid & bit))) continue;
                    if (!sees(map.views[f], {glm::vec3(c.bounds), glm::vec3(c.bounds.w), c.bounds.w})) continue;
                    if (c.map && c.base) map.valid &= ~bit;
                    else if (c.map) {
                        map.stale |= bit;
                        map.moved |= bit;
                    }
                    if (c.base) map.baseValid &= ~bit;
                }
            }
        }
    }
    allChanged_ = allBaseChanged_ = false;
    changed_.clear();
}

ShadowCache::Work ShadowCache::update(Map& map, std::span<const gpu::View> views, const WindState& wind, u64 frame,
                                      bool split, bool holds, Defer defer) {
    if (frame - map.lastUsed > kMaxIdleFrames) map.valid = 0;
    if (frame - map.baseLastUsed > kMaxIdleFrames || !split) map.baseValid = 0;
    map.lastUsed = frame;
    const bool windChanged = !(map.wind == wind);
    map.wind = wind;
    Work work;
    for (u32 f = 0; f < views.size(); ++f) {
        const u32 bit = 1u << f;
        const gpu::View& view = views[f];
        auto visible = [&](const std::vector<Cell>& cells) {
            return std::any_of(cells.begin(), cells.end(), [&](const Cell& c) { return sees(view, c); });
        };
        const bool sameView = std::memcmp(&map.views[f], &view, sizeof(view)) == 0;
        if (!sameView) {
            const bool rested = (holds || map.age[f] >= kRestedFrames) && map.streak[f] >= kSplitAfter;
            map.age[f] = 0;
            map.streak[f] = rested ? kSplitAfter : 0;
            map.valid &= ~bit;
            map.baseValid &= ~bit;
            map.views[f] = view;
        }
        ++map.age[f];
        if ((map.valid & bit) != 0) {
            if ((map.moved & bit) == 0 && visible(displaced_)) {
                map.stale |= bit;
                map.moved |= bit;
            }
            if ((map.stale & bit) == 0 && windChanged && visible(vegetation_)) map.stale |= bit;
            if ((map.stale & bit) == 0) {
                map.streak[f] = 0;
                continue;
            }
            if (defer == Defer::Moving || (defer == Defer::Wind && (map.moved & bit) == 0)) continue;
        }
        map.valid |= bit;
        map.stale &= ~bit;
        map.moved &= ~bit;
        if ((map.baseValid & bit) != 0) {
            work.over |= bit;
        } else if (split && map.streak[f] >= kSplitAfter) {
            work.base |= bit;
            work.over |= bit;
            map.baseValid |= bit;
        } else {
            work.whole |= bit;
        }
        ++map.streak[f];
    }
    if (work.over != 0) map.baseLastUsed = frame;
    return work;
}

void ShadowCache::dropBase(Map& map, Work& work) {
    work.whole |= work.over;
    work.over = work.base = 0;
    map.baseValid = 0;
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
        maps[best].valid = maps[best].baseValid = 0;
        maps[best].age = maps[best].streak = {};
        out[i] = best;
        taken[best] = true;
    }
    return out;
}

} // namespace iroha
