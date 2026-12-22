#include "ocean_shore.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace iroha::shore {

namespace {

constexpr f32 kGravity = 9.81f;
constexpr f32 kFar = 1e6f;
/// Depths the wave speed sqrt(g × depth) is taken at: never quite still at the waterline,
/// and no faster than waves of moderate length are in deep water.
constexpr f32 kMinSpeedDepth = 0.25f;
constexpr f32 kMaxSpeedDepth = 20.f;

struct Grid {
    i32 nx, ny;
    [[nodiscard]] usize at(i32 x, i32 y) const { return static_cast<usize>(y) * static_cast<usize>(nx) + static_cast<usize>(x); }
    [[nodiscard]] usize count() const { return static_cast<usize>(nx) * static_cast<usize>(ny); }
};

constexpr std::array<glm::ivec2, 4> kNeighbors{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}};

struct Component {
    usize cells = 0;
    bool border = false; ///< touches the edge of the grid
};

/// Label the 4-connected regions of cells with mask == value.
std::vector<Component> label(const Grid& g, const std::vector<u8>& mask, u8 value, std::vector<i32>& labels) {
    std::vector<Component> components;
    std::vector<usize> stack;
    for (usize start = 0; start < g.count(); ++start) {
        if (mask[start] != value || labels[start] >= 0) continue;
        const i32 id = static_cast<i32>(components.size());
        Component c;
        labels[start] = id;
        stack.push_back(start);
        while (!stack.empty()) {
            const usize i = stack.back();
            stack.pop_back();
            ++c.cells;
            const i32 x = static_cast<i32>(i % static_cast<usize>(g.nx));
            const i32 y = static_cast<i32>(i / static_cast<usize>(g.nx));
            c.border = c.border || x == 0 || y == 0 || x == g.nx - 1 || y == g.ny - 1;
            for (const glm::ivec2 d : kNeighbors) {
                const i32 a = x + d.x, b = y + d.y;
                if (a < 0 || b < 0 || a >= g.nx || b >= g.ny) continue;
                const usize j = g.at(a, b);
                if (mask[j] != value || labels[j] >= 0) continue;
                labels[j] = id;
                stack.push_back(j);
            }
        }
        components.push_back(c);
    }
    return components;
}

/// Solve |grad u| = slowness outward from the fixed cells (u already set, others kFar) by
/// fast sweeping (Zhao 2005). `carry` travels along: every cell takes the value
/// of the shore its u came from.
void solveEikonal(const Grid& g, f32 h, const std::vector<f32>& slowness, const std::vector<u8>& fixed,
                  std::vector<f32>& u, std::vector<f32>& carry) {
    auto update = [&](i32 x, i32 y) -> f32 {
        const usize i = g.at(x, y);
        if (fixed[i]) return 0.f;
        // The smaller neighbor along each axis.
        auto pick = [&](i32 x0, i32 y0, i32 x1, i32 y1) {
            const usize none = g.count();
            const usize a = x0 >= 0 && y0 >= 0 ? g.at(x0, y0) : none;
            const usize b = x1 < g.nx && y1 < g.ny ? g.at(x1, y1) : none;
            if (a == none) return b;
            if (b == none) return a;
            return u[a] <= u[b] ? a : b;
        };
        usize ia = pick(x - 1, y, x + 1, y), ib = pick(x, y - 1, x, y + 1);
        f32 a = u[ia], b = u[ib];
        if (b < a) {
            std::swap(a, b);
            std::swap(ia, ib);
        }
        if (a >= kFar) return 0.f;
        const f32 s = slowness[i] * h;
        const f32 candidate = b - a >= s ? a + s : 0.5f * (a + b + std::sqrt(2.f * s * s - (a - b) * (a - b)));
        if (candidate >= u[i]) return 0.f;
        const f32 change = u[i] - candidate;
        u[i] = candidate;
        // Weighted by how much each neighbor contributes to the gradient.
        const f32 wa = candidate - a, wb = b < kFar ? std::max(candidate - b, 0.f) : 0.f;
        carry[i] = (carry[ia] * wa + carry[ib] * wb) / std::max(wa + wb, 1e-12f);
        return change;
    };
    for (int round = 0; round < 12; ++round) {
        f32 change = 0.f;
        for (i32 y = 0; y < g.ny; ++y)
            for (i32 x = 0; x < g.nx; ++x) change = std::max(change, update(x, y));
        for (i32 y = 0; y < g.ny; ++y)
            for (i32 x = g.nx - 1; x >= 0; --x) change = std::max(change, update(x, y));
        for (i32 y = g.ny - 1; y >= 0; --y)
            for (i32 x = g.nx - 1; x >= 0; --x) change = std::max(change, update(x, y));
        for (i32 y = g.ny - 1; y >= 0; --y)
            for (i32 x = 0; x < g.nx; ++x) change = std::max(change, update(x, y));
        if (change < 1e-3f) break;
    }
}

/// A 1-2-1 blur along both axes.
void blur(const Grid& g, std::vector<f32>& v, int iterations) {
    std::vector<f32> t(v.size());
    for (int k = 0; k < iterations; ++k) {
        for (i32 y = 0; y < g.ny; ++y)
            for (i32 x = 0; x < g.nx; ++x)
                t[g.at(x, y)] = 0.25f * v[g.at(std::max(x - 1, 0), y)] + 0.5f * v[g.at(x, y)] +
                                0.25f * v[g.at(std::min(x + 1, g.nx - 1), y)];
        for (i32 y = 0; y < g.ny; ++y)
            for (i32 x = 0; x < g.nx; ++x)
                v[g.at(x, y)] = 0.25f * t[g.at(x, std::max(y - 1, 0))] + 0.5f * t[g.at(x, y)] +
                                0.25f * t[g.at(x, std::min(y + 1, g.ny - 1))];
    }
}

} // namespace

Fields computeFields(std::span<const f32> heights, glm::uvec2 resolution, f32 cellSize, f32 level, f32 minIslandArea) {
    const Grid g{static_cast<i32>(resolution.x), static_cast<i32>(resolution.y)};
    const usize count = g.count();
    const f32 cellArea = cellSize * cellSize;
    Fields out;

    // Water the sea reaches: regions below its level that touch the grid's edge (the open
    // sea lies beyond it), or the largest one when none does.
    std::vector<f32> depth(count);
    std::vector<u8> below(count);
    for (usize i = 0; i < count; ++i) {
        depth[i] = level - heights[i];
        below[i] = depth[i] > 0.f ? 1 : 0;
    }
    std::vector<i32> labels(count, -1);
    const std::vector<Component> waters = label(g, below, 1, labels);
    const bool anyBorder = std::any_of(waters.begin(), waters.end(), [](const Component& c) { return c.border; });
    usize largest = 0;
    for (usize i = 0; i < waters.size(); ++i)
        if (waters[i].cells > waters[largest].cells) largest = i;
    std::vector<u8> wet(count);
    usize dryCells = 0;
    for (usize i = 0; i < count; ++i) {
        if (!below[i]) continue;
        const usize id = static_cast<usize>(labels[i]);
        wet[i] = anyBorder ? (waters[id].border ? 1 : 0) : (id == largest ? 1 : 0);
        if (!wet[i]) ++dryCells;
    }
    out.dryBasinArea = static_cast<f32>(dryCells) * cellArea;

    // Land large enough to turn waves toward itself (or the largest, when all is small).
    std::fill(labels.begin(), labels.end(), -1);
    const std::vector<Component> lands = label(g, wet, 0, labels);
    out.hasShore = !lands.empty() && !waters.empty();
    largest = 0;
    bool anyBig = false;
    for (usize i = 0; i < lands.size(); ++i) {
        if (lands[i].cells > lands[largest].cells) largest = i;
        anyBig = anyBig || static_cast<f32>(lands[i].cells) * cellArea >= minIslandArea;
    }
    auto turnsWaves = [&](usize cell) {
        const usize id = static_cast<usize>(labels[cell]);
        return anyBig ? static_cast<f32>(lands[id].cells) * cellArea >= minIslandArea : id == largest;
    };

    // Next to a waterline: the distance to it, from where the depth crosses zero.
    std::vector<f32> dist(count, kFar), time(count, kFar), slope(count, 0.f), slowness(count);
    std::vector<f32> beachSlope(count, 0.f); // of the shore the waves travel to
    std::vector<u8> distFixed(count), timeFixed(count);
    for (i32 y = 0; y < g.ny; ++y) {
        for (i32 x = 0; x < g.nx; ++x) {
            const usize i = g.at(x, y);
            const f32 speedDepth = wet[i] ? std::clamp(depth[i], kMinSpeedDepth, kMaxSpeedDepth) : kMinSpeedDepth;
            slowness[i] = 1.f / std::sqrt(kGravity * speedDepth);
            f32 inverse = 0.f, inverseBig = 0.f, steepest = 0.f;
            for (int axis = 0; axis < 2; ++axis) {
                f32 nearest = kFar, nearestBig = kFar, rise = 0.f;
                for (int side = 0; side < 2; ++side) {
                    const glm::ivec2 d = kNeighbors[static_cast<usize>(axis * 2 + side)];
                    const i32 a = x + d.x, b = y + d.y;
                    if (a < 0 || b < 0 || a >= g.nx || b >= g.ny) continue;
                    const usize j = g.at(a, b);
                    if (wet[i] == wet[j]) continue;
                    // Dry basins are walled off by ground above the sea: no crossing there.
                    const bool crosses = (depth[i] > 0.f) != (depth[j] > 0.f);
                    const f32 share =
                        crosses ? std::abs(depth[i]) / std::max(std::abs(depth[i]) + std::abs(depth[j]), 1e-6f) : 0.5f;
                    const f32 gap = std::max(share, 0.02f) * cellSize;
                    nearest = std::min(nearest, gap);
                    if (turnsWaves(wet[i] ? j : i)) nearestBig = std::min(nearestBig, gap);
                    rise = std::max(rise, std::abs(depth[i] - depth[j]) / cellSize);
                }
                if (nearest < kFar) inverse += 1.f / (nearest * nearest);
                if (nearestBig < kFar) inverseBig += 1.f / (nearestBig * nearestBig);
                steepest += rise * rise;
            }
            if (inverse > 0.f) {
                dist[i] = 1.f / std::sqrt(inverse);
                slope[i] = std::sqrt(steepest);
                distFixed[i] = 1;
            }
            if (inverseBig > 0.f) {
                time[i] = slowness[i] / std::sqrt(inverseBig);
                beachSlope[i] = std::sqrt(steepest);
                timeFixed[i] = 1;
            }
        }
    }
    const std::vector<f32> unit(count, 1.f);
    solveEikonal(g, cellSize, unit, distFixed, dist, slope);
    solveEikonal(g, cellSize, slowness, timeFixed, time, beachSlope);

    // Signed: negative on land. The small islands that do not turn waves keep the time of
    // the water around them. Blurs round the ridges where waves for two shores part.
    for (usize i = 0; i < count; ++i) {
        if (wet[i]) continue;
        dist[i] = -dist[i];
        if (time[i] < kFar && turnsWaves(i)) time[i] = -time[i];
    }
    blur(g, slope, 3);
    blur(g, beachSlope, 3);
    if (std::none_of(timeFixed.begin(), timeFixed.end(), [](u8 f) { return f != 0; }))
        std::fill(time.begin(), time.end(), kFar);
    else
        blur(g, time, 3);

    out.waves.resize(count);
    out.surface.resize(count);
    for (i32 y = 0; y < g.ny; ++y) {
        for (i32 x = 0; x < g.nx; ++x) {
            const usize i = g.at(x, y);
            out.waves[i] = {time[i], dist[i], beachSlope[i], depth[i]};
            // Against a steep shore waves stand: no motion through it, higher crests at it.
            const f32 steep = glm::smoothstep(kReflectStart, kReflectFull, slope[i]);
            const f32 d = std::max(dist[i], 0.f);
            glm::vec2 toward(dist[g.at(std::max(x - 1, 0), y)] - dist[g.at(std::min(x + 1, g.nx - 1), y)],
                             dist[g.at(x, std::max(y - 1, 0))] - dist[g.at(x, std::min(y + 1, g.ny - 1))]);
            const f32 length = glm::length(toward);
            toward = length > 1e-6f ? toward / length : glm::vec2(0.f);
            toward *= steep * std::exp(-d / 4.f);
            out.surface[i] = {depth[i], out.hasShore ? 0.6f * steep * std::exp(-d / 8.f) : 0.f, toward.x, toward.y};
        }
    }
    // Dry basins, and the ground around them: the sea's surface is cut away there. The
    // cells right at a shore the sea reaches stay in.
    if (dryCells > 0) {
        for (i32 y = 0; y < g.ny; ++y) {
            for (i32 x = 0; x < g.nx; ++x) {
                bool nearBasin = false, nearSea = false;
                for (i32 b = std::max(y - 2, 0); b <= std::min(y + 2, g.ny - 1); ++b) {
                    for (i32 a = std::max(x - 2, 0); a <= std::min(x + 2, g.nx - 1); ++a) {
                        const usize j = g.at(a, b);
                        nearBasin = nearBasin || (below[j] && !wet[j]);
                        nearSea = nearSea || (wet[j] && std::abs(a - x) <= 1 && std::abs(b - y) <= 1);
                    }
                }
                const usize i = g.at(x, y);
                if ((below[i] && !wet[i]) || (nearBasin && !nearSea)) out.surface[i].y = -1.f;
            }
        }
    }
    return out;
}

} // namespace iroha::shore
