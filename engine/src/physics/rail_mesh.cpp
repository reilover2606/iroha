#include "iroha/physics/rail_mesh.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <utility>

namespace iroha {

namespace {

/// Triangles between two rows of points, seen from `normal`.
void quad(MeshData& m, const std::array<glm::vec3, 4>& p, const std::array<glm::vec3, 2>& n, const std::array<glm::vec2, 4>& uv) {
    // p: a0, a1 (row a), b0, b1 (row b); n: of the rows
    const u32 first = static_cast<u32>(m.vertices.size());
    glm::vec3 along = p[2] - p[0];
    if (glm::dot(along, along) < 1e-12f) along = p[3] - p[1];
    for (u32 k = 0; k < 4; ++k) {
        const glm::vec3& normal = n[k / 2];
        glm::vec3 t = along - normal * glm::dot(along, normal);
        t = glm::dot(t, t) > 1e-12f ? glm::normalize(t) : glm::vec3(1.f, 0.f, 0.f);
        const f32 sign = glm::dot(glm::cross(normal, t), p[1] - p[0]) * (uv[1].y - uv[0].y) < 0.f ? -1.f : 1.f;
        m.vertices.push_back({p[k], normal, glm::vec4(t, sign), uv[k]});
    }
    const bool front = glm::dot(glm::cross(p[1] - p[0], p[2] - p[0]) + glm::cross(p[3] - p[1], p[2] - p[1]), n[0]) > 0.f;
    if (front) m.indices.insert(m.indices.end(), {first, first + 1, first + 2, first + 1, first + 3, first + 2});
    else m.indices.insert(m.indices.end(), {first, first + 2, first + 1, first + 1, first + 2, first + 3});
}

void finish(MeshData& m) {
    for (const Vertex& v : m.vertices) m.bounds.expand(v.position);
}

/// The outline of a rail from the foot on one side over the head to the other; x across, y up from its top.
struct Outline {
    std::vector<glm::vec2> points;
};

Outline railOutline(glm::vec2 size, f32 from, f32 to, f32 lower) {
    // `from` and `to`: the sides of the head, which a blade has narrower.
    const f32 h = size.y, head = -0.26f * h - lower, foot = -0.86f * h, web = 0.12f * size.x;
    const f32 mid = 0.5f * (from + to), half = std::max(0.5f * (to - from), 1e-3f), w = std::min(web, half), f = std::min(size.x, half + 0.5f * size.x);
    const f32 round = std::min(0.012f, 0.3f * half), top = -lower;
    return {{{mid - f, -h}, {mid - f, foot}, {mid - w, foot + 0.05f * h}, {mid - w, head - 0.08f * h}, {from, head}, {from, top - round},
             {from + round, top}, {to - round, top}, {to, top - round}, {to, head}, {mid + w, head - 0.08f * h}, {mid + w, foot + 0.05f * h}, {mid + f, foot}, {mid + f, -h}}};
}

struct Frame {
    glm::vec3 position, right, up, along;
    [[nodiscard]] glm::vec3 at(const glm::vec2& p) const { return position + right * p.x + up * p.y; }
};

Frame frameOf(const TrackSample& s, const glm::vec3& origin) { return {s.position - origin, glm::cross(s.direction, s.up), s.up, s.direction}; }

/// A strip between two cross sections with the same number of points.
void strip(MeshData& m, const Frame& a, const Outline& pa, const Frame& b, const Outline& pb, f32 ua, f32 ub, f32 tile) {
    f32 v = 0.f;
    for (usize k = 0; k + 1 < pa.points.size(); ++k) {
        const glm::vec2 ea = pa.points[k + 1] - pa.points[k];
        const f32 length = glm::length(ea);
        const glm::vec2 na = length > 1e-6f ? glm::vec2(-ea.y, ea.x) / length : glm::vec2(0.f, 1.f);
        // The outline runs from the left over the top to the right: its left side is outside.
        const std::array n{a.right * na.x + a.up * na.y, b.right * na.x + b.up * na.y};
        const f32 next = v + length;
        quad(m, {a.at(pa.points[k]), a.at(pa.points[k + 1]), b.at(pb.points[k]), b.at(pb.points[k + 1])}, n,
             {glm::vec2(ua, v) / tile, glm::vec2(ua, next) / tile, glm::vec2(ub, v) / tile, glm::vec2(ub, next) / tile});
        v = next;
    }
}

void box(MeshData& m, const Frame& f, f32 left, f32 right, f32 top, f32 bottom, f32 along, f32 tile, f32 shift) {
    const glm::vec3 c = f.at({0.5f * (left + right), 0.5f * (top + bottom)});
    const std::array half{f.right * (0.5f * (right - left)), f.up * (0.5f * (top - bottom)), f.along * (0.5f * along)};
    const std::array size{right - left, top - bottom, along};
    for (usize axis = 0; axis < 3; ++axis) {
        // Across first: the grain of the wood runs along it.
        const usize u = axis == 0 ? 2 : 0, v = 3 - axis - u;
        for (const f32 side : {1.f, -1.f}) {
            if (axis == 1 && side < 0.f) continue; // the underside
            const glm::vec3 o = c + half[axis] * side, n = glm::normalize(half[axis]) * side;
            const f32 su = size[u] / tile, sv = size[v] / tile;
            quad(m, {o - half[u] - half[v], o - half[u] + half[v], o + half[u] - half[v], o + half[u] + half[v]}, {n, n},
                 {glm::vec2(shift, shift), glm::vec2(shift, shift + sv), glm::vec2(shift + su, shift), glm::vec2(shift + su, shift + sv)});
        }
    }
}

/// How a track lies beside the other branches of a switch at one of its ends.
struct Fork {
    const Railway& railway;
    SwitchHandle rail;
    TrackTip mine;
    u32 branch = 0;
    std::vector<TrackTip> tips;
    std::vector<f32> aside; ///< of each other branch, a little way in: above 0 to the right, seen from the switch

    [[nodiscard]] TrackSample look(const TrackTip& t, f32 s) const {
        const f32 length = railway.length(t.track);
        TrackSample o = railway.sample(t.track, t.end ? length - s : s);
        if (t.end) o.direction = -o.direction;
        return o;
    }
    /// How far branch `k` lies to the right of this one.
    [[nodiscard]] f32 apart(usize k, f32 s) const {
        const TrackSample a = look(mine, s), b = look(tips[k], s);
        const f32 way = glm::dot(b.position - a.position, glm::cross(a.direction, a.up));
        return glm::distance(a.position, b.position) > 6.f ? std::copysign(6.f, aside[k]) : way;
    }
    /// The nearest of the branches on one side (1 = right).
    [[nodiscard]] std::optional<f32> gap(f32 side, f32 s) const {
        std::optional<f32> o;
        for (usize k = 0; k < tips.size(); ++k) {
            if (k == branch || aside[k] * side <= 0.f) continue;
            const f32 d = std::max(side * apart(k, s), 0.f);
            if (!o || d < *o) o = d;
        }
        return o;
    }
};

struct Blades {
    std::array<f32, 2> length{0.f, 0.f}; ///< of the left and the right rail, seen from the switch; 0 = no blade
};

} // namespace

TrackMeshes buildTrackMeshes(const Railway& railway, TrackHandle track, const TrackMeshDesc& d) {
    TrackMeshes out;
    const TrackDesc* desc = railway.description(track);
    if (!desc) return out;
    const f32 length = railway.length(track), gauge = desc->gauge;
    const f32 center = 0.5f * (gauge + d.rail.x), head = d.rail.x;

    // The switches at its two ends.
    std::array<std::optional<Fork>, 2> forks; // at its start, at its end
    std::array<Blades, 2> blades;
    for (const SwitchHandle s : railway.switches()) {
        const std::span<const TrackTip> tips = railway.branches(s);
        for (u32 b = 0; b < tips.size(); ++b) {
            if (!(tips[b].track == track)) continue;
            Fork f{railway, s, tips[b], b, {tips.begin(), tips.end()}, {}};
            f.aside.assign(tips.size(), 0.f);
            for (usize k = 0; k < tips.size(); ++k) {
                if (k == b) continue;
                for (f32 at = 2.f; at < 60.f && std::abs(f.aside[k]) < 0.05f; at += 2.f) {
                    f.aside[k] = 1.f; // for the clamp in apart
                    f.aside[k] = f.apart(k, at);
                }
            }
            Blades& mine = blades[tips[b].end ? 1 : 0];
            for (const f32 side : {-1.f, 1.f}) {
                if (!f.gap(side, 0.f)) continue;
                f32 at = 2.f;
                while (at < std::min(40.f, 0.45f * length) && *f.gap(side, at) < head + 0.06f) at += 0.25f;
                mine.length[side > 0.f ? 1 : 0] = at;
            }
            forks[tips[b].end ? 1 : 0].emplace(std::move(f));
        }
    }

    // Where the cross sections lie: closer in curves.
    const auto stations = [&](f32 from, f32 to) {
        std::vector<f32> o{from};
        while (o.back() < to - 1e-3f) {
            f32 bend = 0.f;
            for (const f32 ahead : {0.f, 1.f, 3.f}) bend = std::max(bend, glm::length(railway.sample(track, std::min(o.back() + ahead, length)).curvature));
            const f32 step = std::clamp(std::sqrt(0.016f / std::max(bend, 1e-5f)), 0.25f, 8.f);
            o.push_back(to - o.back() < 1.3f * step ? to : o.back() + step);
        }
        return o;
    };
    // `side`: 1 = the right rail, seen toward the end of the track.
    const auto whole = [&](f32 side) { return railOutline(d.rail, side * center - 0.5f * head, side * center + 0.5f * head, 0.f); };

    const u32 pieces = std::max(static_cast<u32>(std::round(length / std::max(d.pieceLength, 5.f))), 1u);
    const u32 sleepers = d.sleepers ? std::max(static_cast<u32>(std::round(length / std::max(d.sleeperSpacing, 0.1f))), 1u) : 0;
    const f32 every = sleepers > 0 ? length / static_cast<f32>(sleepers) : 1.f;
    u32 nextSleeper = 0;
    for (u32 k = 0; k < pieces; ++k) {
        const f32 from = length * static_cast<f32>(k) / static_cast<f32>(pieces), to = k + 1 == pieces ? length : length * static_cast<f32>(k + 1) / static_cast<f32>(pieces);
        TrackPiece piece;
        piece.position = railway.sample(track, 0.5f * (from + to)).position;
        piece.rails.name = "rails";
        piece.sleepers.name = "sleepers";
        piece.bed.name = "bed";
        if (d.rails) {
            for (const f32 side : {-1.f, 1.f}) {
                // At its end, left and right as seen from the switch are the other way round.
                const f32 a = std::max(from, blades[0].length[side > 0.f ? 1 : 0]), b = std::min(to, length - blades[1].length[side > 0.f ? 0 : 1]);
                if (b - a < 1e-3f) continue;
                const std::vector<f32> at = stations(a, b);
                const Outline o = whole(side);
                for (usize j = 0; j + 1 < at.size(); ++j)
                    strip(piece.rails, frameOf(railway.sample(track, at[j]), piece.position), o, frameOf(railway.sample(track, at[j + 1]), piece.position), o, at[j], at[j + 1], d.railTile);
            }
        }
        // Near a switch: how far to the left and right the sleepers of this track reach, for the others too. Nothing: another one's do.
        const auto reach = [&](f32 s) -> std::optional<std::pair<f32, f32>> {
            const f32 half = 0.5f * d.sleeper.x;
            std::pair<f32, f32> o{-half, half};
            for (usize e = 0; e < 2; ++e) {
                if (!forks[e]) continue;
                const Fork& f = *forks[e];
                const f32 in = e == 0 ? s : length - s;
                if (in > 80.f) continue;
                for (usize j = 0; j < f.tips.size(); ++j) {
                    if (j == f.branch) continue;
                    const f32 way = f.apart(j, in) * (e == 0 ? 1.f : -1.f);
                    if (std::abs(way) > d.sleeper.x + 0.05f || in > railway.length(f.tips[j].track)) continue;
                    if (j < f.branch) return std::nullopt;
                    o.first = std::min(o.first, way - half);
                    o.second = std::max(o.second, way + half);
                }
            }
            return o;
        };
        for (; nextSleeper < sleepers; ++nextSleeper) {
            const f32 s = every * (static_cast<f32>(nextSleeper) + 0.5f);
            if (s >= to) break;
            const auto wide = reach(s);
            if (!wide) continue;
            const f32 shift = static_cast<f32>((nextSleeper * 37u) % 64u) / 64.f;
            box(piece.sleepers, frameOf(railway.sample(track, s), piece.position), wide->first, wide->second, -d.rail.y, -d.rail.y - d.sleeper.y, d.sleeper.z, d.sleeperTile, shift);
        }
        if (d.bed) {
            // Two beds in one place would flicker: that of the later branch lies a little lower.
            const auto section = [&](f32 s) {
                f32 lower = 0.f;
                const f32 slope = 1.5f * d.bedDepth;
                for (usize e = 0; e < 2; ++e) {
                    if (!forks[e]) continue;
                    const f32 in = e == 0 ? s : length - s;
                    if (in > 80.f) continue;
                    for (usize j = 0; j < forks[e]->branch; ++j) {
                        const f32 way = std::abs(forks[e]->apart(j, in));
                        lower = std::max(lower, 0.03f * std::clamp((d.bedWidth + 2.f * slope - way) / 0.5f, 0.f, 1.f));
                    }
                }
                const f32 half = 0.5f * d.bedWidth, top = -d.rail.y - 0.02f - lower, low = top - d.bedDepth;
                return Outline{{{-half - slope, low}, {-half, top}, {half, top}, {half + slope, low}}};
            };
            std::vector<f32> at = stations(from, to);
            Frame a = frameOf(railway.sample(track, from), piece.position);
            Outline pa = section(from);
            for (usize j = 0; j + 1 < at.size(); ++j) {
                // Short pieces near switches, where the height changes.
                const bool close = (forks[0] && at[j] < 80.f) || (forks[1] && at[j + 1] > length - 80.f);
                const u32 parts = close ? std::max(static_cast<u32>(std::ceil((at[j + 1] - at[j]) / 2.f)), 1u) : 1u;
                f32 before = at[j];
                for (u32 q = 1; q <= parts; ++q) {
                    const f32 s = glm::mix(at[j], at[j + 1], static_cast<f32>(q) / static_cast<f32>(parts));
                    const Frame b = frameOf(railway.sample(track, s), piece.position);
                    const Outline pb = section(s);
                    strip(piece.bed, a, pa, b, pb, before, s, d.bedTile);
                    a = b;
                    pa = pb;
                    before = s;
                }
            }
        }
        for (MeshData* m : {&piece.rails, &piece.sleepers, &piece.bed}) finish(*m);
        out.pieces.push_back(std::move(piece));
    }

    if (!d.rails) return out;
    for (usize e = 0; e < 2; ++e) {
        if (!forks[e]) continue;
        const Fork& f = *forks[e];
        for (const f32 side : {-1.f, 1.f}) {
            const f32 reach = blades[e].length[side > 0.f ? 1 : 0];
            if (reach <= 0.f) continue;
            TrackBlade blade;
            blade.rail = f.rail;
            blade.branch = f.branch;
            for (u32 k = 0; k < f.tips.size(); ++k) {
                if (k != f.branch && f.aside[k] * side < 0.f) blade.also.push_back(k);
            }
            const TrackSample heel = f.look(f.mine, reach);
            const glm::vec3 right = glm::cross(heel.direction, heel.up);
            blade.position = heel.position + right * (side * center);
            blade.up = heel.up;
            // The toe, back from the heel, goes inward: away from the rail on its outside.
            blade.open = -side * d.bladeOpen / reach;
            const u32 parts = std::max(static_cast<u32>(std::ceil(reach / 0.75f)), 2u);
            const auto outline = [&](f32 s) {
                const f32 width = std::clamp(*f.gap(side, s), 0.008f, head), inner = side * 0.5f * gauge;
                const f32 lower = 0.004f * (1.f - width / head);
                return railOutline(d.rail, std::min(inner, inner + side * width), std::max(inner, inner + side * width), lower);
            };
            Frame a = frameOf(f.look(f.mine, 0.f), blade.position);
            Outline pa = outline(0.f);
            for (u32 k = 1; k <= parts; ++k) {
                const f32 s = reach * static_cast<f32>(k) / static_cast<f32>(parts), before = reach * static_cast<f32>(k - 1) / static_cast<f32>(parts);
                const Frame b = frameOf(f.look(f.mine, s), blade.position);
                const Outline pb = outline(s);
                strip(blade.mesh, a, pa, b, pb, before, s, d.railTile);
                a = b;
                pa = pb;
            }
            blade.mesh.name = "blade";
            finish(blade.mesh);
            out.blades.push_back(std::move(blade));
        }
    }
    return out;
}

} // namespace iroha
