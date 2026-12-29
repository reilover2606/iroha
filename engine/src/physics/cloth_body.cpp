#include "physics/cloth_body.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace iroha {

namespace {

constexpr u32 kLeaf = 4;
constexpr f32 kStride = 0.02f; ///< m that a surface may move between two poses
constexpr f32 kMaxPoses = 6.f;

struct PointHash {
    usize operator()(const glm::vec3& v) const {
        const std::hash<f32> h;
        return h(v.x + 0.f) * 73856093u ^ h(v.y + 0.f) * 19349663u ^ h(v.z + 0.f) * 83492791u;
    }
};

/// Parts of the corners a, b, c in the point of the triangle closest to p (Ericson, Real-Time Collision Detection).
glm::vec3 closestPart(const glm::vec3& p, const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    const glm::vec3 ab = b - a, ac = c - a, ap = p - a;
    const f32 d1 = glm::dot(ab, ap), d2 = glm::dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) return {1.f, 0.f, 0.f};
    const glm::vec3 bp = p - b;
    const f32 d3 = glm::dot(ab, bp), d4 = glm::dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) return {0.f, 1.f, 0.f};
    const f32 vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
        const f32 v = d1 / std::max(d1 - d3, 1e-20f);
        return {1.f - v, v, 0.f};
    }
    const glm::vec3 cp = p - c;
    const f32 d5 = glm::dot(ab, cp), d6 = glm::dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) return {0.f, 0.f, 1.f};
    const f32 vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
        const f32 w = d2 / std::max(d2 - d6, 1e-20f);
        return {1.f - w, 0.f, w};
    }
    const f32 va = d3 * d6 - d5 * d4;
    if (va <= 0.f && d4 - d3 >= 0.f && d5 - d6 >= 0.f) {
        const f32 w = (d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-20f);
        return {0.f, 1.f - w, w};
    }
    const f32 sum = va + vb + vc;
    if (!(std::abs(sum) > 1e-30f)) return {1.f, 0.f, 0.f};
    return {va / sum, vb / sum, vc / sum};
}

f32 toBox(const glm::vec3& p, const glm::vec3& low, const glm::vec3& high) {
    const glm::vec3 d = glm::max(glm::max(low - p, p - high), glm::vec3(0.f));
    return glm::dot(d, d);
}

} // namespace

bool ClothBodyData::build(std::span<const glm::vec3> vertices, std::span<const u32> indices) {
    std::unordered_map<glm::vec3, u32, PointHash> places;
    places.reserve(vertices.size());
    for (const glm::vec3& v : vertices) {
        const auto [it, fresh] = places.try_emplace(v, static_cast<u32>(now_.size()));
        if (fresh) now_.push_back(v);
        pointOf_.push_back(it->second);
    }
    for (usize i = 0; i + 2 < indices.size(); i += 3) {
        if (std::max({indices[i], indices[i + 1], indices[i + 2]}) >= vertices.size()) return false;
        const std::array<u32, 3> t{pointOf_[indices[i]], pointOf_[indices[i + 1]], pointOf_[indices[i + 2]]};
        if (t[0] != t[1] && t[1] != t[2] && t[0] != t[2]) triangles_.push_back(t);
    }
    if (triangles_.empty()) return false;
    before_ = now_;
    std::vector<glm::vec3> centers;
    for (const auto& t : triangles_) centers.push_back((now_[t[0]] + now_[t[1]] + now_[t[2]]) / 3.f);
    split(0, static_cast<u32>(triangles_.size()), centers);
    std::unordered_map<u64, u32> edges;
    const auto edge = [](u32 a, u32 b) { return u64{std::min(a, b)} << 32 | std::max(a, b); };
    for (const auto& t : triangles_) {
        for (usize k = 0; k < 3; ++k) ++edges[edge(t[k], t[(k + 1) % 3])];
    }
    for (const auto& t : triangles_) {
        u8 open = 0;
        for (usize k = 0; k < 3; ++k) open = static_cast<u8>(open | (edges[edge(t[k], t[(k + 1) % 3])] == 1 ? 1u << k : 0u));
        border_.push_back(open);
    }
    return true;
}

void ClothBodyData::split(u32 first, u32 count, std::vector<glm::vec3>& centers) {
    const usize self = nodes_.size();
    nodes_.push_back({first, count});
    if (count <= kLeaf) return;
    glm::vec3 low = centers[first], high = low;
    for (u32 k = first; k < first + count; ++k) {
        low = glm::min(low, centers[k]);
        high = glm::max(high, centers[k]);
    }
    const glm::vec3 size = high - low;
    const int axis = size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2;
    std::vector<u32> order(count);
    std::iota(order.begin(), order.end(), first);
    const u32 half = count / 2;
    std::ranges::nth_element(order, order.begin() + half, [&](u32 a, u32 b) { return centers[a][axis] < centers[b][axis]; });
    std::vector<std::array<u32, 3>> triangles;
    std::vector<glm::vec3> middle;
    for (const u32 k : order) {
        triangles.push_back(triangles_[k]);
        middle.push_back(centers[k]);
    }
    std::ranges::copy(triangles, triangles_.begin() + first);
    std::ranges::copy(middle, centers.begin() + first);
    nodes_[self].count = 0;
    split(first, half, centers);
    nodes_[self].first = static_cast<u32>(nodes_.size());
    split(first + half, count - half, centers);
}

void ClothBodyData::move(std::span<const glm::vec3> vertices) {
    if (vertices.size() != pointOf_.size()) return;
    bool moved = false;
    for (usize v = 0; v < vertices.size() && !moved; ++v) moved = now_[pointOf_[v]] != vertices[v];
    if (!moved) return;
    before_ = now_;
    for (usize v = 0; v < vertices.size(); ++v) now_[pointOf_[v]] = vertices[v];
    ++version_;
}

void ClothBodyData::prepare() {
    if (prepared_ == version_) return;
    prepared_ = version_;
    f32 most = 0.f;
    for (usize p = 0; p < now_.size(); ++p) {
        const glm::vec3 way = now_[p] - before_[p];
        most = std::max(most, glm::dot(way, way));
    }
    const auto count = static_cast<u32>(std::clamp(std::ceil(std::sqrt(most) / kStride), 1.f, kMaxPoses));
    poses_.resize(count);
    for (u32 k = 0; k < count; ++k) {
        Pose& pose = poses_[k];
        if (k + 1 == count) {
            pose.at = now_;
        } else {
            const f32 t = static_cast<f32>(k + 1) / static_cast<f32>(count);
            pose.at.resize(now_.size());
            for (usize p = 0; p < now_.size(); ++p) pose.at[p] = before_[p] + (now_[p] - before_[p]) * t;
        }
        fit(pose);
    }
}

void ClothBodyData::fit(Pose& pose) const {
    pose.normals.assign(pose.at.size(), glm::vec3(0.f));
    for (const auto& t : triangles_) {
        const glm::vec3 a = pose.at[t[0]], b = pose.at[t[1]], c = pose.at[t[2]];
        const glm::vec3 n = glm::cross(b - a, c - a); // weighted by area
        for (const u32 k : t) pose.normals[k] += n;
    }
    for (glm::vec3& n : pose.normals) {
        const f32 square = glm::dot(n, n);
        n = square > 1e-30f ? n / std::sqrt(square) : glm::vec3(0.f, 1.f, 0.f);
    }
    pose.low.resize(nodes_.size());
    pose.high.resize(nodes_.size());
    for (usize n = nodes_.size(); n-- > 0;) { // children come after their parents
        const Node& node = nodes_[n];
        if (node.count == 0) {
            pose.low[n] = glm::min(pose.low[n + 1], pose.low[node.first]);
            pose.high[n] = glm::max(pose.high[n + 1], pose.high[node.first]);
            continue;
        }
        glm::vec3 low(std::numeric_limits<f32>::max()), high(-std::numeric_limits<f32>::max());
        for (u32 k = node.first; k < node.first + node.count; ++k) {
            for (const u32 p : triangles_[k]) {
                low = glm::min(low, pose.at[p]);
                high = glm::max(high, pose.at[p]);
            }
        }
        pose.low[n] = low;
        pose.high[n] = high;
    }
}

bool ClothBodyData::closest(u32 pose, const glm::vec3& p, f32 reach, u32 hint, Hit& out) const {
    const Pose& at = poses_[pose];
    f32 best = reach * reach;
    bool found = false;
    const auto look = [&](u32 k) {
        const std::array<u32, 3>& t = triangles_[k];
        const glm::vec3 a = at.at[t[0]], b = at.at[t[1]], c = at.at[t[2]];
        const glm::vec3 part = closestPart(p, a, b, c);
        const glm::vec3 q = a * part.x + b * part.y + c * part.z, off = p - q;
        const f32 square = glm::dot(off, off);
        if (square >= best) return;
        best = square;
        found = true;
        out.point = q;
        out.part = part;
        out.triangle = k;
    };
    if (hint < triangles_.size()) look(hint);
    std::array<u32, 64> stack;
    usize depth = 0;
    if (toBox(p, at.low[0], at.high[0]) < best) stack[depth++] = 0;
    while (depth > 0) {
        const u32 n = stack[--depth];
        if (toBox(p, at.low[n], at.high[n]) >= best) continue;
        const Node& node = nodes_[n];
        if (node.count > 0) {
            for (u32 k = node.first; k < node.first + node.count; ++k) look(k);
            continue;
        }
        const u32 one = n + 1, two = node.first;
        const f32 toOne = toBox(p, at.low[one], at.high[one]), toTwo = toBox(p, at.low[two], at.high[two]);
        const bool oneFirst = toOne <= toTwo;
        if (std::max(toOne, toTwo) < best) stack[depth++] = oneFirst ? two : one;
        if (std::min(toOne, toTwo) < best) stack[depth++] = oneFirst ? one : two;
    }
    if (!found) return false;
    const std::array<u32, 3>& t = triangles_[out.triangle];
    const glm::vec3 smooth = at.normals[t[0]] * out.part.x + at.normals[t[1]] * out.part.y + at.normals[t[2]] * out.part.z;
    const glm::vec3 off = p - out.point;
    const f32 away = std::sqrt(best);
    const f32 side = glm::dot(off, smooth) < 0.f ? -1.f : 1.f;
    out.distance = side * away;
    if (const u8 open = border_[out.triangle]; open != 0 && away > 1e-4f && std::abs(glm::dot(off, smooth)) < 0.7f * away * glm::length(smooth)) {
        for (int k = 0; k < 3; ++k) {
            if ((open >> k & 1) != 0 && out.part[(k + 2) % 3] <= 0.f) return false;
        }
    }
    // Close by, the way there has no direction left.
    const f32 length = glm::length(smooth);
    const glm::vec3 up = length > 1e-6f ? smooth / length : glm::vec3(0.f, 1.f, 0.f);
    const glm::vec3 n = away > 1e-4f ? off * (side / away) : up;
    out.normal = n;
    return true;
}

} // namespace iroha
