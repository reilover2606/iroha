#include "rail_track.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

namespace iroha {

namespace {

constexpr f64 kEvery = 0.5;   // m between samples
constexpr f32 kPointEvery = 4.f; // m between the points of a RailPath, less in tight curves

bool finite(const glm::vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

glm::vec3 across(const glm::vec3& up, const glm::vec3& direction) {
    glm::vec3 u = up - direction * glm::dot(up, direction);
    if (glm::dot(u, u) < 1e-8f) {
        const glm::vec3 other = std::abs(direction.y) < 0.9f ? glm::vec3(0.f, 1.f, 0.f) : glm::vec3(0.f, 0.f, 1.f);
        u = other - direction * glm::dot(other, direction);
    }
    return glm::normalize(u);
}

/// Second derivatives of the cubic spline with continuous curvature through `p` at the parameters `t`.
std::vector<glm::dvec3> bend(const std::vector<glm::dvec3>& p, const std::vector<f64>& t, bool loop, const std::optional<glm::vec3>& first,
                             const std::optional<glm::vec3>& last) {
    const usize n = p.size(); // of a loop, the last point repeats the first
    const auto rise = [&](usize i) { return (p[i + 1] - p[i]) / (t[i + 1] - t[i]); };
    const auto solve = [](std::vector<f64> a, std::vector<f64> b, std::vector<f64> c, std::vector<glm::dvec3> d) {
        const usize m = b.size();
        for (usize i = 1; i < m; ++i) {
            const f64 w = a[i] / b[i - 1];
            b[i] -= w * c[i - 1];
            d[i] -= w * d[i - 1];
        }
        d[m - 1] /= b[m - 1];
        for (usize i = m - 1; i-- > 0;) d[i] = (d[i] - c[i] * d[i + 1]) / b[i];
        return d;
    };
    if (loop) {
        const usize m = n - 1;
        std::vector<f64> a(m), b(m), c(m);
        std::vector<glm::dvec3> d(m);
        for (usize i = 0; i < m; ++i) {
            const usize before = i == 0 ? m - 1 : i - 1;
            const f64 h0 = t[before + 1] - t[before], h1 = t[i + 1] - t[i];
            a[i] = h0;
            b[i] = 2.0 * (h0 + h1);
            c[i] = h1;
            d[i] = 6.0 * (rise(i) - rise(before));
        }
        // Around the corner: Sherman and Morrison.
        const f64 g = -b[0], low = c[m - 1], high = a[0];
        std::vector<f64> bb = b;
        bb[0] -= g;
        bb[m - 1] -= low * high / g;
        std::vector<glm::dvec3> u(m, glm::dvec3(0.0));
        u[0] = glm::dvec3(g);
        u[m - 1] = glm::dvec3(low);
        std::vector<glm::dvec3> x = solve(a, bb, c, d), z = solve(a, bb, c, u);
        const glm::dvec3 f = (x[0] + high / g * x[m - 1]) / (1.0 + z[0].x + high / g * z[m - 1].x);
        for (usize i = 0; i < m; ++i) x[i] -= f * z[i].x;
        x.push_back(x[0]);
        return x;
    }
    std::vector<f64> a(n, 0.0), b(n, 1.0), c(n, 0.0);
    std::vector<glm::dvec3> d(n, glm::dvec3(0.0));
    for (usize i = 1; i + 1 < n; ++i) {
        a[i] = t[i] - t[i - 1];
        b[i] = 2.0 * (t[i + 1] - t[i - 1]);
        c[i] = t[i + 1] - t[i];
        d[i] = 6.0 * (rise(i) - rise(i - 1));
    }
    if (first) {
        const f64 h = t[1] - t[0];
        b[0] = 2.0 * h;
        c[0] = h;
        d[0] = 6.0 * (rise(0) - glm::normalize(glm::dvec3(*first)));
    }
    if (last) {
        const f64 h = t[n - 1] - t[n - 2];
        b[n - 1] = 2.0 * h;
        a[n - 1] = h;
        d[n - 1] = 6.0 * (glm::normalize(glm::dvec3(*last)) - rise(n - 2));
    }
    return solve(a, b, c, d);
}

} // namespace

TrackSample RailTable::at(f64 s) const {
    const f64 inside = std::clamp(s, 0.0, length);
    const f64 at = inside / step;
    const usize k = std::min(static_cast<usize>(at), samples.size() - 2);
    const TrackSample &a = samples[k], &b = samples[k + 1];
    const f32 u = static_cast<f32>(at - static_cast<f64>(k)), h = static_cast<f32>(step);
    const f32 u2 = u * u, u3 = u2 * u;
    TrackSample o;
    o.position = a.position * (2.f * u3 - 3.f * u2 + 1.f) + b.position * (3.f * u2 - 2.f * u3) +
                 h * (a.direction * (u3 - 2.f * u2 + u) + b.direction * (u3 - u2));
    o.direction = glm::normalize(glm::mix(a.direction, b.direction, u));
    o.up = across(glm::mix(a.up, b.up, u), o.direction);
    o.curvature = glm::mix(a.curvature, b.curvature, u);
    if (s != inside) {
        o.position += o.direction * static_cast<f32>(s - inside);
        o.curvature = glm::vec3(0.f);
    }
    return o;
}

RailTable RailTable::part(f64 from, f64 to) const {
    RailTable o;
    o.length = to - from;
    const usize pieces = std::max<usize>(static_cast<usize>(std::ceil(o.length / kEvery)), 1);
    o.step = o.length / static_cast<f64>(pieces);
    for (usize k = 0; k <= pieces; ++k) o.samples.push_back(at(from + o.step * static_cast<f64>(k)));
    return o;
}

Expected<RailTable> layTrack(const TrackDesc& desc) {
    const usize given = desc.points.size();
    if (given < (desc.loop ? 3u : 2u)) return makeError(ErrorCode::InvalidArgument, "a track needs at least {} points", desc.loop ? 3 : 2);
    if (!desc.cants.empty() && desc.cants.size() != given) return makeError(ErrorCode::InvalidArgument, "a track needs one cant for each point");
    if (!desc.ups.empty() && desc.ups.size() != given) return makeError(ErrorCode::InvalidArgument, "a track needs one up for each point");
    if (!(desc.gauge > 0.05f)) return makeError(ErrorCode::InvalidArgument, "the gauge of a track must be above 0");
    for (const glm::vec3& p : desc.points) {
        if (!finite(p)) return makeError(ErrorCode::InvalidArgument, "a point of the track is not finite");
    }
    std::vector<glm::dvec3> p;
    std::vector<usize> from; // which given point it is
    for (usize i = 0; i < given; ++i) {
        const glm::dvec3 next(desc.points[i]);
        if (!p.empty() && glm::distance(p.back(), next) < 0.05) continue; // twice the same
        p.push_back(next);
        from.push_back(i);
    }
    if (desc.loop) {
        while (p.size() > 1 && glm::distance(p.back(), p.front()) < 0.05) {
            p.pop_back();
            from.pop_back();
        }
    }
    if (p.size() < (desc.loop ? 3u : 2u)) return makeError(ErrorCode::InvalidArgument, "the points of a track must lie apart");
    if (desc.loop) {
        p.push_back(p.front());
        from.push_back(from.front());
    }
    const usize n = p.size();
    std::vector<f64> t(n, 0.0);
    for (usize i = 1; i < n; ++i) t[i] = t[i - 1] + glm::distance(p[i], p[i - 1]);
    const auto direction = [](const std::optional<glm::vec3>& d) { return d && finite(*d) && glm::dot(*d, *d) > 1e-8f ? d : std::nullopt; };
    const std::vector<glm::dvec3> m = bend(p, t, desc.loop, direction(desc.startDirection), direction(desc.endDirection));

    struct Place {
        glm::dvec3 position, first, second;
    };
    const auto place = [&](usize i, f64 u) { // u: 0 to 1 within the piece
        const f64 h = t[i + 1] - t[i], b = u, a = 1.0 - u;
        Place o;
        o.position = a * p[i] + b * p[i + 1] + ((a * a * a - a) * m[i] + (b * b * b - b) * m[i + 1]) * (h * h / 6.0);
        o.first = (p[i + 1] - p[i]) / h + ((3.0 * b * b - 1.0) * m[i + 1] - (3.0 * a * a - 1.0) * m[i]) * (h / 6.0);
        o.second = a * m[i] + b * m[i + 1];
        return o;
    };

    // How long it is, in small steps, and from there the places at even distances.
    struct Mark {
        f64 s;
        usize piece;
        f64 u;
    };
    std::vector<Mark> marks{{0.0, 0, 0.0}};
    f64 s = 0.0;
    for (usize i = 0; i + 1 < n; ++i) {
        const usize parts = static_cast<usize>(std::clamp((t[i + 1] - t[i]) / 0.25, 8.0, 4096.0));
        f64 before = glm::length(place(i, 0.0).first);
        for (usize k = 1; k <= parts; ++k) {
            const f64 u = static_cast<f64>(k) / static_cast<f64>(parts), du = (t[i + 1] - t[i]) / static_cast<f64>(parts);
            const f64 mid = glm::length(place(i, u - 0.5 / static_cast<f64>(parts)).first), now = glm::length(place(i, u).first);
            s += du * (before + 4.0 * mid + now) / 6.0;
            before = now;
            marks.push_back({s, i, u});
        }
    }
    RailTable out;
    out.length = s;
    if (!(s > 0.5)) return makeError(ErrorCode::InvalidArgument, "a track must be longer than half a meter");
    const usize pieces = std::max<usize>(static_cast<usize>(std::ceil(s / kEvery)), 1);
    out.step = s / static_cast<f64>(pieces);
    std::vector<f64> parameter(pieces + 1);
    usize mark = 0;
    for (usize k = 0; k <= pieces; ++k) {
        const f64 want = k == pieces ? s : out.step * static_cast<f64>(k);
        while (mark + 2 < marks.size() && marks[mark + 1].s < want) ++mark;
        const Mark &a = marks[mark], &b = marks[mark + 1];
        const f64 part = std::clamp((want - a.s) / std::max(b.s - a.s, 1e-12), 0.0, 1.0);
        const f64 start = b.piece == a.piece ? a.u : 0.0;
        const usize piece = b.piece;
        const f64 u = start + (b.u - start) * part;
        const Place at = place(piece, u);
        const f64 speed = std::max(glm::length(at.first), 1e-9);
        const glm::dvec3 forward = at.first / speed;
        TrackSample o;
        o.position = glm::vec3(at.position);
        o.direction = glm::vec3(forward);
        o.curvature = glm::vec3((at.second - forward * glm::dot(at.second, forward)) / (speed * speed));
        parameter[k] = static_cast<f64>(piece) + u;
        glm::vec3 up(0.f, 1.f, 0.f);
        if (!desc.ups.empty()) up = glm::mix(desc.ups[from[piece]], desc.ups[from[piece + 1]], static_cast<f32>(u));
        o.up = across(up, o.direction);
        out.samples.push_back(o);
    }

    // Banking.
    const usize count = desc.loop ? pieces : pieces + 1;
    std::vector<f32> lean(count, 0.f);
    if (!desc.cants.empty()) {
        for (usize k = 0; k < count; ++k) {
            const usize piece = std::min(static_cast<usize>(parameter[k]), n - 2);
            lean[k] = glm::mix(desc.cants[from[piece]], desc.cants[from[piece + 1]], static_cast<f32>(parameter[k] - static_cast<f64>(piece)));
        }
    } else if (desc.cantSpeed > 0.f) {
        std::vector<f32> wanted(count);
        for (usize k = 0; k < count; ++k) {
            const TrackSample& a = out.samples[k];
            const f32 aside = glm::dot(a.curvature, glm::cross(a.direction, a.up));
            wanted[k] = std::clamp(std::atan(desc.cantSpeed * desc.cantSpeed * aside / 9.81f), -desc.maxCant, desc.maxCant);
        }
        // The rails rise over some way, and lie level where another track goes on.
        const i64 reach = static_cast<i64>(10.0 / out.step), all = static_cast<i64>(count);
        for (i64 k = 0; k < all; ++k) {
            f32 sum = 0.f, weight = 0.f;
            for (i64 j = -reach; j <= reach; j += 2) {
                const i64 at = desc.loop ? ((k + j) % all + all) % all : k + j;
                const f32 w = 1.f - static_cast<f32>(std::abs(j)) / static_cast<f32>(reach + 1);
                weight += w;
                if (at >= 0 && at < all) sum += w * wanted[static_cast<usize>(at)];
            }
            f32 share = 1.f;
            if (!desc.loop) share = glm::smoothstep(0.f, 15.f, static_cast<f32>(out.step) * static_cast<f32>(std::min(k, all - 1 - k)));
            lean[static_cast<usize>(k)] = share * sum / weight;
        }
    }
    for (usize k = 0; k < count; ++k) {
        TrackSample& o = out.samples[k];
        const glm::vec3 right = glm::cross(o.direction, o.up);
        o.up = o.up * std::cos(lean[k]) + right * std::sin(lean[k]);
    }
    if (desc.loop) out.samples.back() = out.samples.front();
    return out;
}

// -- RailPath ---------------------------------------------------------------------------------

RailPath::RailPath(const glm::vec3& start, f32 heading) : points_{start}, at_(start), heading_(heading) {}

glm::vec3 RailPath::direction() const { return glm::normalize(glm::vec3(-std::sin(heading_), grade_, -std::cos(heading_))); }

RailPath& RailPath::straight(f32 length) {
    if (length > 0.f && std::isfinite(length)) run(length, 0.f, 0.f);
    return *this;
}

RailPath& RailPath::turn(f32 radius, f32 angle) {
    radius = std::abs(radius);
    if (!(radius > 0.1f) || !std::isfinite(radius) || !std::isfinite(angle) || angle == 0.f) return *this;
    const f32 round = radius * std::abs(angle);     // the length of the curve without its easing
    const f32 ease = std::min(ease_, 0.95f * round); // begins and ends with half its curvature: it gets that much longer
    run(round + ease, std::copysign(1.f / radius, angle), ease);
    return *this;
}

RailPath& RailPath::grade(f32 rise) {
    if (std::isfinite(rise)) wantedGrade_ = rise;
    return *this;
}

RailPath& RailPath::ease(f32 length) {
    ease_ = std::max(length, 0.f);
    return *this;
}

/// Along the way, by small steps. `length` is on the map.
void RailPath::run(f32 length, f32 curvature, f32 ease) {
    const f32 every = curvature != 0.f ? std::clamp(0.12f / std::abs(curvature), 0.25f, kPointEvery) : kPointEvery;
    const u32 pieces = std::max(static_cast<u32>(std::ceil(length / every)), 1u);
    constexpr u32 kParts = 16;
    const f64 h = static_cast<f64>(length) / (static_cast<f64>(pieces) * kParts);
    glm::dvec3 at(at_);
    const f64 from = heading_;
    // The heading at a distance: curvature grows from 0 over `ease`, and goes back to 0.
    const auto heading = [&](f64 s) {
        const f64 e = ease, l = length;
        f64 turned = 0.0;
        if (e <= 0.0) {
            turned = s;
        } else {
            const f64 up = std::min(s, e), down = std::max(s - (l - e), 0.0);
            turned = up * up / (2.0 * e) + std::max(std::min(s, l - e) - e, 0.0) + (down * e - 0.5 * down * down) / e;
        }
        return from + static_cast<f64>(curvature) * turned;
    };
    for (u32 k = 0; k < pieces; ++k) {
        for (u32 j = 0; j < kParts; ++j) {
            const f64 s = h * (static_cast<f64>(k * kParts + j) + 0.5), a = heading(s);
            const f32 most = 0.0015f * static_cast<f32>(h); // a change of 3 % within 20 m
            grade_ += std::clamp(wantedGrade_ - grade_, -most, most);
            at += h * glm::dvec3(-std::sin(a), static_cast<f64>(grade_), -std::cos(a));
        }
        points_.push_back(glm::vec3(at));
    }
    heading_ = static_cast<f32>(heading(static_cast<f64>(length)));
    at_ = glm::vec3(at);
}

} // namespace iroha
