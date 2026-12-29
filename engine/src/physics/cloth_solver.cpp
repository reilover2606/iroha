#include "physics/cloth_solver.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/matrix.hpp>
#include <glm/vec3.hpp>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <numeric>
#include <ranges>
#include <unordered_map>

namespace iroha {

namespace {

JPH::Vec3 toJolt(const glm::vec3& v) { return {v.x, v.y, v.z}; }
glm::vec3 fromJolt(JPH::Vec3Arg v) { return {v.GetX(), v.GetY(), v.GetZ()}; }
bool finite(const glm::vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

JPH::SoftBodyMotionProperties& motionOf(JPH::Body& soft) { return *static_cast<JPH::SoftBodyMotionProperties*>(soft.GetMotionProperties()); }

struct PlaceHash {
    usize operator()(const glm::vec3& v) const {
        const auto h = [](f32 x) { return std::hash<f32>{}(x == 0.f ? 0.f : x); };
        return h(v.x) * 73856093u ^ h(v.y) * 19349663u ^ h(v.z) * 83492791u;
    }
};

/// Wind and drag: a flat plate in a stream. The stream pushes along its normal, by how squarely it meets it; at a slant
/// that is both lift and drag, which makes flags wave. Solved for the speed at the end of the step, so
/// that light cloth in a storm takes on the storm's speed and no more.
void blow(ClothData& c, JPH::Array<JPH::SoftBodyVertex>& v, JPH::Vec3Arg center, f32 dt) {
    constexpr f32 kAirDensity = 1.2f, kPlate = 1.28f, kSkin = 0.03f;
    std::ranges::fill(c.change, JPH::Vec3::sZero());
    const f32 catches = std::max(c.fabric.air, 0.f);
    if (catches <= 0.f) return;
    std::array<JPH::Vec3, 8> corner;
    for (usize k = 0; k < 8; ++k) corner[k] = toJolt(c.air[k]);
    const bool even = std::ranges::all_of(corner, [&](const JPH::Vec3& w) { return w == corner[0]; });
    const JPH::Vec3 low = c.bounds.mMin - center, size = JPH::Vec3::sMax(c.bounds.GetSize(), JPH::Vec3::sReplicate(1e-3f));
    const f32 k0 = 0.5f * kAirDensity * catches * dt / std::max(c.fabric.weight, 1e-3f);
    for (usize f = 0; f + 2 < c.faces.size(); f += 3) {
        const std::array<u32, 3> i{c.faces[f], c.faces[f + 1], c.faces[f + 2]};
        const JPH::Vec3 a = v[i[0]].mPosition, b = v[i[1]].mPosition, d = v[i[2]].mPosition;
        const JPH::Vec3 cross = (b - a).Cross(d - a);
        const f32 twice = cross.Length();
        if (!(twice > 1e-12f)) continue;
        const JPH::Vec3 n = cross / twice;
        JPH::Vec3 wind = corner[0];
        if (!even) {
            const JPH::Vec3 t = JPH::Vec3::sClamp(((a + b + d) / 3.f - low) / size, JPH::Vec3::sZero(), JPH::Vec3::sOne());
            const auto mix = [](JPH::Vec3Arg p, JPH::Vec3Arg q, f32 s) { return p + (q - p) * s; };
            const f32 x = t.GetX(), y = t.GetY(), z = t.GetZ();
            wind = mix(mix(mix(corner[0], corner[1], x), mix(corner[2], corner[3], x), y), mix(mix(corner[4], corner[5], x), mix(corner[6], corner[7], x), y), z);
        }
        const JPH::Vec3 stream = wind - (v[i[0]].mVelocity + v[i[1]].mVelocity + v[i[2]].mVelocity) / 3.f;
        const f32 speed = stream.Length();
        if (!(speed > 1e-4f)) continue;
        const JPH::Vec3 across = n * stream.Dot(n), along = stream - across;
        const f32 kn = k0 * kPlate * speed, kt = k0 * kSkin * speed;
        // N·s on the triangle; a third for each corner.
        const JPH::Vec3 push = (across * (kn / (1.f + kn)) + along * (kt / (1.f + kt))) * (0.5f * twice * c.fabric.weight / 3.f);
        for (const u32 p : i) c.change[p] += push;
    }
    for (usize p = 0; p < v.size(); ++p) {
        if (v[p].mInvMass > 0.f) v[p].mVelocity += c.change[p] / c.mass[p];
    }
}

/// Threads rub on their neighbors: takes away what moves against each other, not what moves together.
void rub(ClothData& c, JPH::Array<JPH::SoftBodyVertex>& v, f32 dt) {
    const f32 share = (1.f - std::exp(-std::max(c.fabric.damping, 0.f) * dt)) / 3.f; // about six neighbors each
    if (share <= 0.f) return;
    for (const auto& [a, b] : c.edges) {
        const f32 wa = v[a].mInvMass, wb = v[b].mInvMass, w = wa + wb;
        if (w <= 0.f) continue;
        const JPH::Vec3 d = (v[b].mVelocity - v[a].mVelocity) * (share / w);
        v[a].mVelocity += d * wa;
        v[b].mVelocity -= d * wb;
    }
}

/// Threads resist being pulled longer, and give back less than they took: what hangs on them stops bouncing.
void resist(ClothData& c, JPH::Array<JPH::SoftBodyVertex>& v, f32 dt) {
    const f32 k = 0.005f * std::max(c.fabric.damping, 0.f) * c.fabric.stretch * dt;
    if (k <= 0.f) return;
    for (const auto& [a, b] : c.edges) {
        const f32 wa = v[a].mInvMass, wb = v[b].mInvMass;
        const JPH::Vec3 along = v[b].mPosition - v[a].mPosition;
        const f32 l2 = along.LengthSq();
        if (wa + wb <= 0.f || l2 < 1e-14f) continue;
        const JPH::Vec3 push = along * ((v[b].mVelocity - v[a].mVelocity).Dot(along) / l2 * k / (1.f + k * (wa + wb)));
        v[a].mVelocity += push * wa;
        v[b].mVelocity -= push * wb;
    }
}

/// Waves that run through all of it hardly rub on their neighbors: takes away a little of what is not one motion of the whole
/// (Müller et al., Position Based Dynamics, 2007).
void calm(const ClothData& c, JPH::Array<JPH::SoftBodyVertex>& v, f32 dt) {
    const f32 share = 1.f - std::exp(-0.2f * std::max(c.fabric.damping, 0.f) * dt);
    if (share <= 0.f) return;
    JPH::Vec3 middle = JPH::Vec3::sZero(), speed = JPH::Vec3::sZero(), spin = JPH::Vec3::sZero();
    f32 sum = 0.f;
    for (usize p = 0; p < v.size(); ++p) {
        middle += v[p].mPosition * c.mass[p];
        speed += v[p].mVelocity * c.mass[p];
        sum += c.mass[p];
    }
    middle /= sum;
    speed /= sum;
    JPH::Mat44 inertia = JPH::Mat44::sZero();
    f32 trace = 0.f;
    for (usize p = 0; p < v.size(); ++p) {
        const JPH::Vec3 r = v[p].mPosition - middle;
        spin += r.Cross(v[p].mVelocity) * c.mass[p];
        const f32 r2 = r.LengthSq() * c.mass[p];
        trace += r2;
        for (JPH::uint k = 0; k < 3; ++k) inertia.SetColumn3(k, inertia.GetColumn3(k) - r * (r[k] * c.mass[p]));
        for (JPH::uint k = 0; k < 3; ++k) inertia(k, k) += r2;
    }
    if (!(trace > 0.f)) return;
    for (JPH::uint k = 0; k < 3; ++k) inertia(k, k) += 1e-4f * trace; // rolled up to a line, it has none along that
    inertia(3, 3) = 1.f;
    const JPH::Vec3 turn = inertia.Inversed3x3().Multiply3x3(spin);
    for (usize p = 0; p < v.size(); ++p) {
        if (v[p].mInvMass > 0.f) v[p].mVelocity += (speed + turn.Cross(v[p].mPosition - middle) - v[p].mVelocity) * share;
    }
}

/// How far a particle may go before findClose has to look again.
f32 margin(const ClothData& c) { return std::max(c.apart, 0.4f * c.edge); }

/// Particles that lie on a face elsewhere in the cloth, or could soon.
void findClose(ClothData& c, const JPH::Array<JPH::SoftBodyVertex>& v) {
    const f32 stray = margin(c), reach = c.apart + stray, cell = c.edge + 2.f * reach, near1 = std::max(1.2f * c.apart, 1.5f * c.edge), near2 = near1 * near1;
    const u32 count = static_cast<u32>(v.size()), buckets = std::max(2 * count, 16u);
    const auto cellAt = [&](JPH::Vec3Arg p) { return glm::ivec3(glm::floor(fromJolt(p) / cell)); };
    const auto bucket = [&](const glm::ivec3& k) {
        const u32 h = static_cast<u32>(k.x) * 92837111u ^ static_cast<u32>(k.y) * 689287499u ^ static_cast<u32>(k.z) * 283923481u;
        return h % buckets;
    };
    std::swap(c.close, c.closeBefore);
    c.close.clear();
    auto known = c.closeBefore.begin();
    c.cells.assign(buckets + 1, 0);
    c.sorted.resize(count);
    c.cellOf.resize(count);
    for (u32 p = 0; p < count; ++p) {
        c.cellOf[p] = cellAt(v[p].mPosition);
        ++c.cells[bucket(c.cellOf[p])];
    }
    std::partial_sum(c.cells.begin(), c.cells.end(), c.cells.begin());
    for (u32 p = 0; p < count; ++p) c.sorted[--c.cells[bucket(c.cellOf[p])]] = p;
    for (u32 f = 0; f < c.faces.size(); f += 3) {
        const std::array<u32, 3> i{c.faces[f], c.faces[f + 1], c.faces[f + 2]};
        const JPH::Vec3 a = v[i[0]].mPosition, b = v[i[1]].mPosition, d = v[i[2]].mPosition;
        const JPH::Vec3 low = JPH::Vec3::sMin(a, JPH::Vec3::sMin(b, d)) - JPH::Vec3::sReplicate(reach), high = JPH::Vec3::sMax(a, JPH::Vec3::sMax(b, d)) + JPH::Vec3::sReplicate(reach);
        const JPH::Vec3 n = (b - a).Cross(d - a).NormalizedOr(JPH::Vec3::sZero());
        // Across each edge, away from the face.
        const JPH::Vec3 ab = (b - a).Cross(n).NormalizedOr(JPH::Vec3::sZero()), bd = (d - b).Cross(n).NormalizedOr(JPH::Vec3::sZero()), da = (a - d).Cross(n).NormalizedOr(JPH::Vec3::sZero());
        while (known != c.closeBefore.end() && known->face < f) ++known;
        const auto knownEnd = std::find_if(known, c.closeBefore.end(), [f](const ClothData::Close& k) { return k.face != f; });
        const glm::ivec3 first = cellAt(low), last = glm::min(cellAt(high), first + 8);
        for (int z = first.z; z <= last.z; ++z) {
            for (int y = first.y; y <= last.y; ++y) {
                for (int x = first.x; x <= last.x; ++x) {
                    const glm::ivec3 at(x, y, z);
                    const u32 h = bucket(at);
                    for (u32 s = c.cells[h]; s < c.cells[h + 1]; ++s) {
                        const u32 p = c.sorted[s];
                        if (c.cellOf[p] != at || p == i[0] || p == i[1] || p == i[2]) continue;
                        const JPH::Vec3 q = v[p].mPosition;
                        if (JPH::Vec3::sLess(q, low).TestAnyXYZTrue() || JPH::Vec3::sGreater(q, high).TestAnyXYZTrue()) continue;
                        const f32 off = (q - a).Dot(n);
                        if (std::abs(off) > reach || (q - a).Dot(ab) > stray || (q - b).Dot(bd) > stray || (q - d).Dot(da) > stray) continue;
                        // What is as close when the cloth lies flat is a neighbor.
                        if (std::ranges::any_of(i, [&](u32 k) { return glm::dot(c.rest[k] - c.rest[p], c.rest[k] - c.rest[p]) < near2; })) continue;
                        const auto was = std::find_if(known, knownEnd, [p](const ClothData::Close& k) { return k.particle == p; });
                        c.close.push_back({p, f, was != knownEnd ? was->side : off < 0.f ? -1.f : 1.f}); // it did not get through: it goes back
                    }
                }
            }
        }
    }
}

/// Keep them `apart`: what would bring them closer in this small step stops, and what already is too close moves out.
void foldOn(ClothData& c, JPH::Array<JPH::SoftBodyVertex>& v, f32 dt) {
    const f32 rough = std::min(c.fabric.friction, 1.f);
    for (ClothData::Close& pair : c.close) {
        JPH::SoftBodyVertex& p = v[pair.particle];
        const std::array<JPH::SoftBodyVertex*, 3> q{&v[c.faces[pair.face]], &v[c.faces[pair.face + 1]], &v[c.faces[pair.face + 2]]};
        const JPH::Vec3 ab = q[1]->mPosition - q[0]->mPosition, ac = q[2]->mPosition - q[0]->mPosition, ap = p.mPosition - q[0]->mPosition;
        const JPH::Vec3 cross = ab.Cross(ac);
        const f32 square = cross.LengthSq();
        if (!(square > 1e-20f)) continue;
        const JPH::Vec3 n = cross * (pair.side / std::sqrt(square));
        const f32 y = ap.Cross(ac).Dot(cross) / square, z = ab.Cross(ap).Dot(cross) / square, x = 1.f - y - z;
        const f32 now = ap.Dot(n);
        if (std::min({x, y, z}) < -0.05f) { // beside it: free to go around its edge
            if (now < 0.f) pair.side = -pair.side;
            continue;
        }
        const std::array<f32, 3> part{x, y, z};
        JPH::Vec3 closing = p.mVelocity;
        f32 w = p.mInvMass;
        for (usize k = 0; k < 3; ++k) {
            closing -= q[k]->mVelocity * part[k];
            w += part[k] * part[k] * q[k]->mInvMass;
        }
        const f32 along = closing.Dot(n);
        if (now + along * dt >= c.apart || w <= 0.f) continue;
        const f32 stop = std::max(std::min(c.apart - now, 0.f) / dt - along, 0.f);
        // Coulomb: what slides loses as much as is pushed, times the friction.
        const JPH::Vec3 slide = closing - n * along;
        const f32 sliding = slide.Length();
        const JPH::Vec3 push = (n * stop - (sliding > 1e-6f ? slide * std::min(rough * (stop + 0.05f) / sliding, 1.f) : JPH::Vec3::sZero())) / w;
        const JPH::Vec3 off = n * (std::max(c.apart - now, 0.f) / w);
        p.mVelocity += push * p.mInvMass;
        p.mPosition += off * p.mInvMass;
        for (usize k = 0; k < 3; ++k) {
            q[k]->mVelocity -= push * (part[k] * q[k]->mInvMass);
            q[k]->mPosition -= off * (part[k] * q[k]->mInvMass);
        }
    }
}

// -- Clothes --------------------------------------------------------------------------------------

/// Where the wearer takes a point in this step. The cloth is there from its start on, and what it meets goes from there.
glm::vec3 carriedAt(const ClothData& c, const glm::vec3& p) { return c.carried ? c.carryAround + c.carryBy + c.carryTurn * (p - c.carryAround) : p; }
glm::vec3 beforeCarried(const ClothData& c, const glm::vec3& p) {
    return c.carried ? c.carryAround + glm::inverse(c.carryTurn) * (p - c.carryAround - c.carryBy) : p;
}

/// The motion of its targets as a whole in this step, and how much of it the cloth is taken along: what `inertia` leaves, and more
/// when they go farther than cloth can follow.
void follow(ClothData& c, f32 dt) {
    if (c.carried || !c.alone || c.to.empty() || c.from == c.to) return;
    glm::vec3 a(0.f), b(0.f);
    const f32 share = 1.f / static_cast<f32>(c.to.size());
    for (usize p = 0; p < c.to.size(); ++p) {
        a += c.from[p] * share;
        b += c.to[p] * share;
    }
    // The turn that fits best (Müller et al., A Robust Method to Extract the Rotational Part of Deformations, 2016).
    glm::mat3 m(0.f);
    for (usize p = 0; p < c.to.size(); ++p) m += glm::outerProduct(c.to[p] - b, c.from[p] - a);
    glm::quat q(1.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < 24; ++k) {
        const glm::mat3 r = glm::mat3_cast(q);
        const glm::vec3 w = (glm::cross(r[0], m[0]) + glm::cross(r[1], m[1]) + glm::cross(r[2], m[2])) /
                            (std::abs(glm::dot(r[0], m[0]) + glm::dot(r[1], m[1]) + glm::dot(r[2], m[2])) + 1e-9f);
        const f32 angle = glm::length(w);
        if (!(angle > 1e-6f)) break;
        q = glm::normalize(glm::angleAxis(std::min(angle, 1.f), w / angle) * q);
    }
    if (q.w < 0.f) q = -q;
    const f32 way = glm::distance(a, b), turn = 2.f * std::acos(std::clamp(q.w, 0.f, 1.f));
    constexpr f32 kWay = 0.15f, kTurn = 0.35f;
    f32 along = 1.f - c.inertia;
    if (way > kWay) along = std::max(along, 1.f - kWay / way);
    if (turn > kTurn) along = std::max(along, 1.f - kTurn / turn);
    if (way > 0.5f + 30.f * dt) along = 1.f; // put somewhere else
    if (along <= 0.f) return;
    c.carried = true;
    c.carryAround = a;
    c.carryBy = (b - a) * along;
    c.carryTurn = glm::slerp(glm::quat(1.f, 0.f, 0.f, 0.f), q, along);
}

/// How far out of a body cloth is pulled that got inside. Deeper, it could come out on the wrong side.
constexpr f32 kDeep = 0.06f, kInside = 0.015f;
/// With clothes, the skin tells which side is right, up to here.
constexpr f32 kDeepest = 0.6f;

/// Particles near the bodies it lies on, or that could get there soon. `along`: the part of the step that is done, `until`: that these are for.
void findSkin(ClothData& c, const JPH::Array<JPH::SoftBodyVertex>& v, JPH::Vec3Arg center, f32 along, f32 until, f32 dt) {
    constexpr f32 kSlide = 0.008f;
    const f32 gap = 0.5f * c.thickness, soon = (until - along) * dt, left = (1.f - along) * dt;
    std::swap(c.contacts, c.contactsBefore);
    c.contacts.clear();
    if (along <= 0.f) c.contactsBefore.clear();
    std::vector<usize> ends = std::move(c.contactEnds);
    c.contactEnds.clear();
    usize known = 0;
    for (usize n = 0; n < c.lies.size(); ++n) {
        ClothData::Lies& l = c.lies[n];
        const usize knownEnd = along > 0.f && n < ends.size() ? ends[n] : 0;
        known = n > 0 && along > 0.f && n - 1 < ends.size() ? ends[n - 1] : 0;
        if (!l.body) {
            c.contactEnds.push_back(c.contacts.size());
            continue;
        }
        const ClothBodyData& body = *l.body;
        const bool moves = l.seen != body.version();
        // Put somewhere else, it was not in between.
        const bool jumps = c.carried && (glm::dot(c.carryBy, c.carryBy) > 1.f || std::abs(c.carryTurn.w) < 0.85f);
        const u32 poses = body.poseCount();
        const u32 pose = moves && !jumps ? std::min(static_cast<u32>(std::ceil(until * static_cast<f32>(poses) - 1e-3f)), poses) - 1 : poses - 1;
        const f32 then = moves && !jumps ? static_cast<f32>(pose + 1) / static_cast<f32>(poses) : 1.f;
        for (u32 p = 0; p < v.size(); ++p) {
            if (v[p].mInvMass <= 0.f) continue;
            const JPH::Vec3 at = center + v[p].mPosition;
            while (known < knownEnd && c.contactsBefore[known].particle < p) ++known;
            if (known < knownEnd && c.contactsBefore[known].particle == p) { // it hardly slid on, or came closer: still the same place
                const ClothData::Contact& was = c.contactsBefore[known];
                if ((at - (was.point - was.speed * left) + (v[p].mVelocity - was.speed) * soon - was.from).LengthSq() < kSlide * kSlide) {
                    c.contacts.push_back(was);
                    continue;
                }
            }
            // The body as it is then has not all of its way behind it, unlike cloth that is carried along.
            glm::vec3 x = fromJolt(at);
            if (c.carried) x += (beforeCarried(c, x) - x) * (1.f - then);
            ClothBodyData::Hit hit;
            const f32 fast = std::min(v[p].mVelocity.Length() * soon, 0.1f);
            const bool close = body.closest(pose, x, kDeep + gap + fast, l.hints[p], hit);
            if (close) l.hints[p] = hit.triangle;
            if (!close || hit.distance < -kInside) {
                // Deep inside, the closest way out may be the wrong one: it goes back to the side on which the skin has it.
                if (c.to.empty() || (!c.loose.empty() && c.loose[p] > kDeepest)) {
                    if (!close || hit.distance < -kDeep) continue;
                } else {
                    const glm::vec3 from = carriedAt(c, c.from[p]), home = from + (c.to[p] - from) * until;
                    ClothBodyData::Hit side, whole;
                    glm::vec3 there = home;
                    if (c.carried) there += (beforeCarried(c, home) - home) * (1.f - then);
                    const bool sure = body.closest(pose, there, kDeep + gap, ~0u, side) && side.distance > -0.5f * kDeep;
                    const bool behind = sure && glm::dot(x - side.point, side.normal) < 0.f;
                    if (close) {
                        if (behind && glm::dot(side.normal, hit.normal) < 0.5f) hit = side;
                        else if (hit.distance < -kDeep) continue;
                    } else {
                        if (!behind || !body.closest(pose, x, kDeepest, ~0u, whole) || whole.distance > 0.f) continue;
                        hit = side;
                    }
                }
            }
            const glm::vec3 last = body.now(hit), first = moves ? carriedAt(c, body.before(hit)) : last;
            const JPH::Vec3 point = toJolt(last), speed = toJolt((last - first) / dt);
            // Where the skin itself goes through another part of it (an armpit), there is no way out that is not too far.
            if (!c.loose.empty() && c.loose[p] <= kDeepest && glm::dot(c.to[p] - last, hit.normal) + c.loose[p] < gap) continue;
            c.contacts.push_back({p, point, toJolt(hit.normal), speed, at - (point - speed * left)});
        }
        c.contactEnds.push_back(c.contacts.size());
    }
}

/// Keep it out of them. `left`: s until the end of the step, after this small one.
void layOn(ClothData& c, JPH::Array<JPH::SoftBodyVertex>& v, JPH::Vec3Arg center, f32 left, f32 dt) {
    const f32 gap = 0.5f * c.thickness, rough = std::max(c.fabric.friction, 0.f);
    for (const ClothData::Contact& on : c.contacts) {
        JPH::SoftBodyVertex& p = v[on.particle];
        const JPH::Vec3 surface = on.point - on.speed * left - center;
        const f32 off = (p.mPosition + (p.mVelocity - on.speed) * dt - (surface - on.speed * dt)).Dot(on.normal);
        if (off >= gap) continue;
        const JPH::Vec3 closing = p.mVelocity - on.speed;
        const f32 along = closing.Dot(on.normal);
        const f32 now = (p.mPosition - (surface - on.speed * dt)).Dot(on.normal);
        if (now < gap) p.mPosition += on.normal * (gap - now); // moved, not pushed: it does not fly off
        const f32 stop = std::max(std::min(gap - now, 0.f) / dt - along, 0.f);
        const JPH::Vec3 slide = closing - on.normal * along;
        const f32 sliding = slide.Length();
        p.mVelocity += on.normal * stop;
        if (sliding > 1e-6f) p.mVelocity -= slide * std::min(rough * (stop + 0.02f) / sliding, 1.f);
    }
}

/// Keep each particle near where it belongs, and pull it there. `along`: the part of the step that this small one ends at.
void belong(ClothData& c, JPH::Array<JPH::SoftBodyVertex>& v, JPH::Vec3Arg center, f32 along, f32 h, f32 dt) {
    if (c.to.empty()) return;
    const f32 w = c.shape;
    for (usize p = 0; p < v.size(); ++p) {
        const f32 loose = c.loose.empty() ? std::numeric_limits<f32>::max() : c.loose[p];
        if (loose > 1e3f && w <= 0.f) continue;
        const glm::vec3 from = carriedAt(c, c.from[p]);
        const JPH::Vec3 speed = toJolt((c.to[p] - from) / dt), to = toJolt(from + (c.to[p] - from) * along) - center;
        JPH::SoftBodyVertex& x = v[p];
        if (loose <= 0.f) {
            x.mVelocity = (to - x.mPosition) / h;
            x.mInvMass = 0.f;
            continue;
        }
        if (x.mInvMass <= 0.f) continue; // pinned
        if (w > 0.f) x.mVelocity = (x.mVelocity + (to - speed * h - x.mPosition) * (h * w * w) + speed * (2.f * w * h)) / (1.f + 2.f * w * h + h * h * w * w);
        const JPH::Vec3 off = x.mPosition + x.mVelocity * h - to;
        const f32 far2 = off.LengthSq();
        if (far2 > loose * loose) x.mVelocity -= off * ((1.f - loose / std::sqrt(far2)) / h);
    }
}

} // namespace

ClothData::Pin* ClothData::pinOf(u32 particle) {
    const auto it = std::ranges::find(pins, particle, &Pin::particle);
    return it != pins.end() ? &*it : nullptr;
}

bool ClothData::toldOf(const JPH::BodyID& body) const { return std::ranges::find(meets, body, [](const auto& m) { return m.first; }) != meets.end(); }

bool ClothData::collidesWith(const JPH::BodyID& body) const {
    const auto told = std::ranges::find(meets, body, [](const auto& m) { return m.first; });
    if (told != meets.end()) return told->second;
    return std::ranges::find(pins, body, &Pin::id) == pins.end();
}

Expected<void> prepareCloth(const ClothDesc& desc, ClothData& c, JPH::SoftBodyCreationSettings& settings) {
    const auto bad = [](const char* why) { return makeError(ErrorCode::InvalidArgument, "Physics::createCloth: {}", why); };
    if (desc.vertices.size() < 3 || desc.indices.size() < 3 || desc.indices.size() % 3 != 0) return bad("it needs triangles");
    if (desc.vertices.size() > (1u << 22)) return bad("too many vertices");
    if (!finite(desc.position) || !finite(desc.scale) || !std::isfinite(glm::dot(desc.rotation, desc.rotation)) || !(glm::length(desc.rotation) > 1e-6f))
        return bad("a value is not finite");
    const ClothFabric& f = desc.fabric;
    for (const f32 value : {f.weight, f.stretch, f.shear, f.bend, f.damping, f.friction, f.air, desc.thickness, desc.wind, desc.gravityFactor, desc.pressure}) {
        if (!std::isfinite(value)) return bad("a value is not finite");
    }
    if (!(f.weight > 0.f) || !(f.stretch > 0.f) || !(f.shear > 0.f)) return bad("weight, stretch and shear must be positive");
    if (f.bend < 0.f || desc.thickness < 0.f) return bad("a value is negative");
    for (const u32 i : desc.indices) {
        if (i >= desc.vertices.size()) return bad("an index is out of range");
    }
    c.fabric = f;
    c.thickness = desc.thickness;
    c.wind = desc.wind;
    c.gravityFactor = desc.gravityFactor;
    c.iterations = std::clamp(desc.iterations, 1u, 1000u);
    c.selfCollision = desc.selfCollision;
    c.layer = static_cast<u8>(desc.layer % kPhysicsLayers);
    c.userData = desc.userData;

    // One particle for the vertices at each place.
    std::unordered_map<glm::vec3, u32, PlaceHash> places;
    places.reserve(desc.vertices.size());
    c.particleOf.reserve(desc.vertices.size());
    for (const glm::vec3& v : desc.vertices) {
        if (!finite(v)) return bad("a vertex is not finite");
        const auto [it, fresh] = places.try_emplace(v, static_cast<u32>(c.rest.size()));
        if (fresh) c.rest.push_back(v * desc.scale);
        c.particleOf.push_back(it->second);
    }
    c.mass.assign(c.rest.size(), 0.f);
    const bool mirrored = desc.scale.x * desc.scale.y * desc.scale.z < 0.f;
    for (usize i = 0; i + 2 < desc.indices.size(); i += 3) {
        const u32 p = c.particleOf[desc.indices[i]], q = c.particleOf[desc.indices[i + (mirrored ? 2 : 1)]], r = c.particleOf[desc.indices[i + (mirrored ? 1 : 2)]];
        const f32 area = 0.5f * glm::length(glm::cross(c.rest[q] - c.rest[p], c.rest[r] - c.rest[p]));
        if (p == q || q == r || p == r || !(area > 1e-12f)) continue;
        for (const u32 k : {p, q, r}) {
            c.faces.push_back(k);
            c.mass[k] += area * f.weight / 3.f;
        }
    }
    if (c.faces.empty()) return bad("its triangles have no area");

    // Each edge once. Vertices without triangles weigh next to nothing and stay out of the way.
    std::vector<u64> keys;
    keys.reserve(c.faces.size());
    for (usize i = 0; i < c.faces.size(); i += 3) {
        for (int k = 0; k < 3; ++k) {
            const u32 p = c.faces[i + static_cast<usize>(k)], q = c.faces[i + static_cast<usize>((k + 1) % 3)];
            keys.push_back(u64{std::min(p, q)} << 32 | std::max(p, q));
        }
    }
    std::ranges::sort(keys);
    const auto twice = std::ranges::unique(keys);
    keys.erase(twice.begin(), twice.end());
    f32 sum = 0.f;
    for (const u64 key : keys) {
        const u32 p = static_cast<u32>(key >> 32), q = static_cast<u32>(key);
        c.edges.push_back({p, q});
        c.lengths.push_back(glm::distance(c.rest[p], c.rest[q]));
        sum += c.lengths.back();
    }
    const f32 edge = sum / static_cast<f32>(c.edges.size());
    c.edge = edge;
    c.apart = std::max(desc.thickness, 1e-4f);
    const f32 lightest = std::max(1e-3f * edge * edge * f.weight, 1e-9f);
    for (f32& m : c.mass) m = std::max(m, lightest);
    c.change.resize(c.rest.size());

    // Where it starts.
    const glm::quat turn = glm::normalize(desc.rotation);
    glm::vec3 center(0.f);
    for (const glm::vec3& r : c.rest) {
        c.now.push_back(desc.position + turn * r);
        center += c.now.back() / static_cast<f32>(c.rest.size());
    }
    if (!desc.start.empty()) {
        if (desc.start.size() != desc.vertices.size()) return bad("as many starts as vertices are needed");
        center = glm::vec3(0.f);
        for (usize k = 0; k < desc.start.size(); ++k) {
            if (!finite(desc.start[k])) return bad("a start is not finite");
            c.now[c.particleOf[k]] = desc.start[k];
        }
    }
    c.before = c.now;
    c.alone = desc.alone;
    if (!std::isfinite(desc.shape) || desc.shape < 0.f) return bad("shape must be 0 or more");
    c.shape = desc.shape;
    c.inertia = std::isfinite(desc.inertia) ? std::clamp(desc.inertia, 0.f, 1.f) : 1.f;
    if (!desc.loose.empty()) {
        if (desc.loose.size() != desc.vertices.size()) return bad("as many values of `loose` as vertices are needed");
        c.loose.assign(c.rest.size(), std::numeric_limits<f32>::max());
        for (usize k = 0; k < desc.loose.size(); ++k) {
            if (std::isnan(desc.loose[k])) return bad("a value of `loose` is not a number");
            f32& l = c.loose[c.particleOf[k]];
            l = std::min(l, desc.loose[k]);
        }
    }
    if (!c.loose.empty() || c.shape > 0.f) c.from = c.to = c.now;
    for (const ClothBodyHandle b : desc.bodies) c.lies.push_back({.handle = b, .hints = std::vector<u32>(c.rest.size(), ~0u)});

    for (const ClothPin& p : desc.pins) {
        if (p.vertex >= desc.vertices.size()) return bad("a pin's vertex is out of range");
        if (!(p.breakForce > 0.f)) return bad("a pin's breakForce must be positive");
    }

    settings.mPosition = toJolt(desc.position);
    settings.mRotation = {turn.x, turn.y, turn.z, turn.w};
    settings.mMakeRotationIdentity = true;
    settings.mNumIterations = c.iterations;
    settings.mLinearDamping = 0.f; // see rub: Jolt's would slow what is carried along, and falsify the pins' forces
    settings.mFriction = std::max(f.friction, 0.f);
    settings.mRestitution = 0.f;
    settings.mGravityFactor = desc.gravityFactor;
    settings.mVertexRadius = 0.5f * desc.thickness;
    settings.mAllowSleeping = desc.canSleep;
    settings.mFacesDoubleSided = true;
    // n R T: the pressure times the volume, which is that of the mesh at rest.
    f32 volume = 0.f;
    for (usize i = 0; i < c.faces.size(); i += 3) volume += glm::dot(c.rest[c.faces[i]], glm::cross(c.rest[c.faces[i + 1]], c.rest[c.faces[i + 2]])) / 6.f;
    settings.mPressure = desc.pressure > 0.f ? desc.pressure * std::abs(volume) : 0.f;
    return {};
}

JPH::Ref<JPH::SoftBodySharedSettings> weave(const ClothData& c) {
    const ClothFabric& f = c.fabric;
    std::vector<bool> held(c.rest.size(), false);
    for (const u32 p : c.anchors) held[p] = true;
    JPH::Ref<JPH::SoftBodySharedSettings> shared = new JPH::SoftBodySharedSettings;
    shared->mVertices.reserve(c.rest.size());
    for (usize p = 0; p < c.rest.size(); ++p) {
        // Edges are measured here: at rest, not turned.
        shared->mVertices.push_back(JPH::SoftBodySharedSettings::Vertex(JPH::Float3(c.rest[p].x, c.rest[p].y, c.rest[p].z), JPH::Float3(0.f, 0.f, 0.f), held[p] ? 0.f : 1.f / c.mass[p]));
    }
    for (usize i = 0; i < c.faces.size(); i += 3) shared->AddFace(JPH::SoftBodySharedSettings::Face(c.faces[i], c.faces[i + 1], c.faces[i + 2]));
    JPH::SoftBodySharedSettings::VertexAttributes how;
    how.mCompliance = 1.f / f.stretch;
    how.mShearCompliance = 1.f / f.shear;
    // Between two triangles of an even mesh, energy = 3/2 x stiffness x angle².
    how.mBendCompliance = f.bend > 0.f ? 1.f / (3e-6f * f.bend) : FLT_MAX;
    how.mLRAType = f.stretch >= 1000.f && !c.anchors.empty() ? JPH::SoftBodySharedSettings::ELRAType::GeodesicDistance : JPH::SoftBodySharedSettings::ELRAType::None;
    how.mLRAMaxDistanceMultiplier = 1.02f;
    shared->CreateConstraints(&how, 1, f.bend > 0.f ? JPH::SoftBodySharedSettings::EBendType::Dihedral : JPH::SoftBodySharedSettings::EBendType::None);
    shared->Optimize();

    return shared;
}

namespace {

/// Where a pin belongs, from the middle of the cloth.
JPH::Vec3 placeOf(const ClothData::Pin& pin, const JPH::Body* body, JPH::Vec3Arg center) {
    const JPH::Vec3 at = toJolt(pin.at);
    return body ? body->GetRotation() * at + (body->GetCenterOfMassPosition() - center) : at - center;
}

} // namespace

void beforeClothStep(ClothData& c, JPH::Body& soft, const JPH::BodyLockInterface& bodies, f32 dt) {
    auto& v = motionOf(soft).GetVertices();
    c.touching = 0;
    const JPH::Vec3 center = soft.GetCenterOfMassPosition();
    follow(c, dt);
    if (c.carried) {
        const JPH::Quat turn(c.carryTurn.x, c.carryTurn.y, c.carryTurn.z, c.carryTurn.w);
        for (JPH::SoftBodyVertex& p : v) {
            p.mPosition = toJolt(carriedAt(c, fromJolt(center + p.mPosition))) - center;
            p.mVelocity = turn * p.mVelocity;
        }
    }
    // Pins first: the wind and the friction see how they move.
    for (const ClothData::Pin& pin : c.pins) {
        JPH::SoftBodyVertex& p = v[pin.particle];
        const JPH::Body* b = pin.id.IsInvalid() ? nullptr : bodies.TryGetBody(pin.id);
        JPH::Vec3 target = placeOf(pin, b, center);
        if (!c.fine && b && !b->IsStatic() && b->IsActive()) target += b->GetPointVelocityCOM(b->GetRotation() * toJolt(pin.at)) * dt; // Jolt moves both at once
        p.mVelocity = (target - p.mPosition) / dt;
        p.mInvMass = 0.f;
    }
    if (!c.loose.empty()) {
        for (usize p = 0; p < v.size(); ++p) {
            if (c.loose[p] > 0.f) continue;
            v[p].mVelocity = toJolt((c.to[p] - carriedAt(c, c.from[p])) / dt);
            v[p].mInvMass = 0.f;
        }
    }
    blow(c, v, center, dt);
    rub(c, v, dt);
    if (!c.fine) resist(c, v, dt);
    calm(c, v, dt);
}

void afterClothStep(ClothData& c, JPH::Body& soft) {
    const auto& v = motionOf(soft).GetVertices();
    const JPH::Vec3 center = soft.GetCenterOfMassPosition();
    for (usize p = 0; p < v.size(); ++p) c.now[p] = fromJolt(center + v[p].mPosition);
}

bool clothRests(ClothData& c, JPH::Body& soft, f32 dt, bool may) {
    auto& m = *static_cast<JPH::SoftBodyMotionProperties*>(soft.GetMotionProperties());
    JPH::Array<JPH::SoftBodyVertex>& v = m.GetVertices();
    f32 fastest = 0.f;
    for (const JPH::SoftBodyVertex& p : v) fastest = std::max(fastest, p.mVelocity.LengthSq());
    may = may && m.GetAllowSleeping();
    c.calmFor = may && fastest < 0.03f ? c.calmFor + dt : 0.f;
    // Folds that press on each other never quite agree, and a few particles between them tremble faster than that. It is at
    // rest when the others get no farther than 1 cm in a second; 3 cm when it has been creeping for long.
    const JPH::Vec3 at = soft.GetCenterOfMassPosition();
    bool stays = may && c.stayedAt.size() == v.size();
    if (stays) {
        const f32 creep = c.selfCollision ? 0.01f + 0.02f * std::min(c.slowFor / 6.f, 1.f) : 0.01f;
        usize gone = 0;
        for (usize i = 0; i < v.size(); ++i) gone += (at + v[i].mPosition - c.stayedAt[i]).LengthSq() > creep * creep ? 1 : 0;
        stays = gone <= (c.selfCollision ? v.size() / 20 : 0);
    }
    c.slowFor = stays || c.stayedFor > 0.25f ? c.slowFor + dt : 0.f;
    c.stayedFor = stays ? c.stayedFor + dt : 0.f;
    if (!stays) {
        c.stayedAt.resize(v.size());
        for (usize i = 0; i < v.size(); ++i) c.stayedAt[i] = at + v[i].mPosition;
    }
    if (!(c.calmFor > 0.5f) && !(c.stayedFor > 1.f)) return false;
    c.calmFor = 0.f;
    c.stayedFor = 0.f;
    c.slowFor = 0.f;
    c.stayedAt.clear();
    for (JPH::SoftBodyVertex& p : v) p.mVelocity = JPH::Vec3::sZero();
    return true;
}

void fineClothStep(ClothData& c, JPH::Body& soft, JPH::PhysicsSystem& system, f32 dt) {
    JPH::SoftBodyMotionProperties& m = motionOf(soft);
    auto& v = m.GetVertices();
    const JPH::BodyLockInterface& bodies = system.GetBodyLockInterfaceNoLock();
    // What steps alone does so for the time a frame takes, however long: its small steps stay the same.
    const u32 steps = c.alone ? static_cast<u32>(std::clamp(std::ceil(static_cast<f32>(c.iterations) * dt * 60.f - 0.01f), 1.f, 1e4f)) : c.iterations;
    const f32 h = dt / static_cast<f32>(steps);
    const JPH::Vec3 fall = system.GetGravity() * (m.GetGravityFactor() * h);

    // The bodies that hold it have made their step without it. Here they go the same way again, and give way to its pull.
    struct Holder {
        const JPH::Body* body = nullptr;
        JPH::Mat44 light = JPH::Mat44::sZero(); ///< inverse inertia, 1/kg m²
        f32 lightness = 0.f;                    ///< 1/kg
        JPH::Vec3 speed = JPH::Vec3::sZero(), spin = JPH::Vec3::sZero(), moved = JPH::Vec3::sZero(), turned = JPH::Vec3::sZero(); ///< by the cloth
    };
    struct Held {
        i32 holder = -1;
        JPH::Vec3 from = JPH::Vec3::sZero(), to = JPH::Vec3::sZero(), arm = JPH::Vec3::sZero(); ///< in the world
        JPH::Vec3 pull = JPH::Vec3::sZero(); ///< N·s
        JPH::Vec3 goes = JPH::Vec3::sZero(); ///< its speed if nothing pulls
        f32 mass = 0.f;                      ///< what stands for the holder in the solver, 0 = cannot be moved
    };
    std::vector<Holder> holders;
    std::vector<Held> held(c.pins.size());
    const JPH::Vec3 start = soft.GetCenterOfMassPosition();
    for (usize k = 0; k < c.pins.size(); ++k) {
        const ClothData::Pin& pin = c.pins[k];
        Held& s = held[k];
        const JPH::Body* b = pin.id.IsInvalid() ? nullptr : bodies.TryGetBody(pin.id);
        s.from = start + v[pin.particle].mPosition;
        s.to = placeOf(pin, b, JPH::Vec3::sZero());
        if (pin.anchor(b)) continue;
        s.mass = 20.f * c.mass[pin.particle]; // light: the pull is read from its velocity, and what is lost in that counts times the mass
        if (!b || !b->IsDynamic() || !b->IsActive() || c.still) continue;
        s.arm = s.to - b->GetCenterOfMassPosition();
        const auto known = std::ranges::find(holders, b, &Holder::body);
        s.holder = static_cast<i32>(known - holders.begin());
        if (known == holders.end()) holders.push_back({.body = b, .light = b->GetInverseInertia(), .lightness = b->GetMotionProperties()->GetInverseMass()});
    }
    for (Held& s : held) { // but no heavier than its part of the body
        if (s.holder < 0) continue;
        const Holder& on = holders[static_cast<usize>(s.holder)];
        const JPH::Mat44& i = on.light;
        const f32 light = on.lightness + s.arm.LengthSq() * (i(0, 0) + i(1, 1) + i(2, 2));
        const auto sharing = std::ranges::count(held, s.holder, &Held::holder);
        if (light > 0.f) s.mass = std::min(s.mass, 1.f / (light * static_cast<f32>(sharing)));
    }

    const auto felt = [&](Held& s, JPH::Vec3Arg pull) {
        s.pull += pull;
        if (s.holder < 0) return;
        Holder& on = holders[static_cast<usize>(s.holder)];
        on.speed += on.body->GetMotionProperties()->LockTranslation(pull * on.lightness);
        on.spin += on.light.Multiply3x3(s.arm.Cross(pull));
    };

    c.stepping = true;
    m.SetNumIterations(1);
    f32 strayed = FLT_MAX;
    // Bodies that move fast are looked at several times.
    u32 looks = 1;
    for (const ClothData::Lies& l : c.lies) {
        if (l.body && l.seen != l.body->version()) looks = std::max(looks, l.body->poseCount());
    }
    looks = std::min(std::max(looks, static_cast<u32>(std::ceil(dt * 60.f - 0.01f))), steps);
    u32 look = 0;
    for (u32 step = 0; step < steps; ++step) {
        const f32 along = static_cast<f32>(step + 1) / static_cast<f32>(steps);
        const JPH::Vec3 center = soft.GetCenterOfMassPosition();
        for (usize k = 0; k < held.size(); ++k) {
            const Held& s = held[k];
            JPH::SoftBodyVertex& p = v[c.pins[k].particle];
            JPH::Vec3 to = s.from + (s.to - s.from) * along;
            if (s.holder >= 0) {
                const Holder& on = holders[static_cast<usize>(s.holder)];
                to += on.moved + on.turned.Cross(s.arm) + (on.speed + on.spin.Cross(s.arm)) * h;
            }
            p.mVelocity = (to - center - p.mPosition) / h;
            p.mInvMass = 0.f; // folds go around it
        }
        if (c.selfCollision) {
            if (strayed > 0.45f * margin(c)) {
                findClose(c, v);
                strayed = 0.f;
            }
            foldOn(c, v, h);
            const JPH::Vec3 all = soft.GetLinearVelocity();
            f32 fastest = 0.f;
            for (const JPH::SoftBodyVertex& p : v) fastest = std::max(fastest, (p.mVelocity - all).LengthSq());
            strayed += std::sqrt(fastest) * h;
        }
        belong(c, v, center, along, h, dt);
        if (!c.lies.empty()) {
            if (step * looks >= look * steps) {
                ++look;
                findSkin(c, v, center, static_cast<f32>(step) / static_cast<f32>(steps), static_cast<f32>(look) / static_cast<f32>(looks), dt);
            }
            layOn(c, v, center, (1.f - along) * dt, h);
        }
        for (usize k = 0; k < held.size(); ++k) {
            if (!(held[k].mass > 0.f)) continue;
            JPH::SoftBodyVertex& p = v[c.pins[k].particle];
            held[k].goes = p.mVelocity;
            p.mInvMass = 1.f / held[k].mass;
        }
        resist(c, v, h);
        for (usize k = 0; k < held.size(); ++k) {
            if (held[k].mass > 0.f) v[c.pins[k].particle].mVelocity -= fall;
        }
        m.CustomUpdate(h, soft, system);
        for (usize k = 0; k < held.size(); ++k) {
            Held& s = held[k];
            if (s.mass > 0.f) felt(s, (v[c.pins[k].particle].mVelocity - s.goes) * s.mass);
        }
        for (Holder& on : holders) {
            on.moved += on.speed * h;
            on.turned += on.spin * h;
        }
    }
    c.stepping = false;
    if (!c.contacts.empty()) { // what its threads pulled in since
        const JPH::Vec3 center = soft.GetCenterOfMassPosition();
        for (const ClothData::Contact& on : c.contacts) {
            const f32 off = (center + v[on.particle].mPosition - on.point).Dot(on.normal);
            if (off < 0.5f * c.thickness) v[on.particle].mPosition += on.normal * (0.5f * c.thickness - off);
        }
        c.touching = std::max(c.touching, static_cast<u32>(std::ranges::count_if(c.contacts, [&](const ClothData::Contact& on) {
            return (center + v[on.particle].mPosition - on.point).Dot(on.normal) < 0.5f * c.thickness + 0.002f;
        })));
    }
    if (!c.loose.empty()) { // caught between a body and where it belongs, it belongs
        const JPH::Vec3 center = soft.GetCenterOfMassPosition();
        // And no single thread is drawn out between two parts of the body that go different ways.
        constexpr f32 kLongest = 1.6f;
        bool drawn = true;
        for (int k = 0; k < 8 && drawn; ++k) {
            drawn = false;
            for (usize e = 0; e < c.edges.size(); ++e) {
                JPH::SoftBodyVertex &a = v[c.edges[e][0]], &b = v[c.edges[e][1]];
                const JPH::Vec3 way = b.mPosition - a.mPosition;
                const f32 most = kLongest * c.lengths[e], square = way.LengthSq(), weight = a.mInvMass + b.mInvMass;
                if (square <= most * most || !(weight > 0.f)) continue;
                const JPH::Vec3 back = way * ((1.f - most / std::sqrt(square)) / weight);
                a.mPosition += back * a.mInvMass;
                b.mPosition -= back * b.mInvMass;
                drawn = true;
            }
        }
        for (usize p = 0; p < v.size(); ++p) {
            const JPH::Vec3 to = toJolt(c.to[p]) - center, off = v[p].mPosition - to;
            const f32 loose = std::max(c.loose[p], 0.f), most = loose + 0.005f;
            if (loose < 1e3f && off.LengthSq() > most * most) v[p].mPosition = to + off * (most / off.Length());
        }
    }
    for (ClothData::Lies& l : c.lies) {
        if (l.body) l.seen = l.body->version();
    }
    c.carried = false;
    c.from = c.to;

    for (usize k = 0; k < held.size(); ++k) { // what the wind and its weight did to the held particles themselves
        if (held[k].mass > 0.f) felt(held[k], c.change[c.pins[k].particle] + system.GetGravity() * (m.GetGravityFactor() * c.mass[c.pins[k].particle] * dt));
    }
    // Threads give back less than they took, or what hangs on them would bounce for long: they pull harder while the pull
    // grows, and less while it goes down.
    for (usize k = 0; k < held.size(); ++k) {
        Held& s = held[k];
        if (!(s.mass > 0.f)) continue;
        const glm::vec3 force = fromJolt(s.pull) / dt;
        const f32 most = 0.5f * glm::length(force);
        glm::vec3 more = (force - c.pins[k].last) * (0.01f * std::max(c.fabric.damping, 0.f) / dt);
        c.pins[k].last = force;
        if (const f32 size = glm::length(more); size > most) more *= most / size;
        felt(s, toJolt(more) * dt);
    }
    JPH::BodyInterface& to = system.GetBodyInterface();
    for (const Holder& on : holders) {
        if (on.speed.IsNaN() || on.spin.IsNaN()) continue;
        const JPH::BodyID id = on.body->GetID();
        const JPH::Quat turned = (JPH::Quat::sRotation(on.turned.NormalizedOr(JPH::Vec3::sAxisX()), on.turned.Length()) * on.body->GetRotation()).Normalized();
        const JPH::Vec3 position = on.body->GetCenterOfMassPosition() + on.moved - turned * on.body->GetShape()->GetCenterOfMass();
        to.SetPositionAndRotation(id, position, turned, JPH::EActivation::DontActivate);
        to.AddLinearAndAngularVelocity(id, on.speed, on.spin);
    }

    usize k = 0;
    std::erase_if(c.pins, [&](ClothData::Pin& pin) {
        const Held& s = held[k++];
        if (!(s.mass > 0.f)) return false;
        const JPH::Body* b = pin.id.IsInvalid() ? nullptr : bodies.TryGetBody(pin.id);
        pin.force = glm::mix(pin.force, fromJolt(s.pull) / dt, 0.5f); // a knock of one step does not tear it
        if (b && b->IsDynamic() && !c.still) {
            if (b->IsActive()) {
                pin.settled = pin.force;
            } else {
                const f32 weight = system.GetGravity().Length() / b->GetMotionProperties()->GetInverseMass();
                if (glm::distance(pin.force, pin.settled) > 0.1f * weight / static_cast<f32>(c.pins.size()) + 0.2f * glm::length(pin.settled)) to.ActivateBody(pin.id);
            }
        }
        if (!(glm::length(pin.force) > pin.breakForce)) return false;
        v[pin.particle].mInvMass = 1.f / c.mass[pin.particle];
        return true;
    });

    if (clothRests(c, soft, dt, std::ranges::none_of(holders, [](const Holder& on) { return on.body->IsActive(); }))) c.awake = false;
}

// -- Fabrics --------------------------------------------------------------------------------------

ClothFabric ClothFabric::silk() { return {.weight = 0.05f, .stretch = 5000.f, .shear = 150.f, .bend = 3.f, .damping = 1.f, .friction = 0.2f}; }
ClothFabric ClothFabric::nylon() { return {.weight = 0.07f, .stretch = 8000.f, .shear = 1500.f, .bend = 8.f, .damping = 1.f, .friction = 0.25f}; }
ClothFabric ClothFabric::cotton() { return {}; }
ClothFabric ClothFabric::jersey() { return {.weight = 0.18f, .stretch = 300.f, .shear = 150.f, .bend = 5.f, .damping = 3.f, .friction = 0.5f}; }
ClothFabric ClothFabric::wool() { return {.weight = 0.3f, .stretch = 1500.f, .shear = 300.f, .bend = 40.f, .damping = 4.f, .friction = 0.6f}; }
ClothFabric ClothFabric::denim() { return {.weight = 0.4f, .stretch = 10000.f, .shear = 2000.f, .bend = 120.f, .damping = 4.f, .friction = 0.5f}; }
ClothFabric ClothFabric::leather() { return {.weight = 1.f, .stretch = 20000.f, .shear = 10000.f, .bend = 1500.f, .damping = 5.f, .friction = 0.6f}; }
ClothFabric ClothFabric::canvas() { return {.weight = 0.3f, .stretch = 30000.f, .shear = 5000.f, .bend = 300.f, .damping = 3.f, .friction = 0.5f}; }
ClothFabric ClothFabric::rubber() { return {.weight = 0.5f, .stretch = 100.f, .shear = 60.f, .bend = 30.f, .damping = 2.f, .friction = 0.9f}; }

} // namespace iroha
