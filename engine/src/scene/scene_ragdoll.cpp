// Scene: ragdolls. Measuring a skeleton, going limp, muscles, and back into the animation.

#include "iroha/core/log.hpp"
#include "iroha/physics/physics.hpp"
#include "iroha/scene/animation.hpp"
#include "iroha/scene/ragdoll.hpp"
#include "iroha/scene/scene.hpp"

#include "physics_tags.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace iroha {

namespace {

constexpr glm::vec3 kUp(0.f, 1.f, 0.f);

glm::vec3 unitOr(const glm::vec3& v, const glm::vec3& otherwise) {
    const f32 length = glm::length(v);
    return length > 1e-6f ? v / length : otherwise;
}

/// The shortest turn from one direction to another.
glm::quat turnBetween(const glm::vec3& a, const glm::vec3& b) {
    const f32 c = glm::dot(a, b);
    if (c < -0.9999f) {
        const glm::vec3 side = std::abs(a.x) < 0.8f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 1.f, 0.f);
        return glm::angleAxis(std::numbers::pi_v<f32>, glm::normalize(glm::cross(a, side)));
    }
    return glm::normalize(glm::quat(1.f + c, glm::cross(a, b)));
}

/// The angle by which q turns about an axis, in [-pi, pi].
f32 angleAbout(const glm::quat& q, const glm::vec3& axis) {
    const f32 a = 2.f * std::atan2(glm::dot(glm::vec3(q.x, q.y, q.z), axis), q.w);
    return std::remainder(a, 2.f * std::numbers::pi_v<f32>);
}

f32 smooth(f32 t) { return t * t * (3.f - 2.f * t); }

/// The rotation of a matrix with scales, but no shear.
glm::quat rotationOf(const glm::mat4& m) {
    return glm::normalize(glm::quat_cast(glm::mat3(unitOr(glm::vec3(m[0]), {1.f, 0.f, 0.f}), unitOr(glm::vec3(m[1]), {0.f, 1.f, 0.f}),
                                                   unitOr(glm::vec3(m[2]), {0.f, 0.f, 1.f}))));
}

// -- What a bone is, by its name ------------------------------------------------------------------

enum class Kind : u8 { Other, Merge, Hips, Spine, Neck, Head, Shoulder, UpperArm, LowerArm, Hand, UpperLeg, LowerLeg, Foot };

/// Mixamo, Blender, Unreal, VRM and others: "mixamorig:LeftForeArm", "forearm.L", "lowerarm_l", "J_Bip_L_LowerArm".
Kind kindOf(std::string_view full) {
    if (const usize colon = full.rfind(':'); colon != std::string_view::npos) full.remove_prefix(colon + 1);
    std::string n;
    for (const char c : full) {
        if (std::isalnum(static_cast<unsigned char>(c))) n += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    const auto has = [&](auto... words) { return ((n.find(words) != std::string::npos) || ...); };
    if (has("thumb", "index", "middle", "ring", "pinky", "little", "finger", "toe", "twist", "roll", "jaw", "eye", "brow", "tongue", "cheek", "lip",
            "breast", "armature") ||
        n.starts_with("ball"))
        return Kind::Merge;
    if (has("forearm", "lowerarm", "lowarm", "elbow")) return Kind::LowerArm;
    if (has("hand", "wrist")) return Kind::Hand;
    if (has("clavicle", "collar", "shoulder")) return Kind::Shoulder;
    if (has("arm")) return Kind::UpperArm;
    if (has("upleg", "upperleg", "thigh")) return Kind::UpperLeg;
    if (has("shin", "calf", "lowerleg", "lowleg", "knee")) return Kind::LowerLeg;
    if (has("foot", "ankle")) return Kind::Foot;
    if (has("leg")) return Kind::UpperLeg;
    if (has("hips", "pelvis") || n == "hip") return Kind::Hips;
    if (has("head")) return Kind::Head;
    if (has("neck")) return Kind::Neck;
    if (has("spine", "chest", "torso", "abdomen", "waist")) return Kind::Spine;
    return Kind::Other;
}

struct Joint {
    Entity entity = kNullEntity;
    i32 parent = -1;
    glm::mat4 rest{1.f};           ///< in the model
    glm::quat turn{1.f, 0.f, 0.f, 0.f};
    std::vector<glm::vec3> points; ///< in the model
    Kind kind = Kind::Other;
    bool part = false;
    i32 into = -1;                 ///< the part that takes its points
    glm::vec3 way{0.f, 1.f, 0.f};  ///< along the limb, in the model
    f32 volume = 0.f;
};

/// The tightest of box, capsule and ball around points in the bone's space, seen along `way`.
PhysicsShape fit(std::span<const glm::vec3> points, const glm::vec3& way, const glm::vec3& side) {
    const glm::vec3 y = way;
    glm::vec3 x = side - y * glm::dot(side, y);
    x = glm::length(x) > 0.1f ? glm::normalize(x) : glm::normalize(glm::cross(y, std::abs(y.x) < 0.8f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 0.f, 1.f)));
    const glm::mat3 frame(x, y, glm::cross(x, y));
    Aabb box;
    for (const glm::vec3& p : points) box.expand(glm::transpose(frame) * p);
    const glm::vec3 half = glm::max(0.5f * box.extent(), glm::vec3(1e-4f));
    const f32 wide = std::max(half.x, half.z), thin = std::min(half.x, half.z);
    PhysicsShape s;
    const f32 radius = 0.475f * (wide + thin); // skin is not as wide as its outermost points
    if (wide > 1.4f * thin || half.y < 0.6f * radius) s = PhysicsShape::box(0.95f * half);
    else if (half.y > 1.05f * radius) s = PhysicsShape::capsule(radius, half.y - radius);
    else s = PhysicsShape::ball(radius);
    s.position = frame * box.center();
    s.rotation = glm::normalize(glm::quat_cast(frame));
    return s;
}

f32 volumeOf(const PhysicsShape& s, const glm::vec3& scale) {
    constexpr f32 kPi = std::numbers::pi_v<f32>;
    const f32 r = s.halfExtents.x, all = std::abs(scale.x * scale.y * scale.z);
    switch (s.type) {
        case PhysicsShapeType::Box: return 8.f * s.halfExtents.x * s.halfExtents.y * s.halfExtents.z * all;
        case PhysicsShapeType::Ball: return 4.f / 3.f * kPi * r * r * r * all;
        case PhysicsShapeType::Capsule: return (4.f / 3.f * r + 2.f * s.halfExtents.y) * kPi * r * r * all;
        case PhysicsShapeType::Cylinder: return 2.f * s.halfExtents.y * kPi * r * r * all;
        case PhysicsShapeType::Geometry: break;
    }
    return 0.f;
}

} // namespace

// -- Measuring ------------------------------------------------------------------------------------

RagdollDesc Scene::measureRagdoll(Entity root, RagdollDesc how) const {
    how.parts.clear();
    if (!valid(root)) return how;
    std::unordered_map<Entity, Transform> rests;
    if (const Animator* a = registry_.try_get<Animator>(root)) {
        for (const Animator::Node& n : a->nodes) {
            if (n.entity != kNullEntity) rests.emplace(n.entity, n.rest);
        }
    }
    const auto local = [&](Entity e) {
        const auto it = rests.find(e);
        return (it != rests.end() ? it->second : registry_.get<Transform>(e)).matrix();
    };

    // The bones: joints of the skins below it; without a skin, nodes with meshes, as in robots of rigid pieces.
    std::vector<Entity> all{root};
    for (usize k = 0; k < all.size(); ++k) {
        for (const Entity c : children(all[k])) all.push_back(c);
    }
    std::unordered_map<Entity, std::vector<glm::vec3>> outlines;
    std::unordered_set<Entity> bones;
    bool skinned = false;
    for (const Entity e : all) {
        const Skin* skin = registry_.try_get<Skin>(e);
        if (!skin) continue;
        skinned = true;
        for (usize j = 0; j < skin->joints.size(); ++j) {
            if (!valid(skin->joints[j])) continue;
            bones.insert(skin->joints[j]);
            if (j >= skin->outlines.size()) continue;
            auto& points = outlines[skin->joints[j]];
            points.insert(points.end(), skin->outlines[j].begin(), skin->outlines[j].end());
        }
    }
    const auto meshOf = [&](Entity e) {
        const MeshRenderer* mr = registry_.try_get<MeshRenderer>(e);
        return mr ? gpu_.meshBounds(mr->mesh) : std::nullopt;
    };
    if (!skinned) {
        for (const Entity e : all) {
            if (e != root && meshOf(e)) bones.insert(e);
        }
    }

    // Parents first, with all points in the model's space.
    std::vector<Joint> joints;
    Aabb whole;
    const auto visit = [&](auto&& me, Entity e, const glm::mat4& above, i32 parent) -> void {
        const glm::mat4 m = e == root ? glm::mat4(1.f) : above * local(e);
        if (bones.contains(e)) {
            joints.push_back({.entity = e, .parent = parent, .rest = m, .turn = rotationOf(m), .points = {}, .kind = kindOf(name(e))});
            parent = static_cast<i32>(joints.size()) - 1;
            if (const auto it = outlines.find(e); it != outlines.end()) {
                for (const glm::vec3& p : it->second) joints.back().points.push_back(glm::vec3(m * glm::vec4(p, 1.f)));
            }
        }
        if (const auto b = meshOf(e); b && !b->empty() && parent >= 0 && !registry_.all_of<Skin>(e)) {
            for (int c = 0; c < 8; ++c) {
                const glm::vec3 corner(c & 1 ? b->max.x : b->min.x, c & 2 ? b->max.y : b->min.y, c & 4 ? b->max.z : b->min.z);
                joints[static_cast<usize>(parent)].points.push_back(glm::vec3(m * glm::vec4(corner, 1.f)));
            }
        }
        for (const Entity c : children(e)) me(me, c, m, parent);
    };
    visit(visit, root, glm::mat4(1.f), -1);
    if (joints.empty()) return how;
    for (const Joint& j : joints) {
        whole.expand(glm::vec3(j.rest[3]));
        for (const glm::vec3& p : j.points) whole.expand(p);
    }
    const f32 size = std::max({whole.extent().x, whole.extent().y, whole.extent().z, 1e-3f});
    const glm::vec3 forward = unitOr(how.forward, {0.f, 0.f, 1.f}), right = unitOr(glm::cross(forward, kUp), {1.f, 0.f, 0.f});

    // Names that mean one thing in one rig and another in the next.
    const auto above = [&](i32 k, Kind kind) {
        for (k = joints[static_cast<usize>(k)].parent; k >= 0; k = joints[static_cast<usize>(k)].parent) {
            if (joints[static_cast<usize>(k)].kind == kind) return true;
        }
        return false;
    };
    const auto below = [&](i32 k, Kind kind) {
        for (i32 j = k + 1; j < static_cast<i32>(joints.size()); ++j) {
            if (joints[static_cast<usize>(j)].kind != kind) continue;
            for (i32 up = joints[static_cast<usize>(j)].parent; up >= 0; up = joints[static_cast<usize>(up)].parent) {
                if (up == k) return true;
            }
        }
        return false;
    };
    for (i32 k = 0; k < static_cast<i32>(joints.size()); ++k) {
        Joint& j = joints[static_cast<usize>(k)];
        if (j.kind == Kind::Shoulder) j.kind = below(k, Kind::UpperArm) ? Kind::Merge : Kind::UpperArm;
        else if (j.kind == Kind::UpperArm && above(k, Kind::UpperArm)) j.kind = Kind::LowerArm;
        else if (j.kind == Kind::UpperLeg && above(k, Kind::UpperLeg)) j.kind = Kind::LowerLeg;
        else if (j.kind == Kind::Neck) j.kind = below(k, Kind::Head) ? Kind::Merge : Kind::Head;
        else if (j.kind == Kind::Head && above(k, Kind::Head)) j.kind = Kind::Merge;
        else if (j.kind == Kind::Hips && above(k, Kind::Hips)) j.kind = Kind::Merge;
    }
    // The first: the hips, or the topmost bone.
    i32 first = 0;
    for (i32 k = 0; k < static_cast<i32>(joints.size()); ++k) {
        if (joints[static_cast<usize>(k)].kind == Kind::Hips) {
            first = k;
            break;
        }
    }
    const auto isBelow = [&](i32 k, i32 top) {
        for (; k >= 0; k = joints[static_cast<usize>(k)].parent) {
            if (k == top) return true;
        }
        return false;
    };

    // Which are large enough for a body of their own. The others' points go to the part above.
    for (i32 k = static_cast<i32>(joints.size()) - 1; k >= 0; --k) {
        Joint& j = joints[static_cast<usize>(k)];
        Aabb box;
        for (const glm::vec3& p : j.points) box.expand(p);
        const f32 extent = box.empty() ? 0.f : glm::length(box.extent());
        bool carries = false; // a part hangs on it
        for (const Joint& c : joints) carries = carries || (c.parent == k && (c.part || c.into == -2));
        if (!isBelow(k, first)) continue;
        const bool named = j.kind != Kind::Other && j.kind != Kind::Merge;
        j.part = k == first || (j.kind != Kind::Merge && (named ? extent > (j.kind == Kind::Spine ? 0.06f : 0.02f) * size : extent > 0.12f * size));
        // A bone without skin between two parts: they hang together directly.
        if (!j.part && carries) j.into = -2;
        if (!j.part && j.parent >= 0 && isBelow(j.parent, first)) {
            Joint& up = joints[static_cast<usize>(j.parent)];
            up.points.insert(up.points.end(), j.points.begin(), j.points.end());
            j.points.clear();
        }
    }
    const auto partAbove = [&](i32 k) {
        for (k = joints[static_cast<usize>(k)].parent; k >= 0; k = joints[static_cast<usize>(k)].parent) {
            if (joints[static_cast<usize>(k)].part) return k;
        }
        return -1;
    };

    const glm::vec3 worldScale = glm::abs([&] {
        const glm::mat4 m = worldMatrix(root);
        return glm::vec3(glm::length(glm::vec3(m[0])), glm::length(glm::vec3(m[1])), glm::length(glm::vec3(m[2])));
    }());
    const glm::vec3 middle(joints[static_cast<usize>(first)].rest[3]);
    f32 volume = 0.f;
    std::vector<i32> order;
    for (i32 k = first; k < static_cast<i32>(joints.size()); ++k) {
        Joint& j = joints[static_cast<usize>(k)];
        if (!j.part) continue;
        const glm::vec3 origin(j.rest[3]);

        // Along the limb: to the next part, or where its points lie.
        glm::vec3 center(0.f);
        for (const glm::vec3& p : j.points) center += p / static_cast<f32>(j.points.size());
        i32 next = -1;
        f32 farthest = 0.f;
        for (i32 c = k + 1; c < static_cast<i32>(joints.size()); ++c) {
            if (!joints[static_cast<usize>(c)].part || partAbove(c) != k) continue;
            if (const f32 d = glm::distance(glm::vec3(joints[static_cast<usize>(c)].rest[3]), origin); d > farthest) {
                farthest = d;
                next = c;
            }
        }
        const i32 up = k == first ? -1 : partAbove(k);
        if (k == first || j.kind == Kind::Spine || j.kind == Kind::Head) j.way = kUp;
        else if (j.kind == Kind::Foot) j.way = forward;
        else if (next >= 0) j.way = unitOr(glm::vec3(joints[static_cast<usize>(next)].rest[3]) - origin, -kUp);
        else if (!j.points.empty()) j.way = unitOr(center - origin, -kUp);
        if (j.points.empty()) { // no skin: a rod to the next one
            const f32 length = std::max(farthest, 0.05f * size), r = 0.15f * length;
            for (const f32 along : {0.f, length}) {
                for (int c = 0; c < 4; ++c) j.points.push_back(origin + j.way * along + r * (c & 1 ? 1.f : -1.f) * (c & 2 ? right : glm::cross(right, j.way)));
            }
        }

        RagdollPart part;
        part.bone = name(j.entity);
        if (up >= 0) part.parent = name(joints[static_cast<usize>(up)].entity);
        const glm::mat4 toBone = glm::inverse(j.rest);
        const glm::quat turnBack = glm::inverse(j.turn);
        std::vector<glm::vec3> mine;
        for (const glm::vec3& p : j.points) mine.push_back(glm::vec3(toBone * glm::vec4(p, 1.f)));
        const glm::vec3 way = turnBack * j.way;
        part.shapes = {fit(mine, way, turnBack * right)};
        const glm::vec3 scale = worldScale * glm::vec3(glm::length(glm::vec3(j.rest[0])), glm::length(glm::vec3(j.rest[1])), glm::length(glm::vec3(j.rest[2])));
        j.volume = volumeOf(part.shapes[0], scale);
        volume += j.volume;

        if (up >= 0) {
            const Joint& p = joints[static_cast<usize>(up)];
            const glm::vec3 outward = glm::dot(origin - middle, right) < 0.f ? -right : right;
            glm::quat turn(1.f, 0.f, 0.f, 0.f); // from rest to the middle of what the joint allows
            part.axis = way;
            const auto ball = [&](f32 swing, f32 twist) {
                part.swing = swing;
                part.min = -twist;
                part.max = twist;
            };
            const auto hinge = [&](const glm::vec3& toward) {
                part.joint = RagdollJoint::Hinge;
                const glm::vec3 across = glm::cross(j.way, toward);
                const glm::vec3 axis = unitOr(glm::length(across) > 0.2f ? across : glm::cross(p.way, toward), right);
                part.axis = turnBack * axis;
                // Bent a little at rest: it still goes straight.
                const f32 bent = std::clamp(std::atan2(glm::dot(glm::cross(p.way, j.way), axis), glm::dot(p.way, j.way)), 0.f, 2.f);
                part.min = -bent - 0.05f;
                part.max = 2.5f - bent;
            };
            switch (j.kind) {
                case Kind::Spine: ball(0.35f, 0.35f); break;
                case Kind::Head: ball(0.6f, 1.f); break;
                case Kind::UpperArm:
                    turn = turnBetween(j.way, glm::normalize(0.9f * outward - 0.1f * kUp + 0.45f * forward));
                    ball(1.7f, 2.2f); // seen from the middle, an arm straight up is turned
                    break;
                case Kind::LowerArm: hinge(forward); break;
                case Kind::Hand: ball(0.9f, 0.4f); break;
                case Kind::UpperLeg:
                    turn = turnBetween(j.way, glm::normalize(-kUp + 0.6f * forward + 0.15f * outward));
                    ball(1.f, 0.4f);
                    break;
                case Kind::LowerLeg: hinge(-forward); break;
                case Kind::Foot: ball(0.5f, 0.25f); break;
                default: ball(0.7f, 0.4f); break;
            }
            part.middle = glm::normalize(glm::inverse(p.turn) * turn * j.turn);
        }
        how.parts.push_back(std::move(part));
        order.push_back(k);
    }
    // Not too light beside the others: the joints stay firm.
    const f32 perVolume = how.mass > 0.f ? how.mass / std::max(volume, 1e-6f) : how.density;
    for (usize k = 0; k < order.size(); ++k) {
        how.parts[k].mass = std::max(std::max(joints[static_cast<usize>(order[k])].volume, 0.01f * volume) * perVolume, 1e-3f);
    }
    return how;
}

bool Scene::setRagdoll(Entity entity, RagdollDesc desc) {
    if (!valid(entity)) return false;
    removeRagdoll(entity);
    if (desc.parts.empty()) desc = measureRagdoll(entity, std::move(desc));
    if (desc.parts.empty()) {
        log::error("Scene: no ragdoll for '{}': it has no bones", name(entity));
        return false;
    }

    // The entities of the parts, and the joints between and below them.
    std::vector<Entity> all{entity};
    std::unordered_set<Entity> joints;
    std::unordered_map<std::string_view, Entity> named;
    for (usize k = 0; k < all.size(); ++k) {
        for (const Entity c : children(all[k])) {
            all.push_back(c);
            named.emplace(name(c), c);
        }
        if (const Skin* skin = registry_.try_get<Skin>(all[k])) joints.insert(skin->joints.begin(), skin->joints.end());
    }
    std::unordered_map<Entity, i32> parts;
    for (usize k = 0; k < desc.parts.size(); ++k) {
        const RagdollPart& p = desc.parts[k];
        const auto it = named.find(p.bone);
        const bool linked = k == 0 ? p.parent.empty() : std::any_of(desc.parts.begin(), desc.parts.begin() + static_cast<std::ptrdiff_t>(k), [&](const RagdollPart& q) { return q.bone == p.parent; });
        if (it == named.end() || !linked || p.shapes.empty() || parts.contains(it->second)) {
            log::error("Scene: no ragdoll for '{}': {} '{}'", name(entity),
                       it == named.end() ? "it has no bone" : !linked ? "the parent must be a part before" : p.shapes.empty() ? "no shape for" : "two parts for", p.bone);
            return false;
        }
        parts.emplace(it->second, static_cast<i32>(k));
        for (Entity up = parent(it->second); k > 0 && up != entity && up != kNullEntity && !parts.contains(up); up = parent(up)) joints.insert(up);
    }

    Ragdoll r;
    const auto visit = [&](auto&& me, Entity e, i32 above) -> void {
        const auto part = parts.find(e);
        if (part != parts.end() || joints.contains(e)) {
            Ragdoll::Bone b{.entity = e, .part = part != parts.end() ? part->second : -1, .above = above};
            b.animated = b.drawn = registry_.get<Transform>(e);
            r.bones.push_back(b);
            if (b.part >= 0) above = static_cast<i32>(r.bones.size()) - 1;
        }
        for (const Entity c : children(e)) me(me, c, above);
    };
    for (const auto& [e, k] : parts) {
        if (k == 0) visit(visit, e, -1);
    }
    usize found = 0;
    for (const Ragdoll::Bone& b : r.bones) {
        if (b.part < 0) continue;
        ++found;
        if (b.above >= 0 && name(r.bones[static_cast<usize>(b.above)].entity) != desc.parts[static_cast<usize>(b.part)].parent) found = 0;
    }
    if (found != parts.size()) {
        log::error("Scene: no ragdoll for '{}': its parts must hang on each other as its bones do", name(entity));
        return false;
    }

    // The hips at rest.
    const Animator* a = registry_.try_get<Animator>(entity);
    glm::mat4 m(1.f);
    for (Entity e = r.bones[0].entity; e != entity; e = parent(e)) {
        Transform t = registry_.get<Transform>(e);
        for (usize k = 0; a && k < a->nodes.size(); ++k) {
            if (a->nodes[k].entity == e) t = a->nodes[k].rest;
        }
        m = t.matrix() * m;
    }
    const glm::quat turn = glm::inverse(rotationOf(m));
    r.up = turn * kUp;
    r.forward = turn * unitOr(desc.forward, {0.f, 0.f, 1.f});
    r.height = m[3].y;
    r.desc = std::move(desc);
    registry_.emplace<Ragdoll>(entity, std::move(r));
    return true;
}

void Scene::removeRagdoll(Entity entity) {
    if (!valid(entity) || !registry_.all_of<Ragdoll>(entity)) return;
    recover(entity, 0.f);
    registry_.remove<Ragdoll>(entity);
}

void Scene::onRagdollDestroyed(entt::registry& r, Entity e) { dropRagdollBodies(r.get<Ragdoll>(e)); }

// -- Bodies ---------------------------------------------------------------------------------------

void Scene::dropRagdollBodies(Ragdoll& r) {
    for (Ragdoll::Bone& b : r.bones) {
        if (physics_) physics_->destroyBody(b.body); // with its joints
        b.body = {};
        b.joint = {};
        b.target = {0.f, 0.f, 0.f, 0.f};
    }
    r.stranger = {};
    r.driven = 0.f;
}

/// All of them, going where the bones go.
bool Scene::makeRagdollBodies(Entity e, Ragdoll& r) {
    if (r.failed) return false;
    if (!physics_->valid(r.bones[0].body)) {
        for (Ragdoll::Bone& b : r.bones) {
            if (b.part < 0) continue;
            const RagdollPart& p = r.desc.parts[static_cast<usize>(b.part)];
            glm::vec3 scale;
            const BodyPose pose = bodyPose(b.entity, scale);
            const auto made = physics_->createBody({.type = BodyType::Kinematic,
                                                    .shapes = p.shapes,
                                                    .position = pose.position,
                                                    .rotation = pose.rotation,
                                                    .scale = glm::abs(scale),
                                                    .mass = p.mass,
                                                    .density = r.desc.density,
                                                    .friction = r.desc.friction,
                                                    .bounce = r.desc.bounce,
                                                    .angularDamping = 0.3f,
                                                    .layer = r.desc.layer,
                                                    .continuous = true,
                                                    .surface = r.desc.surface,
                                                    .userData = toUserData(e)});
            if (!made) {
                log::error("Scene: no ragdoll for '{}': {}", name(e), made.error().message);
                dropRagdollBodies(r);
                r.failed = true;
                return false;
            }
            b.body = *made;
        }
    }
    // They pass through the entity's own body.
    BodyHandle own;
    if (const RigidBody* rb = registry_.try_get<RigidBody>(e)) own = rb->body;
    else if (const CharacterController* c = registry_.try_get<CharacterController>(e); c && physics_->valid(c->character)) own = physics_->state(c->character).body;
    if (own != r.stranger) {
        r.stranger = own;
        for (const Ragdoll::Bone& b : r.bones) physics_->setCollide(own, b.body, false);
    }
    return true;
}

/// Between a limp bone and the part above it, both standing as they are.
void Scene::makeRagdollJoint(Ragdoll& r, Ragdoll::Bone& b) {
    if (b.above < 0 || physics_->valid(b.joint)) return;
    const RagdollPart& p = r.desc.parts[static_cast<usize>(b.part)];
    const BodyHandle above = r.bones[static_cast<usize>(b.above)].body;
    const BodyPose at = physics_->pose(b.body), up = physics_->pose(above);
    const glm::vec3 axis = unitOr(p.axis, kUp);
    JointDesc d{.a = b.body, .b = above, .anchor = at.position};
    // Limits count from where the bodies stand when the joint is made: in the middle. What the animation bends
    // further than allowed stays allowed, or it would burst out of it.
    const glm::quat now = glm::normalize(glm::inverse(p.middle) * glm::inverse(up.rotation) * at.rotation);
    const f32 about = angleAbout(now, axis);
    switch (p.joint) {
        case RagdollJoint::Fixed: d.type = JointType::Fixed; break;
        case RagdollJoint::Hinge: d.type = JointType::Hinge; break;
        case RagdollJoint::Ball: {
            d.type = JointType::Cone;
            const f32 swung = std::acos(std::clamp(glm::dot(now * axis, axis), -1.f, 1.f));
            d.coneAngle = std::min(std::max(p.swing, swung + 0.02f), 3.1f);
            break;
        }
    }
    d.min = std::min({p.min, about - 0.02f, 0.f});
    d.max = std::max({p.max, about + 0.02f, 0.f});
    d.friction = 0.06f * std::max(r.desc.stiffness, 0.f) * b.load;
    if (p.joint != RagdollJoint::Fixed) physics_->setPose(b.body, {at.position, glm::normalize(up.rotation * p.middle)});
    d.iterations = 20;
    d.axis = physics_->pose(b.body).rotation * axis;
    const auto made = physics_->createJoint(d);
    physics_->setPose(b.body, at);
    if (made) b.joint = *made;
    else log::error("Scene: a joint of a ragdoll at '{}': {}", p.bone, made.error().message);
}

bool Scene::wholeLimp(Entity e) const {
    const Ragdoll* r = registry_.try_get<Ragdoll>(e);
    return r && r->bones[0].limp;
}

// -- Limp and back --------------------------------------------------------------------------------

/// What the Animator or the application wrote over what the ragdoll drew is the animation.
void Scene::readRagdoll(Ragdoll& r) {
    for (Ragdoll::Bone& b : r.bones) {
        if (!valid(b.entity)) continue;
        const Transform& t = registry_.get<Transform>(b.entity);
        if (!b.limp && !b.blending) {
            b.animated = b.drawn = t;
            continue;
        }
        if (t.position != b.drawn.position) b.animated.position = t.position;
        if (t.rotation != b.drawn.rotation) b.animated.rotation = t.rotation;
        if (t.scale != b.drawn.scale) b.animated.scale = t.scale;
    }
}

bool Scene::goLimp(Entity entity, const RagdollFall& how) {
    Ragdoll* r = valid(entity) ? registry_.try_get<Ragdoll>(entity) : nullptr;
    if (!r || !physics_) return false;
    for (const Ragdoll::Bone& b : r->bones) {
        if (!valid(b.entity)) return false; // the model is being taken apart
    }
    const i32 part = ragdollPart(*r, how.bone);
    if (part < 0) {
        log::warn("Scene: '{}' has no bone '{}'", name(entity), how.bone);
        return false;
    }
    const usize top = static_cast<usize>(part);
    readRagdoll(*r);
    updateTransforms();
    if (!makeRagdollBodies(entity, *r)) return false;

    std::vector<usize> fresh;
    for (usize k = top; k < r->bones.size(); ++k) {
        Ragdoll::Bone& b = r->bones[k];
        bool in = k == top;
        for (Entity up = parent(b.entity); !in && up != entity && up != kNullEntity; up = parent(up)) in = up == r->bones[top].entity;
        if (!in || b.limp) continue;
        b.limp = true;
        b.blending = false;
        b.drawn = registry_.get<Transform>(b.entity);
        if (b.part >= 0) fresh.push_back(k);
    }
    r->muscles = how.muscles;
    r->still = 0.f;
    if (valid(how.off)) {
        const BodyHandle off = body(how.off);
        for (const Ragdoll::Bone& b : r->bones) physics_->setCollide(b.body, off, false);
    }
    if (fresh.empty()) return true;

    // How hard each joint has it: the weight of all below it, held out straight.
    for (Ragdoll::Bone& b : r->bones) b.load = 0.f;
    for (const Ragdoll::Bone& b : r->bones) {
        if (b.part < 0) continue;
        const glm::vec3 center = physics_->centerOfMass(b.body);
        const RagdollPart& p = r->desc.parts[static_cast<usize>(b.part)];
        const f32 weight = 9.81f * (p.mass > 0.f ? p.mass : physics_->volume(b.body) * r->desc.density);
        for (i32 k = static_cast<i32>(&b - r->bones.data()); r->bones[static_cast<usize>(k)].above >= 0; k = r->bones[static_cast<usize>(k)].above) {
            Ragdoll::Bone& j = r->bones[static_cast<usize>(k)];
            j.load += weight * glm::distance(center, physics_->pose(j.body).position);
        }
    }

    // As fast as the bones moved in the last two frames.
    const f32 between = static_cast<f32>(r->lastTime - r->earlierTime);
    const bool tracked = r->earlierTime >= 0.0 && between > 1e-3f && between < 0.5f && drawnTime() - r->lastTime < 0.5;
    for (const usize k : fresh) {
        Ragdoll::Bone& b = r->bones[k];
        physics_->setType(b.body, BodyType::Dynamic);
    }
    for (const usize k : fresh) makeRagdollJoint(*r, r->bones[k]);
    for (const usize k : fresh) {
        const Ragdoll::Bone& b = r->bones[k];
        glm::vec3 velocity(0.f), spin(0.f);
        if (tracked) {
            velocity = (b.last.position - b.earlier.position) / between;
            glm::quat turned = b.last.rotation * glm::inverse(b.earlier.rotation);
            if (turned.w < 0.f) turned = -turned;
            spin = glm::axis(turned) * (glm::angle(turned) / between);
            if (glm::length(velocity) > 60.f || glm::any(glm::isnan(spin))) velocity = spin = glm::vec3(0.f); // it was put elsewhere
            if (const f32 w = glm::length(spin); w > 15.f) spin *= 15.f / w;
        }
        const BodyPose pose = physics_->pose(b.body);
        physics_->setVelocity(b.body, velocity + glm::cross(spin, physics_->centerOfMass(b.body) - pose.position) + how.velocity);
        physics_->setAngularVelocity(b.body, spin);
    }
    // Parts that overlap from the start, like thighs, do not push each other apart.
    for (const usize k : fresh) {
        for (const BodyHandle h : physics_->overlap(r->bones[k].body)) {
            for (const Ragdoll::Bone& o : r->bones) {
                if (o.part >= 0 && o.body == h) physics_->setCollide(r->bones[k].body, h, false);
            }
        }
    }
    if (top == 0) {
        r->blendTime = 0.f;
        if (CharacterController* c = registry_.try_get<CharacterController>(entity)) {
            physics_->destroyCharacter(c->character); // until it has recovered
            c->character = {};
            r->stranger = {};
        }
    }
    return true;
}

bool Scene::recover(Entity entity, f32 seconds) {
    Ragdoll* r = valid(entity) ? registry_.try_get<Ragdoll>(entity) : nullptr;
    if (!r || std::ranges::none_of(r->bones, &Ragdoll::Bone::limp)) return false;
    readRagdoll(*r);
    Ragdoll::Bone& hips = r->bones[0];
    if (hips.limp && valid(hips.entity)) {
        // Stand up where it lies, facing the way that takes the least turning.
        const RagdollState s = ragdollState(entity);
        glm::vec3 scale;
        BodyPose lying = bodyPose(hips.entity, scale);
        lying.position = glm::vec3(worldMatrix(hips.entity)[3]);
        const glm::vec3 ahead = unitOr(r->desc.forward * glm::vec3(1.f, 0.f, 1.f), {0.f, 0.f, 1.f});
        const f32 turn = std::atan2(s.facing.x, s.facing.z) - std::atan2(ahead.x, ahead.z);
        placeInWorld(entity, {glm::vec3(worldMatrix(entity)[3]), glm::angleAxis(turn, kUp)}, true);
        placeInWorld(hips.entity, lying, true);
        hips.drawn = registry_.get<Transform>(hips.entity);
    }
    for (Ragdoll::Bone& b : r->bones) {
        if (!b.limp && !b.blending) continue;
        b.limp = false;
        b.blending = seconds > 0.f;
        if (!valid(b.entity)) continue;
        b.from = registry_.get<Transform>(b.entity);
        if (!b.blending) {
            registry_.patch<Transform>(b.entity, [&](Transform& t) { t = b.animated; });
            b.drawn = b.animated;
        }
    }
    dropRagdollBodies(*r); // with desc.solid the next step makes them again
    r->muscles = r->still = 0.f;
    r->blendTime = std::max(seconds, 0.f);
    r->blendStart = drawnTime();
    r->earlierTime = r->lastTime = -1.0;
    return true;
}

// -- Each step ------------------------------------------------------------------------------------

/// Muscles: turn the joints toward the animation.
void Scene::driveRagdoll(Ragdoll& r) {
    const f32 muscles = std::max(r.muscles, 0.f);
    const bool changed = muscles != r.driven;
    if (muscles <= 0.f && !changed) return;
    for (Ragdoll::Bone& b : r.bones) {
        if (!b.limp || b.part < 0 || !physics_->valid(b.joint)) continue;
        const RagdollPart& p = r.desc.parts[static_cast<usize>(b.part)];
        if (muscles <= 0.f) {
            physics_->motorOff(b.joint);
            b.target = {0.f, 0.f, 0.f, 0.f};
            continue;
        }
        // As the animation has it, seen from the part above. What lies between holds still.
        glm::quat wanted = b.animated.rotation;
        const Entity above = r.bones[static_cast<usize>(b.above)].entity;
        for (Entity up = parent(b.entity); up != above && up != kNullEntity; up = parent(up)) wanted = registry_.get<Transform>(up).rotation * wanted;
        wanted = glm::normalize(wanted);
        if (!changed && std::abs(glm::dot(wanted, b.target)) > 0.999999f) continue;
        b.target = wanted;
        const f32 strength = 4.f * muscles * b.load;
        if (p.joint != RagdollJoint::Fixed) physics_->setMotorTarget(b.joint, wanted, strength, 0.2f, 0.03f);
    }
    r.driven = muscles;
}

/// Before a step.
void Scene::syncRagdolls() {
    for (auto [e, r] : registry_.view<Ragdoll>().each()) {
        const bool limp = std::ranges::any_of(r.bones, &Ragdoll::Bone::limp);
        const bool there = physics_->valid(r.bones[0].body);
        if (!limp && !r.desc.solid) {
            if (there) dropRagdollBodies(r);
            continue;
        }
        if (std::ranges::any_of(r.bones, [&](const Ragdoll::Bone& b) { return !valid(b.entity); })) continue;
        if (!makeRagdollBodies(e, r)) continue;
        if (limp) readRagdoll(r);
        for (const Ragdoll::Bone& b : r.bones) {
            if (b.part < 0 || b.limp || !there) continue;
            glm::vec3 scale;
            const BodyPose pose = bodyPose(b.entity, scale);
            physics_->moveTo(b.body, pose);
        }
        if (limp) driveRagdoll(r);
    }
}

/// After it: does it still move?
void Scene::settleRagdolls(f32 dt) {
    for (auto [e, r] : registry_.view<Ragdoll>().each()) {
        bool limp = false, moves = false;
        for (const Ragdoll::Bone& b : r.bones) {
            if (!b.limp || b.part < 0) continue;
            limp = true;
            moves = moves || (physics_->active(b.body) && (glm::length(physics_->velocity(b.body)) > 0.15f || glm::length(physics_->angularVelocity(b.body)) > 0.8f));
        }
        r.still = limp && !moves ? r.still + dt : 0.f;
    }
}

// -- Each frame -----------------------------------------------------------------------------------

/// The bones where the bodies are, and the entity below the hips.
void Scene::poseRagdoll(Entity e, Ragdoll& r) {
    if (std::ranges::any_of(r.bones, [&](const Ragdoll::Bone& b) { return !valid(b.entity); })) return;
    const auto draw = [&](Ragdoll::Bone& b, const Transform& t) {
        const Transform& now = registry_.get<Transform>(b.entity);
        if (now.position != t.position || now.rotation != t.rotation || now.scale != t.scale) registry_.patch<Transform>(b.entity, [&](Transform& x) { x = t; });
        b.drawn = t;
    };
    Ragdoll::Bone& hips = r.bones[0];
    if (hips.limp && physics_->valid(hips.body)) {
        const BodyPose pose = physics_->pose(hips.body, physicsAlpha_);
        const glm::vec3 before(worldMatrix(e)[3]);
        glm::vec3 scale;
        (void)bodyPose(e, scale);
        const f32 height = r.height * std::abs(scale.y);
        const auto ground = physics_->raycast(pose.position + glm::vec3(0.f, 0.05f, 0.f), -kUp, 1.5f * height + 0.5f, {.ignoreAlso = ragdollBodies(e)});
        const glm::vec3 under(pose.position.x, ground ? ground->position.y : pose.position.y - height, pose.position.z);
        if (glm::distance(under, before) > 1e-4f) placeInWorld(e, {under, {1.f, 0.f, 0.f, 0.f}}, false);
    }
    f32 t = 1.f;
    if (r.blendTime > 0.f) t = std::clamp(static_cast<f32>((drawnTime() - r.blendStart) / r.blendTime), 0.f, 1.f);
    for (usize k = 0; k < r.bones.size(); ++k) {
        Ragdoll::Bone& b = r.bones[k];
        if (b.limp) {
            Transform now = b.drawn;
            if (b.part >= 0 && physics_->valid(b.body)) {
                const BodyPose pose = physics_->pose(b.body, physicsAlpha_);
                const Entity up = parent(b.entity);
                glm::vec3 scale;
                const glm::quat above = up != kNullEntity ? bodyPose(up, scale).rotation : glm::quat(1.f, 0.f, 0.f, 0.f);
                const glm::quat turn = glm::normalize(glm::inverse(above) * pose.rotation);
                if (std::abs(glm::dot(turn, now.rotation)) < 0.99999999f) now.rotation = turn;
                // Only the hips take their place from the body, so that limbs do not stretch.
                if (k == 0) {
                    const glm::vec3 place = up != kNullEntity ? glm::vec3(glm::inverse(worldMatrix(up)) * glm::vec4(pose.position, 1.f)) : pose.position;
                    if (glm::distance(place, now.position) > 1e-6f) now.position = place;
                }
            }
            draw(b, now);
        } else if (b.blending) {
            const f32 s = smooth(t);
            draw(b, {.position = glm::mix(b.from.position, b.animated.position, s),
                     .rotation = glm::normalize(glm::slerp(b.from.rotation, b.animated.rotation, s)),
                     .scale = glm::mix(b.from.scale, b.animated.scale, s)});
            if (t >= 1.f) {
                draw(b, b.animated);
                b.blending = false;
            }
        }
    }
    if (t >= 1.f) r.blendTime = 0.f;
}

void Scene::poseRagdolls() {
    if (!physics_) return;
    for (auto [e, r] : registry_.view<Ragdoll>().each()) {
        if (std::ranges::none_of(r.bones, [](const Ragdoll::Bone& b) { return b.limp || b.blending; })) continue;
        readRagdoll(r);
        poseRagdoll(e, r);
    }
}

/// Where the bones were drawn, for the speed they have when they go limp.
void Scene::trackRagdolls() {
    if (!physics_) return;
    const f64 now = drawnTime();
    for (auto [e, r] : registry_.view<Ragdoll>().each()) {
        if (std::ranges::any_of(r.bones, [&](const Ragdoll::Bone& b) { return b.limp || !valid(b.entity); })) continue;
        const bool on = now - r.lastTime > 1e-4;
        if (on) r.earlierTime = r.lastTime;
        r.lastTime = now;
        for (Ragdoll::Bone& b : r.bones) {
            if (b.part < 0) continue;
            if (on) b.earlier = b.last;
            glm::vec3 scale;
            b.last = bodyPose(b.entity, scale);
        }
    }
}

// -- Asking ---------------------------------------------------------------------------------------

RagdollState Scene::ragdollState(Entity entity) const {
    RagdollState s;
    const Ragdoll* r = valid(entity) ? registry_.try_get<Ragdoll>(entity) : nullptr;
    if (!r || !valid(r->bones[0].entity)) return s;
    s.limp = std::ranges::any_of(r->bones, &Ragdoll::Bone::limp);
    s.whole = r->bones[0].limp;
    s.recovering = r->blendTime > 0.f;
    s.still = r->still;
    glm::vec3 scale;
    BodyPose hips = bodyPose(r->bones[0].entity, scale);
    hips.position = worldPosition(r->bones[0].entity);
    if (s.whole && physics_ && physics_->valid(r->bones[0].body)) hips = physics_->pose(r->bones[0].body);
    s.position = hips.position;
    const glm::vec3 up = hips.rotation * r->up, ahead = hips.rotation * r->forward, level(1.f, 0.f, 1.f);
    s.upright = up.y > 0.6f;
    s.faceUp = !s.upright && ahead.y > 0.f;
    s.facing = unitOr((s.upright ? ahead : s.faceUp ? -up : up) * level, unitOr(ahead * level, {0.f, 0.f, 1.f}));
    return s;
}

/// The index of the bone with this name, or of the part that it belongs to: a hand to its forearm. -1 = none.
i32 Scene::ragdollPart(const Ragdoll& r, std::string_view bone) const {
    if (bone.empty()) return 0;
    std::vector<std::pair<Entity, i32>> all{{r.bones[0].entity, 0}};
    for (usize k = 0; k < all.size(); ++k) {
        auto [e, part] = all[k];
        if (!valid(e)) continue;
        for (usize b = 0; b < r.bones.size(); ++b) {
            if (r.bones[b].entity == e && r.bones[b].part >= 0) part = static_cast<i32>(b);
        }
        if (name(e) == bone) return part;
        for (const Entity c : children(e)) all.emplace_back(c, part);
    }
    return -1;
}

BodyHandle Scene::ragdollBody(Entity entity, std::string_view bone) const {
    const Ragdoll* r = valid(entity) ? registry_.try_get<Ragdoll>(entity) : nullptr;
    const i32 k = r ? ragdollPart(*r, bone) : -1;
    return k >= 0 ? r->bones[static_cast<usize>(k)].body : BodyHandle{};
}

std::vector<BodyHandle> Scene::ragdollBodies(Entity entity) const {
    std::vector<BodyHandle> out;
    const Ragdoll* r = valid(entity) ? registry_.try_get<Ragdoll>(entity) : nullptr;
    for (usize k = 0; r && k < r->bones.size(); ++k) {
        if (r->bones[k].body.valid()) out.push_back(r->bones[k].body);
    }
    return out;
}

Entity Scene::boneOf(BodyHandle handle) const {
    if (!physics_ || !physics_->valid(handle)) return kNullEntity;
    const u64 data = physics_->userData(handle);
    const Entity e = static_cast<Entity>(static_cast<u32>(data));
    const Ragdoll* r = (data & kEntityBit) != 0 && valid(e) ? registry_.try_get<Ragdoll>(e) : nullptr;
    for (usize k = 0; r && k < r->bones.size(); ++k) {
        if (r->bones[k].body == handle) return r->bones[k].entity;
    }
    return kNullEntity;
}

} // namespace iroha
