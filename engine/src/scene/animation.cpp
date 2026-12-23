#include "iroha/scene/animation.hpp"

#include "iroha/core/log.hpp"
#include "iroha/scene/scene.hpp"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>

namespace iroha {

namespace {

constexpr u8 bitOf(AnimationPath path) { return static_cast<u8>(1u << static_cast<u32>(path)); }

/// The weighted sum of what a layer's states say about one node.
struct Blend {
    glm::vec3 position{0.f}, scale{0.f};
    glm::quat rotation{0.f, 0.f, 0.f, 0.f};
    std::vector<f32> weights;
    f32 share[4] = {}; ///< sum of the states' weights per AnimationPath
    u8 animated = 0;

    void addRotation(glm::quat q, f32 w) {
        // q and -q are the same rotation: sum on one side.
        if (glm::dot(rotation, q) < 0.f) q = -q;
        rotation = rotation + q * w;
    }
};

/// A node's pose while the layers go over it.
struct Pose {
    Transform transform;
    std::vector<f32> weights;

    void cover(Blend& b) {
        auto share = [&](AnimationPath p) { return b.share[static_cast<u32>(p)]; };
        if (const f32 w = share(AnimationPath::Translation); w > 0.f)
            transform.position = glm::mix(transform.position, b.position / w, std::min(w, 1.f));
        if (const f32 w = share(AnimationPath::Scale); w > 0.f)
            transform.scale = glm::mix(transform.scale, b.scale / w, std::min(w, 1.f));
        if (const f32 w = share(AnimationPath::Rotation); w > 0.f && glm::length(b.rotation) > 1e-6f) {
            transform.rotation = glm::normalize(glm::slerp(transform.rotation, glm::normalize(b.rotation), std::min(w, 1.f)));
        }
        if (const f32 w = share(AnimationPath::Weights); w > 0.f) {
            for (usize i = 0; i < std::min(weights.size(), b.weights.size()); ++i) {
                weights[i] = glm::mix(weights[i], b.weights[i] / w, std::min(w, 1.f));
            }
        }
    }
};

/// The state's time after `dt`, wrapped or clamped to the clip.
void advance(AnimationState& s, f32 dt) {
    const f32 length = s.clip ? s.clip->duration : 0.f;
    if (!s.paused) s.time += dt * s.speed;
    if (length <= 0.f || !std::isfinite(s.time)) {
        s.time = 0.f;
    } else if (s.loop) {
        // Kept within [0, length]: the last key itself shows when a clip is set there.
        if (s.time < 0.f || s.time > length) {
            s.time = std::fmod(s.time, length);
            if (s.time < 0.f) s.time += length;
        }
    } else {
        s.time = std::clamp(s.time, 0.f, length);
    }
}

void fade(AnimationState& s, f32 dt) {
    if (s.fadeRate <= 0.f) return;
    const f32 step = s.fadeRate * dt, left = s.targetWeight - s.weight;
    if (std::abs(left) <= step) {
        s.weight = s.targetWeight;
        s.fadeRate = 0.f;
    } else {
        s.weight += left > 0.f ? step : -step;
    }
}

void fadeTo(AnimationState& s, f32 target, f32 seconds) {
    s.targetWeight = target;
    s.fadeRate = seconds > 0.f ? std::abs(target - s.weight) / seconds : 0.f;
    if (s.fadeRate <= 0.f) s.weight = target;
}

} // namespace

// -- Sampling --------------------------------------------------------------------------------

void sampleAnimation(const AnimationChannel& c, f32 time, std::span<f32> out) {
    const usize n = std::min<usize>(c.width, out.size());
    const bool cubic = c.interpolation == AnimationInterpolation::CubicSpline;
    const usize stride = usize(c.width) * (cubic ? 3 : 1);
    if (n == 0 || c.times.empty() || c.values.size() < c.times.size() * stride) return;
    const bool rotation = c.path == AnimationPath::Rotation && c.width == 4 && n == 4;
    // Cubic keys are (in-tangent, value, out-tangent).
    auto value = [&](usize key) { return c.values.data() + key * stride + (cubic ? c.width : 0u); };

    const usize after = static_cast<usize>(std::upper_bound(c.times.begin(), c.times.end(), time) - c.times.begin());
    if (after == 0 || after == c.times.size() || c.interpolation == AnimationInterpolation::Step) {
        std::copy_n(value(after == 0 ? 0 : after - 1), n, out.begin());
        return;
    }
    const f32 *a = value(after - 1), *b = value(after);
    const f32 span = c.times[after] - c.times[after - 1];
    const f32 t = span > 0.f ? (time - c.times[after - 1]) / span : 0.f;
    if (cubic) {
        const f32 *leave = a + c.width, *arrive = b - c.width;
        const f32 t2 = t * t, t3 = t2 * t;
        for (usize i = 0; i < n; ++i) {
            out[i] = (2.f * t3 - 3.f * t2 + 1.f) * a[i] + (t3 - 2.f * t2 + t) * span * leave[i] +
                     (3.f * t2 - 2.f * t3) * b[i] + (t3 - t2) * span * arrive[i];
        }
        if (rotation) {
            const f32 len = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
            for (usize i = 0; i < 4; ++i) out[i] = len > 1e-6f ? out[i] / len : a[i];
        }
    } else if (rotation) {
        const glm::quat q = glm::slerp(glm::quat(a[3], a[0], a[1], a[2]), glm::quat(b[3], b[0], b[1], b[2]), t);
        out[0] = q.x;
        out[1] = q.y;
        out[2] = q.z;
        out[3] = q.w;
    } else {
        for (usize i = 0; i < n; ++i) out[i] = a[i] + (b[i] - a[i]) * t;
    }
}

bool AnimationState::finished() const {
    if (loop || !clip) return false;
    return speed < 0.f ? time <= 0.f : time >= clip->duration;
}

f32 AnimationState::phase() const { return clip && clip->duration > 0.f ? time / clip->duration : 0.f; }

std::shared_ptr<const AnimationClip> Animator::find(std::string_view name) const {
    for (const auto& c : clips) {
        if (c && c->name == name) return c;
    }
    return nullptr;
}

// -- Playing ---------------------------------------------------------------------------------

bool Scene::playAnimation(Entity entity, std::string_view clip, const AnimationPlay& how) {
    const Animator* a = valid(entity) ? registry_.try_get<Animator>(entity) : nullptr;
    if (!a) return false;
    auto found = a->find(clip);
    if (!found) log::warn("Scene: '{}' has no animation '{}'", name(entity), clip);
    return found && playAnimation(entity, std::move(found), how);
}

bool Scene::playAnimation(Entity entity, std::shared_ptr<const AnimationClip> clip, const AnimationPlay& how) {
    Animator* a = valid(entity) ? registry_.try_get<Animator>(entity) : nullptr;
    if (!a || !clip) return false;

    // What it takes over from: the strongest other clip of its layer.
    const AnimationState* lead = nullptr;
    for (const AnimationState& s : a->states) {
        if (s.clip != clip && s.layer == how.layer && (!lead || s.weight > lead->weight)) lead = &s;
    }
    const bool alone = a->states.empty();
    const f32 start = how.matchPhase && lead ? lead->phase() * clip->duration : how.time;

    AnimationState* mine = nullptr;
    for (AnimationState& s : a->states) {
        if (s.clip == clip) mine = &s;
    }
    if (!mine) {
        mine = &a->states.emplace_back(AnimationState{.clip = clip, .time = start, .weight = 0.f});
    } else if (how.restart) {
        mine->time = start;
    }
    mine->loop = how.loop;
    mine->speed = how.speed;
    mine->paused = false;
    mine->stopping = false;
    mine->layer = how.layer;
    mine->endFade = how.stopAtEnd ? std::max(how.fade, 0.f) : -1.f;
    fadeTo(*mine, how.weight, alone ? 0.f : how.fade);
    for (AnimationState& s : a->states) {
        if (s.clip == clip || s.layer != how.layer) continue;
        fadeTo(s, 0.f, how.fade);
        s.stopping = true;
    }
    std::erase_if(a->states, [](const AnimationState& s) { return s.stopping && s.fadeRate <= 0.f; });
    return true;
}

bool Scene::stopAnimation(Entity entity, std::string_view clip, f32 fadeSeconds) {
    Animator* a = valid(entity) ? registry_.try_get<Animator>(entity) : nullptr;
    if (!a) return false;
    bool any = false;
    for (AnimationState& s : a->states) {
        if (!clip.empty() && (!s.clip || s.clip->name != clip)) continue;
        fadeTo(s, 0.f, fadeSeconds);
        s.stopping = any = true;
    }
    std::erase_if(a->states, [](const AnimationState& s) { return s.stopping && s.fadeRate <= 0.f; });
    return any;
}

AnimationState* Scene::animation(Entity entity, std::string_view clip) {
    Animator* a = valid(entity) ? registry_.try_get<Animator>(entity) : nullptr;
    if (!a) return nullptr;
    for (AnimationState& s : a->states) {
        if (s.clip && s.clip->name == clip) return &s;
    }
    return nullptr;
}

// -- Each frame ------------------------------------------------------------------------------

void Scene::animate(f32 dt) {
    for (auto [e, a] : registry_.view<Animator>().each()) {
        if (!a.paused) {
            for (AnimationState& s : a.states) {
                advance(s, dt * a.speed);
                if (s.endFade >= 0.f && !s.loop && !s.stopping && s.clip) {
                    const f32 left = s.speed < 0.f ? s.time : s.clip->duration - s.time;
                    if (left <= s.endFade * std::abs(s.speed * a.speed)) {
                        fadeTo(s, 0.f, s.endFade);
                        s.stopping = true;
                        continue; // from the next frame on
                    }
                }
                fade(s, std::abs(dt));
            }
            std::erase_if(a.states, [](const AnimationState& s) { return s.stopping && s.fadeRate <= 0.f; });
        }
        applyAnimator(a);
    }
}

void Scene::applyAnimator(Animator& a) {
    std::vector<Animator::Applied> now;
    now.reserve(a.states.size());
    for (const AnimationState& s : a.states) {
        if (s.clip && s.weight > 0.f) now.push_back({s.clip.get(), s.time, s.weight, s.layer});
    }
    std::ranges::stable_sort(now, {}, &Animator::Applied::layer);
    if (now == a.applied) return;
    a.applied = std::move(now);
    a.animated.resize(a.nodes.size(), 0);

    std::vector<Pose> poses(a.nodes.size());
    for (usize n = 0; n < a.nodes.size(); ++n) poses[n] = {a.nodes[n].rest, a.nodes[n].restWeights};
    std::vector<u8> animated(a.nodes.size(), 0);
    std::vector<Blend> blends(a.nodes.size());
    std::vector<f32> value;
    for (usize k = 0; k < a.applied.size(); ++k) {
        const Animator::Applied& s = a.applied[k];
        for (const AnimationChannel& c : s.clip->channels) {
            if (c.node >= a.nodes.size() || c.times.empty()) continue;
            if (c.path != AnimationPath::Weights && c.width != (c.path == AnimationPath::Rotation ? 4u : 3u)) continue;
            Blend& b = blends[c.node];
            value.assign(c.width, 0.f);
            sampleAnimation(c, s.time, value);
            switch (c.path) {
            case AnimationPath::Translation: b.position += s.weight * glm::vec3(value[0], value[1], value[2]); break;
            case AnimationPath::Rotation: b.addRotation(glm::quat(value[3], value[0], value[1], value[2]), s.weight); break;
            case AnimationPath::Scale: b.scale += s.weight * glm::vec3(value[0], value[1], value[2]); break;
            case AnimationPath::Weights:
                b.weights.resize(std::max(b.weights.size(), value.size()), 0.f);
                for (usize i = 0; i < value.size(); ++i) b.weights[i] += s.weight * value[i];
                break;
            }
            b.share[static_cast<u32>(c.path)] += s.weight;
            b.animated |= bitOf(c.path);
        }
        // The layer's last state: over the layers below.
        if (k + 1 < a.applied.size() && a.applied[k + 1].layer == s.layer) continue;
        for (usize n = 0; n < blends.size(); ++n) {
            if (blends[n].animated == 0) continue;
            poses[n].cover(blends[n]);
            animated[n] |= blends[n].animated;
            blends[n] = {};
        }
    }

    for (usize n = 0; n < a.nodes.size(); ++n) {
        const Animator::Node& node = a.nodes[n];
        // Also what the states no longer animate: once more, at rest.
        const u8 write = animated[n] | a.animated[n];
        a.animated[n] = animated[n];
        if (write == 0 || !valid(node.entity)) continue;
        const Transform before = transform(node.entity);
        Transform t = before;
        if (write & bitOf(AnimationPath::Translation)) t.position = poses[n].transform.position;
        if (write & bitOf(AnimationPath::Rotation)) t.rotation = poses[n].transform.rotation;
        if (write & bitOf(AnimationPath::Scale)) t.scale = poses[n].transform.scale;
        if (t.position != before.position || t.rotation != before.rotation || t.scale != before.scale) {
            setTransform(node.entity, t);
        }
        if (write & bitOf(AnimationPath::Weights)) {
            for (Entity m : node.morphs) {
                if (!valid(m) || !registry_.all_of<MorphWeights>(m)) continue;
                registry_.patch<MorphWeights>(m, [&](MorphWeights& mw) {
                    std::copy_n(poses[n].weights.begin(), std::min(mw.weights.size(), poses[n].weights.size()), mw.weights.begin());
                });
            }
        }
    }
}

} // namespace iroha
