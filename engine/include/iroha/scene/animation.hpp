#pragma once

/// @file animation.hpp
/// @brief Animation playback: the Animator component Scene::instantiate gives a model that has
/// clips, played with Scene::playAnimation and advanced by Scene::animate.
///
/// @code
/// iroha::Entity hero = scene.instantiate(model);
/// scene.playAnimation(hero, "walk");
/// // later: cross-fade over 0.3 s, in step with the walk
/// scene.playAnimation(hero, "run", {.fade = 0.3f, .matchPhase = true});
///
/// // over it, once: only the joints the clip moves
/// scene.playAnimation(hero, "wave", {.loop = false, .layer = 1, .stopAtEnd = true});
///
/// // Each frame:
/// scene.animate(static_cast<iroha::f32>(dt));
/// scene.update();
/// @endcode

#include "iroha/assets/model.hpp"
#include "iroha/scene/components.hpp"

#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace iroha {

/// @brief One clip playing on an Animator. Edit it freely (Scene::animation finds it).
struct AnimationState {
    std::shared_ptr<const AnimationClip> clip;
    f32 time = 0.f;         ///< s into the clip
    f32 speed = 1.f;        ///< times the clip's own; negative = backward
    f32 weight = 1.f;       ///< share in its layer's blend
    u32 layer = 0;          ///< higher layers go over lower ones, where they animate something
    bool loop = true;       ///< false: stay on the last (backward: first) frame
    bool paused = false;    ///< hold `time` (fades go on)
    f32 targetWeight = 1.f; ///< `weight` moves there ...
    f32 fadeRate = 0.f;     ///< ... by this much per second, 0 = it stays
    bool stopping = false;  ///< removed once `weight` reaches targetWeight
    f32 endFade = -1.f;     ///< >= 0, without `loop`: fade out over this many s as it ends

    /// @brief It does not loop and has reached its end (backward: its start).
    [[nodiscard]] bool finished() const;
    /// @brief `time` as a share of the clip, 0 to 1.
    [[nodiscard]] f32 phase() const;
};

/// @brief How Scene::playAnimation starts a clip.
struct AnimationPlay {
    f32 fade = 0.2f;         ///< s to fade in while the layer's others fade out (at once if nothing plays)
    bool loop = true;
    f32 speed = 1.f;
    f32 weight = 1.f;
    f32 time = 0.f;          ///< s into the clip to start at
    u32 layer = 0;           ///< clips of a layer replace each other; layers play over one another
    bool stopAtEnd = false;  ///< without `loop`: fade out (over `fade`) as it ends, else hold the last frame
    bool matchPhase = false; ///< start as far through as the clip it takes over from (walk to run)
    bool restart = false;    ///< start again if it is already playing (else it goes on)
};

/// @brief Plays a model's clips on the entities of one of its instances. On the root entity
/// Scene::instantiate returns, if the model has clips; it plays nothing until told to.
///
/// Every property (a node's position, rotation, scale or morph weights) starts from the rest pose
/// (the model's own). Each layer, from 0 up, then covers it with the average of its states that
/// animate the property, by weight; where their weights add up to less than 1, what is below shows
/// through, so clips fade in and out of it. Properties nothing animates are left
/// alone, for the application to set; one that is no longer animated returns to the rest pose once.
struct Animator {
    std::vector<std::shared_ptr<const AnimationClip>> clips; ///< the model's; add your own (channels name nodes)
    std::vector<AnimationState> states;                      ///< playing now
    f32 speed = 1.f;     ///< of all states
    bool paused = false; ///< states and fades stand still

    struct Node {
        Entity entity = kNullEntity;
        Transform rest;
        std::vector<Entity> morphs;   ///< entities of its meshes with morph targets
        std::vector<f32> restWeights;
    };
    std::vector<Node> nodes; ///< by node index of the model (AnimationChannel::node)

    // Managed by Scene.
    struct Applied {
        const AnimationClip* clip;
        f32 time, weight;
        u32 layer;
        bool operator==(const Applied&) const = default;
    };
    std::vector<Applied> applied; ///< the states written last (unchanged: no work)
    std::vector<u8> animated;     ///< per node: properties they wrote

    /// @brief The clip of that name, nullptr = none.
    [[nodiscard]] std::shared_ptr<const AnimationClip> find(std::string_view name) const;
};

/// @brief A channel's value at `time` (clamped to its keys) into `out`, AnimationChannel::width
/// floats: x y z, a quaternion as x y z w, or the weights.
void sampleAnimation(const AnimationChannel& channel, f32 time, std::span<f32> out);

} // namespace iroha
