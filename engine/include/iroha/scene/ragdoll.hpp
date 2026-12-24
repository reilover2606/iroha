#pragma once

/// @file ragdoll.hpp
/// @brief Ragdolls: a character's bones become bodies that fall, tumble and hang, all of them or from one
/// bone down, limp or with muscles that still follow the animation; and later blend back into it.
///
/// @code
/// scene.setRagdoll(npc);                       // measured from the model's skeleton and skin
///
/// scene.goLimp(npc);                           // shot, or hit by a car: it falls with the speed it had
/// physics.addImpulse(scene.ragdollBody(npc, "head"), {0.f, 0.f, -20.f});
///
/// const iroha::RagdollState s = scene.ragdollState(npc);
/// if (s.limp && s.still > 1.f) scene.recover(npc, 0.8f); // lies there: up again, into what the Animator plays
/// @endcode

#include "iroha/physics/physics.hpp"
#include "iroha/scene/components.hpp"

#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>

#include <string>
#include <string_view>
#include <vector>

namespace iroha {

enum class RagdollJoint : u8 {
    Ball,  ///< swings and twists: shoulders, hips, necks, backs
    Hinge, ///< bends about one axis: knees, elbows
    Fixed,
};

/// @brief One bone with a body. Positions and axes are in the bone's own space.
struct RagdollPart {
    std::string bone;    ///< the name of its node
    std::string parent;  ///< the bone it hangs on, of a part before it. Empty for the first: the hips
    std::vector<PhysicsShape> shapes;
    f32 mass = 0.f;      ///< kg; 0 = by RagdollDesc::density
    RagdollJoint joint = RagdollJoint::Ball;
    /// Its rotation as seen from the parent's bone, from which the limits below count.
    glm::quat middle{1.f, 0.f, 0.f, 0.f};
    glm::vec3 axis{0.f, 1.f, 0.f}; ///< Ball: along the limb. Hinge: about which it bends
    f32 swing = 0.7f;              ///< Ball: how far the limb swings from the middle, radians
    f32 min = -0.4f, max = 0.4f;   ///< Ball: twist, Hinge: bend, radians
};

struct RagdollDesc {
    /// Parents before their children. Empty: Scene::measureRagdoll finds them.
    std::vector<RagdollPart> parts;
    f32 mass = 0.f;         ///< kg of all measured parts together; 0 = by their volume
    f32 density = 985.f;    ///< kg/m³ of the measured parts: people float, just
    glm::vec3 forward{0.f, 0.f, 1.f}; ///< which way the model looks: which way knees bend
    f32 stiffness = 1.f;    ///< friction in the joints: 0 = a string puppet, 3 = a stiff doll
    f32 friction = 0.6f;    ///< of the bodies, as in BodyDesc
    f32 bounce = 0.f;
    u8 layer = 0;
    StepSurface surface = StepSurface::Dirt; ///< for the sound as it lands
    /// Have bodies also while animated, that go where the animation takes them: rays then hit an arm or the head
    /// (Scene::boneOf), and limbs push things. Give them a layer of their own to aim past the character's capsule.
    bool solid = false;
};

/// @brief How Scene::goLimp does it.
struct RagdollFall {
    std::string_view bone;   ///< only this one and all below it, the rest goes on; empty = everything
    f32 muscles = 0.f;       ///< 0 = limp. Above: the joints turn toward the animation's pose; 1 = about as strong as a person
    glm::vec3 velocity{0.f}; ///< m/s, on top of that which its bones had
    Entity off = kNullEntity; ///< it does not collide with this one's body, e.g. the motorcycle it is thrown from
};

struct RagdollState {
    bool limp = false;       ///< some of it
    bool whole = false;      ///< all of it: the entity follows the hips, its CharacterController rests
    bool recovering = false; ///< blending back
    f32 still = 0.f;         ///< seconds since the limp part came to rest
    glm::vec3 position{0.f}; ///< of the hips, in the world
    bool upright = true;
    bool faceUp = false;     ///< lying on its back
    /// The way it will look when it has stood up: from its back toward its feet, from its belly toward its head.
    glm::vec3 facing{0.f, 0.f, 1.f};
};

/// @brief The entity (the root that Scene::instantiate returns) can go limp, for a scene with a Physics.
struct Ragdoll {
    RagdollDesc desc;    ///< as measured
    f32 muscles = 0.f;   ///< of what is limp, as in RagdollFall; edit it freely

    // Managed by Scene.
    struct Bone {
        Entity entity = kNullEntity;
        i32 part = -1;      ///< index in desc.parts; -1 = without a body: holds still while limp
        i32 above = -1;     ///< the bone of the parent part
        bool limp = false;
        bool blending = false;
        Transform animated; ///< what the Animator or the application wants
        Transform drawn;    ///< what the ragdoll made of it
        Transform from;     ///< where recovering starts
        BodyHandle body;
        JointHandle joint;
        BodyPose earlier, last; ///< in the last two frames, for the speed it falls with
        f32 load = 0.f;     ///< N·m to hold it and all below it out straight
        glm::quat target{0.f, 0.f, 0.f, 0.f};
    };
    std::vector<Bone> bones; ///< parents first; the first has the first part
    f64 earlierTime = -1.0, lastTime = -1.0;
    BodyHandle stranger;     ///< the entity's own body, which its parts pass through
    f32 driven = 0.f;        ///< the muscles as last applied
    f32 still = 0.f;
    f64 blendStart = 0.0;
    f32 blendTime = 0.f;     ///< 0 = not recovering
    f32 height = 1.f;        ///< of the hips above the entity
    glm::vec3 up{0.f, 1.f, 0.f}, forward{0.f, 0.f, 1.f}; ///< in the space of the hips' bone
    bool failed = false;
};

} // namespace iroha
