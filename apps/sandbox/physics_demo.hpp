#pragma once

// --physics: a yard of things to knock over, and a robot that walks through it. The engine's
// Physics moves the entities of the sandbox's scene; this file only says what is solid.

#include <iroha/iroha.hpp>

#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace sandbox {

class PhysicsDemo {
public:
    /// `box`: a mesh of size 1, `ball`: of radius 1, `robot`: character.glb. The scene has a Physics.
    PhysicsDemo(iroha::Scene& scene, iroha::MeshHandle box, iroha::MeshHandle ball, iroha::ModelHandle robot, const glm::vec3& origin);

    /// Around Scene::stepPhysics, in onFixedUpdate.
    void beforeStep(iroha::f32 dt);
    void afterStep(iroha::f32 dt);
    /// Keys: the arrows walk, Space jumps, X ducks, B throws a ball. `camera`: camera-to-world.
    void update(iroha::Input& input, const glm::mat4& camera);
    void gui(const glm::mat4& camera);
    void walk(iroha::WorldSounds& sounds) const;
    /// Throw a ball from the camera.
    void shoot(const glm::mat4& camera);
    /// Everything back to its place.
    void reset();
    /// For the log at the end.
    void report() const;

private:
    struct Thing {
        iroha::Entity entity = iroha::kNullEntity;
        iroha::Transform start;
        iroha::BodyDesc desc;
    };
    iroha::MaterialHandle paint(std::string_view name, const glm::vec3& color, iroha::f32 roughness = 0.6f, iroha::f32 metallic = 0.f);
    iroha::Entity solid(std::string_view name, iroha::MeshHandle mesh, iroha::MaterialHandle material, const iroha::Transform& at, iroha::BodyDesc desc);
    void makeJoints();
    void steer(iroha::f32 dt);

    iroha::Scene& scene_;
    iroha::MeshHandle box_, ball_;
    glm::vec3 origin_;
    iroha::MaterialHandle wood_, plank_, brick_, stone_, steel_, rubber_, dark_, lit_;
    std::vector<Thing> things_;
    std::vector<iroha::Entity> thrown_; ///< the oldest first
    iroha::Entity robot_ = iroha::kNullEntity, door_ = iroha::kNullEntity, doorPost_ = iroha::kNullEntity;
    iroha::Entity seesaw_ = iroha::kNullEntity, seesawFoot_ = iroha::kNullEntity, lift_ = iroha::kNullEntity, pad_ = iroha::kNullEntity;
    std::vector<iroha::Entity> chain_; ///< from the beam down to the wrecking ball
    glm::vec3 hook_{0.f};
    bool jointed_ = false;
    iroha::JointHandle doorHinge_;
    iroha::f32 time_ = 0.f;

    // The robot on its own until a key is pressed.
    bool auto_ = true;
    glm::vec3 wanted_{0.f}; ///< m/s
    iroha::usize waypoint_ = 0;
    iroha::f32 legTime_ = 0.f;
    iroha::f32 yaw_ = 0.f;
    std::string_view clip_;
    iroha::u32 knocks_ = 0, padVisits_ = 0, laps_ = 0;
    bool outlines_ = false;
};

} // namespace sandbox
