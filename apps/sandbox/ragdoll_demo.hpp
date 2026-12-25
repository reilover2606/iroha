#pragma once

// --ragdolls: robots that go their rounds until a ball or a missed step knocks them down, lie there,
// and get up again; one hangs by its hands and one has lost the feeling in an arm. The engine's Scene
// makes the ragdolls; this file only decides who falls when.

#include <iroha/iroha.hpp>

#include <string_view>
#include <vector>

namespace sandbox {

class RagdollDemo {
public:
    /// `box`: a mesh of size 1, `ball`: of radius 1, `robot`: character.glb. The scene has a Physics.
    RagdollDemo(iroha::Scene& scene, iroha::MeshHandle box, iroha::MeshHandle ball, iroha::ModelHandle robot, const glm::vec3& origin);

    /// Around Scene::stepPhysics, in onFixedUpdate.
    void beforeStep(iroha::f32 dt);
    void afterStep(iroha::f32 dt);
    /// Keys: V throws a ball, K knocks everybody down. `camera`: camera-to-world.
    void update(iroha::Input& input, const glm::mat4& camera);
    void gui(const glm::mat4& camera);
    void shoot(const glm::vec3& from, const glm::vec3& velocity);
    /// For the log at the end.
    void report() const;

private:
    struct Walker {
        iroha::Entity entity = iroha::kNullEntity;
        std::vector<glm::vec3> round;
        iroha::usize next = 0;
        bool stairs = false;    ///< misses the first step down
        iroha::f32 legTime = 0.f, down = 0.f, yaw = 0.f;
        std::string_view clip;
    };
    iroha::MaterialHandle paint(std::string_view name, const glm::vec3& color, iroha::f32 roughness, iroha::f32 metallic = 0.f);
    void fixed(iroha::MaterialHandle material, iroha::StepSurface surface, const glm::vec3& at, const glm::vec3& size);
    void fall(Walker& w, const glm::vec3& push);
    void knockAll();
    void hang();

    iroha::Scene& scene_;
    iroha::MeshHandle box_, ball_;
    glm::vec3 origin_;
    iroha::MaterialHandle stone_, wood_, steel_, rubber_;
    std::vector<Walker> walkers_;
    iroha::Entity hanging_ = iroha::kNullEntity, numb_ = iroha::kNullEntity;
    std::vector<iroha::Entity> thrown_; ///< the oldest first
    iroha::f32 time_ = 0.f, nextShot_ = 2.f;
    iroha::usize target_ = 0;
    iroha::f32 muscles_ = 0.15f;
    bool shoots_ = true, hung_ = false;
    iroha::u32 falls_ = 0, rises_ = 0;
};

} // namespace sandbox
