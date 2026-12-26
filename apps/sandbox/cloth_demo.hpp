#pragma once

// --cloth: a flag, washing on a line, a curtain someone walks through, a laid table, silk over a ball, a
// ball in a hammock, a cart under sail, and a scarf in a robot's hand. The engine's Scene makes the
// cloth and draws it; this file only sets the stage.

#include <iroha/iroha.hpp>

#include <string_view>
#include <vector>

namespace sandbox {

class ClothDemo {
public:
    /// `box`: a mesh of size 1, `ball`: of radius 1, `robot`: character.glb. The scene has a Physics.
    ClothDemo(iroha::Scene& scene, iroha::MeshHandle box, iroha::MeshHandle ball, iroha::ModelHandle robot, const glm::vec3& origin);

    /// Around Scene::stepPhysics, in onFixedUpdate.
    void beforeStep(iroha::f32 dt);
    void afterStep(iroha::f32 dt);
    /// Key V throws a ball. `camera`: camera-to-world.
    void update(iroha::Input& input, const glm::mat4& camera);
    void gui(const glm::mat4& camera);
    void shoot(const glm::vec3& from, const glm::vec3& velocity);
    /// For the log at the end.
    void report() const;

private:
    iroha::MaterialHandle paint(std::string_view name, const glm::vec3& color, iroha::f32 roughness, const glm::vec3& sheen = glm::vec3(0.f));
    iroha::Entity fixed(iroha::MaterialHandle material, const glm::vec3& at, const glm::vec3& size);
    iroha::Entity hang(std::string_view name, const glm::vec2& size, const glm::uvec2& cells, iroha::ClothDesc desc, const glm::vec3& color, const iroha::Transform& at,
                       iroha::Entity parent = iroha::kNullEntity, std::vector<iroha::ClothTie> ties = {});

    iroha::Scene& scene_;
    iroha::MeshHandle box_, ball_;
    glm::vec3 origin_;
    iroha::MaterialHandle stone_, wood_, steel_, rubber_;
    std::vector<iroha::Entity> cloths_, thrown_;
    iroha::Entity walker_ = iroha::kNullEntity, cart_ = iroha::kNullEntity, flag_ = iroha::kNullEntity;
    std::string_view clip_;
    iroha::f32 yaw_ = 0.f, way_ = -1.f, furthest_ = 0.f;
    iroha::u32 trips_ = 0;
};

} // namespace sandbox
