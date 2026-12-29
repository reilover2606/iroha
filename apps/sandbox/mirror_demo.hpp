#pragma once

// --mirrors: a room with a mirror on two facing walls, a polished floor, metals from smooth to brushed, lamps, a window,
// someone walking, and the viewer, whom only the mirrors show.

#include "mannequin.hpp"

#include <iroha/iroha.hpp>

#include <array>
#include <vector>

namespace sandbox {

class MirrorDemo {
public:
    /// `box`: a mesh of size 1, `ball`: of radius 1.
    MirrorDemo(iroha::Scene& scene, iroha::MeshHandle box, iroha::MeshHandle ball, const glm::vec3& origin);
    ~MirrorDemo();
    MirrorDemo(const MirrorDemo&) = delete;
    MirrorDemo& operator=(const MirrorDemo&) = delete;

    /// Once per frame, before Scene::update. `eye`: the camera, where the viewer stands.
    void update(iroha::f32 dt, const glm::mat4& eye);
    void gui();
    void showMirrors(bool shown);
    /// Camera to world, looking at the big mirror.
    [[nodiscard]] glm::mat4 view() const;
    /// The camera from where the big mirror's picture is seen directly, swapped left and right:
    /// what a reflection must look like. Hides the wall in between from it (it still casts shadows).
    [[nodiscard]] glm::mat4 behindMirror();
    /// The big mirror from `view()`: the part of the screen all inside it (0..1: left, top, right, bottom).
    [[nodiscard]] glm::vec4 mirrorOnScreen(const glm::mat4& projection) const;
    static constexpr iroha::f32 kMirrorZ = -2.98f; ///< the big mirror's plane

private:
    struct Person {
        iroha::Entity root = iroha::kNullEntity;
        std::array<iroha::Entity, Mannequin::JointCount> joints{};
    };
    Person add();
    void pose(const Person& p, Act what, iroha::f32 time, const iroha::Transform& root);

    iroha::Scene& scene_;
    glm::vec3 origin_;
    iroha::Entity room_ = iroha::kNullEntity;
    std::vector<iroha::Entity> mirrors_;
    Mannequin look_;
    iroha::ModelHandle model_;
    Person walker_, viewer_;
    iroha::f32 time_ = 0.f;
    std::vector<iroha::Entity> wall_; ///< the big mirror and what is around it
    bool viewerShown_ = true, behind_ = false;
};

} // namespace sandbox
