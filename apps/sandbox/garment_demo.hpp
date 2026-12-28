#pragma once

// --clothes: mannequins in shirt, skirt and cape who walk, run, spin, bend, wave and sit. Scene::dress makes the clothes;
// this file moves the people.

#include "mannequin.hpp"

#include <iroha/iroha.hpp>

#include <vector>

namespace sandbox {

class GarmentDemo {
public:
    /// `box`: a mesh of size 1. The scene has a Physics.
    GarmentDemo(iroha::Scene& scene, iroha::MeshHandle box, const glm::vec3& origin);
    ~GarmentDemo();
    GarmentDemo(const GarmentDemo&) = delete;
    GarmentDemo& operator=(const GarmentDemo&) = delete;

    /// Once per frame, before Scene::update.
    void update(iroha::f32 dt);
    void gui();
    /// For the log at the end.
    void report() const;

private:
    struct Person {
        iroha::Entity root = iroha::kNullEntity;
        std::vector<iroha::Entity> joints, clothes;
        iroha::Entity body = iroha::kNullEntity;
        Act what = Act::Stand;
        iroha::f32 time = 0.f;
        glm::vec3 at{0.f}; ///< middle of the circle, for those who go round
        iroha::f32 yaw = 0.f;
    };
    void add(Act what, const glm::vec3& at, iroha::f32 yaw);
    void pose(Person& p);

    iroha::Scene& scene_;
    glm::vec3 origin_;
    Mannequin look_;
    iroha::ModelHandle model_;
    std::vector<Person> people_;
    iroha::f32 belly_ = 0.f;
    bool moving_ = true, cloth_ = true;
    int act_ = -1;
};

} // namespace sandbox
