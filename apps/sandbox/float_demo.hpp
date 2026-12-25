#pragma once

// --floaters: things on the sea. The engine's WaterPhysics floats them on the ocean's waves; this file only says what
// they are.

#include <iroha/iroha.hpp>

#include <string_view>
#include <vector>

namespace sandbox {

class FloatDemo {
public:
    /// `box`: a mesh of size 1, `ball`: of radius 1. `center`: on the sea's level. The scene has a Physics.
    FloatDemo(iroha::Scene& scene, iroha::MeshHandle box, iroha::MeshHandle ball, const glm::vec3& center);
    ~FloatDemo();

    /// Everything back to its place.
    void reset();
    void gui(const iroha::Ocean& ocean, const iroha::WaterPhysics& water);
    /// For the log at the end.
    void report(const iroha::Ocean& ocean, const iroha::WaterPhysics& water) const;
    /// The boat, the raft, then the small things.
    [[nodiscard]] std::vector<iroha::Entity> things() const;

private:
    struct Thing {
        iroha::Entity entity = iroha::kNullEntity;
        std::string_view name;
        iroha::Transform start;
        iroha::BodyDesc desc;
    };
    iroha::MaterialHandle paint(std::string_view name, const glm::vec3& color, iroha::f32 roughness = 0.6f, iroha::f32 metallic = 0.f);
    iroha::Entity thing(std::string_view name, const iroha::Transform& at, iroha::BodyDesc desc);
    void part(iroha::Entity of, iroha::MeshHandle mesh, iroha::MaterialHandle material, const glm::vec3& at, const glm::vec3& size, iroha::f32 turn = 0.f);

    iroha::Scene& scene_;
    glm::vec3 center_;
    std::vector<iroha::MaterialHandle> paints_;
    std::vector<Thing> things_;
};

} // namespace sandbox
