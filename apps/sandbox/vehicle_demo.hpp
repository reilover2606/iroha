#pragma once

// --vehicles: a car, a truck with a trailer and a motorcycle on a course with a jump, crates, gravel
// and snow. The engine's Physics drives them and its Scene turns their wheels; this file only
// builds them, and has a driver for each until you take over.

#include <iroha/iroha.hpp>

#include <array>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace sandbox {

class VehicleDemo {
public:
    /// `box`: a mesh of size 1, `robot`: character.glb, who rides the motorcycle. The scene has a Physics.
    VehicleDemo(iroha::Scene& scene, iroha::MeshHandle box, iroha::ModelHandle robot, const glm::vec3& origin);

    /// Around Scene::stepPhysics, in onFixedUpdate.
    void beforeStep(iroha::f32 dt);
    void afterStep(iroha::f32 dt);
    /// Keys: the arrows drive, Space is the hand brake, C looks at the next one, R turns it back on its wheels, T throws the
    /// rider off, as a crash does.
    void update(iroha::Input& input);
    struct View {
        glm::vec3 eye, target;
    };
    /// Behind the one it looks at, after Scene::applyPhysics; empty: the camera is free.
    [[nodiscard]] std::optional<View> chase(iroha::f32 dt);
    void free() { watched_ = kFree; }
    void gui();
    /// A sheet of every kind of ground, each with a band driven over it and one slid over it.
    void samples(iroha::GroundEffects& effects);
    /// The car turns on the spot, tires spinning, until driven otherwise.
    void drift();
    void lights(bool on);
    /// The car goes into the corner of a concrete block at this speed (m/s).
    void crash(iroha::f32 speed);
    void sound(iroha::WorldSounds& sounds, iroha::f32 alpha) const;
    void reset();
    /// For the log at the end.
    void report() const;

private:
    static constexpr iroha::usize kFree = 3;
    struct Driver {
        std::string_view name;
        iroha::Entity entity = iroha::kNullEntity;
        iroha::Transform start;
        iroha::BodyDesc body;
        iroha::VehicleDesc desc;
        std::vector<iroha::Entity> wheels;
        iroha::f32 lane = 0.f;     ///< radius of its bends
        iroha::f32 straight = 0.f, bend = 0.f; ///< m/s
        std::vector<iroha::VehicleLamp> lamps;
        iroha::DamageDesc damage;
        iroha::f32 distance = 6.f; ///< of the camera
        iroha::f32 fastest = 0.f, covered = 0.f, air = 0.f;
    };
    struct Thing {
        iroha::Entity entity = iroha::kNullEntity;
        iroha::Transform start;
        iroha::BodyDesc desc;
    };
    iroha::MaterialHandle paint(std::string_view name, const glm::vec3& color, iroha::f32 roughness = 0.6f, iroha::f32 metallic = 0.f);
    iroha::Entity part(iroha::Entity parent, iroha::MaterialHandle material, const glm::vec3& at, const glm::vec3& size, const glm::quat& rotation = {1.f, 0.f, 0.f, 0.f});
    void fixed(std::string_view name, iroha::MaterialHandle material, iroha::StepSurface surface, const glm::vec3& at, const glm::vec3& size,
               const glm::quat& rotation = {1.f, 0.f, 0.f, 0.f});
    void loose(std::string_view name, iroha::MaterialHandle material, iroha::StepSurface surface, iroha::f32 density, const glm::vec3& at, const glm::vec3& size);
    void lamp(Driver& d, iroha::VehicleLampKind kind, const glm::vec3& at, const glm::vec3& size);
    /// Something of a vehicle that comes off, or breaks.
    iroha::DamagePart& weak(Driver& d, iroha::Entity entity, iroha::DamagePartKind kind = iroha::DamagePartKind::Panel);
    void addWheel(Driver& d, const iroha::WheelDesc& wheel);
    void place(Driver& d);
    void makeCar();
    void makeBike();
    void makeTruck();
    void hitch();
    void seatRider();
    void throwRider();
    [[nodiscard]] iroha::VehicleInput follow(const Driver& d) const;
    [[nodiscard]] std::pair<glm::vec3, glm::vec3> lane(iroha::f32 radius, iroha::f32 along) const;

    iroha::Scene& scene_;
    iroha::MeshHandle box_, drum_; ///< drum: a cylinder of radius and width 1 around X
    std::shared_ptr<const iroha::MeshData> boxData_;
    glm::vec3 origin_;
    iroha::MaterialHandle asphalt_, line_, gravel_, snow_, dirt_, wood_, red_, blue_, white_, dark_, glass_, steel_, rubber_, tail_, amber_;
    std::array<Driver, 3> drivers_; ///< car, motorcycle, truck
    Driver trailer_;
    iroha::JointHandle hitch_;
    iroha::ModelHandle robot_;
    iroha::Entity rider_ = iroha::kNullEntity;
    bool riding_ = false;
    glm::vec3 bikeVelocity_{0.f}; ///< before the step
    iroha::u32 thrown_ = 0;
    std::vector<Thing> things_;

    iroha::usize watched_ = 0;
    std::array<bool, 3> manual_{};
    bool drifting_ = false;
    iroha::f32 crashIn_ = 0.f, crashSpeed_ = 16.f; ///< seconds until the car is let go at the block; m/s
    iroha::VehicleInput input_; ///< of the keys
    std::optional<View> view_;
    iroha::f32 time_ = 0.f;
};

} // namespace sandbox
