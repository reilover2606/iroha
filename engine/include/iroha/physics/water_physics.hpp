#pragma once

/// @file water_physics.hpp
/// @brief Bodies in water: they float, drift, sink and make waves.
///
/// @code
/// waterPhysics_ = std::make_unique<iroha::WaterPhysics>(*physics_);
///
/// void onFixedUpdate(f64 dt) override {
///     const f32 h = static_cast<f32>(dt);
///     waterPhysics_->couple(*pool_, poolTransform, h);   // before the step
///     scene_->stepPhysics(h);
/// }
/// @endcode

#include "iroha/core/types.hpp"
#include "iroha/physics/physics.hpp"

#include <glm/mat4x4.hpp>

#include <memory>

namespace iroha {

class Ocean;
class ShallowWater;

struct WaterPhysicsSettings {
    f32 density = 1000.f;     ///< kg/m³ (sea water 1025)
    f32 linearDrag = 0.6f;    ///< how firmly the water holds things back and takes them along
    f32 angularDrag = 0.05f;
};

class WaterPhysics {
public:
    explicit WaterPhysics(Physics& physics); ///< `physics` must outlive it
    ~WaterPhysics();
    WaterPhysics(const WaterPhysics&) = delete;
    WaterPhysics& operator=(const WaterPhysics&) = delete;

    WaterPhysicsSettings settings;

    /// @brief Every body and character over the water displaces it and splashes (as a WaterBody);
    /// Dynamic ones float by their density and drift with the current. Before each step.
    /// `transform`: as given to ShallowWater::addPasses. The water allows 64 bodies: the lowest ones count.
    void couple(ShallowWater& water, const glm::mat4& transform, f32 dt);
    /// @brief The sea at rest: bodies float at Ocean::level(). (Its waves are known to the GPU alone.)
    void couple(const Ocean& ocean, f32 dt);
    /// @brief Take the bodies out of the water. Before a ShallowWater is destroyed.
    void release(ShallowWater& water);

    /// @brief How deep the lowest point of a body or character is under water now, meters (0 = dry).
    /// For swimming (CharacterInput::floating) and StepSurface::Water.
    [[nodiscard]] f32 depth(BodyHandle body) const;
    /// @brief The speed of the water around it.
    [[nodiscard]] glm::vec3 current(BodyHandle body) const;
    /// @brief Bodies in a ShallowWater now.
    [[nodiscard]] u32 bodyCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
