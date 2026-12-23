#pragma once

/// @file water_spray.hpp
/// @brief Drops and mist thrown into the air: where something falls into water or wades
/// through it, where a stream lands, or wherever the app asks for it.
///
/// Each splash is a burst of drops that fly on their own under gravity, drag and wind and end
/// where they fall back on the water. The GPU works out every drop from its burst and the time
/// since, so nothing is simulated or stored per drop. They are lit by the sun, lamps, shadows
/// and the ambient light, and drawn after the scene's transparent surfaces.
///
/// @code
/// spray_ = std::move(*iroha::WaterSpray::create(*renderer()));
///
/// // onRender, after the waters' addPasses and before GpuScene::addPasses:
/// spray_->from(*river_);                 // what its bodies threw up (ShallowWater::addBody)
/// spray_->from(*waterfall_, deltaTime);  // where a WaterStream lands
/// spray_->addPasses(f, deltaTime, view.wind);
///
/// // Or by hand, on any water (the ocean too):
/// spray_->splash({.position = p, .velocity = {0.f, -6.f, 0.f}, .radius = 0.3f, .volume = 0.004f});
/// @endcode
///
/// Main thread only.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/shallow_water.hpp"

#include <glm/vec3.hpp>

#include <memory>
#include <string>

namespace iroha {

class Renderer;
class WaterStream;
struct FrameContext;

struct WaterSprayDesc {
    u32 maxDrops = 24000; ///< drops and puffs of mist in the air at once; the oldest bursts go first
    std::string name = "water spray";
};

struct WaterSpraySettings {
    f32 amount = 1.f;     ///< scales the number of drops of new splashes (0 = none)
    f32 mist = 1.f;       ///< scales how dense the mist is (0 = drops only)
    f32 dropSize = 0.01f;  ///< radius of a large drop (m); most are smaller. Small splashes have smaller ones.
    f32 height = 1.f;     ///< scales how fast the drops are thrown up
    f32 gravity = 9.81f;  ///< m/s²
    f32 streak = 0.012f;  ///< seconds of flight a drop is drawn along (motion blur)
    f32 timeScale = 1.f;
};

struct WaterSprayStats {
    u32 bursts = 0;
    u32 drops = 0; ///< in the air now, at most (drops and mist)
};

class WaterSpray {
public:
    /// Draws through a pass hook (PassHookPoint::AfterTransparency) while it exists.
    /// `renderer` must outlive it.
    [[nodiscard]] static Expected<std::unique_ptr<WaterSpray>> create(Renderer& renderer, const WaterSprayDesc& desc = {});
    ~WaterSpray();
    WaterSpray(const WaterSpray&) = delete;
    WaterSpray& operator=(const WaterSpray&) = delete;

    WaterSpraySettings settings;

    /// @brief Throw up a splash now. Drops end where they fall back to splash.position.y.
    void splash(const WaterSplash& splash);
    /// @brief Every splash of the water's last addPasses.
    void from(const ShallowWater& water);
    /// @brief The spray where a stream lands, for `deltaTime` seconds of it.
    void from(const WaterStream& stream, f32 deltaTime);
    void clear();

    /// @brief Move time on. Once per frame, before GpuScene::addPasses.
    /// `wind` carries the drops along, the mist most.
    void addPasses(FrameContext& frame, f32 deltaTime, const Wind& wind = Wind{.speed = 0.f});

    [[nodiscard]] const WaterSprayStats& stats() const;

private:
    struct Impl;
    explicit WaterSpray(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
