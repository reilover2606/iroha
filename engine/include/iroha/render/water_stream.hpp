#pragma once

/// @file water_stream.hpp
/// @brief Water falling or shooting through the air: a tap, a hose, a fountain's jet, a
/// spout, water spilling over a ledge, a waterfall.
///
/// Every bit of water that leaves the nozzle flies on its own path under gravity, so a
/// nozzle that moves whips the stream around, and one that is turned off lets the last of
/// it fall. The stream thins as it speeds up (the flow is the same all the way down), beads
/// and frays as it falls, and lands on a level floor or in a ShallowWater, which it feeds.
///
/// The stream makes its own instance in the GpuScene (transmissive water, drawn like any
/// mesh). Everything is in world space, in meters:
///
/// @code
/// iroha::WaterStreamDesc desc;                         // a round jet
/// tap_ = std::move(*iroha::WaterStream::create(*renderer(), *gpu_, desc));
/// tap_->settings.position = {0.f, 1.2f, 0.f};
/// tap_->settings.direction = {0.f, -1.f, 0.f};
/// tap_->settings.speed = 1.f;                          // m/s
/// tap_->settings.radius = 0.008f;
/// tap_->pourInto(sink_.get(), sinkTransform);          // optional: a ShallowWater
///
/// // onRender, before ShallowWater::addPasses and GpuScene::addPasses:
/// tap_->addPasses(f, deltaTime);
/// @endcode
///
/// A sheet (a weir, a waterfall): WaterStreamDesc::sheet, then settings.width and
/// settings.across. Main thread only.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/gpu_scene.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <memory>
#include <string>

namespace iroha {

class Renderer;
class ShallowWater;
struct FrameContext;

struct WaterStreamDesc {
    bool sheet = false;  ///< flat and wide (WaterStreamSettings::width) instead of round
    u32 rings = 80;      ///< cross-sections along the stream (8 to 256)
    std::string name = "water stream";
};

struct WaterStreamSettings {
    bool running = true;                 ///< turned off, the water in the air still falls
    glm::vec3 position{0.f, 1.f, 0.f};   ///< the nozzle
    glm::vec3 direction{0.f, -1.f, 0.f}; ///< the way it points
    f32 speed = 1.f;                     ///< m/s at the nozzle
    f32 radius = 0.01f;                  ///< of the nozzle (sheets: half the thickness)
    f32 width = 1.f;                     ///< sheets: meters across
    glm::vec3 across{1.f, 0.f, 0.f};     ///< sheets: the way the width runs
    f32 gravity = 9.81f;                 ///< m/s²
    f32 floor = 0.f;                     ///< world height it lands at (without pourInto)
    /// How rough the water leaves the nozzle: beads, ripples and frayed edges, growing as it
    /// falls. 0 = as glass, 0.2 = a tap, 1 = a torrent.
    f32 turbulence = 0.2f;
    /// White water: air mixed in, 0 = clear, 1 = foaming all the way. Rough streams take in
    /// more as they fall.
    f32 aeration = 0.f;
    f32 timeScale = 1.f;
};

/// @brief Where the stream meets the floor or the water now.
struct WaterStreamLanding {
    bool landing = false;    ///< water arrives there now
    glm::vec3 position{0.f};
    glm::vec3 velocity{0.f}; ///< m/s
    f32 radius = 0.f;        ///< of the stream there (sheets: half the width)
    glm::vec3 across{0.f};   ///< sheets: half the width, as a vector
    f32 flow = 0.f;          ///< m³/s
};

class WaterStream {
public:
    [[nodiscard]] static Expected<std::unique_ptr<WaterStream>> create(Renderer& renderer, GpuScene& scene,
                                                                      const WaterStreamDesc& desc = {});
    ~WaterStream();
    WaterStream(const WaterStream&) = delete;
    WaterStream& operator=(const WaterStream&) = delete;

    WaterStreamSettings settings;

    /// @brief Move the water on by deltaTime and pose the mesh. Once per frame, before the
    /// addPasses of the water it pours into and of the scene.
    void addPasses(FrameContext& frame, f32 deltaTime);

    /// @brief Land in `water` (its meshes drawn with `transform`) where the stream is over it,
    /// adding its flow, momentum and foam there; elsewhere it lands at settings.floor.
    /// nullptr = no water. `water` must outlive this or be taken off first.
    void pourInto(ShallowWater* water, const glm::mat4& transform = glm::mat4(1.f));

    [[nodiscard]] f32 flowRate() const; ///< m³/s leaving the nozzle with the current settings
    [[nodiscard]] const WaterStreamLanding& landing() const;
    [[nodiscard]] InstanceHandle instance() const;
    /// Clear water: edit it with GpuScene::updateMaterial, keeping its textures.
    [[nodiscard]] MaterialHandle material() const;

private:
    struct Impl;
    explicit WaterStream(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
