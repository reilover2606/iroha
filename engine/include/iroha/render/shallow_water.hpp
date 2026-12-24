#pragma once

/// @file shallow_water.hpp
/// @brief 2D shallow water simulation on the GPU: ponds, rivers, floods, puddles and
/// waves in water that is shallow compared to its extent, flowing over a bed (terrain).
///
/// Solves the shallow water equations on a grid of square cells: each cell holds a water
/// depth, its faces hold the velocity of the water crossing them. Water runs down the
/// slope of its own surface, carries its momentum, slows by bottom friction, wets and
/// dries cells as it advances and recedes, and is conserved exactly (it only moves
/// between cells, except where sources add or drain it and at open edges).
///
/// The simulation writes the textures of two meshes it creates in a GpuScene: the water
/// surface (transmissive, its height, normals and depth from the simulation, so it
/// refracts, absorbs by its real depth and casts caustics) and the bed (opaque ground,
/// displaced by the bed heights). Place both with the same transform:
///
/// @code
/// iroha::ShallowWaterDesc desc;
/// desc.resolution = {256, 256};
/// desc.cellSize = 0.1f;                       // a 25.6 m square
/// desc.bed = myHeights;                       // 256 * 256 heights, x fastest (or empty: flat)
/// desc.level = 0.5f;                          // fill to 0.5 m
/// water_ = std::move(*iroha::ShallowWater::create(*renderer(), *gpu_, desc));
/// scene.addInstance(water_->surfaceMesh(), water_->surfaceMaterial(), transform);
/// scene.addInstance(water_->bedMesh(), water_->bedMaterial(), transform);
///
/// // onRender, before GpuScene::addPasses:
/// water_->addPasses(f, deltaTime, view.wind); // the global wind drags it along (optional)
/// water_->addWater({2.f, 0.f}, 0.5f, 0.2f);   // a splash: 0.2 m³ in a 0.5 m disk
/// @endcode
///
/// Coordinates are the simulation's local meters: x and z from the domain's center (the
/// meshes' origin), y up. Cell (i, j) covers x in [i, i + 1] * cellSize - size.x / 2.
/// Main thread only.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/gpu_scene.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace iroha {

class Renderer;
struct FrameContext;

/// @brief What happens at the domain's edges.
enum class ShallowWaterBoundary : u8 {
    Wall, ///< water reflects (a closed basin)
    Open, ///< water flows out freely and none flows in (a river leaving the domain)
};

struct ShallowWaterDesc {
    glm::uvec2 resolution{256, 256}; ///< cells along x and z (2 to 4096)
    f32 cellSize = 0.1f;             ///< meters
    /// Bed height of each cell in meters, x fastest (resolution.x * resolution.y values).
    /// Empty = a flat bed at 0.
    std::vector<f32> bed;
    /// Initial water depth of each cell in meters, x fastest. Empty = water up to `level`
    /// wherever the bed is below it.
    std::vector<f32> depth;
    f32 level = 0.f;
    std::string name = "shallow water";
};

struct ShallowWaterSettings {
    bool paused = false;
    f32 timeScale = 1.f;    ///< simulated seconds per real second
    f32 gravity = 9.81f;    ///< m/s²
    /// Bottom friction: velocity decays by exp(-friction * t) (1/s). 0 = waves bounce
    /// forever; 0.5 = still water within seconds.
    f32 friction = 0.1f;
    /// Longest substep (s). Substeps also shrink so the fastest wave (sqrt(g × depth) plus
    /// the flow) crosses at most 0.4 cells per step, from the depth of a few frames ago.
    f32 maxTimeStep = 1.f / 120.f;
    /// Substeps per frame at most; past that the simulation runs slower than real time.
    u32 maxSubsteps = 16;
    ShallowWaterBoundary boundary = ShallowWaterBoundary::Wall;
    /// The same per edge, in place of `boundary` where set: -X, +X, -Z, +Z. A river: walls,
    /// with the edge it leaves by open.
    std::array<std::optional<ShallowWaterBoundary>, 4> edges{};
    /// Foam: how readily it forms where fast water runs into slower water (below a drop,
    /// against a rock) or shoots down a steep bed. 0 = none.
    f32 foam = 1.f;
    f32 foamDecay = 0.6f; ///< foam fades by exp(-foamDecay * t) (1/s)
    /// Cells shallower than this are dry: no water leaves them. The surface is cut away
    /// (alpha-tested) where the water is shallower than 10 × dryDepth (at least 5 mm, or a
    /// tenth of a cell if that is less).
    f32 dryDepth = 1e-3f;
    /// Drag of the wind given to addPasses: it pushes the water downwind (drift), piles it
    /// up a little against the far shore, and gusts send out faint waves. 1 = the stress of
    /// real air on the whole column, which takes minutes to show; more by default, since
    /// the surface, which one sees, runs ahead of the column. 0 = none. (The ripples are
    /// the surface material's: Material::windRipples.)
    f32 windDrag = 10.f;
};

/// @brief Totals from the GPU, a few frames old (ShallowWater::stats).
struct ShallowWaterStats {
    bool valid = false;      ///< false until the first readback arrives
    f64 volume = 0.0;        ///< m³ of water in the domain
    f32 maxDepth = 0.f;      ///< meters
    f32 maxSpeed = 0.f;      ///< m/s, of wet cells
    u32 wetCells = 0;
    u32 substeps = 0;        ///< in the last addPasses
    f32 timeStep = 0.f;      ///< seconds per substep in the last addPasses
    f64 simulatedTime = 0.0; ///< seconds since creation (or the last setDepth)
    /// Water added by sources and addWater, minus what drains took, since creation (or the
    /// last setDepth), in m³: with walls, volume = initial volume + this (drains that
    /// empty a cell take less than asked; this counts what was asked).
    f64 addedVolume = 0.0;
};

/// @brief A continuous source (positive rate) or drain (negative rate) of water.
struct ShallowWaterSource {
    glm::vec2 position{0.f}; ///< local x, z (meters)
    f32 radius = 0.5f;       ///< meters; water is spread as a cosine bump over the disk
    f32 rate = 0.1f;         ///< m³/s
    glm::vec2 velocity{0.f}; ///< m/s along local x and z the water arrives with (a river's inflow)
    f32 spread = 0.f;        ///< m/s it runs outward at the rim: a jet from above, turning sideways
    f32 foam = 0.f;          ///< density of the foam it makes there (0 to 1)
};

/// @brief The water at a point (ShallowWater::probe), a few frames old. Local space.
struct ShallowWaterSample {
    bool valid = false; ///< false until the first readback arrives, and outside the domain
    bool wet = false;
    f32 surface = 0.f;  ///< height of the water's surface (of the bed where it is dry)
    f32 depth = 0.f;
    f32 bed = 0.f;
    glm::vec2 velocity{0.f}; ///< m/s along x and z
};

enum class WaterBodyShape : u8 { Ball, Box, Capsule };

/// @brief A solid object in or over the water: a ball, a boat's hull, a leg. World space. It
/// displaces the water, pushes it along and throws up splashes; what the water does to it is
/// in WaterBodyState. WaterPhysics does this for the bodies of a Physics.
struct WaterBody {
    WaterBodyShape shape = WaterBodyShape::Ball;
    glm::mat4 transform{1.f};     ///< the body's axes and center in the world
    /// Ball: x = radius. Box: half its sides. Capsule: x = radius, y = half the length of
    /// its axis (local Y) without the round ends.
    glm::vec3 halfExtents{0.5f};
    glm::vec3 velocity{0.f};      ///< m/s
    f32 drag = 0.6f;              ///< drag coefficient, for WaterBodyState::force
};

/// @brief How a body lies in the water now (ShallowWater::body), from the water around it a
/// few frames ago. World space.
struct WaterBodyState {
    bool valid = false;        ///< false until the first readback, and away from the domain
    bool wet = false;          ///< there is water around it (perhaps below it)
    bool inWater = false;
    f32 surface = 0.f;         ///< height of the water's surface around it
    f32 submergedVolume = 0.f; ///< m³ under the surface
    f32 submergedFraction = 0.f;
    glm::vec3 centerOfBuoyancy{0.f};
    glm::vec3 flow{0.f};       ///< velocity of the water around it (m/s)
    /// Buoyancy and drag (N), at centerOfBuoyancy. Add it to the body's weight and integrate.
    glm::vec3 force{0.f};
};

/// @brief Water thrown up: what a WaterSpray draws, and the moment to play a sound.
struct WaterSplash {
    enum class Kind : u8 {
        Entry, ///< something fell or stepped in
        Wade,  ///< something ploughs through (several times a second)
        Exit,  ///< it came out, dripping
        Pour,  ///< a WaterStream landed (WaterSpray::from)
    };
    Kind kind = Kind::Entry;
    glm::vec3 position{0.f}; ///< on the water's surface (Exit: under the body)
    glm::vec3 velocity{0.f}; ///< of the body, relative to the water (m/s)
    f32 radius = 0.1f;       ///< of the body at the surface (m)
    glm::vec3 across{0.f};   ///< half the width of a wide one, as a vector (0 = round)
    f32 volume = 1e-3f;      ///< water thrown into the air (m³)
    f32 duration = 0.05f;    ///< seconds over which it is thrown
    u32 body = 0;            ///< the body's id (0 = none)
};

/// @brief How noisy a stretch of water is (ShallowWater::noise): what WorldSounds plays.
struct WaterNoise {
    glm::vec3 position{0.f}; ///< on the surface (ShallowWater::noise: local space)
    f32 amount = 0.f;        ///< m² of white water x its speed (m/s): 1 = a brook over stones, 100 = rapids
};

class ShallowWater {
public:
    /// Creates the simulation's images, two grid meshes (vertices at cell centers), their
    /// textures (imported into `scene`) and materials. `scene` must outlive it.
    [[nodiscard]] static Expected<std::unique_ptr<ShallowWater>> create(Renderer& renderer, GpuScene& scene,
                                                                       const ShallowWaterDesc& desc);
    ~ShallowWater();
    ShallowWater(const ShallowWater&) = delete;
    ShallowWater& operator=(const ShallowWater&) = delete;

    ShallowWaterSettings settings;

    /// @brief Advance the simulation by deltaTime × timeScale and update the meshes'
    /// textures. Call once per frame, before GpuScene::addPasses.
    /// `wind`: what blows over it (e.g. Scene::settings.wind), none by default.
    /// `transform`: the meshes' object-to-world matrix, for the wind's direction and gusts.
    void addPasses(FrameContext& frame, f32 deltaTime, const Wind& wind = Wind{.speed = 0.f},
                   const glm::mat4& transform = glm::mat4(1.f));

    /// @brief Add (or with a negative volume, remove) water at once: `volume` m³ over a
    /// disk, as a cosine bump (a splash or a dropped bucket sends out waves). Applied in
    /// the next addPasses. Removal stops at empty cells.
    void addWater(glm::vec2 position, f32 radius, f32 volume);
    /// @brief Continuous sources and drains, applied every substep.
    u32 addSource(const ShallowWaterSource& source);
    void updateSource(u32 id, const ShallowWaterSource& source);
    void removeSource(u32 id);

    /// @brief Follow the water at a point (local x, z), for the CPU: floating things, sounds,
    /// swimming. Read `probe` from the next frames on. Up to 128 probes.
    u32 addProbe(glm::vec2 position);
    void moveProbe(u32 id, glm::vec2 position);
    void removeProbe(u32 id);
    [[nodiscard]] ShallowWaterSample probe(u32 id) const;

    /// @brief Put an object into the water, and update it every frame it moves (before
    /// addPasses). Up to 64 bodies. The transform given to addPasses places the domain.
    u32 addBody(const WaterBody& body);
    void updateBody(u32 id, const WaterBody& body);
    void removeBody(u32 id);
    [[nodiscard]] WaterBodyState body(u32 id) const;
    /// @brief What the bodies threw up in the last addPasses.
    [[nodiscard]] std::span<const WaterSplash> splashes() const;

    /// @brief Where the water is loud, a few frames old: one point for each block of 16 x 16
    /// cells that is. Local space.
    [[nodiscard]] std::span<const WaterNoise> noise() const;

    /// @brief Replace the bed (resolution.x * resolution.y heights, x fastest); the water
    /// keeps its depth.
    Expected<void> setBed(std::span<const f32> heights);
    /// @brief Replace the water: depth per cell (empty = up to `level` over the bed),
    /// at rest. Resets stats().simulatedTime and addedVolume.
    Expected<void> setDepth(std::span<const f32> depth, f32 level = 0.f);

    [[nodiscard]] glm::uvec2 resolution() const;
    [[nodiscard]] f32 cellSize() const;
    [[nodiscard]] glm::vec2 size() const; ///< resolution × cellSize (meters)
    /// The bed heights last set (CPU copy).
    [[nodiscard]] std::span<const f32> bed() const;
    [[nodiscard]] const ShallowWaterStats& stats() const;

    /// The water surface: a grid of resolution vertices, displaced by the simulated
    /// surface height, and its material (transmissive, ior 1.33, absorbing by depth;
    /// edit it with GpuScene::updateMaterial, keeping the textures).
    [[nodiscard]] MeshHandle surfaceMesh() const;
    [[nodiscard]] MaterialHandle surfaceMaterial() const;
    /// The bed: the same grid displaced by the bed heights, and its material (opaque,
    /// sandy; edit it freely, keeping the displacement and normal textures).
    [[nodiscard]] MeshHandle bedMesh() const;
    [[nodiscard]] MaterialHandle bedMaterial() const;

    /// Textures (GpuScene handles to images the simulation rewrites): surface offset
    /// (RGBA32F, (0, height, 0)), tangent-space normals, (speed m/s, depth m) in R and G
    /// (the material's thickness texture), coverage (alpha: 1 where the water shows; the
    /// material's alpha-tested base color texture), bed offset and bed normals, and motion
    /// (velocity x, z in m/s, foam: the material's flow texture).
    struct Textures {
        TextureHandle displacement, normal, flow, coverage, bedDisplacement, bedNormal, motion;
    };
    [[nodiscard]] const Textures& textures() const;

private:
    struct Impl;
    explicit ShallowWater(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
