#pragma once

// The static fields an ocean needs from its seabed (Ocean::setSeabed): how deep it is, how
// far and how long to the shore, how steep the shore is. Internal to the renderer.

#include "iroha/core/types.hpp"

#include <glm/vec2.hpp>
#include <glm/vec4.hpp>

#include <span>
#include <vector>

namespace iroha::shore {

/// Bed slope (rise over run) from which a shore starts to reflect waves instead of
/// breaking them, and from which it reflects them fully.
inline constexpr f32 kReflectStart = 0.35f;
inline constexpr f32 kReflectFull = 1.2f;

struct Fields {
    /// Per sample, x fastest: (travel time to the shore at sqrt(g × depth) in seconds,
    /// distance to the nearest waterline in meters, both negative on land; slope of the
    /// shore the waves travel to; still water depth in meters, negative above the sea).
    std::vector<glm::vec4> waves;
    /// What the scene's shaders read: (still water depth; the height gain of waves against
    /// a steep shore, or -1 where the sea does not reach; the direction (x, z) toward that
    /// shore, its length the share of the motion the shore stops).
    std::vector<glm::vec4> surface;
    bool hasShore = false;      ///< any waterline at all
    f32 dryBasinArea = 0.f;     ///< m² of ground below the sea that the sea does not reach
};

/// `heights`: world height of each sample, x fastest. Land patches under `minIslandArea`
/// (m²) stop waves but do not turn them.
[[nodiscard]] Fields computeFields(std::span<const f32> heights, glm::uvec2 resolution, f32 cellSize, f32 level,
                                   f32 minIslandArea);

} // namespace iroha::shore
