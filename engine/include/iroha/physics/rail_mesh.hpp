#pragma once

/// @file rail_mesh.hpp
/// @brief Rails, sleepers and ballast to draw for a track of a Railway, with the blades of its switches.
/// Scene::createTrack makes entities of them.

#include "iroha/assets/model.hpp"
#include "iroha/core/types.hpp"
#include "iroha/physics/railway.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <vector>

namespace iroha {

struct TrackMeshDesc {
    bool rails = true;
    bool sleepers = true;
    bool bed = true;               ///< the ballast under them
    glm::vec2 rail{0.07f, 0.16f};  ///< width of its head, and height
    f32 sleeperSpacing = 0.6f;
    glm::vec3 sleeper{2.6f, 0.18f, 0.25f}; ///< across, down, along
    f32 bedWidth = 3.4f;           ///< of its flat top
    f32 bedDepth = 0.5f;           ///< down from the tops of the sleepers; its sides slope outward by 1.5 times that
    f32 pieceLength = 40.f;        ///< a track is cut in pieces of about this length, for culling
    f32 bladeOpen = 0.11f;         ///< m that the open blade of a switch stands off
    // Meters that a texture spans.
    f32 railTile = 1.f, sleeperTile = 1.f, bedTile = 2.f;
};

struct TrackPiece {
    glm::vec3 position{0.f};       ///< of the origin of its meshes
    MeshData rails, sleepers, bed; ///< without vertices if there are none
};

/// @brief One movable rail of a switch.
struct TrackBlade {
    SwitchHandle rail;
    u32 branch = 0;              ///< of the switch: the blade lies closed while this one is set, or any other in `also`
    std::vector<u32> also;
    glm::vec3 position{0.f};     ///< of the origin of its mesh: the heel about which it turns
    glm::vec3 up{0.f, 1.f, 0.f};
    f32 open = 0.f;              ///< radians it is turned about `up` while it is open
    MeshData mesh;
};

struct TrackMeshes {
    std::vector<TrackPiece> pieces;
    std::vector<TrackBlade> blades;
};

/// @brief The meshes of one track. Make its switches first: near them, rails become blades, and the tracks share their sleepers.
/// On any thread, while the railway does not change.
[[nodiscard]] TrackMeshes buildTrackMeshes(const Railway& railway, TrackHandle track, const TrackMeshDesc& desc = {});

} // namespace iroha
