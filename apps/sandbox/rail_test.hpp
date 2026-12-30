#pragma once

#include <iroha/iroha.hpp>

namespace sandbox {

/// --rail-test: tracks, switches, couplers, brakes and derailments, without a window or a graphics card.
/// Returns the number of failures.
int testRailway();

/// Cars, tracks and switches of a Scene, with a GPU but without drawing. Returns the number of failed checks.
int testRailScene(iroha::GpuScene& gpu, iroha::MeshHandle box);

} // namespace sandbox
