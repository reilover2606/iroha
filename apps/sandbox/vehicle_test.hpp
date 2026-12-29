#pragma once

#include <iroha/iroha.hpp>

namespace sandbox {

/// --vehicle-test: accelerate, brake, turn, climb, jump and lean, without a window or a graphics card.
/// Returns the number of failures.
int testVehicles();

/// Lamps, tracks and dust, with a GPU but without drawing. Returns the number of failed checks.
int testVehicleEffects(iroha::Renderer& renderer, iroha::GpuScene& gpu, iroha::MeshHandle box);

/// Dents, parts that come off, and repairs; with a GPU but without drawing. Returns the number of failed checks.
int testVehicleDamage(iroha::Renderer& renderer, iroha::GpuScene& gpu);

} // namespace sandbox
