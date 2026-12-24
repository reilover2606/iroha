#pragma once

/// @file surface.hpp
/// @brief What a thing is made of, for the sound of steps (WorldSounds) and knocks (Physics).

#include "iroha/core/types.hpp"

#include <string_view>

namespace iroha {

enum class StepSurface : u8 { Grass, Dirt, Sand, Gravel, Stone, Wood, Metal, Snow, Water };
inline constexpr u32 kStepSurfaceCount = 9;
[[nodiscard]] std::string_view toString(StepSurface surface);

} // namespace iroha
