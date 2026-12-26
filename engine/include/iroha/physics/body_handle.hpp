#pragma once

/// @file body_handle.hpp
/// @brief A body of Physics (physics.hpp).

#include "iroha/core/types.hpp"

namespace iroha {

struct BodyHandle {
    u32 index = ~0u;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != ~0u; }
    friend bool operator==(const BodyHandle&, const BodyHandle&) = default;
};

} // namespace iroha
