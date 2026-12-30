#pragma once

// A track as a table: places a fixed distance apart along a smooth curve.

#include "iroha/core/expected.hpp"
#include "iroha/physics/railway.hpp"

#include <vector>

namespace iroha {

struct RailTable {
    std::vector<TrackSample> samples; ///< the first and the last one at the ends; a loop repeats the first
    f64 length = 0.0;
    f64 step = 0.5;

    /// Beyond the ends it goes on straight.
    [[nodiscard]] TrackSample at(f64 s) const;
    /// From `from` to `to`.
    [[nodiscard]] RailTable part(f64 from, f64 to) const;
};

[[nodiscard]] Expected<RailTable> layTrack(const TrackDesc& desc);

} // namespace iroha
