#pragma once

/// @file time.hpp
/// @brief Frame timing information exposed to applications.

#include "iroha/core/types.hpp"

namespace iroha {

/// @brief Timing for the current frame. All values are in seconds.
///
/// `delta` and `elapsed` are scaled by `timeScale` (0 pauses simulation time);
/// `unscaledDelta` is real wall-clock time and is the right value for UI and camera
/// controls that should keep working while the simulation is paused.
struct FrameTime {
    f64 delta = 0.0;              ///< scaled time since the previous frame
    f64 unscaledDelta = 0.0;      ///< real time since the previous frame (clamped to maxFrameDelta)
    f64 elapsed = 0.0;            ///< scaled time since the application started
    f64 unscaledElapsed = 0.0;    ///< real time since the application started
    f64 fixedDelta = 0.0;         ///< the fixed simulation step (ApplicationConfig::fixedTimestep)
    f64 interpolationAlpha = 0.0; ///< [0,1): how far between the last two fixed steps this frame is
    f64 timeScale = 1.0;          ///< multiplier applied to simulation time
    u64 frameIndex = 0;           ///< number of frames completed before this one
    u32 fixedStepsThisFrame = 0;  ///< how many onFixedUpdate calls ran this frame
};

/// @brief High-resolution monotonic time in seconds since an arbitrary origin.
[[nodiscard]] f64 monotonicSeconds();

} // namespace iroha
