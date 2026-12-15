#pragma once

/// @file screenshot.hpp
/// @brief Screenshots (Renderer::requestScreenshot): the frame as it is presented, after
/// the scene and post-processing and anything else the application drew into the
/// backbuffer, but without the debug UI. The whole screen or a rectangle of it, to a PNG
/// or PPM file and/or to memory.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/display.hpp"

#include <glm/vec2.hpp>

#include <filesystem>
#include <functional>
#include <optional>
#include <vector>

namespace iroha {

/// @brief A rectangle of the screen, in pixels from its top-left corner. Clipped to the
/// screen when the frame is captured; a rectangle entirely off screen fails.
struct ScreenshotRegion {
    glm::uvec2 offset{0, 0}; ///< top-left corner
    glm::uvec2 size{0, 0};   ///< width and height, both above 0
};

/// @brief A captured screenshot.
struct Screenshot {
    glm::uvec2 offset{0, 0};  ///< where the image starts on the screen (the clipped region's corner)
    glm::uvec2 extent{0, 0};  ///< its size in pixels
    /// RGBA8, sRGB-encoded, rows from top to bottom, alpha 255. An HDR display's frame is
    /// mapped to SDR: paper white becomes white, and highlights above it clip, as they
    /// would on an SDR display.
    std::vector<u8> pixels;
    DisplayMode source = DisplayMode::Sdr; ///< how the backbuffer was encoded
    u64 frameIndex = 0;                    ///< the frame it shows (FrameContext::frameIndex)
    std::filesystem::path path;            ///< the file written, empty if none
};

/// @brief What to capture and where it goes.
struct ScreenshotRequest {
    /// File to write: `.png` or `.ppm` (by extension, any case); missing folders are
    /// created. Empty = memory only (then onComplete is required).
    std::filesystem::path path;
    /// Part of the screen; nullopt = the whole screen.
    std::optional<ScreenshotRegion> region;
    /// Called on the main thread, from a later Renderer::beginFrame (or flushScreenshots),
    /// once the image is read back and the file written, with the screenshot or the
    /// reason it failed. Without it, the outcome is logged.
    std::function<void(const Expected<Screenshot>&)> onComplete;
};

} // namespace iroha
