#pragma once

// Screenshot encoding and files (Renderer::requestScreenshot), engine internal.

#include "iroha/core/expected.hpp"
#include "iroha/render/display.hpp"
#include "iroha/render/vulkan.hpp"

#include <glm/vec2.hpp>

#include <filesystem>
#include <vector>

namespace iroha::detail {

/// Bytes per texel of a backbuffer format screenshots can read, 0 if unsupported.
[[nodiscard]] u32 screenshotTexelSize(VkFormat format);

/// Whether `path` names a file type screenshots write (.png, .ppm).
[[nodiscard]] bool screenshotFileSupported(const std::filesystem::path& path);

/// Backbuffer texels (`extent`, tightly packed, top row first) to RGBA8 sRGB: SDR formats
/// as they are; HDR10 (PQ, BT.2020) and scRGB (linear BT.709, 1 = 80 nits) mapped to SDR
/// with paper white at 1, clipping above it.
[[nodiscard]] std::vector<u8> encodeScreenshot(const void* texels, glm::uvec2 extent, VkFormat format,
                                               DisplayMode mode, f32 paperWhiteNits);

/// Write RGBA8 pixels as PNG or PPM (by the path's extension), creating missing folders.
[[nodiscard]] Expected<void> writeScreenshot(const std::filesystem::path& path, glm::uvec2 extent,
                                             const std::vector<u8>& rgba);

} // namespace iroha::detail
