#pragma once

/// @file image.hpp
/// @brief Decoding images into CPU memory (PNG, JPEG, TGA, BMP, PSD, GIF, HDR, PIC, PNM
/// through stb_image). Pure CPU work: safe to call from any thread.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"

#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace iroha {

enum class PixelFormat : u8 {
    Rgba8,    ///< 8-bit RGBA, 4 bytes per pixel (LDR images are always expanded to RGBA)
    Rgba32F,  ///< 32-bit float RGBA, 16 bytes per pixel (Radiance .hdr files)
};

[[nodiscard]] u32 bytesPerPixel(PixelFormat format);

/// @brief A decoded image: tightly packed rows, top row first.
struct ImageData {
    u32 width = 0;
    u32 height = 0;
    PixelFormat format = PixelFormat::Rgba8;
    std::vector<u8> pixels;
    std::string name; ///< file name or glTF image name, for debugging

    [[nodiscard]] bool valid() const { return width > 0 && height > 0 && !pixels.empty(); }
};

namespace assets {

/// @brief Decode an image file.
[[nodiscard]] Expected<ImageData> loadImage(const std::filesystem::path& path);

/// @brief Decode an image held in memory (e.g. embedded in a .glb).
[[nodiscard]] Expected<ImageData> loadImageFromMemory(std::span<const std::byte> bytes, std::string name = {});

/// @brief A width x height RGBA8 image filled with one color.
[[nodiscard]] ImageData solidImage(u32 width, u32 height, u8 r, u8 g, u8 b, u8 a = 255);

} // namespace assets
} // namespace iroha
