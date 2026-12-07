#pragma once

/// @file palette.hpp
/// @brief Loading color palettes for PostProcess's color quantization
/// (ColorQuantizationSettings::palette). Pure CPU work: safe to call from any thread.
///
/// Formats, by extension:
///   .hex   one RRGGBB per line (a leading # is allowed), as Lospec exports them
///   .gpl   GIMP palette: "GIMP Palette" header, then "R G B [name]" lines (0..255)
///   .txt   Paint.NET palette: AARRGGBB per line, ';' starts a comment
///   images (.png, .bmp, .gif, ...): the distinct colors, in reading order (at most 256)
/// Colors are sRGB-encoded, 0..1, in file order; duplicates are kept for text formats.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"

#include <glm/vec3.hpp>

#include <filesystem>
#include <string_view>
#include <vector>

namespace iroha {

/// Largest palette PostProcess accepts.
inline constexpr u32 kMaxPaletteColors = 256;

namespace assets {

enum class PaletteFormat : u8 { Hex, Gpl, PaintNet };

/// @brief Parse palette text. Fails on a malformed line, no colors or more than
/// kMaxPaletteColors.
[[nodiscard]] Expected<std::vector<glm::vec3>> parsePalette(std::string_view text, PaletteFormat format);

/// @brief Load a palette file (format from the extension, see the file comment).
[[nodiscard]] Expected<std::vector<glm::vec3>> loadPalette(const std::filesystem::path& path);

} // namespace assets
} // namespace iroha
