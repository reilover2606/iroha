#include "iroha/assets/palette.hpp"

#include "iroha/assets/image.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>

namespace iroha::assets {

namespace {

std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

bool parseHex(std::string_view s, u32& value) {
    if (s.empty()) return false;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), value, 16);
    return ec == std::errc() && end == s.data() + s.size();
}

glm::vec3 fromRgb(u32 rgb) {
    return glm::vec3(static_cast<f32>((rgb >> 16) & 0xff), static_cast<f32>((rgb >> 8) & 0xff),
                     static_cast<f32>(rgb & 0xff)) /
           255.f;
}

Error lineError(usize line, std::string_view what) {
    return Error{ErrorCode::ParseError, "palette line " + std::to_string(line) + ": " + std::string(what)};
}

} // namespace

Expected<std::vector<glm::vec3>> parsePalette(std::string_view text, PaletteFormat format) {
    std::vector<glm::vec3> colors;
    usize lineNumber = 0;
    bool header = format != PaletteFormat::Gpl;
    while (!text.empty()) {
        const usize eol = text.find('\n');
        std::string_view line = trim(text.substr(0, eol));
        text = eol == std::string_view::npos ? std::string_view{} : text.substr(eol + 1);
        ++lineNumber;
        if (line.empty()) continue;
        switch (format) {
        case PaletteFormat::Hex: {
            if (line.front() == '#') line.remove_prefix(1);
            u32 rgb = 0;
            if (line.size() != 6 || !parseHex(line, rgb)) return Unexpected(lineError(lineNumber, "expected RRGGBB"));
            colors.push_back(fromRgb(rgb));
            break;
        }
        case PaletteFormat::PaintNet: {
            if (line.front() == ';') continue;
            u32 argb = 0;
            if (line.size() != 8 || !parseHex(line, argb)) return Unexpected(lineError(lineNumber, "expected AARRGGBB"));
            colors.push_back(fromRgb(argb & 0xffffff));
            break;
        }
        case PaletteFormat::Gpl: {
            if (!header) {
                if (line != "GIMP Palette") return Unexpected(lineError(lineNumber, "expected 'GIMP Palette'"));
                header = true;
                continue;
            }
            if (line.front() == '#' || line.starts_with("Name:") || line.starts_with("Columns:")) continue;
            std::istringstream in{std::string(line)};
            int r = -1, g = -1, b = -1;
            if (!(in >> r >> g >> b) || r < 0 || r > 255 || g < 0 || g > 255 || b < 0 || b > 255) {
                return Unexpected(lineError(lineNumber, "expected 'R G B' in 0..255"));
            }
            colors.push_back(glm::vec3(static_cast<f32>(r), static_cast<f32>(g), static_cast<f32>(b)) / 255.f);
            break;
        }
        }
        if (colors.size() > kMaxPaletteColors) {
            return makeError(ErrorCode::InvalidArgument,
                             "palette has more than " + std::to_string(kMaxPaletteColors) + " colors");
        }
    }
    if (!header) return makeError(ErrorCode::ParseError, "palette: missing 'GIMP Palette' header");
    if (colors.empty()) return makeError(ErrorCode::ParseError, "palette: no colors");
    return colors;
}

Expected<std::vector<glm::vec3>> loadPalette(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const bool text = ext == ".hex" || ext == ".gpl" || ext == ".txt";
    if (text) {
        std::ifstream file(path, std::ios::binary);
        if (!file) return makeError(ErrorCode::NotFound, "cannot open palette " + path.string());
        std::stringstream buffer;
        buffer << file.rdbuf();
        const std::string contents = buffer.str();
        const PaletteFormat format = ext == ".hex"   ? PaletteFormat::Hex
                                     : ext == ".gpl" ? PaletteFormat::Gpl
                                                     : PaletteFormat::PaintNet;
        auto colors = parsePalette(contents, format);
        if (!colors) {
            return makeError(colors.error().code, path.filename().string() + ": " + colors.error().message);
        }
        return colors;
    }
    // An image: its distinct colors in reading order.
    auto image = loadImage(path);
    if (!image) return Unexpected(image.error());
    if (image->format != PixelFormat::Rgba8) {
        return makeError(ErrorCode::Unsupported, "palette images must be 8-bit (PNG, BMP, GIF, ...)");
    }
    std::vector<glm::vec3> colors;
    std::unordered_set<u32> seen;
    const usize pixels = static_cast<usize>(image->width) * image->height;
    for (usize i = 0; i < pixels; ++i) {
        const u8* p = image->pixels.data() + i * 4;
        if (p[3] == 0) continue; // transparent cells are not colors
        const u32 rgb = (u32{p[0]} << 16) | (u32{p[1]} << 8) | p[2];
        if (!seen.insert(rgb).second) continue;
        if (colors.size() == kMaxPaletteColors) {
            return makeError(ErrorCode::InvalidArgument, path.filename().string() + ": more than " +
                                                             std::to_string(kMaxPaletteColors) + " colors");
        }
        colors.push_back(fromRgb(rgb));
    }
    if (colors.empty()) return makeError(ErrorCode::ParseError, path.filename().string() + ": no colors");
    return colors;
}

} // namespace iroha::assets
