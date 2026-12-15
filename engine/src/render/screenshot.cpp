#include "screenshot_io.hpp"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wcast-align"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#elif defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#elif defined(__clang__)
#pragma clang diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace iroha::detail {
namespace {

std::string lowerExtension(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

u8 toByte(f32 encoded) {
    return static_cast<u8>(std::clamp(encoded, 0.f, 1.f) * 255.f + 0.5f);
}

f32 srgbEncode(f32 linear) {
    linear = std::clamp(linear, 0.f, 1.f);
    return linear <= 0.0031308f ? linear * 12.92f : 1.055f * std::pow(linear, 1.f / 2.4f) - 0.055f;
}

/// SMPTE ST 2084 (PQ) code value to nits.
f32 pqToNits(f32 e) {
    constexpr f32 m1 = 2610.f / 16384.f;
    constexpr f32 m2 = 2523.f / 4096.f * 128.f;
    constexpr f32 c1 = 3424.f / 4096.f;
    constexpr f32 c2 = 2413.f / 4096.f * 32.f;
    constexpr f32 c3 = 2392.f / 4096.f * 32.f;
    const f32 p = std::pow(std::clamp(e, 0.f, 1.f), 1.f / m2);
    return 10000.f * std::pow(std::max(p - c1, 0.f) / (c2 - c3 * p), 1.f / m1);
}

struct Rgb {
    f32 r, g, b;
};

/// Linear BT.709 light relative to paper white, to sRGB bytes: what an SDR display shows
/// (light above paper white clips).
void storeLinear(Rgb c, u8* out) {
    out[0] = toByte(srgbEncode(c.r));
    out[1] = toByte(srgbEncode(c.g));
    out[2] = toByte(srgbEncode(c.b));
    out[3] = 255;
}

} // namespace

u32 screenshotTexelSize(VkFormat format) {
    switch (format) {
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return 4u;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return 8u;
    default: return 0u;
    }
}

bool screenshotFileSupported(const std::filesystem::path& path) {
    const std::string ext = lowerExtension(path);
    return ext == ".png" || ext == ".ppm";
}

std::vector<u8> encodeScreenshot(const void* texels, glm::uvec2 extent, VkFormat format, DisplayMode mode,
                                 f32 paperWhiteNits) {
    const usize count = usize(extent.x) * extent.y;
    std::vector<u8> rgba(count * 4);
    const auto* src = static_cast<const u8*>(texels);
    const f32 paperWhite = std::max(paperWhiteNits, 1.f);
    // BT.2020 to BT.709 primaries (linear).
    constexpr f32 k2020To709[3][3] = {
        {1.6605f, -0.5876f, -0.0728f}, {-0.1246f, 1.1329f, -0.0083f}, {-0.0182f, -0.1006f, 1.1187f}};

    for (usize i = 0; i < count; ++i) {
        u8* out = rgba.data() + i * 4;
        switch (format) {
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB: {
            const u8* p = src + i * 4;
            out[0] = p[2];
            out[1] = p[1];
            out[2] = p[0];
            out[3] = 255;
            break;
        }
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32: {
            const u8* p = src + i * 4;
            out[0] = p[0];
            out[1] = p[1];
            out[2] = p[2];
            out[3] = 255;
            break;
        }
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32: {
            u32 v;
            std::memcpy(&v, src + i * 4, 4);
            const f32 lo = static_cast<f32>(v & 1023u) / 1023.f;
            const f32 mid = static_cast<f32>((v >> 10) & 1023u) / 1023.f;
            const f32 hi = static_cast<f32>((v >> 20) & 1023u) / 1023.f;
            const bool abgr = format == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
            const Rgb e{abgr ? lo : hi, mid, abgr ? hi : lo};
            if (mode == DisplayMode::Hdr10) {
                const Rgb n{pqToNits(e.r) / paperWhite, pqToNits(e.g) / paperWhite, pqToNits(e.b) / paperWhite};
                storeLinear({k2020To709[0][0] * n.r + k2020To709[0][1] * n.g + k2020To709[0][2] * n.b,
                             k2020To709[1][0] * n.r + k2020To709[1][1] * n.g + k2020To709[1][2] * n.b,
                             k2020To709[2][0] * n.r + k2020To709[2][1] * n.g + k2020To709[2][2] * n.b},
                            out);
            } else {
                // A 10-bit SDR surface holds sRGB-encoded values.
                out[0] = toByte(e.r);
                out[1] = toByte(e.g);
                out[2] = toByte(e.b);
                out[3] = 255;
            }
            break;
        }
        case VK_FORMAT_R16G16B16A16_SFLOAT: {
            u16 h[4];
            std::memcpy(h, src + i * 8, 8);
            // scRGB: linear BT.709 with 1 = 80 nits; otherwise linear with 1 = white.
            const f32 scale = mode == DisplayMode::ScRgb ? 80.f / paperWhite : 1.f;
            storeLinear({glm::unpackHalf1x16(h[0]) * scale, glm::unpackHalf1x16(h[1]) * scale,
                         glm::unpackHalf1x16(h[2]) * scale},
                        out);
            break;
        }
        default: std::memset(out, 0, 4); break;
        }
    }
    return rgba;
}

Expected<void> writeScreenshot(const std::filesystem::path& path, glm::uvec2 extent, const std::vector<u8>& rgba) {
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream file(path, std::ios::binary);
    if (!file) return makeError(ErrorCode::IoError, "Cannot write '{}'", path.string());

    if (lowerExtension(path) == ".ppm") {
        const std::string header = "P6\n" + std::to_string(extent.x) + " " + std::to_string(extent.y) + "\n255\n";
        file.write(header.data(), static_cast<std::streamsize>(header.size()));
        std::vector<char> row(usize(extent.x) * 3);
        for (u32 y = 0; y < extent.y; ++y) {
            for (u32 x = 0; x < extent.x; ++x) {
                const u8* p = rgba.data() + (usize(y) * extent.x + x) * 4;
                std::memcpy(row.data() + usize(x) * 3, p, 3);
            }
            file.write(row.data(), static_cast<std::streamsize>(row.size()));
        }
    } else {
        // PNG without alpha (always opaque).
        std::vector<u8> rgb(usize(extent.x) * extent.y * 3);
        for (usize i = 0; i < usize(extent.x) * extent.y; ++i) std::memcpy(rgb.data() + i * 3, rgba.data() + i * 4, 3);
        auto sink = [](void* context, void* data, int size) {
            static_cast<std::ofstream*>(context)->write(static_cast<const char*>(data), size);
        };
        if (!stbi_write_png_to_func(sink, &file, static_cast<int>(extent.x), static_cast<int>(extent.y), 3,
                                    rgb.data(), static_cast<int>(extent.x * 3))) {
            return makeError(ErrorCode::IoError, "Cannot encode '{}' as PNG", path.string());
        }
    }
    file.flush();
    if (!file) return makeError(ErrorCode::IoError, "Cannot write '{}'", path.string());
    return {};
}

} // namespace iroha::detail
