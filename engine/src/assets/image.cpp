#include "iroha/assets/image.hpp"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wcast-align"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#elif defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_FAILURE_USERMSG
#include <stb_image.h>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#elif defined(__clang__)
#pragma clang diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <cstring>
#include <fstream>

namespace iroha {

u32 bytesPerPixel(PixelFormat format) {
    switch (format) {
    case PixelFormat::Rgba8: return 4u;
    case PixelFormat::Rgba32F: return 16u;
    case PixelFormat::Gpu: break;
    }
    return 0u;
}

const char* textureCompressionName(TextureCompression compression) {
    switch (compression) {
    case TextureCompression::Bc: return "BC7";
    case TextureCompression::Astc: return "ASTC 4x4";
    case TextureCompression::Etc2: return "ETC2";
    case TextureCompression::None: break;
    }
    return "RGBA8";
}

namespace assets {

namespace {

Expected<ImageData> decode(const stbi_uc* data, int size, std::string name) {
    ImageData img;
    img.name = std::move(name);
    int w = 0, h = 0, channels = 0;
    if (stbi_is_hdr_from_memory(data, size)) {
        f32* px = stbi_loadf_from_memory(data, size, &w, &h, &channels, 4);
        if (!px) return makeError(ErrorCode::ParseError, "'{}': {}", img.name, stbi_failure_reason());
        img.format = PixelFormat::Rgba32F;
        img.hdr = true;
        img.pixels.resize(usize(w) * usize(h) * 16);
        std::memcpy(img.pixels.data(), px, img.pixels.size());
        stbi_image_free(px);
    } else {
        stbi_uc* px = stbi_load_from_memory(data, size, &w, &h, &channels, 4);
        if (!px) return makeError(ErrorCode::ParseError, "'{}': {}", img.name, stbi_failure_reason());
        img.format = PixelFormat::Rgba8;
        img.pixels.assign(px, px + usize(w) * usize(h) * 4);
        stbi_image_free(px);
    }
    img.width = static_cast<u32>(w);
    img.height = static_cast<u32>(h);
    return img;
}

} // namespace

Expected<ImageData> loadImage(const std::filesystem::path& path, const ImageLoadOptions& options) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return makeError(ErrorCode::NotFound, "cannot open '{}'", path.string());
    const auto size = static_cast<usize>(file.tellg());
    std::vector<std::byte> bytes(size);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!file) return makeError(ErrorCode::IoError, "cannot read '{}'", path.string());
    return loadImageFromMemory(bytes, path.filename().string(), options);
}

Expected<ImageData> loadImageFromMemory(std::span<const std::byte> bytes, std::string name,
                                        const ImageLoadOptions& options) {
    if (bytes.empty()) return makeError(ErrorCode::InvalidArgument, "'{}': no image data", name);
    if (isKtx2(bytes)) return loadKtx2FromMemory(bytes, std::move(name), options);
    if (bytes.size() > static_cast<usize>(INT32_MAX)) return makeError(ErrorCode::InvalidArgument, "'{}': too large", name);
    return decode(reinterpret_cast<const stbi_uc*>(bytes.data()), static_cast<int>(bytes.size()), std::move(name));
}

ImageData solidImage(u32 width, u32 height, u8 r, u8 g, u8 b, u8 a) {
    ImageData img;
    img.width = width;
    img.height = height;
    img.format = PixelFormat::Rgba8;
    img.pixels.resize(usize(width) * height * 4);
    for (usize i = 0; i < img.pixels.size(); i += 4) {
        img.pixels[i + 0] = r;
        img.pixels[i + 1] = g;
        img.pixels[i + 2] = b;
        img.pixels[i + 3] = a;
    }
    img.name = "solid";
    return img;
}

} // namespace assets
} // namespace iroha
