#pragma once

/// @file image.hpp
/// @brief Decoding images into CPU memory: PNG, JPEG, TGA, BMP, PSD, GIF, HDR, PIC, PNM
/// through stb_image, and KTX2 through libktx (Basis Universal textures are transcoded to
/// a GPU block-compressed format). Pure CPU work: safe to call from any thread.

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
    /// GPU-ready data (KTX2): `ImageData::vkFormat`, often block-compressed, with its mip
    /// levels listed in `ImageData::mips`.
    Gpu,
};

/// @brief Bytes per pixel of Rgba8 (4) and Rgba32F (16); 0 for Gpu (see ImageData::mips).
[[nodiscard]] u32 bytesPerPixel(PixelFormat format);

/// @brief The block-compressed format family Basis Universal KTX2 textures are transcoded
/// to. Pick the one the GPU supports (GpuScene::textureCompression()).
enum class TextureCompression : u8 {
    Bc,   ///< BC7 (desktop GPUs)
    Astc, ///< ASTC 4x4 (most mobile GPUs)
    Etc2, ///< ETC2 RGBA8 (OpenGL ES 3 class GPUs)
    None, ///< uncompressed RGBA8 (4 x the memory of the others)
};

[[nodiscard]] const char* textureCompressionName(TextureCompression compression);

/// @brief One mip level of PixelFormat::Gpu data.
struct ImageMip {
    u64 offset = 0; ///< into ImageData::pixels
    u64 size = 0;
    u32 width = 0;
    u32 height = 0;
};

/// @brief A decoded image: tightly packed rows, top row first.
struct ImageData {
    u32 width = 0;
    u32 height = 0;
    PixelFormat format = PixelFormat::Rgba8;
    std::vector<u8> pixels;
    std::string name; ///< file name or glTF image name, for debugging
    /// PixelFormat::Gpu: the VkFormat of `pixels`. Formats with an sRGB twin are stored as
    /// the UNORM one; GpuScene::createTexture picks the color space.
    u32 vkFormat = 0;
    std::vector<ImageMip> mips; ///< PixelFormat::Gpu: the levels in `pixels`, level 0 first
    /// The file says its colors are sRGB-encoded (KTX2 transfer function). A hint: the
    /// caller chooses the color space when creating a texture.
    bool srgb = false;
    bool hdr = false;           ///< float data (radiance): Rgba32F, or a float / BC6H / ASTC HDR KTX2
    bool transcoded = false;    ///< a Basis Universal KTX2, transcoded at load

    [[nodiscard]] bool valid() const { return width > 0 && height > 0 && !pixels.empty(); }
};

/// @brief How loadImage treats KTX2 files.
struct ImageLoadOptions {
    /// Target of Basis Universal (ETC1S / UASTC) transcoding. Other KTX2 files keep their format.
    TextureCompression compression = TextureCompression::Bc;
};

namespace assets {

/// @brief Decode an image file (KTX2 files are recognized by their signature).
[[nodiscard]] Expected<ImageData> loadImage(const std::filesystem::path& path, const ImageLoadOptions& options = {});

/// @brief Decode an image held in memory (e.g. embedded in a .glb).
[[nodiscard]] Expected<ImageData> loadImageFromMemory(std::span<const std::byte> bytes, std::string name = {},
                                                      const ImageLoadOptions& options = {});

/// @brief True if `bytes` start with the KTX2 file signature.
[[nodiscard]] bool isKtx2(std::span<const std::byte> bytes);

/// @brief Load a 2D KTX2 texture (any mip count; cube maps, arrays and 3D textures are not
/// supported yet). Basis Universal payloads (ETC1S / BasisLZ, UASTC) are transcoded to
/// `options.compression`; other formats (BCn, ASTC, ETC2, 8-bit, half and float, including
/// HDR ones) are kept. Zstandard and zlib supercompression are undone. The result is
/// PixelFormat::Gpu.
[[nodiscard]] Expected<ImageData> loadKtx2FromMemory(std::span<const std::byte> bytes, std::string name = {},
                                                     const ImageLoadOptions& options = {});

/// @brief A width x height RGBA8 image filled with one color.
[[nodiscard]] ImageData solidImage(u32 width, u32 height, u8 r, u8 g, u8 b, u8 a = 255);

} // namespace assets
} // namespace iroha
