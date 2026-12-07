#include "iroha/assets/image.hpp"
#include "iroha/render/resources.hpp"

#include <ktx.h>

#include <algorithm>
#include <cstring>
#include <memory>

namespace iroha::assets {

namespace {

struct KtxDeleter {
    void operator()(ktxTexture2* t) const { ktxTexture2_Destroy(t); }
};
using KtxPtr = std::unique_ptr<ktxTexture2, KtxDeleter>;

ktx_transcode_fmt_e transcodeTarget(TextureCompression c) {
    switch (c) {
    case TextureCompression::Bc: return KTX_TTF_BC7_RGBA;
    case TextureCompression::Astc: return KTX_TTF_ASTC_4x4_RGBA;
    case TextureCompression::Etc2: return KTX_TTF_ETC2_RGBA;
    case TextureCompression::None: break;
    }
    return KTX_TTF_RGBA32;
}

bool isFloatFormat(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16B16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32B32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
    case VK_FORMAT_BC6H_SFLOAT_BLOCK: return true;
    default: break;
    }
    const auto v = static_cast<i64>(f);
    return v >= VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK && v <= VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK;
}

} // namespace

bool isKtx2(std::span<const std::byte> bytes) {
    static constexpr u8 kSignature[12] = {0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n'};
    return bytes.size() >= sizeof(kSignature) && std::memcmp(bytes.data(), kSignature, sizeof(kSignature)) == 0;
}

Expected<ImageData> loadKtx2FromMemory(std::span<const std::byte> bytes, std::string name,
                                       const ImageLoadOptions& options) {
    if (!isKtx2(bytes)) return makeError(ErrorCode::ParseError, "'{}': not a KTX2 file", name);

    ktxTexture2* raw = nullptr;
    const KTX_error_code err = ktxTexture2_CreateFromMemory(reinterpret_cast<const ktx_uint8_t*>(bytes.data()),
                                                            bytes.size(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &raw);
    if (err != KTX_SUCCESS) return makeError(ErrorCode::ParseError, "'{}': {}", name, ktxErrorString(err));
    KtxPtr tex(raw);

    if (tex->numDimensions != 2 || tex->isArray || tex->isCubemap || tex->numFaces != 1)
        return makeError(ErrorCode::Unsupported, "'{}': only 2D KTX2 textures are supported (no arrays, cube maps or 3D)",
                         name);

    ImageData img;
    img.name = std::move(name);
    img.format = PixelFormat::Gpu;
    img.srgb = ktxTexture2_GetTransferFunction_e(tex.get()) == KHR_DF_TRANSFER_SRGB;

    if (ktxTexture2_NeedsTranscoding(tex.get())) {
        const KTX_error_code terr = ktxTexture2_TranscodeBasis(tex.get(), transcodeTarget(options.compression), 0);
        if (terr != KTX_SUCCESS)
            return makeError(ErrorCode::ParseError, "'{}': Basis Universal transcode to {} failed: {}", img.name,
                             textureCompressionName(options.compression), ktxErrorString(terr));
        img.transcoded = true;
    }

    const auto format = static_cast<VkFormat>(tex->vkFormat);
    if (format == VK_FORMAT_UNDEFINED)
        return makeError(ErrorCode::Unsupported, "'{}': KTX2 file has no Vulkan format", img.name);
    img.vkFormat = static_cast<u32>(withColorSpace(format, false));
    img.hdr = isFloatFormat(format);
    img.width = tex->baseWidth;
    img.height = tex->baseHeight;

    // Copy the levels out, level 0 first, tightly packed (KTX2 rows have no padding).
    ktxTexture* base = ktxTexture(tex.get());
    const u32 levels = std::max(tex->numLevels, 1u);
    img.mips.reserve(levels);
    u64 total = 0;
    for (u32 level = 0; level < levels; ++level) {
        ImageMip mip;
        mip.offset = total;
        mip.size = ktxTexture_GetImageSize(base, level);
        mip.width = std::max(img.width >> level, 1u);
        mip.height = std::max(img.height >> level, 1u);
        total += mip.size;
        img.mips.push_back(mip);
    }
    img.pixels.resize(total);
    for (u32 level = 0; level < levels; ++level) {
        ktx_size_t offset = 0;
        const KTX_error_code oerr = ktxTexture_GetImageOffset(base, level, 0, 0, &offset);
        const ImageMip& mip = img.mips[level];
        if (oerr != KTX_SUCCESS || offset + mip.size > base->dataSize)
            return makeError(ErrorCode::ParseError, "'{}': bad KTX2 level {}", img.name, level);
        std::memcpy(img.pixels.data() + mip.offset, base->pData + offset, mip.size);
    }
    return img;
}

} // namespace iroha::assets
