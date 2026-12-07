#include "iroha/render/resources.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/vulkan.hpp"

#include <algorithm>
#include <bit>
#include <utility>

namespace iroha {

std::string_view toString(VkResult r) {
    switch (r) {
#define IROHA_CASE(x) case x: return #x
        IROHA_CASE(VK_SUCCESS);
        IROHA_CASE(VK_NOT_READY);
        IROHA_CASE(VK_TIMEOUT);
        IROHA_CASE(VK_EVENT_SET);
        IROHA_CASE(VK_EVENT_RESET);
        IROHA_CASE(VK_INCOMPLETE);
        IROHA_CASE(VK_SUBOPTIMAL_KHR);
        IROHA_CASE(VK_ERROR_OUT_OF_HOST_MEMORY);
        IROHA_CASE(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        IROHA_CASE(VK_ERROR_INITIALIZATION_FAILED);
        IROHA_CASE(VK_ERROR_DEVICE_LOST);
        IROHA_CASE(VK_ERROR_MEMORY_MAP_FAILED);
        IROHA_CASE(VK_ERROR_LAYER_NOT_PRESENT);
        IROHA_CASE(VK_ERROR_EXTENSION_NOT_PRESENT);
        IROHA_CASE(VK_ERROR_FEATURE_NOT_PRESENT);
        IROHA_CASE(VK_ERROR_INCOMPATIBLE_DRIVER);
        IROHA_CASE(VK_ERROR_TOO_MANY_OBJECTS);
        IROHA_CASE(VK_ERROR_FORMAT_NOT_SUPPORTED);
        IROHA_CASE(VK_ERROR_FRAGMENTED_POOL);
        IROHA_CASE(VK_ERROR_OUT_OF_POOL_MEMORY);
        IROHA_CASE(VK_ERROR_SURFACE_LOST_KHR);
        IROHA_CASE(VK_ERROR_NATIVE_WINDOW_IN_USE_KHR);
        IROHA_CASE(VK_ERROR_OUT_OF_DATE_KHR);
        IROHA_CASE(VK_ERROR_VALIDATION_FAILED_EXT);
#undef IROHA_CASE
    default: return "VK_ERROR_<unknown>";
    }
}

bool isDepthFormat(VkFormat f) {
    switch (f) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return true;
    default: return false;
    }
}

bool hasStencil(VkFormat f) {
    return f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT;
}

u32 fullMipCount(u32 width, u32 height, u32 depth) {
    const u32 m = std::max({width, height, depth, 1u});
    return static_cast<u32>(std::bit_width(m));
}

VkFormat withColorSpace(VkFormat format, bool srgb) {
    static constexpr std::pair<VkFormat, VkFormat> kPairs[] = {
        {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB},
        {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB},
        {VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8_SRGB},
        {VK_FORMAT_B8G8R8_UNORM, VK_FORMAT_B8G8R8_SRGB},
        {VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_BC1_RGB_SRGB_BLOCK},
        {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_SRGB_BLOCK},
        {VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC2_SRGB_BLOCK},
        {VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC3_SRGB_BLOCK},
        {VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_BC7_SRGB_BLOCK},
        {VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK},
        {VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK, VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK},
        {VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK, VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK},
    };
    for (const auto& [unorm, s] : kPairs) {
        if (format == unorm || format == s) return srgb ? s : unorm;
    }
    // ASTC LDR formats come in UNORM / SRGB pairs from 4x4 to 12x12.
    const auto v = static_cast<i32>(format);
    if (v >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && v <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK) {
        const i32 unorm = v - ((v - VK_FORMAT_ASTC_4x4_UNORM_BLOCK) % 2);
        return static_cast<VkFormat>(srgb ? unorm + 1 : unorm);
    }
    return format;
}

bool isBlockCompressed(VkFormat format) {
    const auto v = static_cast<i64>(format);
    return (v >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && v <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK) ||
           (v >= VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK && v <= VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK);
}

BlendState BlendState::premultipliedAlpha() {
    BlendState b;
    b.enable = true;
    b.srcColor = VK_BLEND_FACTOR_ONE;
    b.dstColor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    b.srcAlpha = VK_BLEND_FACTOR_ONE;
    b.dstAlpha = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    return b;
}

BlendState BlendState::alphaBlend() {
    BlendState b;
    b.enable = true;
    b.srcColor = VK_BLEND_FACTOR_SRC_ALPHA;
    b.dstColor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    b.srcAlpha = VK_BLEND_FACTOR_ONE;
    b.dstAlpha = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    return b;
}

BlendState BlendState::additive() {
    BlendState b;
    b.enable = true;
    b.srcColor = VK_BLEND_FACTOR_ONE;
    b.dstColor = VK_BLEND_FACTOR_ONE;
    b.srcAlpha = VK_BLEND_FACTOR_ONE;
    b.dstAlpha = VK_BLEND_FACTOR_ONE;
    return b;
}

} // namespace iroha
