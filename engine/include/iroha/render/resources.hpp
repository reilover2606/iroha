#pragma once

/// @file resources.hpp
/// @brief GPU buffers, images and samplers.
///
/// Resources are plain value types created and destroyed through the Device:
///
/// @code
/// auto buf = device.createBuffer({.size = 1024, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
///                                 .memory = MemoryUsage::CpuToGpu, .debugName = "particles"});
/// std::memcpy(buf->mapped, data, 1024);   // host-visible buffers stay mapped
/// shaderParams.particles = buf->address;  // bindless: pass the device address
/// device.destroyBuffer(*buf);             // deferred until the GPU is done with it
/// @endcode

#include "iroha/core/types.hpp"
#include "iroha/render/vulkan.hpp"

#include <vk_mem_alloc.h>

namespace iroha {

/// @brief Bindless descriptor slot. Shaders index the global arrays with it.
using BindlessIndex = u32;
inline constexpr BindlessIndex kInvalidBindlessIndex = 0xFFFFFFFFu;

enum class MemoryUsage : u8 {
    GpuOnly,  ///< device-local; fill it with Device::uploadBuffer
    CpuToGpu, ///< host-visible and persistently mapped; for per-frame constants and streaming
    GpuToCpu, ///< host-visible, cached and mapped; for readbacks
};

struct BufferDesc {
    u64 size = 0;
    /// Usage flags. TRANSFER_DST and SHADER_DEVICE_ADDRESS are always added.
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    MemoryUsage memory = MemoryUsage::GpuOnly;
    const char* debugName = nullptr;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    u64 size = 0;
    VkDeviceAddress address = 0; ///< 64-bit device address for shaders (buffer device address)
    void* mapped = nullptr;      ///< non-null for CpuToGpu / GpuToCpu
    u64 id = 0;                  ///< unique for the Device's lifetime (render graph state key)

    [[nodiscard]] bool valid() const { return buffer != VK_NULL_HANDLE; }
};

enum class ImageDimension : u8 { Tex2D, Tex3D, Cube };

struct ImageDesc {
    ImageDimension dimension = ImageDimension::Tex2D;
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    u32 width = 1;
    u32 height = 1;
    u32 depth = 1;       ///< Tex3D only
    u32 mipLevels = 1;   ///< 0 = full mip chain
    u32 arrayLayers = 1; ///< 6 per cube
    /// Usage flags. SAMPLED usage gets a bindless sampled slot; STORAGE gets a storage slot.
    /// With more than one mip and TRANSFER_DST, TRANSFER_SRC is added for mip generation.
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const char* debugName = nullptr;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;        ///< all mips / layers
    VkImageView storageView = VK_NULL_HANDLE; ///< mip 0, used by the storage descriptor
    /// Mip 0 of every layer as a 2D array, for layered rendering (images with attachment
    /// usage and more than one layer, e.g. cube shadow maps). The render graph renders to
    /// it with all layers; shaders pick the layer (SV_RenderTargetArrayIndex).
    VkImageView attachmentView = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent3D extent{0, 0, 0};
    u32 mipLevels = 1;
    u32 arrayLayers = 1;
    ImageDimension dimension = ImageDimension::Tex2D;
    VkImageUsageFlags usage = 0;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    BindlessIndex sampledIndex = kInvalidBindlessIndex; ///< valid if usage has SAMPLED
    BindlessIndex storageIndex = kInvalidBindlessIndex; ///< valid if usage has STORAGE
    u64 id = 0;                                         ///< unique for the Device's lifetime

    [[nodiscard]] bool valid() const { return image != VK_NULL_HANDLE; }
};

/// @brief How an extra image view (Device::createImageView) is registered in the bindless heap.
enum class ImageViewUsage : u8 {
    Sampled, ///< the image's default view type, layout SHADER_READ_ONLY_OPTIMAL
    Storage, ///< 2D array for cubes and arrays (2D / 3D otherwise), layout GENERAL
};

struct ImageViewDesc {
    u32 baseMip = 0;
    u32 mipCount = 1;
    ImageViewUsage usage = ImageViewUsage::Storage;
    const char* debugName = nullptr;
};

/// @brief A view of some mips (all layers) of an image, with its own bindless slot.
struct ImageView {
    VkImageView view = VK_NULL_HANDLE;
    BindlessIndex index = kInvalidBindlessIndex; ///< sampled or storage slot, per the usage
    ImageViewUsage usage = ImageViewUsage::Storage;

    [[nodiscard]] bool valid() const { return view != VK_NULL_HANDLE; }
};

struct SamplerDesc {
    VkFilter magFilter = VK_FILTER_LINEAR;
    VkFilter minFilter = VK_FILTER_LINEAR;
    VkSamplerMipmapMode mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    VkSamplerAddressMode addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkSamplerAddressMode addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkSamplerAddressMode addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    f32 maxAnisotropy = 16.f; ///< <= 1 disables anisotropic filtering
    bool compareEnable = false;
    VkCompareOp compareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
    /// Min / max reduction (for Hi-Z), or weighted average (default).
    VkSamplerReductionMode reduction = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
    VkBorderColor borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    const char* debugName = nullptr;

    /// Same wrap mode on every axis.
    static SamplerDesc withAddressMode(VkSamplerAddressMode mode) {
        SamplerDesc d;
        d.addressModeU = d.addressModeV = d.addressModeW = mode;
        return d;
    }
    bool operator==(const SamplerDesc& o) const {
        return magFilter == o.magFilter && minFilter == o.minFilter && mipmapMode == o.mipmapMode &&
               addressModeU == o.addressModeU && addressModeV == o.addressModeV && addressModeW == o.addressModeW &&
               maxAnisotropy == o.maxAnisotropy && compareEnable == o.compareEnable && compareOp == o.compareOp &&
               reduction == o.reduction && borderColor == o.borderColor;
    }
};

struct Sampler {
    VkSampler sampler = VK_NULL_HANDLE;
    BindlessIndex index = kInvalidBindlessIndex;

    [[nodiscard]] bool valid() const { return sampler != VK_NULL_HANDLE; }
};

/// @brief The samplers every renderer registers first, in this order (matches
/// SAMPLER_* constants in shaders/iroha/bindless.slang).
enum class DefaultSampler : BindlessIndex {
    LinearRepeat = 0,
    LinearClamp = 1,
    NearestRepeat = 2,
    NearestClamp = 3,
};

[[nodiscard]] bool isDepthFormat(VkFormat format);
[[nodiscard]] bool hasStencil(VkFormat format);
[[nodiscard]] u32 fullMipCount(u32 width, u32 height, u32 depth = 1);

/// @brief The sRGB (`srgb` true) or UNORM twin of a color format: 8-bit RGBA / BGRA / RGB,
/// BC1-3, BC7, ETC2 and every ASTC block size. Formats without a twin come back unchanged.
[[nodiscard]] VkFormat withColorSpace(VkFormat format, bool srgb);

/// @brief True for BCn, ETC2 / EAC and ASTC (LDR and HDR) formats.
[[nodiscard]] bool isBlockCompressed(VkFormat format);

} // namespace iroha
