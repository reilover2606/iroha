#pragma once

/// @file bindless.hpp
/// @brief The global bindless descriptor heap.
///
/// One descriptor set, bound once per command buffer at set 0, holds three
/// update-after-bind, partially-bound arrays:
///
/// | Binding | Type           | Slang declaration (shaders/iroha/bindless.slang)            |
/// |---------|----------------|-------------------------------------------------------------|
/// | 0       | SAMPLED_IMAGE  | gTextures2D[], gTextures2DArray[], gTexturesCube[], gTextures3D[] |
/// | 1       | STORAGE_IMAGE  | gStorage2D[], gStorage2DArray[], gStorage3D[]                |
/// | 2       | SAMPLER        | gSamplers[]                                                 |
///
/// Buffers are not in the heap. Shaders read them through 64-bit device addresses.
///
/// Every pipeline uses the same pipeline layout: this set plus a 128-byte push-constant
/// range visible to all stages. Any pipeline can therefore be bound without rebinding
/// descriptors.
///
/// Slots are allocated when a resource is created and returned through the deletion
/// queue when it is destroyed. A slot is never reused while a frame in flight might
/// still read it.

#include "iroha/core/types.hpp"
#include "iroha/render/resources.hpp"
#include "iroha/render/vulkan.hpp"

#include <mutex>
#include <vector>

namespace iroha {

namespace bindless {
inline constexpr u32 kSampledImageBinding = 0;
inline constexpr u32 kStorageImageBinding = 1;
inline constexpr u32 kSamplerBinding = 2;
/// Size of the push-constant block shared by every pipeline.
inline constexpr u32 kPushConstantSize = 128;
} // namespace bindless

struct BindlessCapacity {
    u32 sampledImages = 0;
    u32 storageImages = 0;
    u32 samplers = 0;
};

class BindlessHeap {
public:
    BindlessHeap() = default;
    BindlessHeap(const BindlessHeap&) = delete;
    BindlessHeap& operator=(const BindlessHeap&) = delete;

    /// @brief Create the layout, pool and set. Capacities are clamped to device limits.
    Expected<void> init(VkDevice device, VkPhysicalDevice physicalDevice, BindlessCapacity requested);
    void destroy();

    BindlessIndex addSampledImage(VkImageView view, VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    BindlessIndex addStorageImage(VkImageView view);
    BindlessIndex addSampler(VkSampler sampler);

    /// @brief Point an existing slot at a different view (e.g. a texture streamed in).
    void updateSampledImage(BindlessIndex index, VkImageView view,
                            VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    /// Return slots to the free lists. Call these only when the GPU can no longer use
    /// the slot (the Device does this through the deletion queue).
    void releaseSampledImage(BindlessIndex index);
    void releaseStorageImage(BindlessIndex index);
    void releaseSampler(BindlessIndex index);

    [[nodiscard]] VkDescriptorSetLayout setLayout() const { return layout_; }
    [[nodiscard]] VkDescriptorSet set() const { return set_; }
    [[nodiscard]] VkPipelineLayout pipelineLayout() const { return pipelineLayout_; }
    [[nodiscard]] const BindlessCapacity& capacity() const { return capacity_; }

    /// @brief Slots currently in use, per array.
    [[nodiscard]] BindlessCapacity used() const;

    /// @brief Bind the heap at set 0 for `bindPoint`.
    void bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint) const;

private:
    struct SlotAllocator {
        u32 capacity = 0;
        u32 next = 0;
        u32 live = 0;
        std::vector<u32> freeList;
        u32 allocate();
        void release(u32 index);
    };
    void write(u32 binding, u32 index, VkDescriptorType type, const VkDescriptorImageInfo& info);

    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    BindlessCapacity capacity_;
    mutable std::mutex mutex_;
    SlotAllocator sampled_, storage_, samplers_;
};

} // namespace iroha
