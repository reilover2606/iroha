#include "iroha/render/bindless.hpp"

#include "iroha/core/log.hpp"

#include <algorithm>
#include <array>

namespace iroha {

u32 BindlessHeap::SlotAllocator::allocate() {
    if (!freeList.empty()) {
        const u32 i = freeList.back();
        freeList.pop_back();
        ++live;
        return i;
    }
    if (next >= capacity) return kInvalidBindlessIndex;
    ++live;
    return next++;
}

void BindlessHeap::SlotAllocator::release(u32 index) {
    if (index == kInvalidBindlessIndex || index >= next) return;
    freeList.push_back(index);
    --live;
}

Expected<void> BindlessHeap::init(VkDevice device, VkPhysicalDevice physicalDevice, BindlessCapacity requested) {
    device_ = device;

    VkPhysicalDeviceVulkan12Properties props12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &props12;
    vkGetPhysicalDeviceProperties2(physicalDevice, &props);

    capacity_.sampledImages = std::min({requested.sampledImages,
                                        props12.maxDescriptorSetUpdateAfterBindSampledImages,
                                        props12.maxPerStageDescriptorUpdateAfterBindSampledImages});
    capacity_.storageImages = std::min({requested.storageImages,
                                        props12.maxDescriptorSetUpdateAfterBindStorageImages,
                                        props12.maxPerStageDescriptorUpdateAfterBindStorageImages});
    capacity_.samplers = std::min({requested.samplers, props12.maxDescriptorSetUpdateAfterBindSamplers,
                                   props12.maxPerStageDescriptorUpdateAfterBindSamplers});
    // All three arrays count against the per-stage resource limit.
    const u64 perStage = props12.maxPerStageUpdateAfterBindResources;
    while (static_cast<u64>(capacity_.sampledImages) + capacity_.storageImages + capacity_.samplers > perStage &&
           capacity_.sampledImages > 1024) {
        capacity_.sampledImages /= 2;
    }
    sampled_.capacity = capacity_.sampledImages;
    storage_.capacity = capacity_.storageImages;
    samplers_.capacity = capacity_.samplers;

    const std::array<VkDescriptorSetLayoutBinding, 3> bindings{{
        {bindless::kSampledImageBinding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, capacity_.sampledImages,
         VK_SHADER_STAGE_ALL, nullptr},
        {bindless::kStorageImageBinding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, capacity_.storageImages,
         VK_SHADER_STAGE_ALL, nullptr},
        {bindless::kSamplerBinding, VK_DESCRIPTOR_TYPE_SAMPLER, capacity_.samplers, VK_SHADER_STAGE_ALL,
         nullptr},
    }};
    const VkDescriptorBindingFlags flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                           VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                           VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
    const std::array<VkDescriptorBindingFlags, 3> bindingFlags{flags, flags, flags};

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagsInfo.bindingCount = static_cast<u32>(bindingFlags.size());
    flagsInfo.pBindingFlags = bindingFlags.data();

    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.pNext = &flagsInfo;
    layoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layoutInfo.bindingCount = static_cast<u32>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    IROHA_VK_TRY(vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr, &layout_));

    const std::array<VkDescriptorPoolSize, 3> sizes{{
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, capacity_.sampledImages},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, capacity_.storageImages},
        {VK_DESCRIPTOR_TYPE_SAMPLER, capacity_.samplers},
    }};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = static_cast<u32>(sizes.size());
    poolInfo.pPoolSizes = sizes.data();
    IROHA_VK_TRY(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &pool_));

    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = pool_;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &layout_;
    IROHA_VK_TRY(vkAllocateDescriptorSets(device_, &allocInfo, &set_));

    VkPushConstantRange push{VK_SHADER_STAGE_ALL, 0, bindless::kPushConstantSize};
    VkPipelineLayoutCreateInfo plInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &layout_;
    plInfo.pushConstantRangeCount = 1;
    plInfo.pPushConstantRanges = &push;
    IROHA_VK_TRY(vkCreatePipelineLayout(device_, &plInfo, nullptr, &pipelineLayout_));

    log::info("Bindless heap: {} sampled images, {} storage images, {} samplers", capacity_.sampledImages,
              capacity_.storageImages, capacity_.samplers);
    return {};
}

void BindlessHeap::destroy() {
    if (!device_) return;
    if (pipelineLayout_) vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
    if (pool_) vkDestroyDescriptorPool(device_, pool_, nullptr);
    if (layout_) vkDestroyDescriptorSetLayout(device_, layout_, nullptr);
    pipelineLayout_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
    set_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

void BindlessHeap::write(u32 binding, u32 index, VkDescriptorType type, const VkDescriptorImageInfo& info) {
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = set_;
    w.dstBinding = binding;
    w.dstArrayElement = index;
    w.descriptorCount = 1;
    w.descriptorType = type;
    w.pImageInfo = &info;
    vkUpdateDescriptorSets(device_, 1, &w, 0, nullptr);
}

BindlessIndex BindlessHeap::addSampledImage(VkImageView view, VkImageLayout layout) {
    std::lock_guard lock(mutex_);
    const u32 i = sampled_.allocate();
    if (i == kInvalidBindlessIndex) {
        log::error("Bindless heap: out of sampled-image slots ({})", sampled_.capacity);
        return i;
    }
    write(bindless::kSampledImageBinding, i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, {VK_NULL_HANDLE, view, layout});
    return i;
}

void BindlessHeap::updateSampledImage(BindlessIndex index, VkImageView view, VkImageLayout layout) {
    std::lock_guard lock(mutex_);
    write(bindless::kSampledImageBinding, index, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, {VK_NULL_HANDLE, view, layout});
}

BindlessIndex BindlessHeap::addStorageImage(VkImageView view) {
    std::lock_guard lock(mutex_);
    const u32 i = storage_.allocate();
    if (i == kInvalidBindlessIndex) {
        log::error("Bindless heap: out of storage-image slots ({})", storage_.capacity);
        return i;
    }
    write(bindless::kStorageImageBinding, i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
          {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL});
    return i;
}

BindlessIndex BindlessHeap::addSampler(VkSampler sampler) {
    std::lock_guard lock(mutex_);
    const u32 i = samplers_.allocate();
    if (i == kInvalidBindlessIndex) {
        log::error("Bindless heap: out of sampler slots ({})", samplers_.capacity);
        return i;
    }
    write(bindless::kSamplerBinding, i, VK_DESCRIPTOR_TYPE_SAMPLER,
          {sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
    return i;
}

void BindlessHeap::releaseSampledImage(BindlessIndex index) {
    std::lock_guard lock(mutex_);
    sampled_.release(index);
}
void BindlessHeap::releaseStorageImage(BindlessIndex index) {
    std::lock_guard lock(mutex_);
    storage_.release(index);
}
void BindlessHeap::releaseSampler(BindlessIndex index) {
    std::lock_guard lock(mutex_);
    samplers_.release(index);
}

BindlessCapacity BindlessHeap::used() const {
    std::lock_guard lock(mutex_);
    return {sampled_.live, storage_.live, samplers_.live};
}

void BindlessHeap::bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint) const {
    vkCmdBindDescriptorSets(cmd, bindPoint, pipelineLayout_, 0, 1, &set_, 0, nullptr);
}

} // namespace iroha
