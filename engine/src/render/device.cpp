#include "iroha/render/device.hpp"

#include "iroha/core/log.hpp"
#include "iroha/core/time.hpp"
#include "iroha/platform/window.hpp"

#include <SDL3/SDL_vulkan.h>
#include <VkBootstrap.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace iroha {

namespace {

const char* deviceTypeName(VkPhysicalDeviceType t) {
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
    }
}

} // namespace

VKAPI_ATTR VkBool32 VKAPI_CALL Device::debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                     VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                                     const VkDebugUtilsMessengerCallbackDataEXT* data,
                                                     void* user) {
    const char* msg = data && data->pMessage ? data->pMessage : "";
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        if (auto* self = static_cast<Device*>(user)) self->validationErrors_.fetch_add(1);
        log::error("[vulkan] {}", msg);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        log::warn("[vulkan] {}", msg);
    } else {
        log::trace("[vulkan] {}", msg);
    }
    return VK_FALSE;
}

Expected<std::unique_ptr<Device>> Device::create(const DeviceConfig& config, Window& window) {
    std::unique_ptr<Device> device(new Device());
    if (auto r = device->init(config, window); !r) return Unexpected(r.error());
    return device;
}

Expected<void> Device::init(const DeviceConfig& config, Window& window) {
    IROHA_VK_TRY(volkInitialize());

    auto sysInfo = vkb::SystemInfo::get_system_info(vkGetInstanceProcAddr);
    if (!sysInfo) return makeError(ErrorCode::Unsupported, "Vulkan loader: {}", sysInfo.error().message());

    bool validation = config.validation;
    if (validation && !sysInfo->validation_layers_available) {
        log::warn("Validation requested but VK_LAYER_KHRONOS_validation is not installed");
        validation = false;
    }
    const bool debugUtils = sysInfo->debug_utils_available;

    // -- Instance ------------------------------------------------------------
    vkb::InstanceBuilder ib(vkGetInstanceProcAddr);
    ib.set_app_name(config.applicationName.c_str())
        .set_engine_name("iroha")
        .require_api_version(1, 3, 0);

    Uint32 sdlExtCount = 0;
    const char* const* sdlExts = SDL_Vulkan_GetInstanceExtensions(&sdlExtCount);
    if (!sdlExts) return makeError(ErrorCode::PlatformError, "SDL_Vulkan_GetInstanceExtensions: {}", SDL_GetError());
    for (Uint32 i = 0; i < sdlExtCount; ++i) ib.enable_extension(sdlExts[i]);

    if (debugUtils) ib.enable_extension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    // HDR color spaces (HDR10, scRGB) for the swapchain; without it only sRGB is offered.
    const bool swapchainColorSpace = sysInfo->is_extension_available(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    if (swapchainColorSpace) ib.enable_extension(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    if (validation) {
        ib.request_validation_layers(true)
            .set_debug_callback(&Device::debugCallback)
            .set_debug_callback_user_data_pointer(this)
            .set_debug_messenger_severity(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                          VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
            .set_debug_messenger_type(VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                      VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                      VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT);
    }

    auto inst = ib.build();
    if (!inst) return makeError(ErrorCode::Unsupported, "Vulkan instance: {}", inst.error().message());
    instance_ = inst->instance;
    messenger_ = inst->debug_messenger;
    volkLoadInstance(instance_);

    // -- Surface ---------------------------------------------------------------
    if (!SDL_Vulkan_CreateSurface(static_cast<SDL_Window*>(window.nativeHandle()), instance_, nullptr, &surface_)) {
        return makeError(ErrorCode::PlatformError, "SDL_Vulkan_CreateSurface: {}", SDL_GetError());
    }

    // -- Physical device -------------------------------------------------------
    VkPhysicalDeviceFeatures core{};
    core.samplerAnisotropy = VK_TRUE;
    core.multiDrawIndirect = VK_TRUE;
    core.drawIndirectFirstInstance = VK_TRUE;
    core.fragmentStoresAndAtomics = VK_TRUE;
    core.independentBlend = VK_TRUE; // blended surfaces leave the velocity target unwritten
    core.imageCubeArray = VK_TRUE;
    core.depthClamp = VK_TRUE;
    core.shaderInt64 = VK_TRUE; // buffer device addresses in shaders
    core.shaderStorageImageReadWithoutFormat = VK_TRUE;
    core.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    core.shaderImageGatherExtended = VK_TRUE;

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.shaderDrawParameters = VK_TRUE;

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.descriptorIndexing = VK_TRUE;
    f12.runtimeDescriptorArray = VK_TRUE;
    f12.descriptorBindingPartiallyBound = VK_TRUE;
    f12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    f12.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
    f12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
    f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    f12.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
    f12.bufferDeviceAddress = VK_TRUE;
    f12.timelineSemaphore = VK_TRUE;
    f12.scalarBlockLayout = VK_TRUE;
    f12.drawIndirectCount = VK_TRUE;
    f12.samplerFilterMinmax = VK_TRUE;
    f12.hostQueryReset = VK_TRUE;
    f12.shaderOutputLayer = VK_TRUE; // layered rendering: cube shadow maps in one pass

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    f13.maintenance4 = VK_TRUE;
    f13.shaderDemoteToHelperInvocation = VK_TRUE; // Slang lowers `discard` to OpDemoteToHelperInvocation

    vkb::PhysicalDeviceSelector selector(*inst);
    selector.set_surface(surface_)
        .set_minimum_version(1, 3)
        .set_required_features(core)
        .set_required_features_11(f11)
        .set_required_features_12(f12)
        .set_required_features_13(f13)
        .prefer_gpu_device_type(config.preferDiscreteGpu ? vkb::PreferredDeviceType::discrete
                                                         : vkb::PreferredDeviceType::integrated)
        .allow_any_gpu_device_type(true);

    auto phys = selector.select();
    if (!phys) {
        return makeError(ErrorCode::Unsupported, "No Vulkan 1.3 GPU with the required features: {}",
                         phys.error().message());
    }
    const bool memoryBudget = phys->enable_extension_if_present(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const bool hdrMetadata = phys->enable_extension_if_present(VK_EXT_HDR_METADATA_EXTENSION_NAME);
    // Compressed texture families: optional, each enabled on its own when the GPU has it.
    VkPhysicalDeviceFeatures bc{}, astc{}, etc2{};
    bc.textureCompressionBC = VK_TRUE;
    astc.textureCompressionASTC_LDR = VK_TRUE;
    etc2.textureCompressionETC2 = VK_TRUE;
    info_.textureCompressionBC = phys->enable_features_if_present(bc);
    info_.textureCompressionASTC = phys->enable_features_if_present(astc);
    info_.textureCompressionETC2 = phys->enable_features_if_present(etc2);
    VkPhysicalDeviceFeatures statistics{};
    statistics.pipelineStatisticsQuery = VK_TRUE;
    info_.pipelineStatistics = phys->enable_features_if_present(statistics);

    VkPhysicalDeviceFeatures sparse{};
    sparse.sparseBinding = VK_TRUE;
    sparse.sparseResidencyBuffer = VK_TRUE;
    info_.sparseBuffers = phys->enable_features_if_present(sparse);

    // Ray queries (ray-traced global illumination): optional, all or nothing.
    if (config.rayTracing) {
        VkPhysicalDeviceAccelerationStructureFeaturesKHR as{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        as.accelerationStructure = VK_TRUE;
        VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        rq.rayQuery = VK_TRUE;
        info_.rayQuery = phys->enable_extensions_if_present(std::vector<const char*>{
                             VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
                             VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_QUERY_EXTENSION_NAME}) &&
                         phys->enable_extension_features_if_present(as) &&
                         phys->enable_extension_features_if_present(rq);
    }

    // -- Logical device ----------------------------------------------------------
    vkb::DeviceBuilder db(*phys);
    auto dev = db.build();
    if (!dev) return makeError(ErrorCode::VulkanError, "Vulkan device: {}", dev.error().message());

    physicalDevice_ = dev->physical_device.physical_device;
    device_ = dev->device;
    volkLoadDevice(device_);

    auto q = dev->get_queue(vkb::QueueType::graphics);
    auto qi = dev->get_queue_index(vkb::QueueType::graphics);
    if (!q || !qi) return makeError(ErrorCode::Unsupported, "No graphics queue");
    graphicsQueue_ = *q;
    graphicsFamily_ = *qi;

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physicalDevice_, &props);
    info_.name = props.deviceName;
    info_.vendorId = props.vendorID;
    info_.deviceId = props.deviceID;
    info_.apiVersion = props.apiVersion;
    info_.driverVersion = props.driverVersion;
    info_.type = props.deviceType;
    info_.limits = props.limits;
    info_.debugUtils = debugUtils && vkSetDebugUtilsObjectNameEXT != nullptr;
    info_.memoryBudget = memoryBudget;
    info_.swapchainColorSpace = swapchainColorSpace;
    info_.hdrMetadata = hdrMetadata && vkSetHdrMetadataEXT != nullptr;

    {
        VkPhysicalDeviceMaintenance4Properties m4{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props2.pNext = &m4;
        vkGetPhysicalDeviceProperties2(physicalDevice_, &props2);
        info_.maxBufferSize = m4.maxBufferSize;
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memory);
        for (u32 i = 0; i < memory.memoryHeapCount; ++i) {
            if (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) info_.deviceMemory = std::max<u64>(info_.deviceMemory, memory.memoryHeaps[i].size);
        }
        u32 families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &families, nullptr);
        std::vector<VkQueueFamilyProperties> family(families);
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &families, family.data());
        if (!(family[graphicsFamily_].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT)) info_.sparseBuffers = false;
    }
    if (info_.rayQuery) {
        VkPhysicalDeviceAccelerationStructurePropertiesKHR as{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props2.pNext = &as;
        vkGetPhysicalDeviceProperties2(physicalDevice_, &props2);
        info_.accelerationScratchAlignment = std::max(as.minAccelerationStructureScratchOffsetAlignment, 1u);
    }

    log::info("GPU: {} ({}, Vulkan {}.{}.{}){}{}", info_.name, deviceTypeName(info_.type),
              VK_API_VERSION_MAJOR(info_.apiVersion), VK_API_VERSION_MINOR(info_.apiVersion),
              VK_API_VERSION_PATCH(info_.apiVersion), info_.rayQuery ? ", ray queries" : "",
              validation ? ", validation on" : "");

    // -- Memory allocator ------------------------------------------------------------
    VmaVulkanFunctions vmaFns{};
    vmaFns.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vmaFns.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo ai{};
    ai.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    if (memoryBudget) ai.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    ai.physicalDevice = physicalDevice_;
    ai.device = device_;
    ai.instance = instance_;
    ai.vulkanApiVersion = VK_API_VERSION_1_3;
    // (Instead of 256 MiB: a block stays as long as anything at all is in it.)
    ai.preferredLargeHeapBlockSize = 64ull << 20;
    ai.pVulkanFunctions = &vmaFns;
    IROHA_VK_TRY(vmaCreateAllocator(&ai, &allocator_));

    // -- Frame timeline ----------------------------------------------------------------
    VkSemaphoreTypeCreateInfo typeInfo{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    typeInfo.initialValue = 0;
    VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    semInfo.pNext = &typeInfo;
    IROHA_VK_TRY(vkCreateSemaphore(device_, &semInfo, nullptr, &timeline_));
    setDebugName(VK_OBJECT_TYPE_SEMAPHORE, reinterpret_cast<u64>(timeline_), "frame timeline");
    IROHA_VK_TRY(vkCreateSemaphore(device_, &semInfo, nullptr, &sparseTimeline_));
    setDebugName(VK_OBJECT_TYPE_SEMAPHORE, reinterpret_cast<u64>(sparseTimeline_), "sparse binds");

    // -- Upload context ------------------------------------------------------------------
    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = graphicsFamily_;
    IROHA_VK_TRY(vkCreateCommandPool(device_, &poolInfo, nullptr, &uploadPool_));
    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    IROHA_VK_TRY(vkCreateFence(device_, &fenceInfo, nullptr, &uploadFence_));

    // -- Bindless heap ---------------------------------------------------------------------
    if (auto r = bindless_.init(device_, physicalDevice_, config.bindless); !r) return r;

    return {};
}

Device::~Device() {
    if (device_) {
        vkDeviceWaitIdle(device_);
        (void)takeUploads(); // never submitted
        destroyBuffer(staging_);
        deletionQueue_.flush();
        if (uploadFence_) vkDestroyFence(device_, uploadFence_, nullptr);
        if (uploadPool_) vkDestroyCommandPool(device_, uploadPool_, nullptr);
        if (timeline_) vkDestroySemaphore(device_, timeline_, nullptr);
        if (sparseTimeline_) vkDestroySemaphore(device_, sparseTimeline_, nullptr);
        bindless_.destroy();
        if (allocator_) vmaDestroyAllocator(allocator_);
        vkDestroyDevice(device_, nullptr);
    }
    if (instance_) {
        if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
        if (messenger_) vkb::destroy_debug_utils_messenger(instance_, messenger_);
        vkDestroyInstance(instance_, nullptr);
    }
}

// -- Buffers -----------------------------------------------------------------------------

Expected<Buffer> Device::createBuffer(const BufferDesc& desc) {
    if (desc.size == 0) return makeError(ErrorCode::InvalidArgument, "createBuffer: size is 0");

    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = desc.size;
    bi.usage = desc.usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    switch (desc.memory) {
    case MemoryUsage::GpuOnly: ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE; break;
    case MemoryUsage::CpuToGpu:
        ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        break;
    case MemoryUsage::GpuToCpu:
        ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        break;
    }

    Buffer buf;
    VmaAllocationInfo info{};
    IROHA_VK_TRY(vmaCreateBuffer(allocator_, &bi, &ai, &buf.buffer, &buf.allocation, &info));
    buf.size = desc.size;
    buf.mapped = info.pMappedData;
    buf.id = nextResourceId_.fetch_add(1);

    VkBufferDeviceAddressInfo addrInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addrInfo.buffer = buf.buffer;
    buf.address = vkGetBufferDeviceAddress(device_, &addrInfo);

    if (desc.debugName) {
        setDebugName(VK_OBJECT_TYPE_BUFFER, reinterpret_cast<u64>(buf.buffer), desc.debugName);
        vmaSetAllocationName(allocator_, buf.allocation, desc.debugName);
    }
    return buf;
}

void Device::destroyBuffer(Buffer& buffer) {
    if (!buffer.valid()) return;
    std::erase_if(sparseBinds_, [&](const SparseBind& b) { return b.buffer == buffer.buffer; });
    defer([alloc = allocator_, b = buffer.buffer, a = buffer.allocation] { vmaDestroyBuffer(alloc, b, a); });
    buffer = Buffer{};
}

// -- Sparse buffers ----------------------------------------------------------------------

Expected<Buffer> Device::createSparseBuffer(const BufferDesc& desc, u64 blockSize) {
    if (!info_.sparseBuffers) return makeError(ErrorCode::Unsupported, "createSparseBuffer: the GPU has none");
    if (desc.size == 0 || desc.size % blockSize != 0) return makeError(ErrorCode::InvalidArgument, "createSparseBuffer: not whole blocks");
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
    bi.size = desc.size;
    bi.usage = desc.usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    Buffer buf;
    IROHA_VK_TRY(vkCreateBuffer(device_, &bi, nullptr, &buf.buffer));
    VkMemoryRequirements need{};
    vkGetBufferMemoryRequirements(device_, buf.buffer, &need);
    if (blockSize % need.alignment != 0) {
        vkDestroyBuffer(device_, buf.buffer, nullptr);
        return makeError(ErrorCode::Unsupported, "createSparseBuffer: the GPU binds in steps of {} bytes", need.alignment);
    }
    buf.size = desc.size;
    buf.id = nextResourceId_.fetch_add(1);
    VkBufferDeviceAddressInfo addrInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addrInfo.buffer = buf.buffer;
    buf.address = vkGetBufferDeviceAddress(device_, &addrInfo);
    if (desc.debugName) setDebugName(VK_OBJECT_TYPE_BUFFER, reinterpret_cast<u64>(buf.buffer), desc.debugName);
    return buf;
}

Expected<VmaAllocation> Device::bindSparseMemory(const Buffer& buffer, u64 offset, u64 size) {
    const f64 t0 = monotonicSeconds();
    VkMemoryRequirements need{};
    vkGetBufferMemoryRequirements(device_, buffer.buffer, &need);
    need.size = size;
    VmaAllocationCreateInfo ai{};
    // Of its own, so that freeing it gives it back to the system at once.
    ai.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    ai.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VmaAllocation memory = nullptr;
    VmaAllocationInfo info{};
    IROHA_VK_TRY(vmaAllocateMemory(allocator_, &need, &ai, &memory, &info));
    vmaSetAllocationName(allocator_, memory, "sparse block");
    // A range unbound since the last submission: binds of one submission have no order.
    std::erase_if(sparseBinds_, [&](const SparseBind& b) { return b.buffer == buffer.buffer && b.bind.resourceOffset == offset; });
    sparseBinds_.push_back({buffer.buffer, {offset, size, info.deviceMemory, info.offset, 0}});
    ++uploadStats_.sparseBinds;
    uploadStats_.sparseBindMs += (monotonicSeconds() - t0) * 1000.0;
    return memory;
}

void Device::unbindSparseMemory(const Buffer& buffer, u64 offset, u64 size, VmaAllocation& memory) {
    std::erase_if(sparseBinds_, [&](const SparseBind& b) { return b.buffer == buffer.buffer && b.bind.resourceOffset == offset; });
    sparseBinds_.push_back({buffer.buffer, {offset, size, VK_NULL_HANDLE, 0, 0}});
    ++uploadStats_.sparseBinds;
    freeSparseMemory(memory);
}

void Device::freeSparseMemory(VmaAllocation& memory) {
    if (memory) defer([alloc = allocator_, m = memory] { vmaFreeMemory(alloc, m); });
    memory = nullptr;
}

VkSemaphoreSubmitInfo Device::submitSparseBinds() {
    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    if (sparseBinds_.empty()) return wait;
    const f64 t0 = monotonicSeconds();
    std::ranges::stable_sort(sparseBinds_, std::ranges::less{}, &SparseBind::buffer);
    std::vector<VkSparseMemoryBind> binds;
    binds.reserve(sparseBinds_.size()); // pointed into
    std::vector<VkSparseBufferMemoryBindInfo> buffers;
    for (const SparseBind& b : sparseBinds_) {
        binds.push_back(b.bind);
        if (buffers.empty() || buffers.back().buffer != b.buffer) buffers.push_back({b.buffer, 0, &binds.back()});
        ++buffers.back().bindCount;
    }
    const u64 value = sparseValue_ + 1;
    VkTimelineSemaphoreSubmitInfo values{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    values.signalSemaphoreValueCount = 1;
    values.pSignalSemaphoreValues = &value;
    VkBindSparseInfo si{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    si.pNext = &values;
    si.bufferBindCount = static_cast<u32>(buffers.size());
    si.pBufferBinds = buffers.data();
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &sparseTimeline_;
    const VkResult r = vkQueueBindSparse(graphicsQueue_, 1, &si, VK_NULL_HANDLE);
    sparseBinds_.clear();
    uploadStats_.sparseBindMs += (monotonicSeconds() - t0) * 1000.0;
    if (r != VK_SUCCESS) {
        log::error("vkQueueBindSparse: {}", static_cast<i32>(r));
        return wait;
    }
    sparseValue_ = value;
    wait.semaphore = sparseTimeline_;
    wait.value = value;
    wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    return wait;
}

// -- Images --------------------------------------------------------------------------------

namespace {
VkImageViewType defaultViewType(const ImageDesc& desc) {
    switch (desc.dimension) {
    case ImageDimension::Tex3D: return VK_IMAGE_VIEW_TYPE_3D;
    case ImageDimension::Cube:
        return desc.arrayLayers > 6 ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
    case ImageDimension::Tex2D:
    default: return desc.arrayLayers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    }
}
} // namespace

Expected<VkImageView> Device::createView(VkImage image, const ImageDesc& desc, VkImageViewType type,
                                         VkImageAspectFlags aspect, u32 baseMip, u32 mipCount) {
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image;
    vi.format = desc.format;
    vi.viewType = type;
    vi.subresourceRange = {aspect, baseMip, mipCount, 0, desc.arrayLayers};
    VkImageView view = VK_NULL_HANDLE;
    IROHA_VK_TRY(vkCreateImageView(device_, &vi, nullptr, &view));
    return view;
}

Expected<Image> Device::createImage(const ImageDesc& descIn) {
    ImageDesc desc = descIn;
    if (desc.width == 0 || desc.height == 0) return makeError(ErrorCode::InvalidArgument, "createImage: zero size");
    if (desc.dimension == ImageDimension::Cube && desc.arrayLayers % 6 != 0) desc.arrayLayers = 6;
    if (desc.dimension != ImageDimension::Tex3D) desc.depth = 1;
    if (desc.mipLevels == 0) desc.mipLevels = fullMipCount(desc.width, desc.height, desc.depth);
    // Mip generation (uploadImage) blits from level to level.
    if (desc.mipLevels > 1 && (desc.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
        desc.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = desc.dimension == ImageDimension::Tex3D ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    if (desc.dimension == ImageDimension::Cube) ii.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    ii.format = desc.format;
    ii.extent = {desc.width, desc.height, desc.depth};
    ii.mipLevels = desc.mipLevels;
    ii.arrayLayers = desc.arrayLayers;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = desc.usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    // Large ones have memory of their own, which goes back to the system with them: in blocks shared
    // with small ones, what is left of a place's textures would keep the room of all the others.
    if (u64(ii.extent.width) * ii.extent.height * ii.extent.depth * ii.arrayLayers >= 1024u * 1024u)
        ai.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    if (desc.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
        ai.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT; // large render targets
    }

    Image img;
    IROHA_VK_TRY(vmaCreateImage(allocator_, &ii, &ai, &img.image, &img.allocation, nullptr));
    img.format = desc.format;
    img.extent = ii.extent;
    img.mipLevels = desc.mipLevels;
    img.arrayLayers = desc.arrayLayers;
    img.dimension = desc.dimension;
    img.usage = desc.usage;
    img.aspect = isDepthFormat(desc.format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    if (hasStencil(desc.format)) img.aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
    img.id = nextResourceId_.fetch_add(1);

    // Default view: depth aspect only, so depth-stencil images can be sampled.
    const VkImageAspectFlags viewAspect =
        isDepthFormat(desc.format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    auto view = createView(img.image, desc, defaultViewType(desc), viewAspect, 0, desc.mipLevels);
    if (!view) {
        vmaDestroyImage(allocator_, img.image, img.allocation);
        return Unexpected(view.error());
    }
    img.view = *view;

    if ((desc.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
        desc.arrayLayers > 1) {
        auto av = createView(img.image, desc, VK_IMAGE_VIEW_TYPE_2D_ARRAY, viewAspect, 0, 1);
        if (!av) {
            vkDestroyImageView(device_, img.view, nullptr);
            vmaDestroyImage(allocator_, img.image, img.allocation);
            return Unexpected(av.error());
        }
        img.attachmentView = *av;
    }

    if (desc.usage & VK_IMAGE_USAGE_SAMPLED_BIT) {
        img.sampledIndex = bindless_.addSampledImage(img.view);
    }
    if (desc.usage & VK_IMAGE_USAGE_STORAGE_BIT) {
        if (desc.mipLevels == 1 && desc.dimension != ImageDimension::Cube) {
            img.storageView = img.view;
        } else {
            // Storage access to cube faces goes through a 2D-array view of mip 0.
            const VkImageViewType type = desc.dimension == ImageDimension::Cube ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                                                : defaultViewType(desc);
            auto sv = createView(img.image, desc, type, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1);
            if (sv) img.storageView = *sv;
        }
        if (img.storageView) img.storageIndex = bindless_.addStorageImage(img.storageView);
    }

    if (desc.debugName) {
        setDebugName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<u64>(img.image), desc.debugName);
        setDebugName(VK_OBJECT_TYPE_IMAGE_VIEW, reinterpret_cast<u64>(img.view), desc.debugName);
        vmaSetAllocationName(allocator_, img.allocation, desc.debugName);
    }
    return img;
}

void Device::destroyImage(Image& image) {
    if (!image.valid()) return;
    defer([this, img = image] {
        if (img.sampledIndex != kInvalidBindlessIndex) bindless_.releaseSampledImage(img.sampledIndex);
        if (img.storageIndex != kInvalidBindlessIndex) bindless_.releaseStorageImage(img.storageIndex);
        if (img.storageView && img.storageView != img.view) vkDestroyImageView(device_, img.storageView, nullptr);
        if (img.attachmentView) vkDestroyImageView(device_, img.attachmentView, nullptr);
        vkDestroyImageView(device_, img.view, nullptr);
        vmaDestroyImage(allocator_, img.image, img.allocation);
    });
    image = Image{};
}

Expected<ImageView> Device::createImageView(const Image& image, const ImageViewDesc& d) {
    if (!image.valid()) return makeError(ErrorCode::InvalidArgument, "createImageView: invalid image");
    if (d.mipCount == 0 || d.baseMip + d.mipCount > image.mipLevels)
        return makeError(ErrorCode::InvalidArgument, "createImageView: mip range out of bounds");
    const bool storage = d.usage == ImageViewUsage::Storage;
    if (!(image.usage & (storage ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT)))
        return makeError(ErrorCode::InvalidArgument, "createImageView: image lacks the view's usage");
    ImageDesc desc;
    desc.dimension = image.dimension;
    desc.format = image.format;
    desc.arrayLayers = image.arrayLayers;
    VkImageViewType type = defaultViewType(desc);
    if (storage && image.dimension == ImageDimension::Cube) type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    const VkImageAspectFlags aspect = isDepthFormat(image.format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    auto view = createView(image.image, desc, type, aspect, d.baseMip, d.mipCount);
    if (!view) return Unexpected(view.error());
    ImageView out;
    out.view = *view;
    out.usage = d.usage;
    out.index = storage ? bindless_.addStorageImage(out.view) : bindless_.addSampledImage(out.view);
    if (d.debugName) setDebugName(VK_OBJECT_TYPE_IMAGE_VIEW, reinterpret_cast<u64>(out.view), d.debugName);
    return out;
}

void Device::destroyImageView(ImageView& view) {
    if (!view.valid()) return;
    defer([this, v = view] {
        if (v.index != kInvalidBindlessIndex) {
            if (v.usage == ImageViewUsage::Storage) {
                bindless_.releaseStorageImage(v.index);
            } else {
                bindless_.releaseSampledImage(v.index);
            }
        }
        vkDestroyImageView(device_, v.view, nullptr);
    });
    view = ImageView{};
}

// -- Samplers --------------------------------------------------------------------------------

Expected<Sampler> Device::createSampler(const SamplerDesc& d) {
    VkSamplerReductionModeCreateInfo reduction{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
    reduction.reductionMode = d.reduction;

    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    if (d.reduction != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) si.pNext = &reduction;
    si.magFilter = d.magFilter;
    si.minFilter = d.minFilter;
    si.mipmapMode = d.mipmapMode;
    si.addressModeU = d.addressModeU;
    si.addressModeV = d.addressModeV;
    si.addressModeW = d.addressModeW;
    si.anisotropyEnable = d.maxAnisotropy > 1.f ? VK_TRUE : VK_FALSE;
    si.maxAnisotropy = std::min(d.maxAnisotropy, info_.limits.maxSamplerAnisotropy);
    si.compareEnable = d.compareEnable ? VK_TRUE : VK_FALSE;
    si.compareOp = d.compareOp;
    si.minLod = 0.f;
    si.maxLod = VK_LOD_CLAMP_NONE;
    si.borderColor = d.borderColor;

    Sampler s;
    IROHA_VK_TRY(vkCreateSampler(device_, &si, nullptr, &s.sampler));
    s.index = bindless_.addSampler(s.sampler);
    if (d.debugName) setDebugName(VK_OBJECT_TYPE_SAMPLER, reinterpret_cast<u64>(s.sampler), d.debugName);
    return s;
}

void Device::destroySampler(Sampler& sampler) {
    if (!sampler.valid()) return;
    defer([this, s = sampler] {
        bindless_.releaseSampler(s.index);
        vkDestroySampler(device_, s.sampler, nullptr);
    });
    sampler = Sampler{};
}

// -- Uploads -----------------------------------------------------------------------------------

Expected<VkCommandBuffer> Device::uploadCommands() {
    if (uploads_) return uploads_;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = uploadPool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    IROHA_VK_TRY(vkAllocateCommandBuffers(device_, &ai, &cmd));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    IROHA_VK_TRY(vkBeginCommandBuffer(cmd, &bi));
    // Frames in flight may still read or write what is about to be written.
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
    setDebugName(VK_OBJECT_TYPE_COMMAND_BUFFER, reinterpret_cast<u64>(cmd), "uploads");
    uploads_ = cmd;
    return cmd;
}

VkCommandBuffer Device::takeUploads() {
    if (!uploads_) return VK_NULL_HANDLE;
    const VkCommandBuffer cmd = uploads_;
    uploads_ = VK_NULL_HANDLE;
    vkEndCommandBuffer(cmd);
    defer([this, cmd] { vkFreeCommandBuffers(device_, uploadPool_, 1, &cmd); });
    for (Buffer& b : stagingFull_) destroyBuffer(b);
    stagingFull_.clear();
    stagedBytes_ = 0;
    return cmd;
}

Device::UploadStats Device::takeUploadStats() { return std::exchange(uploadStats_, {}); }

Expected<Device::Staged> Device::stage(u64 size, const std::function<void(u8*)>& fill) {
    constexpr u64 kChunk = 8ull << 20;
    constexpr u64 kAlign = 16; // a multiple of every texel block's size
    if (stagedBytes_ > 0 && stagedBytes_ + size > kUploadFlushBytes) {
        if (auto r = immediateSubmit(nullptr); !r) return Unexpected(r.error());
    }
    u64 offset = (stagingUsed_ + kAlign - 1) & ~(kAlign - 1);
    if (!staging_.valid() || offset + size > staging_.size) {
        auto made = createBuffer({std::max(size, kChunk), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryUsage::CpuToGpu, "staging"});
        if (!made) return Unexpected(made.error());
        if (staging_.valid()) stagingFull_.push_back(staging_);
        staging_ = *made;
        offset = 0;
    }
    fill(static_cast<u8*>(staging_.mapped) + offset);
    vmaFlushAllocation(allocator_, staging_.allocation, offset, size);
    stagingUsed_ = offset + size;
    stagedBytes_ += size;
    ++uploadStats_.uploads;
    uploadStats_.bytes += size;
    return Staged{staging_.buffer, offset};
}

Expected<void> Device::immediateSubmit(const std::function<void(VkCommandBuffer)>& record) {
    // Behind the waiting uploads, in their command buffer.
    auto cmd = uploadCommands();
    if (!cmd) return Unexpected(cmd.error());
    if (record) record(*cmd);
    vkEndCommandBuffer(*cmd);
    uploads_ = VK_NULL_HANDLE;

    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = *cmd;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    const VkSemaphoreSubmitInfo binds = submitSparseBinds();
    if (binds.semaphore) {
        si.waitSemaphoreInfoCount = 1;
        si.pWaitSemaphoreInfos = &binds;
    }
    vkResetFences(device_, 1, &uploadFence_);
    const f64 t0 = monotonicSeconds();
    const VkResult r = vkQueueSubmit2(graphicsQueue_, 1, &si, uploadFence_);
    if (r == VK_SUCCESS) vkWaitForFences(device_, 1, &uploadFence_, VK_TRUE, UINT64_MAX);
    ++uploadStats_.waits;
    uploadStats_.waitMs += (monotonicSeconds() - t0) * 1000.0;
    // Everything staged has been read: the memory can go (or be filled again) at once.
    vkFreeCommandBuffers(device_, uploadPool_, 1, &*cmd);
    for (Buffer& b : stagingFull_) vmaDestroyBuffer(allocator_, b.buffer, b.allocation);
    stagingFull_.clear();
    stagedBytes_ = 0;
    if (r != VK_SUCCESS) return vkError(r, "vkQueueSubmit2 (immediate)");
    return {};
}

Expected<void> Device::uploadBuffer(const Buffer& dst, const void* data, u64 size, u64 dstOffset) {
    if (!dst.valid() || dstOffset + size > dst.size) {
        return makeError(ErrorCode::InvalidArgument, "uploadBuffer: range out of bounds");
    }
    if (dst.mapped) {
        std::memcpy(static_cast<u8*>(dst.mapped) + dstOffset, data, size);
        vmaFlushAllocation(allocator_, dst.allocation, dstOffset, size);
        return {};
    }
    const auto staged = stage(size, [&](u8* to) { std::memcpy(to, data, size); });
    if (!staged) return Unexpected(staged.error());
    const auto commands = uploadCommands();
    if (!commands) return Unexpected(commands.error());
    const VkCommandBuffer cmd = *commands;
    {
        VkBufferCopy region{staged->offset, dstOffset, size};
        vkCmdCopyBuffer(cmd, staged->buffer, dst.buffer, 1, &region);
        // Make the copy visible to every later command on the queue.
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
    }
    return {};
}

Expected<void> Device::uploadImage(const Image& dst, const void* data, u64 size, bool generateMips) {
    if (!dst.valid()) return makeError(ErrorCode::InvalidArgument, "uploadImage: invalid image");
    const auto staged = stage(size, [&](u8* to) { std::memcpy(to, data, size); });
    if (!staged) return Unexpected(staged.error());
    const auto commands = uploadCommands();
    if (!commands) return Unexpected(commands.error());

    const bool mips = generateMips && dst.mipLevels > 1;
    auto barrier = [&](VkCommandBuffer into, u32 baseMip, u32 mipCount, VkImageLayout from, VkImageLayout to,
                       VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                       VkAccessFlags2 dstAccess) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = srcStage;
        b.srcAccessMask = srcAccess;
        b.dstStageMask = dstStage;
        b.dstAccessMask = dstAccess;
        b.oldLayout = from;
        b.newLayout = to;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = dst.image;
        b.subresourceRange = {dst.aspect, baseMip, mipCount, 0, dst.arrayLayers};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(into, &di);
    };

    const VkCommandBuffer cmd = *commands;
    {
        barrier(cmd, 0, dst.mipLevels, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT);

        VkBufferImageCopy copy{};
        copy.imageSubresource = {dst.aspect, 0, 0, dst.arrayLayers};
        copy.imageExtent = dst.extent;
        copy.bufferOffset = staged->offset;
        vkCmdCopyBufferToImage(cmd, staged->buffer, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

        if (mips) {
            i32 w = static_cast<i32>(dst.extent.width);
            i32 h = static_cast<i32>(dst.extent.height);
            i32 d = static_cast<i32>(dst.extent.depth);
            for (u32 m = 1; m < dst.mipLevels; ++m) {
                barrier(cmd, m - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                const i32 nw = std::max(1, w / 2), nh = std::max(1, h / 2), nd = std::max(1, d / 2);
                VkImageBlit blit{};
                blit.srcSubresource = {dst.aspect, m - 1, 0, dst.arrayLayers};
                blit.srcOffsets[1] = {w, h, d};
                blit.dstSubresource = {dst.aspect, m, 0, dst.arrayLayers};
                blit.dstOffsets[1] = {nw, nh, nd};
                vkCmdBlitImage(cmd, dst.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
                w = nw;
                h = nh;
                d = nd;
            }
            // All but the last level are TRANSFER_SRC now; the last is TRANSFER_DST.
            barrier(cmd, 0, dst.mipLevels - 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            barrier(cmd, dst.mipLevels - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        } else {
            barrier(cmd, 0, dst.mipLevels, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
    }
    return {};
}

Expected<void> Device::uploadImageLevels(const Image& dst, std::span<const ImageLevelUpload> levels) {
    if (!dst.valid()) return makeError(ErrorCode::InvalidArgument, "uploadImageLevels: invalid image");
    if (levels.empty()) return makeError(ErrorCode::InvalidArgument, "uploadImageLevels: no levels");
    // Each level starts on a 16-byte boundary: a multiple of every supported texel block size.
    constexpr u64 kAlign = 16;
    std::vector<u64> offsets(levels.size());
    u64 total = 0;
    for (usize i = 0; i < levels.size(); ++i) {
        const ImageLevelUpload& l = levels[i];
        if (l.mip >= dst.mipLevels || !l.data || l.size == 0)
            return makeError(ErrorCode::InvalidArgument, "uploadImageLevels: bad level {}", l.mip);
        total = (total + kAlign - 1) & ~(kAlign - 1);
        offsets[i] = total;
        total += l.size;
    }
    const auto staged = stage(total, [&](u8* to) {
        for (usize i = 0; i < levels.size(); ++i) std::memcpy(to + offsets[i], levels[i].data, levels[i].size);
    });
    if (!staged) return Unexpected(staged.error());
    const auto commands = uploadCommands();
    if (!commands) return Unexpected(commands.error());

    std::vector<VkBufferImageCopy> copies(levels.size());
    for (usize i = 0; i < levels.size(); ++i) {
        const u32 m = levels[i].mip;
        VkBufferImageCopy& c = copies[i];
        c.bufferOffset = staged->offset + offsets[i];
        c.imageSubresource = {dst.aspect, m, 0, dst.arrayLayers};
        c.imageExtent = {std::max(dst.extent.width >> m, 1u), std::max(dst.extent.height >> m, 1u),
                         std::max(dst.extent.depth >> m, 1u)};
    }

    auto barrier = [&](VkCommandBuffer into, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 srcStage,
                       VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = srcStage;
        b.srcAccessMask = srcAccess;
        b.dstStageMask = dstStage;
        b.dstAccessMask = dstAccess;
        b.oldLayout = from;
        b.newLayout = to;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = dst.image;
        b.subresourceRange = {dst.aspect, 0, dst.mipLevels, 0, dst.arrayLayers};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(into, &di);
    };
    const VkCommandBuffer cmd = *commands;
    {
        barrier(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        vkCmdCopyBufferToImage(cmd, staged->buffer, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<u32>(copies.size()), copies.data());
        barrier(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    return {};
}

// -- Deferred destruction / timeline -------------------------------------------------------------

void Device::defer(DeletionQueue::Deleter fn) { deletionQueue_.push(currentFrameValue(), std::move(fn)); }

u64 Device::completedFrameValue() const {
    u64 v = 0;
    vkGetSemaphoreCounterValue(device_, timeline_, &v);
    return v;
}

void Device::waitFrameValue(u64 value) const {
    if (value == 0) return;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_;
    wi.pValues = &value;
    vkWaitSemaphores(device_, &wi, UINT64_MAX);
}

usize Device::collectGarbage() { return deletionQueue_.collect(completedFrameValue()); }

void Device::waitIdle() const { vkDeviceWaitIdle(device_); }

Expected<void> Device::finishAll() {
    if (auto r = immediateSubmit(nullptr); !r) return r; // (they may copy from or to what is to go)
    waitIdle();
    deletionQueue_.flush();
    return {};
}

// -- Debug -----------------------------------------------------------------------------------------

void Device::setDebugName(VkObjectType type, u64 handle, const char* name) const {
    if (!info_.debugUtils || !name || !handle) return;
    VkDebugUtilsObjectNameInfoEXT ni{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    ni.objectType = type;
    ni.objectHandle = handle;
    ni.pObjectName = name;
    vkSetDebugUtilsObjectNameEXT(device_, &ni);
}

void Device::beginLabel(VkCommandBuffer cmd, const char* name, glm::vec4 color) const {
    if (!info_.debugUtils) return;
    VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
    label.pLabelName = name;
    label.color[0] = color.r;
    label.color[1] = color.g;
    label.color[2] = color.b;
    label.color[3] = color.a;
    vkCmdBeginDebugUtilsLabelEXT(cmd, &label);
}

void Device::endLabel(VkCommandBuffer cmd) const {
    if (!info_.debugUtils) return;
    vkCmdEndDebugUtilsLabelEXT(cmd);
}

} // namespace iroha
