#pragma once

/// @file device.hpp
/// @brief Vulkan instance, device, queue, memory allocator, bindless heap and deferred deletion.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/bindless.hpp"
#include "iroha/render/deletion_queue.hpp"
#include "iroha/render/resources.hpp"
#include "iroha/render/vulkan.hpp"

#include <glm/vec4.hpp>

#include <atomic>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace iroha {

class Window;

struct DeviceConfig {
#ifdef NDEBUG
    bool validation = false;
#else
    bool validation = true; ///< enable VK_LAYER_KHRONOS_validation when installed
#endif
    bool preferDiscreteGpu = true;
    /// Enable hardware ray queries when the GPU has them (GpuInfo::rayQuery): ray-traced
    /// global illumination needs them. Off: the device is created as if it had none.
    bool rayTracing = true;
    std::string applicationName = "iroha application";
    BindlessCapacity bindless{16384, 4096, 256};
};

/// @brief Facts about the selected GPU.
struct GpuInfo {
    std::string name;
    u32 vendorId = 0;
    u32 deviceId = 0;
    u32 apiVersion = 0;
    u32 driverVersion = 0;
    VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    VkPhysicalDeviceLimits limits{};
    bool debugUtils = false; ///< object names and command labels available
    bool memoryBudget = false;
    bool swapchainColorSpace = false; ///< VK_EXT_swapchain_colorspace: HDR swapchains possible
    bool hdrMetadata = false;         ///< VK_EXT_hdr_metadata
    // Block-compressed texture families (optional features, enabled when present).
    bool textureCompressionBC = false;
    bool textureCompressionASTC = false; ///< ASTC LDR
    bool textureCompressionETC2 = false;
    /// VK_KHR_acceleration_structure and VK_KHR_ray_query are enabled (optional).
    bool rayQuery = false;
    bool pipelineStatistics = false; ///< pipelineStatisticsQuery is enabled (optional)
    u32 accelerationScratchAlignment = 256; ///< alignment of build scratch addresses (rayQuery)
    /// sparseBinding and sparseResidencyBuffer are enabled, and the graphics queue can bind (optional).
    bool sparseBuffers = false;
    u64 maxBufferSize = 0;
    u64 deviceMemory = 0; ///< the GPU's own memory (its largest device-local heap), in bytes
};

/// @brief One mip level for Device::uploadImageLevels: tightly packed rows (or blocks) of
/// every array layer.
struct ImageLevelUpload {
    u32 mip = 0;
    const void* data = nullptr;
    u64 size = 0;
};

class Device {
public:
    /// @brief Create the instance, the window surface, the logical device and every
    /// supporting object. Fails with ErrorCode::Unsupported if no GPU meets the
    /// requirements listed in docs/architecture.md (Vulkan 1.3 core plus descriptor
    /// indexing, buffer device address and the other required features).
    [[nodiscard]] static Expected<std::unique_ptr<Device>> create(const DeviceConfig& config, Window& window);

    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    // -- Core handles --------------------------------------------------------
    [[nodiscard]] VkInstance instance() const { return instance_; }
    [[nodiscard]] VkPhysicalDevice physicalDevice() const { return physicalDevice_; }
    [[nodiscard]] VkDevice handle() const { return device_; }
    [[nodiscard]] VkSurfaceKHR surface() const { return surface_; }
    [[nodiscard]] VkQueue graphicsQueue() const { return graphicsQueue_; }
    [[nodiscard]] u32 graphicsQueueFamily() const { return graphicsFamily_; }
    [[nodiscard]] VmaAllocator allocator() const { return allocator_; }
    [[nodiscard]] const GpuInfo& info() const { return info_; }
    [[nodiscard]] BindlessHeap& bindless() { return bindless_; }

    // -- Resources -------------------------------------------------------------
    [[nodiscard]] Expected<Buffer> createBuffer(const BufferDesc& desc);
    /// @brief Destroy once the GPU is done with it (deferred). Resets `buffer`.
    void destroyBuffer(Buffer& buffer);

    /// @brief A buffer that is only addresses (GpuInfo::sparseBuffers): give parts of it memory
    /// with bindSparseMemory. Fails if it cannot take memory in pieces of `blockSize` bytes.
    /// Destroy it with destroyBuffer, and free its memory with freeSparseMemory.
    [[nodiscard]] Expected<Buffer> createSparseBuffer(const BufferDesc& desc, u64 blockSize);
    /// @brief Allocate memory for [offset, offset + size) of a sparse buffer. It is there for the uploads
    /// and the frame being recorded: the next submission binds, and waits for that on the GPU.
    [[nodiscard]] Expected<VmaAllocation> bindSparseMemory(const Buffer& buffer, u64 offset, u64 size);
    /// @brief Take the memory of a range away, and free it once the GPU is done with it. No frame in
    /// flight may use the range any more. Resets `memory`.
    void unbindSparseMemory(const Buffer& buffer, u64 offset, u64 size, VmaAllocation& memory);
    /// @brief Free the memory of a sparse buffer that is destroyed (deferred). Resets `memory`.
    void freeSparseMemory(VmaAllocation& memory);
    /// @brief Submit the binds waiting. Returns what the next submission has to wait for (semaphore null =
    /// nothing). Renderer internal.
    [[nodiscard]] VkSemaphoreSubmitInfo submitSparseBinds();

    /// @brief Create an image with a default view, and register it in the bindless heap
    /// according to its usage flags.
    [[nodiscard]] Expected<Image> createImage(const ImageDesc& desc);
    /// @brief Destroy once the GPU is done with it (deferred), and free its bindless slots.
    void destroyImage(Image& image);

    /// @brief An extra view of mips [baseMip, baseMip + mipCount) of `image`, all layers,
    /// registered in the bindless heap (e.g. one storage view per mip, to write a mip chain
    /// from compute). The image needs the matching usage. Destroy it before (or with) the image.
    [[nodiscard]] Expected<ImageView> createImageView(const Image& image, const ImageViewDesc& desc);
    /// @brief Destroy once the GPU is done with it (deferred), and free its bindless slot.
    void destroyImageView(ImageView& view);

    [[nodiscard]] Expected<Sampler> createSampler(const SamplerDesc& desc);
    void destroySampler(Sampler& sampler);

    // -- Uploads ----------------------------------------------------------------
    // They return at once: the data is copied to staging memory, and the GPU copies it from
    // there before anything of the next frame submitted (or the next immediateSubmit).
    // Only past kUploadFlushBytes waiting does one block, to give the memory back.

    /// @brief Copy CPU data into a buffer. Ready for the frame being recorded.
    Expected<void> uploadBuffer(const Buffer& dst, const void* data, u64 size, u64 dstOffset = 0);

    /// @brief Upload mip 0 (all layers, tightly packed) and leave the image in
    /// SHADER_READ_ONLY_OPTIMAL. With `generateMips`, the remaining levels are filled
    /// by linear blits (the format must support linear blitting).
    Expected<void> uploadImage(const Image& dst, const void* data, u64 size, bool generateMips = false);

    /// @brief Upload the given mip levels (e.g. a KTX2 file's, block-compressed or not) and
    /// leave every level in SHADER_READ_ONLY_OPTIMAL. Levels not listed are left undefined.
    /// The format's texel block must be 1, 2, 4, 8 or 16 bytes.
    Expected<void> uploadImageLevels(const Image& dst, std::span<const ImageLevelUpload> levels);

    /// @brief Record commands into a one-shot command buffer, submit it (after the uploads
    /// so far), and wait. Waits for the frames in flight too: not for use every frame.
    Expected<void> immediateSubmit(const std::function<void(VkCommandBuffer)>& record);

    /// @brief The command buffer of the uploads waiting for the next submission, to record
    /// copies of your own into, without waiting. Everything before it on the queue is done
    /// when it runs; end with a barrier that makes the result visible to later commands.
    [[nodiscard]] Expected<VkCommandBuffer> uploadCommands();
    /// @brief End the waiting uploads and hand them over for submission before the frame's
    /// commands (null = none). Renderer internal.
    [[nodiscard]] VkCommandBuffer takeUploads();

    static constexpr u64 kUploadFlushBytes = 64ull << 20;

    struct UploadStats {
        u32 uploads = 0;     ///< uploadBuffer / uploadImage / uploadImageLevels calls
        u64 bytes = 0;       ///< their data
        u32 waits = 0;       ///< submissions that waited for the GPU (immediateSubmit)
        f64 waitMs = 0.0;    ///< the CPU time that took
        u32 sparseBinds = 0; ///< blocks of memory given to sparse buffers or taken away
        f64 sparseBindMs = 0.0; ///< the CPU time of allocating and binding them
    };
    /// @brief Uploads since the last call (Renderer keeps the last frame's in its stats).
    UploadStats takeUploadStats();

    // -- Deferred destruction --------------------------------------------------
    /// @brief Run `fn` once every frame recorded up to now has finished on the GPU.
    void defer(DeletionQueue::Deleter fn);
    [[nodiscard]] DeletionQueue& deletionQueue() { return deletionQueue_; }

    // -- Frame timeline ----------------------------------------------------------
    /// @brief Timeline semaphore signalled once per frame with currentFrameValue().
    [[nodiscard]] VkSemaphore frameTimeline() const { return timeline_; }
    /// @brief Value the frame now being recorded signals when its GPU work completes.
    [[nodiscard]] u64 currentFrameValue() const { return currentValue_.load(); }
    /// @brief Highest value the GPU has reached.
    [[nodiscard]] u64 completedFrameValue() const;
    /// @brief Block until the timeline reaches `value`.
    void waitFrameValue(u64 value) const;
    /// @brief Begin recording the next frame value (renderer internal).
    void advanceFrameValue() { currentValue_.fetch_add(1); }
    /// @brief Run the deletion entries whose frames have completed. Called by the renderer.
    usize collectGarbage();

    void waitIdle() const;
    /// @brief Submit the waiting uploads, wait for the GPU, and run every deferred deletion.
    /// Only between frames: nothing being recorded may use what was destroyed.
    Expected<void> finishAll();

    // -- Debugging -------------------------------------------------------------
    void setDebugName(VkObjectType type, u64 handle, const char* name) const;
    void beginLabel(VkCommandBuffer cmd, const char* name, glm::vec4 color = glm::vec4(1.f)) const;
    void endLabel(VkCommandBuffer cmd) const;
    /// @brief Validation-layer messages of ERROR severity seen so far.
    [[nodiscard]] u32 validationErrorCount() const { return validationErrors_.load(); }

private:
    Device() = default;
    Expected<void> init(const DeviceConfig& config, Window& window);
    Expected<VkImageView> createView(VkImage image, const ImageDesc& desc, VkImageViewType type,
                                     VkImageAspectFlags aspect, u32 baseMip, u32 mipCount);

    struct Staged {
        VkBuffer buffer = VK_NULL_HANDLE;
        u64 offset = 0;
    };
    /// Put `size` bytes into staging memory for the waiting uploads.
    Expected<Staged> stage(u64 size, const std::function<void(u8*)>& fill);

    static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                        VkDebugUtilsMessageTypeFlagsEXT types,
                                                        const VkDebugUtilsMessengerCallbackDataEXT* data,
                                                        void* user);

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphicsQueue_ = VK_NULL_HANDLE;
    u32 graphicsFamily_ = 0;
    VmaAllocator allocator_ = nullptr;
    GpuInfo info_;
    BindlessHeap bindless_;
    DeletionQueue deletionQueue_;

    VkSemaphore timeline_ = VK_NULL_HANDLE;
    std::atomic<u64> currentValue_{1};

    VkCommandPool uploadPool_ = VK_NULL_HANDLE;
    VkFence uploadFence_ = VK_NULL_HANDLE;
    VkCommandBuffer uploads_ = VK_NULL_HANDLE; ///< waiting for the next submission
    Buffer staging_;                           ///< filled from the front, then replaced
    u64 stagingUsed_ = 0;
    std::vector<Buffer> stagingFull_;          ///< read by the waiting uploads
    u64 stagedBytes_ = 0;                      ///< by the waiting uploads
    UploadStats uploadStats_;

    struct SparseBind {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkSparseMemoryBind bind{};
    };
    std::vector<SparseBind> sparseBinds_; ///< waiting for the next submission
    VkSemaphore sparseTimeline_ = VK_NULL_HANDLE;
    u64 sparseValue_ = 0;                 ///< signalled by the last submission of binds

    std::atomic<u64> nextResourceId_{1};
    std::atomic<u32> validationErrors_{0};
};

} // namespace iroha
