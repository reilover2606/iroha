#pragma once

/// @file swapchain.hpp
/// @brief The window's swapchain. Owned and driven by the Renderer.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/vulkan.hpp"

#include <optional>
#include <vector>

namespace iroha {

class Device;

enum class PresentMode : u8 {
    Fifo,      ///< vsync, never tears (always available)
    Mailbox,   ///< low latency without tearing; falls back to Fifo
    Immediate, ///< no vsync, may tear; falls back to Mailbox, then Fifo
};

class Swapchain {
public:
    explicit Swapchain(Device& device) : device_(device) {}
    ~Swapchain();
    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;

    /// @brief (Re)create for the given pixel size. Waits for the device to idle.
    Expected<void> recreate(u32 width, u32 height, PresentMode mode);

    /// @brief Acquire the next image. nullopt means the swapchain must be recreated.
    std::optional<u32> acquire(VkSemaphore signalWhenReady);
    /// @brief Present `index`. Returns false if the swapchain must be recreated.
    bool present(u32 index);

    [[nodiscard]] VkSwapchainKHR handle() const { return swapchain_; }
    [[nodiscard]] VkFormat format() const { return format_; }
    [[nodiscard]] VkExtent2D extent() const { return extent_; }
    [[nodiscard]] u32 imageCount() const { return static_cast<u32>(images_.size()); }
    [[nodiscard]] VkImage image(u32 i) const { return images_[i]; }
    [[nodiscard]] VkImageView view(u32 i) const { return views_[i]; }
    /// @brief Per-image semaphore the frame's submit signals and present waits on.
    [[nodiscard]] VkSemaphore renderFinished(u32 i) const { return renderFinished_[i]; }
    [[nodiscard]] PresentMode presentMode() const { return mode_; }
    [[nodiscard]] VkImageUsageFlags usage() const { return usage_; }

private:
    void destroyResources();

    Device& device_;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{0, 0};
    VkImageUsageFlags usage_ = 0;
    PresentMode mode_ = PresentMode::Fifo;
    std::vector<VkImage> images_;
    std::vector<VkImageView> views_;
    std::vector<VkSemaphore> renderFinished_;
};

} // namespace iroha
