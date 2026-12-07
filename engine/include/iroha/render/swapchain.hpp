#pragma once

/// @file swapchain.hpp
/// @brief The window's swapchain. Owned and driven by the Renderer.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/display.hpp"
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

    /// @brief (Re)create for the given pixel size. Waits for the device to idle. A display
    /// mode the surface does not offer falls back to DisplayMode::Sdr (see displayMode()).
    Expected<void> recreate(u32 width, u32 height, PresentMode mode, DisplayMode display = DisplayMode::Sdr);

    /// @brief Whether the surface offers a format and color space for `mode` (Sdr always).
    [[nodiscard]] bool supports(DisplayMode mode) const;
    /// @brief Send the display's brightness range as HDR metadata (VK_EXT_hdr_metadata;
    /// no-op without it or in SDR).
    void setHdrMetadata(const DisplaySettings& settings);

    /// @brief Acquire the next image. nullopt means the swapchain must be recreated.
    std::optional<u32> acquire(VkSemaphore signalWhenReady);
    /// @brief Present `index`. Returns false if the swapchain must be recreated.
    bool present(u32 index);

    [[nodiscard]] VkSwapchainKHR handle() const { return swapchain_; }
    [[nodiscard]] VkFormat format() const { return format_; }
    [[nodiscard]] VkColorSpaceKHR colorSpace() const { return colorSpace_; }
    /// @brief The mode the swapchain was created with (after the SDR fallback).
    [[nodiscard]] DisplayMode displayMode() const { return displayMode_; }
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
    /// The surface format for `mode`, or nullopt if the surface has none.
    [[nodiscard]] std::optional<VkSurfaceFormatKHR> surfaceFormat(DisplayMode mode) const;

    Device& device_;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR colorSpace_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    DisplayMode displayMode_ = DisplayMode::Sdr;
    DisplayMode warnedFallback_ = DisplayMode::Sdr; ///< last unsupported mode logged
    VkExtent2D extent_{0, 0};
    VkImageUsageFlags usage_ = 0;
    PresentMode mode_ = PresentMode::Fifo;
    std::vector<VkImage> images_;
    std::vector<VkImageView> views_;
    std::vector<VkSemaphore> renderFinished_;
};

} // namespace iroha
