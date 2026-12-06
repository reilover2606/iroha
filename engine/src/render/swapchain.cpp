#include "iroha/render/swapchain.hpp"

#include "iroha/core/log.hpp"
#include "iroha/render/device.hpp"

#include <VkBootstrap.h>

namespace iroha {

namespace {
VkPresentModeKHR toVk(PresentMode m) {
    switch (m) {
    case PresentMode::Mailbox: return VK_PRESENT_MODE_MAILBOX_KHR;
    case PresentMode::Immediate: return VK_PRESENT_MODE_IMMEDIATE_KHR;
    case PresentMode::Fifo:
    default: return VK_PRESENT_MODE_FIFO_KHR;
    }
}
PresentMode fromVk(VkPresentModeKHR m) {
    switch (m) {
    case VK_PRESENT_MODE_MAILBOX_KHR: return PresentMode::Mailbox;
    case VK_PRESENT_MODE_IMMEDIATE_KHR: return PresentMode::Immediate;
    default: return PresentMode::Fifo;
    }
}
} // namespace

Swapchain::~Swapchain() {
    destroyResources();
    if (swapchain_) vkDestroySwapchainKHR(device_.handle(), swapchain_, nullptr);
}

void Swapchain::destroyResources() {
    for (auto v : views_) vkDestroyImageView(device_.handle(), v, nullptr);
    for (auto s : renderFinished_) vkDestroySemaphore(device_.handle(), s, nullptr);
    views_.clear();
    renderFinished_.clear();
    images_.clear();
}

Expected<void> Swapchain::recreate(u32 width, u32 height, PresentMode mode) {
    device_.waitIdle();

    VkBool32 presentSupported = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(device_.physicalDevice(), device_.graphicsQueueFamily(),
                                         device_.surface(), &presentSupported);
    if (!presentSupported) {
        return makeError(ErrorCode::Unsupported, "The graphics queue family cannot present to the window");
    }

    vkb::SwapchainBuilder builder(device_.physicalDevice(), device_.handle(), device_.surface(),
                                  device_.graphicsQueueFamily(), device_.graphicsQueueFamily());
    // UNORM, not SRGB: the tonemapper encodes sRGB itself, and Dear ImGui's colors are
    // already sRGB-encoded.
    builder.set_desired_format({VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
        .add_fallback_format({VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
        .set_desired_extent(width, height)
        .set_image_usage_flags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
        .set_desired_min_image_count(3)
        .set_old_swapchain(swapchain_);

    // Requested mode first, then the documented fallbacks; FIFO always exists.
    const VkPresentModeKHR wanted = toVk(mode);
    builder.set_desired_present_mode(wanted);
    if (mode == PresentMode::Immediate) builder.add_fallback_present_mode(VK_PRESENT_MODE_MAILBOX_KHR);
    builder.add_fallback_present_mode(VK_PRESENT_MODE_FIFO_KHR);

    auto sc = builder.build();
    if (!sc) return makeError(ErrorCode::VulkanError, "Swapchain: {}", sc.error().message());

    destroyResources();
    if (swapchain_) vkDestroySwapchainKHR(device_.handle(), swapchain_, nullptr);

    swapchain_ = sc->swapchain;
    format_ = sc->image_format;
    extent_ = sc->extent;
    usage_ = sc->image_usage_flags;
    mode_ = fromVk(sc->present_mode);

    auto images = sc->get_images();
    auto views = sc->get_image_views();
    if (!images || !views) return makeError(ErrorCode::VulkanError, "Swapchain images unavailable");
    images_ = std::move(*images);
    views_ = std::move(*views);

    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    renderFinished_.resize(images_.size());
    for (usize i = 0; i < images_.size(); ++i) {
        IROHA_VK_TRY(vkCreateSemaphore(device_.handle(), &si, nullptr, &renderFinished_[i]));
        const std::string name = "swapchain image " + std::to_string(i);
        device_.setDebugName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<u64>(images_[i]), name.c_str());
    }

    log::info("Swapchain {}x{}, {} images, {}", extent_.width, extent_.height, images_.size(),
              mode_ == PresentMode::Fifo ? "FIFO (vsync)" : mode_ == PresentMode::Mailbox ? "mailbox" : "immediate");
    return {};
}

std::optional<u32> Swapchain::acquire(VkSemaphore signalWhenReady) {
    u32 index = 0;
    const VkResult r =
        vkAcquireNextImageKHR(device_.handle(), swapchain_, UINT64_MAX, signalWhenReady, VK_NULL_HANDLE, &index);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) return std::nullopt;
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
        log::error("vkAcquireNextImageKHR: {}", toString(r));
        return std::nullopt;
    }
    // SUBOPTIMAL still acquired an image (and signalled the semaphore): use it, and let
    // present report the need to recreate.
    return index;
}

bool Swapchain::present(u32 index) {
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &renderFinished_[index];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &index;
    const VkResult r = vkQueuePresentKHR(device_.graphicsQueue(), &pi);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) return false;
    if (r != VK_SUCCESS) log::error("vkQueuePresentKHR: {}", toString(r));
    return true;
}

} // namespace iroha
