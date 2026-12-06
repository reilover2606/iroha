#pragma once

/// @file vulkan.hpp
/// @brief Vulkan include (through volk) and small helpers.
///
/// iroha loads Vulkan with volk, so every Vulkan function is a global function
/// pointer that is valid once the Device exists. Include this header instead of
/// <vulkan/vulkan.h>.

#include "iroha/core/assert.hpp"
#include "iroha/core/expected.hpp"

#include <volk.h>

#include <string_view>

namespace iroha {

/// @brief Name of a VkResult, e.g. "VK_ERROR_DEVICE_LOST".
[[nodiscard]] std::string_view toString(VkResult result);

/// @brief Build an Error from a failed Vulkan call.
[[nodiscard]] inline Unexpected vkError(VkResult result, std::string_view what) {
    return makeError(ErrorCode::VulkanError, "{} failed: {}", what, toString(result));
}

} // namespace iroha

/// Abort (through the assert handler) if a Vulkan call does not return VK_SUCCESS.
#define IROHA_VK_CHECK(expr)                                                                       \
    do {                                                                                           \
        const VkResult iroha_vk_result_ = (expr);                                                  \
        IROHA_VERIFY(iroha_vk_result_ == VK_SUCCESS, "{} returned {}", #expr,                      \
                     ::iroha::toString(iroha_vk_result_));                                         \
    } while (false)

/// Return an Unexpected from the current function if a Vulkan call fails.
#define IROHA_VK_TRY(expr)                                                                         \
    do {                                                                                           \
        const VkResult iroha_vk_result_ = (expr);                                                  \
        if (iroha_vk_result_ != VK_SUCCESS) return ::iroha::vkError(iroha_vk_result_, #expr);      \
    } while (false)
