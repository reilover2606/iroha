#pragma once

/// @file window.hpp
/// @brief The OS window (backed by SDL3) that the renderer presents to.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"

#include <glm/vec2.hpp>

#include <memory>
#include <string>
#include <string_view>

namespace iroha {

/// @brief Parameters for creating the main window.
struct WindowDesc {
    std::string title = "iroha";
    u32 width = 1600;       ///< logical width (screen coordinates)
    u32 height = 900;       ///< logical height
    bool resizable = true;
    bool fullscreen = false; ///< borderless desktop fullscreen
    bool maximized = false;
    bool highDpi = true;     ///< request a pixel-density-aware drawable
};

class Window {
public:
    /// @brief Create a Vulkan-capable window. The platform layer must be initialized
    /// (Application does this before calling onInit).
    [[nodiscard]] static Expected<std::unique_ptr<Window>> create(const WindowDesc& desc);

    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    /// @brief Logical size in screen coordinates.
    [[nodiscard]] glm::uvec2 size() const;
    /// @brief Drawable size in pixels (what the swapchain should match).
    [[nodiscard]] glm::uvec2 framebufferSize() const;
    /// @brief Content scale for UI (1.0 = 96 DPI, 2.0 = "retina").
    [[nodiscard]] f32 displayScale() const;
    /// @brief framebufferSize().x / framebufferSize().y, or 1 when minimized.
    [[nodiscard]] f32 aspectRatio() const;

    [[nodiscard]] bool isMinimized() const;
    [[nodiscard]] bool isFocused() const;
    [[nodiscard]] bool isFullscreen() const;

    void setTitle(std::string_view title);
    void setFullscreen(bool fullscreen);
    void setSize(u32 width, u32 height);

    /// @brief The underlying `SDL_Window*`, for code that needs SDL directly.
    [[nodiscard]] void* nativeHandle() const { return handle_; }

private:
    explicit Window(void* handle) : handle_(handle) {}
    void* handle_ = nullptr;
};

} // namespace iroha
