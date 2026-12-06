#include "iroha/platform/window.hpp"

#include <SDL3/SDL_video.h>

#include <string>

namespace iroha {

namespace {
SDL_Window* sdl(void* h) { return static_cast<SDL_Window*>(h); }
} // namespace

Expected<std::unique_ptr<Window>> Window::create(const WindowDesc& desc) {
    SDL_WindowFlags flags = SDL_WINDOW_VULKAN;
    if (desc.resizable) flags |= SDL_WINDOW_RESIZABLE;
    if (desc.fullscreen) flags |= SDL_WINDOW_FULLSCREEN;
    if (desc.maximized) flags |= SDL_WINDOW_MAXIMIZED;
    if (desc.highDpi) flags |= SDL_WINDOW_HIGH_PIXEL_DENSITY;

    SDL_Window* handle = SDL_CreateWindow(desc.title.c_str(), static_cast<int>(desc.width),
                                          static_cast<int>(desc.height), flags);
    if (!handle) {
        return makeError(ErrorCode::PlatformError, "SDL_CreateWindow failed: {}", SDL_GetError());
    }
    return std::unique_ptr<Window>(new Window(handle));
}

Window::~Window() {
    if (handle_) SDL_DestroyWindow(sdl(handle_));
}

glm::uvec2 Window::size() const {
    int w = 0, h = 0;
    SDL_GetWindowSize(sdl(handle_), &w, &h);
    return {static_cast<u32>(w), static_cast<u32>(h)};
}

glm::uvec2 Window::framebufferSize() const {
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(sdl(handle_), &w, &h);
    return {static_cast<u32>(w), static_cast<u32>(h)};
}

f32 Window::displayScale() const {
    const f32 s = SDL_GetWindowDisplayScale(sdl(handle_));
    return s > 0.f ? s : 1.f;
}

f32 Window::aspectRatio() const {
    const auto fb = framebufferSize();
    return (fb.x == 0 || fb.y == 0) ? 1.f : static_cast<f32>(fb.x) / static_cast<f32>(fb.y);
}

bool Window::isMinimized() const { return (SDL_GetWindowFlags(sdl(handle_)) & SDL_WINDOW_MINIMIZED) != 0; }
bool Window::isFocused() const { return (SDL_GetWindowFlags(sdl(handle_)) & SDL_WINDOW_INPUT_FOCUS) != 0; }
bool Window::isFullscreen() const { return (SDL_GetWindowFlags(sdl(handle_)) & SDL_WINDOW_FULLSCREEN) != 0; }

void Window::setTitle(std::string_view title) {
    const std::string t(title);
    SDL_SetWindowTitle(sdl(handle_), t.c_str());
}

void Window::setFullscreen(bool fullscreen) { SDL_SetWindowFullscreen(sdl(handle_), fullscreen); }

void Window::setSize(u32 width, u32 height) {
    SDL_SetWindowSize(sdl(handle_), static_cast<int>(width), static_cast<int>(height));
}

} // namespace iroha
