#include "sdl_platform.hpp"

#include "iroha/core/log.hpp"

#define SDL_MAIN_HANDLED
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

namespace iroha::platform {

namespace {
int gInitCount = 0;

KeyMods translateMods(SDL_Keymod m) {
    KeyMods out = KeyMods::None;
    if (m & SDL_KMOD_SHIFT) out = out | KeyMods::Shift;
    if (m & SDL_KMOD_CTRL) out = out | KeyMods::Ctrl;
    if (m & SDL_KMOD_ALT) out = out | KeyMods::Alt;
    if (m & SDL_KMOD_GUI) out = out | KeyMods::Super;
    if (m & SDL_KMOD_CAPS) out = out | KeyMods::CapsLock;
    if (m & SDL_KMOD_NUM) out = out | KeyMods::NumLock;
    return out;
}
} // namespace

Expected<void> initialize() {
    if (gInitCount++ > 0) return {};
    SDL_SetMainReady();
    SDL_SetHint(SDL_HINT_APP_NAME, "iroha");
    // Closing the window must be vetoable (WindowCloseRequestedEvent), so SDL must not
    // synthesize a quit on its own when the last window is asked to close.
    SDL_SetHint(SDL_HINT_QUIT_ON_LAST_WINDOW_CLOSE, "0");
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
        --gInitCount;
        return makeError(ErrorCode::PlatformError, "SDL_Init failed: {}", SDL_GetError());
    }
    const int v = SDL_GetVersion();
    log::info("SDL {}.{}.{} initialized, video driver '{}'", SDL_VERSIONNUM_MAJOR(v),
              SDL_VERSIONNUM_MINOR(v), SDL_VERSIONNUM_MICRO(v),
              SDL_GetCurrentVideoDriver() ? SDL_GetCurrentVideoDriver() : "none");
    return {};
}

void shutdown() {
    if (gInitCount == 0) return;
    if (--gInitCount == 0) SDL_Quit();
}

void sleepMilliseconds(u32 ms) { SDL_Delay(ms); }

std::optional<Event> translate(const SDL_Event& e, u32 windowId) {
    auto ours = [&](SDL_WindowID id) { return id == 0 || id == windowId; };

    switch (e.type) {
    case SDL_EVENT_QUIT:
        return Event{WindowCloseRequestedEvent{}};
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        if (!ours(e.window.windowID)) return std::nullopt;
        return Event{WindowCloseRequestedEvent{}};
    case SDL_EVENT_WINDOW_RESIZED:
        if (!ours(e.window.windowID)) return std::nullopt;
        return Event{WindowResizedEvent{static_cast<u32>(e.window.data1), static_cast<u32>(e.window.data2)}};
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
        if (!ours(e.window.windowID)) return std::nullopt;
        return Event{FramebufferResizedEvent{static_cast<u32>(e.window.data1), static_cast<u32>(e.window.data2)}};
    case SDL_EVENT_WINDOW_MINIMIZED:
        return Event{WindowMinimizedEvent{}};
    case SDL_EVENT_WINDOW_RESTORED:
        return Event{WindowRestoredEvent{}};
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
        return Event{WindowFocusEvent{true}};
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        return Event{WindowFocusEvent{false}};
    case SDL_EVENT_KEY_DOWN:
    case SDL_EVENT_KEY_UP:
        return Event{KeyEvent{static_cast<Key>(e.key.scancode), translateMods(e.key.mod),
                              e.type == SDL_EVENT_KEY_DOWN, e.key.repeat}};
    case SDL_EVENT_TEXT_INPUT:
        return Event{TextInputEvent{e.text.text ? e.text.text : ""}};
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP:
        return Event{MouseButtonEvent{static_cast<MouseButton>(e.button.button),
                                      e.type == SDL_EVENT_MOUSE_BUTTON_DOWN, e.button.clicks,
                                      e.button.x, e.button.y}};
    case SDL_EVENT_MOUSE_MOTION:
        return Event{MouseMoveEvent{e.motion.x, e.motion.y, e.motion.xrel, e.motion.yrel}};
    case SDL_EVENT_MOUSE_WHEEL: {
        const f32 flip = e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -1.f : 1.f;
        return Event{MouseWheelEvent{e.wheel.x * flip, e.wheel.y * flip}};
    }
    case SDL_EVENT_DROP_FILE:
        return Event{FileDropEvent{e.drop.data ? e.drop.data : ""}};
    default:
        return std::nullopt;
    }
}

} // namespace iroha::platform
