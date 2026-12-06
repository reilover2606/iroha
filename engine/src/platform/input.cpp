#include "iroha/platform/input.hpp"
#include "iroha/platform/event.hpp"
#include "iroha/platform/window.hpp"

#include <SDL3/SDL_keyboard.h>
#include <SDL3/SDL_mouse.h>
#include <SDL3/SDL_scancode.h>

namespace iroha {

// Key values are SDL scancodes; spot-check the mapping so a mismatch fails to compile.
static_assert(static_cast<int>(Key::A) == SDL_SCANCODE_A);
static_assert(static_cast<int>(Key::Num0) == SDL_SCANCODE_0);
static_assert(static_cast<int>(Key::Return) == SDL_SCANCODE_RETURN);
static_assert(static_cast<int>(Key::Slash) == SDL_SCANCODE_SLASH);
static_assert(static_cast<int>(Key::F12) == SDL_SCANCODE_F12);
static_assert(static_cast<int>(Key::Up) == SDL_SCANCODE_UP);
static_assert(static_cast<int>(Key::KpPeriod) == SDL_SCANCODE_KP_PERIOD);
static_assert(static_cast<int>(Key::RightSuper) == SDL_SCANCODE_RGUI);
static_assert(kKeyCount >= SDL_SCANCODE_COUNT);
static_assert(static_cast<int>(MouseButton::X2) == SDL_BUTTON_X2);

std::string_view keyName(Key key) {
    const char* name = SDL_GetScancodeName(static_cast<SDL_Scancode>(key));
    return name ? std::string_view(name) : std::string_view();
}

namespace {
template <usize N>
u8 slot(const std::array<u8, N>& a, usize i) { return i < N ? a[i] : u8{0}; }
} // namespace

bool Input::isKeyDown(Key key) const { return slot(keys_, static_cast<usize>(key)) & kDown; }
bool Input::wasKeyPressed(Key key) const { return slot(keys_, static_cast<usize>(key)) & kPressed; }
bool Input::wasKeyReleased(Key key) const { return slot(keys_, static_cast<usize>(key)) & kReleased; }

bool Input::isMouseDown(MouseButton b) const { return slot(buttons_, static_cast<usize>(b)) & kDown; }
bool Input::wasMousePressed(MouseButton b) const { return slot(buttons_, static_cast<usize>(b)) & kPressed; }
bool Input::wasMouseReleased(MouseButton b) const { return slot(buttons_, static_cast<usize>(b)) & kReleased; }

void Input::setRelativeMouseMode(bool enabled) {
    if (window_ && SDL_SetWindowRelativeMouseMode(static_cast<SDL_Window*>(window_->nativeHandle()), enabled)) {
        relative_ = enabled;
    }
}

void Input::beginFrame() {
    for (auto& k : keys_) k = static_cast<u8>(k & kDown);
    for (auto& b : buttons_) b = static_cast<u8>(b & kDown);
    mouseDelta_ = glm::vec2(0.f);
    wheelDelta_ = glm::vec2(0.f);
}

void Input::releaseAll() {
    for (auto& k : keys_) k = static_cast<u8>((k & kDown) ? kReleased : 0);
    for (auto& b : buttons_) b = static_cast<u8>((b & kDown) ? kReleased : 0);
    mods_ = KeyMods::None;
}

void Input::process(const Event& event) {
    if (const auto* k = event.as<KeyEvent>()) {
        mods_ = k->mods;
        const auto i = static_cast<usize>(k->key);
        if (i >= keys_.size() || k->repeat) return;
        if (k->pressed) keys_[i] = static_cast<u8>(keys_[i] | kDown | kPressed);
        else keys_[i] = static_cast<u8>((keys_[i] & ~kDown) | kReleased);
    } else if (const auto* m = event.as<MouseButtonEvent>()) {
        const auto i = static_cast<usize>(m->button);
        if (i >= buttons_.size()) return;
        if (m->pressed) buttons_[i] = static_cast<u8>(buttons_[i] | kDown | kPressed);
        else buttons_[i] = static_cast<u8>((buttons_[i] & ~kDown) | kReleased);
    } else if (const auto* mv = event.as<MouseMoveEvent>()) {
        mousePos_ = {mv->x, mv->y};
        mouseDelta_ += glm::vec2(mv->dx, mv->dy);
    } else if (const auto* w = event.as<MouseWheelEvent>()) {
        wheelDelta_ += glm::vec2(w->dx, w->dy);
    } else if (const auto* f = event.as<WindowFocusEvent>()) {
        if (!f->focused) releaseAll();
    }
}

} // namespace iroha
