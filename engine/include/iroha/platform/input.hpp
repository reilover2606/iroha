#pragma once

/// @file input.hpp
/// @brief Polled keyboard and mouse state.
///
/// "Pressed" and "released" are edge flags for the current *rendered* frame: they are
/// true for exactly one frame. Because a frame can run zero or several fixed steps,
/// read edges in `onUpdate`, and read levels (`isKeyDown`) in `onFixedUpdate`.

#include "iroha/core/types.hpp"
#include "iroha/platform/key.hpp"

#include <glm/vec2.hpp>

#include <array>

namespace iroha {

class Window;
struct Event;

class Input {
public:
    [[nodiscard]] bool isKeyDown(Key key) const;
    [[nodiscard]] bool wasKeyPressed(Key key) const;  ///< went down this frame
    [[nodiscard]] bool wasKeyReleased(Key key) const; ///< went up this frame

    [[nodiscard]] bool isMouseDown(MouseButton button) const;
    [[nodiscard]] bool wasMousePressed(MouseButton button) const;
    [[nodiscard]] bool wasMouseReleased(MouseButton button) const;

    /// @brief Cursor position in window coordinates.
    [[nodiscard]] glm::vec2 mousePosition() const { return mousePos_; }
    /// @brief Accumulated mouse motion this frame (works in relative mode).
    [[nodiscard]] glm::vec2 mouseDelta() const { return mouseDelta_; }
    /// @brief Accumulated wheel motion this frame (+y = away from the user).
    [[nodiscard]] glm::vec2 wheelDelta() const { return wheelDelta_; }

    [[nodiscard]] KeyMods mods() const { return mods_; }

    /// @brief Hide the cursor and report unbounded relative motion (FPS-style mouse look).
    void setRelativeMouseMode(bool enabled);
    [[nodiscard]] bool relativeMouseMode() const { return relative_; }

    // -- Engine internal ---------------------------------------------------
    void attach(Window* window) { window_ = window; }
    void beginFrame();
    void process(const Event& event);
    void releaseAll(); ///< called on focus loss so keys do not stick

private:
    enum : u8 { kDown = 1, kPressed = 2, kReleased = 4 };
    std::array<u8, kKeyCount> keys_{};
    std::array<u8, kMouseButtonCount> buttons_{};
    glm::vec2 mousePos_{0.f};
    glm::vec2 mouseDelta_{0.f};
    glm::vec2 wheelDelta_{0.f};
    KeyMods mods_ = KeyMods::None;
    bool relative_ = false;
    Window* window_ = nullptr;
};

} // namespace iroha
