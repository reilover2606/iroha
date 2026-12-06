#pragma once

/// @file event.hpp
/// @brief Platform events and the EventBus used to subscribe to them.
///
/// Every frame the application pumps OS events, translates them into `Event`
/// values and delivers each one, in order, to:
///   1. engine-internal consumers (the debug UI, once it exists)
///   2. `Application::onEvent`
///   3. EventBus listeners, in subscription order
/// Delivery stops as soon as a consumer sets `event.handled = true`.

#include "iroha/core/types.hpp"
#include "iroha/platform/key.hpp"

#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace iroha {

/// The user asked to close the window. If nothing marks the event handled, the
/// application quits; set `handled = true` to veto (e.g. to show a save prompt).
struct WindowCloseRequestedEvent {};
/// Logical window size changed (in screen coordinates).
struct WindowResizedEvent { u32 width = 0; u32 height = 0; };
/// Drawable size changed (in pixels). Render targets should follow this one.
struct FramebufferResizedEvent { u32 width = 0; u32 height = 0; };
struct WindowMinimizedEvent {};
struct WindowRestoredEvent {};
struct WindowFocusEvent { bool focused = false; };

struct KeyEvent {
    Key key = Key::Unknown;
    KeyMods mods = KeyMods::None;
    bool pressed = false; ///< true on press, false on release
    bool repeat = false;  ///< OS auto-repeat
};

/// UTF-8 text typed by the user (respects layout and IME). Use for text fields, not controls.
struct TextInputEvent { std::string text; };

struct MouseButtonEvent {
    MouseButton button = MouseButton::Left;
    bool pressed = false;
    u8 clicks = 1; ///< 1 single, 2 double click, ...
    f32 x = 0.f;   ///< window coordinates
    f32 y = 0.f;
};

struct MouseMoveEvent {
    f32 x = 0.f, y = 0.f;   ///< window coordinates
    f32 dx = 0.f, dy = 0.f; ///< relative motion (valid in relative mouse mode too)
};

struct MouseWheelEvent { f32 dx = 0.f; f32 dy = 0.f; };

/// A file was dropped onto the window (handy for loading models).
struct FileDropEvent { std::string path; };

using EventData = std::variant<
    WindowCloseRequestedEvent, WindowResizedEvent, FramebufferResizedEvent,
    WindowMinimizedEvent, WindowRestoredEvent, WindowFocusEvent,
    KeyEvent, TextInputEvent, MouseButtonEvent, MouseMoveEvent, MouseWheelEvent,
    FileDropEvent>;

/// @brief A platform event plus a `handled` flag that stops further delivery.
struct Event {
    EventData data;
    bool handled = false;

    template <class T>
    [[nodiscard]] bool is() const { return std::holds_alternative<T>(data); }

    /// @return pointer to the payload if it is a `T`, else nullptr.
    template <class T>
    [[nodiscard]] const T* as() const { return std::get_if<T>(&data); }
};

/// @brief Handle returned by EventBus subscriptions.
using ListenerId = u32;

/// @brief Callback-based event subscription.
///
/// @code
/// auto id = app.events().on<KeyEvent>([](const KeyEvent& k) {
///     if (k.pressed && k.key == Key::F5) reloadShaders();
/// });
/// // Return bool from the callback to mark the event handled:
/// app.events().on<MouseButtonEvent>([&](const MouseButtonEvent& m) { return gizmo.tryGrab(m); });
/// app.events().unsubscribe(id);
/// @endcode
///
/// Subscribing or unsubscribing from inside a callback is allowed; the change takes
/// effect for the next event.
class EventBus {
public:
    using Callback = std::function<void(Event&)>;

    /// @brief Receive every event.
    ListenerId subscribe(Callback callback);

    /// @brief Receive only events whose payload is `T`.
    /// `fn` is `void(const T&)` or `bool(const T&)`; returning true marks the event handled.
    template <class T, class F>
    ListenerId on(F&& fn) {
        return subscribe([f = std::forward<F>(fn)](Event& e) {
            if (const T* payload = e.as<T>()) {
                if constexpr (std::is_same_v<std::invoke_result_t<F&, const T&>, bool>) {
                    if (f(*payload)) e.handled = true;
                } else {
                    f(*payload);
                }
            }
        });
    }

    void unsubscribe(ListenerId id);

    /// @brief Deliver `event` to listeners until one marks it handled.
    void dispatch(Event& event);

    [[nodiscard]] usize listenerCount() const;

private:
    struct Listener {
        ListenerId id;
        Callback callback;
        bool removed = false;
    };
    std::vector<Listener> listeners_;
    std::vector<Listener> pending_;
    ListenerId nextId_ = 1;
    u32 dispatchDepth_ = 0;
};

} // namespace iroha
