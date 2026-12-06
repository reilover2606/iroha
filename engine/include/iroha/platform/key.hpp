#pragma once

/// @file key.hpp
/// @brief Physical keyboard keys, mouse buttons and modifier flags.
///
/// `Key` values are USB HID usage codes (the same values as SDL scancodes), so they
/// name a *physical* location: `Key::W` is the key in the W position on a US layout,
/// which keeps WASD controls working on AZERTY and other layouts.

#include "iroha/core/types.hpp"

#include <string_view>

namespace iroha {

enum class Key : u16 {
    Unknown = 0,

    A = 4, B, C, D, E, F, G, H, I, J, K, L, M,
    N, O, P, Q, R, S, T, U, V, W, X, Y, Z,

    Num1 = 30, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9, Num0,

    Return = 40,
    Escape = 41,
    Backspace = 42,
    Tab = 43,
    Space = 44,
    Minus = 45,
    Equals = 46,
    LeftBracket = 47,
    RightBracket = 48,
    Backslash = 49,
    Semicolon = 51,
    Apostrophe = 52,
    Grave = 53,
    Comma = 54,
    Period = 55,
    Slash = 56,
    CapsLock = 57,

    F1 = 58, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,

    PrintScreen = 70,
    ScrollLock = 71,
    Pause = 72,
    Insert = 73,
    Home = 74,
    PageUp = 75,
    Delete = 76,
    End = 77,
    PageDown = 78,
    Right = 79,
    Left = 80,
    Down = 81,
    Up = 82,

    KpDivide = 84, KpMultiply = 85, KpMinus = 86, KpPlus = 87, KpEnter = 88,
    Kp1 = 89, Kp2, Kp3, Kp4, Kp5, Kp6, Kp7, Kp8, Kp9, Kp0, KpPeriod = 99,

    LeftCtrl = 224,
    LeftShift = 225,
    LeftAlt = 226,
    LeftSuper = 227,
    RightCtrl = 228,
    RightShift = 229,
    RightAlt = 230,
    RightSuper = 231,
};

/// @brief Number of slots needed to index any Key value.
inline constexpr usize kKeyCount = 512;

enum class MouseButton : u8 {
    Left = 1,
    Middle = 2,
    Right = 3,
    X1 = 4,
    X2 = 5,
};

inline constexpr usize kMouseButtonCount = 6;

/// @brief Modifier keys held during a key or mouse event (bit flags).
enum class KeyMods : u16 {
    None = 0,
    Shift = 1 << 0,
    Ctrl = 1 << 1,
    Alt = 1 << 2,
    Super = 1 << 3,
    CapsLock = 1 << 4,
    NumLock = 1 << 5,
};

[[nodiscard]] constexpr KeyMods operator|(KeyMods a, KeyMods b) {
    return static_cast<KeyMods>(static_cast<u16>(a) | static_cast<u16>(b));
}
[[nodiscard]] constexpr KeyMods operator&(KeyMods a, KeyMods b) {
    return static_cast<KeyMods>(static_cast<u16>(a) & static_cast<u16>(b));
}
/// @brief True if every flag in `wanted` is set in `mods`.
[[nodiscard]] constexpr bool hasMods(KeyMods mods, KeyMods wanted) {
    return (mods & wanted) == wanted;
}

/// @brief Human-readable key name, from the platform layer (e.g. "W", "Left Shift").
[[nodiscard]] std::string_view keyName(Key key);

} // namespace iroha
