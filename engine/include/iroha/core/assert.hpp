#pragma once

/// @file assert.hpp
/// @brief Assertion macros and the assert-failure hook.
///
/// - `IROHA_ASSERT(cond, fmt, args...)` checks only when asserts are enabled
///   (debug builds, or when IROHA_ENABLE_ASSERTS is defined).
/// - `IROHA_VERIFY(cond, fmt, args...)` always evaluates and checks `cond`.
/// - `IROHA_UNREACHABLE(fmt, args...)` marks code that must never run.
///
/// The message part is optional: `IROHA_ASSERT(ptr != nullptr);`

#include "iroha/core/types.hpp"

#include <format>
#include <functional>
#include <string>
#include <string_view>

namespace iroha {

/// @brief Information passed to the assert handler.
struct AssertInfo {
    std::string_view expression; ///< stringified condition
    std::string_view message;    ///< optional user message (may be empty)
    std::string_view file;
    int line = 0;
};

/// @brief Called when an assertion fails.
/// Return `true` to continue execution (the failure is ignored), `false` to abort.
using AssertHandler = std::function<bool(const AssertInfo&)>;

/// @brief Replace the assert handler. Pass an empty function to restore the default
/// (log the failure at Fatal level, break into the debugger if attached, then abort).
void setAssertHandler(AssertHandler handler);

namespace detail {
void assertFailed(std::string_view expr, std::string_view file, int line, const std::string& message);

inline std::string assertMessage() { return {}; }
template <class... Args>
std::string assertMessage(std::format_string<Args...> fmt, Args&&... args) {
    return std::format(fmt, std::forward<Args>(args)...);
}
} // namespace detail
} // namespace iroha

#if !defined(NDEBUG) && !defined(IROHA_ENABLE_ASSERTS)
    #define IROHA_ENABLE_ASSERTS 1
#endif

#define IROHA_VERIFY(cond, ...)                                                                    \
    do {                                                                                           \
        if (!(cond)) [[unlikely]] {                                                                \
            ::iroha::detail::assertFailed(#cond, __FILE__, __LINE__,                               \
                                          ::iroha::detail::assertMessage(__VA_ARGS__));            \
        }                                                                                          \
    } while (false)

#if defined(IROHA_ENABLE_ASSERTS) && IROHA_ENABLE_ASSERTS
    #define IROHA_ASSERT(cond, ...) IROHA_VERIFY(cond, __VA_ARGS__)
#else
    #define IROHA_ASSERT(cond, ...) ((void)0)
#endif

#define IROHA_UNREACHABLE(...)                                                                     \
    ::iroha::detail::assertFailed("unreachable", __FILE__, __LINE__,                               \
                                  ::iroha::detail::assertMessage(__VA_ARGS__))
