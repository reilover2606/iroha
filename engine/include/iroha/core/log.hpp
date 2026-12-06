#pragma once

/// @file log.hpp
/// @brief Thread-safe logging with pluggable sinks.
///
/// @code
/// iroha::log::info("Loaded {} meshes in {:.2f} ms", count, ms);
/// auto id = iroha::log::addSink([](iroha::LogLevel lvl, std::string_view msg) { ... });
/// iroha::log::removeSink(id);
/// @endcode

#include "iroha/core/types.hpp"

#include <format>
#include <functional>
#include <string>
#include <string_view>

namespace iroha {

/// @brief Severity of a log message. Messages below the global level are discarded.
enum class LogLevel : u8 { Trace, Debug, Info, Warn, Error, Fatal, Off };

/// @brief A log sink receives every message that passes the level filter.
/// @param level   severity
/// @param message the formatted message, without timestamp or level prefix
/// Sinks may be called from any thread, but never concurrently (calls are serialized).
using LogSink = std::function<void(LogLevel level, std::string_view message)>;

/// @brief Handle returned by log::addSink.
using LogSinkId = u32;

/// @brief Short, upper-case name of a level ("INFO", "WARN", ...).
[[nodiscard]] std::string_view toString(LogLevel level);

namespace log {

/// @brief Set the minimum level that is emitted. Default: Debug in debug builds, Info otherwise.
void setLevel(LogLevel level);
[[nodiscard]] LogLevel level();

/// @brief Register an extra sink. The built-in console sink stays active unless disabled.
LogSinkId addSink(LogSink sink);
void removeSink(LogSinkId id);

/// @brief Enable/disable the built-in stderr console sink.
void setConsoleEnabled(bool enabled);

/// @brief Emit an already formatted message.
void write(LogLevel level, std::string_view message);

[[nodiscard]] inline bool enabled(LogLevel lvl) { return lvl >= level(); }

template <class... Args>
void trace(std::format_string<Args...> fmt, Args&&... args) {
    if (enabled(LogLevel::Trace)) write(LogLevel::Trace, std::format(fmt, std::forward<Args>(args)...));
}
template <class... Args>
void debug(std::format_string<Args...> fmt, Args&&... args) {
    if (enabled(LogLevel::Debug)) write(LogLevel::Debug, std::format(fmt, std::forward<Args>(args)...));
}
template <class... Args>
void info(std::format_string<Args...> fmt, Args&&... args) {
    if (enabled(LogLevel::Info)) write(LogLevel::Info, std::format(fmt, std::forward<Args>(args)...));
}
template <class... Args>
void warn(std::format_string<Args...> fmt, Args&&... args) {
    if (enabled(LogLevel::Warn)) write(LogLevel::Warn, std::format(fmt, std::forward<Args>(args)...));
}
template <class... Args>
void error(std::format_string<Args...> fmt, Args&&... args) {
    if (enabled(LogLevel::Error)) write(LogLevel::Error, std::format(fmt, std::forward<Args>(args)...));
}
template <class... Args>
void fatal(std::format_string<Args...> fmt, Args&&... args) {
    if (enabled(LogLevel::Fatal)) write(LogLevel::Fatal, std::format(fmt, std::forward<Args>(args)...));
}

} // namespace log
} // namespace iroha
