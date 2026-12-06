#pragma once

/// @file expected.hpp
/// @brief Error type and `Expected<T>` used at iroha API boundaries.
///
/// iroha targets C++20, so `Expected` is backed by tl::expected, which has the
/// same interface as C++23 `std::expected`.
///
/// @code
/// iroha::Expected<Texture> loadTexture(std::string_view path) {
///     if (!exists(path)) return iroha::makeError(iroha::ErrorCode::NotFound, "no file '{}'", path);
///     ...
/// }
/// auto tex = loadTexture("albedo.png");
/// if (!tex) iroha::log::error("{}", tex.error().message);
/// @endcode

#include "iroha/core/types.hpp"

#include <tl/expected.hpp>

#include <format>
#include <string>
#include <string_view>

namespace iroha {

/// @brief Broad category of a failure.
enum class ErrorCode : u16 {
    Unknown,
    InvalidArgument,
    NotFound,
    IoError,
    ParseError,
    PlatformError,   ///< windowing / OS failure (SDL)
    VulkanError,
    ShaderError,
    OutOfMemory,
    Unsupported,     ///< missing hardware or driver feature
};

[[nodiscard]] std::string_view toString(ErrorCode code);

/// @brief An error code with a human-readable message.
struct Error {
    ErrorCode code = ErrorCode::Unknown;
    std::string message;
};

template <class T>
using Expected = tl::expected<T, Error>;

using Unexpected = tl::unexpected<Error>;

/// @brief Build an error value to return from a function that yields `Expected<T>`.
[[nodiscard]] inline Unexpected makeError(ErrorCode code, std::string message) {
    return Unexpected(Error{code, std::move(message)});
}

/// @brief Formatting overload of makeError.
template <class... Args>
[[nodiscard]] Unexpected makeError(ErrorCode code, std::format_string<Args...> fmt, Args&&... args) {
    return Unexpected(Error{code, std::format(fmt, std::forward<Args>(args)...)});
}

} // namespace iroha
