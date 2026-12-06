#pragma once

/// @file paths.hpp
/// @brief Locating the executable, compiled shaders and other runtime files.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"

#include <filesystem>
#include <string_view>
#include <vector>

namespace iroha::paths {

/// @brief Folder that contains the running executable.
[[nodiscard]] std::filesystem::path executableDir();

/// @brief Folder that compiled SPIR-V is loaded from.
///
/// Resolution order:
///  1. a folder set with setShaderDir()
///  2. the IROHA_SHADER_DIR environment variable
///  3. `<executableDir>/shaders` if it exists
///  4. the build tree's shader output folder (development builds only)
[[nodiscard]] std::filesystem::path shaderDir();

/// @brief Override the shader folder (takes precedence over every other rule).
void setShaderDir(std::filesystem::path dir);

/// @brief `shaderDir() / relative`, e.g. `shaderPath("passes/fullscreen.spv")`.
[[nodiscard]] std::filesystem::path shaderPath(std::string_view relative);

/// @brief Read a whole file into memory.
[[nodiscard]] Expected<std::vector<u8>> readBinaryFile(const std::filesystem::path& path);

} // namespace iroha::paths
