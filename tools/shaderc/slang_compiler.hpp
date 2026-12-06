#pragma once

// Shared Slang -> SPIR-V compilation used by both the build-time tool (iroha_shaderc)
// and the engine's runtime shader hot-reload, so both produce identical code.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace iroha::shaderc {

struct CompileOptions {
    std::string inputPath;                                    ///< .slang module with entry points
    std::vector<std::string> includeDirs;                     ///< import / #include search paths
    std::vector<std::pair<std::string, std::string>> defines; ///< preprocessor macros
    bool debugInfo = false;
    int optimization = 2; ///< 0..3
};

struct CompileResult {
    bool success = false;
    std::vector<std::uint8_t> spirv;
    std::vector<std::string> dependencies; ///< absolute paths of imported source files (excluding input)
    std::string diagnostics;               ///< warnings and errors, possibly non-empty on success
};

/// Compile every entry point of a module into one SPIR-V 1.6 binary.
/// Not thread-safe: call from one thread at a time.
CompileResult compile(const CompileOptions& options);

} // namespace iroha::shaderc
