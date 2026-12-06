#include "iroha/core/paths.hpp"

#include <SDL3/SDL_filesystem.h>

#include <cstdlib>
#include <fstream>
#include <mutex>

namespace iroha::paths {

namespace {
std::mutex gMutex;
std::filesystem::path gShaderOverride;
} // namespace

std::filesystem::path executableDir() {
    // SDL caches this internally; the string is owned by SDL.
    if (const char* base = SDL_GetBasePath()) {
        return std::filesystem::path(base);
    }
    return std::filesystem::current_path();
}

void setShaderDir(std::filesystem::path dir) {
    std::lock_guard lock(gMutex);
    gShaderOverride = std::move(dir);
}

std::filesystem::path shaderDir() {
    {
        std::lock_guard lock(gMutex);
        if (!gShaderOverride.empty()) return gShaderOverride;
    }
    if (const char* env = std::getenv("IROHA_SHADER_DIR"); env && *env) {
        return std::filesystem::path(env);
    }
    std::error_code ec;
    auto local = executableDir() / "shaders";
    if (std::filesystem::is_directory(local, ec)) return local;
#ifdef IROHA_BUILD_SHADER_DIR
    return std::filesystem::path(IROHA_BUILD_SHADER_DIR);
#else
    return local;
#endif
}

std::filesystem::path shaderPath(std::string_view relative) {
    return shaderDir() / std::filesystem::path(relative);
}

Expected<std::vector<u8>> readBinaryFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return makeError(ErrorCode::NotFound, "cannot open '{}'", path.string());
    const auto size = file.tellg();
    if (size < 0) return makeError(ErrorCode::IoError, "cannot size '{}'", path.string());
    std::vector<u8> bytes(static_cast<usize>(size));
    file.seekg(0);
    if (!bytes.empty() && !file.read(reinterpret_cast<char*>(bytes.data()), size)) {
        return makeError(ErrorCode::IoError, "failed reading '{}'", path.string());
    }
    return bytes;
}

} // namespace iroha::paths
