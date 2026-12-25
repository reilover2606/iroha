cmake_minimum_required(VERSION 3.25)

project(iroha
    VERSION 0.1.0
    DESCRIPTION "iroha - a Vulkan 3D rendering and simulation engine"
    LANGUAGES C CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(IROHA_BUILD_SANDBOX         "Build the sandbox demo application"            ON)
option(IROHA_WARNINGS_AS_ERRORS    "Treat compiler warnings as errors"             OFF)
option(IROHA_LUA                   "Build iroha::lua, the engine's functions for Lua scripts" ON)
set(IROHA_LUA_TARGET "lua::lua" CACHE STRING "The CMake target of your Lua 5.4, for iroha::lua")
option(IROHA_SHADER_DEBUG_INFO     "Embed debug info in compiled SPIR-V"           ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# All executables land in one folder so that runtime libraries (Slang) can sit
# next to them. Multi-config generators get one sub-folder per configuration.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/$<CONFIG>")

include(IrohaCompilerOptions)
include(IrohaSlang)
include(IrohaShaders)

# ---------------------------------------------------------------------------
# Third-party packages (provided by Conan, see conanfile.py)
# ---------------------------------------------------------------------------
find_package(VulkanHeaders REQUIRED)
find_package(volk REQUIRED)
find_package(vk-bootstrap REQUIRED)
find_package(VulkanMemoryAllocator REQUIRED)
find_package(SDL3 REQUIRED)
find_package(miniaudio REQUIRED)
find_package(Jolt REQUIRED)
find_package(glm REQUIRED)
find_package(EnTT REQUIRED)
find_package(imgui REQUIRED)
find_package(tl-expected REQUIRED)
find_package(fastgltf REQUIRED)
find_package(simdjson REQUIRED)
find_package(stb REQUIRED)
find_package(meshoptimizer REQUIRED)
find_package(Ktx REQUIRED)
if(IROHA_LUA AND NOT TARGET ${IROHA_LUA_TARGET})
    find_package(lua CONFIG QUIET)
    if(NOT TARGET ${IROHA_LUA_TARGET})
        # Not an error: an application that does not use scripts need not have Lua.
        message(STATUS "iroha: no Lua (target ${IROHA_LUA_TARGET}), so no iroha::lua. See IROHA_LUA in docs/building.md")
        set(IROHA_LUA OFF)
    endif()
endif()

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
add_subdirectory(tools/shaderc)
add_subdirectory(shaders)
add_subdirectory(engine)

if(IROHA_BUILD_SANDBOX)
    add_subdirectory(apps/sandbox)
endif()
