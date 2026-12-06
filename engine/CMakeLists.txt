configure_file(version.hpp.in "${CMAKE_CURRENT_BINARY_DIR}/generated/iroha/version.hpp" @ONLY)

add_library(iroha STATIC
    src/core/assert.cpp
    src/core/expected.cpp
    src/core/log.cpp
    src/core/paths.cpp
    src/core/time.cpp
    src/platform/event_bus.cpp
    src/platform/input.cpp
    src/platform/sdl_platform.cpp
    src/platform/window.cpp
    src/app/application.cpp
)
add_library(iroha::iroha ALIAS iroha)

target_include_directories(iroha
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_BINARY_DIR}/generated"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")

target_link_libraries(iroha
    PUBLIC
        glm::glm
        tl::expected
        EnTT::EnTT
    PRIVATE
        SDL3::SDL3)

target_compile_definitions(iroha
    PUBLIC
        GLM_FORCE_DEPTH_ZERO_TO_ONE   # Vulkan clip space depth is [0, 1]
        GLM_FORCE_RADIANS
        GLM_ENABLE_EXPERIMENTAL
    PRIVATE
        IROHA_BUILD_SHADER_DIR="${IROHA_SHADER_OUTPUT_DIR}")

iroha_set_target_options(iroha)

# Engine shaders must be compiled before anything that runs the engine.
add_dependencies(iroha iroha_engine_shaders)
