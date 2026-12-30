configure_file(version.hpp.in "${CMAKE_CURRENT_BINARY_DIR}/generated/iroha/version.hpp" @ONLY)

option(IROHA_SHADER_HOT_RELOAD "Link Slang into the engine for runtime shader recompilation" ON)

add_library(iroha STATIC
    src/audio/audio.cpp
    src/audio/miniaudio_impl.cpp
    src/audio/natural_sounds.cpp
    src/audio/reverb.cpp
    src/audio/world_sounds.cpp
    src/core/assert.cpp
    src/core/expected.cpp
    src/core/log.cpp
    src/core/math.cpp
    src/core/paths.cpp
    src/core/time.cpp
    src/physics/physics_geometry.cpp
    src/physics/rail_mesh.cpp
    src/physics/rail_track.cpp
    src/physics/railway.cpp
    src/physics/water_physics.cpp
    src/platform/event_bus.cpp
    src/platform/input.cpp
    src/platform/sdl_platform.cpp
    src/platform/window.cpp
    src/render/bindless.cpp
    src/render/deletion_queue.cpp
    src/render/device.cpp
    src/render/geometry_buffer.cpp
    src/render/gpu_scene.cpp
    src/render/ray_scene.cpp
    src/render/shadow_cache.cpp
    src/render/global_illumination.cpp
    src/render/clouds.cpp
    src/render/cloud_field.cpp
    src/render/cloud_renderer.cpp
    src/scene/scene.cpp
    src/scene/animation.cpp
    src/scene/scene_physics.cpp
    src/scene/garment.cpp
    src/scene/scene_cloth.cpp
    src/scene/scene_garment.cpp
    src/scene/scene_ragdoll.cpp
    src/scene/scene_vehicle.cpp
    src/scene/scene_rail.cpp
    src/scene/dents.cpp
    src/scene/scene_damage.cpp
    src/render/gui_layer.cpp
    src/render/pass_hooks.cpp
    src/render/pipeline.cpp
    src/render/post_process.cpp
    src/render/ocean.cpp
    src/render/ocean_shore.cpp
    src/render/ocean_surface.cpp
    src/render/shallow_water.cpp
    src/render/ground_effects.cpp
    src/render/water_spray.cpp
    src/render/water_stream.cpp
    src/render/render_graph.cpp
    src/render/renderer.cpp
    src/render/screenshot.cpp
    src/render/swapchain.cpp
    src/render/vma_impl.cpp
    src/render/vulkan_utils.cpp
    src/assets/gltf_loader.cpp
    src/assets/image.cpp
    src/assets/mesh_clusters.cpp
    src/assets/palette.cpp
    src/assets/ktx.cpp
    src/app/application.cpp
)
add_library(iroha::iroha ALIAS iroha)

# Dear ImGui platform/renderer backends ship as sources in the Conan package.
set(IROHA_IMGUI_BINDINGS "${imgui_PACKAGE_FOLDER_DEBUG}${imgui_PACKAGE_FOLDER_RELEASE}${imgui_PACKAGE_FOLDER_RELWITHDEBINFO}${imgui_PACKAGE_FOLDER_MINSIZEREL}/res/bindings")
if(NOT EXISTS "${IROHA_IMGUI_BINDINGS}/imgui_impl_vulkan.cpp")
    message(FATAL_ERROR "iroha: Dear ImGui backends not found in '${IROHA_IMGUI_BINDINGS}'")
endif()
target_sources(iroha PRIVATE
    "${IROHA_IMGUI_BINDINGS}/imgui_impl_sdl3.cpp"
    "${IROHA_IMGUI_BINDINGS}/imgui_impl_vulkan.cpp")
set_source_files_properties(
    "${IROHA_IMGUI_BINDINGS}/imgui_impl_sdl3.cpp"
    "${IROHA_IMGUI_BINDINGS}/imgui_impl_vulkan.cpp"
    PROPERTIES SKIP_LINTING ON COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/W0,-w>")

# miniaudio and stb_vorbis, compiled in one file.
# Splitting meshes takes ten times as long without optimization, and the sea is computed all the time.
if(NOT MSVC)
    set_source_files_properties(src/assets/mesh_clusters.cpp src/render/ocean_surface.cpp src/render/ocean_shore.cpp src/physics/cloth_body.cpp src/physics/cloth_solver.cpp src/scene/garment.cpp src/scene/scene_garment.cpp PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Debug>:-O2>")
endif()
set_source_files_properties(src/audio/miniaudio_impl.cpp
    PROPERTIES SKIP_LINTING ON COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/W0,-w>")

# Jolt Physics is compiled for AVX2 and without RTTI, and whoever includes it must be too: so these
# files do, on their own.
add_library(iroha_physics OBJECT src/physics/cloth_body.cpp src/physics/cloth_solver.cpp src/physics/physics.cpp)
target_include_directories(iroha_physics PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(iroha_physics PRIVATE glm::glm tl::expected Jolt::Jolt)
target_compile_definitions(iroha_physics PRIVATE
    JPH_NO_DEBUG # the package is a release build
    GLM_FORCE_DEPTH_ZERO_TO_ONE GLM_FORCE_RADIANS GLM_ENABLE_EXPERIMENTAL)
target_compile_options(iroha_physics PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/GR-,-fno-rtti>)
set_target_properties(iroha_physics PROPERTIES POSITION_INDEPENDENT_CODE ON)
iroha_set_target_options(iroha_physics)
target_sources(iroha PRIVATE $<TARGET_OBJECTS:iroha_physics>)

target_include_directories(iroha
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_BINARY_DIR}/generated"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${IROHA_IMGUI_BINDINGS}")

target_link_libraries(iroha
    PUBLIC
        glm::glm
        tl::expected
        EnTT::EnTT
        volk::volk
        GPUOpen::VulkanMemoryAllocator
        imgui::imgui
    PRIVATE
        vk-bootstrap::vk-bootstrap
        SDL3::SDL3
        miniaudio::miniaudio
        $<LINK_ONLY:Jolt::Jolt>
        fastgltf::fastgltf
        simdjson::simdjson
        stb::stb
        meshoptimizer::meshoptimizer
        KTX::ktx)

target_compile_definitions(iroha
    PUBLIC
        VK_NO_PROTOTYPES              # Vulkan entry points come from volk
        GLM_FORCE_DEPTH_ZERO_TO_ONE   # Vulkan clip space depth is [0, 1]
        GLM_FORCE_RADIANS
        GLM_ENABLE_EXPERIMENTAL
    PRIVATE
        IMGUI_IMPL_VULKAN_USE_VOLK
        IROHA_BUILD_SHADER_DIR="${IROHA_SHADER_OUTPUT_DIR}")

if(IROHA_SHADER_HOT_RELOAD)
    target_link_libraries(iroha PRIVATE iroha_slang_compiler)
    target_compile_definitions(iroha PRIVATE
        IROHA_HAS_SLANG_RUNTIME=1
        # Development builds watch the engine's own shader sources.
        IROHA_ENGINE_SHADER_SOURCE_DIR="${IROHA_ENGINE_SHADER_DIR}")
else()
    target_compile_definitions(iroha PRIVATE IROHA_HAS_SLANG_RUNTIME=0)
endif()

iroha_set_target_options(iroha)

# Engine shaders must be compiled before anything that runs the engine.
add_dependencies(iroha iroha_engine_shaders)

# ---------------------------------------------------------------------------
# iroha::lua: the engine's functions for Lua scripts. A library of its own, so that an engine
# without scripts needs no Lua.
# ---------------------------------------------------------------------------
if(IROHA_LUA)
    add_library(iroha_lua STATIC
        src/script/lua_api.cpp
        src/script/lua_math.cpp
        src/script/lua_cloth.cpp
        src/script/lua_physics.cpp
        src/script/lua_rail.cpp
        src/script/lua_scene.cpp
        src/script/lua_sound.cpp
        src/script/lua_support.cpp)
    add_library(iroha::lua ALIAS iroha_lua)
    target_link_libraries(iroha_lua PUBLIC iroha::iroha ${IROHA_LUA_TARGET})
    iroha_set_target_options(iroha_lua)
endif()
