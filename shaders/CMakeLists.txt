# Engine shaders. Modules under iroha/ are importable libraries (no entry points);
# files under passes/ declare entry points and are compiled to SPIR-V.

set(engine_passes
    passes/fullscreen.slang
    passes/blit.slang
    passes/cull.slang
    passes/mesh.slang
    passes/clusters.slang
    passes/shadow.slang
    passes/sky.slang
    passes/fog.slang
    passes/oit.slang
    passes/caustics.slang
    passes/environment.slang
    passes/post.slang
    passes/post_dof.slang
    passes/post_motion_blur.slang
    passes/post_bloom.slang
    passes/post_flare.slang
    passes/post_spikes.slang
    passes/post_quantize.slang
    passes/post_oklab.slang
    passes/ocean.slang
    passes/ocean_shore.slang
    passes/shallow_water.slang
    passes/ground_puffs.slang
    passes/ground_tracks.slang
    passes/water_spray.slang
    passes/water_stream.slang
    passes/sun_shafts.slang
    passes/clouds.slang
    passes/depth_copy.slang
    passes/skinning.slang
    passes/subsurface.slang
    passes/light_sources.slang
    passes/reflections.slang
    passes/ray_reflections.slang
    passes/gi.slang
    passes/wind.slang
)

# A pass missing from the list would still work in builds that can compile shaders at run time
# (IROHA_SHADER_HOT_RELOAD) and fail in all others, so refuse to configure.
file(GLOB pass_files CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "passes/*.slang")
list(REMOVE_ITEM pass_files ${engine_passes})
if(pass_files)
    message(FATAL_ERROR "shaders/CMakeLists.txt does not list ${pass_files}")
endif()

iroha_add_shaders(iroha_engine_shaders
    BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
    SOURCES ${engine_passes})

# Make the library modules visible in IDEs.
target_sources(iroha_engine_shaders PRIVATE
    iroha/common.slang
    iroha/bindless.slang
    iroha/pbr.slang
    iroha/scene.slang
    iroha/lighting.slang
    iroha/fog.slang
    iroha/clouds.slang
    iroha/cloud_density.slang
    iroha/cloud_shadows.slang
    iroha/gi.slang
    iroha/rays.slang
    iroha/screen_trace.slang
    iroha/airborne.slang
    iroha/caustics.slang
    iroha/tonemap.slang
    iroha/display.slang
    iroha/oklab.slang
    iroha/postfx.slang
    iroha/custom.slang)
