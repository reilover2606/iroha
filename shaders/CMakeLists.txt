# Engine shaders. Modules under iroha/ are importable libraries (no entry points);
# files under passes/ declare entry points and are compiled to SPIR-V.

iroha_add_shaders(iroha_engine_shaders
    BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
    SOURCES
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
        passes/sun_shafts.slang
        passes/depth_copy.slang
        passes/skinning.slang
        passes/subsurface.slang
        passes/light_sources.slang
        passes/reflections.slang
        passes/gi.slang
)

# Make the library modules visible in IDEs.
target_sources(iroha_engine_shaders PRIVATE
    iroha/common.slang
    iroha/bindless.slang
    iroha/pbr.slang
    iroha/scene.slang
    iroha/lighting.slang
    iroha/fog.slang
    iroha/gi.slang
    iroha/caustics.slang
    iroha/tonemap.slang
    iroha/display.slang
    iroha/oklab.slang
    iroha/postfx.slang
    iroha/custom.slang)
