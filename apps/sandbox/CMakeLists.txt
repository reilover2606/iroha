iroha_add_shaders(iroha_sandbox_shaders
    BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    SOURCES
        shaders/sandbox/scene.slang
        shaders/sandbox/tonemap.slang
)

add_executable(iroha_sandbox main.cpp)
target_link_libraries(iroha_sandbox PRIVATE iroha::iroha)
target_compile_definitions(iroha_sandbox PRIVATE
    # Watched for hot reload in development builds.
    SANDBOX_SHADER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
add_dependencies(iroha_sandbox iroha_sandbox_shaders)
iroha_set_target_options(iroha_sandbox)
if(IROHA_SHADER_HOT_RELOAD)
    iroha_copy_slang_runtime(iroha_sandbox)
endif()
