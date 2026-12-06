# Shared Slang compilation code (also linked by the engine for hot reload).
add_library(iroha_slang_compiler STATIC slang_compiler.cpp)
target_include_directories(iroha_slang_compiler PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(iroha_slang_compiler PUBLIC iroha::slang)
set_target_properties(iroha_slang_compiler PROPERTIES POSITION_INDEPENDENT_CODE ON)
iroha_set_target_options(iroha_slang_compiler)

add_executable(iroha_shaderc main.cpp)
target_link_libraries(iroha_shaderc PRIVATE iroha_slang_compiler)
iroha_set_target_options(iroha_shaderc)
iroha_copy_slang_runtime(iroha_shaderc)
