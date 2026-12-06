add_executable(iroha_shaderc main.cpp)
target_link_libraries(iroha_shaderc PRIVATE iroha::slang)
iroha_set_target_options(iroha_shaderc)
iroha_copy_slang_runtime(iroha_shaderc)
