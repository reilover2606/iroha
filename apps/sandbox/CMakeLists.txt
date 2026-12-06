add_executable(iroha_sandbox main.cpp)
target_link_libraries(iroha_sandbox PRIVATE iroha::iroha)
iroha_set_target_options(iroha_sandbox)
