# Shared compiler settings for every first-party iroha target.
#
#   iroha_set_target_options(<target>)
#
# Applies warning levels, platform defines and (optionally) warnings-as-errors.

function(iroha_set_target_options target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /W4 /permissive- /utf-8 /Zc:__cplusplus /Zc:preprocessor /MP)
        if(IROHA_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor
            -Woverloaded-virtual -Wcast-align
            # `VkFooInfo info{VK_STRUCTURE_TYPE_FOO_INFO};` is idiomatic Vulkan.
            -Wno-missing-field-initializers)
        if(IROHA_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()

    if(WIN32)
        target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    endif()
endfunction()
