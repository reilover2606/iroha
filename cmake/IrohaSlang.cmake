# Locates (or downloads) the Slang shader compiler SDK and exposes it as the
# imported target `iroha::slang`.
#
# Slang is not distributed through ConanCenter, so it is resolved here, in this
# order:
#
#   1. IROHA_SLANG_ROOT (cache variable) or the SLANG_ROOT environment variable:
#      a folder with include/slang.h and lib/ (and bin/ on Windows).
#   2. The Vulkan SDK (VULKAN_SDK environment variable). SDK 1.3.296 and newer
#      ship Slang.
#   3. A prebuilt release downloaded from GitHub into the build tree
#      (IROHA_SLANG_DOWNLOAD=ON, the default), pinned to IROHA_SLANG_VERSION.
#
# Outputs:
#   iroha::slang             imported shared library target
#   IROHA_SLANG_RUNTIME_LIBS list of shared libraries that must sit next to
#                            executables that load Slang at runtime
#   iroha_copy_slang_runtime(<target>)  post-build copy of those libraries

set(IROHA_SLANG_VERSION "2026.23.1" CACHE STRING "Slang release used when downloading")
set(IROHA_SLANG_ROOT "" CACHE PATH "Folder of a Slang SDK (include/, lib/, bin/)")
option(IROHA_SLANG_DOWNLOAD "Download a prebuilt Slang release if none is found" ON)

function(_iroha_slang_try_root root out_found)
    set(${out_found} FALSE PARENT_SCOPE)
    if(NOT root OR NOT EXISTS "${root}")
        return()
    endif()

    find_path(_slang_inc slang.h
        PATHS "${root}"
        PATH_SUFFIXES include include/slang Include Include/slang
        NO_DEFAULT_PATH NO_CACHE)
    # Newer releases name the library slang-compiler, older ones slang.
    find_library(_slang_lib NAMES slang-compiler slang
        PATHS "${root}"
        PATH_SUFFIXES lib Lib lib64
        NO_DEFAULT_PATH NO_CACHE)

    if(NOT _slang_inc OR NOT _slang_lib)
        return()
    endif()

    get_filename_component(_slang_lib_dir "${_slang_lib}" DIRECTORY)
    if(WIN32)
        file(GLOB _slang_runtime "${root}/bin/slang*.dll" "${root}/Bin/slang*.dll")
        find_file(_slang_dll NAMES slang-compiler.dll slang.dll
            PATHS "${root}" PATH_SUFFIXES bin Bin NO_DEFAULT_PATH NO_CACHE)
    else()
        file(GLOB _slang_runtime "${_slang_lib_dir}/libslang*.so*" "${_slang_lib_dir}/libslang*.dylib")
    endif()

    set(IROHA_SLANG_INCLUDE_DIR "${_slang_inc}" PARENT_SCOPE)
    set(IROHA_SLANG_LIBRARY "${_slang_lib}" PARENT_SCOPE)
    set(IROHA_SLANG_DLL "${_slang_dll}" PARENT_SCOPE)
    set(IROHA_SLANG_RUNTIME_LIBS "${_slang_runtime}" PARENT_SCOPE)
    set(${out_found} TRUE PARENT_SCOPE)
endfunction()

set(_slang_found FALSE)
set(_slang_source "")

if(NOT _slang_found)
    set(_root "${IROHA_SLANG_ROOT}")
    if(NOT _root AND DEFINED ENV{SLANG_ROOT})
        set(_root "$ENV{SLANG_ROOT}")
    endif()
    _iroha_slang_try_root("${_root}" _slang_found)
    set(_slang_source "${_root}")
endif()

if(NOT _slang_found AND DEFINED ENV{VULKAN_SDK})
    _iroha_slang_try_root("$ENV{VULKAN_SDK}" _slang_found)
    set(_slang_source "Vulkan SDK at $ENV{VULKAN_SDK}")
endif()

if(NOT _slang_found AND IROHA_SLANG_DOWNLOAD)
    if(WIN32)
        set(_slang_os "windows")
    elseif(APPLE)
        set(_slang_os "macos")
    else()
        set(_slang_os "linux")
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        set(_slang_arch "aarch64")
    else()
        set(_slang_arch "x86_64")
    endif()

    set(_slang_name "slang-${IROHA_SLANG_VERSION}-${_slang_os}-${_slang_arch}")
    set(_slang_url "https://github.com/shader-slang/slang/releases/download/v${IROHA_SLANG_VERSION}/${_slang_name}.zip")
    set(_slang_dir "${CMAKE_BINARY_DIR}/_deps/${_slang_name}")

    if(NOT EXISTS "${_slang_dir}/.complete")
        message(STATUS "iroha: downloading Slang ${IROHA_SLANG_VERSION} from ${_slang_url}")
        file(DOWNLOAD "${_slang_url}" "${_slang_dir}.zip" STATUS _dl_status SHOW_PROGRESS)
        list(GET _dl_status 0 _dl_code)
        if(NOT _dl_code EQUAL 0)
            list(GET _dl_status 1 _dl_msg)
            message(FATAL_ERROR
                "iroha: could not download Slang (${_dl_msg}).\n"
                "Set IROHA_SLANG_ROOT to a local Slang SDK, or install the Vulkan SDK.")
        endif()
        file(ARCHIVE_EXTRACT INPUT "${_slang_dir}.zip" DESTINATION "${_slang_dir}")
        file(REMOVE "${_slang_dir}.zip")
        file(TOUCH "${_slang_dir}/.complete")
    endif()
    _iroha_slang_try_root("${_slang_dir}" _slang_found)
    set(_slang_source "downloaded release ${IROHA_SLANG_VERSION}")
endif()

if(NOT _slang_found)
    message(FATAL_ERROR
        "iroha: Slang was not found. Set IROHA_SLANG_ROOT, install the Vulkan SDK "
        "(1.3.296 or newer), or enable IROHA_SLANG_DOWNLOAD.")
endif()

message(STATUS "iroha: using Slang from ${_slang_source}")
message(STATUS "iroha:   include ${IROHA_SLANG_INCLUDE_DIR}")
message(STATUS "iroha:   library ${IROHA_SLANG_LIBRARY}")

add_library(iroha_slang SHARED IMPORTED GLOBAL)
add_library(iroha::slang ALIAS iroha_slang)
set_target_properties(iroha_slang PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${IROHA_SLANG_INCLUDE_DIR}")
if(WIN32)
    set_target_properties(iroha_slang PROPERTIES
        IMPORTED_IMPLIB "${IROHA_SLANG_LIBRARY}"
        IMPORTED_LOCATION "${IROHA_SLANG_DLL}")
else()
    # Resolve the symlink so the imported location is the real file.
    file(REAL_PATH "${IROHA_SLANG_LIBRARY}" _slang_real)
    set_target_properties(iroha_slang PROPERTIES IMPORTED_LOCATION "${_slang_real}")
endif()

# Copies the Slang runtime DLLs next to <target>'s executable. Only needed on
# Windows; elsewhere the build-tree RPATH already points at the Slang library folder.
function(iroha_copy_slang_runtime target)
    if(WIN32 AND IROHA_SLANG_RUNTIME_LIBS)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    ${IROHA_SLANG_RUNTIME_LIBS} "$<TARGET_FILE_DIR:${target}>"
            COMMENT "Copying Slang runtime next to ${target}"
            VERBATIM)
    endif()
endfunction()
