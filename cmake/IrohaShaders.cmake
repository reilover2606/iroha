# Build-time compilation of Slang shaders to SPIR-V.
#
#   iroha_add_shaders(<name>
#       SOURCES      <file.slang>...      # modules with [shader("...")] entry points
#       [BASE_DIR    <dir>]               # sources are placed relative to this (default: current dir)
#       [INCLUDE_DIRS <dir>...]           # extra `import` / #include search paths
#       [OUTPUT_DIR  <dir>]               # default: ${IROHA_SHADER_OUTPUT_DIR}
#       [DEFINES     NAME=VALUE...])
#
# Creates a custom target <name> that produces one .spv per source, at
# <OUTPUT_DIR>/<path relative to BASE_DIR>.spv. Each .spv holds every entry
# point declared in its module, under its own name (e.g. "vsMain", "psMain").
#
# Dependencies on imported modules are tracked through depfiles, so editing a
# shared module recompiles every shader that imports it.

set(IROHA_SHADER_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders" CACHE PATH
    "Folder that receives compiled SPIR-V")
set(IROHA_ENGINE_SHADER_DIR "${CMAKE_CURRENT_LIST_DIR}/../shaders" CACHE INTERNAL "")
get_filename_component(IROHA_ENGINE_SHADER_DIR "${IROHA_ENGINE_SHADER_DIR}" ABSOLUTE)

function(iroha_add_shaders name)
    cmake_parse_arguments(ARG "" "BASE_DIR;OUTPUT_DIR" "SOURCES;INCLUDE_DIRS;DEFINES" ${ARGN})

    if(NOT ARG_BASE_DIR)
        set(ARG_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if(NOT ARG_OUTPUT_DIR)
        set(ARG_OUTPUT_DIR "${IROHA_SHADER_OUTPUT_DIR}")
    endif()

    # The engine's shader library is always importable.
    set(include_args "-I" "${IROHA_ENGINE_SHADER_DIR}")
    foreach(dir IN LISTS ARG_INCLUDE_DIRS)
        list(APPEND include_args "-I" "${dir}")
    endforeach()

    set(define_args "")
    foreach(def IN LISTS ARG_DEFINES)
        list(APPEND define_args "-D" "${def}")
    endforeach()

    set(debug_args "")
    if(IROHA_SHADER_DEBUG_INFO)
        set(debug_args "-g")
    endif()

    set(outputs "")
    foreach(src IN LISTS ARG_SOURCES)
        get_filename_component(src_abs "${src}" ABSOLUTE)
        file(RELATIVE_PATH rel "${ARG_BASE_DIR}" "${src_abs}")
        string(REGEX REPLACE "\\.slang$" ".spv" rel_spv "${rel}")
        set(out "${ARG_OUTPUT_DIR}/${rel_spv}")
        set(dep "${CMAKE_CURRENT_BINARY_DIR}/shaderdeps/${rel_spv}.d")

        add_custom_command(
            OUTPUT "${out}"
            COMMAND iroha_shaderc
                    -o "${out}"
                    --depfile "${dep}"
                    ${include_args} ${define_args} ${debug_args}
                    "${src_abs}"
            DEPENDS "${src_abs}" iroha_shaderc
            DEPFILE "${dep}"
            COMMENT "Slang: ${rel}"
            VERBATIM)
        list(APPEND outputs "${out}")
    endforeach()

    add_custom_target(${name} ALL DEPENDS ${outputs} SOURCES ${ARG_SOURCES})
endfunction()
