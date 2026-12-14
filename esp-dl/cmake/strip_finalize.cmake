# SPDX-License-Identifier: Apache-2.0
#
# Called at end of project configure (via cmake_language DEFER), after every
# component CMakeLists has run esp_dl_strip_add().

function(_esp_dl_strip_comp_prop out_var prop)
    idf_build_get_property(build_components BUILD_COMPONENTS)
    set(_val "")
    foreach(_name IN LISTS ARGN)
        if("${_name}" IN_LIST build_components)
            idf_component_get_property(_val ${_name} ${prop})
            break()
        endif()
    endforeach()
    set(${out_var} "${_val}" PARENT_SCOPE)
endfunction()

function(_esp_dl_run_cmd label)
    execute_process(
        COMMAND ${ARGN}
        RESULT_VARIABLE _rv
        OUTPUT_VARIABLE _out
        ERROR_VARIABLE _err)
    if(NOT _rv EQUAL 0)
        message(FATAL_ERROR "${label} failed (${_rv})\n${_out}${_err}")
    endif()
    string(STRIP "${_err}" _err_trimmed)
    if(_err_trimmed)
        # resolve.py emits legacy-model notices as "note: ..." on stderr. Route
        # those through STATUS so the CI warning gate does not treat them as
        # compiler warnings; keep real stderr as WARNING.
        if(_err_trimmed MATCHES "^note:")
            message(STATUS "${label}:\n${_err_trimmed}")
        else()
            message(WARNING "${label}:\n${_err_trimmed}")
        endif()
    endif()
endfunction()

function(esp_dl_strip_finalize)
    idf_build_get_property(_done ESPDL_COMPILE_CONFIG_DONE)
    if(_done)
        return()
    endif()
    idf_build_set_property(ESPDL_COMPILE_CONFIG_DONE 1)

    _esp_dl_strip_comp_prop(espdl_dir COMPONENT_DIR espressif__esp-dl esp-dl)
    _esp_dl_strip_comp_prop(espdl_lib COMPONENT_LIB espressif__esp-dl esp-dl)
    if(NOT espdl_dir OR NOT espdl_lib)
        message(FATAL_ERROR "esp-dl: component dir/lib not found")
    endif()
    get_target_property(espdl_bin "${espdl_lib}" BINARY_DIR)
    if(NOT espdl_bin)
        message(FATAL_ERROR "esp-dl: no BINARY_DIR for ${espdl_lib}")
    endif()

    idf_build_get_property(python PYTHON)
    idf_build_get_property(target IDF_TARGET)
    idf_build_get_property(espdl_reqs ESPDL_STRIP_ESPDL_REQS)
    idf_build_get_property(yml_reqs ESPDL_STRIP_YML_REQS)

    file(GLOB_RECURSE _spec_pys "${espdl_dir}/spec/*.py")
    set(_resolve_script "${espdl_dir}/spec/resolve.py")
    set(_generate_script "${espdl_dir}/spec/generate.py")
    set(_reqs_dir "${espdl_bin}/reqs")

    if(CONFIG_ESPDL_COMPILE_STRIP)
        file(REMOVE_RECURSE "${_reqs_dir}")
        file(MAKE_DIRECTORY "${_reqs_dir}")
        set(_all_ymls)
        set(_idx 0)

        foreach(_espdl IN LISTS espdl_reqs)
            get_filename_component(_stem "${_espdl}" NAME_WE)
            set(_out_yml "${_reqs_dir}/espdl_${_idx}_${_stem}.req.yml")
            _esp_dl_run_cmd("spec/resolve.py (${_espdl})"
                "${python}" "${_resolve_script}"
                --target "${target}"
                --espdl "${_espdl}"
                -o "${_out_yml}")
            list(APPEND _all_ymls "${_out_yml}")
            math(EXPR _idx "${_idx} + 1")
        endforeach()

        foreach(_yml IN LISTS yml_reqs)
            list(APPEND _all_ymls "${_yml}")
        endforeach()

        _esp_dl_run_cmd("spec/generate.py"
            "${python}" "${_generate_script}"
            --target "${target}"
            --out-dir "${espdl_bin}"
            --strip
            --req ${_all_ymls})
    else()
        file(REMOVE "${espdl_bin}/dl_compile_req.yml")
        file(REMOVE_RECURSE "${_reqs_dir}")
        _esp_dl_run_cmd("spec/generate.py"
            "${python}" "${_generate_script}"
            --target "${target}"
            --out-dir "${espdl_bin}")
    endif()

    target_include_directories("${espdl_lib}" BEFORE PRIVATE "${espdl_bin}")

    set_property(DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${_spec_pys})
    if(espdl_reqs)
        set_property(DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${espdl_reqs})
    endif()
    if(yml_reqs)
        set_property(DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${yml_reqs})
    endif()
endfunction()
