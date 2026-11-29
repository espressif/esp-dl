# SPDX-License-Identifier: Apache-2.0
#
# Declarative registration API for esp-dl compile-time operator/kernel stripping.
# Effective when CONFIG_ESPDL_COMPILE_STRIP=y is enabled in Kconfig (sdkconfig).
#
# Usage from any component CMakeLists.txt AFTER idf_component_register():
#
#   idf_build_get_property(build_components BUILD_COMPONENTS)
#   if("espressif__esp-dl" IN_LIST build_components)
#       idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
#   elseif("esp-dl" IN_LIST build_components)
#       idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
#   endif()
#   include(${espdl_dir}/cmake/strip.cmake)
#   esp_dl_strip_add(model1.espdl model2.espdl custom.req.yml)

include_guard(GLOBAL)

function(esp_dl_strip_add)
    if(NOT ARGN)
        message(FATAL_ERROR "esp_dl_strip_add: at least one .espdl or .yml/.yaml file is required")
    endif()
    foreach(_f IN LISTS ARGN)
        get_filename_component(_abs "${_f}" ABSOLUTE)
        if(NOT EXISTS "${_abs}")
            message(FATAL_ERROR "esp_dl_strip_add: file not found: ${_abs}")
        endif()
        get_filename_component(_ext "${_abs}" LAST_EXT)
        string(TOLOWER "${_ext}" _ext)
        if(_ext STREQUAL ".espdl")
            idf_build_set_property(ESPDL_STRIP_ESPDL_REQS "${_abs}" APPEND)
            message(STATUS "esp-dl: strip_add espdl '${_abs}'")
        elseif(_ext STREQUAL ".yml" OR _ext STREQUAL ".yaml")
            idf_build_set_property(ESPDL_STRIP_YML_REQS "${_abs}" APPEND)
            message(STATUS "esp-dl: strip_add yml '${_abs}'")
        else()
            message(FATAL_ERROR
                "esp_dl_strip_add: unsupported file extension '${_ext}' for '${_abs}' (expected .espdl, .yml, or .yaml)")
        endif()
    endforeach()
endfunction()
