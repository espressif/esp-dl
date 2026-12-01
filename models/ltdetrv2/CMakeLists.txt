idf_build_get_property(component_targets __COMPONENT_TARGETS)
if ("___idf_espressif__esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
elseif("___idf_esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
endif()
set(cmake_dir ${espdl_dir}/fbs_loader/cmake)
include(${cmake_dir}/utilities.cmake)

set(src_dirs        . operators)
set(include_dirs    . operators)
set(requires        esp-dl)

set(packed_model ${BUILD_DIR}/espdl_models/ltdetrv2.espdl)

idf_component_register(SRC_DIRS ${src_dirs} INCLUDE_DIRS ${include_dirs} REQUIRES ${requires})

if (NOT IDF_TARGET STREQUAL "esp32p4")
    message(FATAL_ERROR "LTDETRv2 supports ESP32-P4 only.")
endif()

if (NOT CONFIG_LTDETRV2_MODEL_IN_SDCARD)
    set(models_dir ${COMPONENT_DIR}/models/p4)

    set(models)
    if (CONFIG_FLASH_LTDETRV2_S_640)
        list(APPEND models ${models_dir}/ltdetrv2_s_640.espdl)
    endif()
    if (CONFIG_FLASH_LTDETRV2_S_512)
        list(APPEND models ${models_dir}/ltdetrv2_s_512.espdl)
    endif()
    if (NOT models)
        message(FATAL_ERROR "Select at least one LTDETRv2 model to flash.")
    endif()
    foreach(model_src ${models})
        if (NOT EXISTS ${model_src})
            message(FATAL_ERROR
                "LTDETRv2 model not found: ${model_src}\n"
                "Copy your quantized .espdl to that path, or set model location to sdcard.")
        endif()
    endforeach()

    file(MAKE_DIRECTORY ${BUILD_DIR}/espdl_models)
    set(pack_model_exe ${espdl_dir}/fbs_loader/pack_espdl_models.py)
    add_custom_command(
        OUTPUT ${packed_model}
        COMMENT "Pack LTDETRv2 model..."
        COMMAND python ${pack_model_exe} --model_path ${models} --out_file ${packed_model}
        DEPENDS ${models}
        VERBATIM)

    if(CONFIG_LTDETRV2_MODEL_IN_FLASH_RODATA)
        target_add_aligned_binary_data(${COMPONENT_LIB} ${packed_model} BINARY)
    endif()

    if(CONFIG_LTDETRV2_MODEL_IN_FLASH_PARTITION)
        add_custom_target(LTDETRV2_MODEL ALL DEPENDS ${packed_model})
        add_dependencies(flash LTDETRV2_MODEL)
        esptool_py_flash_to_partition(flash "ltdetrv2" ${packed_model})
    endif()
endif()
