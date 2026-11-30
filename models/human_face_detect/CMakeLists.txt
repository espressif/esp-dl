idf_build_get_property(component_targets __COMPONENT_TARGETS)
if ("___idf_espressif__esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
elseif("___idf_esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
endif()
set(cmake_dir ${espdl_dir}/fbs_loader/cmake)
include(${cmake_dir}/utilities.cmake)

set(src_dirs        .)

set(include_dirs    .)

set(requires        esp-dl)

set(packed_model ${BUILD_DIR}/espdl_models/human_face_detect.espdl)

idf_component_register(SRC_DIRS ${src_dirs} INCLUDE_DIRS ${include_dirs} REQUIRES ${requires})

if (IDF_TARGET STREQUAL "esp32s3")
    set(models_dir ${COMPONENT_DIR}/models/s3)
elseif (IDF_TARGET STREQUAL "esp32p4" OR IDF_TARGET STREQUAL "esp32s31")
    set(models_dir ${COMPONENT_DIR}/models/p4)
endif()

set(strip_models)
if (CONFIG_HUMAN_FACE_DETECT_MODEL_IN_SDCARD)
    if (models_dir)
        file(GLOB strip_models "${models_dir}/*.espdl")
    endif()
else()
    file(MAKE_DIRECTORY ${BUILD_DIR}/espdl_models)
    set(models)
    if(CONFIG_FLASH_HUMAN_FACE_DETECT_MSRMNP_S8_V1)
        list(APPEND models ${models_dir}/human_face_detect_msr_s8_v1.espdl
                        ${models_dir}/human_face_detect_mnp_s8_v1.espdl)
    endif()
    if(CONFIG_FLASH_ESPDET_PICO_224_224_FACE)
        list(APPEND models ${models_dir}/espdet_pico_224_224_face.espdl)
    endif()
    if(CONFIG_FLASH_ESPDET_PICO_416_416_FACE)
        list(APPEND models ${models_dir}/espdet_pico_416_416_face.espdl)
    endif()

    set(pack_model_exe ${espdl_dir}/fbs_loader/pack_espdl_models.py)
    add_custom_command(
        OUTPUT ${packed_model}
        COMMENT "Move and Pack models..."
        COMMAND python ${pack_model_exe} --model_path ${models} --out_file ${packed_model}
        DEPENDS ${models}
        VERBATIM)

    if(CONFIG_HUMAN_FACE_DETECT_MODEL_IN_FLASH_RODATA)
        target_add_aligned_binary_data(${COMPONENT_LIB} ${packed_model} BINARY)
    endif()

    if(CONFIG_HUMAN_FACE_DETECT_MODEL_IN_FLASH_PARTITION)
        add_custom_target(human_face_detect_model ALL DEPENDS ${packed_model})
        add_dependencies(flash human_face_detect_model)
        esptool_py_flash_to_partition(flash "human_face_det" ${packed_model})
    endif()
    if (models_dir)
        set(strip_models ${models})
    endif()
endif()

if (strip_models AND espdl_dir AND EXISTS "${espdl_dir}/cmake/strip.cmake")
    include(${espdl_dir}/cmake/strip.cmake)
    esp_dl_strip_add(${strip_models})
endif()
