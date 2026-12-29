set(srcs app_main.cpp
         test_dl_model.cpp
         test_dl_api.cpp
         test_dl_tool.cpp
         ops/test_op_attention.cpp
         ops/test_op_conv.cpp
         ops/test_op_elemwise.cpp
         ops/test_op_gru.cpp
         ops/test_op_inverse_sigmoid.cpp
         ops/test_op_norm.cpp
         ops/test_op_reduce.cpp
         ops/test_op_rotary_embedding.cpp
         ops/test_op_topk.cpp)

set(requires    unity
                esp-dl
                esp_timer)

if(IDF_TARGET STREQUAL "esp32p4" OR IDF_TARGET STREQUAL "esp32s31" OR IDF_TARGET STREQUAL "esp32s3")
    list(APPEND srcs "${PROJECT_DIR}/../../models/doanet/test/test_channel_aggregation.cpp"
                     "${PROJECT_DIR}/../../models/doanet/test/test_latency_history.cpp"
                     "${PROJECT_DIR}/../../models/doanet/gi_doa_stream.cpp"
                     "${PROJECT_DIR}/../../models/doanet/stft_feature.cpp")
    list(APPEND requires doanet dl_fft)
endif()

idf_component_register(SRCS ${srcs}
                       REQUIRES ${requires}
                       WHOLE_ARCHIVE)

if(CONFIG_MODEL_FILE_PATH)
    set(model_path ${CONFIG_MODEL_FILE_PATH})
else()
if(CONFIG_IDF_TARGET_ESP32S3)
    set(model_path "${PROJECT_DIR}/models/esp32s3/Gemm")
elseif(CONFIG_IDF_TARGET_ESP32P4 OR CONFIG_IDF_TARGET_ESP32S31)
    # esp32s31 uses the same PIE-v2 kernels as esp32p4.
    set(model_path "${PROJECT_DIR}/models/esp32p4/Gemm")
else()
    set(model_path "${PROJECT_DIR}/models/c/Gemm")
endif()
endif()

message("PROJECT_DIR: ${PROJECT_DIR}")
message("model_path: ${model_path}")

set(MVMODEL_EXE ${PROJECT_DIR}/../../esp-dl/fbs_loader/pack_espdl_models.py)
idf_build_get_property(build_dir BUILD_DIR)
set(image_file ${build_dir}/espdl_models/models.espdl)

# Pack the models into the PDL3 format by default so the package integrity
# (package_size / package_version / package_sha256) can be verified on device.
set(package_version "v1.0.0")

add_custom_command(
    OUTPUT ${image_file}
    COMMENT "Move and Pack models (PDL3)..."
    COMMAND python ${MVMODEL_EXE} --model_path=${model_path} --out_file=${image_file}
            --format PDL3 --package_version ${package_version}
    DEPENDS ${CONFIG_MODEL_FILE_PATH}
    VERBATIM)

add_custom_target(espdl_models ALL DEPENDS ${image_file})
add_dependencies(flash espdl_models)

partition_table_get_partition_info(size "--partition-name model" "size")
partition_table_get_partition_info(offset "--partition-name model" "offset")

if("${size}" AND "${offset}")
    esptool_py_flash_to_partition(flash "model" "${image_file}")
else()
    set(message "Failed to find model in partition table file"
                "Please add a line(Name=model, Size>recommended size in log) to the partition file.")
endif()

# Align optimization level (-O3) with esp-dl so header-only modules instantiated in
# test_apps/main (linked WHOLE_ARCHIVE before libesp-dl.a) do not override -O3 weak
# symbols with -Og. Intentionally omit esp-dl's -ffast-math so test reference
# computations keep IEEE-754 floating-point semantics.
component_compile_options(-O3 -Wno-error=format=-Wno-format)
