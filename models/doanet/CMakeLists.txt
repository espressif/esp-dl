idf_build_get_property(component_targets __COMPONENT_TARGETS)
if ("___idf_espressif__esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
elseif("___idf_esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
endif()
set(cmake_dir ${espdl_dir}/fbs_loader/cmake)
include(${cmake_dir}/utilities.cmake)

option(DOANET_EMBED_MODEL "Build the DOAnet streaming API and embed the production model" ON)
if (NOT DOANET_EMBED_MODEL)
    idf_component_register(
        SRCS
            operators/register.cpp
        INCLUDE_DIRS
            .
            operators
        REQUIRES
            esp-dl
    )
    return()
endif()

set(DOANET_CHUNK_SAMPLES 1536 CACHE STRING "Samples per streaming call")
set(DOANET_COMPUTE_SAMPLES ${DOANET_CHUNK_SAMPLES} CACHE STRING "Samples actually processed per call")
set(DOANET_QUIET 1 CACHE STRING "Disable nonessential inference logging")
set(DOANET_OFFLINE_EVAL 0 CACHE STRING "Run the offline diagnostic model")
set(DOANET_RUN_OFFLINE_TEST 0 CACHE STRING "Run embedded offline test vectors")
set(DOANET_PCM_ASSET doanet_test_4ch_s16le CACHE STRING "Embedded PCM asset filename")
set(DOANET_PRINT_ALL_CHUNKS 0 CACHE STRING "Print every streaming result")
set(DOANET_DEBUG_INPUT 0 CACHE STRING "Compare model inputs with embedded reference values")
set(DOANET_INPUT_INTERLEAVED 0 CACHE STRING "Feed interleaved PCM without channel-planar conversion")
set(DOANET_OUTPUT_TIME_MAJOR 0 CACHE STRING "Read final spectrum in time-major layout")
set(DOANET_DOA_OFFSET_DEG 0.0 CACHE STRING "Azimuth offset in degrees")
set(DOANET_PCM_FRAMES 64000 CACHE STRING "PCM frames in the embedded asset")
set(DOANET_RUNTIME_MODE dl::RUNTIME_MODE_SINGLE_CORE CACHE STRING "ESP-DL runtime mode")
set(DOANET_RECREATE_PER_CHUNK 0 CACHE STRING "Recreate model for independent chunks")
set(DOANET_REBUILD_PER_CHUNK 0 CACHE STRING "Rebuild model arena for independent chunks")
set(DOANET_FEATURE_INPUT 1 CACHE STRING "Generate STFT features outside the model")
set(DOANET_STFT_HOP 128 CACHE STRING "STFT hop in samples")
set(DOANET_FEATURE_POOL 1 CACHE STRING "STFT frames averaged per model frame")
if(IDF_TARGET STREQUAL "esp32s31" OR IDF_TARGET STREQUAL "esp32s3")
    set(DOANET_DEFAULT_INFER_INTERVAL 10)
else()
    set(DOANET_DEFAULT_INFER_INTERVAL 6)
endif()
set(DOANET_INFER_INTERVAL ${DOANET_DEFAULT_INFER_INTERVAL} CACHE STRING "Chunks per DOA inference")
if (NOT DEFINED DOANET_STREAM_MODEL_NAME)
    set(DOANET_STREAM_MODEL_NAME "doanet_int16_no_stft_streaming_mf${DOANET_CHUNK_SAMPLES}.espdl")
endif()
set(DOANET_OFFLINE_MODEL_NAME ${DOANET_STREAM_MODEL_NAME} CACHE STRING "Offline model filename")

idf_component_register(
    SRC_DIRS
        .
        operators
    INCLUDE_DIRS
        .
        operators
    REQUIRES
        esp-dl
        dl_fft
)

if (NOT IDF_TARGET STREQUAL "esp32p4" AND NOT IDF_TARGET STREQUAL "esp32s31" AND NOT IDF_TARGET STREQUAL "esp32s3")
    message(FATAL_ERROR "doanet supports esp32p4, esp32s31 and esp32s3")
endif()

if (NOT DEFINED DOANET_STREAM_MODEL_NAME)
    set(DOANET_STREAM_MODEL_NAME "doanet_int16_no_stft_streaming_mf1536.espdl")
endif()
if (NOT DEFINED DOANET_OFFLINE_MODEL_NAME)
    set(DOANET_OFFLINE_MODEL_NAME ${DOANET_STREAM_MODEL_NAME})
endif()
set(models_dir ${COMPONENT_DIR}/models/${IDF_TARGET})
set(packed_model ${BUILD_DIR}/espdl_models/model.espdl)
set(model_files
    ${models_dir}/${DOANET_OFFLINE_MODEL_NAME}
    ${models_dir}/${DOANET_STREAM_MODEL_NAME}
)
list(REMOVE_DUPLICATES model_files)
set(selected_names)
foreach(model_file IN LISTS model_files)
    get_filename_component(model_name ${model_file} NAME)
    list(APPEND selected_names ${model_name})
    if (NOT EXISTS ${model_file})
        message(FATAL_ERROR "DOAnet model not found: ${model_file}")
    endif()
endforeach()
file(MAKE_DIRECTORY ${BUILD_DIR}/espdl_models ${BUILD_DIR}/doanet_selected_models)
file(GLOB previous_models ${BUILD_DIR}/doanet_selected_models/*.espdl)
foreach(previous_model IN LISTS previous_models)
    get_filename_component(previous_name ${previous_model} NAME)
    if (NOT previous_name IN_LIST selected_names)
        file(REMOVE ${previous_model})
    endif()
endforeach()
file(COPY ${model_files} DESTINATION ${BUILD_DIR}/doanet_selected_models)
set(selection_manifest ${BUILD_DIR}/doanet_selected_models/selection.txt)
file(GENERATE OUTPUT ${selection_manifest} CONTENT "${model_files}\n")
add_custom_command(
    OUTPUT ${packed_model}
    COMMENT "Pack DOAnet model"
    COMMAND python ${espdl_dir}/fbs_loader/pack_espdl_models.py
            --model_path ${BUILD_DIR}/doanet_selected_models --out_file ${packed_model}
    DEPENDS ${model_files} ${selection_manifest}
    VERBATIM
)
target_add_aligned_binary_data(${COMPONENT_LIB} ${packed_model} BINARY)

target_compile_definitions(${COMPONENT_LIB} PUBLIC
    DOANET_FEATURE_INPUT=${DOANET_FEATURE_INPUT}
    DOANET_INFER_INTERVAL=${DOANET_INFER_INTERVAL}
    DOANET_STFT_HOP=${DOANET_STFT_HOP}
    DOANET_FEATURE_POOL=${DOANET_FEATURE_POOL}
    DOANET_CHUNK_SAMPLES=${DOANET_CHUNK_SAMPLES}
    DOANET_COMPUTE_SAMPLES=${DOANET_COMPUTE_SAMPLES}
    DOANET_STREAM_MODEL_NAME="${DOANET_STREAM_MODEL_NAME}"
    DOANET_OFFLINE_MODEL_NAME="${DOANET_OFFLINE_MODEL_NAME}"
    DOANET_QUIET=${DOANET_QUIET}
    DOANET_RUNTIME_MODE=${DOANET_RUNTIME_MODE}
    DOANET_PCM_SYMBOL=${DOANET_PCM_ASSET}
    DOANET_PCM_FRAMES=${DOANET_PCM_FRAMES}
    DOANET_OFFLINE_EVAL=${DOANET_OFFLINE_EVAL}
    DOANET_RUN_OFFLINE_TEST=${DOANET_RUN_OFFLINE_TEST}
    DOANET_PRINT_ALL_CHUNKS=${DOANET_PRINT_ALL_CHUNKS}
    DOANET_OUTPUT_TIME_MAJOR=${DOANET_OUTPUT_TIME_MAJOR}
    DOANET_DOA_OFFSET_DEG=${DOANET_DOA_OFFSET_DEG}
    DOANET_DEBUG_INPUT=${DOANET_DEBUG_INPUT}
    DOANET_INPUT_INTERLEAVED=${DOANET_INPUT_INTERLEAVED}
    DOANET_RECREATE_PER_CHUNK=${DOANET_RECREATE_PER_CHUNK}
    DOANET_REBUILD_PER_CHUNK=${DOANET_REBUILD_PER_CHUNK}
)
