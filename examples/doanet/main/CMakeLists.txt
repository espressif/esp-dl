idf_build_get_property(component_targets __COMPONENT_TARGETS)
if ("___idf_espressif__esp-dl" IN_LIST component_targets)
   idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
elseif("___idf_esp-dl" IN_LIST component_targets)
   idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
endif()
set(cmake_dir ${espdl_dir}/fbs_loader/cmake)
include(${cmake_dir}/utilities.cmake)

idf_component_register(
    SRCS
        app_main.cpp
        pcm_stream_source.cpp
    REQUIRES
        doanet
)

set(DOANET_PCM_PATH ${CMAKE_CURRENT_SOURCE_DIR}/assets/${DOANET_PCM_ASSET})
if (NOT EXISTS ${DOANET_PCM_PATH})
    message(FATAL_ERROR
        "DOAnet PCM asset not found: ${DOANET_PCM_PATH}. "
        "Expected four-channel, 16 kHz, interleaved signed 16-bit little-endian PCM. "
        "The default asset contains 64000 frames; custom assets may use another complete frame count.")
endif()
file(SIZE ${DOANET_PCM_PATH} DOANET_PCM_BYTES)
math(EXPR DOANET_PCM_REMAINDER "${DOANET_PCM_BYTES} % 8")
if (DOANET_PCM_BYTES EQUAL 0 OR NOT DOANET_PCM_REMAINDER EQUAL 0)
    message(FATAL_ERROR "DOAnet PCM byte count must be non-zero and divisible by 4 * sizeof(int16_t): ${DOANET_PCM_PATH}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${DOANET_PCM_PATH})
target_add_aligned_binary_data(${COMPONENT_LIB} ${DOANET_PCM_PATH} BINARY)
