idf_build_get_property(target IDF_TARGET)

# All C++ and target ISA sources are compiled into libesp-dl.a; unreferenced
# modules and kernels are stripped at link time by --gc-sections together with
# the generated dl_module_register.inc and dl_<base>_select.inc tables.
set(src_dirs        ./fbs_loader/src
                    ./dl/model/src
                    ./dl/module/src
                    ./dl/tensor/src
                    ./dl/math/src
                    ./dl/tool/src
                    ./dl/base
                    ./dl/base/kernel
                    ./vision/detect
                    ./vision/image
                    ./vision/recognition
                    ./vision/classification
                    ./audio/common
                    ./audio/speech_features
                    )

set(include_dirs    ./dl
                    ./dl/tool/include
                    ./dl/tensor/include
                    ./dl/base
                    ./dl/base/kernel
                    ./dl/base/isa
                    ./dl/math/include
                    ./dl/model/include
                    ./dl/module/include
                    ./fbs_loader/include
                    ./vision/detect
                    ./vision/image
                    ./vision/image/isa
                    ./vision/recognition
                    ./vision/classification
                    ./audio/common
                    ./audio/speech_features
                    )

if(CONFIG_IDF_TARGET_ESP32)
    list(APPEND src_dirs        dl/tool/isa/xtensa
                                dl/base/isa/xtensa
                                dl/base/isa/xtensa/mac16)

elseif(CONFIG_IDF_TARGET_ESP32S2)
    list(APPEND src_dirs        dl/base/isa/xtensa)

elseif(CONFIG_IDF_TARGET_ESP32S3)
    list(APPEND src_dirs        dl/tool/isa/xtensa
                                dl/tool/isa/tie728
                                dl/base/isa/tie728
                                ./vision/image/isa/tie728)
    list(APPEND include_dirs    dl/base/isa/tie728)

elseif(CONFIG_IDF_TARGET_ESP32P4 OR CONFIG_IDF_TARGET_ESP32S31)
    list(APPEND src_dirs        dl/tool/isa/esp32p4
                                dl/base/isa/esp32p4
                                ./vision/image/isa/esp32p4)
    list(APPEND include_dirs    dl/base/isa/esp32p4)

elseif(CONFIG_IDF_TARGET_ARCH_RISCV)
    list(APPEND src_dirs        dl/base/isa/riscv)
endif()

set(requires        dl_fft
                    esp_hw_support
                    esp_mm
                    esp_new_jpeg
                    esp_driver_jpeg
                    esp_driver_ppa
                    esp_partition
                    esp_timer
                    mbedtls
                    spi_flash)

# Keep dl_conv_loop_c.cpp immediately before dl_conv_c.cpp in libesp-dl.a so ld
# extracts both in a single archive pass with zero gap. Otherwise dl_conv_c.cpp
# (alphabetically before dl_conv_loop_c.cpp) is deferred to a second pass ~27 KB
# later, where conv_grid_row and depthwise/conv2d C kernels can alias mod 16 KB
# on ESP32's 2-way 32 KB shared Flash/PSRAM cache.
set(exclude_srcs    dl/base/kernel/dl_conv_loop_c.cpp
                    dl/base/kernel/dl_conv_c.cpp)

idf_component_register(SRC_DIRS ${src_dirs} EXCLUDE_SRCS ${exclude_srcs} INCLUDE_DIRS ${include_dirs} REQUIRES ${requires})
target_sources(${COMPONENT_LIB} PRIVATE
    dl/base/kernel/dl_conv_loop_c.cpp
    dl/base/kernel/dl_conv_c.cpp)

# Pack/strip must run AFTER every model component's CMakeLists has called
# esp_dl_strip_add(). Same defer point as esp-dl_flasher (end of the
# top-level source directory).
include(${COMPONENT_DIR}/cmake/strip_finalize.cmake)
cmake_language(DEFER DIRECTORY ${CMAKE_SOURCE_DIR} CALL esp_dl_strip_finalize)

component_compile_options(-ffast-math -O3 -Wno-error=format=-Wno-format)
add_prebuilt_library(fbs_model fbs_loader/lib/${IDF_TARGET}/libfbs_model.a)
target_link_libraries(${COMPONENT_LIB} PRIVATE fbs_model)

# component_compile_options(-ffast-math -frtti -O3 -Wno-error=format=-Wno-format)
# GCC 14.4 -Wstringop-overflow false-positives on std::vector<int>'s
# initializer-list constructor once _M_range_initialize_n is left out of line:
# it treats operator new as a 4-byte object while the copy length stays variable.
target_compile_options(${COMPONENT_LIB} PRIVATE -Wno-array-bounds
                                                -Wno-deprecated-copy
                                                -Wno-strict-aliasing
                                                -Wno-overloaded-virtual
                                                -Wno-stringop-overflow)
