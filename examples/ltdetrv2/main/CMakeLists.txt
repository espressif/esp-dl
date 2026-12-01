set(src_dirs        ./)
set(include_dirs    ./)
set(requires        ltdetrv2
                    esp32_p4_function_ev_board_noglib
                    esp_lcd)

set(embed_files     "bus.jpg")

idf_component_register(SRC_DIRS ${src_dirs} INCLUDE_DIRS ${include_dirs} REQUIRES ${requires} EMBED_FILES ${embed_files})
