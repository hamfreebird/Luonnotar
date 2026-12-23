cmake_minimum_required(VERSION 3.20)
project(luonnotar_moe_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(luonnotar_quant STATIC src/quant_cpu.cpp)
target_include_directories(luonnotar_quant PUBLIC include)
target_compile_options(luonnotar_quant PRIVATE /O2 /W4)

add_executable(luonnotar_quant_probe tools/quant_dequant.cpp)
target_link_libraries(luonnotar_quant_probe PRIVATE luonnotar_quant)
