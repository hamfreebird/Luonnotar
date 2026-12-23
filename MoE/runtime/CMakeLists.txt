cmake_minimum_required(VERSION 3.20)
project(luonnotar_moe_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(luonnotar_quant STATIC src/quant_cpu.cpp)
target_include_directories(luonnotar_quant PUBLIC include)
target_compile_options(luonnotar_quant PRIVATE /O2 /W4)

add_library(luonnotar_gguf STATIC src/gguf.cpp)
target_include_directories(luonnotar_gguf PUBLIC include)
target_compile_options(luonnotar_gguf PRIVATE /O2 /W4)

add_executable(luonnotar_quant_probe tools/quant_dequant.cpp)
target_link_libraries(luonnotar_quant_probe PRIVATE luonnotar_quant)

add_executable(luonnotar_mistral_info tools/mistral_info.cpp)
target_link_libraries(luonnotar_mistral_info PRIVATE luonnotar_gguf)

add_library(luonnotar_mistral_model STATIC src/mistral_model.cpp)
target_include_directories(luonnotar_mistral_model PUBLIC include)
target_link_libraries(luonnotar_mistral_model PUBLIC luonnotar_gguf)
target_compile_options(luonnotar_mistral_model PRIVATE /O2 /W4)

add_executable(luonnotar_mistral_layout tools/mistral_layout.cpp)
target_link_libraries(luonnotar_mistral_layout PRIVATE luonnotar_mistral_model)

add_library(luonnotar_linalg STATIC src/linalg_cpu.cpp)
target_include_directories(luonnotar_linalg PUBLIC include)
target_link_libraries(luonnotar_linalg PUBLIC luonnotar_quant luonnotar_gguf)
target_compile_options(luonnotar_linalg PRIVATE /O2 /W4)

add_executable(luonnotar_linear_probe tools/linear_probe.cpp)
target_link_libraries(luonnotar_linear_probe PRIVATE luonnotar_linalg luonnotar_mistral_model)

add_executable(luonnotar_expert_probe tools/expert_probe.cpp)
target_link_libraries(luonnotar_expert_probe PRIVATE luonnotar_linalg luonnotar_mistral_model)

add_library(luonnotar_mistral_chat STATIC src/mistral_chat.cpp)
target_include_directories(luonnotar_mistral_chat PUBLIC include)
target_compile_options(luonnotar_mistral_chat PRIVATE /O2 /W4)

add_executable(luonnotar_chat_probe tools/chat_probe.cpp)
target_link_libraries(luonnotar_chat_probe PRIVATE luonnotar_mistral_chat)
