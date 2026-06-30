cmake_minimum_required(VERSION 3.20)
project(nemotron_vulkan_q4_spike LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Vulkan
find_package(Vulkan REQUIRED)

# Compile GLSL shader to SPIR-V
set(SHADER_SRC  "${CMAKE_SOURCE_DIR}/shaders/q4_fused.comp")
set(SHADER_SPV  "${CMAKE_BINARY_DIR}/q4_fused.spv")
set(SHADER_HEAD "${CMAKE_BINARY_DIR}/q4_fused_spv.h")

find_program(GLSLC glslc REQUIRED)

add_custom_command(
    OUTPUT ${SHADER_SPV}
    COMMAND ${GLSLC} --target-env=vulkan1.2 -O ${SHADER_SRC} -o ${SHADER_SPV}
    DEPENDS ${SHADER_SRC}
    COMMENT "Compiling q4_fused.comp → SPIR-V"
)

# Convert SPIR-V binary to embeddable C header
# xxd uses the file path to generate identifier names, so we work from a
# relative directory to get the clean names we hardcode in main.cpp.
add_custom_command(
    OUTPUT ${SHADER_HEAD}
    COMMAND ${CMAKE_COMMAND} -E copy ${SHADER_SPV} q4_fused.spv
    COMMAND xxd -i q4_fused.spv ${SHADER_HEAD}
    COMMAND ${CMAKE_COMMAND} -E remove -f q4_fused.spv
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    DEPENDS ${SHADER_SPV}
    COMMENT "Embedding SPIR-V as C header"
)

add_executable(nemotron_vulkan_q4_spike src/main.cpp ${SHADER_HEAD})

target_include_directories(nemotron_vulkan_q4_spike PRIVATE ${CMAKE_BINARY_DIR})
target_link_libraries(nemotron_vulkan_q4_spike PRIVATE Vulkan::Vulkan)
target_compile_options(nemotron_vulkan_q4_spike PRIVATE -Wall -Wextra -Wpedantic -mavx2 -mfma)
target_compile_definitions(nemotron_vulkan_q4_spike PRIVATE NDEBUG)

# For real artifact paths (override-able via CMake)
if(NOT DEFINED NEMOTRON_ARTIFACT_DIR)
    set(NEMOTRON_ARTIFACT_DIR "${CMAKE_SOURCE_DIR}/../../.tmp/nemotron-cpp-int4-graph-plan/artifact")
endif()
target_compile_definitions(nemotron_vulkan_q4_spike PRIVATE
    NEMOTRON_ARTIFACT_DIR="${NEMOTRON_ARTIFACT_DIR}"
)
