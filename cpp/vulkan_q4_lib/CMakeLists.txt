cmake_minimum_required(VERSION 3.20)
project(vulkan_q4_fused_lib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Vulkan REQUIRED)

add_library(vulkan_q4_fused SHARED src/lib.cpp)
target_include_directories(vulkan_q4_fused PRIVATE ${CMAKE_SOURCE_DIR}/../nemotron_int4_encoder/src)
target_link_libraries(vulkan_q4_fused PRIVATE Vulkan::Vulkan)
target_compile_options(vulkan_q4_fused PRIVATE -Wall -Wextra -Wpedantic -mavx2 -mfma)

# Install to .tmp
install(TARGETS vulkan_q4_fused LIBRARY DESTINATION .)
set(OUT_DIR "${CMAKE_SOURCE_DIR}/../../.tmp/vulkan-q4-lib")
add_custom_target(install_lib ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${OUT_DIR}
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:vulkan_q4_fused> ${OUT_DIR}/
    DEPENDS vulkan_q4_fused
)
