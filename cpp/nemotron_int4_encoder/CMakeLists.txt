cmake_minimum_required(VERSION 3.20)
project(nemotron_int4_encoder LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR_FROM_PYTHON
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
)
if(pybind11_DIR_FROM_PYTHON)
  list(APPEND CMAKE_PREFIX_PATH "${pybind11_DIR_FROM_PYTHON}")
endif()
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_nemotron_int4_encoder src/bindings.cpp)
target_compile_features(_nemotron_int4_encoder PRIVATE cxx_std_20)
target_link_libraries(_nemotron_int4_encoder PRIVATE ${CMAKE_DL_LIBS})
target_compile_options(_nemotron_int4_encoder PRIVATE -Wall -Wextra -Wpedantic -mavx2 -mfma -mf16c -mssse3 -msse4.1)

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(OpenBLAS QUIET IMPORTED_TARGET openblas)
endif()
if(OpenBLAS_FOUND)
  target_link_libraries(_nemotron_int4_encoder PRIVATE PkgConfig::OpenBLAS)
  target_compile_definitions(_nemotron_int4_encoder PRIVATE NEMOTRON_INT4_BLAS_BACKEND="OpenBLAS")
else()
  find_path(CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
  find_library(CBLAS_LIBRARY NAMES openblas cblas blas)
  if(NOT CBLAS_INCLUDE_DIR OR NOT CBLAS_LIBRARY)
    message(FATAL_ERROR "Could not find a CBLAS provider. Install OpenBLAS or another CBLAS-compatible BLAS.")
  endif()
  target_include_directories(_nemotron_int4_encoder PRIVATE "${CBLAS_INCLUDE_DIR}")
  target_link_libraries(_nemotron_int4_encoder PRIVATE "${CBLAS_LIBRARY}")
  target_compile_definitions(_nemotron_int4_encoder PRIVATE NEMOTRON_INT4_BLAS_BACKEND="generic-cblas")
endif()
