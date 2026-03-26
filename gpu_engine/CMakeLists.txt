cmake_minimum_required(VERSION 3.20)

include(GNUInstallDirs)

project(webaster_gpu LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90" CACHE STRING "CUDA architectures")

option(BUILD_TESTS "Build unit tests with GoogleTest" OFF)

find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

set(WEBASTER_GPU_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(WEBASTER_GPU_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")

pybind11_add_module(webaster_gpu
    "${WEBASTER_GPU_SRC_DIR}/bindings/module.cpp"
)

set_target_properties(webaster_gpu PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

target_include_directories(webaster_gpu PRIVATE
    "${WEBASTER_GPU_INCLUDE_DIR}"
    "${WEBASTER_GPU_SRC_DIR}"
)

target_link_libraries(webaster_gpu PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::cusparse
    CUDA::cusolver
    CUDA::curand
)

add_subdirectory(src/core)
add_subdirectory(src/mesh)
add_subdirectory(src/elements)
add_subdirectory(src/materials)
add_subdirectory(src/assembly)
add_subdirectory(src/solvers)
add_subdirectory(src/analysis)
add_subdirectory(src/bindings)

install(TARGETS webaster_gpu
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(DIRECTORY "${WEBASTER_GPU_INCLUDE_DIR}/"
    DESTINATION include
    FILES_MATCHING PATTERN "*.h"
)

if(BUILD_TESTS)
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    file(GLOB_RECURSE WEBASTER_GPU_TEST_SOURCES CONFIGURE_DEPENDS
        "${WEBASTER_GPU_SRC_DIR}/*.cu"
        "${WEBASTER_GPU_SRC_DIR}/*.cpp"
    )
    list(FILTER WEBASTER_GPU_TEST_SOURCES EXCLUDE REGEX ".*/bindings/.*")

    add_executable(webaster_gpu_tests
        tests/test_basic.cpp
        tests/test_solvers.cpp
        tests/test_elements.cpp
        tests/test_analysis.cpp
        tests/test_shell_beam.cpp
        ${WEBASTER_GPU_TEST_SOURCES}
    )
    target_include_directories(webaster_gpu_tests PRIVATE
        "${WEBASTER_GPU_INCLUDE_DIR}"
        "${WEBASTER_GPU_SRC_DIR}"
    )
    target_link_libraries(webaster_gpu_tests PRIVATE
        GTest::gtest_main
        GTest::gtest
        pybind11::pybind11
        CUDA::cudart
        CUDA::cublas
        CUDA::cusparse
        CUDA::cusolver
        CUDA::curand
    )
    target_compile_features(webaster_gpu_tests PRIVATE cxx_std_17)
    set_target_properties(webaster_gpu_tests PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

    add_test(NAME webaster_gpu_tests COMMAND webaster_gpu_tests)
endif()
