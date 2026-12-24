cmake_minimum_required(VERSION 3.24)
project(HighPerformanceCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target RTX 2050 (Ampere sm_86) exclusively for fast builds on CUDA 13.3+
set(CMAKE_CUDA_ARCHITECTURES 86)

# Only look for OpenMP on the C++ host compiler (not CUDA)
find_package(OpenMP COMPONENTS CXX REQUIRED)

# 1. CPU Baseline Library (OpenMP)
add_library(cpu_baseline_lib STATIC
    cpu_baseline/cpu_gemm.cpp
    cpu_baseline/cpu_filter.cpp
)
target_include_directories(cpu_baseline_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(cpu_baseline_lib PUBLIC OpenMP::OpenMP_CXX)

if(MSVC)
    target_compile_options(cpu_baseline_lib PRIVATE /O2)
else()
    target_compile_options(cpu_baseline_lib PRIVATE -O3)
endif()

# 2. CUDA Compute Library
add_library(cuda_compute_lib STATIC
    src/matrix_gemm.cu
    src/image_filter.cu
    src/reduction.cu
)
target_include_directories(cuda_compute_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
set_target_properties(cuda_compute_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_options(cuda_compute_lib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

# 3. Benchmark Executable
add_executable(cuda_perf_benchmark
    benchmark/main_benchmark.cpp
)
target_include_directories(cuda_perf_benchmark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(cuda_perf_benchmark PRIVATE
    cpu_baseline_lib
    cuda_compute_lib
)
