# High-Performance CUDA-Accelerated Matrix & Image Processing Library

[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://isocpp.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.3-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![CMake](https://img.shields.io/badge/CMake-3.24+-064F8C.svg)](https://cmake.org/)
[![GPU](https://img.shields.io/badge/GPU-RTX%202050%20(sm__86)-green.svg)](https://www.nvidia.com/)

A C++17 and CUDA C/C++ library implementing optimized GPU kernels for **matrix multiplication (GEMM)**, **2D image convolution (5×5)**, and **parallel array reduction**, paired with an automated benchmarking and numerical verification harness against OpenMP CPU baselines.

## Performance Highlights (NVIDIA GeForce RTX 2050, `sm_86`)

| Kernel Benchmark | Problem Size | CPU Baseline | GPU Time | Throughput | Speedup | Max / Abs Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GEMM (Naive)** | 1024 × 1024 | 702.513 ms (OpenMP) | 6.868 ms | 312.67 GFLOPS | 102.29× | `1.72e-05` |
| **GEMM (Tiled, 2×2 Reg)** | 1024 × 1024 | 702.513 ms (OpenMP) | **2.520 ms** | **852.09 GFLOPS** | **278.75×** | `1.72e-05` |
| **2D Image Filter (5×5)** | 2048 × 2048 | 37.910 ms (OpenMP) | **0.818 ms** | 41.02 GB/s | **46.35×** | `6.10e-05` |
| **Parallel Reduction** | 16,777,216 floats | 17.463 ms (`std::accumulate`) | **1.190 ms** | 56.38 GB/s | **14.67×** | `0.00e+00` |

*Measured with CUDA Events (`cudaEventElapsedTime`) after warmup iterations against `std::chrono::high_resolution_clock` CPU baselines. All kernels are verified for numerical accuracy.*

## Architecture & Engineering Highlights

### 1. Tiled GEMM with 2D Register Blocking (`src/matrix_gemm.cu`)
- Evolved from a 16×16 shared-memory tile (`7.297 ms`, `294.29 GFLOPS`) to a **32×32 block tile** (`BM=32, BN=32, BK=16`) with **2×2 per-thread register blocking** (16×16 threads/block).
- Each thread computes **4 output elements** (`c00`, `c01`, `c10`, `c11`), halving global memory traffic and `__syncthreads()` barrier overhead while using **padded shared memory** (`[BM][BK + 1]` and `[BK][BN + 1]`) to eliminate bank conflicts.
- **Result:** ~2.9× faster than the initial tiled kernel and ~2.7× faster than naive CUDA GEMM (**852.09 GFLOPS**).

### 2. Shared-Memory 2D Convolution (`src/image_filter.cu`)
- Implements a 5×5 (`RADIUS=2`) box blur using 16×16 thread blocks and a tiled shared-memory apron (`[BLOCK_DIM + 2*RADIUS][BLOCK_DIM + 2*RADIUS]`).
- **Resolved corner halo bug:** Added explicit loading and bounds checking for all **4 diagonal corner halo regions** alongside top/bottom/left/right edges, dropping max numerical error from `3.69e+01` to **`6.10e-05`**.

### 3. Parallel Reduction (`src/reduction.cu`)
- Reduces 16,777,216 floating-point elements ($2^{24}$) on GPU with exact agreement against the CPU sum (`abs_err = 0.00e+00`).

### 4. Robust CMake Build Pipeline (`CMakeLists.txt`)
- Configured for **CUDA 13.3+** and **MSVC 14.50** on Windows 10 (removes deprecated `compute_70` architecture).
- Scopes OpenMP cleanly to CXX (`find_package(OpenMP COMPONENTS CXX REQUIRED)`).
- Disables unnecessary `CUDA_SEPARABLE_COMPILATION` for clean static-library linking and targets `CMAKE_CUDA_ARCHITECTURES 86` directly for faster rebuilds.

## Project Structure
```text
High-Performance-CUDA-Accelerated-Matrix-Image-Processing-Library/
├── benchmark/
│   └── main_benchmark.cpp      # GPU event timing, warmup, speedup & error verification
├── cpu_baseline/
│   ├── cpu_filter.cpp          # OpenMP 2D convolution reference
│   └── cpu_gemm.cpp            # OpenMP matrix multiplication reference
├── include/
│   ├── cuda_common.h           # CUDA_CHECK error-handling macro
│   ├── image_filter.cuh        # 2D filter constants & launcher declaration
│   ├── matrix_gemm.cuh         # GEMM constants & launcher declarations
│   └── reduction.cuh           # Reduction launcher declaration
├── src/
│   ├── image_filter.cu         # Shared-memory 5x5 convolution kernel
│   ├── matrix_gemm.cu          # Naive & 2D register-blocked tiled GEMM kernels
│   └── reduction.cu            # Parallel reduction kernel
├── .gitignore
├── CMakeLists.txt
└── README.md

```

## Hardware & Software Environment

* **GPU:** NVIDIA GeForce RTX 2050 (Ampere, Compute Capability 8.6)
* **CUDA Toolkit:** 13.3
* **Host Compiler:** MSVC 14.50 (Visual Studio Build Tools 2026)
* **Build System:** CMake 3.24+
* **OS:** Windows 10 (64-bit)

## Build & Run

```bash
# Configure
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Compile
cmake --build build --config Release

# Run benchmark suite
.\build\Release\cuda_perf_benchmark.exe

```

*(Note: If building on a different GPU architecture, update `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt` to match your GPU's compute capability or set it to `native`.)*

## Roadmap

* [ ] Add warp-level `__shfl_down_sync` reduction kernel to increase memory bandwidth utilization.
* [ ] Benchmark custom tiled GEMM against **cuBLAS** (`cublasSgemm`) for headroom analysis.
* [ ] Extend `benchmark/main_benchmark.cpp` with CLI flags for matrix/image dimensions and CSV output.
* [ ] Add **Nsight Compute (`ncu`)** occupancy and memory-throughput roofline metrics.

## Author

**Hrishabh Kumar**

* **GitHub:** [@krhrishabh14](https://github.com/krhrishabh14)
* **LinkedIn:** linkedin.com/in/hrishabh-kumar-01b941282

```

```
