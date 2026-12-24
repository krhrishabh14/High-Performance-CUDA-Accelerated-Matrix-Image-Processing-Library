#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "cuda_common.h"
#include "image_filter.cuh"
#include "matrix_gemm.cuh"
#include "reduction.cuh"

// Exact forward declarations matching cpu_baseline/cpu_gemm.cpp and cpu_filter.cpp
void cpu_gemm_omp(const float* A, const float* B, float* C, int N);
void cpu_filter_omp(const float* input, float* output, const float* filter,
                    int width, int height, int kSize);

static float max_abs_error(const std::vector<float>& ref,
                           const std::vector<float>& got) {
    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
    }
    return max_err;
}

static void benchmark_gemm(int N, int iters = 5) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    size_t count = static_cast<size_t>(N) * N;
    size_t bytes = count * sizeof(float);

    std::vector<float> h_A(count), h_B(count);
    std::vector<float> h_C_cpu(count, 0.0f);
    std::vector<float> h_C_naive(count, 0.0f);
    std::vector<float> h_C_tiled(count, 0.0f);

    for (auto& v : h_A) v = dist(rng);
    for (auto& v : h_B) v = dist(rng);

    // CPU Baseline (OpenMP)
    auto t0 = std::chrono::high_resolution_clock::now();
    cpu_gemm_omp(h_A.data(), h_B.data(), h_C_cpu.data(), N);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // GPU Buffers
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // --- Naive GEMM ---
    launch_naive_gemm(d_A, d_B, d_C, N);  // warmup
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        launch_naive_gemm(d_A, d_B, d_C, N);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float naive_total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&naive_total_ms, start, stop));
    double naive_ms = naive_total_ms / iters;
    CUDA_CHECK(cudaMemcpy(h_C_naive.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    // --- Tiled GEMM ---
    launch_tiled_gemm(d_A, d_B, d_C, N);  // warmup
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        launch_tiled_gemm(d_A, d_B, d_C, N);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float tiled_total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&tiled_total_ms, start, stop));
    double tiled_ms = tiled_total_ms / iters;
    CUDA_CHECK(cudaMemcpy(h_C_tiled.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    double flops = 2.0 * static_cast<double>(N) * N * N;
    double naive_gflops = flops / (naive_ms * 1e6);
    double tiled_gflops = flops / (tiled_ms * 1e6);

    std::cout << "[GEMM " << N << "x" << N << "]\n"
              << "  CPU (OpenMP) : " << std::fixed << std::setprecision(3) << cpu_ms << " ms\n"
              << "  GPU Naive    : " << naive_ms << " ms  (" << std::setprecision(2) << naive_gflops
              << " GFLOPS, " << (cpu_ms / naive_ms) << "x vs CPU, max_err="
              << std::scientific << max_abs_error(h_C_cpu, h_C_naive) << ")\n"
              << "  GPU Tiled    : " << std::fixed << std::setprecision(3) << tiled_ms
              << " ms  (" << std::setprecision(2) << tiled_gflops
              << " GFLOPS, " << (cpu_ms / tiled_ms) << "x vs CPU, max_err="
              << std::scientific << max_abs_error(h_C_cpu, h_C_tiled) << ")\n\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

static void benchmark_image_filter(int width, int height, int iters = 20) {
    // FILTER_SIZE is defined as 5 in image_filter.cuh (5x5 uniform box blur)
    const int ksize = FILTER_SIZE;
    std::vector<float> h_filter(ksize * ksize, 1.0f / (ksize * ksize));

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(0.0f, 255.0f);

    size_t n_pixels = static_cast<size_t>(width) * height;
    size_t bytes = n_pixels * sizeof(float);
    size_t f_bytes = h_filter.size() * sizeof(float);

    std::vector<float> h_in(n_pixels);
    std::vector<float> h_out_cpu(n_pixels, 0.0f);
    std::vector<float> h_out_gpu(n_pixels, 0.0f);

    for (auto& v : h_in) v = dist(rng);

    // CPU Baseline (OpenMP)
    auto t0 = std::chrono::high_resolution_clock::now();
    cpu_filter_omp(h_in.data(), h_out_cpu.data(), h_filter.data(), width, height, ksize);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // GPU Buffers
    float *d_in = nullptr, *d_out = nullptr, *d_filter = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_filter, f_bytes));

    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_filter, h_filter.data(), f_bytes, cudaMemcpyHostToDevice));

    // Warmup
    launch_image_filter(d_in, d_out, d_filter, width, height);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed GPU runs
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        launch_image_filter(d_in, d_out, d_filter, width, height);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_gpu_ms, start, stop));
    double gpu_ms = total_gpu_ms / iters;

    CUDA_CHECK(cudaMemcpy(h_out_gpu.data(), d_out, bytes, cudaMemcpyDeviceToHost));

    double gb_per_sec = (2.0 * bytes) / (gpu_ms * 1e6);
    float err = max_abs_error(h_out_cpu, h_out_gpu);

    std::cout << "[Image Filter " << width << "x" << height << " (" << ksize << "x" << ksize << ")]\n"
              << "  CPU (OpenMP) : " << std::fixed << std::setprecision(3) << cpu_ms << " ms\n"
              << "  GPU (CUDA)   : " << gpu_ms << " ms  (" << std::setprecision(2) << gb_per_sec << " GB/s)\n"
              << "  Speedup      : " << (cpu_ms / gpu_ms) << "x\n"
              << "  Max Error    : " << std::scientific << std::setprecision(2) << err << "\n\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_filter));
}

static void benchmark_reduction(int N, int iters = 50) {
    std::vector<float> h_in(N, 1.0f);

    // CPU Baseline
    auto t0 = std::chrono::high_resolution_clock::now();
    double cpu_sum = std::accumulate(h_in.begin(), h_in.end(), 0.0);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // GPU Buffers
    float *d_in = nullptr, *d_out = nullptr;
    size_t bytes = static_cast<size_t>(N) * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    // Warmup
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
    launch_reduction(d_in, d_out, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed GPU runs
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
        launch_reduction(d_in, d_out, N);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_gpu_ms, start, stop));
    double gpu_ms = total_gpu_ms / iters;

    float gpu_sum = 0.0f;
    CUDA_CHECK(cudaMemcpy(&gpu_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost));

    double gb_per_sec = bytes / (gpu_ms * 1e6);
    double err = std::fabs(cpu_sum - static_cast<double>(gpu_sum));

    std::cout << "[Reduction N=" << N << "]\n"
              << "  CPU (std)    : " << std::fixed << std::setprecision(3) << cpu_ms << " ms\n"
              << "  GPU (CUDA)   : " << gpu_ms << " ms  (" << std::setprecision(2) << gb_per_sec << " GB/s)\n"
              << "  Speedup      : " << (cpu_ms / gpu_ms) << "x\n"
              << "  CPU Sum      : " << std::fixed << std::setprecision(0) << cpu_sum << "\n"
              << "  GPU Sum      : " << gpu_sum << "  (abs_err=" << std::scientific << std::setprecision(2) << err << ")\n\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

int main() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::cerr << "No CUDA devices found.\n";
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::cout << "====================================================\n"
              << " CUDA Performance Benchmark Suite\n"
              << " GPU: " << prop.name << " (SM " << prop.major << "." << prop.minor << ")\n"
              << "====================================================\n\n";

    benchmark_gemm(1024);
    benchmark_image_filter(2048, 2048);
    benchmark_reduction(1 << 24);  // 16,777,216 elements

    return 0;
}
