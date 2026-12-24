#include "matrix_gemm.cuh"
#include "cuda_common.h"

__global__ void naive_gemm_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// 32x32 block tile with 2x2 register blocking per thread (16x16 threads/block = 256 threads)
// Each thread computes 4 output elements (c00, c01, c10, c11) using padded shared memory.
constexpr int BM = 32;
constexpr int BN = 32;
constexpr int BK = 16;

__global__ void tiled_gemm_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C, int N) {
    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BK][BN + 1];

    const int ty = threadIdx.y;  // 0..15
    const int tx = threadIdx.x;  // 0..15

    const int row0 = blockIdx.y * BM + ty * 2;
    const int col0 = blockIdx.x * BN + tx * 2;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    const int num_tiles = (N + BK - 1) / BK;

    for (int ph = 0; ph < num_tiles; ++ph) {
        const int k_base = ph * BK;

        // Each thread loads 2 elements of sA (32x16 / 256 = 2)
        int aRow0 = blockIdx.y * BM + ty * 2;
        int aRow1 = aRow0 + 1;
        int aCol  = k_base + tx;

        sA[ty * 2][tx]     = (aRow0 < N && aCol < N) ? A[aRow0 * N + aCol] : 0.0f;
        sA[ty * 2 + 1][tx] = (aRow1 < N && aCol < N) ? A[aRow1 * N + aCol] : 0.0f;

        // Each thread loads 2 elements of sB (16x32 / 256 = 2)
        int bRow  = k_base + ty;
        int bCol0 = blockIdx.x * BN + tx * 2;
        int bCol1 = bCol0 + 1;

        sB[ty][tx * 2]     = (bRow < N && bCol0 < N) ? B[bRow * N + bCol0] : 0.0f;
        sB[ty][tx * 2 + 1] = (bRow < N && bCol1 < N) ? B[bRow * N + bCol1] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a0 = sA[ty * 2][k];
            float a1 = sA[ty * 2 + 1][k];
            float b0 = sB[k][tx * 2];
            float b1 = sB[k][tx * 2 + 1];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
        }

        __syncthreads();
    }

    if (row0 < N && col0 < N)         C[row0 * N + col0]         = c00;
    if (row0 < N && col0 + 1 < N)     C[row0 * N + col0 + 1]     = c01;
    if (row0 + 1 < N && col0 < N)     C[(row0 + 1) * N + col0]   = c10;
    if (row0 + 1 < N && col0 + 1 < N) C[(row0 + 1) * N + col0 + 1] = c11;
}

void launch_naive_gemm(const float* A, const float* B, float* C, int N) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((N + TILE_SIZE - 1) / TILE_SIZE,
                       (N + TILE_SIZE - 1) / TILE_SIZE);
    naive_gemm_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    CUDA_CHECK(cudaGetLastError());
}

void launch_tiled_gemm(const float* A, const float* B, float* C, int N) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + BN - 1) / BN,
                       (N + BM - 1) / BM);
    tiled_gemm_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    CUDA_CHECK(cudaGetLastError());
}
