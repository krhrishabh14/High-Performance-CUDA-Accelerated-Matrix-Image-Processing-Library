#include "image_filter.cuh"
#include "cuda_common.h"

__global__ void image_filter_kernel(const float* __restrict__ input,
                                    float* __restrict__ output,
                                    const float* __restrict__ filter,
                                    int width, int height) {
    __shared__ float sData[BLOCK_DIM + 2 * RADIUS][BLOCK_DIM + 2 * RADIUS];

    const int gRow = blockIdx.y * BLOCK_DIM + threadIdx.y;
    const int gCol = blockIdx.x * BLOCK_DIM + threadIdx.x;

    const int lRow = threadIdx.y + RADIUS;
    const int lCol = threadIdx.x + RADIUS;

    // 1. Load main tile element
    sData[lRow][lCol] = (gRow < height && gCol < width)
                            ? input[gRow * width + gCol]
                            : 0.0f;

    // 2. Load Top & Bottom halos
    if (threadIdx.y < RADIUS) {
        int rTop = gRow - RADIUS;
        sData[threadIdx.y][lCol] =
            (rTop >= 0 && rTop < height && gCol < width)
                ? input[rTop * width + gCol]
                : 0.0f;

        int rBot = gRow + BLOCK_DIM;
        sData[lRow + BLOCK_DIM][lCol] =
            (rBot < height && gCol < width)
                ? input[rBot * width + gCol]
                : 0.0f;
    }

    // 3. Load Left & Right halos
    if (threadIdx.x < RADIUS) {
        int cLeft = gCol - RADIUS;
        sData[lRow][threadIdx.x] =
            (gRow < height && cLeft >= 0 && cLeft < width)
                ? input[gRow * width + cLeft]
                : 0.0f;

        int cRight = gCol + BLOCK_DIM;
        sData[lRow][lCol + BLOCK_DIM] =
            (gRow < height && cRight < width)
                ? input[gRow * width + cRight]
                : 0.0f;
    }

    // 4. Load the 4 Corner halos (fixes the 3.69e+01 error!)
    if (threadIdx.y < RADIUS && threadIdx.x < RADIUS) {
        int rTop = gRow - RADIUS;
        int rBot = gRow + BLOCK_DIM;
        int cLeft = gCol - RADIUS;
        int cRight = gCol + BLOCK_DIM;

        // Top-Left
        sData[threadIdx.y][threadIdx.x] =
            (rTop >= 0 && cLeft >= 0) ? input[rTop * width + cLeft] : 0.0f;

        // Top-Right
        sData[threadIdx.y][lCol + BLOCK_DIM] =
            (rTop >= 0 && cRight < width) ? input[rTop * width + cRight] : 0.0f;

        // Bottom-Left
        sData[lRow + BLOCK_DIM][threadIdx.x] =
            (rBot < height && cLeft >= 0) ? input[rBot * width + cLeft] : 0.0f;

        // Bottom-Right
        sData[lRow + BLOCK_DIM][lCol + BLOCK_DIM] =
            (rBot < height && cRight < width) ? input[rBot * width + cRight] : 0.0f;
    }

    __syncthreads();

    if (gRow < height && gCol < width) {
        float val = 0.0f;
        #pragma unroll
        for (int fRow = -RADIUS; fRow <= RADIUS; ++fRow) {
            #pragma unroll
            for (int fCol = -RADIUS; fCol <= RADIUS; ++fCol) {
                val += sData[lRow + fRow][lCol + fCol] *
                       filter[(fRow + RADIUS) * FILTER_SIZE + (fCol + RADIUS)];
            }
        }
        output[gRow * width + gCol] = val;
    }
}

void launch_image_filter(const float* input, float* output,
                         const float* filter, int width, int height) {
    dim3 threadsPerBlock(BLOCK_DIM, BLOCK_DIM);
    dim3 blocksPerGrid((width + BLOCK_DIM - 1) / BLOCK_DIM,
                       (height + BLOCK_DIM - 1) / BLOCK_DIM);
    image_filter_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        input, output, filter, width, height);
    CUDA_CHECK(cudaGetLastError());
}