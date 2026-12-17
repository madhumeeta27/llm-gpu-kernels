#include <cuda_runtime.h>

// Static variable to store the kernel configuration
static const int THREADS_PER_BLOCK = 256;

__global__ void dotKernel(float *result, const float *x, const float *y, int n) {
    extern __shared__ float sharedSum[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = (i < n) ? (float)x[i] * (float)y[i] : 0.0f;

    // Reduce within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += sharedSum[tid + s];
        }
        __syncthreads();
    }

    // Write the partial sum to shared memory
    if (tid == 0) {
        sharedSum[blockIdx.x] = sum;
    }
    __syncthreads();

    // Reduce the block sums on the CPU
    if (blockIdx.x == 0) {
        result[0] = 0.0f;
        for (int s = 0; s < gridDim.x; s++) {
            result[0] += sharedSum[s];
        }
    }
}

void dot(float *result, const float *x, const float *y, int n) {
    int numBlocks = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    int sharedMemSize = numBlocks * sizeof(float);

    dotKernel<<<numBlocks, THREADS_PER_BLOCK, sharedMemSize>>>(result, x, y, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    }
}
