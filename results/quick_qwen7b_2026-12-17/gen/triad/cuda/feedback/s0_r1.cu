#include <cuda_runtime.h>

// Device kernel for triad operation with shared memory
__global__ void triadKernel(float *a, const float *b, const float *c, float s, int n) {
    extern __shared__ float sharedB[];
    extern __shared__ float sharedC[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sharedB[tid] = b[i];
        sharedC[tid] = c[i];
    } else {
        sharedB[tid] = 0.0f;
        sharedC[tid] = 0.0f;
    }

    __syncthreads();

    // Perform computation using shared memory
    if (i < n) {
        a[i] = sharedB[tid] + s * sharedC[tid];
    }
}

// Host function to launch the kernel
void triad(float *a, const float *b, const float *c, float s, int n) {
    const int blockSize = 256;
    const int numBlocks = (n + blockSize - 1) / blockSize;

    size_t sharedSize = 2 * blockSize * sizeof(float);

    triadKernel<<<numBlocks, blockSize, sharedSize>>>(a, b, c, s, n);
    cudaDeviceSynchronize(); // Ensure all operations are completed
}
