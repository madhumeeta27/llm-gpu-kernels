#include <cuda_runtime.h>

// Device kernel for triad operation
__global__ void triadKernel(float *a, const float *b, const float *c, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = b[i] + s * c[i];
    }
}

// Host function to launch the kernel
void triad(float *a, const float *b, const float *c, float s, int n) {
    const int blockSize = 256;
    const int numBlocks = (n + blockSize - 1) / blockSize;

    triadKernel<<<numBlocks, blockSize>>>(a, b, c, s, n);
    cudaDeviceSynchronize(); // Ensure all operations are completed
}
