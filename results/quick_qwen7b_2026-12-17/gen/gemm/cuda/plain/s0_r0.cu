#include <cuda_runtime.h>

__global__ void gemmKernel(float *C, const float *A, const float *B, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.z;

    if (i < n && j < n) {
        float sum = 0.0f;
        for (int kk = 0; kk < n; kk++)
            sum += A[i * n + kk] * B[kk * n + j];
        C[i * n + j] = sum;
    }
}

void gemm(float *C, const float *A, const float *B, int n)
{
    dim3 blockSize(16, 16);
    dim3 gridSize((n + blockSize.x - 1) / blockSize.x, (n + blockSize.y - 1) / blockSize.y, n);

    gemmKernel<<<gridSize, blockSize>>>(C, A, B, n);
    cudaDeviceSynchronize();
}
