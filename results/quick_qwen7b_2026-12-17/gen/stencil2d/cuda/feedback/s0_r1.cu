#include <cuda_runtime.h>

__global__ void stencil2dKernel(float *out, const float *inp, int nx, int ny) {
    __shared__ float sharedMem[17 * 17];

    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i > 0 && i < ny - 1 && j > 0 && j < nx - 1) {
        int k = i * nx + j;
        sharedMem[threadIdx.y + 1][threadIdx.x + 1] = 0.25f * (inp[k - nx] + inp[k + nx] + inp[k - 1] + inp[k + 1]);
        out[k] = sharedMem[threadIdx.y + 1][threadIdx.x + 1];
    } else {
        sharedMem[threadIdx.y + 1][threadIdx.x + 1] = inp[i * nx + j];
        out[i * nx + j] = sharedMem[threadIdx.y + 1][threadIdx.x + 1];
    }
}

void stencil2d(float *out, const float *inp, int nx, int ny) {
    dim3 blockSize(16, 16);
    dim3 gridSize((nx + blockSize.x - 1) / blockSize.x, (ny + blockSize.y - 1) / blockSize.y);

    stencil2dKernel<<<gridSize, blockSize>>>(out, inp, nx, ny);
}
