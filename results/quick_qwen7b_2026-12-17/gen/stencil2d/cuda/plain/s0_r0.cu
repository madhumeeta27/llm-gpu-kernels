#include <cuda_runtime.h>

__global__ void stencil2dKernel(float *out, const float *inp, int nx, int ny) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i > 0 && i < ny - 1 && j > 0 && j < nx - 1) {
        int k = i * nx + j;
        out[k] = 0.25f * (inp[k - nx] + inp[k + nx] + inp[k - 1] + inp[k + 1]);
    } else {
        out[i * nx + j] = inp[i * nx + j];
    }
}

void stencil2d(float *out, const float *inp, int nx, int ny) {
    dim3 blockSize(16, 16);
    dim3 gridSize((nx + blockSize.x - 1) / blockSize.x, (ny + blockSize.y - 1) / blockSize.y);

    stencil2dKernel<<<gridSize, blockSize>>>(out, inp, nx, ny);
}
