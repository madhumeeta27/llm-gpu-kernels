#include <cuda_runtime.h>

__global__ void spmvKernel(float *y, const int *row_ptr, const int *col_idx, const float *vals, const float *x, int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        float sum = 0.0f;
        for (int k = row_ptr[r]; k < row_ptr[r + 1]; k++)
            sum += vals[k] * x[col_idx[k]];
        y[r] = sum;
    }
}

void spmv(float *y, const int *row_ptr, const int *col_idx, const float *vals, const float *x, int rows, int cols, int nnz) {
    const int threadsPerBlock = 256;
    const int blocks = (rows + threadsPerBlock - 1) / threadsPerBlock;
    spmvKernel<<<blocks, threadsPerBlock>>>(y, row_ptr, col_idx, vals, x, rows);
    cudaDeviceSynchronize();
}
