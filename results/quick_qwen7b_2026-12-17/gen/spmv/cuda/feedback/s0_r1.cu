#include <cuda_runtime.h>

__global__ void spmvKernel(float *y, const int *row_ptr, const int *col_idx, const float *vals, const float *x, int rows, int shared_size) {
    __shared__ float shared_x[shared_size];
    __shared__ float shared_vals[shared_size];
    __shared__ int shared_col_idx[shared_size];

    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        float sum = 0.0f;
        int start = row_ptr[r];
        int end = row_ptr[r + 1];

        // Load shared_x, shared_vals, and shared_col_idx
        for (int k = start; k < end; k++) {
            int idx = threadIdx.x + (k - start) * blockDim.x;
            if (idx < end - start) {
                shared_x[idx] = x[col_idx[k]];
                shared_vals[idx] = vals[k];
                shared_col_idx[idx] = col_idx[k];
            }
        }
        __syncthreads();

        // Perform the dot product using shared memory
        for (int k = start; k < end; k++) {
            sum += shared_vals[threadIdx.x] * shared_x[threadIdx.x];
        }

        y[r] = sum;
    }
}

void spmv(float *y, const int *row_ptr, const int *col_idx, const float *vals, const float *x, int rows, int cols, int nnz) {
    const int threadsPerBlock = 256;
    const int blocks = (rows + threadsPerBlock - 1) / threadsPerBlock;
    const int shared_size = threadsPerBlock;
    spmvKernel<<<blocks, threadsPerBlock, shared_size * 3 * sizeof(float)>>>(y, row_ptr, col_idx, vals, x, rows, shared_size);
    cudaDeviceSynchronize();
}
