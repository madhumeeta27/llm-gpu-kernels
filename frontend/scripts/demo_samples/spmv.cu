// Illustrative "typical first try" written by hand for the demo. Not model output.
// One thread per row: long rows stall their warp and loads are not coalesced.
__global__ void spmv_kernel(float *y, const int *row_ptr, const int *col_idx,
                            const float *vals, const float *x, int rows)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        float sum = 0.0f;
        for (int k = row_ptr[r]; k < row_ptr[r + 1]; k++)
            sum += vals[k] * x[col_idx[k]];
        y[r] = sum;
    }
}

void spmv(float *y, const int *row_ptr, const int *col_idx, const float *vals,
          const float *x, int rows, int cols, int nnz)
{
    int threads = 256;
    spmv_kernel<<<(rows + threads - 1) / threads, threads>>>(y, row_ptr, col_idx, vals, x, rows);
}
