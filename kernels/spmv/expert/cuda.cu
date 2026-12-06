/* Expert CUDA version: CSR-vector with a sub-warp of VW threads per row.
 * VW is picked from the mean row length so short rows do not waste a warp. */
template <int VW>
__global__ void spmv_vector(float *__restrict__ y, const int *__restrict__ row_ptr,
                            const int *__restrict__ col_idx, const float *__restrict__ vals,
                            const float *__restrict__ x, int rows)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / VW;
    int lane = tid & (VW - 1);
    if (row >= rows) return;    /* whole sub-warp exits together */
    int start = row_ptr[row], end = row_ptr[row + 1];
    float sum = 0.0f;
    for (int k = start + lane; k < end; k += VW)
        sum += vals[k] * __ldg(&x[col_idx[k]]);
    unsigned mask = __activemask();
    for (int off = VW / 2; off > 0; off >>= 1)
        sum += __shfl_down_sync(mask, sum, off, VW);
    if (lane == 0) y[row] = sum;
}

void spmv(float *y, const int *row_ptr, const int *col_idx, const float *vals,
          const float *x, int rows, int cols, int nnz)
{
    const int threads = 256;
    double mean = rows > 0 ? (double)nnz / rows : 1.0;
    int vw = mean <= 2 ? 2 : mean <= 4 ? 4 : mean <= 8 ? 8 : mean <= 16 ? 16 : 32;
    long long total = (long long)rows * vw;
    int blocks = (int)((total + threads - 1) / threads);
    switch (vw) {
    case 2:  spmv_vector<2><<<blocks, threads>>>(y, row_ptr, col_idx, vals, x, rows); break;
    case 4:  spmv_vector<4><<<blocks, threads>>>(y, row_ptr, col_idx, vals, x, rows); break;
    case 8:  spmv_vector<8><<<blocks, threads>>>(y, row_ptr, col_idx, vals, x, rows); break;
    case 16: spmv_vector<16><<<blocks, threads>>>(y, row_ptr, col_idx, vals, x, rows); break;
    default: spmv_vector<32><<<blocks, threads>>>(y, row_ptr, col_idx, vals, x, rows); break;
    }
}
