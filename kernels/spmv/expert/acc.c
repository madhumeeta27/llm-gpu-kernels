/* Expert OpenACC version: rows spread over gangs and workers, the nonzeros
 * of a row over vector lanes with a vector reduction. */
void spmv(float *restrict y, const int *restrict row_ptr, const int *restrict col_idx,
          const float *restrict vals, const float *restrict x, int rows, int cols, int nnz)
{
#pragma acc parallel loop gang worker num_workers(8) vector_length(32) \
    present(y[0:rows], row_ptr[0:rows+1], col_idx[0:nnz], vals[0:nnz], x[0:cols])
    for (int r = 0; r < rows; r++) {
        float sum = 0.0f;
        int start = row_ptr[r], end = row_ptr[r + 1];
#pragma acc loop vector reduction(+:sum)
        for (int k = start; k < end; k++)
            sum += vals[k] * x[col_idx[k]];
        y[r] = sum;
    }
}
