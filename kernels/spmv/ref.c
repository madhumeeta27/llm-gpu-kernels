/* Serial reference: CSR sparse matrix-vector multiply. */
void spmv(float *y, const int *row_ptr, const int *col_idx, const float *vals,
          const float *x, int rows, int cols, int nnz)
{
    for (int r = 0; r < rows; r++) {
        float sum = 0.0f;
        for (int k = row_ptr[r]; k < row_ptr[r + 1]; k++)
            sum += vals[k] * x[col_idx[k]];
        y[r] = sum;
    }
}
