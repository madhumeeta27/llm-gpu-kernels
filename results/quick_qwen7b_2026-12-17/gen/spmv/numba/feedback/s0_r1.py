import numpy as np
from numba import cuda

@cuda.jit
def spmv_kernel(y, row_ptr, col_idx, vals, x, rows, cols, nnz):
    row = cuda.grid(1)
    if row < rows:
        sum_val = 0.0
        for k in range(row_ptr[row], row_ptr[row + 1]):
            sum_val += vals[k] * x[col_idx[k]]
        y[row] = sum_val

def run(y, row_ptr, col_idx, vals, x, rows, cols, nnz):
    threads_per_block = 256
    blocks_per_grid = (rows + threads_per_block - 1) // threads_per_block
    spmv_kernel[blocks_per_grid, threads_per_block](y, row_ptr, col_idx, vals, x, rows, cols, nnz)

# Example usage:
# rows = 100
# cols = 200
# nnz = 500
# row_ptr = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=np.int32)
# col_idx = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int32)
# vals = np.random.rand(nnz)
# x = np.random.rand(cols)
# y = np.zeros(rows, dtype=np.float32)
# run(y, row_ptr, col_idx, vals, x, rows, cols, nnz)
# print(y)
