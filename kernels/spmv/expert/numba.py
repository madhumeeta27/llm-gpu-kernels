"""Expert Numba-CUDA version: CSR-vector with a 16-lane sub-warp per row and
warp shuffles for the row sum."""
from numba import cuda, float32

VW = 16
THREADS = 256


@cuda.jit(fastmath=True)
def _spmv(y, row_ptr, col_idx, vals, x, rows):
    tid = cuda.grid(1)
    row = tid // VW
    lane = tid % VW
    s = float32(0.0)
    if row < rows:
        k = row_ptr[row] + lane
        end = row_ptr[row + 1]
        while k < end:
            s += vals[k] * x[col_idx[k]]
            k += VW
    # All 32 lanes take part in the shuffles (rows past the end add zero).
    off = VW // 2
    while off > 0:
        s += cuda.shfl_down_sync(0xFFFFFFFF, s, off)
        off //= 2
    if row < rows and lane == 0:
        y[row] = s


def run(y, row_ptr, col_idx, vals, x, rows, cols, nnz):
    blocks = int((int(rows) * VW + THREADS - 1) // THREADS)
    _spmv[blocks, THREADS](y, row_ptr, col_idx, vals, x, rows)
