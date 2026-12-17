"""Expert Numba-CUDA version: shared-memory tiling (TPB x TPB tiles)."""
from numba import cuda, float32

TPB = 16


@cuda.jit(fastmath=True)
def _gemm(C, A, B, n):
    sA = cuda.shared.array((TPB, TPB), float32)
    sB = cuda.shared.array((TPB, TPB), float32)
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    col = cuda.blockIdx.x * TPB + tx
    row = cuda.blockIdx.y * TPB + ty
    acc = float32(0.0)
    for t in range((n + TPB - 1) // TPB):
        ak = t * TPB + tx
        bk = t * TPB + ty
        sA[ty, tx] = A[row * n + ak] if (row < n and ak < n) else float32(0.0)
        sB[ty, tx] = B[bk * n + col] if (bk < n and col < n) else float32(0.0)
        cuda.syncthreads()
        for k in range(TPB):
            acc += sA[ty, k] * sB[k, tx]
        cuda.syncthreads()
    if row < n and col < n:
        C[row * n + col] = acc


def run(C, A, B, n):
    grid = (int((n + TPB - 1) // TPB), int((n + TPB - 1) // TPB))
    _gemm[grid, (TPB, TPB)](C, A, B, n)
