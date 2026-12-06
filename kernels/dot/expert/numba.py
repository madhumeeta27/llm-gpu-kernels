"""Expert Numba-CUDA version: grid-stride partial sums, shared-memory tree
per block, then a second single-block pass."""
import numpy as np
from numba import cuda, float32

THREADS = 256
MAX_BLOCKS = 1024
_partial = None


@cuda.jit(fastmath=True)
def _block_reduce(x, y, partial, n, use_product):
    sm = cuda.shared.array(THREADS, float32)
    tid = cuda.threadIdx.x
    acc = float32(0.0)
    i = cuda.grid(1)
    stride = cuda.gridsize(1)
    while i < n:
        if use_product:
            acc += x[i] * y[i]
        else:
            acc += x[i]
        i += stride
    sm[tid] = acc
    cuda.syncthreads()
    s = THREADS // 2
    while s > 0:
        if tid < s:
            sm[tid] += sm[tid + s]
        cuda.syncthreads()
        s //= 2
    if tid == 0:
        partial[cuda.blockIdx.x] = sm[0]


def _sm_count():
    try:
        return cuda.get_current_device().MULTIPROCESSOR_COUNT
    except AttributeError:      # CUDA simulator, used for testing without a GPU
        return 4


def run(result, x, y, n):
    global _partial
    if _partial is None:
        _partial = cuda.device_array(MAX_BLOCKS, dtype=np.float32)
    sms = _sm_count()
    blocks = min(sms * 8, MAX_BLOCKS)
    _block_reduce[blocks, THREADS](x, y, _partial, n, True)
    _block_reduce[1, THREADS](_partial, _partial, result, blocks, False)
