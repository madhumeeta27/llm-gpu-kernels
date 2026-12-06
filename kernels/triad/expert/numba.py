"""Expert Numba-CUDA version. Arrays are device arrays."""
from numba import cuda


@cuda.jit(fastmath=True)
def _triad(a, b, c, s, n):
    start = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(start, n, stride):
        a[i] = b[i] + s * c[i]


def _sm_count():
    try:
        return cuda.get_current_device().MULTIPROCESSOR_COUNT
    except AttributeError:      # CUDA simulator, used for testing without a GPU
        return 4


def run(a, b, c, s, n):
    sms = _sm_count()
    _triad[sms * 8, 256](a, b, c, s, n)
