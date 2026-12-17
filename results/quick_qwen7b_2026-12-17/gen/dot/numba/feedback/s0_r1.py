from numba import cuda
import numpy as np
import math

@cuda.jit
def dot_kernel(result, x, y, n):
    i = cuda.grid(1)
    if i < n:
        result[0] += x[i] * y[i]

def run(result, x, y, n):
    threads_per_block = 256
    blocks_per_grid = math.ceil(n / threads_per_block)
    dot_kernel[blocks_per_grid, threads_per_block](result, x, y, n)
