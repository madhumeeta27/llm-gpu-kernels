from numba import cuda
import numpy as np

@cuda.jit
def gemm_kernel(C, A, B, n):
    i, j = cuda.grid(2)
    if i < n and j < n:
        C[i * n + j] = 0.0
        for k in range(n):
            C[i * n + j] += A[i * n + k] * B[k * n + j]

def run(C, A, B, n):
    threads_per_block = (16, 16)
    blocks_per_grid = (n // threads_per_block[0], n // threads_per_block[1])
    
    gemm_kernel[blocks_per_grid, threads_per_block](C, A, B, n)

# Example usage:
# n = 1024
# A = np.random.rand(n, n).astype(np.float32)
# B = np.random.rand(n, n).astype(np.float32)
# C = np.zeros((n, n), dtype=np.float32)
# A_gpu = cuda.to_device(A)
# B_gpu = cuda.to_device(B)
# C_gpu = cuda.to_device(C)
# run(C_gpu, A_gpu, B_gpu, n)
# C = C_gpu.copy_to_host()
