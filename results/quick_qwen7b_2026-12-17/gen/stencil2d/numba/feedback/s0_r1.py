import numpy as np
from numba import cuda, float32, int32

@cuda.jit
def jacobi_sweep_kernel(out, inp, nx, ny):
    i, j = cuda.grid(2)
    if i > 0 and i < ny - 1 and j > 0 and j < nx - 1:
        k = i * nx + j
        out[k] = 0.25f * (inp[k - nx] + inp[k + nx] + inp[k - 1] + inp[k + 1])
    else:
        k = i * nx + j
        out[k] = inp[k]

def run(out, inp, nx, ny):
    threads_per_block = 16, 16
    blocks_per_grid_x = (nx + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (ny + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)
    
    jacobi_sweep_kernel[blocks_per_grid, threads_per_block](out, inp, nx, ny)

# Example usage:
# nx, ny = 32, 32
# inp = np.random.rand(ny * nx).astype(np.float32)
# out = np.empty_like(inp)
# run(out, inp, nx, ny)
# print(out)
