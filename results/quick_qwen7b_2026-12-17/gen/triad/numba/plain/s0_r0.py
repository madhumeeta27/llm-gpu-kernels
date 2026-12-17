from numba import cuda
import numpy as np

# Define the CUDA kernel
@cuda.jit
def triad_kernel(a, b, c, s):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = b[i] + s * c[i]

# Define the host function to launch the kernel
def run(a, b, c, s, n):
    # Ensure the arrays are Numba device arrays
    a_device = cuda.to_device(a)
    b_device = cuda.to_device(b)
    c_device = cuda.to_device(c)
    
    # Configure the grid and block size
    threads_per_block = 256
    blocks_per_grid = (n + threads_per_block - 1) // threads_per_block
    
    # Launch the kernel
    triad_kernel[blocks_per_grid, threads_per_block](a_device, b_device, c_device, s)
    
    # Synchronize to ensure all work is done
    cuda.synchronize()
    
    # Copy the result back to the host
    a[:] = a_device.copy_to_host()

# Example usage:
if __name__ == "__main__":
    n = 1024
    a = np.zeros(n, dtype=np.float32)
    b = np.arange(n, dtype=np.float32)
    c = np.arange(n, dtype=np.float32)
    s = 2.0
    
    run(a, b, c, s, n)
    
    print(a)
