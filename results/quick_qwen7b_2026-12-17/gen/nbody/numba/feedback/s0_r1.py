from numba import cuda
import numpy as np
import math

@cuda.jit(device=True)
def nbody_kernel(new_pos, new_vel, pos, vel, dt, eps2, n):
    i = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x
    if i >= n:
        return

    px = pos[4 * i]
    py = pos[4 * i + 1]
    pz = pos[4 * i + 2]
    ax = 0.0f
    ay = 0.0f
    az = 0.0f

    for j in range(n):
        dx = pos[4 * j] - px
        dy = pos[4 * j + 1] - py
        dz = pos[4 * j + 2] - pz
        r2 = dx * dx + dy * dy + dz * dz + eps2
        inv = 1.0f / math.sqrt(r2)
        s = pos[4 * j + 3] * inv * inv * inv
        ax += dx * s
        ay += dy * s
        az += dz * s

    vx = vel[4 * i] + dt * ax
    vy = vel[4 * i + 1] + dt * ay
    vz = vel[4 * i + 2] + dt * az

    new_vel[4 * i] = vx
    new_vel[4 * i + 1] = vy
    new_vel[4 * i + 2] = vz
    new_vel[4 * i + 3] = 0.0f

    new_pos[4 * i] = px + dt * vx
    new_pos[4 * i + 1] = py + dt * vy
    new_pos[4 * i + 2] = pz + dt * vz
    new_pos[4 * i + 3] = pos[4 * i + 3]

def run(new_pos, new_vel, pos, vel, dt, eps2, n):
    threads_per_block = 256
    blocks_per_grid = (n + threads_per_block - 1) // threads_per_block

    nbody_kernel[blocks_per_grid, threads_per_block](new_pos, new_vel, pos, vel, dt, eps2, n)
