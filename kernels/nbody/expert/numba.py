"""Expert Numba-CUDA version: one thread per body, positions streamed through
shared memory in tiles."""
import math
from numba import cuda, float32

THREADS = 256


@cuda.jit(fastmath=True)
def _nbody(new_pos, new_vel, pos, vel, dt, eps2, n):
    sh = cuda.shared.array((THREADS, 4), float32)
    tid = cuda.threadIdx.x
    i = cuda.grid(1)
    px = py = pz = float32(0.0)
    if i < n:
        px = pos[4 * i]
        py = pos[4 * i + 1]
        pz = pos[4 * i + 2]
    ax = ay = az = float32(0.0)
    for base in range(0, n, THREADS):
        j = base + tid
        if j < n:
            for c in range(4):
                sh[tid, c] = pos[4 * j + c]
        else:
            for c in range(4):
                sh[tid, c] = float32(0.0)
        cuda.syncthreads()
        for t in range(THREADS):
            dx = sh[t, 0] - px
            dy = sh[t, 1] - py
            dz = sh[t, 2] - pz
            r2 = dx * dx + dy * dy + dz * dz + eps2
            inv = float32(1.0) / math.sqrt(r2)
            s = sh[t, 3] * inv * inv * inv
            ax += dx * s
            ay += dy * s
            az += dz * s
        cuda.syncthreads()
    if i < n:
        vx = vel[4 * i] + dt * ax
        vy = vel[4 * i + 1] + dt * ay
        vz = vel[4 * i + 2] + dt * az
        new_vel[4 * i] = vx
        new_vel[4 * i + 1] = vy
        new_vel[4 * i + 2] = vz
        new_vel[4 * i + 3] = float32(0.0)
        new_pos[4 * i] = px + dt * vx
        new_pos[4 * i + 1] = py + dt * vy
        new_pos[4 * i + 2] = pz + dt * vz
        new_pos[4 * i + 3] = pos[4 * i + 3]


def run(new_pos, new_vel, pos, vel, dt, eps2, n):
    blocks = int((n + THREADS - 1) // THREADS)
    _nbody[blocks, THREADS](new_pos, new_vel, pos, vel, dt, eps2, n)
