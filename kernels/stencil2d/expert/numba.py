"""Expert Numba-CUDA version: 2D grid, x maps to columns for coalescing,
shared-memory tile with halo."""
from numba import cuda, float32

BX = 32
BY = 8
SH_Y = BY + 2   # tile rows including halo
SH_X = BX + 2   # tile columns including halo


@cuda.jit(fastmath=True)
def _stencil(out, inp, nx, ny):
    t = cuda.shared.array((SH_Y, SH_X), float32)
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    gx = cuda.blockIdx.x * BX + tx
    gy = cuda.blockIdx.y * BY + ty
    # Cooperative load of tile and halo.
    ly = ty
    while ly < SH_Y:
        yy = cuda.blockIdx.y * BY + ly - 1
        lx = tx
        while lx < SH_X:
            xx = cuda.blockIdx.x * BX + lx - 1
            v = float32(0.0)
            if yy >= 0 and yy < ny and xx >= 0 and xx < nx:
                v = inp[yy * nx + xx]
            t[ly, lx] = v
            lx += BX
        ly += BY
    cuda.syncthreads()
    if gx < nx and gy < ny:
        k = gy * nx + gx
        if gy == 0 or gx == 0 or gy == ny - 1 or gx == nx - 1:
            out[k] = t[ty + 1, tx + 1]
        else:
            out[k] = float32(0.25) * (t[ty, tx + 1] + t[ty + 2, tx + 1]
                                      + t[ty + 1, tx] + t[ty + 1, tx + 2])


def run(out, inp, nx, ny):
    grid = (int((nx + BX - 1) // BX), int((ny + BY - 1) // BY))
    _stencil[grid, (BX, BY)](out, inp, nx, ny)
