"""One Jacobi sweep of a 5-point 2D stencil. Tests shared memory and data reuse."""
import numpy as np

SPEC = {
    "name": "stencil2d",
    "description": "One Jacobi sweep of a 5-point stencil on a row-major ny x nx grid. "
                   "For interior points (0 < i < ny-1, 0 < j < nx-1): "
                   "out[i*nx+j] = 0.25f * (inp[(i-1)*nx+j] + inp[(i+1)*nx+j] + inp[i*nx+j-1] + inp[i*nx+j+1]). "
                   "Boundary points are copied: out[k] = inp[k].",
    "args": [
        {"name": "out", "kind": "array", "dtype": "float32", "len": "nx * ny", "dir": "out"},
        {"name": "inp", "kind": "array", "dtype": "float32", "len": "nx * ny", "dir": "in"},
        {"name": "nx", "kind": "scalar", "dtype": "int32"},
        {"name": "ny", "kind": "scalar", "dtype": "int32"},
    ],
    "bytes": "8 * nx * ny",
    "flops": "4 * nx * ny",
    "rtol": 1e-5,
    "atol": 1e-6,
}

SIZES = {"test": 64, "small": 1024, "medium": 4096, "large": 8192}


def generate(size, rng):
    n = SIZES[size]
    return {"inp": rng.random(n * n, dtype=np.float32), "nx": np.int32(n), "ny": np.int32(n)}
