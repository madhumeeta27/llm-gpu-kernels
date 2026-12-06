"""Dense matrix multiply C = A * B, square n x n, row-major. Compute bound."""
import numpy as np

SPEC = {
    "name": "gemm",
    "description": "Dense matrix multiply C = A * B. All matrices are n x n, row-major, float32: "
                   "C[i*n+j] = sum over k of A[i*n+k] * B[k*n+j].",
    "args": [
        {"name": "C", "kind": "array", "dtype": "float32", "len": "n * n", "dir": "out"},
        {"name": "A", "kind": "array", "dtype": "float32", "len": "n * n", "dir": "in"},
        {"name": "B", "kind": "array", "dtype": "float32", "len": "n * n", "dir": "in"},
        {"name": "n", "kind": "scalar", "dtype": "int32"},
    ],
    "bytes": "12 * n * n",
    "flops": "2 * n * n * n",
    "rtol": 1e-3,
    "atol": 1e-3,
}

SIZES = {"test": 64, "small": 512, "medium": 1024, "large": 2048}


def generate(size, rng):
    n = SIZES[size]
    return {
        "A": (rng.random(n * n, dtype=np.float32) - 0.5).astype(np.float32),
        "B": (rng.random(n * n, dtype=np.float32) - 0.5).astype(np.float32),
        "n": np.int32(n),
    }
