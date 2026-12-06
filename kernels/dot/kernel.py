"""Dot product reduction: result[0] = sum(x[i] * y[i]). Tests reductions."""
import numpy as np

SPEC = {
    "name": "dot",
    "description": "Dot product: result[0] = sum over i of x[i] * y[i], for 0 <= i < n. "
                   "result points to a single float.",
    "args": [
        {"name": "result", "kind": "array", "dtype": "float32", "len": "1", "dir": "out"},
        {"name": "x", "kind": "array", "dtype": "float32", "len": "n", "dir": "in"},
        {"name": "y", "kind": "array", "dtype": "float32", "len": "n", "dir": "in"},
        {"name": "n", "kind": "scalar", "dtype": "int32"},
    ],
    "bytes": "8 * n",
    "flops": "2 * n",
    # Float32 sums in a different order differ from the double-precision reference.
    "rtol": 1e-3,
    "atol": 1e-3,
}

SIZES = {"test": 4096, "small": 1 << 20, "medium": 1 << 24, "large": 1 << 26}


def generate(size, rng):
    n = SIZES[size]
    # Values in [-1, 1] keep the sum small and the relative error meaningful.
    return {
        "x": (rng.random(n, dtype=np.float32) * 2 - 1).astype(np.float32),
        "y": (rng.random(n, dtype=np.float32) * 2 - 1).astype(np.float32),
        "n": np.int32(n),
    }
