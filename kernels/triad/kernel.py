"""STREAM triad: a[i] = b[i] + s * c[i]. Memory-bandwidth bound."""
import numpy as np

SPEC = {
    "name": "triad",
    "description": "STREAM triad: a[i] = b[i] + s * c[i] for 0 <= i < n.",
    "args": [
        {"name": "a", "kind": "array", "dtype": "float32", "len": "n", "dir": "out"},
        {"name": "b", "kind": "array", "dtype": "float32", "len": "n", "dir": "in"},
        {"name": "c", "kind": "array", "dtype": "float32", "len": "n", "dir": "in"},
        {"name": "s", "kind": "scalar", "dtype": "float32"},
        {"name": "n", "kind": "scalar", "dtype": "int32"},
    ],
    # Python expressions over the scalar arguments, used for roofline numbers.
    "bytes": "12 * n",
    "flops": "2 * n",
    "rtol": 1e-5,
    "atol": 1e-6,
}

SIZES = {"test": 4096, "small": 1 << 20, "medium": 1 << 24, "large": 1 << 26}


def generate(size, rng):
    n = SIZES[size]
    return {
        "b": rng.random(n, dtype=np.float32),
        "c": rng.random(n, dtype=np.float32),
        "s": np.float32(3.0),
        "n": np.int32(n),
    }
