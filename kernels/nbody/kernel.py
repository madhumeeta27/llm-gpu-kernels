"""One all-pairs n-body step. Compute bound with math functions (rsqrt)."""
import numpy as np

SPEC = {
    "name": "nbody",
    "description": "One step of an all-pairs gravitational n-body simulation. "
                   "pos[4*i+0..2] is the position of body i and pos[4*i+3] its mass; "
                   "vel[4*i+0..2] is its velocity (vel[4*i+3] is unused). "
                   "For each body i: acc = sum over all j (including j == i) of "
                   "m_j * d / (|d|^2 + eps2)^(3/2), where d = p_j - p_i. "
                   "Then v' = v + dt * acc and p' = p + dt * v'. "
                   "Write new_pos (with new_pos[4*i+3] = mass) and new_vel (with new_vel[4*i+3] = 0).",
    "args": [
        {"name": "new_pos", "kind": "array", "dtype": "float32", "len": "4 * n", "dir": "out"},
        {"name": "new_vel", "kind": "array", "dtype": "float32", "len": "4 * n", "dir": "out"},
        {"name": "pos", "kind": "array", "dtype": "float32", "len": "4 * n", "dir": "in"},
        {"name": "vel", "kind": "array", "dtype": "float32", "len": "4 * n", "dir": "in"},
        {"name": "dt", "kind": "scalar", "dtype": "float32"},
        {"name": "eps2", "kind": "scalar", "dtype": "float32"},
        {"name": "n", "kind": "scalar", "dtype": "int32"},
    ],
    "bytes": "64 * n",
    # 20 flops per interaction is the usual convention.
    "flops": "20 * n * n",
    "rtol": 1e-3,
    "atol": 1e-4,
}

SIZES = {"test": 256, "small": 4096, "medium": 16384, "large": 32768}


def generate(size, rng):
    n = SIZES[size]
    pos = rng.random((n, 4), dtype=np.float32) * 2 - 1
    pos[:, 3] = rng.random(n, dtype=np.float32) / n + 1.0 / n   # masses
    vel = (rng.random((n, 4), dtype=np.float32) - 0.5) * 0.01
    vel[:, 3] = 0
    return {
        "pos": pos.astype(np.float32).ravel(),
        "vel": vel.astype(np.float32).ravel(),
        "dt": np.float32(0.01),
        "eps2": np.float32(0.01),
        "n": np.int32(n),
    }
