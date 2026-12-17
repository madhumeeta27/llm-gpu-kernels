"""Driver for Numba-CUDA implementations. Mirrors the C drivers.

Usage: python -m harness.numba_driver <kernel> <impl.py> <in.bin> <out.bin> <reps> <warmup> <scalars...>
"""
import importlib.util
import json
import os
import statistics
import sys
import time

import numpy as np

from harness.spec import NP_TYPE, arrays, eval_expr, load_kernel, scalars


def _int_launch_dims():
    """Make kernel[grid, block] accept numpy integers.

    Scalar arguments arrive as np.int32 (as the prompt promises), so launch
    sizes computed from them are numpy integers. Recent numba-cuda releases
    (the cuda.core launch path) reject those with "LaunchConfig.grid must be
    an int". Casting them here keeps expert and LLM-written code from failing
    for that reason alone.
    """
    try:
        from numba.cuda.dispatcher import CUDADispatcher
    except Exception:          # CUDA simulator or an older layout: nothing to patch
        return
    orig = getattr(CUDADispatcher, "configure", None)
    if orig is None or getattr(orig, "_lgk_int_dims", False):
        return

    def to_int(v):
        if isinstance(v, (tuple, list)):
            return tuple(to_int(x) for x in v)
        if isinstance(v, np.integer):
            return int(v)
        return v

    def configure(self, griddim, blockdim, stream=0, sharedmem=0):
        return orig(self, to_int(griddim), to_int(blockdim), stream, to_int(sharedmem))

    configure._lgk_int_dims = True
    CUDADispatcher.configure = configure


def main(argv):
    kernel, impl_path, inp, outp = argv[1:5]
    reps, warm = int(argv[5]), int(argv[6])
    spec = load_kernel(kernel).SPEC
    sc = {}
    for i, s in enumerate(scalars(spec)):
        raw = argv[7 + i]
        sc[s["name"]] = np.float32(float(raw)) if s["dtype"] == "float32" else np.int32(int(raw))

    from numba import cuda
    _int_launch_dims()

    modspec = importlib.util.spec_from_file_location("impl_under_test", impl_path)
    mod = importlib.util.module_from_spec(modspec)
    modspec.loader.exec_module(mod)

    host, dev = {}, {}
    with open(inp, "rb") as f:
        for a in arrays(spec):
            n = eval_expr(a["len"], sc)
            if a["dir"] == "in":
                host[a["name"]] = np.fromfile(f, dtype=NP_TYPE[a["dtype"]], count=n)
                if host[a["name"]].size != n:
                    sys.exit("driver: short read")
            else:
                host[a["name"]] = np.zeros(max(n, 1), dtype=NP_TYPE[a["dtype"]])[:n]
            dev[a["name"]] = cuda.to_device(host[a["name"]])

    call_args = [dev[a["name"]] if a["kind"] == "array" else sc[a["name"]] for a in spec["args"]]
    for _ in range(warm):
        mod.run(*call_args)
    cuda.synchronize()

    times = []
    # The CUDA simulator (used only for testing without a GPU) has no timing events.
    use_events = os.environ.get("NUMBA_ENABLE_CUDASIM") != "1"
    for _ in range(reps):
        if use_events:
            e0, e1 = cuda.event(), cuda.event()
            e0.record()
            mod.run(*call_args)
            e1.record()
            e1.synchronize()
            times.append(cuda.event_elapsed_time(e0, e1))  # milliseconds
        else:
            t0 = time.perf_counter()
            mod.run(*call_args)
            cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
    cuda.synchronize()

    with open(outp, "wb") as f:
        for a in arrays(spec):
            if a["dir"] != "in":
                dev[a["name"]].copy_to_host().tofile(f)
    times.sort()
    print("RESULT " + json.dumps({"median_ms": statistics.median(times), "min_ms": times[0],
                                  "max_ms": times[-1], "reps": reps}))


if __name__ == "__main__":
    main(sys.argv)
