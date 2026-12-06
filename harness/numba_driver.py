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


def main(argv):
    kernel, impl_path, inp, outp = argv[1:5]
    reps, warm = int(argv[5]), int(argv[6])
    spec = load_kernel(kernel).SPEC
    sc = {}
    for i, s in enumerate(scalars(spec)):
        raw = argv[7 + i]
        sc[s["name"]] = np.float32(float(raw)) if s["dtype"] == "float32" else np.int32(int(raw))

    from numba import cuda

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
