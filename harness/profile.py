"""Collect a few Nsight Compute metrics for one built implementation.

These numbers explain *why* a kernel is slow, and the LLM experiment feeds
them back to the model. Cloud notebooks often block GPU performance counters
(error ERR_NVGPUCTRPERM); then this returns None and the feedback falls back
to timing and roofline numbers only.
"""
import csv
import io
import pathlib
import shutil
import subprocess

from .core import DATA_DIR, _run_exe, prepare

METRICS = {
    "gpu__time_duration.sum": "kernel_time_ns",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_pct_peak",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_pct_peak",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occupancy_pct",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct": "load_coalescing_pct",
    "smsp__thread_inst_executed_per_inst_executed.ratio": "active_threads_per_warp",
    "launch__registers_per_thread": "registers_per_thread",
    "launch__block_size": "block_size",
    "launch__grid_size": "grid_size",
}


def _num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def profile(built, kernel, size="medium", timeout=900):
    ncu = shutil.which("ncu")
    if not ncu or not built.get("build_ok"):
        return None
    if ncu.lower().endswith(".bat"):
        # Windows installs a batch launcher. Invoke the native CLI directly.
        native = next((pathlib.Path(ncu).parent / "target").glob("windows-*/ncu.exe"), None)
        if native is None:
            return None
        ncu = str(native)
    meta = prepare(kernel, size)
    out_path = pathlib.Path(built["build_dir"]) / f"prof_{size}.bin"
    wrap = [ncu, "--csv", "--target-processes", "all", "--metrics", ",".join(METRICS)]
    r = _run_exe(built, kernel, size, meta, out_path, reps=1, warmup=0, timeout=timeout, wrap=wrap)
    text = r.get("stdout", "")
    if "ERR_NVGPUCTRPERM" in r["run_log"] or '"ID"' not in text:
        return None
    body = text[text.index('"ID"'):]
    per_launch = {}
    for row in csv.DictReader(io.StringIO(body)):
        key = (row.get("ID"), row.get("Kernel Name"))
        name = METRICS.get(row.get("Metric Name"))
        if name:
            per_launch.setdefault(key, {"kernel_name": row.get("Kernel Name")})[name] = _num(row.get("Metric Value"))
    if not per_launch:
        return None
    launches = list(per_launch.values())
    total = sum(l.get("kernel_time_ns") or 0 for l in launches) or 1.0
    # Time-weighted average over all launches; also report the slowest launch.
    agg = {"launches": len(launches)}
    for name in METRICS.values():
        if name in ("kernel_time_ns",):
            continue
        vals = [(l.get(name), l.get("kernel_time_ns") or 0) for l in launches if l.get(name) is not None]
        if vals:
            agg[name] = sum(v * w for v, w in vals) / max(sum(w for _, w in vals), 1e-9)
    agg["kernel_time_ms"] = total / 1e6
    slow = max(launches, key=lambda l: l.get("kernel_time_ns") or 0)
    agg["slowest_kernel"] = slow.get("kernel_name")
    return agg
