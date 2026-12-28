"""Run implementations through the harness and save one CSV row per run.

Examples:
  python -m harness.run --impl expert                       # all expert versions, medium size
  python -m harness.run --impl expert --sizes small,medium,large --profile
  python -m harness.run --kernels gemm --backends cuda --impl path/to/my_gemm.cu
"""
import argparse
import csv
import json
import pathlib
import sys

from . import core, gpuinfo
from .spec import BACKENDS, KERNELS, expert_impls

COLUMNS = ["gpu", "kernel", "backend", "variant", "size", "build_ok", "run_ok", "correct",
           "median_ms", "min_ms", "gbps", "gflops", "pct_peak_bw", "pct_peak_flops",
           "max_abs_err", "max_rel_err", "impl", "profile", "build_log", "run_log"]


def add_peaks(row, pk):
    row["gpu"] = pk["name"]
    row["pct_peak_bw"] = (100 * row["gbps"] / pk["bw_gbs"]) if row.get("gbps") and pk["bw_gbs"] else None
    row["pct_peak_flops"] = (100 * row["gflops"] / (pk["fp32_tflops"] * 1e3)) if row.get("gflops") and pk["fp32_tflops"] else None
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--backends", default=",".join(BACKENDS))
    ap.add_argument("--impl", default="expert", help="'expert' or a path to one source file")
    ap.add_argument("--sizes", default="medium")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--profile", action="store_true", help="also collect Nsight Compute metrics (medium size)")
    ap.add_argument("--out", default="results/expert.csv")
    args = ap.parse_args()

    print("toolchains:", json.dumps(core.toolchain_status()), file=sys.stderr)
    pk = gpuinfo.peaks()
    print("gpu:", pk, file=sys.stderr)
    sizes = args.sizes.split(",")
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        for k in args.kernels.split(","):
            for be in args.backends.split(","):
                if args.impl == "expert":
                    impls = expert_impls(k, be)
                else:
                    impls = {pathlib.Path(args.impl).stem: pathlib.Path(args.impl)}
                for variant, path in impls.items():
                    b = core.build(k, be, path)
                    prof = None
                    if args.profile and "medium" in sizes and b["build_ok"] and be != "serial":
                        from .profile import profile
                        prof = profile(b, k)
                    for row in core.evaluate(k, be, path, sizes, args.reps, args.warmup, built=b):
                        row["variant"] = variant
                        row["profile"] = json.dumps(prof) if prof and row["size"] == "medium" else ""
                        add_peaks(row, pk)
                        w.writerow(row)
                        f.flush()
                        status = "OK " if row["correct"] else ("WRONG" if row["run_ok"] else ("RUNERR" if row["build_ok"] else "BUILDERR"))
                        ms = f"{row['median_ms']:.3f} ms" if row["median_ms"] is not None else ""
                        print(f"{status:8s} {k:10s} {be:6s} {variant:12s} {row['size']:7s} {ms}", flush=True)
                        if not row["build_ok"]:
                            print("   " + row["build_log"][-600:].replace("\n", "\n   "))
                        elif not row["run_ok"]:
                            print("   " + row["run_log"][-600:].replace("\n", "\n   "))


if __name__ == "__main__":
    main()
