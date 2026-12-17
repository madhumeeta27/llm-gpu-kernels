"""Build frontend/src/data/demo.json for the dashboard.

Run from the repository root:
    python frontend/scripts/make_demo_data.py [--mock-run runs/mock-acc]

What goes in:
  * kernel specs, serial references, expert code, prompts and feedback messages
    are taken from the real project code (kernels/, llm/prompts.py);
  * the benchmark rows are SYNTHETIC: drawn from a seeded random model so the
    dashboard has something to show before the GPU run. They are not results;
  * if --mock-run points at a finished mock-model run (llm.experiment with
    config/experiment_mock.json style settings), its real rows, compile logs
    and saved prompts are included as the "pipeline check" run.
"""
import argparse
import json
import math
import re
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness.spec import load_kernel, eval_expr  # noqa: E402
from llm.prompts import initial_messages, feedback_message  # noqa: E402

KERNELS = ["triad", "dot", "stencil2d", "spmv", "gemm", "nbody"]
BACKENDS = ["cuda", "acc", "numba"]
T4 = {"name": "Tesla T4", "bw_gbs": 320, "fp32_tflops": 8.1}
HERE = pathlib.Path(__file__).resolve().parent

# Synthetic model knobs (made up, only to make the demo look plausible).
EXPERT_EFF = {"triad": 0.86, "dot": 0.80, "stencil2d": 0.72, "spmv": 0.55, "gemm": 0.42, "nbody": 0.58}
BACKEND_EFF = {"cuda": 1.0, "acc": 0.85, "numba": 0.8}
P_OK = {"cuda": 0.62, "acc": 0.74, "numba": 0.55}
K_OK = {"triad": 0.3, "dot": -0.05, "stencil2d": 0.0, "spmv": -0.18, "gemm": -0.06, "nbody": 0.02}
K_SPEED = {"triad": 0.92, "dot": 0.45, "stencil2d": 0.68, "spmv": 0.33, "gemm": 0.16, "nbody": 0.52}
COMPILE_ERRORS = {
    "cuda": ["error: identifier \"__shfl_down\" is undefined",
             "error: no instance of overloaded function \"atomicAdd\" matches the argument list",
             "error: a __global__ function call must be configured",
             "error: expected a \";\""],
    "acc": ["NVC++-S-0155-Compiler failed to translate accelerator region (see -Minfo messages): Could not find allocated-variable index for symbol",
            "NVC++-S-0155-Accelerator region ignored; see -Minfo messages",
            "error: expected ';' after expression",
            "NVC++-S-1061-Procedures called in a compute region must have acc routine information"],
    "numba": ["numba.core.errors.TypingError: Failed in cuda mode pipeline (step: nopython frontend)",
              "numba.core.errors.TypingError: Unknown attribute 'shfl_down' of type Module(numba.cuda)",
              "SyntaxError: invalid syntax",
              "numba.cuda.cudadrv.error.CudaSupportError: kernel launch config must be a tuple"],
}
RUNTIME_ERRORS = ["an illegal memory access was encountered", "timed out after 120 s",
                  "too many resources requested for launch"]
WRONG_WHY = ["race condition in the reduction", "off-by-one at the boundary", "wrong halo index",
             "missing __syncthreads", "integer overflow in index"]


def medium_scalars(k):
    from harness import core
    return core.prepare(k, "medium")["scalars"]


def bound_ms(spec, sc):
    b = eval_expr(spec["bytes"], sc)
    f = eval_expr(spec["flops"], sc)
    return max(b / (T4["bw_gbs"] * 1e9), f / (T4["fp32_tflops"] * 1e12)) * 1e3, b, f


def profile_for(ratio, k, rng):
    slow = ratio < 0.5
    return {
        "dram_pct_peak": round(min(95, 25 + 60 * min(ratio, 1) + rng.uniform(-6, 6)), 1),
        "sm_pct_peak": round(min(95, 20 + 55 * min(ratio, 1) + rng.uniform(-6, 6)), 1),
        "achieved_occupancy_pct": round(rng.uniform(18, 40) if slow and rng.random() < 0.4 else rng.uniform(55, 92), 1),
        "load_coalescing_pct": round(rng.uniform(12, 45) if slow and k in ("stencil2d", "spmv", "nbody") else rng.uniform(78, 100), 1),
        "active_threads_per_warp": round(rng.uniform(9, 22) if slow and k == "spmv" else rng.uniform(28, 32), 1),
        "registers_per_thread": rng.choice([16, 24, 32, 40, 64]),
        "block_size": rng.choice([128, 256, 256, 512]),
        "grid_size": rng.choice([160, 320, 4096, 65536]),
        "launches": 1 if k != "dot" else rng.choice([1, 2, 2]),
    }


def auto_cause(row):
    if not row["build_ok"]:
        return "compile: " + row["build_log"].splitlines()[-1][:160]
    if not row["run_ok"]:
        return "runtime: " + row["run_log"][:160]
    if not row["correct"]:
        return "wrong result"
    if row["speed_ratio"] is not None and row["speed_ratio"] < 0.5:
        p = row["profile"] or {}
        tags = []
        if p.get("load_coalescing_pct", 100) < 50:
            tags.append("uncoalesced loads")
        if p.get("achieved_occupancy_pct", 100) < 25:
            tags.append("low occupancy")
        if p.get("active_threads_per_warp", 32) < 24:
            tags.append("warp divergence")
        if p.get("launches", 1) > 4:
            tags.append("many launches")
        return "slow (<0.5x expert): " + (", ".join(tags) or "see profile")
    return ""


def make_row(k, be, style, sample, rnd, state, rng, expert_ms, bytes_, flops):
    """state: dict carrying whether the previous round was correct and its ratio."""
    row = {"kernel": k, "backend": be, "style": style, "sample": sample, "round": rnd, "size": "medium",
           "model": "demo (synthetic)", "gpu": T4["name"], "build_ok": True, "run_ok": True, "correct": True,
           "build_log": "", "run_log": "", "median_ms": None, "gbps": None, "gflops": None,
           "max_abs_err": None, "max_rel_err": None, "profile": None}
    p = P_OK[be] + K_OK[k] + (0.05 if style == "hint" else 0)
    if rnd > 0:
        p = 0.97 if state["ok"] else 0.55     # feedback usually fixes the error it was shown
    ok = rng.random() < p
    if not ok:
        kind = rng.random()
        if kind < 0.5:
            row.update(build_ok=False, run_ok=False, correct=False,
                       build_log=f"{k}.{ {'cuda': 'cu', 'acc': 'c', 'numba': 'py'}[be] }:{rng.randint(5, 40)}: " + rng.choice(COMPILE_ERRORS[be]))
        elif kind < 0.7:
            row.update(run_ok=False, correct=False, run_log=rng.choice(RUNTIME_ERRORS))
        else:
            err = 10 ** rng.uniform(-2, 0.5)
            row.update(correct=False, max_abs_err=round(err, 4), max_rel_err=round(err * 3, 4),
                       run_log="(demo) likely " + rng.choice(WRONG_WHY))
        state.update(ok=False)
    else:
        if rnd == 0 or not state.get("ratio"):
            ratio = K_SPEED[k] * (1.12 if style == "hint" else 1.0) * math.exp(rng.gauss(0, 0.35))
            if be == "acc":
                ratio *= 1.15        # directives leave less room to go wrong
        else:
            ratio = state["ratio"] * rng.uniform(1.0, 1.55)
        ratio = min(ratio, 1.15)
        ms = expert_ms / ratio
        row.update(median_ms=round(ms, 4), gbps=round(bytes_ / ms / 1e6, 1), gflops=round(flops / ms / 1e6, 1))
        row["profile"] = profile_for(ratio, k, rng)
        state.update(ok=True, ratio=ratio)
    row["expert_ms"] = round(expert_ms, 4)
    row["speed_ratio"] = round(expert_ms / row["median_ms"], 3) if row["median_ms"] else None
    row["auto_cause"] = auto_cause(row)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-run", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "frontend/src/data/demo.json"))
    args = ap.parse_args()
    rng = random.Random(args.seed)

    kernels, code, prompts, expert_rows, rows = {}, {}, {}, [], []
    for k in KERNELS:
        mod = load_kernel(k)
        spec = mod.SPEC
        sc = medium_scalars(k)
        lb, b, f = bound_ms(spec, sc)
        kernels[k] = {"description": spec["description"], "bytes": b, "flops": f, "ai": f / b,
                      "scalars": sc, "sizes": mod.SIZES, "rtol": spec["rtol"], "atol": spec["atol"],
                      "lower_bound_ms_t4": lb}
        kd = ROOT / "kernels" / k
        code[k] = {"serial": (kd / "ref.c").read_text(),
                   "cuda": (kd / "expert/cuda.cu").read_text(),
                   "acc": (kd / "expert/acc.c").read_text(),
                   "numba": (kd / "expert/numba.py").read_text(),
                   "demo_cuda": (HERE / "demo_samples" / f"{k}.cu").read_text()}
        if (kd / "expert/cuda_cublas.cu").exists():
            code[k]["cublas"] = (kd / "expert/cuda_cublas.cu").read_text()
        prompts[k] = {be: {st: initial_messages(spec, be, st)[1]["content"] for st in ("plain", "hint")}
                      for be in BACKENDS}
        for be in BACKENDS:
            ex_ms = lb / (EXPERT_EFF[k] * BACKEND_EFF[be])
            ex = {"kernel": k, "backend": be, "variant": be, "size": "medium", "gpu": T4["name"],
                  "correct": True, "median_ms": round(ex_ms, 4),
                  "gbps": round(b / ex_ms / 1e6, 1), "gflops": round(f / ex_ms / 1e6, 1)}
            expert_rows.append(ex)
            for style in ("plain", "hint"):
                for s in range(5):
                    st = {"ok": False}
                    r = make_row(k, be, style, s, 0, st, rng, ex_ms, b, f)
                    rows.append(r)
                    if style == "plain":
                        for rnd in (1, 2, 3):
                            prev = rows[-1] if rnd > 1 else r
                            fb_row = dict(prev)
                            r2 = make_row(k, be, "feedback", s, rnd, st, rng, ex_ms, b, f)
                            r2["feedback_in"] = feedback_message(spec, be, fb_row, T4, sc, prev.get("profile"))
                            rows.append(r2)
        if "cublas" in code[k]:
            ms = lb / 0.78
            expert_rows.append({"kernel": k, "backend": "cuda", "variant": "cublas", "size": "medium",
                                "gpu": T4["name"], "correct": True, "median_ms": round(ms, 4),
                                "gbps": round(b / ms / 1e6, 1), "gflops": round(f / ms / 1e6, 1)})

    serial = {}
    res = ROOT / "frontend/scripts/serial_timings.json"
    if res.exists():
        serial = json.loads(res.read_text())

    mock = None
    if args.mock_run:
        md = ROOT / args.mock_run
        mrows = [json.loads(l) for l in (md / "results.jsonl").read_text().splitlines() if l.strip()]
        for r in mrows:
            r["impl"] = str(pathlib.Path(r["impl"]).relative_to(ROOT)) if str(r["impl"]).startswith(str(ROOT)) else r["impl"]
            r["build_log"] = re.sub(r"/\S*/lgkbuild/|/\S*/build/", "build/", r["build_log"].replace(str(ROOT) + "/", ""))[-1500:]
        saved = {}
        for p in sorted((md / "gen").rglob("*.prompt.json")):
            saved[str(p.relative_to(md))] = json.loads(p.read_text())
        replies = {}
        for p in sorted((md / "gen").rglob("*.txt")):
            replies[str(p.relative_to(md))] = p.read_text()
        mock = {"config": json.loads((md / "config.json").read_text()), "rows": mrows,
                "prompts": saved, "replies": replies}

    gpus = json.loads((ROOT / "config/gpus.json").read_text())["gpus"]
    out = {"note": "Benchmark rows are synthetic demo data, not measurements.",
           "kernels": kernels, "code": code, "prompts": prompts, "expert": expert_rows,
           "rows": rows, "gpus": gpus, "serial": serial, "mock_run": mock}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out).replace(str(ROOT) + "/", "")
    text = re.sub(r"/[^\s\"]*/(lgkbuild|build)/", "build/", text)   # local build paths in compiler logs
    pathlib.Path(args.out).write_text(text)
    print(f"wrote {args.out}: {len(rows)} demo rows, mock run: {len(mock['rows']) if mock else 0} rows")


if __name__ == "__main__":
    main()
