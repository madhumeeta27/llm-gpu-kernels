"""Turn raw results into the paper's tables and figures.

  python -m analysis.analyze --expert results/expert.csv --runs runs/*/results.jsonl --out results/analysis

Speed ratio = expert time / LLM time for the same kernel, backend, size and
GPU. Above 1 means the LLM version is faster than the hand-written one.
Every figure has a CSV next to it with the same numbers (the table view).
"""
import argparse
import glob
import json
import math
import pathlib

import numpy as np
import pandas as pd

# Categorical colours in fixed order (validated for colour-vision deficiency),
# plus a marker per series so identity never depends on colour alone.
COLORS = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "s", "^"]
BACKEND_LABEL = {"cuda": "CUDA", "acc": "OpenACC", "numba": "Numba"}
STYLE_LABEL = {"plain": "Plain", "hint": "Hint", "feedback": "Feedback (final)"}


def pass_at_k(n, c, k):
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def is_setup_error(row):
    log = str(row.get("run_log", ""))
    return (row["backend"] == "numba" and row["build_ok"] and not row["run_ok"]
            and any(s in log for s in ("cuda-bindings", "cuda.core", "No module named 'numba")))


def load(expert_csv, run_files):
    ex = pd.read_csv(expert_csv)
    ex["gpu"] = ex["gpu"].astype(object).fillna("unknown")
    ex = ex[ex["variant"] == ex["backend"]]           # hand-written expert, not cuBLAS
    ex = ex[ex["correct"] == True][["gpu", "kernel", "backend", "size", "median_ms"]]
    ex = ex.groupby(["gpu", "kernel", "backend", "size"], as_index=False)["median_ms"].median()
    ex = ex.rename(columns={"median_ms": "expert_ms"})
    rows = []
    for f in run_files:
        for line in open(f):
            rows.append(json.loads(line))
    llm = pd.DataFrame(rows)
    llm["gpu"] = llm["gpu"].astype(object).fillna("unknown")
    llm = llm.merge(ex, on=["gpu", "kernel", "backend", "size"], how="left")
    llm["speed_ratio"] = np.where(llm["correct"] & llm["median_ms"].notna(),
                                  llm["expert_ms"] / llm["median_ms"], np.nan)
    return ex, llm


def final_versions(llm):
    """One row per sample and style: round 0 for plain/hint, last round for feedback."""
    fb = llm[llm["style"] == "feedback"]
    # Different runs and interrupted samples can have different round counts.
    identity = [c for c in ("run", "model", "gpu", "size", "kernel", "backend", "sample") if c in llm]
    last = fb.sort_values("round", kind="stable").drop_duplicates(identity, keep="last")
    return pd.concat([llm[llm["style"] != "feedback"], last])


def correctness_table(llm, k_values=(1, 5)):
    fin = final_versions(llm)
    out = []
    for (model, be, style), g in fin.groupby(["model", "backend", "style"]):
        rec = {"model": model, "backend": be, "style": style, "versions": len(g),
               "setup_errors": sum(is_setup_error(row) for _, row in g.iterrows()),
               "build_pct": 100 * g["build_ok"].mean(), "correct_pct": 100 * g["correct"].mean()}
        for k in k_values:
            vals = []
            tasks = [col for col in ("gpu", "size", "kernel") if col in g]
            for _, gk in g.groupby(tasks, dropna=False):
                n, c = len(gk), int(gk["correct"].sum())
                if n >= k:
                    vals.append(pass_at_k(n, c, k))
            rec[f"pass@{k}"] = float(np.mean(vals)) if vals else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def speed_table(llm):
    fin = final_versions(llm)
    ok = fin[fin["speed_ratio"].notna()]
    out = []
    for (model, be, style, kern), g in ok.groupby(["model", "backend", "style", "kernel"]):
        out.append({"model": model, "backend": be, "style": style, "kernel": kern,
                    "correct_versions": len(g),
                    "median_speed_ratio": g["speed_ratio"].median(),
                    "best_speed_ratio": g["speed_ratio"].max(),
                    "share_within_80pct_of_expert": (g["speed_ratio"] >= 0.8).mean()})
    return pd.DataFrame(out)


def feedback_table(llm):
    """Per round: share correct and median best-so-far speed ratio per sample."""
    base = llm[llm["style"] == "plain"].assign(round=0)
    fb = llm[llm["style"] == "feedback"]
    chain = pd.concat([base, fb]).sort_values("round")
    out = []
    for (model, be), g in chain.groupby(["model", "backend"]):
        ever_ok, best = {}, {}
        for r, gr in g.groupby("round"):
            for _, row in gr.iterrows():
                key = tuple(row.get(col) for col in ("run", "gpu", "size", "kernel", "sample"))
                ever_ok[key] = ever_ok.get(key, False) or bool(row["correct"])
                if not pd.isna(row["speed_ratio"]):
                    best[key] = max(best.get(key, 0.0), row["speed_ratio"])
            vals = np.array(list(best.values()))
            out.append({"model": model, "backend": be, "round": r,
                        "correct_pct_this_round": 100 * gr["correct"].mean(),
                        "correct_pct_best_so_far": 100 * np.mean(list(ever_ok.values())),
                        "median_best_speed_ratio_of_correct": float(np.median(vals)) if len(vals) else np.nan})
    return pd.DataFrame(out)


def failure_table(llm):
    """Failures and slow versions, with an automatic first guess at the cause.
    Fill in `manual_label` by reading the code; the paper reports the manual labels."""
    fin = final_versions(llm)
    recs = []
    for _, r in fin.iterrows():
        cause = ""
        if not r["build_ok"]:
            log = str(r.get("build_log", ""))
            cause = "compile: " + next((l.strip() for l in log.splitlines() if "error" in l.lower()), "unknown")[:160]
        elif not r["run_ok"]:
            log = str(r.get("run_log", ""))
            if is_setup_error(r):
                cause = "environment: Numba could not start"
            else:
                cause = "runtime: " + ("timeout" if "timed out" in log else
                                       "illegal memory access" if "illegal" in log.lower() else
                                       next((l.strip() for l in log.splitlines()[::-1] if l.strip()), "unknown")[:160])
        elif not r["correct"]:
            cause = "wrong result"
        elif not pd.isna(r["speed_ratio"]) and r["speed_ratio"] < 0.5:
            p = r.get("profile") or {}
            if isinstance(p, str):
                p = json.loads(p) if p else {}
            tags = []
            if p.get("load_coalescing_pct") is not None and p["load_coalescing_pct"] < 50:
                tags.append("uncoalesced loads")
            if p.get("achieved_occupancy_pct") is not None and p["achieved_occupancy_pct"] < 25:
                tags.append("low occupancy")
            if p.get("active_threads_per_warp") is not None and p["active_threads_per_warp"] < 24:
                tags.append("warp divergence")
            if p.get("launches") is not None and p["launches"] > 4:
                tags.append("many launches")
            cause = "slow (<0.5x expert): " + (", ".join(tags) or "see profile")
        if cause:
            recs.append({"run": r.get("run"), "gpu": r.get("gpu"), "size": r.get("size"),
                         "model": r["model"], "kernel": r["kernel"], "backend": r["backend"],
                         "style": r["style"], "sample": r["sample"], "round": r["round"],
                         "speed_ratio": r["speed_ratio"], "auto_cause": cause, "manual_label": "",
                         "code": r["impl"]})
    return pd.DataFrame(recs)


# ------------------------------------------------------------------ figures

def _style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_correctness(ct, path, model):
    import matplotlib.pyplot as plt
    d = ct[ct["model"] == model]
    styles = [s for s in ["plain", "hint", "feedback"] if s in set(d["style"])]
    backends = [b for b in ["cuda", "acc", "numba"] if b in set(d["backend"])]
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=200)
    w = 0.8 / max(len(styles), 1)
    for i, st in enumerate(styles):
        ys = [float(d[(d["backend"] == b) & (d["style"] == st)]["pass@1"].iloc[0])
              if len(d[(d["backend"] == b) & (d["style"] == st)]) else 0 for b in backends]
        xs = np.arange(len(backends)) + (i - (len(styles) - 1) / 2) * w
        ax.bar(xs, ys, width=w * 0.92, color=COLORS[["plain", "hint", "feedback"].index(st)], label=STYLE_LABEL[st], edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(backends)), [BACKEND_LABEL[b] for b in backends])
    ax.set_ylim(0, 1)
    ax.set_ylabel("pass@1 (share correct)")
    _style_axes(ax)
    ax.legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(styles))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_speed(llm, path, model):
    import matplotlib.pyplot as plt
    fin = final_versions(llm)
    d = fin[(fin["model"] == model) & fin["speed_ratio"].notna()]
    kernels = [k for k in ["triad", "dot", "stencil2d", "spmv", "gemm", "nbody"] if k in set(d["kernel"])]
    backends = [b for b in ["cuda", "acc", "numba"] if b in set(d["backend"])]
    fig, ax = plt.subplots(figsize=(7.0, 2.4), dpi=200)
    rng = np.random.default_rng(0)
    w = 0.8 / max(len(backends), 1)
    for i, b in enumerate(backends):
        for xi, k in enumerate(kernels):
            v = d[(d["backend"] == b) & (d["kernel"] == k)]["speed_ratio"].values
            if not len(v):
                continue
            x = xi + (i - (len(backends) - 1) / 2) * w
            ci = ["cuda", "acc", "numba"].index(b)    # colour follows the backend, not its position
            ax.scatter(x + rng.uniform(-w * 0.25, w * 0.25, len(v)), v, s=12, color=COLORS[ci],
                       marker=MARKERS[ci], alpha=0.75, linewidths=0, label=BACKEND_LABEL[b] if xi == 0 else None)
            ax.hlines(np.median(v), x - w * 0.4, x + w * 0.4, color="#333333", linewidth=1.2)
    if not len(d):
        plt.close(fig)
        return
    ax.axhline(1.0, color="#9c9c9c", linewidth=1, linestyle="--")
    ax.text(len(kernels) - 0.5, 1.0, " expert", va="center", fontsize=6, color="#555555")
    ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xticks(range(len(kernels)), kernels)
    ax.set_ylabel("speed vs expert (log)")
    _style_axes(ax)
    ax.legend(fontsize=6, frameon=False, ncol=len(backends), loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_feedback(fbt, path, model):
    import matplotlib.pyplot as plt
    d = fbt[fbt["model"] == model]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), dpi=200)
    for b in [b for b in ["cuda", "acc", "numba"] if b in set(d["backend"])]:
        i = ["cuda", "acc", "numba"].index(b)
        g = d[d["backend"] == b].sort_values("round")
        axes[0].plot(g["round"], g["correct_pct_best_so_far"], color=COLORS[i], marker=MARKERS[i],
                     linewidth=2, markersize=5, label=BACKEND_LABEL[b])
        axes[1].plot(g["round"], g["median_best_speed_ratio_of_correct"], color=COLORS[i],
                     marker=MARKERS[i], linewidth=2, markersize=5, label=BACKEND_LABEL[b])
    axes[0].set_ylabel("correct, best so far (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("median speed vs expert (×)")
    axes[1].axhline(1.0, color="#9c9c9c", linewidth=1, linestyle="--")
    for ax in axes:
        ax.set_xlabel("feedback round (0 = plain prompt)")
        ax.set_xticks(sorted(d["round"].unique()))
        _style_axes(ax)
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_roofline(ex_full, llm, path, model, gpu, bw, tflops):
    """Expert versions (hollow) and each kernel's best LLM version (filled) under the roofline."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=200)
    ai = np.logspace(-2, 3, 200)
    ax.plot(ai, np.minimum(ai * bw, tflops * 1e3), color="#555555", linewidth=1.5)
    fin = final_versions(llm[llm["gpu"] == gpu])
    ex_full = ex_full[ex_full["gpu"] == gpu]
    for i, b in enumerate(["cuda", "acc", "numba"]):
        for k in ["triad", "dot", "stencil2d", "spmv", "gemm", "nbody"]:
            e = ex_full[(ex_full["kernel"] == k) & (ex_full["backend"] == b) & (ex_full["variant"] == b)
                        & (ex_full["size"] == "medium") & (ex_full["correct"] == True)]
            l = fin[(fin["model"] == model) & (fin["kernel"] == k) & (fin["backend"] == b)
                    & (fin["size"] == "medium") & fin["correct"]]
            # Both rates use the same kernel time. Their ratio is FLOPs/byte
            # for the actual workload, without recompiling a CPU reference.
            rates = pd.concat([e, l])
            rates = rates[(rates["gbps"] > 0) & (rates["gflops"] > 0)]
            if rates.empty:
                continue
            x = (rates["gflops"] / rates["gbps"]).median()
            if len(e):
                ax.scatter(x, e["gflops"].median(), s=26, facecolors="none", edgecolors=COLORS[i],
                           marker=MARKERS[i], linewidths=1.2)
            if len(l):
                ax.scatter(x, l["gflops"].max(), s=22, color=COLORS[i], marker=MARKERS[i], linewidths=0,
                           label=BACKEND_LABEL[b] if k == "triad" else None)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (flop/byte)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title(f"{gpu}: hollow = expert, filled = best LLM", fontsize=6)
    _style_axes(ax)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", default="results/expert.csv")
    ap.add_argument("--runs", nargs="+", default=sorted(glob.glob("runs/*/results.jsonl")))
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ex, llm = load(args.expert, args.runs)
    ex_full = pd.read_csv(args.expert)
    ct, st, fbt, ft = correctness_table(llm), speed_table(llm), feedback_table(llm), failure_table(llm)
    for name, df in [("correctness", ct), ("speed", st), ("feedback", fbt), ("failures", ft),
                     ("expert", ex)]:
        df.to_csv(out / f"table_{name}.csv", index=False)
    with open(out / "summary.md", "w") as f:
        f.write("Setup errors count as unsuccessful attempts in end-to-end correctness and pass@k. "
                "Those attempts provide no evidence about numerical correctness.\n\n")
        for name, df in [("Correctness (final versions)", ct), ("Speed vs expert", st), ("Feedback rounds", fbt)]:
            f.write(f"## {name}\n\n{df.to_markdown(index=False, floatfmt='.4g') if len(df) else '(no data)'}\n\n")

    from harness.gpuinfo import peaks
    for model in sorted(llm["model"].unique()):
        tag = str(model).replace("/", "_")
        fig_correctness(ct, out / f"fig_correctness_{tag}.png", model)
        fig_speed(llm, out / f"fig_speed_{tag}.png", model)
        if len(fbt):
            fig_feedback(fbt, out / f"fig_feedback_{tag}.png", model)
        devices = llm.loc[(llm["model"] == model) & (llm["size"] == "medium"), "gpu"].dropna().unique()
        for index, gpu in enumerate(devices):
            pk = peaks(gpu)
            if pk.get("bw_gbs"):
                suffix = f"_gpu{index}" if len(devices) > 1 else ""
                fig_roofline(ex_full, llm, out / f"fig_roofline_{tag}{suffix}.png", model, gpu, pk["bw_gbs"], pk["fp32_tflops"])
    print(f"Wrote tables and figures to {out}")


if __name__ == "__main__":
    main()
