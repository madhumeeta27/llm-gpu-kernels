"""Re-time generated versions whose run failed for a setup reason, not because of the code.

On Kaggle, `pip install vllm` can replace the CUDA Python packages that Numba
needs, so every Numba version fails with an ImportError before its code runs.
This re-runs only those versions with the files already in runs/<name>/gen/
(no model needed) and rewrites results.jsonl in place, keeping a .bak copy.

    python -m llm.reeval --run runs/quick-qwen7b

Feedback versions that were written after the model saw the ImportError are
re-timed too, but they answer a different question (the model was shown a
setup error, not its own bug), so report them separately.
"""
import argparse
import json
import pathlib
import re
import shutil

from harness import core
from harness.spec import ROOT

SETUP_ERROR = re.compile(r"cuda-bindings|cuda\.core|No module named 'numba")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="runs/<name> folder")
    args = ap.parse_args()
    run = pathlib.Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    path = run / "results.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    shutil.copy(path, path.with_suffix(".jsonl.bak"))
    redone = 0
    for i, r in enumerate(rows):
        if not (r["build_ok"] and not r["run_ok"] and SETUP_ERROR.search(r.get("run_log") or "")):
            continue
        impl = run / "gen" / r["kernel"] / r["backend"] / r["style"] / pathlib.Path(r["impl"]).name
        if not impl.exists():
            impl = ROOT / r["impl"]
        b = core.build(r["kernel"], r["backend"], impl)
        new = core.evaluate(r["kernel"], r["backend"], impl, [r["size"]], cfg.get("reps", 10),
                            cfg.get("warmup", 2), cfg.get("run_timeout", 120), built=b)[0]
        keep = {k: r[k] for k in ("run", "model", "style", "sample", "round", "gpu", "reply_chars", "code_lines", "profile")}
        rows[i] = {**new, **keep, "reeval": True}
        redone += 1
        tag = "OK" if new["correct"] else ("WRONG" if new["run_ok"] else ("RUNERR" if new["build_ok"] else "BUILDERR"))
        print(f"  {tag:8s} {r['kernel']:9s} {r['backend']:5s} {r['style']:8s} r{r['round']}", flush=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"re-timed {redone} versions; old file kept as {path.with_suffix('.jsonl.bak')}")


if __name__ == "__main__":
    main()
