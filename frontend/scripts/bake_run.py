"""Copy one real experiment run into the dashboard so it shows by default.

    python frontend/scripts/bake_run.py --expert results/expert.csv --run runs/quick-qwen7b

Writes frontend/src/data/run/: expert.csv, results.jsonl, and gen.json (each
generated file, the model's full reply and the feedback message it was sent),
keyed "kernel|backend|style|round|sample". Kaggle paths are made relative to the repo.
"""
import argparse
import json
import pathlib
import re
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend" / "src" / "data" / "run"


def strip_paths(text):
    """Turn /kaggle/working/llm-gpu-kernels/x/y into x/y."""
    return re.sub(r"/\S*?/llm-gpu-kernels/", "", text or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", required=True)
    ap.add_argument("--run", required=True, help="runs/<name> folder with results.jsonl and gen/")
    args = ap.parse_args()
    run = pathlib.Path(args.run)
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.expert, OUT / "expert.csv")
    rows = []
    for line in (run / "results.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            for k in ("impl", "build_log", "run_log"):
                r[k] = strip_paths(r[k])
            rows.append(r)
    (OUT / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    gen = {}
    for r in rows:
        impl = run / "gen" / r["kernel"] / r["backend"] / r["style"] / pathlib.Path(r["impl"]).name
        stem = impl.with_suffix("")
        entry = {"path": r["impl"]}
        if impl.exists():
            entry["code"] = impl.read_text()
        if stem.with_suffix(".txt").exists():
            entry["reply"] = stem.with_suffix(".txt").read_text()
        pj = stem.with_suffix(".prompt.json")
        if not pj.exists() and r["round"] == 0:
            # experiment.py writes one shared prompt for all initial samples.
            pj = stem.parent / "s0_r0.prompt.json"
        if pj.exists():
            msgs = json.loads(pj.read_text())
            users = [m["content"] for m in msgs if m["role"] == "user"]
            entry["prompt"] = users[0] if users else ""
            if r["round"] > 0 and len(users) > 1:
                entry["feedback"] = users[-1]
        gen[f'{r["kernel"]}|{r["backend"]}|{r["style"]}|{r["round"]}|{r["sample"]}'] = entry
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    (OUT / "gen.json").write_text(json.dumps({"config": cfg, "files": gen}, indent=1))
    print(f"wrote {len(rows)} rows and {len(gen)} generated files to {OUT}")


if __name__ == "__main__":
    main()
