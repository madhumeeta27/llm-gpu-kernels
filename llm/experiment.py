"""Run the LLM experiment.

  python -m llm.experiment --config config/experiment.json

Round 0: for each kernel, backend and style (plain, hint), ask the model for
`samples` versions and evaluate each one. Feedback rounds 1..R: continue each
plain conversation with what happened to the code (compile error, wrong
answer, or speed and profiler numbers) and evaluate the new version.

Everything is saved under runs/<name>/: the raw replies, the extracted code
and results.jsonl with one row per evaluated version. Re-running the same
command resumes: saved replies are reused instead of generated again.
"""
import argparse
import json
import os
import pathlib
import sys
import time

from harness import core, gpuinfo
from harness.spec import EXT, ROOT, load_kernel
from .prompts import extract_code, feedback_message, initial_messages


def _eval(cfg, kernel, backend, path, want_profile):
    b = core.build(kernel, backend, path)
    rows = core.evaluate(kernel, backend, path, cfg["eval_sizes"], cfg.get("reps", 10),
                         cfg.get("warmup", 2), cfg.get("run_timeout", 120), built=b)
    prof = None
    if want_profile and cfg.get("profile", True) and rows[-1]["correct"]:
        from harness.profile import profile
        prof = profile(b, kernel, cfg["eval_sizes"][-1])
    return rows, prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/experiment.json")
    ap.add_argument("--name", help="override run name")
    args = ap.parse_args()
    cfg = json.loads(pathlib.Path(args.config).read_text())
    if args.name:
        cfg["name"] = args.name
    run_dir = ROOT / "runs" / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # Keep the model and the timed kernels on different GPUs when there are two.
    if cfg["model"].get("backend") == "vllm" and cfg.get("llm_gpu") is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["llm_gpu"])
    from .backends import make_backend
    model = make_backend(cfg["model"])
    if cfg.get("eval_gpu") is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["eval_gpu"])   # inherited by the harness subprocesses

    peaks = gpuinfo.peaks()
    print("GPU:", peaks, "| toolchains:", core.toolchain_status(), flush=True)
    results_path = run_dir / "results.jsonl"
    done = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["kernel"], r["backend"], r["style"], r["sample"], r["round"], r["size"]))
    out = open(results_path, "a")

    kernels, backends, n = cfg["kernels"], cfg["backends"], cfg["samples"]
    model_name = cfg["model"].get("model", cfg["model"]["backend"])

    def record(kernel, backend, style, sample, rnd, path, reply, rows, prof):
        for row in rows:
            key = (kernel, backend, style, sample, rnd, row["size"])
            if key in done:
                continue
            row.update(run=cfg["name"], model=model_name, style=style, sample=sample, round=rnd,
                       gpu=peaks["name"], reply_chars=len(reply), code_lines=path.read_text().count("\n"),
                       profile=prof if row["size"] == cfg["eval_sizes"][-1] else None)
            out.write(json.dumps(row) + "\n")
            out.flush()
            done.add(key)
            tag = "OK" if row["correct"] else ("WRONG" if row["run_ok"] else ("RUNERR" if row["build_ok"] else "BUILDERR"))
            ms = f"{row['median_ms']:.3f} ms" if row["median_ms"] else ""
            print(f"  {tag:8s} {kernel:9s} {backend:5s} {style:8s} s{sample} r{rnd} {row['size']:6s} {ms}", flush=True)

    def gen_or_load(convs, metas, files, nsamp):
        """Generate replies for conversations whose reply files are missing."""
        for conv, f in zip(convs, files):      # keep every prompt for the paper's appendix
            pp = f(0).with_suffix(".prompt.json")  # round 0: one prompt shared by all samples
            pp.parent.mkdir(parents=True, exist_ok=True)
            pp.write_text(json.dumps(conv, indent=1))
        need = [i for i, f in enumerate(files) if not all((f(j)).exists() for j in range(nsamp))]
        if need:
            t0 = time.time()
            replies = model.generate([convs[i] for i in need], nsamp, [metas[i] for i in need])
            print(f"  generated {len(need) * nsamp} replies in {time.time() - t0:.0f} s", flush=True)
            for i, reps in zip(need, replies):
                for j, text in enumerate(reps):
                    files[i](j).parent.mkdir(parents=True, exist_ok=True)
                    files[i](j).write_text(text)
        return [[files[i](j).read_text() for j in range(nsamp)] for i in range(len(convs))]

    gen_dir = run_dir / "gen"
    conversations = {}   # (kernel, backend, sample) -> (messages, last row, last profile)

    # ---------------- round 0
    for style in cfg["styles"]:
        if style == "feedback":
            continue
        print(f"Round 0, style {style}", flush=True)
        convs, metas, files = [], [], []
        for k in kernels:
            spec = load_kernel(k).SPEC
            for be in backends:
                convs.append(initial_messages(spec, be, style))
                metas.append({"kernel": k, "backend": be, "round": 0})
                files.append(lambda j, k=k, be=be: gen_dir / k / be / style / f"s{j}_r0.txt")
        replies = gen_or_load(convs, metas, files, n)
        for (conv, meta, reps) in zip(convs, metas, replies):
            k, be = meta["kernel"], meta["backend"]
            for j, reply in enumerate(reps):
                code_path = gen_dir / k / be / style / f"s{j}_r0{EXT[be]}"
                code_path.write_text(extract_code(reply, be))
                want_prof = style == "plain" and "feedback" in cfg["styles"]
                rows, prof = _eval(cfg, k, be, code_path, want_prof)
                record(k, be, style, j, 0, code_path, reply, rows, prof)
                if style == "plain":
                    conversations[(k, be, j)] = (conv + [{"role": "assistant", "content": reply}], rows[-1], prof)

    # ---------------- feedback rounds (continue the plain conversations)
    if "feedback" in cfg["styles"]:
        for rnd in range(1, cfg.get("feedback_rounds", 3) + 1):
            print(f"Feedback round {rnd}", flush=True)
            keys = sorted(conversations)
            convs, metas, files = [], [], []
            for key in keys:
                k, be, j = key
                msgs, last, prof = conversations[key]
                spec = load_kernel(k).SPEC
                meta_sz = core.prepare(k, cfg["eval_sizes"][-1])
                fb = feedback_message(spec, be, last, peaks, meta_sz["scalars"], prof)
                convs.append(msgs + [{"role": "user", "content": fb}])
                metas.append({"kernel": k, "backend": be, "round": rnd, "sample": j})
                files.append(lambda _i, k=k, be=be, j=j: gen_dir / k / be / "feedback" / f"s{j}_r{rnd}.txt")
            replies = gen_or_load(convs, metas, files, 1)
            for key, conv, reps in zip(keys, convs, replies):
                k, be, j = key
                reply = reps[0]
                code_path = gen_dir / k / be / "feedback" / f"s{j}_r{rnd}{EXT[be]}"
                code_path.write_text(extract_code(reply, be))
                rows, prof = _eval(cfg, k, be, code_path, True)
                record(k, be, "feedback", j, rnd, code_path, reply, rows, prof)
                conversations[key] = (conv + [{"role": "assistant", "content": reply}], rows[-1], prof)
    out.close()
    print(f"Done. Results in {results_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
