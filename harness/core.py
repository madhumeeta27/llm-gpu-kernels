"""Build, run, check and time one implementation of one kernel.

Every result is a flat dict, so the expert baselines and the LLM experiment
write the same columns and the analysis treats them the same way.
"""
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np

from . import codegen
from .spec import NP_TYPE, ROOT, arrays, eval_expr, load_kernel, scalars

DATA_DIR = pathlib.Path(os.environ.get("LGK_DATA", ROOT / "data"))
BUILD_DIR = pathlib.Path(os.environ.get("LGK_BUILD", ROOT / "build"))
SEED = 20261206


# ---------------------------------------------------------------- toolchains

def _acc_compiler():
    """Return (compiler, flags) for OpenACC, or None if unavailable."""
    if os.environ.get("ACC_CC"):
        return os.environ["ACC_CC"], os.environ.get("ACC_FLAGS", "").split()
    if shutil.which("nvc"):
        return "nvc", ["-acc", "-gpu=ccnative", "-O3", "-Minfo=accel"]
    if os.environ.get("ACC_FALLBACK_GCC") == "1":
        # Host-only OpenACC with GCC. Only for checking the pipeline without a GPU.
        return "gcc", ["-fopenacc", "-O2"]
    return None


def toolchain_status():
    return {
        "nvcc": shutil.which("nvcc"),
        "openacc": _acc_compiler(),
        "gcc": shutil.which(os.environ.get("CC", "gcc")),
        "ncu": shutil.which("ncu"),
    }


def _nvcc_host_flags():
    if os.name != "nt" or shutil.which("cl.exe") or os.environ.get("NVCC_CCBIN"):
        return []
    root = os.environ.get("ProgramFiles(x86)")
    if not root:
        return []
    finder = pathlib.Path(root) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not finder.is_file():
        return []
    result = subprocess.run(
        [str(finder), "-products", "*", "-latest", "-requires",
         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-utf8", "-find",
         r"VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe"],
        capture_output=True, encoding="utf-8")
    paths = result.stdout.splitlines()
    return ["-ccbin", str(pathlib.Path(paths[0]).parent)] if paths else []


def _link_flags(src):
    m = re.search(r"LINK:\s*([^*\n]+)", src)
    return m.group(1).split() if m else []


# ---------------------------------------------------------------- inputs

def prepare(kernel, size):
    """Write inputs and the serial reference output for (kernel, size). Cached."""
    d = DATA_DIR / kernel / size
    meta_path = d / "meta.json"
    if meta_path.exists() and (d / "ref.bin").exists():
        return json.loads(meta_path.read_text())
    d.mkdir(parents=True, exist_ok=True)
    mod = load_kernel(kernel)
    spec = mod.SPEC
    rng = np.random.default_rng(SEED)
    vals = mod.generate(size, rng)
    sc = {s["name"]: vals[s["name"]] for s in scalars(spec)}
    with open(d / "in.bin", "wb") as f:
        for a in arrays(spec):
            if a["dir"] == "in":
                arr = np.ascontiguousarray(vals[a["name"]], dtype=NP_TYPE[a["dtype"]])
                assert arr.size == eval_expr(a["len"], sc), f"{kernel}.{a['name']} has wrong length"
                arr.tofile(f)
    meta = {"kernel": kernel, "size": size,
            "scalars": {k: (float(v) if np.issubdtype(type(v), np.floating) else int(v)) for k, v in sc.items()}}
    meta_path.write_text(json.dumps(meta))
    # Serial reference output.
    ref = build(kernel, "serial", ROOT / "kernels" / kernel / "ref.c")
    if not ref["build_ok"]:
        raise RuntimeError(f"reference failed to build:\n{ref['build_log']}")
    r = _run_exe(ref, kernel, size, meta, d / "ref.bin", reps=1, warmup=0, timeout=3600)
    if not r["run_ok"]:
        raise RuntimeError(f"reference failed to run:\n{r['run_log']}")
    return meta


# ---------------------------------------------------------------- build

def build(kernel, backend, impl_path, timeout=600):
    """Compile an implementation. Returns a dict with build_ok, build_log and the command to run."""
    impl_path = pathlib.Path(impl_path).resolve()
    src = impl_path.read_text()
    spec = load_kernel(kernel).SPEC
    key = hashlib.sha1(f"{kernel}|{backend}|{src}".encode()).hexdigest()[:16]
    bdir = BUILD_DIR / kernel / backend / key
    bdir.mkdir(parents=True, exist_ok=True)
    info = {"kernel": kernel, "backend": backend, "impl": str(impl_path), "build_dir": str(bdir)}

    if backend == "numba":
        # Syntax check now; Numba compiles the kernel on first call.
        try:
            compile(src, str(impl_path), "exec")
            ok, log = True, ""
        except SyntaxError as e:
            ok, log = False, f"SyntaxError: {e}"
        info.update(build_ok=ok, build_log=log,
                    cmd=[sys.executable, "-m", "harness.numba_driver", kernel, str(impl_path)])
        return info

    exe = bdir / ("prog.exe" if os.name == "nt" else "prog")
    if backend in ("serial", "acc"):
        drv = bdir / "driver.c"
        drv.write_text(codegen.c_driver(spec, impl_path))
        if backend == "serial":
            cmd = [os.environ.get("CC", "gcc"), "-O2", "-o", str(exe), str(drv), "-lm"]
        else:
            tc = _acc_compiler()
            if tc is None:
                info.update(build_ok=False, build_log="no OpenACC compiler (install the NVIDIA HPC SDK, see setup/)", cmd=None)
                return info
            cmd = [tc[0], *tc[1], "-o", str(exe), str(drv), "-lm"]
    elif backend == "cuda":
        drv = bdir / "driver.cu"
        drv.write_text(codegen.cuda_driver(spec, impl_path))
        arch = os.environ.get("NVCC_ARCH", "native")
        cmd = [os.environ.get("NVCC", "nvcc"), "-O3", f"-arch={arch}", "-o", str(exe), str(drv),
               *_nvcc_host_flags(), *_link_flags(src)]
    else:
        raise ValueError(backend)

    if exe.exists():
        info.update(build_ok=True, build_log="(cached)", cmd=[str(exe)])
        return info
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=bdir)
        ok = p.returncode == 0 and exe.exists()
        log = (p.stdout + p.stderr).strip()
    except FileNotFoundError as e:
        ok, log = False, f"compiler not found: {e}"
    except subprocess.TimeoutExpired:
        ok, log = False, "compile timed out"
    (bdir / "build.log").write_text(log)
    info.update(build_ok=ok, build_log=log, cmd=[str(exe)] if ok else None)
    return info


# ---------------------------------------------------------------- run + check

def _run_exe(b, kernel, size, meta, out_path, reps, warmup, timeout, wrap=None):
    spec = load_kernel(kernel).SPEC
    sargs = [str(meta["scalars"][s["name"]]) for s in scalars(spec)]
    cmd = list(b["cmd"]) + [str(DATA_DIR / kernel / size / "in.bin"), str(out_path),
                            str(reps), str(warmup)] + sargs
    if wrap:
        cmd = wrap + cmd
    res = {"run_ok": False, "run_log": "", "median_ms": None, "min_ms": None}
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired:
        res["run_log"] = f"timed out after {timeout} s"
        return res
    out = p.stdout + p.stderr
    res["run_log"] = out[-4000:]
    res["stdout"] = p.stdout
    m = re.search(r"^RESULT (\{.*\})$", p.stdout, re.M)
    if p.returncode == 0 and m:
        r = json.loads(m.group(1))
        res.update(run_ok=True, median_ms=r["median_ms"], min_ms=r["min_ms"])
    return res


def check(kernel, size, out_path):
    """Compare an output file with the serial reference. Returns (correct, max_abs, max_rel)."""
    spec = load_kernel(kernel).SPEC
    meta = json.loads((DATA_DIR / kernel / size / "meta.json").read_text())
    sc = meta["scalars"]
    try:
        got_f = open(out_path, "rb")
    except FileNotFoundError:
        return False, None, None
    ref_f = open(DATA_DIR / kernel / size / "ref.bin", "rb")
    ok, max_abs, max_rel = True, 0.0, 0.0
    with got_f, ref_f:
        for a in arrays(spec):
            if a["dir"] == "in":
                continue
            n = eval_expr(a["len"], sc)
            got = np.fromfile(got_f, dtype=NP_TYPE[a["dtype"]], count=n).astype(np.float64)
            ref = np.fromfile(ref_f, dtype=NP_TYPE[a["dtype"]], count=n).astype(np.float64)
            if got.size != n or not np.all(np.isfinite(got)):
                return False, None, None
            diff = np.abs(got - ref)
            max_abs = max(max_abs, float(diff.max(initial=0)))
            max_rel = max(max_rel, float((diff / np.maximum(np.abs(ref), 1e-30)).max(initial=0)))
            if not np.allclose(got, ref, rtol=spec["rtol"], atol=spec["atol"]):
                ok = False
    return ok, max_abs, max_rel


def evaluate(kernel, backend, impl_path, sizes=("medium",), reps=10, warmup=2, timeout=300,
             built=None):
    """Build once, then run and check at each size. Returns one row per size."""
    spec = load_kernel(kernel).SPEC
    b = built or build(kernel, backend, impl_path)
    rows = []
    for size in sizes:
        meta = prepare(kernel, size)
        row = {"kernel": kernel, "backend": backend, "impl": str(impl_path), "size": size,
               "build_ok": b["build_ok"], "build_log": b["build_log"][-4000:],
               "run_ok": False, "run_log": "", "correct": False, "max_abs_err": None,
               "max_rel_err": None, "median_ms": None, "min_ms": None, "gbps": None, "gflops": None}
        if b["build_ok"]:
            out_path = pathlib.Path(b["build_dir"]) / f"out_{size}.bin"
            if out_path.exists():
                out_path.unlink()
            r = _run_exe(b, kernel, size, meta, out_path, reps, warmup, timeout)
            row.update(run_ok=r["run_ok"], run_log=r["run_log"], median_ms=r["median_ms"],
                       min_ms=r["min_ms"])
            if r["run_ok"]:
                ok, ma, mr = check(kernel, size, out_path)
                row.update(correct=ok, max_abs_err=ma, max_rel_err=mr)
                t = r["median_ms"] / 1e3
                if t > 0:
                    row["gbps"] = eval_expr(spec["bytes"], meta["scalars"]) / t / 1e9
                    row["gflops"] = eval_expr(spec["flops"], meta["scalars"]) / t / 1e9
        rows.append(row)
    return rows
