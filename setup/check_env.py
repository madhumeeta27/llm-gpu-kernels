"""Week-1 check: which compilers, GPU and profiler work on this machine?

  python setup/check_env.py

Runs the tiny 'test' size of the triad kernel through every backend and tries
one Nsight Compute profile. Read the last lines: they say what works.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from harness import core, gpuinfo  # noqa: E402
from harness.spec import expert_impls  # noqa: E402

print("GPU:", gpuinfo.peaks())
print("Toolchains:", json.dumps(core.toolchain_status(), indent=1))
works = {}
for be in ["cuda", "acc", "numba"]:
    path = expert_impls("triad", be)[be]
    row = core.evaluate("triad", be, path, ["test"], reps=3, warmup=1)[0]
    works[be] = row["correct"]
    if not row["correct"]:
        print(f"--- {be} failed ---\n{row['build_log'][-800:]}\n{row['run_log'][-800:]}")
prof = None
if works.get("cuda"):
    from harness.profile import profile
    prof = profile(core.build("triad", "cuda", expert_impls("triad", "cuda")["cuda"]), "triad", "test")
print("\nSummary")
for be, ok in works.items():
    print(f"  {be:6s}: {'works' if ok else 'NOT working'}")
print(f"  ncu   : {'works' if prof else 'not available (feedback will use timing and roofline only)'}")
