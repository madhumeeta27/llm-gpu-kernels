import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from analysis.analyze import failure_table, feedback_table, final_versions
from frontend.scripts import bake_run


class AnalysisTest(unittest.TestCase):
    def test_uneven_chains_keep_separate_samples(self):
        row = dict(run="first", gpu="T4", model="test", size="medium", kernel="gemm",
                   backend="cuda", sample=0, style="plain", round=0, correct=False, speed_ratio=None)
        fb = dict(row, style="feedback", round=1, correct=True, speed_ratio=.6)
        rows = pd.DataFrame([row, dict(row, size="large"), fb,
                             dict(fb, round=2, speed_ratio=.8),
                             dict(fb, size="large", correct=False, speed_ratio=None),
                             dict(fb, run="second", speed_ratio=.2)])
        final = final_versions(rows)
        self.assertEqual(sorted(final.loc[final["style"] == "feedback", "round"]), [1, 1, 2])
        metrics = feedback_table(rows).iloc[-1]
        self.assertAlmostEqual(metrics["correct_pct_best_so_far"], 200 / 3)
        self.assertAlmostEqual(metrics["median_best_speed_ratio_of_correct"], .5)

    def test_setup_error_classification(self):
        row = dict(model="test", kernel="dot", backend="numba", sample=0, style="plain",
                   round=0, build_ok=True, run_ok=False, impl="x.py", speed_ratio=None,
                   run_log="ImportError: cuda.core requires cuda-bindings")
        cause = failure_table(pd.DataFrame([row])).iloc[0]["auto_cause"]
        self.assertTrue(cause.startswith("environment:"))

    def test_bake_preserves_every_sample_and_shared_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            src = run / "gen/gemm/cuda/plain"
            src.mkdir(parents=True)
            expert = run / "expert.csv"
            expert.write_text("gpu,kernel\n")
            rows = []
            for sample in range(2):
                path = src / f"s{sample}_r0.cu"
                path.write_text(f"sample {sample}")
                rows.append(dict(kernel="gemm", backend="cuda", style="plain", round=0, sample=sample,
                                 impl=path.as_posix(), build_log="", run_log=""))
            (src / "s0_r0.prompt.json").write_text('[{"role":"user","content":"shared"}]')
            (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            args = ["bake_run", "--expert", str(expert), "--run", str(run)]
            with patch.object(sys, "argv", args), patch.object(bake_run, "OUT", run / "out"):
                bake_run.main()
            files = json.loads((run / "out/gen.json").read_text())["files"]
            self.assertEqual(len(files), 2)
            for sample in range(2):
                entry = files[f"gemm|cuda|plain|0|{sample}"]
                self.assertEqual(entry["code"], f"sample {sample}")
                self.assertEqual(entry["prompt"], "shared")


if __name__ == "__main__":
    unittest.main()
