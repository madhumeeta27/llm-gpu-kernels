"""Contract tests for the optional local dashboard. These do not need an NVIDIA device."""
import os
import unittest
from unittest.mock import patch

try:
    import httpx
    from fastapi.testclient import TestClient
    from harness import live
except ModuleNotFoundError as exc:
    if exc.name not in {"fastapi", "httpx", "numpy", "pydantic"}:
        raise
    raise unittest.SkipTest("Install requirements-live.txt and httpx to run the live API tests")


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.gpu = live.parse_gpu("0, GPU-test, Test GPU, 555.0, 0, 120, 6000, 45, [N/A]")
        self.api = TestClient(live.create_app(), base_url="http://127.0.0.1:8765",
                              headers={"x-pagp": "live"})
        self.addCleanup(self.api.close)

    def test_missing_readings_and_zero_load(self):
        self.assertIsNone(self.gpu["power"])
        self.assertEqual(0, self.gpu["usage"])
        self.assertEqual(120, self.gpu["used"])
        with patch.object(live.Monitor, "read", return_value=(None, "no device")):
            self.assertEqual("no device", self.api.get("/api/live").json()["error"])
            self.assertEqual(503, self.api.post("/api/live/run", json={"kernel": "dot"}).status_code)

    def test_only_local_requests_with_preset_workloads(self):
        post = lambda **kw: self.api.post("/api/live/run", json={"kernel": "dot", **kw})
        with patch.object(live.Monitor, "read") as read:
            for overrides in ({"kernel": "../dot"}, {"size": "large"}, {"mode": "forever"},
                              {"source": "code"}, {"path": "file.cu"}, {"reps": 1000}):
                self.assertEqual(422, post(**overrides).status_code)
            for header in ({"origin": "https://unrelated.invalid"}, {"x-pagp": ""}):
                self.assertEqual(403, self.api.post("/api/live/run", headers=header, json={"kernel": "gemm"}).status_code)
            self.assertEqual(400, self.api.get("/api/live", headers={"host": "other.invalid"}).status_code)
            read.assert_not_called()

    def test_one_active_job_and_matching_stop(self):
        with patch.dict(os.environ), patch.object(live.Monitor, "read", return_value=(self.gpu, None)), \
                patch.object(live.Bench, "_worker"):
            run = lambda: self.api.post("/api/live/run", json={"kernel": "dot"})
            self.assertEqual(202, run().status_code)
            self.assertEqual(409, run().status_code)
            self.assertEqual(409, self.api.post("/api/live/stop/2").status_code)
            self.assertEqual(200, self.api.post("/api/live/stop/1").status_code)
            self.assertTrue(self.api.get("/api/live").json()["job"]["stopping"])

    def test_invalid_outputs_never_publish_timing(self):
        bench = live.Bench()
        with patch.object(live.core, "build", return_value={"impl": "cuda.cu", "build_ok": True}), \
                patch.object(live.core, "prepare"), \
                patch.object(live.core, "evaluate", return_value=[dict(run_ok=True, correct=False, median_ms=.2)]):
            bench._worker(live.Run(kernel="gemm"))
        self.assertEqual("failed", bench.job["phase"])
        self.assertFalse(bench.rows)
        self.assertIn("reference check", bench.job["error"])

    def test_all_six_only_use_checked_in_cuda(self):
        bench = live.Bench()
        bench.job.update(completed=0)
        def evaluate(kernel, backend, path, sizes, **kwargs):
            self.assertEqual(live.ROOT / "kernels" / kernel / "expert" / "cuda.cu", path)
            self.assertEqual(("cuda", ["small"], 2, 10), (backend, sizes, kwargs["warmup"], kwargs["reps"]))
            return [dict(run_ok=True, correct=True, kernel=kernel, size="small", median_ms=.02,
                         min_ms=.01, gbps=10, gflops=30, max_abs_err=0)]
        with patch.object(live.core, "build", side_effect=lambda k, b, path, **kw: dict(impl=path, build_ok=True)), \
                patch.object(live.core, "prepare"), patch.object(live.core, "evaluate", side_effect=evaluate):
            bench._worker(live.Run(kernel="dot", mode="all"))
        self.assertEqual("done", bench.job["phase"], bench.job)
        self.assertEqual(live.KERNELS, [r["kernel"] for r in reversed(bench.rows)])
        self.assertTrue(all("impl" not in r for r in bench.rows))
