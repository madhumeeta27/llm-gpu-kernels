"""Local dashboard for the six hand-written CUDA kernels. Run python -m harness.live."""
import csv
import math
import mimetypes
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import core
from .spec import KERNELS, ROOT, load_kernel

WEB = ROOT / "build" / "live-web"
SIZES = ("test", "small", "medium")
DIMENSIONS = {k: {s: n for s, n in load_kernel(k).SIZES.items() if s in SIZES} for k in KERNELS}
QUERY = "index,uuid,name,driver_version,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"


def parse_gpu(line):
    index, uuid, name, driver, *readings = next(csv.reader([line], skipinitialspace=True))
    def value(raw):
        try:
            number = float(raw)
            return number if math.isfinite(number) else None
        except ValueError:
            return None  # Some laptop drivers report [N/A] for power or utilization.
    usage, used, total, temp, power = map(value, readings)
    return dict(index=int(index), uuid=uuid, name=name, driver=driver, usage=usage,
                used=used, total=total, temp=temp, power=power, ts=int(time.time() * 1000))


class Monitor:
    """Share one recent nvidia-smi reading across browser tabs."""
    def __init__(self):
        self.lock = threading.Lock()
        self.last = -1
        self.gpu = None
        self.error = None
        self.device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()

    def read(self):
        with self.lock:
            if time.monotonic() - self.last >= 0.9:
                try:
                    if not self.device or self.device == "-1":
                        raise ValueError("No visible GPU")
                    output = subprocess.run(
                        ["nvidia-smi", "-i", self.device, "--query-gpu=" + QUERY, "--format=csv,noheader,nounits"],
                        capture_output=True, check=True, text=True, timeout=4,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    self.gpu = parse_gpu(output.stdout.strip())
                    self.device = self.gpu["uuid"]
                    self.error = None
                except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
                    self.gpu = None
                    self.error = "Cannot read the NVIDIA GPU. Check nvidia-smi, the driver and CUDA_VISIBLE_DEVICES."
                self.last = time.monotonic()
            return self.gpu, self.error


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kernel: str
    size: Literal["test", "small", "medium"] = "small"
    mode: Literal["single", "repeat", "all"] = "single"

    @field_validator("kernel")
    @classmethod
    def known_kernel(cls, v):
        if v not in KERNELS:
            raise ValueError("Unknown CUDA kernel")
        return v


def benchmark(kernel, size, reps, built):
    row, = core.evaluate(kernel, "cuda", built["impl"], [size], built=built,
                         reps=reps, warmup=2, timeout=45)
    if not row["run_ok"]:
        raise RuntimeError(row["run_log"][-1000:] or "CUDA execution failed.")
    if not row["correct"]:
        raise RuntimeError("Output failed the serial C reference check. No timing recorded.")
    if not row["median_ms"] or not math.isfinite(row["median_ms"]) or row["median_ms"] < 0:
        raise RuntimeError("CUDA did not report a usable event time. Try a larger input.")
    fields = ("kernel", "size", "median_ms", "min_ms", "gbps", "gflops", "max_abs_err")
    return dict({key: row[key] for key in fields}, reps=reps, ts=int(time.time() * 1000))


class Bench:
    """Only one worker may touch the harness output files at a time."""
    def __init__(self):
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.job = {"id": 0, "running": False, "phase": "idle"}
        self.rows = deque(maxlen=50)

    def snapshot(self):
        with self.lock:
            return {"job": self.job.copy(), "rows": list(self.rows)}

    def start(self, spec, gpu):
        with self.lock:
            if self.job["running"]:
                raise HTTPException(409, "A benchmark is already running.")
            self.cancel.clear()
            self.job = dict(id=self.job["id"] + 1, running=True, phase="preparing",
                            completed=0, **spec.model_dump())
            # This process only runs one device. Its children inherit the precise
            # GPU UUID so CUDA and nvidia-smi agree even on multi-GPU machines.
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
            threading.Thread(target=self._worker, args=(spec,), daemon=True).start()
            return self.job.copy()

    def stop(self, job_id):
        with self.lock:
            if self.job["id"] != job_id or not self.job["running"]:
                raise HTTPException(409, "That run has finished.")
            self.cancel.set()
            self.job["stopping"] = True

    def _worker(self, spec):
        try:
            for kernel in KERNELS if spec.mode == "all" else [spec.kernel]:
                if self.cancel.is_set():
                    break
                with self.lock:
                    self.job.update(kernel=kernel, phase="building")
                src = ROOT / "kernels" / kernel / "expert" / "cuda.cu"
                built = core.build(kernel, "cuda", src, timeout=120)
                if not built["build_ok"]:
                    raise RuntimeError(built["build_log"][-1000:] or "CUDA compilation failed.")
                if self.cancel.is_set():
                    break
                with self.lock:
                    self.job.update(phase="preparing")
                core.prepare(kernel, spec.size)
                with self.lock:
                    self.job.update(phase="measuring")
                deadline = time.monotonic() + 10
                reps = 10
                while not self.cancel.is_set():
                    row = benchmark(kernel, spec.size, reps, built)
                    with self.lock:
                        self.job["completed"] += 1
                        self.rows.appendleft(dict(row, job=self.job["id"], sample=self.job["completed"]))
                    if spec.mode != "repeat" or time.monotonic() >= deadline:
                        break
                    # Keep each subsequent batch close to 400 ms of device work.
                    reps = min(20000, max(10, round(400 / row["median_ms"])))
            with self.lock:
                self.job.update(phase="stopped" if self.cancel.is_set() else "done", running=False)
        except Exception as exc:
            with self.lock:
                self.job.update(phase="failed", running=False, error=str(exc)[-1000:])


def create_app():
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    monitor, bench = Monitor(), Bench()
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            origin = request.headers.get("origin")
            if ((origin and origin != "http://" + request.headers.get("host", ""))
                    or request.headers.get("x-pagp") != "live"):
                return JSONResponse({"detail": "Use the local PAGP dashboard."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/api/live")
    def status():
        gpu, error = monitor.read()
        return dict(gpu=gpu, error=error, sizes=DIMENSIONS, **bench.snapshot())

    @app.post("/api/live/run", status_code=202)
    def start(spec: Run):
        gpu, error = monitor.read()
        if not gpu:
            raise HTTPException(503, error)
        return bench.start(spec, gpu)

    @app.post("/api/live/stop/{job_id}")
    def stop(job_id: int):
        bench.stop(job_id)
        return {"stopping": True}

    if (WEB / "index.html").exists():
        # Windows file associations can override Python's JavaScript MIME type.
        mimetypes.add_type("text/javascript", ".js")
        mimetypes.add_type("text/css", ".css")
        app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


if __name__ == "__main__":
    import uvicorn
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        raise SystemExit("Install Node.js and run npm ci in frontend first.")
    subprocess.run([npm, "run", "build", "--", "--outDir", "../build/live-web"],
                   cwd=ROOT / "frontend", check=True)
    # Keep live benchmarks independent of CLI builds, input files and archived runs.
    core.BUILD_DIR = ROOT / "build" / "live-cuda"
    core.DATA_DIR = ROOT / "build" / "live-data"
    print("Live GPU dashboard   http://127.0.0.1:8765/#live", flush=True)
    try:
        uvicorn.run(create_app(), host="127.0.0.1", port=8765, access_log=False)
    except KeyboardInterrupt:
        pass
