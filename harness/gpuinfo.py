"""Detect the GPU and look up its peak bandwidth and FP32 throughput."""
import json
import shutil
import subprocess

from .spec import ROOT


def gpu_name():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
        return out.strip().splitlines()[0] if out.strip() else None
    except Exception:
        return None


def peaks(name=None):
    """Return {'name', 'bw_gbs', 'fp32_tflops'} from config/gpus.json, or None values."""
    name = name or gpu_name()
    table = json.loads((ROOT / "config" / "gpus.json").read_text())["gpus"]
    if name:
        for entry in table:
            if all(tok.lower() in name.lower() for tok in entry["match"]):
                return {"name": name, "bw_gbs": entry["bw_gbs"], "fp32_tflops": entry["fp32_tflops"]}
    return {"name": name, "bw_gbs": None, "fp32_tflops": None}
