"""Ways to get completions from a model.

Every backend takes a list of conversations (lists of chat messages) and
returns, for each, a list of `n` reply strings.

  mock    returns the expert code (and a broken first try for sample 0), to
          test the pipeline without any model
  vllm    runs an open model on the local GPU with vLLM (Kaggle, Colab)
  openai  any OpenAI-compatible chat API: a hosted model, a vLLM server, or
          Ollama on a laptop (base_url http://localhost:11434/v1)
"""
import concurrent.futures as cf
import json
import os
import time
import urllib.request

from harness.spec import expert_impls
from .prompts import FENCE


class MockBackend:
    name = "mock"

    def __init__(self, cfg):
        self.calls = 0

    def generate(self, convs, n, meta):
        out = []
        for conv, m in zip(convs, meta):
            impl = expert_impls(m["kernel"], m["backend"])[m["backend"]]
            code = impl.read_text()
            replies = []
            for i in range(n):
                if m.get("round", 0) == 0 and m.get("sample", i) == 0 and i == 0:
                    bad = code + ("\nthis is not valid code;\n" if m["backend"] != "numba" else "\ndef broken(:\n")
                    replies.append(f"Here is my attempt.\n```{FENCE[m['backend']]}\n{bad}```")
                else:
                    replies.append(f"```{FENCE[m['backend']]}\n{code}```")
            out.append(replies)
        return out


class OpenAIBackend:
    name = "openai"

    def __init__(self, cfg):
        self.base = cfg.get("base_url", "https://api.openai.com/v1").rstrip("/")
        self.model = cfg["model"]
        self.key = os.environ.get(cfg.get("api_key_env", "OPENAI_API_KEY"), "")
        self.temperature = cfg.get("temperature", 0.7)
        self.top_p = cfg.get("top_p", 0.95)
        self.max_tokens = cfg.get("max_tokens", 4096)
        self.workers = cfg.get("concurrency", 4)
        self.extra = cfg.get("extra_body", {})

    def _one(self, conv):
        body = {"model": self.model, "messages": conv, "temperature": self.temperature,
                "top_p": self.top_p, "max_tokens": self.max_tokens, **self.extra}
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.key}"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    data = json.loads(r.read())
                return data["choices"][0]["message"]["content"] or ""
            except Exception as e:  # rate limits, timeouts
                wait = 2 ** attempt * 5
                print(f"  API error ({e}); retrying in {wait} s", flush=True)
                time.sleep(wait)
        return ""

    def generate(self, convs, n, meta):
        jobs = [(ci, conv) for ci, conv in enumerate(convs) for _ in range(n)]
        out = [[] for _ in convs]
        with cf.ThreadPoolExecutor(self.workers) as ex:
            for (ci, _), text in zip(jobs, ex.map(lambda j: self._one(j[1]), jobs)):
                out[ci].append(text)
        return out


class VLLMBackend:
    name = "vllm"

    def __init__(self, cfg):
        from vllm import LLM, SamplingParams  # imported here so other backends need no vLLM
        self.SamplingParams = SamplingParams
        kw = dict(model=cfg["model"], dtype=cfg.get("dtype", "half"),
                  tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
                  gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.85),
                  max_model_len=cfg.get("max_model_len", 8192), seed=cfg.get("seed", 0))
        if cfg.get("quantization"):
            kw["quantization"] = cfg["quantization"]
        self.llm = LLM(**kw)
        self.cfg = cfg

    def generate(self, convs, n, meta):
        sp = self.SamplingParams(n=n, temperature=self.cfg.get("temperature", 0.7),
                                 top_p=self.cfg.get("top_p", 0.95),
                                 max_tokens=self.cfg.get("max_tokens", 3072),
                                 seed=self.cfg.get("seed", 0))
        res = self.llm.chat(convs, sp, use_tqdm=True)
        return [[o.text for o in r.outputs] for r in res]


def make_backend(cfg):
    kind = cfg["backend"]
    if kind == "mock":
        return MockBackend(cfg)
    if kind == "openai":
        return OpenAIBackend(cfg)
    if kind == "vllm":
        return VLLMBackend(cfg)
    raise ValueError(f"unknown backend {kind}")
