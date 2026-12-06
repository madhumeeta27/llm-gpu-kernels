"""Prompts for the three styles: plain, hint and feedback.

The feedback style starts from the plain samples (round 0) and adds rounds in
which the model sees what happened to its code: compile errors, wrong
answers, or, when correct, its speed against the roofline and profiler
metrics. The expert's time is never shown to the model.
"""
import re

from harness.spec import c_signature, eval_expr, py_signature, ref_source

SYSTEM = "You are an expert GPU programmer. You write correct, fast code and return it in one code block."

BACKEND_NAME = {"cuda": "CUDA C++", "acc": "C with OpenACC directives", "numba": "Python with Numba CUDA"}
FENCE = {"cuda": "cuda", "acc": "c", "numba": "python"}


def _rules(spec, backend):
    if backend == "cuda":
        return f"""- Write CUDA C++ for an NVIDIA GPU. Provide a host function with exactly this signature:
  `{c_signature(spec)}`
- Every pointer argument is a device pointer. The inputs are already on the GPU and the output buffers are already allocated. Do not copy data between host and device, and do not free the arguments.
- The host function launches one or more kernels. The caller synchronizes and times it.
- It is called many times and must give the same result every time. Temporary device buffers may be allocated once and reused (for example through a static pointer).
- Use only the CUDA runtime and standard headers. No cuBLAS, cuSPARSE, Thrust or CUB.
- Do not write a main() function."""
    if backend == "acc":
        return f"""- Write C11 with OpenACC directives for the NVIDIA HPC SDK compiler (nvc -acc). Provide exactly this function:
  `{c_signature(spec)}`
- All arrays are already present in GPU memory: the caller wraps the call in a `#pragma acc data` region. Use `present(...)` or `default(present)`; do not copy data in or out.
- All the work must run on the GPU.
- It is called many times and must give the same result every time.
- Do not write a main() function."""
    if backend == "numba":
        return f"""- Write Python using Numba's CUDA target (`from numba import cuda`). Define a function with exactly this signature:
  `{py_signature(spec)}`
- Array arguments are 1-D Numba CUDA device arrays already on the GPU. Scalar arguments are numpy.float32 or numpy.int32. Do not copy arrays to or from the host.
- run() launches one or more @cuda.jit kernels. It is called many times and must give the same result every time.
- Use only numba, numpy and math."""
    raise ValueError(backend)


def _hint(backend):
    common = ("Performance matters as much as correctness: your code will be timed against an expert "
              "implementation. Think about coalesced memory access (consecutive threads touch consecutive "
              "addresses), reusing data through shared memory or registers, efficient reductions (warp "
              "shuffles or tree reductions instead of many atomics), enough parallelism to fill the GPU, "
              "avoiding warp divergence, and the block size.")
    if backend == "acc":
        common += (" In OpenACC, choose gang, worker and vector levels deliberately, and use collapse, tile "
                   "and reduction clauses where they help.")
    return common


def initial_messages(spec, backend, style):
    ref = ref_source(spec["name"])
    parts = [f"Port the following serial C function to {BACKEND_NAME[backend]} so it runs on an NVIDIA GPU.",
             f"Task: {spec['description']}",
             f"Serial C reference:\n```c\n{ref.strip()}\n```",
             "Requirements:\n" + _rules(spec, backend)]
    if style == "hint":
        parts.append(_hint(backend))
    parts.append(f"Return the complete file in a single ```{FENCE[backend]} code block.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


def _intensity(spec, scalars):
    b = eval_expr(spec["bytes"], scalars)
    f = eval_expr(spec["flops"], scalars)
    return f / b if b else 0.0


def feedback_message(spec, backend, row, peaks, scalars, profile=None):
    """Describe the outcome of the last attempt, for the next round."""
    if not row["build_ok"]:
        log = row["build_log"][-2500:]
        body = f"Your code failed to compile. Compiler output:\n```\n{log}\n```\nFix the error."
    elif not row["run_ok"]:
        log = row["run_log"][-2500:]
        body = f"Your code compiled but failed at run time. Output:\n```\n{log}\n```\nFix the error."
    elif not row["correct"]:
        if row.get("max_abs_err") is None:
            detail = "The output had the wrong size or contained NaN or infinity."
        else:
            detail = (f"The largest absolute error was {row['max_abs_err']:.3g} and the largest relative "
                      f"error {row['max_rel_err']:.3g} (allowed: rtol={spec['rtol']}, atol={spec['atol']}).")
        body = f"Your code ran but gave wrong results. {detail} Find and fix the bug."
    else:
        size_txt = ", ".join(f"{k}={v}" for k, v in scalars.items())
        lines = [f"Your code is correct. Median time: {row['median_ms']:.4f} ms for {size_txt}."]
        ai = _intensity(spec, scalars)
        bw, tf = peaks.get("bw_gbs"), peaks.get("fp32_tflops")
        perf = f"It achieved {row['gbps']:.1f} GB/s and {row['gflops']:.1f} GFLOP/s"
        if bw and tf:
            ridge = tf * 1e3 / bw
            bound = "memory-bound" if ai < ridge else "compute-bound"
            perf += (f", which is {100 * row['gbps'] / bw:.0f}% of the GPU's peak memory bandwidth ({bw} GB/s) "
                     f"and {100 * row['gflops'] / (tf * 1e3):.0f}% of its peak FP32 throughput ({tf} TFLOP/s). "
                     f"The arithmetic intensity is {ai:.2f} flop/byte against a ridge point of {ridge:.1f}, so "
                     f"this kernel is {bound}")
        lines.append(perf + ".")
        if profile:
            m = []
            names = [("dram_pct_peak", "DRAM throughput {:.0f}% of peak"),
                     ("sm_pct_peak", "SM throughput {:.0f}% of peak"),
                     ("achieved_occupancy_pct", "achieved occupancy {:.0f}%"),
                     ("load_coalescing_pct", "global load efficiency {:.0f}% (100% means fully coalesced)"),
                     ("active_threads_per_warp", "{:.1f} of 32 threads active per instruction"),
                     ("registers_per_thread", "{:.0f} registers per thread"),
                     ("block_size", "block size {:.0f}"),
                     ("grid_size", "grid size {:.0f}"),
                     ("launches", "{:.0f} kernel launches per call")]
            for key, fmt in names:
                if profile.get(key) is not None:
                    m.append(fmt.format(profile[key]))
            lines.append("Nsight Compute profile: " + "; ".join(m) + ".")
        lines.append("Make it faster while keeping it correct.")
        body = " ".join(lines)
    return body + f" Return the complete file again in a single ```{FENCE[backend]} code block."


_LANGS = {"cuda": {"cuda", "cu", "cpp", "c++", "c"}, "acc": {"c", "cpp", "c++"}, "numba": {"python", "py"}}


def extract_code(text, backend):
    """Pull the code out of a model reply: the longest fenced block in the
    right language, else the longest fenced block, else the whole reply."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)   # reasoning models
    blocks = re.findall(r"```([A-Za-z0-9+]*)[^\n]*\n(.*?)```", text, flags=re.S)
    if not blocks:
        return text.strip() + "\n"
    good = [b for lang, b in blocks if lang.lower() in _LANGS[backend]]
    pool = good or [b for _, b in blocks]
    return max(pool, key=len).strip() + "\n"
