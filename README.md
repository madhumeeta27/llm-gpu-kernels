# How fast is AI-written GPU code?

A course project (and a paper draft) on one question: when a code LLM ports a serial C kernel to **CUDA**, **OpenACC** or **Numba**, how often is the result correct, how fast is it next to an expert's version, and does feeding the model its own **profiler numbers** close the gap?

Earlier benchmarks such as ParEval-Repo check whether LLM translations build and pass tests. This project also measures **speed** on low-cost GPUs (Kaggle T4 or P100, a laptop GPU) and explains the slowdowns with Nsight Compute metrics.

## What is in here

```
kernels/<name>/kernel.py      task description, argument list, problem sizes, input generator
kernels/<name>/ref.c          serial C reference (also the source the LLM is asked to port)
kernels/<name>/expert/        hand-written expert versions: cuda.cu, acc.c, numba.py
                              (+ cuda_cublas.cu for gemm, the vendor-library baseline)
harness/                      builds, runs, checks and times any version the same way
llm/                          prompts, model backends, the experiment loop
analysis/analyze.py           tables (CSV + Markdown) and figures for the paper
config/                       experiment settings and GPU peak numbers
setup/                        OpenACC compiler install script, environment check
notebooks/kaggle_run.ipynb    runs everything on Kaggle, top to bottom
frontend/                     web dashboard (npm run dev) with the real T4 and AI-run results
paper/                        2-page IEEE draft for the HiPC Student Research Symposium
```

### The six kernels

| Kernel | What it does | What it stresses (syllabus unit) |
|---|---|---|
| triad | a = b + s*c | memory bandwidth (III) |
| dot | sum of x*y | reductions, synchronization (II, III) |
| stencil2d | 5-point Jacobi sweep | shared memory, data reuse (III) |
| spmv | sparse matrix x vector (CSR), uneven rows | irregular access, load balancing (IV) |
| gemm | dense matrix multiply | compute, tiling, registers (III) |
| nbody | all-pairs gravity step | compute with math functions (III) |

Each size is given in `kernels/<name>/kernel.py` (`test`, `small`, `medium`, `large`). Inputs come from a fixed random seed, so every run sees the same data.

### How a version is judged

Every version, whether expert or LLM-written, implements one function with a fixed signature (shown in the prompt). A generated driver puts the inputs on the GPU, then calls the function twice to warm up and 10 more times while timing each call. It reports the median. Data transfer is excluded, so only the kernel's own work is timed. The output is compared with the serial reference within the kernel's tolerance (`rtol`, `atol` in `kernel.py`).

**Speed ratio** = expert time / LLM time for the same kernel, backend, size and GPU. Above 1 means the LLM version is faster.

### The three prompt styles

- **plain**: the serial code, the signature and the rules.
- **hint**: the same plus generic GPU performance advice (coalescing, shared memory, reductions, occupancy).
- **feedback**: continues each plain conversation for 3 rounds, telling the model what happened: the compiler error, the wrong-answer error size, or (if correct) its time, its share of peak bandwidth and FLOP/s, and Nsight Compute metrics (DRAM throughput, occupancy, load coalescing, active threads per warp). The model is never shown the expert's time.

All prompts are saved next to the replies (`runs/<name>/gen/.../*.prompt.json`) for the paper's appendix.

## Dashboard

`frontend/` holds a web dashboard for presenting the project. With Node.js installed:
`cd frontend && npm install && npm run dev`. It opens on the real Kaggle
results (expert timings and the first AI run). See `frontend/README.md`.

## Running it on Kaggle (recommended)

1. Put this folder on GitHub (private is fine) or upload it as a Kaggle Dataset.
2. Create a Kaggle notebook from `notebooks/kaggle_run.ipynb`. Set **Accelerator: GPU T4 x2** and **Internet: on**.
3. Run the cells in order. Step 3 (`setup/check_env.py`) tells you what works. Record its output.
4. Download `results.zip` at the end.

A Kaggle session lasts at most 12 hours and the weekly GPU quota is roughly 30 hours (check your account). The experiment resumes where it stopped if you run it again.

## Running pieces by hand

```bash
pip install -r requirements.txt
python setup/check_env.py                                   # what works here?
python -m harness.run --impl expert --sizes small,medium,large --profile --out results/expert.csv
python -m llm.experiment --config config/experiment.json    # open model with vLLM
python -m analysis.analyze --expert results/expert.csv --out results/analysis
```

Useful environment variables: `NVCC_ARCH` (default `native`), `ACC_CC` and `ACC_FLAGS` (override the OpenACC compiler), `LGK_DATA` and `LGK_BUILD` (where inputs and builds go).

### Other models

- **A hosted model** (any OpenAI-compatible API): copy `config/experiment_api_example.json`, set `model`, put your key in the environment variable named by `api_key_env`. Reviewers will expect at least one strong commercial model next to the open one.
- **Ollama on a laptop**: `"backend": "openai"`, `"base_url": "http://localhost:11434/v1"`, `"model": "<ollama model name>"`.
- **Another open model on Kaggle**: change `model.model`. On 2 x T4 a 14B AWQ model fits with `"tensor_parallel_size": 2`, but then the model and the kernels share GPUs, so set `eval_gpu` to 0 and re-time the final versions after unloading the model.

### Labelling failures

`results/analysis/table_failures.csv` lists every failed or slow (< 0.5x expert) version with an automatic first guess (`auto_cause`). Read each one and fill in `manual_label` with one of: *compile error*, *wrong indexing*, *race condition*, *missing synchronization*, *uncoalesced access*, *no data reuse*, *poor reduction*, *too little parallelism*, *other*. The paper reports these manual labels.

## Testing done so far (no GPU)

The project was built on a machine without a GPU. What was checked there:

- All six serial references, and the OpenACC versions compiled with GCC in host mode, match the reference.
- All Numba versions compile to GPU assembly (PTX), and all except spmv were run correctly in Numba's CUDA simulator (the simulator has no warp shuffles; spmv's shuffle logic was checked with a separate emulation).
- All CUDA versions and the cuBLAS baseline compile with nvcc 12.0 for sm_75 (T4).
- The full experiment loop ran end to end with a mock model, including a broken first attempt that the feedback round fixed, and the analysis produced all tables and figures.

**Not yet checked: running the CUDA versions on a real GPU, the NVIDIA OpenACC compiler, Nsight Compute on Kaggle, and vLLM on Kaggle.** Step 3 of the notebook checks all four. If something fails there, fix it before the main run.

## Known limits (say these in the paper)

- One GPU family per run; results on T4 may not carry over to newer GPUs.
- Expert versions are good but not the fastest possible (cuBLAS is included for gemm to show the gap).
- Cloud GPUs can vary from run to run: report the median of 10 runs and repeat the expert timing on a second day.
- Generated code runs on the machine. Run it only in a throwaway environment such as a Kaggle notebook.
