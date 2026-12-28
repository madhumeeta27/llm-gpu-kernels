# How fast is AI-written GPU code?

**[Quick start for Windows](QUICKSTART.md)** — Run the frontend, Python backend and live 3D demo.

**Project reports for 2026–2027** · [Team PDF](output/pdf/PAGP-Report.pdf) · [Paneesh Y Gowda PDF](output/pdf/PAGP-CS372IA-Paneesh-Y-Gowda.pdf) · [LaTeX sources](output/pdf/PAGP-Report/) · [Overleaf ZIP](output/pdf/PAGP-Report.zip)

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
frontend/                     PAGP simulator, measured T4 results and AI-run explorer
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

## Live GPU dashboard on Windows

Open PowerShell in the repository root. On a new machine, install Node.js, Python 3.11, an NVIDIA driver with `nvidia-smi`, the CUDA toolkit with `nvcc`, Visual Studio C++ Build Tools and GCC for the serial reference. Install the dashboard dependencies once.

```powershell
npm.cmd --prefix frontend ci
py -3.11 -m pip install -r requirements-live.txt
```

To start both the dashboard and the Python service, run this from the repository root.

```powershell
py -3.11 -m harness.live
```

Open [Live GPU](http://127.0.0.1:8765/#live) and keep the terminal open. Select **Matrix multiply**, **Small**, **Repeat selected kernel** and **Run CUDA** for a ten-second demonstration. **Run all six** checks all six implementations at the chosen size. Stop the server with Ctrl+C. The service binds to this computer only. It runs the checked-in `kernels/*/expert/cuda.cu` files and accepts only preset workloads.

For a presentation, open [3D Demo](http://127.0.0.1:8765/#demo). Choose one kernel or **All six**, then select **Run demo**. The guided view moves from the GPU to a block, a warp and a thread while the selected CUDA workload runs. The diagram uses a reduced example of the same algorithm. Its scheduling is illustrative. The adjacent measurements come from local hardware. See [demo controls and limits](frontend/README.md#3d-demo).

The chart samples the whole device about once per second. Other applications can contribute to that load, and a short kernel may finish between samples. CUDA events measure the kernel calls separately. Each result must match the serial C reference within the configured tolerances. Use **Export CSV** before closing the server to keep the session results. [More about timing and controls](frontend/README.md#live-gpu).

## PAGP lab and dashboard

Open the interactive GPU kernel simulator locally with Node.js.

```bash
cd frontend
npm ci
npm run dev
```

Try **Matrix multiply** at 8 × 8. Switch the tile from 2 × 2 to 4 × 4, then step through a block with **Values** on. Both settings compute the same matrix. The model counts 512 and 256 global input reads respectively. These are logical reads before caching. Playback speed controls the animation.

The simulator is a numerical teaching model. The separate performance panel uses recorded benchmark data. **T4 results** opens the archived expert runs, **AI results** compares the generated versions with their own baselines, and **Code** displays source from this checkout.

See [the lab guide](frontend/README.md) for the six demonstrations and [the review](REVIEW.md) for reliability issues and test coverage.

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

## Verification

The bundled Tesla T4 measurements include an expert archive and a separate AI pilot. In the pilot, eight Numba evaluations failed during setup. The pilot supplied no usable Nsight counters. A local RTX 3050 laptop check passed the six hand-written CUDA and Numba kernels and cuBLAS GEMM at both `test` and `small`. OpenACC and profiler metrics remain unverified locally.

```bash
python -m unittest discover -s tests -v
python -m analysis.analyze --expert frontend/src/data/run/expert.csv --runs frontend/src/data/run/results.jsonl --out build/pilot-analysis
cd frontend
npm test
npm run build
```

## Known limits (say these in the paper)

- One GPU family per run; results on T4 may not carry over to newer GPUs.
- Expert versions are good but not the fastest possible (cuBLAS is included for gemm to show the gap).
- Cloud GPUs can vary from run to run: report the median of 10 runs and repeat the expert timing on a second day.
- Generated code runs on the machine. Run it only in a throwaway environment such as a Kaggle notebook.
