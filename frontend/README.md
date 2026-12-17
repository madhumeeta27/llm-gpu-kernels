# Dashboard (web frontend)

A React + Vite dashboard for the project: overview charts, a run explorer
(code, prompt, feedback rounds, profiler metrics), a roofline view, a failure
labelling table, the kernels and their expert code, and the real output of a
mock-model pipeline run.

**It shows real measurements.** The Real T4 tab has the expert timings from
`results/kaggle_t4_2026-12-17/`. The other tabs open on the real AI run from the
same day (Qwen2.5-Coder 7B writing CUDA and Numba, timed on a Tesla T4), copied
into `src/data/run/`. Only the Pipeline check tab uses a stand-in model, to test
the code path. Kernel specs, code and prompts come from `src/data/demo.json`,
which is built from this repository by `scripts/make_demo_data.py`.

## Run it

You need Node.js 18 or newer (https://nodejs.org, pick the LTS installer).

```bash
cd frontend
npm install
npm run dev
```

The browser opens at http://localhost:5173. Stop it with Ctrl+C.

## Show real results

After the Kaggle notebook finishes, open the **Load real data** tab and pick
`results/expert.csv` and `runs/<name>/results.jsonl` together. They are read in
the browser only.

## Make a newer run the default

Unzip the notebook's `results.zip` at the repository root, then:

```bash
python frontend/scripts/bake_run.py --expert results/expert.csv --run runs/quick-qwen7b
```

## Rebuild the kernel and prompt data

From the repository root:

```bash
# optional: a real mock-model run on the CPU (GCC host-mode OpenACC)
ACC_FALLBACK_GCC=1 python -m llm.experiment --config <a config with backends ["acc"], name "mock-acc">
python frontend/scripts/make_demo_data.py --mock-run runs/mock-acc
```

`npm run build` writes a static site to `frontend/dist/` that can be hosted anywhere.
