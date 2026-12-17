# Dashboard (web frontend)

A React + Vite dashboard for the project: overview charts, a run explorer
(code, prompt, feedback rounds, profiler metrics), a roofline view, a failure
labelling table, the kernels and their expert code, and the real output of a
mock-model pipeline run.

**Until the GPU run is done it shows demo data.** Every benchmark number in
demo mode is synthetic (made by `scripts/make_demo_data.py` from a seeded random
model) and the page says so on every view. The roofline ceilings, lower-bound
times and serial CPU timings are real calculations and measurements.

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

## Rebuild the demo data

From the repository root:

```bash
# optional: a real mock-model run on the CPU (GCC host-mode OpenACC)
ACC_FALLBACK_GCC=1 python -m llm.experiment --config <a config with backends ["acc"], name "mock-acc">
python frontend/scripts/make_demo_data.py --mock-run runs/mock-acc
```

`npm run build` writes a static site to `frontend/dist/` that can be hosted anywhere.
