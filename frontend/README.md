# PAGP Lab

The React and Vite dashboard opens on six interactive GPU kernel examples. All
six run in the browser. The dashboard needs the repository's `kernels/` and
`config/` folders at build time. The compiled site runs on a static web server.

## Run it

You need Node.js 18 or newer (https://nodejs.org, pick the LTS installer).

```bash
cd frontend
npm ci
npm run dev
```

The browser opens at http://localhost:5173. Stop it with Ctrl+C.

## Live GPU

Use the [local service instructions](../README.md#live-gpu-dashboard-on-windows) to run the entire app with one terminal. For frontend development you can also keep Vite running. Its **Live GPU** tab uses the same service on port 8765. The standalone HTML files work offline for simulations and recorded results. Use the local service for hardware access.

Choose one of the six kernels and select **Test**, **Small** or **Medium**. The display shows the actual dimensions from the Python kernel specification. The first run prepares the serial C reference and compiles the CUDA program. The cache lives in `build/live-data` and `build/live-cuda`.

| Mode | What runs |
|---|---|
| Selected kernel | Two warm-ups followed by ten timed calls. |
| Repeat selected kernel | Batches for about ten seconds after setup. Each batch has two warm-ups. The batch size adapts after the first ten calls. |
| All six kernels | One ten-call batch per kernel at the selected size. |

The service runs one job at a time. **Stop benchmark** takes effect after the current step. Leaving the tab does not cancel a run. The activity chart shows utilization and video memory as percentages over the last 30 seconds, with current memory in MiB. A dash means the driver did not return that measurement.

The table holds the last 50 validated batches since the service started. CUDA events exclude compilation and host transfers. The GFLOP/s and GB/s columns divide the kernel's estimated operation and byte counts by the median time. **Export CSV** saves this history with UTC timestamps. The simulated scheduler, archived T4 data and AI evaluation results remain independent.

## 3D Demo

Open [3D Demo](http://127.0.0.1:8765/#demo) with the local service running. Choose a kernel and a hardware input size. **Run demo** runs repeated CUDA batches for about ten seconds after setup. **All six** starts with the selected kernel and runs the remaining five in turn. Keep the tab open for the sequence. **Stop demo** cancels the remaining kernels and stops the current run after its current step. Leaving this tab drops the sequence, and any active hardware run can finish in **Live GPU**.

- **Auto tour** shows the GPU, one block, a warp and an individual thread. Selecting a level or drilling into the canvas gives you manual control. Drag to rotate. Use the expand button for projector view and Esc to exit.
- **Pause model**, the step controls and the scrubber control the illustration. The hardware continues until it finishes or you stop the demo. The animation follows the kernel and measurement phase. Its four simulated SMs, smaller sample inputs and warp issue order illustrate the algorithm. They do not capture the GPU's actual instruction trace.
- Compare utilization and video memory with the latest validated batch. The optional inspector and warp schedule below the canvas let you examine the simulated data flow. **Export comparison** saves the latest verified batch from each demonstrated kernel at the selected size. Export before leaving the tab.

## Explore GPU internals

The simulator opens in **GPU internals**. Press **Play** to compare concurrent
work across four simulated streaming multiprocessors (SMs). Each SM displays
one resident block. Click a chip, a warp row and a numbered lane in turn to
reach the selected thread's work. The buttons above the scene also switch
levels. Drag to orbit or use the arrow keys with the diagram focused.
**Home** resets the camera. **Algorithm** opens the small numerical examples.

Every example follows the corresponding launch in `kernels/*/expert/cuda.cu`.
Each block contains 256 threads, grouped into eight warps of 32. The inspector
shows the source-level thread index, operands and masks. **Follow issue** tracks
ready warps as the scheduler switches work. Select a warp manually to follow
it through stalls and barriers. The schedule below shows what each warp was
doing at the same logical step. Select a cell to revisit it.

| Example | Try the teal shortcut | Look for |
|---|---|---|
| Matrix multiply | Register tiles | Four A values and four B values update 16 accumulators per thread. |
| Vector triad | Grid stride | A partially filled second batch leaves some lanes outside the vector. |
| Dot product | Warp shuffle | Registers supply the reduction partners. The final grid starts after all block sums have been written. |
| 2D stencil | Boundary lanes | Edge threads copy their input while interior threads average neighbors. |
| Sparse mat-vec | Sparse gather | Groups of eight lanes share uneven CSR rows. |
| N-body | Padded targets | Threads without valid targets still help load source tiles and reach the barriers. |

**Edge case** chooses a nonuniform input. The triad and N-body shortcuts
select this input automatically. The model groups repeated source instructions,
including GEMM tile iterations. Each scheduler alternates between two warps
with a fixed illustrative delay for reads. The device scale, placement, colors,
register diagrams and issue order are schematic. Real SMs can hold multiple
blocks and the scheduling order varies. The simulation is independent of the
recorded T4 benchmarks. See the [CUDA programming model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
and [Turing scheduling guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html).

Run `npm run portable` to build `dist/PAGP-GPU.html`. It opens directly on the
simulator and includes the full dashboard and presentation.

## Present parallel graphics

Select **Present** or open `/#presentation`. Use **Start**, the arrow keys or
the **Slides** menu to navigate. **Autoplay** advances every 18 seconds and
stops on the measured results. Use the full-screen button for a projector.
Use **Esc** to leave full screen, then **Esc** again to return to the lab.
After opening a simulator example, **Present** resumes the current slide.

For an offline copy, run `npm run portable` in `frontend/` and copy
`dist/PAGP-Lab.html` to the presentation computer. Open it in a modern browser.
The file contains the slides, dashboard, fonts, bundled source and recorded
results. Rebuild it after changing the app or replacing the bundled run.

1. Toggle the trefoil mesh between wireframe and solid shading.
2. Change the triangle resolution and inspect the interpolated pixel colors.
3. Compare serial and parallel processing of the same 192 pixel tests. With
   16 workers, the parallel schedule takes 12 logical batches.
4. Select a pixel and switch between 4 × 4 and 8 × 4 CUDA blocks. Check that
   the local thread index plus the block offset gives the same pixel coordinates.
5. Follow a filter through its halo, a dot product through its reduction tree
   and a matrix multiply through shared-memory tiles.
6. Compare validated large GEMM timings from the first archived T4 run.

The trefoil uses a projected 3D triangle mesh. The pixel example samples one
triangle at pixel centers. The batch comparison counts equal-cost tests and
does not estimate rendering time or GPU speedup.

## Inspect experiments

The kernel selection follows you between **Simulator**, **T4 results**,
**Roofline** and **Code**. Selecting an AI speed cell opens a representative
sample from that group. **More → Failures** filters the latest attempt per
sample and prompt style. Open a row in **Run explorer** to see that exact
attempt, code, logs and available feedback. Export the filtered queue as CSV
to keep your manual labels. **Pipeline check** counts a recovery only when a
failed first attempt passes after a retry.

## A short classroom demonstration

In **Algorithm**, use **Play** or **Next step**. Drag the timeline to revisit an operation. Hover
or tap cells for their values. On the matrix views, select **2D** and **Values**
to check results by hand. **Focus mode** expands the scene and settings.

| Kernel | Syllabus connection | What to try |
|---|---|---|
| Matrix multiply | I, III · registers and shared memory | Keep 8 × 8 inputs. Change 2 × 2 tiles to 4 × 4. Check that the global read count halves and the final answer stays the same. |
| Vector triad | I, III · data parallelism | Increase threads per block. The number of batches changes while the byte count stays constant. |
| Dot product | II, III, IV · reduction and synchronization | With 16 products, compare 15 dependent serial additions with four parallel levels. |
| 2D stencil | III, IV · data sharing | Compare halo loads at 4 × 4 and 16 × 16. On tiny grids the extra halo can cost more than direct reads. |
| Sparse mat-vec | III, IV · load balance | Change lanes per row. Compare the longest row's gather rounds with the fraction of useful lane slots. |
| N-body | I, III · independent accumulators | Change the integration time step, observe body 0 and compare per-thread reads with one shared position tile. |

For Unit V, open **View kernel code** and compare the OpenACC, CUDA and Numba implementations. The lab uses the unit mapping in `src/lib.js`. MPI is a discussion topic only.

### How to read the numbers

- `src/lab/simulation.js` computes small deterministic examples with JavaScript numbers. Grid blocks are presented in one possible order. The model does not simulate warp scheduling, caches, FP32 rounding, clock cycles or wall time.
- **Measured performance** uses a separate matched GPU workload. The shipped pilot is in `src/data/run/`. The AI column uses correct plain CUDA results only. Repeats use the median. Changing the simulation settings leaves these measurements unchanged.
- **T4 results** uses the independent archive in `results/kaggle_t4_2026-12-17/`. **More → Pipeline check** shows a CPU run with a mock model. Source files are bundled directly from `kernels/`. Kernel metadata, prompt templates, CPU timings and the pipeline check come from `src/data/demo.json`. Its synthetic benchmark rows are excluded from the dashboard.

## Show real results

After the Kaggle notebook finishes, open **Load data** and pick
`results/expert.csv` and `runs/<name>/results.jsonl` together. They are read in
the browser only. When several runs, GPU names or sizes are present in the JSONL,
choose a group above the dashboard. Expert-only CSV files also work in the simulator.

## Make a newer run the default

Unzip the notebook's `results.zip` at the repository root, then:

```bash
python frontend/scripts/bake_run.py --expert results/expert.csv --run runs/quick-qwen7b
```

## Rebuild metadata and prompt templates

From the repository root:

```bash
# optional: a real mock-model run on the CPU (GCC host-mode OpenACC)
ACC_FALLBACK_GCC=1 python -m llm.experiment --config <a config with backends ["acc"], name "mock-acc">
python frontend/scripts/make_demo_data.py --mock-run runs/mock-acc
```

From `frontend/`, `npm test` runs numerical and data-matching tests. `npm run build`
writes a static site to `frontend/dist/`. Use `npm run preview` to inspect the build.
