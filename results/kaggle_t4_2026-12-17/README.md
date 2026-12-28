# Expert timings on a Tesla T4 (Kaggle), 17 Dec 2026

Real measurements of the expert versions (`python -m harness.run --impl expert --sizes small,medium,large`),
copied from the notebook output.

- `run1`: the full run, all sizes. The Numba versions of stencil2d, spmv, gemm and nbody failed there with
  `LaunchConfig.grid must be an int` (fixed in PR 2); they still need a re-run.
- `run2`: a second timing of the large size from the same session, kept to show run-to-run variation.

`gbps`, `gflops` and the percentages are computed from each kernel's `bytes` and `flops` formulas and the T4
spec-sheet peaks (320 GB/s, 8.1 TFLOP/s). `pct_roof` = achieved GFLOP/s / min(peak FLOP/s, intensity x peak bandwidth).
For SpMV the bytes formula counts one x read per nonzero. Actual memory traffic depends on caching.
These are expert runs. The separate AI pilot and its matched expert timings are stored in `frontend/src/data/run/`.
