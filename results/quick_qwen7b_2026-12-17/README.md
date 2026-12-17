# Pilot: Qwen2.5-Coder-7B-Instruct (AWQ) on a Kaggle Tesla T4, 17 Dec 2026

Real output of `notebooks/kaggle_quick.ipynb` (`config/experiment_quick.json`): six kernels, CUDA and Numba,
plain and feedback styles, 1 sample, 1 feedback round, medium size.

- `results.jsonl`: one row per AI-written version (build, correctness, time). `gen/`: the code, raw replies and prompts.
- `expert_medium.csv`: expert versions re-timed at the medium size in the same session (all six Numba experts now run).
- `analysis/`: tables and figures from `python -m analysis.analyze`.

Known issues in this run (see paper section "Preliminary Results"):
- 8 of 12 Numba versions failed with `ImportError: cuda.core ... requires cuda-bindings >= 13.5.0`, most likely
  because installing vLLM changed the CUDA Python packages; they are not model errors. The other 4 used C float
  literals such as `0.25f` in Python.
- `profile` is empty in every row, so no Nsight Compute metrics reached the model during feedback.
