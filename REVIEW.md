# PAGP project review

The repository has an unusually useful teaching example. The pilot's generated CUDA matrix multiply passed its numerical check but took 4,675.146 ms against 1.139 ms for the hand-written version. In `frontend/src/data/run/gen.json`, the generated grid has 1,024 z planes and the kernel does not use the z index. Blocks repeat work and write the same output locations. Passing a tolerance check alone cannot establish a race-free implementation.

Use the simulator to explain why tiling saves reads, then use the run explorer to examine this separate launch error. The lab's tiling comparison does not explain the full measured slowdown.

## Priorities before collecting new results

| Priority | Location | Finding and next change |
|---|---|---|
| High | `llm/experiment.py` · `gen_or_load`, `record` | On resume the experiment rewrites prompt files, evaluates completed samples again and suppresses duplicate rows. If a single reply is missing, regeneration can overwrite all replies in its batch. A saved timing can then refer to different code. Preserve existing replies and prompts, load completed rows into feedback history and verify hashes of the config and implementation before resuming. Test by interrupting a three-sample run after two replies. |
| High | `harness/core.py` · `prepare` and `build` | The input cache accepts existing metadata and a reference file without verifying the generator, seed, input, reference source or file lengths. The executable cache omits the generated driver, compiler flags and architecture. Version both caches. Test changes to a reference, `NVCC_ARCH` and the driver. Until then, use fresh `LGK_DATA` and `LGK_BUILD` directories after such changes. |
| High | `harness/gpuinfo.py` · `gpu_name` and `llm/reeval.py` · `keep` | GPU detection takes the first name reported by `nvidia-smi`. Re-evaluation copies the old GPU name into a new measurement. On a mixed-GPU machine or a different laptop this can silently mislabel a result. Resolve the device used by the timed process, record its identity and preserve the original run separately when hardware changes. |
| High | `harness/core.py` · `build`, `_run_exe` and `harness/numba_driver.py` | Generated code is compiled or imported and executed as a local process. Timeouts limit run duration only. Use an isolated disposable worker without credentials for generated submissions. Keep model credentials and result storage in a separate controller. |
| Medium | `kernels/*/kernel.py` and `harness/core.py` · `check` | Most supplied sizes are multiples of tile or block widths. Add odd sizes, incomplete tiles, zero-length CSR rows and cancellation-heavy reductions. Check for truncated references and extra output bytes. Repeat identical inputs and compare individual outputs to catch intermittent failures. |
| Medium | `harness/profile.py` · `profile` | The parser treats duration as nanoseconds without reading the CSV unit. Missing duration falls back to an artificial total and can turn missing metrics into zeros. Normalize units, test saved multi-launch CSV fixtures and store an explicit reason for unavailable metrics. |
| Medium | `notebooks/kaggle_*.ipynb`, `requirements.txt` | The pilot has eight Numba setup failures. Check Numba again after installing vLLM and before generation. Record the exact working package versions. Keep feedback generated from a setup error separate from feedback about a kernel. |
| Medium | `analysis/analyze.py` and `paper/main.tex` | The paper still contains placeholders and assumes three feedback rounds improve results. The bundled pilot has one sample and one feedback round, with no usable profiler metrics. Run multiple seeds and sessions, report spread, separate setup failures, and distinguish final attempts from best-so-far results. For publication, stratify pooled summary tables by GPU and size. |
| Low | `frontend/src/App.jsx` and `frontend/scripts/make_demo_data.py` | Split the remaining dashboard pages into their own modules. The metadata generator still writes unused synthetic rows and duplicate source. Retire those fields after checking other consumers. |

## Changes made during review

- Added six numerical simulations, inspectable cells, playback, configuration, work comparisons and links to the code and syllabus. The simplified examples do not predict execution time.
- Matched baseline timings by GPU, kernel, backend and size, taking the median of correct hand-written repeats. Kept cuBLAS separate. Preserved each sample in newly exported code bundles and retained support for the original single-sample bundle.
- Separated feedback histories by task, run, device and size. Python analysis retains each sample's last available feedback round. Profiler output now stays with its measured problem size.
- Corrected stale T4 descriptions, displayed setup failures separately and fixed charts and summaries that hid extreme slowdowns. The end-to-end pass rate still includes setup failures in its denominator.
- Switched the code viewer to the current kernel files. The bundled AI replies remain historical snapshots.

## Verification and limits

- On the local RTX 3050 laptop GPU, the six expert CUDA kernels, six expert Numba kernels and cuBLAS GEMM passed against the serial references for `test` and `small`. These 26 checks used one warm-up and three timed repetitions. They are correctness checks. The archived paper timings were left unchanged.
- The simulator tests exercise every supported configuration and check serial results, work counts and the N-body update. Python tests cover feedback grouping, setup errors and multi-sample export. The analysis command in the root README regenerates the pilot tables and figures.
- The bundled CUDA pilot has five correct plain attempts out of six. One of six new feedback attempts was correct. Eight of the twelve Numba attempts stopped during setup and four failed to build. These are pilot observations.
- The local check found no OpenACC compiler and returned no usable Nsight Compute profile. A new Kaggle run, hosted model generation, the full size sweep and paper compilation were outside this verification.
