# Roofline tab guide

The **Roofline** tab compares kernel arithmetic intensity and throughput with
approximate hardware limits. It combines a theoretical roofline, validated
expert and AI throughput points, a selected-kernel explanation, and a table of
reference lower bounds.

The chart helps classify a workload as more likely limited by memory bandwidth
or FP32 arithmetic throughput. It does not replace profiling: the lines are
theoretical ceilings, not guarantees of achieved performance.

## Open the tab and choose data

Choose **Roofline** in the top navigation, or open `/#roofline`. The selected
kernel follows the other kernel tabs. Choose another kernel to highlight it in
the chart and update the explanatory panel. **Explore this kernel** opens its
interactive simulator.

The page uses the currently loaded benchmark data:

- The displayed workload size comes from the loaded AI rows, when present;
  otherwise it uses the available expert reference size (normally medium).
- The **AI versions** selector chooses an available prompt style. For
  **Feedback**, the chart uses the best successful version in each feedback
  chain, not every round as a separate sample.
- The GPU selector chooses a set of theoretical peak specifications from
  `config/gpus.json`. It does not rerun measurements on that GPU.

Measured points remain filtered to the device and workload size in the loaded
data. Therefore, changing the GPU selector changes the roof and the theoretical
bound, but does not turn a T4 measurement into a measurement from another GPU.
Read the device in the page heading before comparing points with the selected
roof.

## Read the chart

Both axes use logarithmic scales:

- **Horizontal — Arithmetic intensity (FLOP/byte):** estimated floating-point
  operations per byte transferred for the kernel.
- **Vertical — GFLOP/s:** estimated floating-point throughput for each valid
  timing.

The roof is the lower of the memory and compute ceilings:

```text
roof throughput = min(FP32 peak, arithmetic intensity × memory bandwidth)
```

The vertical dashed line is the **ridge point**, where the two ceilings meet:

```text
ridge point = FP32 peak throughput / memory bandwidth
```

To the left of the ridge, the memory-bandwidth ceiling is lower; to the right,
the FP32 compute ceiling is lower. The selected kernel's white circle marks its
theoretical ceiling. The side panel calls it **Memory bound** or **Compute
bound** according to which side of the ridge its arithmetic intensity falls
on. This is a roofline classification, not proof of the actual bottleneck.

### Markers

The legend under the chart identifies:

- **Open circle:** theoretical ceiling for a kernel at the selected GPU peaks.
- **Square:** expert throughput point.
- **Filled circle:** AI-generated throughput point.
- **Color:** backend (CUDA, OpenACC, Numba, or cuBLAS when such a point exists).

In the bundled data, cuBLAS measurements exist only for GEMM. The **T4
results** tab intentionally omits cuBLAS from its comparisons. The separate
**Roofline** tab can show the GEMM/cuBLAS point and legend entry while GEMM is
selected; this does not imply that cuBLAS was measured for another kernel.

Hover a measurement marker to read its kernel, version/sample, backend and
GFLOP/s. The selected kernel's points are emphasized; points for other kernels
are faded. If no correct timing is available for the selected kernel, the side
panel says so instead of plotting a fabricated point.

Only successful, correct records with positive throughput and matching device
and size are plotted. Incorrect outputs, build/runtime failures, and setup
errors are not performance points. The AI version selector changes which AI
records are considered; it does not change expert points.

## Selected-kernel panel

The panel beside the chart reports:

- **Memory bound / Compute bound:** based on the arithmetic-intensity position
  relative to the ridge point.
- **Intensity:** the estimated FLOP/byte value for this kernel and workload.
- **Ridge point:** the selected GPU's FP32 peak divided by its bandwidth.
- **Ceiling:** `min(FP32 peak, intensity × bandwidth)` for the selected kernel.
- **Measured throughput:** labels for correct expert and AI points currently
  plotted for that kernel.

The throughput values are derived from the harness's operation/byte estimates
and measured kernel times. They are not Nsight Compute hardware-counter
readings.

## Reference lower-bound table

**Theoretical time vs. serial C** shows the medium reference workload for each
kernel:

| Column | Meaning |
|---|---|
| FLOP/byte | Arithmetic intensity from the kernel's operation and byte estimates. |
| Limiting resource | Memory bandwidth or FP32 throughput, whichever sets the lower roof at that intensity. |
| GPU lower bound (ms) | `max(bytes / bandwidth, FLOPs / FP32 peak)` converted to milliseconds. |
| Serial CPU (ms) | The bundled one-core serial reference timing, when available. |

The GPU lower bound assumes the kernel reaches the selected hardware peak for
its limiting resource. Real kernels take longer because of launch overhead,
imperfect utilization, instruction mix, synchronization, cache behavior and
other effects. Serial CPU time is a separate reference and is not the GPU roof.

## Where values come from and limitations

- GPU bandwidth and FP32 peaks are approximate specifications in
  `config/gpus.json`; laptop power limits and clocks can change achieved
  performance.
- Kernel FLOP, byte and size estimates come from the app's kernel metadata.
  Arithmetic intensity is an estimate, not a counter reading.
- Expert and AI measurement points come from the loaded CSV/JSONL benchmark
  rows. Only rows with correct output are eligible.
- A point near the roof indicates throughput near the estimate for this
  workload; it does not prove the implementation is optimal or portable to
  another GPU.
- A point far below the roof is a cue to investigate, not an explanation by
  itself. Use **Run explorer** for AI build/run logs and profiler data when
  available.

For the kernel source itself, use **Code**. For the simulation, use **Simulator**.
The [Code tab guide](CODE_TAB_README.md) describes the source viewer.
