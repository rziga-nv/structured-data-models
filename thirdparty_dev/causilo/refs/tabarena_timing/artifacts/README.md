# Airfoil validation timing artifacts

[Raw replay and component timings](replay_measurements.json) · [Per-fold CSV](validation_per_fold.csv)

[Repository runner timings](repository_runner_measurements.json) cover the default cached outer fit and the same adapter under eight uncached validation folds.

The `replay` rows are the three unprofiled runs behind the main results table. Wall time covers the synchronized validation prediction call. CUDA events bracket the network forward on its stream. Time around the forward is wall time minus that interval for each call.

## Time around the network

Seconds summed across eight validation folds and averaged across two separate `breakdown` replays. Component timers synchronize CUDA at their boundaries, so these totals can differ from the unprofiled replays.

| Component | Kumo, pinned SDM | Upstream Causilo | SDM Causilo, Kumo harness | Kumo, current SDM |
|---|---:|---:|---:|---:|
| Input prep and transfers | 0.014 | 0.017 | 0.013 | 0.013 |
| Wrapper construction | 0.505 | — | 0.806 | 0.310 |
| Context and query recipes | 0.876 | — | 0.359 | 0.902 |
| Target inversion | 0.234 | — | 0.061 | 0.024 |
| Output reduction | 0.028 | 0.061 | 0.019 | 0.018 |
| Remaining wall time | 0.066 | 0.046 | 0.066 | 0.061 |
| **Total around the forward** | **1.722** | **0.124** | **1.324** | **1.328** |
| Python GC, included above | 0.423 | <0.001 | 0.219 | 0.013 |

For pinned Kumo, **0.206 s** of GC occurred during wrapper construction and **0.202 s** during target inversion. For SDM Causilo, **0.217 s** occurred during wrapper construction. The raw JSON records the overlap per fold.

## CPU/CUDA traces

Open a trace in Perfetto and find `validation prediction`. Each file is a separate capture of fold 1 with labels for the network and measured components. Use the CSV or JSON for the benchmark numbers.

[Kumo, pinned SDM](kumo_fold1_trace.json.gz) · [Upstream Causilo](upstream_fold1_trace.json.gz) · [SDM Causilo](sdm-causilo_fold1_trace.json.gz) · [Kumo, current SDM](kumo-current_fold1_trace.json.gz)
