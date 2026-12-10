# Kumo Medium and Causilo TabArena timings

Why are their TabArena validation times close when Kumo Medium’s uncached network forward is faster in the standalone runs?

## TODO

Use `airfoil_self_noise` split `r0f0` on the L4. Its eight validation folds each have 876–877 context rows, 125–126 queries, and five features. Use eight estimators and keep KV caching off during validation.

- [x] Confirm matching fold rows and eight estimators. All three use one core call per fold with shape `[8, 1002, 5]`.
- [x] Compare SDM Kumo Medium and SDM Causilo network forwards on the same folds.
- [x] Compare SDM and upstream Causilo network forwards and flag prediction differences.
- [x] Replay Kumo Medium with Kumo’s TabArena harness.
- [x] Replay upstream Causilo v1.5 with its own TabArena harness.
- [x] Replay SDM Causilo v1.5 with Kumo’s TabArena harness.
- [x] Measure each validation forward and whole prediction call. Time final refit and test prediction separately.
- [x] Break down the time around the network, including preprocessing, transfers, wrapper construction, and garbage collection.

| Model | TabArena harness | Eight network forwards (s) | Eight validation calls (s) | Time around the forward (s) | Final refit (s) | Total fit (s) | Test predict (s) | Fit + predict (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SDM Kumo Medium | Kumo | 0.944 | 2.583 | 1.638 | 0.255 | 3.367 | 0.159 | 3.526 |
| Upstream Causilo v1.5 | Upstream Causilo | 2.846 | 2.938 | 0.095 | 0.009 | 3.099 | 0.590 | 3.688 |
| SDM Causilo v1.5 | Kumo | 3.134 | 4.402 | 1.268 | 0.077 | 5.215 | 0.758 | 5.972 |

Medians of three replays. Total fit includes validation and refit. Overhead and fit + predict are calculated per replay before taking the median. Kumo caches only at final refit. The two SDM paths use FP16 autocast and upstream Causilo uses its stock CUDA precision policy.

## Findings so far

- Kumo’s network was **3.0× faster** than upstream Causilo’s on the exact validation folds, saving **1.90 s**. Its full validation calls saved only **0.36 s**.
- SDM Causilo’s network took **10% longer** than upstream’s. Moving Causilo to Kumo’s harness added **1.46 s** overall, of which about **0.29 s** came from the network. Test RMSE was **0.746** for SDM and **0.751** upstream.
- In the [component runs](artifacts/README.md), Kumo spent **0.88 s** on context and query recipes, **0.51 s** on wrapper construction, and **0.23 s** on target inversion. These times include **0.42 s** of Python garbage collection. Input conversion and context transfer took **0.014 s** combined.
- With current SDM under the same Kumo harness, Kumo still took **0.947 s** in the network and **2.082 s** for the validation calls. The same-version comparison with SDM Causilo leaves **1.136 s vs. 1.268 s** around the network, pointing to shared SDM prediction work.

The [timing artifacts](artifacts/README.md) include raw replay measurements, a per-fold CSV, and labeled CPU/CUDA traces.

## Repository runner

The [repository CLI](../../../../benchmark/tabular/tabarena/main.py) uses `outer_experiments=True`. It fits once on all context rows and [caches by default](../../../../benchmark/tabular/model.py). The `repo-bagged` diagnostic uses the same model adapter with the eight uncached validation folds and a cached final refit.

| Mode | Timed predictions | Network (s) | Prediction wall time (s) | Around the forward (s) | Fit + test predict (s) |
|---|---|---:|---:|---:|---:|
| `repo-outer` | One cached test call | 0.041 | 0.074 | 0.033 | 0.364 |
| `repo-bagged` | Eight uncached validation calls | 0.963 | 1.853 | 0.889 | 3.126 |

The repository adapter keeps the estimator created at fit. On the matched validation folds, time around the network fell from **1.136 s** with TabArena’s current-SDM Kumo adapter to **0.889 s** with the repository adapter. Context and query recipes still took **0.784 s** in the separate component runs. These replays use the same pinned TabArena and AutoGluon stack as the comparison above. [Raw repository-runner measurements](artifacts/repository_runner_measurements.json)

## Reproduce

Use [replay_airfoil.py](replay_airfoil.py) with a local OpenML task `363612` split pickle containing `(name, X_train, y_train, X_test, y_test)`. Pass a model path and an output JSON path. Use `--breakdown` for component timings or `--trace-file trace.json.gz` for a separate profiler run.

The runs used AutoGluon `88d33ba6`, PyTorch `2.15.0+cu132`, and TabArena `a98c3381` for the Kumo harness or `e1f10c26` for upstream Causilo v1.5.0. The original Kumo run used SDM `98f61289`. The SDM Causilo and current Kumo runs used SDM `8063821` with the same compatibility shim for column type inference.
