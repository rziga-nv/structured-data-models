# TODO: Port Causilo v1.5 into SDM

## Context
- **Goal:** a complete Causilo v1.5 integration in `sdm/models/causilov1_5/`. That covers core parity with the original weights, checkpoint loading, the public `ICLModel` wrapper with a recipe built from SDM processors, and tests, docs, licenses and the model index. Compare public predictions with upstream and document the effect of preprocessing differences. Out of scope: splitting the work into a PR stack.
- **Write against this repo, not upstream.** Inherit or reuse from TabFM (`sdm/models/tabfm/`) and KumoTabular (`sdm/models/kumo/tabular/`). There is precedent: `kumo/tabular/cell_embedding.py` already subclasses TabFM's `CellEmbedding`.
- Implement manually, one item at a time. Each checkbox is a stopping point for review.
- **Shared code is not changed in this stage.** `sdm.nn`, `sdm.processing`, TabFM and Kumo are only imported or subclassed. All new code lives in `sdm/models/causilov1_5/`. Promoting reusable pieces into shared packages is a later step.
- **Follows the `port-external-models` skill** (`.claude/skills/port-external-models/SKILL.md`; identical copy in `.agents/skills/`). Each section names the skill section it implements in a "Skill:" line.
  - The skill's "Plan reviewable PRs" section is out of scope, but its order is kept: working path first, then capabilities, then the index (steps 9–12).
  - The skill says to follow the root `AGENTS.md`, which is identical to `CLAUDE.md`.
  - Related skills, used where noted: `processor-development`, `recipe-development`, `docstring`.

## 0. Prerequisite: branch
- [x] From an up-to-date `main` (`git switch main && git pull`), create the branch: `git switch -c fea-causilov1_5`. The name follows CONTRIBUTING.md's `<type>-<name>` convention, and the `no-commit-to-branch` pre-commit hook blocks commits on `main` anyway. *Done: branched from local `main` at `9eb0395`, no pull.*
- [x] Sign off every commit on this branch (`git commit -s`), as CONTRIBUTING.md requires.

## 1. Reference setup in `thirdparty_dev/` (git-ignored: its `.gitignore` is `*`)
> Skill: *Establish the reference → Which revision*. Pin the upstream SHA, Hub revision, model config, and the source vs. weights licenses. They later go into `THIRD_PARTY_LICENSES.md`, the model docstring and the checkpoint load path (steps 9 and 12), and the PR description when one is opened.

Layout: `thirdparty_dev/causilo/{code,weights,scripts,refs}` plus `thirdparty_dev/causilo/PINNED.md`.
- [x] Clone the upstream code at a pinned commit (`thirdparty_dev/causilo/code/`) and record the SHA.
- [x] Download the weights at a pinned HF revision (`thirdparty_dev/causilo/weights/`). Record the revision, file names and hash, plus the model config (dimensions, layer counts) for each task checkpoint.
- [x] Record the code license and the weights license. The weights license decides later whether we need an `accept_license` prompt like TabFM.
- [x] Create a separate uv venv in `thirdparty_dev/causilo/code/` (`uv venv` + `uv pip install -e .`), using the Python and torch versions upstream requires. It stays independent of the SDM `.venv`.
- [x] Smoke test: the original model loads the weights and runs one forward pass in that venv.
- [x] Write `thirdparty_dev/causilo/PINNED.md` with the SHA, revision, licenses and the venv recipe.

*All step 1 details are in `PINNED.md`. Carried forward:*
- *Step 9: the weights license is non-commercial, so add an `accept_license` flag and prompt like TabFM's.*
- *Step 9, open: pin the load path to HF revision `4ca2275` (what upstream pins) or `c2109e2` (what we downloaded). The files are identical at both.*
- *Steps 5, 7, 11: compare NaN by value, not by bits. NaN bit patterns differ on Apple Silicon.*
- *Step 12: code is Apache-2.0 ("Copyright 2026 Nums AI Inc."); derived files keep that copyright and carry a modification notice.*

## 2. Public contract (reading only, upstream venv)
> Skill: *Establish the reference → Which behaviour* and *→ Which public contract*. Trace a public inference call, because a low-level `forward` alone does not establish public behavior. Distinguish public boundary behavior from numerical model computation, and state which capabilities the SDM port supports.
- [x] Trace upstream's **public** inference call (its `fit`/`predict` or equivalent) through input preparation, numerical execution and output restoration. Name the upstream functions responsible for each stage. *Trace in `thirdparty_dev/causilo/CONTRACT.md`.*
- [x] Write down the contract: *In `thirdparty_dev/causilo/CONTRACT.md`, checked with `scripts/contract_probe.py`.*
  - **Inputs:** accepted input forms and shapes, feature and target roles, auxiliary inputs.
  - **Tasks:** supported tasks, feature and target stypes, class limit, multi-target, context-only columns, related tables.
  - **Data handling:** missing and non-finite values, masks or padding.
  - **Limits:** batching and size limits, ensembling/estimators.
  - **Pre/post-processing:** what upstream does before the core, and how it restores outputs.
  - **Output:** form (probabilities vs. logits, regression output names) and order.
  - **Task-specific semantics** that affect predictions.
- [x] Decide what the SDM port supports. These answers become the wrapper's class flags in step 9, and they fix what the core has to compute in step 3.

## 3. Map upstream to SDM (reading only, before writing code)
> Skill: *Build the SDM path*. Specify the SDM `forward` before porting blocks: which public inputs become which core tensors, and how core outputs become the returned `TableTensor`. Start from existing `sdm.nn` components.
- [x] Trace the original model's core forward in execution order and list every submodule with its input/output shapes. *Trace in `thirdparty_dev/causilo/CORE.md`.*
- [x] Write the `_CausiloV1_5.forward` signature (core tensors in and out, with shapes) and how the wrapper in step 9 will feed it. *In `thirdparty_dev/causilo/CORE_SDM_MAPPING.md`.*
  - The core takes and returns plain `Tensor`s. `TableTensor` stays in the wrapper, and only while the column schema is still needed (skill: `sdm.nn` takes `Tensor` only).
  - This fixes the core's boundary before any block is written.
- [x] For each submodule, decide: **reuse** an existing SDM piece unchanged (`sdm.nn`, TabFM, Kumo), **inherit** and override, or write **new**. A table in this file is enough. *In `thirdparty_dev/causilo/CORE_SDM_MAPPING.md`.*

## 4. Port the modules (`sdm/models/causilov1_5/`)
Naming: folder `sdm/models/causilov1_5/`, core `_CausiloV1_5`, public class `CausiloV1_5` (added in step 9).
- [x] Follow TabFM's file split: `cell_embedding.py`, `row_embedding.py`, `block.py`, `icl.py`, `model.py` (with `_CausiloV1_5` only), plus `LICENSE` from upstream. Create only the files that are needed.
- [x] Port one module per item, leaves first, with the core assembly in `model.py` last. Each item ports the module and adds its step 5 parity test before the next item starts. Modules and their SDM pieces are in `thirdparty_dev/causilo/CORE_SDM_MAPPING.md`.
  - [x] `block.py`: query scaling, a `QASSMax` subclass with upstream's gains.
  - [x] `block.py`: `CausiloV1_5TransformerBlock`, with a shared norm, unit-RMS Q/K, optional query scaling and an optional SwiGLU feed-forward.
  - [x] Column layer: `InducedTransformerBlock` built from two `CausiloV1_5TransformerBlock`s. No new code; parity test only.
  - [x] `cell_embedding.py`: ECDF ranks (sorted context values, mid-ranks).
  - [x] `cell_embedding.py`: `CellEmbedding`, with value and rank Fourier features, the raw value and the missing vector.
  - [x] `row_embedding.py`: `RowLayer`, with gather, broadcast and the readout-token feed-forward, plus the final-layer variant.
  - [x] `row_embedding.py`: `RowEmbedding`, with the cell embedding, target embedding, column and row layers, readout pooling and cache.
  - [x] Inference buffer, as in Kumo's `RowEmbedding`: without gradients, `RowEmbedding` preallocates `[..., R, K + C, D]`, `CellEmbedding` writes into it (`out=`), and `RowLayer` gathers, broadcasts and runs its feed-forward in place instead of concatenating. Test that outputs match the concatenating path, chunked and unchunked.
  - [x] `icl.py`: `ICLBlock`, with the target embedding, prediction layers with cache, and head.
  - [x] `model.py`: `_CausiloV1_5`, assembling the row embedding and ICL block, in all three call modes.

> Skill: *Build the SDM path*. In practice:
> - Design components for clear SDM semantics, not for loading upstream's state dict as is. Key and tensor differences are handled in `remap_ckpt` (step 6).
> - Prefer an efficient, numerically equivalent formulation over copying upstream's computation. The parity tests in step 5 are what make that safe.
> - Write computations in execution order, with short typed methods and meaningful intermediate names. Extract helpers only for distinct behavior or real reuse.
> - Leave out upstream factories, config layers and wrappers that SDM doesn't need.
> - Keep each tensor's device and dtype.

## 5. Per-module parity tests
> Skill: *Build the SDM path → Blocks*, "one numerical piece … with a focused tensor test", plus *Verify and review*, "deterministic reference outputs from the pinned upstream revision". The skill doesn't prescribe per-module upstream parity; this plan adds it.

For each ported module:
- [x] In the upstream venv, build the original module, set its weights and input **deterministically by formula** (no seeds; CLAUDE.md discourages them in tests), run it in float32 on CPU, and print or save the output. The data must be small and non-trivial, so a wrong port can't match by accident:
  - **Small:** tiny dimensions and few layers and rows (e.g. rows=5, cols=3, channels=8, heads=2, 1–2 layers), so each test runs in milliseconds on a CPU. The reference values are then small enough to hard-code in the test.
  - **Shapes:** every dimension differs and none are square, so a transposed or permuted axis fails on shape or value.
  - **No trivial fills:** no zeros, ones or constant fills. Any of these can hide bugs, e.g. all-zero inputs give all-zero outputs.
  - **Distinct values:** every element differs, with mixed signs and non-integer values, e.g. `(torch.arange(n) * 0.37 + offset).sin().reshape(shape) * scale`, with a different `offset` for each parameter. This catches swapped or transposed weights and mixed-up Q/K/V.
  - **Active range:** keep values in the active range of nonlinearities (no saturated `tanh`/softmax, not all negative into ReLU/GELU), so every branch contributes.
  - **Masks:** where a module has masks or padding, the input exercises both masked and unmasked positions.
  - **Degeneracy check:** before saving a reference, check that it isn't all zero or NaN, has nonzero std, and varies along each axis.
- [x] Add a test in `test/models/causilov1_5/test_<module>.py` that builds the SDM module with the same formula weights and input, and compares against the reference values with `torch.testing.assert_close`. The values are **hard-coded** in the test (repo style); no `.pt` fixtures.
- [x] Keep the generator scripts in `thirdparty_dev/causilo/scripts/` so references can be regenerated.

Pattern to follow: `test/models/kumo/tabular/test_cell_embedding.py` (sets weights by hand with `fill_` / `copy_` and checks outputs). Git history has no TabFM commit that compares directly against upstream outputs. The TabFM module tests (e.g. `test/models/tabfm/test_cell_embedding.py`) check shapes and invariants only.

## 6. Weight porting
> Skill: *Build the SDM path*. Remap checkpoint keys or tensors at the loading boundary as needed, and verify that all weights required by supported inference are loaded.
- [x] Write `sdm/models/causilov1_5/ckpt.py::remap_ckpt`, modeled on `sdm/models/tabfm/ckpt.py`. It remaps the original checkpoint **at load time**, as TabFM does; no converted checkpoint is saved or hosted. It renames keys, packs Q/K/V into SDM's fused projection and folds layers where SDM's layout differs.
- [x] Every upstream key is either used or explicitly dropped, and every SDM parameter is filled (strict load).
- [x] Test the remap on a tiny synthetic state dict, like TabFM #595's `test_remap_packs_attention_and_folds_class_bias`.

## 7. Core parity with real weights
> Skill: *Verify and review*. This is **core** parity only. Per the skill, end-to-end parity may be claimed only after the public-path comparison in step 11.
- [x] In the upstream venv, load the original weights, run the core forward on fixed deterministic data that is non-trivial by the step 5 rules (already-preprocessed tensors, so the test isolates the module from preprocessing), and save inputs and outputs to `thirdparty_dev/causilo/refs/`.
- [x] In the SDM venv, load the remapped weights into `_CausiloV1_5`, run the same inputs, and compare. For now this is a local-only script in `thirdparty_dev/causilo/scripts/`, not a pytest test. Whether to turn it into a test that skips when the weights are missing is left for later. Record the tolerances and the dtype/device used.
- [x] Cover each task upstream supports (e.g. classification and regression, if both exist).

## 8. Working order for steps 9–11
> Skill: *Plan reviewable PRs → Working path* before *→ Capabilities*. Get one supported task working through the public path and matching the reference before adding the rest. Zeros, stubs or block-only tests don't count as a working path.
- First pass: one task (the simplest supported one) through steps 9–11, with the recipe steps that task needs.
- Then add capabilities one at a time, each with its own tests and docs: the other tasks, missing values, size limits/batching, remaining recipe details, and the license prompt.

## 9. `ICLModel` wrapper (`sdm/models/causilov1_5/model.py`)
> Skill: *Build the SDM path*. The wrapper owns SDM inputs, outputs and lifecycle. `ICLModel._forward` takes a `TableTensor` (plus related tables when used), unwraps it to a `Tensor` for numerical work, and keeps that tensor's device and dtype.
- [x] Add `CausiloV1_5(ICLModel)` next to `_CausiloV1_5`, following `TabFM` (`sdm/models/tabfm/model.py`) and `KumoTabular` (`sdm/models/kumo/tabular/model.py`).
- [x] Class metadata, set from the step 2 contract: `supported_feature_stypes`, `supported_target_stypes`, `supports_multi_target`, `supports_context_only_columns`, `supports_related_tables`, `paper`, `source`, `release_date`, `parameter_count`, `code_license`, `weights_license` and `metadata`. The docs models table is generated from these (`docs/source/api/models.rst`).
- [x] `__init__(task, pretrained, [accept_license], device)`: one core per task in a `ModuleDict`, built on `meta` when `pretrained=True`, then `_load_from_pretrained` using `download_checkpoint` from `sdm/models/_huggingface.py` and `remap_ckpt` from step 6.
- [x] The checkpoint load path pins the HF revision (skill: *Which revision*).
- [x] Add a license prompt and an `accept_license` flag only if the weights license requires it, as `TabFM._load_from_pretrained` does.
- [x] `_forward`: turn `TableTensor` inputs into core tensors and core outputs back into a `TableTensor`, in the same output order as upstream.
- [x] More than 10 classes: use SDM's `ECOC` (`sdm/models/base/ecoc.py`) as `KumoTabular` does. Predictions above 10 classes then differ from upstream's (see "Port scope" in `CONTRACT.md`).
- [x] Docstring in TabFM's style, using the `docstring` skill: paper citation, pinned upstream revision, weights-license note, `Args`.
- [x] Export it from `sdm/models/causilov1_5/__init__.py`.

## 10. Default recipe (`sdm/models/causilov1_5/recipe.py`)
> Skill: *Build the SDM path*. Compose default recipes from existing public processors. Use a fitted recipe transform only when its state can be learned from permitted data without leakage, and make sure any inverse transform works on the prediction's actual shape. Follow the `recipe-development` skill.
- [x] Compose the existing `sdm.processing` steps in `default_recipe()`, following `sdm/models/tabfm/recipe.py` and `sdm/models/kumo/tabular/recipe.py`.
  - Use `AlignCategories(sort_by="value")` for label and ordinal encoding, `AddCategoryCounts(min_cardinality=50)` for observed counts, and `ToNumerical` for feature codes.
  - Use `DropConstantColumns` for filtering and `Cast` with `Standardize(eps=1e-6)` for the base view's FP64 standardization and FP32 output.
- [x] Complete the feature views and the fixed-count ensemble. Put reusable operations in `sdm.processing` and configure Causilo's assignments in its recipe. Keep the caller's requested estimator count.
  - [x] Add shared arcsinh tail compression.
  - [x] Compose base, robust, and rank views from existing processors.
  - [x] Route views using upstream's schedule for the requested count. Four estimators use two base and two robust views. Eight use four base, two robust, and two rank views.
  - [x] Apply `FlipSign` after view preprocessing, leaving the first estimator unflipped. SDM samples signs independently in the supplied column order. Context and query must use matching column orders. Upstream sorts columns by context values, balances signs and shares them across duplicates. With canonical column order held fixed, swapping the sign sampler changed two of 648 classification labels with unchanged accuracy on breast cancer and iris, and changed diabetes RMSE from 56.27 to 56.13 across three splits per dataset.
  - [x] Apply cyclic class shifts with `ShuffleCategories`, keeping the first member unshifted. Alternate regression target signs with `Choice` and `FlipSign`. SDM aligns class logits and inverts regression target transforms using the fitted member assignments. Sort each member's quantiles before averaging.
  - **Deferred TODO.** Measure the prediction impact of categorical differences on representative tables. The current recipe puts missing and unseen categories in the same `-1` bucket. Upstream uses NaN for missing codes and counts, NaN codes and zero counts for unseen levels, and interpolates both codes and counts for unseen numeric levels between fitted levels.
  - **Deferred TODO.** Measure the prediction impact of rank-Gaussian missing-value handling. Upstream mean-fills missing context values before fitting ranks, scaling, and clipping bounds, then restores NaNs. SDM's `RankGaussian` excludes missing values during fitting and preserves NaNs during transformation.
- [x] Verify context-only fitting. The recipe test checks that adding an extreme query row leaves another query row's features identical and that a context-constant column stays dropped even when it varies in the query.
- [x] Output side: align and average class logits before softmax. Restore regression target units and quantile order, then discard `E // 4` estimator predictions from each tail per query and quantile before averaging.
- [x] Test feature views, missing values, sign flips, outliers, the category-count boundary, and output restoration in `test/models/causilov1_5/test_recipe.py`.

## 11. Public prediction comparison with real weights
> Skill: *Verify and review*. Compare observable SDM predictions through the public path, including checkpoint loading and output order. Quantify prediction and score differences. Test the supported boundaries and edge cases through public behavior.
- [x] [Read the as-is report](public_prediction_report.md) with charts and per-table score and tensor-error matrices. It compares the stock public APIs on CPU FP32 and CUDA with 1, 2, 4, and 8 requested estimators across nine tables, including Digits. SDM's optional CUDA FP16 and BF16 autocast runs are separate from the default results. The [precision-override diagnostic](precision_override_diagnostic.md) documents the earlier controlled arithmetic experiment.
- [x] Run upstream public predictions with the pinned weights on fixed classification and regression tables and save the arrays in [local references](refs/public_comparison/).
- [x] Compare SDM one-shot and cached predictions on the same tables, including class and quantile column order. The score tables include the maximum cache difference after restoring query row order for each run.
  - [Comparison runner](scripts/public_comparison.py), [CPU scores](refs/public_comparison/scores.csv), [CUDA scores](refs/public_comparison_cuda/scores.csv), and [CUDA scores with SDM FP16 autocast](refs/public_comparison_cuda/scores_amp.csv). All runs use the same 70/30 split with seed 0 and ensemble seed 42, with Torch 2.14.0 upstream and Torch 2.15.0 in SDM. Scores are classification accuracy and regression median RMSE. Numerical differences include mean and maximum absolute errors for logits, probabilities, and native quantiles.
  - The primary comparison covers 1, 2, 4, and 8 estimators. CPU inference uses float32. CUDA runs use an NVIDIA L4 with upstream's native mixed precision and SDM's default FP32 path, plus a separate SDM FP16 autocast comparison. The SDM CPU and CUDA generators can produce different ensemble assignments at the same seed.
  - Missing numeric values, missing and unseen categories, and 12-class ECOC are reported separately. Upstream forces one fitted estimator for ECOC, which is compared using probabilities.
- [x] Add public behavior tests in `test/models/causilov1_5/test_model.py` with random weights (`pretrained=False`) and a tiny core config, so they stay fast on CPU. Follow `test/models/tabfm/test_model.py` (which builds `_TabFM` with small `channels` and layer counts) and `test/models/kumo/tabular/test_model.py`. Cover the supported boundaries and edge cases from step 2:
  - output shape, columns and order;
  - classification probabilities sum to 1;
  - fit+predict equals one-shot;
  - missing and non-finite values;
  - constant columns;
  - multiple outputs, auxiliary inputs and size limits, where supported.

## 12. Index: registration, licenses, docs (last)
> Skill: *Plan reviewable PRs → Index (last)*, and *Which revision* for the license entries.
- [x] Register in `sdm/models/__init__.py`: add to `__lazy_modules__`, import the class and add it to `__all__` in the existing order.
- [x] Verify `sdm/models/causilov1_5/LICENSE` and the existing upstream copyright headers against the pinned Causilo source.
- [x] `pyproject.toml`: add the LICENSE to `license-files`.
- [x] `THIRD_PARTY_LICENSES.md`: add a section like the TabFM one, with the source, **pinned SHA**, license terms, weights URL and **pinned revision**, and the weights license.
- [x] `README.md`: add a bullet to the model list (~L48) and a derived-code line (~L120).
- [ ] Optional: architecture images `docs/source/images/causilov1_5_{light,dark}.png` referenced from the docstring, like TabFM.
- [x] Build the docs locally and check the models table row and the API page.
- [ ] Optional, later: benchmark integration in `benchmark/tabular/` (TabFM did this in #743).

## 13. Final checks
> Skill: *Verify and review*. Benchmark performance-sensitive GPU changes with synchronization-aware timing. Before calling the port done, re-check it the way the skill's review step does: the working public slice, reference evidence, leakage boundaries, checkpoint behavior, parity claims, and any machinery the supported path doesn't need.
- [x] Verify CUDA `fit` and `predict` under FP16 and BF16 autocast for classification and regression using the saved [stock public API results](public_prediction_report.md#sdm-one-shot-versus-fitpredict). The cache differences are finite and match the reported maxima. The [recipe replay](recipe_replay_report.md) checks how much of the upstream output difference comes from the recipe.
- [x] Benchmark uncached public regression latency and peak GPU allocation against upstream on the L4. The [speed report](inference_speed_report.md) covers 128 to 98,304 rows at 8 and 64 features, with per-stage CUDA profiling. Earlier classification and regression timings at 1,280 rows differed by at most 1.6% within each implementation. The wide 98,304-row upstream trace shows recomputation, explaining the latency increase alongside a drop in peak allocation.
- [ ] Extend the speed and peak-memory comparison to cached `fit` and `predict` and large-table classification. Separate local uncached regression probes at 64 features completed at 196,608 rows and hit SDM CUDA OOM at 327,680 rows under FP16 autocast.
- [x] Review pass against the skill's *Verify and review* checklist. The pinned checkpoint loader uses strict remapping, fitted preprocessing and ECDF statistics stay on context rows, and the saved public comparisons support the stated accuracy and performance scope.
  - A mixed ensemble can route an empty feature group and a nonempty group to `FlipSign` when `DropConstantColumns` removes every feature from just one member. The empty group reaches `unflatten(-1, (0, -1))`. This is the previously deferred shared-processor edge case.
  - The built source distribution is 102.6 MiB and includes 95 Causilo development files, including historical prediction dumps and traces. Review which references belong in the distributable archive.
  - The [port contract](CONTRACT.md#port-scope) documents the shipped SDM recipe, estimator defaults, and measured prediction agreement with upstream.
- [x] `uv run pre-commit run --all-files` passed all hooks. `uv run pytest test/models/causilov1_5` passed all 82 tests, including CPU and CUDA cases.
- [x] The full `uv run pytest` passed with 2,359 passed and 98 skipped in 5m 46s.
- [x] Review `git diff --stat main` for scope. Shared code changes are limited to Causilo registration, callable routing in `Choice`, and the `asinh` mode in `ClipSigma`, with processor tests. `sdm/nn`, TabFM, and Kumo model code match `main`.
  - Outside the Causilo directories, the branch also updates the README, license metadata, and development configuration in `.pre-commit-config.yaml` and `thirdparty_dev/.gitignore`. Review the development configuration alongside the artifact cleanup above.

## 14. Part 2: upstream performance and precision paths
Steps 0–13 integrate the model as close to the existing SDM code as possible. This part ports upstream's performance paths, each measured against the merged part 1, since they move the code away from existing SDM patterns. Its scope follows from the part 1 benchmark in step 13.
- [ ] Switch to a new branch from `main` once part 1 is merged.
- [ ] CUDA precision parity under autocast, on a GPU. Upstream runs fp16 autocast by itself on CUDA, with float32 islands; SDM leaves autocast to the caller. Measure each difference against upstream and match upstream's precision where it matters:
  - SwiGLU product: float32 upstream ("so it can exceed the FP16 range"), with a bf16 output projection; SDM's `SwiGLU` multiplies in the autocast dtype, so fp16 autocast may overflow to inf/NaN.
  - The row readout already disables autocast around `RowEmbedding.norm` to preserve the float32 input to the ICL stack.
  - Query-scaling bounds and unit-RMS Q/K computed in float32 upstream; head in float32 upstream, in the autocast dtype in SDM. The cell embedding already runs in float32, as upstream.
  - Document the recommended autocast dtype for Causilo (likely bf16 unless the fp16 overflow is fixed).
- [ ] Large-table float32 core parity on CPU (e.g. ~2,000 rows, ~100 columns), extending step 7's small-table check.
- [ ] float64 where upstream uses it: feature encoding and standardization (with its handling of extreme offsets) and the inverse target transform, so tables with large offsets (timestamps, targets around 1e6) keep their precision.
- [x] Sort each estimator's restored regression quantiles before trimming and averaging. The default recipe uses `SortQuantiles`.
- [ ] Query memory: upstream chunks query rows by a memory budget, retries smaller chunks on OOM and can keep outputs on the host. SDM only chunks inside blocks; the row-embedding buffer `[E, R, K + C, D]` grows with all query rows. Consider query chunking or Kumo-style batching helpers (`sdm/models/kumo/tabular/batching.py`) before the full recompute path.
- [ ] Cached K/V on the host: upstream streams one layer to the GPU while the previous one runs, from pinned buffers (`execution/transfers.py`). Compare with SDM's `offload_cache`.
- [ ] Large tables: upstream's memory planning with chunked and recomputed (tiled) inference (`execution/chunks.ChunkRunner`, `RecomputeRunner`).
- [ ] Custom kernel dispatch: upstream's Triton kernels for the shapes where they pay off.
