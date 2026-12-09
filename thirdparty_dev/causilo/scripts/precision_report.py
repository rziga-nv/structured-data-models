"""Render the fixed-table precision comparison as Markdown and PNG charts."""

# ruff: noqa: E501

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import colors
from matplotlib import pyplot as plt
from public_comparison import (
    CASES,
    ESTIMATOR_COUNTS,
    PRIMARY_CASES,
    ROOT,
    STOCK_CASES,
    stock_cases,
)
from scipy.special import softmax

matplotlib.use("Agg")

NAMES = {
    "breast_cancer": "Breast cancer",
    "iris": "Iris",
    "diabetes": "Diabetes",
    "friedman1": "Friedman1",
    "friedman1_missing": "Friedman1 with NaNs",
    "categorical_clean": "Categorical clean",
    "categorical_missing": "Categorical missing and unseen",
    "ecoc_12": "12-class ECOC",
    "digits": "Digits",
}

SDM_PRECISION = {
    "default": "FP32",
    "fp16": "FP16 autocast",
    "bf16": "BF16 autocast",
}


def _configurations(*, stock: bool) -> tuple[tuple[str, str, int], ...]:
    cpu_counts = ESTIMATOR_COUNTS if stock else (1,)
    return (
        *(("cpu", "fp32", count) for count in cpu_counts),
        *(
            ("cuda", mode, count)
            for mode in ("fp32", "fp16", "bf16")
            for count in ESTIMATOR_COUNTS
        ),
    )


@dataclass(frozen=True)
class Comparison:
    """Scores and paired error measurements for one benchmark configuration."""

    name: str
    device: str
    mode: str
    count: int
    upstream_count: int
    sdm_count: int
    upstream_score: float
    sdm_score: float
    score_loss: float
    changed: int | None
    prob_max: float | None
    prob_example: tuple[int, str, float, float] | None
    mae: float
    p95: float
    maximum: float
    maximum_relative: float
    relative_l2: float
    invalid: int
    worst_row: int
    worst_column: str
    upstream_at_worst: float
    sdm_at_worst: float
    upstream_mean_rmse: float | None
    cached_max: float | None


def _relative_l2(upstream: np.ndarray, sdm: np.ndarray) -> float:
    denominator = np.linalg.norm(upstream)
    return (
        float(np.linalg.norm(sdm - upstream) / denominator * 100)
        if denominator
        else np.nan
    )


def _compare(
    name: str,
    device: str,
    mode: str,
    count: int,
    upstream: dict[str, np.ndarray],
    sdm: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
    *,
    stock: bool = False,
) -> Comparison:
    key = f"{name}_{count}"
    up = upstream[f"{key}_values"].astype(np.float64)
    own = sdm[f"{key}_values"].astype(np.float64)
    columns = upstream[f"{key}_columns"]
    np.testing.assert_array_equal(columns, sdm[f"{key}_columns"])
    y = data[f"{name}_y_query"]
    assert up.shape == own.shape == (len(y), len(columns))
    mask = np.isfinite(up) & np.isfinite(own)
    invalid = int(mask.size - mask.sum())
    absolute = np.abs(up - own)
    worst = np.unravel_index(
        np.nanargmax(np.where(mask, absolute, np.nan)), up.shape
    )
    classification = STOCK_CASES[name][0] == "classification"
    prob_max = changed = None
    prob_example = None
    if invalid:
        up_score = own_score = loss = np.nan
    elif classification:
        up_labels = columns[up.argmax(-1)].astype(y.dtype)
        own_labels = columns[own.argmax(-1)].astype(y.dtype)
        up_score = float((up_labels == y).mean() * 100)
        own_score = float((own_labels == y).mean() * 100)
        loss = up_score - own_score
        changed = int((up_labels != own_labels).sum())
        up_prob, own_prob = (
            (up, own)
            if stock or name == "ecoc_12"
            else (softmax(up, axis=-1), softmax(own, axis=-1))
        )
        prob_diff = np.abs(up_prob - own_prob)
        prob_index = np.unravel_index(prob_diff.argmax(), prob_diff.shape)
        prob_max = float(prob_diff[prob_index] * 100)
        prob_example = (
            int(data[f"{name}_query_rows"][prob_index[0]]),
            str(columns[prob_index[1]]),
            float(up_prob[prob_index] * 100),
            float(own_prob[prob_index] * 100),
        )
    else:
        up_score, own_score = (
            float(np.sqrt(((values[:, 499] - y) ** 2).mean()))
            for values in (up, own)
        )
        loss = (own_score / up_score - 1) * 100
    mean_key = f"{key}_default_mean"
    cached_key = f"{key}_cached_max"
    abs_error = absolute[mask]
    reference = up[mask]
    with np.errstate(divide="ignore"):
        relative = np.divide(
            abs_error,
            np.abs(reference),
            out=np.zeros_like(abs_error),
            where=abs_error != 0,
        )
    return Comparison(
        name,
        device,
        mode,
        count,
        int(upstream[f"{key}_effective"]),
        int(sdm[f"{key}_effective"]),
        up_score,
        own_score,
        loss,
        changed,
        prob_max,
        prob_example,
        float(abs_error.mean()),
        float(np.quantile(abs_error, 0.95)),
        float(absolute[worst]),
        float(relative.max() * 100),
        _relative_l2(reference, own[mask]),
        invalid,
        int(data[f"{name}_query_rows"][worst[0]]),
        str(columns[worst[1]]),
        float(up[worst]),
        float(own[worst]),
        float(np.sqrt(((upstream[mean_key] - y) ** 2).mean()))
        if mean_key in upstream
        else None,
        float(sdm[cached_key]) if cached_key in sdm else None,
    )


def _fmt(value: float) -> str:
    return f"{value:.3g}" if np.isfinite(value) else "unavailable"


def _fmt_relative_max(value: float) -> str:
    return "∞" if np.isinf(value) else f"{_fmt(value)}%"


def _estimator_counts(row: Comparison, *, show_effective: bool) -> str:
    counts = f"{row.count} |"
    if show_effective:
        counts += f" {row.upstream_count}/{row.sdm_count} |"
    return counts


def _score(row: Comparison) -> str:
    if not np.isfinite(row.upstream_score):
        return "unavailable"
    if STOCK_CASES[row.name][0] == "classification":
        return f"{row.upstream_score:.2f}% → {row.sdm_score:.2f}%"
    return f"{row.upstream_score:.4f} → {row.sdm_score:.4f}"


def _matrix(
    rows: dict[str, list[Comparison]], names: list[str], field: str
) -> np.ndarray:
    return np.array(
        [[getattr(row, field) for row in rows[name]] for name in names]
    )


def _heatmap(
    ax,
    matrix: np.ndarray,
    names: list[str],
    cmap: str,
    norm,
    title: str,
    *,
    stock: bool = False,
    replay: bool = False,
):
    configs = _configurations(stock=stock)
    image = ax.imshow(matrix, aspect="auto", cmap=cmap, norm=norm)
    ax.set_yticks(range(len(names)), [NAMES[name] for name in names])
    ax.set_xticks(range(len(configs)), [str(count) for _, _, count in configs])
    ax.set_xlabel("Requested estimators")
    ax.set_title(title, loc="left", pad=37, fontweight="bold")
    labels = (
        "CPU FP32",
        "CUDA SDM FP32"
        if replay
        else "CUDA default"
        if stock
        else "CUDA FP32",
        "CUDA SDM FP16 autocast" if stock else "CUDA FP16",
        "CUDA SDM BF16 autocast" if stock else "CUDA BF16",
    )
    start = 0
    for label, (_, group) in zip(
        labels, groupby(configs, key=lambda run: run[:2]), strict=True
    ):
        size = sum(1 for _ in group)
        if start:
            ax.axvline(start - 0.5, color="white", linewidth=2)
        ax.text(
            start + (size - 1) / 2,
            1.035,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=9,
        )
        start += size
    for (y, x), value in np.ndenumerate(matrix):
        red, green, blue, _ = image.cmap(norm(value))
        brightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        ax.text(
            x,
            y,
            _fmt(value),
            ha="center",
            va="center",
            fontsize=8,
            color="black" if brightness > 0.55 else "white",
        )
    return image


def _plots(
    rows: dict[str, list[Comparison]],
    folder: Path,
    *,
    stock: bool = False,
    replay: bool = False,
) -> None:
    relative = _matrix(rows, list(rows), "relative_l2")
    low = max(float(relative[relative > 0].min()), 1e-5)
    high = float(np.nanmax(relative))
    width = 16 if stock else 14
    fig, ax = plt.subplots(figsize=(width, 5.1), layout="constrained")
    image = _heatmap(
        ax,
        relative,
        list(rows),
        "viridis",
        colors.LogNorm(low, high, clip=True),
        "Relative L2 error in raw outputs (%)",
        stock=stock,
        replay=replay,
    )
    fig.colorbar(image, ax=ax, label="Percent, log scale")
    fig.savefig(folder / "relative_error.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(
        2, 1, figsize=(width, 7.7), height_ratios=(5, 3), layout="constrained"
    )
    for ax, task, title, unit in (
        (
            axes[0],
            "classification",
            "Classification accuracy loss",
            "percentage points",
        ),
        (axes[1], "regression", "Regression RMSE increase", "percent"),
    ):
        names = [name for name in rows if STOCK_CASES[name][0] == task]
        matrix = _matrix(rows, names, "score_loss")
        bound = max(float(np.nanmax(np.abs(matrix))), 0.01)
        image = _heatmap(
            ax,
            matrix,
            names,
            "RdBu_r",
            colors.Normalize(-bound, bound),
            title,
            stock=stock,
            replay=replay,
        )
        fig.colorbar(image, ax=ax, label=unit)
    fig.savefig(folder / "score_changes.png", dpi=150)
    plt.close(fig)


def _replay_summary(rows: dict[str, list[Comparison]]) -> list[str]:
    lines = [
        f"Each row summarizes {len(rows)} tables at four requested estimator counts. Label changes are summed across configurations. Other columns show the largest difference in either direction. Raw max absolute uses the corresponding table's output units.",
        "",
        "| SDM setting | Label changes | Accuracy change (pp) | Median RMSE change | Probability shift (pp) | Raw max absolute | Raw max relative | Raw relative L2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for device, mode in (
        ("cpu", "default"),
        ("cuda", "default"),
        ("cuda", "fp16"),
        ("cuda", "bf16"),
    ):
        outcomes = [
            row
            for table in rows.values()
            for row in table
            if row.device == device and row.mode == mode
        ]
        classification = [row for row in outcomes if row.changed is not None]
        regression = [row for row in outcomes if row.changed is None]
        changed = sum(row.changed or 0 for row in classification)
        accuracy = max(abs(row.score_loss) for row in classification)
        rmse = max(abs(row.score_loss) for row in regression)
        prob = max(row.prob_max or 0 for row in classification)
        absolute_max = max(row.maximum for row in outcomes)
        relative = max(row.relative_l2 for row in outcomes)
        relative_max = max(row.maximum_relative for row in outcomes)
        setting = f"{device.upper()} {SDM_PRECISION[mode]}"
        lines.append(
            f"| {setting} | {changed} | {_fmt(accuracy)} | {_fmt(rmse)}% | {_fmt(prob)} | {_fmt(absolute_max)} | {_fmt_relative_max(relative_max)} | {_fmt(relative)}% |"
        )
    return lines


def _summary(
    rows: dict[str, list[Comparison]], *, stock: bool = False
) -> list[str]:
    comparable = set(rows) - {"categorical_missing", "ecoc_12"}
    single_fp32 = max(
        row.relative_l2
        for name in comparable
        for row in rows[name]
        if row.count == 1
        and (row.device == "cpu" if stock else row.mode == "fp32")
    )
    baseline = "CPU" if stock else "CPU or CUDA"
    lines = [
        f"- **Single-estimator FP32.** The highest relative L2 error across {len(comparable)} tables was {_fmt(single_fp32)}% on {baseline}. The missing-category and ECOC tables show {_fmt(rows['categorical_missing'][0].relative_l2)}% and {_fmt(rows['ecoc_12'][0].relative_l2)}% raw error on CPU FP32.",
    ]
    primary = tuple(
        name for name in rows if name in PRIMARY_CASES or name == "digits"
    )
    groups = [
        ("Primary CUDA tables", primary, "cuda"),
        (
            "CUDA missing-value and ECOC probes",
            tuple(name for name in rows if name not in primary),
            "cuda",
        ),
    ]
    if stock:
        groups.insert(0, ("Primary CPU tables", primary, "cpu"))
    for label, names, device in groups:
        outcomes = [
            row
            for name in names
            for row in rows[name]
            if row.device == device and (not stock or row.mode == "default")
        ]
        classification = [
            row
            for row in outcomes
            if STOCK_CASES[row.name][0] == "classification"
        ]
        regression = [
            row for row in outcomes if STOCK_CASES[row.name][0] == "regression"
        ]
        worst_class = max(classification, key=lambda row: row.score_loss)
        worst_reg = max(regression, key=lambda row: row.score_loss)
        worst_prob = max(classification, key=lambda row: row.prob_max or 0)
        worst_raw = max(outcomes, key=lambda row: row.relative_l2)

        def where(row: Comparison) -> str:
            return (
                f"{NAMES[row.name]}, {row.mode.upper()}, {row.count} requested"
            )

        assert worst_prob.prob_example is not None
        source_row, column, up_prob, own_prob = worst_prob.prob_example
        lines.extend(
            [
                f"- **{label}.** Largest accuracy loss {_fmt(worst_class.score_loss)} percentage points ({where(worst_class)}, {_score(worst_class)}). Largest RMSE increase {_fmt(worst_reg.score_loss)}% ({where(worst_reg)}, {_score(worst_reg)}).",
                f"- **{label}, numerical differences.** Largest probability shift {_fmt(worst_prob.prob_max)} percentage points ({where(worst_prob)}, source row {source_row}, class `{column}`, {up_prob:.2f}% → {own_prob:.2f}%). Highest raw relative L2 error {_fmt(worst_raw.relative_l2)}% ({where(worst_raw)}).",
            ]
        )
    return lines


def _stock_notes(
    rows: dict[str, list[Comparison]], *, replay: bool = False
) -> list[str]:
    lines = [
        "## Public APIs and metric definitions",
        "",
        "- One standalone recipe composes feature encoding, column canonicalization, view normalization, sign flips, target transforms, and output reduction. The same processors fit the context of every table. Preserve the original numerical values when constructing the input `TableTensor`, since rounding before the recipe changes the input being compared. [Standalone recipe and processors](scripts/upstream_recipe.py)"
        if replay
        else '- Upstream uses `CausiloClassifier.predict_proba()` for classification and `CausiloRegressor.predict(output_type="raw")` for quantile comparison. SDM uses `CausiloV1_5` with its default recipe. These calls return the probability and 999-quantile tensors compared here.',
        "- Regression RMSE uses the median prediction (`q500`) for both models."
        if replay
        else "- Upstream's default regression `predict()` returns a scalar mean. SDM returns a quantile table, so there is no default SDM scalar to compare directly. The two median RMSE columns score q500 for both systems. The upstream mean RMSE column separately reports the upstream default scalar score.",
        "- The pinned upstream CUDA runtime hard-codes FP16 autocast around the neural stages after feature embedding. The feature embedding and prediction head explicitly run in FP32. On the L4, feed-forward layers use BF16 output projections and cast the result back to FP32."
        if replay
        else "- CUDA uses upstream's built-in mixed precision throughout. SDM default runs without caller autocast. The FP16 and BF16 columns apply ordinary PyTorch autocast around SDM only. Both models choose their own kernels. The optional modes reuse the same upstream results.",
        "- Both runs use the same pinned weights. Torch is 2.14.0 upstream and 2.15.0 in SDM. SDM uses its default estimator batching and both models use their own execution paths."
        if replay
        else "- Upstream reads the local weights through its public `checkpoint_path`. SDM resolves the same files from a standard offline Hugging Face cache. Torch is 2.14.0 upstream and 2.15.0 in SDM. Both use their shipped preprocessing and ensemble assignments. ECOC uses one fitted upstream estimator for every requested count.",
        "- Raw MAE, P95 abs, and max abs aggregate absolute errors across all query rows and output columns. Relative L2 is `100 * norm(SDM - upstream) / norm(upstream)`. Classification raw errors use probabilities on a 0-to-1 scale. The max probability shift column expresses the same maximum in percentage points.",
        *(
            [
                "- Max relative is the largest `100 * abs(SDM - upstream) / abs(upstream)` across all query rows and output columns. Equal zeros contribute zero. A nonzero SDM value paired with an upstream zero contributes infinity. Small upstream values can yield large relative differences."
            ]
            if replay
            else []
        ),
        "",
        "### SDM one-shot versus fit/predict",
        "",
        "Maximum absolute output difference between the two SDM public call paths, on the same query order.",
        "",
        "| SDM setting | Probabilities | Quantiles |",
        "|---|---:|---:|",
    ]
    for device, mode in (
        ("cpu", "default"),
        ("cuda", "default"),
        ("cuda", "fp16"),
        ("cuda", "bf16"),
    ):
        maxima = []
        for task in ("classification", "regression"):
            maxima.append(
                max(
                    row.cached_max
                    for name in rows
                    if STOCK_CASES[name][0] == task
                    for row in rows[name]
                    if row.device == device
                    and row.mode == mode
                    and row.cached_max is not None
                )
            )
        precision = SDM_PRECISION[mode] if replay else mode.upper()
        lines.append(
            f"| {device.upper()} {precision} | {_fmt(maxima[0])} | {_fmt(maxima[1])} |"
        )
    lines.append("")
    return lines


def _report(
    raw: Path,
    inputs: Path,
    destination: Path,
    *,
    stock: bool = False,
    replay: bool = False,
    upstream_raw: Path | None = None,
) -> None:
    stock = stock or replay
    show_upstream_mean = stock and not replay
    destination.mkdir(parents=True, exist_ok=True)
    with np.load(inputs) as archive:
        data = dict(archive)
    if upstream_raw is None:
        upstream_raw = ROOT / "refs/public_as_is_comparison" if replay else raw
    cases = stock_cases(data) if stock else CASES
    rows = {name: [] for name in cases if not replay or name != "ecoc_12"}
    configs = _configurations(stock=stock)
    for device, mode, count in configs:
        sdm_mode = "default" if stock and mode == "fp32" else mode
        upstream_mode = "default" if stock else mode
        with (
            np.load(
                upstream_raw / f"upstream_{device}_{upstream_mode}.npz"
            ) as upstream,
            np.load(raw / f"sdm_{device}_{sdm_mode}.npz") as sdm,
        ):
            for name in rows:
                rows[name].append(
                    _compare(
                        name,
                        device,
                        sdm_mode,
                        count,
                        upstream,
                        sdm,
                        data,
                        stock=stock,
                    )
                )
    show_effective = not replay or any(
        row.count != row.upstream_count or row.count != row.sdm_count
        for comparisons in rows.values()
        for row in comparisons
    )
    estimator_columns = (
        "E requested | E up/SDM |" if show_effective else "Estimators |"
    )
    _plots(rows, destination, stock=stock, replay=replay)
    chart_dir = destination.resolve().relative_to(ROOT).as_posix()
    lines = [
        "# Causilo v1.5 recipe-only comparison"
        if replay
        else "# Causilo v1.5 as-is prediction comparison"
        if stock
        else "# Causilo v1.5 precision-override diagnostic",
        "",
        "Upstream (`9507adc`) and SDM (`d5e88bb`) ran the same fixed 70/30 splits using split seed 0, the pinned weights and ensemble seed 42.",
        "",
        *(
            [
                f"Digits uses all {len(data['digits_y_train']) + len(data['digits_y_query']):,} rows, with {len(data['digits_y_train']):,} context rows, {len(data['digits_y_query']):,} query rows, and {data['digits_x_train'].shape[-1]} input features. The split is stratified by digit. The original tables use their saved predictions. Digits CPU runs used six threads for the stock models and four for SDM with the replayed recipe. [scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)",
                "",
            ]
            if "digits" in rows
            else []
        ),
        f"The only change to the SDM model call is the `recipe=` argument. The same standalone recipe matched upstream's transformed context, query and targets exactly, and produced the same outputs from identical synthetic head tensors. These checks passed on CPU and CUDA for all {len(rows) * len(ESTIMATOR_COUNTS)} benchmark combinations and two additional tables, one with high-cardinality and unseen categories and one that exercises the estimator cap. The 12-class ECOC table is outside this comparison because the models execute different ECOC subproblems.\n\nBoth models run in FP32 on CPU. On the NVIDIA L4, upstream Causilo hard-codes FP16 autocast with explicit FP32 paths and BF16 feed-forward output projections. For each table and estimator count, SDM runs in FP32 without autocast, FP16 autocast, and BF16 autocast against those same upstream CUDA predictions. Both CPU and CUDA test 1, 2, 4 and 8 estimators."
        if replay
        else "The main comparison uses the stock public APIs and their default inference policies. No model code, inference kernels, checkpoint loader, or recipe was patched. Both CPU FP32 and CUDA on an NVIDIA L4 test 1, 2, 4 and 8 requested estimators. The SDM FP16 and BF16 columns are separate, opt-in PyTorch autocast runs against the same stock upstream CUDA baseline."
        if stock
        else "CPU uses one FP32 estimator. CUDA tests 1, 2, 4 and 8 requested estimators in FP32, FP16 autocast and BF16 autocast on an NVIDIA L4, using the benchmark-only controls described below.",
        "",
        "## What the results show",
        "",
        *(_replay_summary(rows) if replay else _summary(rows, stock=stock)),
        "",
        "Raw errors measure public probabilities and quantiles after the recipe's output transformation."
        if replay
        else "Score changes measure the held-out task result. The raw-error tables show the output differences a caller would see, including probability shifts on rows where the predicted label stays the same. The headline CPU and CUDA numbers above use default inference on both sides."
        if stock
        else "The primary tables show similar task scores on these splits. A probability shift of 26 percentage points can change a threshold-based decision even when the winning class stays the same. For raw tensor equivalence, the multi-estimator FP32 runs already show a gap that persists across the autocast modes.",
        "",
        f"![Raw-output relative L2 error]({chart_dir}/relative_error.png)",
        "",
        f"![Accuracy loss and median RMSE increase]({chart_dir}/score_changes.png)",
        "",
        "Positive values in the score chart mean worse SDM scores. Classification uses percentage points; regression uses relative percent change in RMSE. The two panels have separate color scales.",
        "",
        "## CPU FP32 · per-table results"
        if stock
        else "## CPU FP32 · one estimator",
        "",
        "Classification scores are accuracy. Regression scores are RMSE of the median prediction, in the original target units.",
        "",
        f"| Table | {estimator_columns} Score, upstream → SDM | Changed labels | Raw MAE | Raw P95 abs | Raw max abs |"
        + (" Raw max relative |" if replay else "")
        + " Raw rel L2 |"
        + (" Upstream default mean RMSE |" if show_upstream_mean else ""),
        "|---|---:|---:|---:|---:|---:|---:|---:|"
        + ("---:|" if show_effective else "")
        + ("---:|" if replay else "")
        + ("---:|" if show_upstream_mean else ""),
    ]
    for name, comparisons in rows.items():
        for row in comparisons:
            if row.device != "cpu":
                continue
            changed = row.changed if row.changed is not None else "—"
            lines.append(
                f"| {NAMES[name]} | {_estimator_counts(row, show_effective=show_effective)} {_score(row)} | {changed} | {_fmt(row.mae)} | {_fmt(row.p95)} | {_fmt(row.maximum)} |"
                + (
                    f" {_fmt_relative_max(row.maximum_relative)} |"
                    if replay
                    else ""
                )
                + f" {_fmt(row.relative_l2)}% |"
                + (
                    f" {_fmt(row.upstream_mean_rmse)} |"
                    if show_upstream_mean
                    and row.upstream_mean_rmse is not None
                    else (" — |" if show_upstream_mean else "")
                )
            )

    lines.extend(["", "## CUDA · per-table results", ""])
    mode_label = "SDM mode" if replay else "Mode"
    for name, comparisons in rows.items():
        classification = STOCK_CASES[name][0] == "classification"
        unit = "accuracy" if classification else "median RMSE"
        loss_unit = "pp" if classification else "%"
        kind = (
            "probabilities"
            if classification and (stock or name == "ecoc_12")
            else "logits"
            if classification
            else "999 native quantiles"
        )
        lines.extend(
            [
                f"### {NAMES[name]}",
                "",
                f"{len(data[f'{name}_y_train']):,} context rows, {len(data[f'{name}_y_query']):,} query rows, and {data[f'{name}_x_train'].shape[-1]} input features. Raw output is {kind}.",
                "",
                f"| {mode_label} | {estimator_columns} {unit}, upstream → SDM | Score loss ({loss_unit}) | "
                + (
                    "Changed labels | Max Δprob (pp) | "
                    if classification
                    else ""
                )
                + "Raw MAE | P95 abs | Max abs |"
                + (" Max relative |" if replay else "")
                + " Rel L2 |"
                + (
                    " Upstream default mean RMSE |"
                    if show_upstream_mean and not classification
                    else ""
                ),
                "|---|---:|---:|"
                + ("---:|" if show_effective else "")
                + ("---:|---:|" if classification else "")
                + "---:|---:|---:|---:|---:|"
                + ("---:|" if replay else "")
                + (
                    "---:|"
                    if show_upstream_mean and not classification
                    else ""
                ),
            ]
        )
        cuda_rows = [row for row in comparisons if row.device == "cuda"]
        for row in cuda_rows:
            precision = SDM_PRECISION[row.mode] if replay else row.mode.upper()
            classification_metrics = (
                f"{row.changed} | {_fmt(row.prob_max)} | "
                if classification and row.changed is not None
                else ("unavailable | unavailable | " if classification else "")
            )
            lines.append(
                f"| {precision} | {_estimator_counts(row, show_effective=show_effective)} {_score(row)} | {_fmt(row.score_loss)} | "
                + classification_metrics
                + f"{_fmt(row.mae)} | {_fmt(row.p95)} | {_fmt(row.maximum)} |"
                + (
                    f" {_fmt_relative_max(row.maximum_relative)} |"
                    if replay
                    else ""
                )
                + f" {_fmt(row.relative_l2)}% |"
                + (
                    f" {_fmt(row.upstream_mean_rmse)} |"
                    if show_upstream_mean
                    and row.upstream_mean_rmse is not None
                    else ""
                )
            )
        worst = max(cuda_rows, key=lambda row: row.maximum)
        precision = SDM_PRECISION[worst.mode] if replay else worst.mode.upper()
        lines.extend(
            [
                "",
                f"Largest raw absolute difference was **{_fmt(worst.maximum)}** at {precision} with {worst.count} requested estimators, original source row {worst.worst_row}, column `{worst.worst_column}`. Upstream {_fmt(worst.upstream_at_worst)} → SDM {_fmt(worst.sdm_at_worst)}.",
                "",
            ]
        )

    if stock:
        lines.extend(_stock_notes(rows, replay=replay))
    else:
        lines.extend(
            [
                "## Controls and metric definitions",
                "",
                "- Both implementations use checkpoint FP32 weights. FP32 runs disable autocast and TF32. Mixed runs set the named PyTorch autocast dtype on each side. Both select PyTorch math SDPA and disable reduced-precision GEMM accumulation and the benchmarked custom Triton paths. Torch is 2.14.0 upstream and 2.15.0 in SDM.",
                "- The upstream benchmark overrides the inference wrapper and optimized-kernel switches in its Python process. It disables the forced BF16 feed-forward projection and leaves the upstream FP32 feature embedding and head in place. The upstream FP16 feed-forward fallback uses FP32 for its product and output projection. SDM keeps its own explicit precision islands. These are matched autocast settings with architecture-specific casts.",
                "- One-estimator Iris spot check on CUDA. Every `F.linear` result was FP32 in the FP32 setting for both implementations. Under FP16 autocast, upstream emitted 457 FP16 and 52 FP32 linear results, and SDM emitted 506 FP16 results. Under BF16 autocast, upstream emitted 505 BF16 and four FP32 results, and SDM emitted 506 BF16 results. This spot check covers linear projections.",
                "- Upstream and SDM keep their public preprocessing and ensemble schedules. Equal seeds reproduce the masks and shifts within each implementation. Ensemble differences, preprocessing, and arithmetic can all contribute to a raw output difference. ECOC uses one actual upstream estimator in every requested setting and its public comparison uses probabilities.",
                "- Accuracy uses the class with highest score. Max Δprob is the largest absolute change in any class probability, after softmax for native classification. Regression scores use RMSE at q500, in the original target units. Squaring RMSE gives MSE.",
                "- Raw MAE, P95 abs, and max abs aggregate elementwise absolute differences across all query rows and output columns. Relative L2 is `100 * norm(SDM - upstream) / norm(upstream)`, with upstream as the reference. Logits are compared directly. Differences in overall logit offset can affect raw errors even when probabilities are close.",
                "",
            ]
        )
    invalid = sum(
        row.invalid for comparisons in rows.values() for row in comparisons
    )
    lines.extend(
        [
            f"Checked all {len(configs) * len(rows)} configurations for shape, ordered columns and finite values. Non-finite output positions observed across paired arrays: {invalid}.",
            "",
        ]
    )
    stock_path = ROOT / "refs/public_comparison_cuda/upstream.npz"
    if not stock and stock_path.exists():
        lines.extend(
            [
                "## Appendix · effect of the override on upstream itself",
                "",
                "Stock upstream CUDA versus the controlled upstream FP16 run on the same tables. These relative L2 errors quantify how much the upstream override changes its own raw outputs.",
                "",
                "| Primary table | 1 | 2 | 4 | 8 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        with (
            np.load(stock_path) as stock,
            np.load(raw / "upstream_cuda_fp16.npz") as controlled,
        ):
            for name, (task, counts) in PRIMARY_CASES.items():
                suffix = "raw" if task == "classification" else "values"
                errors = []
                for count in counts:
                    key = f"{name}_{count}"
                    ref = stock[f"{key}_{suffix}"].astype(np.float64)
                    own = controlled[f"{key}_values"].astype(np.float64)
                    errors.append(f"{_fmt(_relative_l2(ref, own))}%")
                lines.append(f"| {NAMES[name]} | " + " | ".join(errors) + " |")
        lines.append("")
    runner = "stock_comparison.py" if stock else "precision_comparison.py"
    frozen_inputs = "inputs_with_digits.npz" if "digits" in rows else "inputs.npz"
    evidence = (
        f"From the Causilo directory, run `python scripts/recipe_replay.py <device> <inputs> <scratch>` for CPU and CUDA. Render with `python scripts/recipe_replay_report.py <scratch> <inputs> refs/recipe_only --upstream-raw <stock-scratch>`, using the stock upstream archives for the same inputs. [Frozen inputs](refs/public_comparison/{frozen_inputs}) · [Stock runner](scripts/stock_comparison.py)"
        if replay
        else f"From the Causilo directory, run `python scripts/stock_comparison.py <implementation> <device> <inputs> <scratch>` for both implementations and devices. Render with `python scripts/precision_report.py <scratch> <inputs> refs/public_as_is_comparison --stock`. [Frozen inputs](refs/public_comparison/{frozen_inputs}) · [Archived original runs](refs/public_as_is_comparison/)"
        if "digits" in rows
        else f"[Raw predictions for all configurations]({chart_dir}/). The common inputs are in [inputs.npz](refs/public_comparison/inputs.npz). The comparison and reporting code live in [{runner}](scripts/{runner}) and [precision_report.py](scripts/precision_report.py)."
    )
    lines.extend(
        [
            evidence,
            "",
        ]
    )
    filename = (
        "recipe_replay_report.md"
        if replay
        else "public_prediction_report.md"
        if stock
        else "precision_override_diagnostic.md"
    )
    (ROOT / filename).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--stock", action="store_true")
    args = parser.parse_args()
    _report(args.raw, args.inputs, args.destination, stock=args.stock)
