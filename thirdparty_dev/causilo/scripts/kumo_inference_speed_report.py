"""Render the SDM Causilo versus Kumo benchmark as Markdown and PNGs.

The renderer requires Matplotlib and NumPy.
"""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import NullFormatter

matplotlib.use("Agg")

MODELS = {"causilo": "Causilo v1.5", "kumo_large": "Kumo Tabular Large"}
STAGES = {
    "cell": "Cell embedding",
    "encoder": "Row encoder",
    "row": "Row interaction",
    "column": "Column interaction",
    "icl": "ICL",
}
METRICS = {
    "elapsed": "Wall time (ms)",
    "memory": "Peak allocated VRAM (GiB)",
    **{stage: f"{name} (ms)" for stage, name in STAGES.items()},
}


def _load(
    raw: Path, task: str
) -> tuple[dict[str, Any], dict[tuple[int, int, int], dict[str, Any]]]:
    cases: dict[tuple[int, int, int], dict[str, Any]] = {}
    metadata = None
    for model in MODELS:
        run = json.loads(
            (raw / f"{task}_{model}.json").read_text(encoding="utf-8")
        )
        if run.pop("model") != model or run["task"] != task:
            raise ValueError(
                f"Unexpected model or task in the {model} benchmark"
            )
        for sample in run.pop("samples"):
            cases.setdefault(tuple(sample["size"]), {})[model] = sample
        if metadata is None:
            metadata = run
        elif metadata != run:
            raise ValueError(
                "Run both models with the same benchmark settings"
            )
    if metadata is None or not cases:
        raise ValueError("No benchmark samples")
    return metadata, dict(
        sorted(cases.items(), key=lambda item: sum(item[0][:2]))
    )


def _value(case: dict[str, Any], metric: str) -> float | None:
    if case.get("status") != "ok":
        return None
    if metric == "elapsed":
        return median(case["elapsed_ms"])
    if metric == "memory":
        return case["peak_allocated_bytes"] / 2**30
    values = case.get("stage_ms", {}).get(metric)
    return median(values) if values else None


def _plot(
    cases: dict[tuple[int, int, int], dict[str, Any]],
    widths: list[int],
    metrics: tuple[str, ...],
    destination: Path,
) -> None:
    fig, axes = plt.subplots(
        len(metrics),
        len(widths),
        figsize=(max(6, 4.5 * len(widths)), 2.2 * len(metrics) + 1),
        sharex="col",
        sharey="row",
        squeeze=False,
        layout="constrained",
    )
    for column, width in enumerate(widths):
        axes[0, column].set_title(f"{width:,} input features")
        sized_cases = [
            (sum(size[:2]), pair)
            for size, pair in cases.items()
            if size[2] == width
        ]
        rows = [rows for rows, _ in sized_cases]
        for index, metric in enumerate(metrics):
            axis = axes[index, column]
            axis.set(
                xscale="log", yscale="linear" if metric == "memory" else "log"
            )
            axis.grid(alpha=0.25)
            if column == 0:
                axis.set_ylabel(METRICS[metric])
            for (model, name), color in zip(
                MODELS.items(), ("#be501c", "#1465a3"), strict=True
            ):
                values = [
                    _value(pair.get(model, {}), metric)
                    for _, pair in sized_cases
                ]
                axis.plot(
                    rows,
                    [np.nan if value is None else value for value in values],
                    "-o",
                    color=color,
                    label=name,
                    markersize=4,
                )
        ticks = sorted(set(rows))
        bottom = axes[-1, column]
        bottom.set_xticks(ticks, [f"{tick:,}" for tick in ticks], rotation=40)
        bottom.xaxis.set_minor_formatter(NullFormatter())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncol=2, frameon=False
    )
    fig.supxlabel("Total rows (context + query)")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def _cell(case: dict[str, Any], metric: str) -> str:
    value = _value(case, metric)
    if value is None:
        return (
            "OOM"
            if "oom" in (case.get("status"), case.get("profile_status"))
            else "—"
        )
    if metric == "elapsed" and len(case["elapsed_ms"]) > 1:
        lower, upper = np.percentile(case["elapsed_ms"], (25, 75))
        return f"{value:.3f} [{lower:.3f}, {upper:.3f}]"
    return f"{value:.3f}"


def _ratio(causilo: dict[str, Any], kumo: dict[str, Any], metric: str) -> str:
    numerator = _value(kumo, metric)
    denominator = _value(causilo, metric)
    return (
        f"{numerator / denominator:.2f}x"
        if numerator is not None and denominator
        else "—"
    )


def _render(raw: Path, destination: Path, task: str) -> None:
    metadata, cases = _load(raw, task)
    destination.mkdir(parents=True, exist_ok=True)
    widths = sorted({size[2] for size in cases})
    _plot(
        cases, widths, ("elapsed", "memory"), destination / "whole_model.png"
    )
    _plot(cases, widths, tuple(STAGES), destination / "stages.png")
    lines = [
        "# Kumo Tabular Large and Causilo v1.5 inference speed",
        "",
        f"Uncached {task} on {metadata['gpu']} using the pretrained SDM models, the default recipe for each model, one estimator, and FP16 autocast.",
        "",
        "## Whole model and peak GPU memory",
        "",
        "![End-to-end wall time and peak GPU allocation](whole_model.png)",
        "",
        "Wall time includes preprocessing, data transfers, and output processing. Brackets show the interquartile range. Peak GPU allocation includes loaded weights. Ratios below 1 favor Kumo.",
        "",
        "| Context / query / input features | Causilo (ms) | Kumo (ms) | Kumo ÷ Causilo | Causilo (GiB) | Kumo (GiB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for size, pair in cases.items():
        causilo, kumo = (pair.get(model, {}) for model in MODELS)
        case_label = " / ".join(f"{count:,}" for count in size)
        lines.append(
            f"| {case_label} | {_cell(causilo, 'elapsed')} | {_cell(kumo, 'elapsed')} | {_ratio(causilo, kumo, 'elapsed')} | {_cell(causilo, 'memory')} | {_cell(kumo, 'memory')} |"
        )
    lines.extend(
        [
            "",
            "## CUDA stage timings",
            "",
            "![GPU time by stage](stages.png)",
            "",
            "Stage times sum GPU kernels, copies, and zero fills attributed to the stage in separate CUDA profiler runs. The row encoder includes cell embedding, row and column interaction, and readout. ICL includes the prediction head.",
            "",
        ]
    )
    for width in widths:
        lines.extend(
            [
                "<details>",
                f"<summary>{width:,} input features · GPU time in milliseconds</summary>",
                "",
                "| Context / query | Stage | Causilo (ms) | Kumo (ms) | Kumo ÷ Causilo |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for (context, query, features), pair in cases.items():
            if features != width:
                continue
            causilo, kumo = (pair.get(model, {}) for model in MODELS)
            for stage, title in STAGES.items():
                lines.append(
                    f"| {context:,} / {query:,} | {title} | {_cell(causilo, stage)} | {_cell(kumo, stage)} | {_ratio(causilo, kumo, stage)} |"
                )
        lines.extend(["", "</details>", ""])
    lines.extend(
        [
            "## Measurement",
            "",
            f"- PyTorch {metadata['torch']} with {metadata['threads']} CPU threads. Each case runs {metadata['warmups']} warm-up, {metadata['repeats']} timed, and {metadata['profiles']} profiled calls. CUDA synchronization brackets each timed call.",
            "- Both models receive the same seeded synthetic tables with numerical features and return predictions to the CPU. Kumo uses its released Large configuration, including two KV heads for prediction rows.",
            "- Run `kumo_inference_speed.py` once per model with the same output directory, then pass that directory and a report destination to `kumo_inference_speed_report.py`. Use `--size CONTEXT QUERY FEATURES` to select individual cases.",
        ]
    )
    if 500 in widths:
        lines.append(
            "- At 500 input features, both models process all 500 columns with one estimator. This is the column limit of Kumo's default recipe per estimator."
        )
    for size, pair in cases.items():
        for model, case in pair.items():
            if count := case.get("nonfinite_outputs", 0):
                lines.append(
                    f"- {MODELS[model]} at {size[0]:,} context rows, {size[1]:,} query rows, and {size[2]:,} features produced up to {count:,} non-finite output values per call."
                )
    (destination / "kumo_inference_speed_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--task",
        choices=("classification", "regression"),
        default="regression",
    )
    args = parser.parse_args()
    _render(args.raw, args.output, args.task)
