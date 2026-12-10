"""Render the shared CUDA benchmark grid as a Markdown report and figures."""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from inference_speed import FEATURE_COUNTS, ROW_COUNTS, SIZES
from matplotlib import pyplot as plt
from matplotlib.ticker import NullFormatter
from public_comparison import ROOT

matplotlib.use("Agg")

IMPLEMENTATIONS = {
    "upstream": "Upstream CUDA",
    "sdm_fp16": "SDM FP16 autocast",
}
STAGES = {
    "elapsed": "Whole model",
    "cell": "Cell embedding",
    "encoder": "Row encoder",
    "row": "Row interaction",
    "column": "Column interaction",
    "icl": "ICL",
    "swiglu": "SwiGLU",
}
COLORS = ("#1465a3", "#be501c")


def _load(
    raw: Path,
) -> tuple[dict[str, Any], dict[tuple[int, int], dict[str, Any]]]:
    runs = {}
    metadata = {}
    repeats_by_rows = {}
    for size in SIZES:
        context, query, width = size
        rows = context + query
        folder = raw / f"{rows}_{width}"
        paired = {}
        for key in IMPLEMENTATIONS:
            run = json.loads(
                (folder / f"{key}.json").read_text(encoding="utf-8")
            )
            (sample,) = run.pop("samples")
            assert tuple(sample["size"]) == size
            assert sample["task"] == "regression"
            assert all(
                sample["stage_ms"][stage]
                for stage in STAGES
                if stage != "elapsed"
            )
            observed = {
                **run,
                "profiles": len(sample["stage_ms"]["cell"]),
            }
            assert observed == metadata.setdefault(key, observed)
            repeats = len(sample["elapsed_ms"])
            assert repeats == repeats_by_rows.setdefault(rows, repeats)
            paired[key] = sample
        runs[width, rows] = paired
    upstream, sdm = metadata.values()
    assert {k: v for k, v in upstream.items() if k != "torch"} == {
        k: v for k, v in sdm.items() if k != "torch"
    }
    return {
        **upstream,
        "torch_sdm": sdm["torch"],
        "repeats_by_rows": repeats_by_rows,
    }, runs


def _median(sample: dict[str, Any], stage: str) -> float:
    values = (
        sample["elapsed_ms"]
        if stage == "elapsed"
        else sample["stage_ms"][stage]
    )
    return float(np.median(values))


def _plot_lines(
    runs: dict[tuple[int, int], dict[str, Any]],
    charts: Path,
) -> None:
    for filename, stages in (
        ("cuda_runtime_by_rows.png", ("elapsed",)),
        ("cuda_vram_by_rows.png", ("vram",)),
        ("cuda_stage_runtime_by_rows.png", tuple(STAGES)[1:]),
    ):
        fig, axes = plt.subplots(
            len(stages),
            len(FEATURE_COUNTS),
            figsize=(10.5, 1.5 * len(stages) + 1.35),
            layout="constrained",
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        for column, width in enumerate(FEATURE_COUNTS):
            axes[0, column].set_title(f"{width} features")
            for index, stage in enumerate(stages):
                axis = axes[index, column]
                axis.set(
                    xscale="log", yscale="linear" if stage == "vram" else "log"
                )
                axis.grid(color="#d9dfe5", linewidth=0.7)
                if column == 0:
                    if stage == "vram":
                        axis.set_ylabel("Peak allocated VRAM (GiB)")
                    elif stage == "elapsed":
                        axis.set_ylabel("Wall time (s)")
                    else:
                        axis.set_ylabel(f"{STAGES[stage]}\nGPU time (ms)")
                for (key, label), color in zip(
                    IMPLEMENTATIONS.items(), COLORS, strict=True
                ):
                    samples = [runs[width, rows][key] for rows in ROW_COUNTS]
                    if stage == "vram":
                        values = [
                            case["peak_allocated_bytes"] / 2**30
                            for case in samples
                        ]
                    else:
                        scale = 1000 if stage == "elapsed" else 1
                        values = [
                            _median(case, stage) / scale for case in samples
                        ]
                    axis.plot(
                        ROW_COUNTS,
                        values,
                        "-o",
                        color=color,
                        label=label,
                        markersize=4,
                    )
        if stages == ("vram",):
            axes[0, 0].set_ylim(bottom=0)
        bottom = axes[-1, 0]
        bottom.set_xticks(ROW_COUNTS, [f"{rows:,}" for rows in ROW_COUNTS])
        bottom.xaxis.set_minor_formatter(NullFormatter())
        bottom.set_xlim(ROW_COUNTS[0] / 1.2, ROW_COUNTS[-1] * 1.2)
        for axis in axes[-1]:
            axis.tick_params(axis="x", labelrotation=40, labelsize=8)
            for label in axis.get_xticklabels():
                label.set_ha("right")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="outside upper center", ncol=2, frameon=False
        )
        fig.supxlabel("Total rows (context + query)")
        fig.savefig(charts / filename, dpi=160)
        plt.close(fig)


def _plot_ratios(
    runs: dict[tuple[int, int], dict[str, Any]],
    destination: Path,
) -> None:
    ratios = np.asarray(
        [
            [
                [
                    _median(runs[width, rows]["sdm_fp16"], stage)
                    / _median(runs[width, rows]["upstream"], stage)
                    for rows in ROW_COUNTS
                ]
                for stage in STAGES
            ]
            for width in FEATURE_COUNTS
        ]
    )
    bound = 2
    fig, axes = plt.subplots(
        len(FEATURE_COUNTS), figsize=(10, 6), layout="constrained", sharex=True
    )
    for axis, width, matrix in zip(axes, FEATURE_COUNTS, ratios, strict=True):
        image = axis.imshow(
            np.log2(matrix),
            aspect="auto",
            cmap="RdBu_r",
            vmin=-bound,
            vmax=bound,
        )
        axis.set_title(f"{width} features")
        axis.set_yticks(range(len(STAGES)), tuple(STAGES.values()))
        for (row, column), ratio in np.ndenumerate(matrix):
            color = "white" if abs(np.log2(ratio)) > bound * 0.65 else "black"
            axis.text(
                column,
                row,
                f"{ratio:.2f}x",
                ha="center",
                va="center",
                color=color,
            )
    axes[-1].set_xticks(
        range(len(ROW_COUNTS)), [f"{rows:,}" for rows in ROW_COUNTS]
    )
    axes[-1].set_xlabel("Total rows (context + query)")
    ticks = np.arange(-bound, bound + 1)
    fig.colorbar(
        image,
        ax=axes,
        label="SDM time ÷ upstream time",
        ticks=ticks,
        extend="both",
    ).set_ticklabels([f"{2.0**tick:g}x" for tick in ticks])
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def _latency(sample: dict[str, Any]) -> str:
    times = sample["elapsed_ms"]
    if len(times) == 1:
        return f"{times[0] / 1000:.3f}"
    p25, median, p75 = np.percentile(times, (25, 50, 75)) / 1000
    return f"{median:.3f} [{p25:.3f}, {p75:.3f}]"


def _tables(runs: dict[tuple[int, int], dict[str, Any]]) -> list[str]:
    lines = [
        "## Whole model and peak GPU memory",
        "",
        "Latency is in seconds. Brackets show the interquartile range for repeated calls. Memory is peak PyTorch allocation in GiB, including the model weights.",
        "",
    ]
    for width in FEATURE_COUNTS:
        lines.extend(
            [
                f"### {width} features",
                "",
                "| Total rows | Upstream (s) | SDM (s) | SDM ÷ upstream | Upstream (GiB) | SDM (GiB) |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for rows in ROW_COUNTS:
            upstream, sdm = runs[width, rows].values()
            ratio = _median(sdm, "elapsed") / _median(upstream, "elapsed")
            memory = " | ".join(
                f"{case['peak_allocated_bytes'] / 2**30:.2f}"
                for case in (upstream, sdm)
            )
            lines.append(
                f"| {rows:,} | {_latency(upstream)} | {_latency(sdm)} | {ratio:.2f}x | {memory} |"
            )
        lines.append("")
    lines.extend(["## CUDA stage timings", ""])
    for width in FEATURE_COUNTS:
        lines.extend(
            [
                "<details>",
                f"<summary>{width} features · GPU time in milliseconds</summary>",
                "",
                "| Total rows | Stage | Upstream (ms) | SDM (ms) | SDM ÷ upstream |",
                "|---:|---|---:|---:|---:|",
            ]
        )
        for rows in ROW_COUNTS:
            upstream, sdm = runs[width, rows].values()
            for stage, title in STAGES.items():
                if stage != "elapsed":
                    up_ms, sdm_ms = (
                        _median(upstream, stage),
                        _median(sdm, stage),
                    )
                    lines.append(
                        f"| {rows:,} | {title} | {up_ms:.3f} | {sdm_ms:.3f} | {sdm_ms / up_ms:.2f}x |"
                    )
        lines.extend(["", "</details>", ""])
    return lines


def _render(raw: Path) -> None:
    meta, runs = _load(raw)
    charts = ROOT / "refs/inference_speed"
    charts.mkdir(parents=True, exist_ok=True)
    _plot_lines(runs, charts)
    _plot_ratios(runs, charts / "cuda_latency_ratios.png")
    replay_cases = [
        f"{rows:,} rows at {width} features"
        for (width, rows), cases in runs.items()
        if cases["upstream"]["stage_calls"].get("recompute")
    ]
    nonfinite = [
        f"- {IMPLEMENTATIONS[key]} at {rows:,} rows and {width} features produced up to {case['nonfinite_outputs']:,} non-finite output values per call."
        for (width, rows), cases in runs.items()
        for key, case in cases.items()
        if case["nonfinite_outputs"]
    ]
    lines = [
        "# Causilo v1.5 inference speed",
        "",
        f"Uncached public regression inference on an {meta['gpu']} with one estimator. The same nine row counts are measured at 8 and 64 features, with approximately 80% context and 20% query rows. Upstream uses its stock CUDA precision policy. SDM uses FP16 autocast.",
        "",
        "## Runtime by row count",
        "",
        "![End-to-end wall time versus total rows](refs/inference_speed/cuda_runtime_by_rows.png)",
        "",
        "## Peak VRAM by row count",
        "",
        "![Peak allocated VRAM versus total rows](refs/inference_speed/cuda_vram_by_rows.png)",
        "",
        "VRAM is peak PyTorch allocation during the timed calls, including loaded weights. The allocator's reserved but unused memory is excluded.",
        "",
        "## Stage runtime by row count",
        "",
        "![GPU time by stage versus total rows](refs/inference_speed/cuda_stage_runtime_by_rows.png)",
        "",
        "## Runtime ratios",
        "",
        "![SDM time divided by upstream time for every input size and stage](refs/inference_speed/cuda_latency_ratios.png)",
        "",
        "Ratios below 1x favor SDM. Colors saturate outside 0.25x to 4x, with the measured ratios printed in each cell. The row encoder includes cell embedding, row interaction, column interaction, and readout. ICL includes the prediction head.",
        "",
        "SwiGLU sums the feed-forward GPU time across row interaction, column interaction, and ICL. It includes the input and output projections, so the comparison reflects both kernel fusion and projection precision. The parent stages also include this work.",
        "",
    ]
    if replay_cases:
        lines.extend(
            [
                f"Upstream used its stock memory-bounded recomputation path at {', '.join(replay_cases)}. The stage timings include the repeated GPU work.",
                "",
            ]
        )
    if nonfinite:
        lines.extend(["## Non-finite outputs", "", *nonfinite, ""])
    lines.extend(_tables(runs))
    repeats = meta["repeats_by_rows"]
    if len(set(repeats.values())) == 1:
        timed_calls = f"{repeats[ROW_COUNTS[0]]} timed calls per case"
    else:
        intervals = []
        for count, rows in groupby(ROW_COUNTS, key=repeats.__getitem__):
            first, *rest = rows
            interval = f"{first:,} to {rest[-1]:,}" if rest else f"{first:,}"
            calls = "timed call" if count == 1 else "timed calls"
            intervals.append(f"{count} {calls} per case at {interval} rows")
        timed_calls = " and ".join(intervals)
    lines.extend(
        [
            "## Measurement",
            "",
            '- Upstream calls `fit()` followed by `predict(output_type="raw")` with its default uncached policy. SDM uses the public one-shot API with its default recipe. Both start from the same seeded CPU arrays and return predictions to the CPU.',
            f"- Each case ran in a fresh process with {meta['threads']} PyTorch CPU threads and {meta['warmups']} warm-up at the benchmark size. This run used {timed_calls}, with CUDA synchronization before and after each call. Times include preprocessing and transfers.",
            f"- Stage times sum GPU kernels, copies, and zero fills attributed to their Python call frames in {meta['profiles']} separate CUDA profiler trace per case. The stage figures use the same row counts as the end-to-end figure.",
            "- To reproduce an individual case, pass `--size CONTEXT QUERY FEATURES` to the benchmark runner. Use `QUERY = ROWS // 5` and `CONTEXT = ROWS - QUERY`, and write both implementations to `RAW/ROWS_FEATURES` before rendering `RAW`.",
            f"- Upstream commit `9507adc` uses PyTorch {meta['torch']}. SDM uses PyTorch {meta['torch_sdm']}. [Benchmark runner](scripts/inference_speed.py) · [Report renderer](scripts/inference_speed_report.py)",
            "",
        ]
    )
    (ROOT / "inference_speed_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    _render(parser.parse_args().raw)
