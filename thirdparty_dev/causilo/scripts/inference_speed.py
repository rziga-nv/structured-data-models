"""Benchmark the stock Causilo public APIs with one estimator and no KV cache.

Run upstream in its own venv and SDM in the SDM venv with HF_HUB_CACHE
pointing at the pinned weights. Use sdm_fp16 for the SDM autocast run.
"""

# ruff: noqa: PLC0415, T201

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import torch
from public_comparison import ROOT, SEED
from torch.profiler import ProfilerActivity, profile

ROW_COUNTS = (128, 512, 2048, 4096, 8192, 16384, 32768, 65536, 98304)
FEATURE_COUNTS = (8, 64)
REPEAT_MAX_ROWS = 32768
SIZES = tuple(
    (rows - rows // 5, rows // 5, features)
    for rows in ROW_COUNTS
    for features in FEATURE_COUNTS
)
TASKS = ("classification", "regression")
STAGES = ("cell", "encoder", "row", "column", "icl")


def _frame(function: Callable) -> str:
    code = function.__code__
    path = "/".join(Path(code.co_filename).parts[-4:])
    return f"{path}({code.co_firstlineno}): {code.co_name}"


def _model(
    implementation: str, task: str
) -> tuple[Callable, dict[str, tuple[str, ...]]]:
    if implementation == "upstream":
        from causilo import CausiloClassifier, CausiloRegressor
        from causilo.v1_5.execution.column import (
            ColumnRunner,
            FeatureEmbeddingRunner,
        )
        from causilo.v1_5.execution.predictor import PredictionRunner
        from causilo.v1_5.execution.recompute import RecomputeRunner
        from causilo.v1_5.execution.row import RowRunner
        from causilo.v1_5.execution.runner import ModelRunner
        from causilo.v1_5.nn.column import ColumnLayer
        from causilo.v1_5.nn.embeddings import FeatureEmbedding
        from causilo.v1_5.nn.layers.feedforward import FeedForward
        from causilo.v1_5.nn.row import RowLayer

        classifier = task == "classification"
        constructor = CausiloClassifier if classifier else CausiloRegressor
        model = constructor(
            device="cuda",
            n_estimators=1,
            random_state=SEED,
            checkpoint_path=ROOT
            / "weights"
            / ("classifier" if classifier else "regressor"),
        )

        def predict(
            context: np.ndarray, target: np.ndarray, query: np.ndarray
        ) -> np.ndarray:
            model.fit(context, target)
            return (
                model.predict_proba(query)
                if classifier
                else model.predict(query, output_type="raw")
            )

        return predict, {
            "cell": (
                _frame(FeatureEmbeddingRunner._embed),
                _frame(RecomputeRunner._embed),
            ),
            "encoder": (
                _frame(ModelRunner._encode_rows),
                _frame(RecomputeRunner._encode),
            ),
            "row": tuple(
                map(
                    _frame,
                    (
                        RowRunner.refine,
                        RowLayer.forward,
                        RowLayer.forward_with_replay,
                        RowLayer.replay_features,
                    ),
                )
            ),
            "column": (
                _frame(ColumnRunner.__call__),
                _frame(RecomputeRunner._column),
                _frame(ColumnLayer.prepare),
            ),
            "icl": (
                _frame(PredictionRunner.__call__),
                _frame(RecomputeRunner._predict),
            ),
            "swiglu": (_frame(FeedForward.forward),),
            "target_embedding": (
                _frame(FeatureEmbedding.add_context_targets),
            ),
            "recompute": (_frame(RecomputeRunner._encode),),
        }

    from sdm.models.causilov1_5 import CausiloV1_5
    from sdm.models.causilov1_5.cell_embedding import CellEmbedding
    from sdm.models.causilov1_5.icl import ICLBlock
    from sdm.models.causilov1_5.row_embedding import RowEmbedding, RowLayer
    from sdm.nn import InducedTransformerBlock, SwiGLU

    model = CausiloV1_5(task=task, device="cuda", accept_license=True)

    def predict(
        context: np.ndarray, target: np.ndarray, query: np.ndarray
    ) -> np.ndarray:
        tensors = (
            torch.from_numpy(context).to("cuda"),
            torch.from_numpy(target[:, None]).to("cuda"),
            torch.from_numpy(query).to("cuda"),
        )
        precision = (
            torch.autocast("cuda", dtype=torch.float16)
            if implementation == "sdm_fp16"
            else nullcontext()
        )
        with precision:
            output = model(*tensors, num_estimators=1)
        return output.numerical.cpu().numpy()

    return predict, {
        "cell": (_frame(CellEmbedding.forward),),
        "encoder": (_frame(RowEmbedding.forward),),
        "row": (_frame(RowLayer.forward),),
        "column": (_frame(InducedTransformerBlock.forward),),
        "icl": (_frame(ICLBlock.forward),),
        "swiglu": (_frame(SwiGLU.forward),),
    }


def _inputs(
    task: str, context_rows: int, query_rows: int, features: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal(
        (context_rows + query_rows, features), dtype=np.float32
    )
    if task == "classification":
        y = (x[:context_rows, :3]).argmax(axis=-1)
    else:
        y = (x[:context_rows, 0] + x[:context_rows, 1] ** 2).astype(np.float32)
    return x[:context_rows], y, x[context_rows:]


def _gpu_stages(
    events: list[dict[str, Any]], frames: dict[str, tuple[str, ...]]
) -> tuple[dict[str, float], dict[str, int]]:
    ranges: dict[str, list[tuple[int, int, float, float]]] = {
        stage: [] for stage in frames
    }
    launches = {}
    for event in events:
        category = event.get("cat")
        if category == "python_function":
            for stage, stage_frames in frames.items():
                if event["name"].endswith(stage_frames):
                    start = event["ts"]
                    ranges[stage].append(
                        (
                            event["pid"],
                            event["tid"],
                            start,
                            start + event["dur"],
                        )
                    )
        elif category in ("cuda_runtime", "cuda_driver"):
            launches[event["args"]["correlation"]] = event

    def inside(stage: str, launch: dict[str, Any]) -> bool:
        return any(
            launch["pid"] == pid
            and launch["tid"] == tid
            and start <= launch["ts"] < end
            for pid, tid, start, end in ranges.get(stage, ())
        )

    totals = dict.fromkeys(STAGES, 0.0)
    if "swiglu" in frames:
        totals["swiglu"] = 0.0
    for event in events:
        if event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        launch = launches.get(event["args"]["correlation"])
        if launch is None:
            raise RuntimeError(
                "CUDA event has no launch correlation in the trace"
            )
        for stage in totals:
            if inside(stage, launch) and not (
                stage == "cell" and inside("target_embedding", launch)
            ):
                totals[stage] += event["dur"] / 1000

    counts = {
        stage: len(stage_ranges) for stage, stage_ranges in ranges.items()
    }
    if not all(totals.values()):
        raise RuntimeError(f"Missing stage profiling ranges: {counts}")
    nested = totals["cell"] + totals["row"] + totals["column"]
    if nested > totals["encoder"] + 1e-6:
        raise RuntimeError("Row encoder stages are not nested correctly")
    return totals, counts


def _profile_stages(
    predict: Callable,
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray],
    frames: dict[str, tuple[str, ...]],
    profiles: int,
) -> tuple[dict[str, list[float]], dict[str, int]]:
    samples: dict[str, list[float]] = {}
    counts = {}
    with TemporaryDirectory(prefix="causilo-speed-") as temporary:
        trace = Path(temporary) / "profile.json"
        for _ in range(profiles):
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                with_stack=True,
            ) as profiler:
                predict(*inputs)
                torch.cuda.synchronize()
            profiler.export_chrome_trace(str(trace))
            events = json.loads(trace.read_bytes())["traceEvents"]
            totals, counts = _gpu_stages(events, frames)
            for stage, duration in totals.items():
                samples.setdefault(stage, []).append(duration)
            del events, profiler
    return samples, counts


def _collect(
    predict: Callable,
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray],
    frames: dict[str, tuple[str, ...]],
    *,
    repeats: int,
    profiles: int,
    warmups: int,
) -> dict[str, Any]:
    nonfinite = 0
    for _ in range(warmups):
        result = predict(*inputs)
        torch.cuda.synchronize()
        nonfinite = max(nonfinite, int(np.count_nonzero(~np.isfinite(result))))

    elapsed = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = perf_counter()
        result = predict(*inputs)
        torch.cuda.synchronize()
        elapsed.append((perf_counter() - start) * 1000)
        nonfinite = max(nonfinite, int(np.count_nonzero(~np.isfinite(result))))
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    samples, counts = _profile_stages(predict, inputs, frames, profiles)

    return {
        "elapsed_ms": elapsed,
        "stage_ms": samples,
        "stage_calls": counts,
        "nonfinite_outputs": nonfinite,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
    }


def _run(
    implementation: str,
    output: Path,
    *,
    repeats: int | None,
    profiles: int,
    warmups: int,
    tasks: tuple[str, ...],
    sizes: tuple[tuple[int, int, int], ...],
) -> None:
    samples = []
    for task in tasks:
        predict, frames = _model(implementation, task)
        for size in sizes:
            timed_calls = repeats
            if timed_calls is None:
                timed_calls = 3 if sum(size[:2]) <= REPEAT_MAX_ROWS else 1
            result = _collect(
                predict,
                _inputs(task, *size),
                frames,
                repeats=timed_calls,
                profiles=profiles,
                warmups=warmups,
            )
            samples.append({"task": task, "size": size, **result})
            print(
                implementation,
                task,
                size,
                f"{np.median(result['elapsed_ms']):.2f} ms",
                f"non-finite outputs: {result['nonfinite_outputs']}",
                flush=True,
            )
        del predict

    output.mkdir(parents=True, exist_ok=True)
    (output / f"{implementation}.json").write_text(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
                "warmups": warmups,
                "samples": samples,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _probe(
    implementation: str,
    output: Path,
    task: str,
    rows: int,
    features: int,
) -> None:
    query_rows = rows // 5
    size = (rows - query_rows, query_rows, features)
    predict, _ = _model(implementation, task)
    predict(*_inputs(task, 128, 32, features))
    inputs = _inputs(task, *size)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(implementation, task, size, flush=True)
    start = perf_counter()
    record: dict[str, Any] = {
        "implementation": implementation,
        "task": task,
        "size": size,
        "gpu": torch.cuda.get_device_name(),
    }
    try:
        values = predict(*inputs)
        torch.cuda.synchronize()
        record.update(status="ok", elapsed_ms=(perf_counter() - start) * 1000)
        record["nonfinite_outputs"] = int(
            np.count_nonzero(~np.isfinite(values))
        )
    except (torch.OutOfMemoryError, MemoryError) as error:
        record.update(status="oom", error=str(error))
    record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{implementation}_{task}_{rows}_{features}.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "implementation", choices=("upstream", "sdm", "sdm_fp16")
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--repeats",
        type=int,
        help=(
            f"Override the default of three timed calls through "
            f"{REPEAT_MAX_ROWS:,} rows and one above it."
        ),
    )
    parser.add_argument("--profiles", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--size",
        type=int,
        nargs=3,
        action="append",
        metavar=("CONTEXT", "QUERY", "FEATURES"),
    )
    parser.add_argument(
        "--probe", type=int, nargs=2, metavar=("ROWS", "FEATURES")
    )
    parser.add_argument("--task", choices=TASKS, default="regression")
    args = parser.parse_args()
    if args.probe is None:
        _run(
            args.implementation,
            args.output,
            repeats=args.repeats,
            profiles=args.profiles,
            warmups=args.warmups,
            tasks=(args.task,),
            sizes=tuple(map(tuple, args.size)) if args.size else SIZES,
        )
    else:
        _probe(
            args.implementation,
            args.output,
            args.task,
            *args.probe,
        )
