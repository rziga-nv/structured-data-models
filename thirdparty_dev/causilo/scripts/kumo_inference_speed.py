"""Time pretrained Kumo Tabular Large and Causilo v1.5 in SDM.

Run once per model with the same output directory and options, then run
kumo_inference_speed_report.py on that directory. The default grid uses
8, 64, and 500 features through 32,768 rows. Use --size for custom cases.
Checkpoints are loaded through the public SDM API.
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from inference_speed import (
    FEATURE_COUNTS,
    ROW_COUNTS,
    STAGES,
    TASKS,
    _frame,
    _gpu_stages,
    _inputs,
)
from torch.profiler import ProfilerActivity, profile

from sdm import Task
from sdm.models import KumoTabular
from sdm.models.causilov1_5 import CausiloV1_5

MODELS = ("causilo", "kumo_large")
SIZES = tuple(
    (rows - rows // 5, rows // 5, features)
    for rows in ROW_COUNTS
    if rows <= 32_768
    for features in (*FEATURE_COUNTS, 500)
)


def _kumo_row_forward(forward: Callable, *args: Any, **kwargs: Any) -> Any:
    return forward(*args, **kwargs)


def _profile_stages(
    predict: Callable[[], np.ndarray],
    core: torch.nn.Module,
    *,
    kumo: bool,
    profiles: int,
) -> dict[str, list[float]]:
    encoder = core.row_embedding
    row_frame = (
        _frame(_kumo_row_forward).rsplit("/", 1)[-1]
        if kumo
        else _frame(encoder.row_blocks[0].forward)
    )
    frames = {
        "cell": (_frame(encoder.cell_embedding.forward),),
        "encoder": (_frame(encoder.forward),),
        "row": (row_frame,),
        "column": (_frame(encoder.col_blocks[0].forward),),
        "icl": (_frame(core.icl_block.forward),),
    }
    layers = len(encoder.row_blocks)
    expected = {
        "cell": 1,
        "encoder": 1,
        "row": layers,
        "column": layers,
        "icl": 1,
    }
    samples = {stage: [] for stage in STAGES}
    with TemporaryDirectory(prefix="sdm-kumo-causilo-") as temporary:
        trace = Path(temporary) / "profile.json"
        with ExitStack() as stack:
            # The base TransformerBlock.forward also runs in the column
            # encoder and ICL. Give Kumo's row calls their own frame.
            if kumo:
                for block in encoder.row_blocks:
                    stack.enter_context(
                        patch.object(
                            block,
                            "forward",
                            new=partial(_kumo_row_forward, block.forward),
                        )
                    )
            for _ in range(profiles):
                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    with_stack=True,
                ) as profiler:
                    predict()
                    torch.cuda.synchronize()
                profiler.export_chrome_trace(str(trace))
                events = json.loads(trace.read_bytes())["traceEvents"]
                totals, counts = _gpu_stages(events, frames)
                if counts != expected:
                    raise RuntimeError(
                        f"Expected stage calls {expected}, got {counts}"
                    )
                for stage, duration in totals.items():
                    samples[stage].append(duration)
                del events, profiler
    return samples


def _measure(
    predict: Callable[[], np.ndarray], *, warmups: int, repeats: int
) -> dict[str, Any]:
    for _ in range(warmups):
        predict()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    nonfinite = 0
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = perf_counter()
        output = predict()
        torch.cuda.synchronize()
        elapsed.append((perf_counter() - start) * 1000)
        nonfinite = max(nonfinite, int(np.count_nonzero(~np.isfinite(output))))
    return {
        "elapsed_ms": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "nonfinite_outputs": nonfinite,
    }


def _predict(
    model: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
) -> np.ndarray:
    tensors = tuple(x.to("cuda") for x in inputs)
    with torch.autocast("cuda", dtype=torch.float16):
        output = model(*tensors, num_estimators=1)
    return output.numerical.cpu().numpy()


def _run(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    kumo = args.model == "kumo_large"
    model = (
        KumoTabular(task=args.task, size="large", device="cuda")
        if kumo
        else CausiloV1_5(task=args.task, device="cuda")
    )
    core = model.models[Task(args.task)]
    run = {
        "model": args.model,
        "task": args.task,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "threads": args.threads,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "profiles": args.profiles,
        "autocast": "float16",
        "samples": [],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.task}_{args.model}.json"
    temporary = path.with_suffix(".tmp")
    for size in args.size or SIZES:
        context, target, query = _inputs(args.task, *size)
        inputs = tuple(
            torch.from_numpy(x) for x in (context, target[:, None], query)
        )
        predict = partial(_predict, model, inputs)
        sample: dict[str, Any] = {"size": size, "status": "ok"}
        try:
            sample.update(
                _measure(predict, warmups=args.warmups, repeats=args.repeats)
            )
        except torch.OutOfMemoryError:
            sample["status"] = "oom"
        if sample["status"] == "ok":
            try:
                sample["stage_ms"] = _profile_stages(
                    predict, core, kumo=kumo, profiles=args.profiles
                )
            except torch.OutOfMemoryError:
                sample["profile_status"] = "oom"
        torch.cuda.empty_cache()
        run["samples"].append(sample)
        temporary.write_text(
            json.dumps(run, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
        status = (
            f"{np.median(sample['elapsed_ms']):.2f} ms"
            if sample["status"] == "ok"
            else "CUDA OOM"
        )
        print(args.model, tuple(size), status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=TASKS, default="regression")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profiles", type=int, default=1)
    parser.add_argument(
        "--size",
        type=int,
        nargs=3,
        action="append",
        metavar=("CONTEXT", "QUERY", "FEATURES"),
    )
    args = parser.parse_args()
    if min(args.threads, args.repeats, args.profiles) < 1:
        parser.error("threads, repeats, and profiles must be positive")
    if args.warmups < 0:
        parser.error("warmups must be nonnegative")
    if args.size and any(min(size) < 1 or size[2] < 2 for size in args.size):
        parser.error(
            "each size needs context rows, query rows, and ≥2 features"
        )
    _run(args)
