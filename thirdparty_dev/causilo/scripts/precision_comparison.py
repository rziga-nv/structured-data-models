"""Run Causilo public predictions under matched precision controls.

Use the upstream venv for the upstream command and SDM's venv for sdm.
Both read the same fixed inputs.npz from the public comparison. All precision
overrides are process-local. Run each implementation in its own process.
"""

# ruff: noqa: PLC0415, T201

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from public_comparison import CASES, ESTIMATOR_COUNTS, ROOT, SEED, _inputs
from torch.nn.attention import SDPBackend, sdpa_kernel

PRECISIONS = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def _upstream_precision(stack: ExitStack, dtype: torch.dtype | None) -> None:
    from causilo.v1_5 import engine
    from causilo.v1_5.execution import (
        chunks,
        device_mean,
        precision,
        recompute,
    )
    from causilo.v1_5.nn.layers import (
        feedforward,
        functional,
        normalization,
        scaling,
    )

    def run_inference(
        device: torch.device,
        fn: Callable,
        *args: object,
        stage: precision.Stage,
    ) -> torch.Tensor:
        enabled = (
            dtype is not None
            and device.type == "cuda"
            and stage is not precision.Stage.FEATURE_EMBEDDING
        )
        with (
            torch.no_grad(),
            torch.autocast(device.type, dtype=dtype, enabled=enabled),
        ):
            return fn(*args)

    for module in (precision, chunks, recompute):
        stack.enter_context(
            patch.object(module, "run_inference", run_inference)
        )
    for module in (
        device_mean,
        feedforward,
        functional,
        normalization,
        scaling,
    ):
        stack.enter_context(patch.object(module, "HAS_TRITON", False))
    stack.enter_context(
        patch.object(engine, "supports_bf16", return_value=False)
    )


def _upstream_predictor(device: str) -> Callable:
    from causilo import CausiloClassifier, CausiloRegressor

    models = {
        "classification": CausiloClassifier(
            random_state=SEED,
            device=device,
            checkpoint_path=ROOT / "weights" / "classifier",
        ),
        "regression": CausiloRegressor(
            random_state=SEED,
            device=device,
            checkpoint_path=ROOT / "weights" / "regressor",
        ),
    }

    def predict(
        task: str, x_train: object, x_query: object, y: np.ndarray, count: int
    ) -> tuple[np.ndarray, np.ndarray, int]:
        model = models[task].set_params(n_estimators=count).fit(x_train, y)
        fitted_count = len(model._engine.state.dataset.ensemble.feature_signs)
        if task == "regression":
            values = model.predict(x_query, output_type="raw")
            return (
                values,
                np.asarray([f"q{i:03d}" for i in range(1, 1000)]),
                fitted_count,
            )
        classes = model.classes_.astype(str)
        values = (
            model.predict_logits(x_query)
            if len(classes) <= 10
            else model.predict_proba(x_query)
        )
        return values, classes, fitted_count

    return predict


def _sdm_predictor(device: str, dtype: torch.dtype | None) -> Callable:
    from sdm import Stype, TableTensor
    from sdm.models.causilov1_5 import CausiloV1_5
    from sdm.processing import AverageEstimators

    weights = ROOT / "weights"
    with patch(
        "sdm.models.causilov1_5.model.download_checkpoint",
        side_effect=lambda *, filename, **kwargs: weights / filename,
    ):
        model = CausiloV1_5(
            pretrained=True, accept_license=True, device=device
        )

    def predict(
        task: str, x_train: object, x_query: object, y: np.ndarray, count: int
    ) -> tuple[np.ndarray, np.ndarray, int]:
        if isinstance(x_train, np.ndarray):
            x_train = torch.from_numpy(x_train).to(device)
            x_query = torch.from_numpy(x_query).to(device)
        else:
            stypes = {
                col: Stype.categorical
                if col == "category"
                else Stype.numerical
                for col in x_train.columns
            }
            x_train = TableTensor.from_pandas(x_train, stypes, device=device)
            x_query = TableTensor.from_pandas(x_query, stypes, device=device)
        recipe = model.default_recipe()
        if task == "classification" and np.unique(y).size <= 10:
            recipe.output = AverageEstimators()
        with torch.autocast(device, dtype=dtype, enabled=dtype is not None):
            result = model(
                x_train,
                torch.from_numpy(y).to(device).unsqueeze(-1),
                x_query,
                recipe=recipe,
                num_estimators=count,
                generator=torch.Generator(device=device).manual_seed(SEED),
            )
        return (
            result.numerical.float().cpu().numpy(),
            np.asarray(result.numerical_columns),
            count,
        )

    return predict


def _run(implementation: str, inputs: Path, output: Path, device: str) -> None:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = device == "cuda"
    if gpu and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The selected GPU must support native BF16")
    with np.load(inputs) as data:
        tables = {name: _inputs(data, name) for name in CASES}

    modes = PRECISIONS if gpu else {"fp32": None}
    counts = ESTIMATOR_COUNTS if gpu else (1,)
    output.mkdir(parents=True, exist_ok=True)
    for mode, dtype in modes.items():
        archive = output / f"{implementation}_{device}_{mode}.npz"
        if archive.exists():
            with np.load(archive) as saved:
                records = dict(saved)
        else:
            records = {}
        records["torch_version"] = np.asarray(torch.__version__)
        records["device_name"] = np.asarray(
            torch.cuda.get_device_name() if gpu else "CPU"
        )
        with ExitStack() as stack:
            stack.enter_context(sdpa_kernel(SDPBackend.MATH))
            if implementation == "upstream":
                if gpu:
                    _upstream_precision(stack, dtype)
                predict = _upstream_predictor(device)
            else:
                if gpu:
                    from sdm._kernels import rms_norm_cast

                    stack.enter_context(
                        patch(
                            f"{rms_norm_cast.__module__}._triton_rms_norm_cast",
                            None,
                        )
                    )
                predict = _sdm_predictor(device, dtype)
            for name, (task, _) in CASES.items():
                x_train, x_query, y = tables[name]
                for count in counts:
                    key = f"{name}_{count}"
                    if f"{key}_values" in records:
                        continue
                    values, columns, effective = predict(
                        task, x_train, x_query, y, count
                    )
                    records[f"{key}_values"] = values
                    records[f"{key}_columns"] = columns
                    records[f"{key}_effective"] = np.asarray(effective)
                    print(
                        implementation,
                        device,
                        mode,
                        key,
                        values.shape,
                        "effective",
                        effective,
                        flush=True,
                    )
                scratch = archive.with_suffix(".partial.npz")
                np.savez_compressed(scratch, **records)
                scratch.replace(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("implementation", choices=("upstream", "sdm"))
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _run(args.implementation, args.inputs, args.output, args.device)
