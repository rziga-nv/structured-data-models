"""Run the public Causilo and SDM APIs with their stock inference behavior.

Use the respective upstream and SDM venvs. Set HF_HUB_CACHE to a local cache
with the pinned checkpoint revision before running SDM offline.
"""

# ruff: noqa: PLC0415, T201

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from public_comparison import (
    ESTIMATOR_COUNTS,
    ROOT,
    SEED,
    STOCK_CASES,
    _inputs,
    stock_cases,
)

if TYPE_CHECKING:
    from sdm import Recipe


def _upstream(device: str) -> Callable:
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
        task: str, train: object, query: object, y: np.ndarray, count: int
    ) -> dict[str, np.ndarray]:
        model = models[task].set_params(n_estimators=count).fit(train, y)
        effective = len(model._engine.state.dataset.ensemble.feature_signs)
        result = {"effective": np.asarray(effective)}
        if task == "classification":
            result["values"] = model.predict_proba(query)
            result["columns"] = model.classes_.astype(str)
        else:
            result["values"] = model.predict(query, output_type="raw")
            result["columns"] = np.asarray(
                [f"q{i:03d}" for i in range(1, 1000)]
            )
            result["default_mean"] = model.predict(query)
        return result

    return predict


def _sdm(
    device: str, dtype: torch.dtype | None, *, recipe: Recipe | None = None
) -> Callable:
    from sdm import Stype, TableTensor
    from sdm.models.causilov1_5 import CausiloV1_5

    model = CausiloV1_5(pretrained=True, accept_license=True, device=device)

    def predict(
        task: str, train: object, query: object, y: np.ndarray, count: int
    ) -> dict[str, np.ndarray]:
        if isinstance(train, np.ndarray):
            train = torch.from_numpy(train).to(device)
            query = torch.from_numpy(query).to(device)
        else:
            stypes = {
                col: Stype.categorical
                if col == "category"
                else Stype.numerical
                for col in train.columns
            }
            train = TableTensor.from_pandas(train, stypes, device=device)
            query = TableTensor.from_pandas(query, stypes, device=device)
        target = torch.from_numpy(y).to(device).unsqueeze(-1)
        autocast = (
            nullcontext()
            if dtype is None
            else torch.autocast(device, dtype=dtype)
        )
        with autocast:
            result = model(
                train,
                target,
                query,
                recipe=recipe,
                num_estimators=count,
                generator=torch.Generator(device=device).manual_seed(SEED),
            )
            model.fit(
                train,
                target,
                recipe=recipe,
                num_estimators=count,
                generator=torch.Generator(device=device).manual_seed(SEED),
            )
            cached = model.predict(query)
        model.clear()
        assert cached.numerical_columns == result.numerical_columns
        values, cached_values = result.numerical, cached.numerical
        if recipe is None:
            values, cached_values = values.float(), cached_values.float()
        return {
            "values": values.cpu().numpy(),
            "columns": np.asarray(result.numerical_columns),
            "effective": np.asarray(count),
            "cached_max": np.asarray(
                (cached_values - values).abs().max().item()
            ),
        }

    return predict


def _run(
    implementation: str,
    device: str,
    inputs: Path,
    output: Path,
    *,
    recipe: Recipe | None = None,
) -> None:
    gpu = device == "cuda"
    modes = {"default": None}
    if gpu and implementation == "sdm":
        modes.update(fp16=torch.float16, bf16=torch.bfloat16)
    with np.load(inputs) as data:
        tables = {
            name: _inputs(data, name)
            for name in stock_cases(data)
            if recipe is None or name != "ecoc_12"
        }
    output.mkdir(parents=True, exist_ok=True)

    for mode, dtype in modes.items():
        archive = output / f"{implementation}_{device}_{mode}.npz"
        records = {}
        if archive.exists():
            with np.load(archive) as saved:
                records = dict(saved)
        records["torch_version"] = np.asarray(torch.__version__)
        predict = (
            _upstream(device)
            if implementation == "upstream"
            else _sdm(device, dtype, recipe=recipe)
        )
        for name, (train, query, y) in tables.items():
            task = STOCK_CASES[name][0]
            for count in ESTIMATOR_COUNTS:
                key = f"{name}_{count}"
                if f"{key}_values" in records:
                    continue
                result = predict(task, train, query, y, count)
                records.update(
                    {
                        f"{key}_{field}": value
                        for field, value in result.items()
                    }
                )
                print(
                    implementation,
                    device,
                    mode,
                    key,
                    result["values"].shape,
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
    _run(args.implementation, args.device, args.inputs, args.output)
