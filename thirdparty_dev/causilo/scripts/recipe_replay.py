"""Run the pinned Causilo data transformations as an SDM benchmark recipe.

Use the SDM environment with the upstream checkout's src on PYTHONPATH.
The verify command checks the recipe boundaries on the benchmark tables
and new inputs without loading either model. The CPU and CUDA commands use the
same public SDM inference paths as the stock comparison.
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from causilo.v1_5.data.dataset import PreparedDataset
from causilo.v1_5.execution.outputs import (
    classification_probabilities,
    regression_predictions,
    trimmed_regression_predictions,
)
from public_comparison import CASES, ESTIMATOR_COUNTS, SEED, _inputs
from stock_comparison import _sdm
from upstream_recipe import upstream_recipe

from sdm import TableTensor
from sdm.processing.execution import RecipeExecution

if TYPE_CHECKING:
    from pandas import DataFrame


def _regression(quantiles: np.ndarray, dataset: PreparedDataset) -> np.ndarray:
    signs = dataset.ensemble.target_signs
    assert signs is not None
    if dataset.ensemble.trim_count:
        return trimmed_regression_predictions(
            quantiles,
            dataset.target_preprocessor,
            signs,
            output_type="raw",
            levels=None,
            alignment=(slice(None), slice(None, None, -1)),
            target_limits=dataset.target_limits,
            trim=dataset.ensemble.trim_count,
        )
    return regression_predictions(
        quantiles,
        dataset.target_preprocessor,
        signs,
        output_type="raw",
        levels=None,
    )


def _feature_table(
    data: np.ndarray | DataFrame, device: str
) -> torch.Tensor | TableTensor:
    if isinstance(data, np.ndarray):
        return torch.from_numpy(data).to(device)
    import pandas as pd

    stypes = {
        name: "categorical"
        if isinstance(dtype, pd.CategoricalDtype)
        else "numerical"
        for name, dtype in data.dtypes.items()
    }
    table = TableTensor.from_pandas(data, stypes, device=device)
    # Match upstream's float64 input encoding before converting model views.
    values = data.loc[:, list(table.numerical_columns)].to_numpy(
        dtype=np.float64, na_value=np.nan, copy=True
    )
    return table.replace_blocks(numerical=torch.from_numpy(values).to(device))


def _verify_table(
    execution: RecipeExecution,
    train: np.ndarray | DataFrame,
    query: np.ndarray | DataFrame,
    y: np.ndarray,
    *,
    task: str,
    count: int,
    seed: int,
    device: str,
) -> None:
    import pandas as pd

    reference = PreparedDataset.prepare(
        train, y, task=task, n_estimators=count, random_state=seed
    )
    categorical = task == "classification"
    target = (
        TableTensor.from_pandas(
            pd.DataFrame({"target": y}),
            {"target": "categorical"},
            device=device,
        )
        if categorical
        else torch.from_numpy(y).to(device).unsqueeze(-1)
    )
    context = execution.fit_transform(
        _feature_table(train, device),
        target,
        None,
        num_members=count,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    processed_query = execution.transform(_feature_table(query, device), None)
    members = slice(None)
    reference_members = len(reference.ensemble.feature_views)
    repeat = np.arange(count) % reference_members
    np.testing.assert_array_equal(
        np.stack([member.x.numerical.cpu().numpy() for member in context]),
        reference.signed_views(reference.training_table(), members)[repeat],
    )
    np.testing.assert_array_equal(
        np.stack(
            [member.x.numerical.cpu().numpy() for member in processed_query]
        ),
        reference.signed_views(reference.query_table(query, members), members)[
            repeat
        ],
    )
    np.testing.assert_array_equal(
        np.stack(
            [
                (
                    member.y.categorical.code
                    if categorical
                    else member.y.numerical
                )
                .squeeze(-1)
                .cpu()
                .numpy()
                for member in context
            ]
        ),
        reference.targets_for(members)[repeat],
    )

    outputs = np.random.default_rng(seed).standard_normal(
        (count, len(query), reference.num_classes or 999), dtype=np.float32
    )
    if categorical:
        tables = [
            TableTensor.from_tensor(
                torch.from_numpy(values).to(device),
                columns=[
                    str(label)
                    for label in member.y.categorical.categories[0].tolist()
                ],
            )
            for member, values in zip(context, outputs, strict=True)
        ]
        expected = classification_probabilities(
            outputs[:reference_members], reference.ensemble.class_permutations
        )
    else:
        tables = execution.inverse_transform_target(
            [
                TableTensor.from_tensor(torch.from_numpy(values).to(device))
                for values in outputs
            ]
        )
        expected = _regression(
            np.sort(outputs[:reference_members], axis=-1), reference
        )
    actual = execution.transform_output(tables).numerical.cpu().numpy()
    np.testing.assert_array_equal(actual, expected)


def _verify(inputs: Path, device: str) -> None:
    import pandas as pd

    execution = RecipeExecution(upstream_recipe())
    with np.load(inputs) as data:
        for name, (task, _) in CASES.items():
            if name == "ecoc_12":
                continue
            train, query, y = _inputs(data, name)
            for count in ESTIMATOR_COUNTS:
                _verify_table(
                    execution,
                    train,
                    query,
                    y,
                    task=task,
                    count=count,
                    seed=SEED,
                    device=device,
                )
                print("Recipe boundaries match", name, count, flush=True)

    rows = np.arange(144)
    categories = np.where(rows < 72, rows, rows % 36).astype(np.float64) * 2
    categories[::29] = np.nan
    feature = np.sin(rows)
    train = pd.DataFrame(
        {
            "signal": feature,
            "duplicate": feature,
            "constant": 3.0,
            "category": pd.Categorical(categories),
            "text": pd.Categorical(np.where(rows % 2, "red", "blue")),
        }
    )
    query = train.iloc[:6].copy()
    query["category"] = pd.Categorical([1.0, 51.0, np.nan, 500.0, 0.0, 142.0])
    query["text"] = pd.Categorical(
        ["red", "green", None, "blue", "red", "blue"]
    )
    query = query[query.columns[::-1]]

    labels = np.asarray(["pear", "apple", "orange"])[rows % 3]
    _verify_table(
        execution,
        train,
        query,
        labels,
        task="classification",
        count=7,
        seed=271,
        device=device,
    )
    print(
        "Recipe boundaries match new mixed table with string targets",
        flush=True,
    )

    narrow = feature[:, None]
    _verify_table(
        execution,
        narrow,
        narrow[:6],
        1e9 + feature,
        task="regression",
        count=8,
        seed=271,
        device=device,
    )
    print("Recipe boundaries match new narrow regression table", flush=True)


def _run(device: str, inputs: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    modes = {"default": None}
    if device == "cuda":
        modes.update(fp16=torch.float16, bf16=torch.bfloat16)
    with np.load(inputs) as data:
        tables = {
            name: _inputs(data, name) for name in CASES if name != "ecoc_12"
        }
    for mode, dtype in modes.items():
        predict = _sdm(device, dtype, recipe=upstream_recipe())
        records = {}
        for name, (train, query, y) in tables.items():
            for count in ESTIMATOR_COUNTS:
                result = predict(CASES[name][0], train, query, y, count)
                records.update(
                    {
                        f"{name}_{count}_{key}": value
                        for key, value in result.items()
                    }
                )
                print(device, mode, name, count, flush=True)
        np.savez_compressed(output / f"sdm_{device}_{mode}.npz", **records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "cpu", "cuda"))
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "--verify-device", choices=("cpu", "cuda"), default="cpu"
    )
    args = parser.parse_args()
    if args.stage == "verify":
        _verify(args.inputs, args.verify_device)
    elif args.output is None:
        parser.error("Provide an output directory for prediction results")
    else:
        _run(args.stage, args.inputs, args.output)
