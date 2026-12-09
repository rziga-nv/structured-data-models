"""Compare the public Causilo and SDM predictions with the pinned weights.

From the repository root, use the SDM venv for prepare, sdm, and report.
Use thirdparty_dev/causilo/code/.venv/bin/python for upstream. Pass the same
scratch directory to all four commands. Use separate directories for CPU and
CUDA, and pass --device cuda to CUDA model runs. For the SDM autocast run and
its report, pass --autocast. It uses a separate SDM prediction file.
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import torch
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    make_classification,
    make_friedman1,
)
from sklearn.model_selection import train_test_split

if TYPE_CHECKING:
    from pandas import DataFrame

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
ESTIMATOR_COUNTS = (1, 2, 4, 8)
PRIMARY_CASES = {
    "breast_cancer": ("classification", ESTIMATOR_COUNTS),
    "iris": ("classification", ESTIMATOR_COUNTS),
    "diabetes": ("regression", ESTIMATOR_COUNTS),
    "friedman1": ("regression", ESTIMATOR_COUNTS),
}
CASES = {
    **PRIMARY_CASES,
    "friedman1_missing": ("regression", (8,)),
    "categorical_clean": ("classification", (4,)),
    "categorical_missing": ("classification", (4,)),
    "ecoc_12": ("classification", (1, 4)),
}
STOCK_CASES = {
    **CASES,
    "digits": ("classification", ESTIMATOR_COUNTS),
}


def stock_cases(data: Mapping[str, np.ndarray]) -> tuple[str, ...]:
    """Return the stock comparison cases present in the input archive."""
    return tuple(STOCK_CASES if "digits_x_train" in data else CASES)


def _prepare(run_dir: Path, *, digits: bool = False) -> None:
    rng = np.random.default_rng(SEED)
    continuous = rng.normal(size=(160, 4))
    category = rng.integers(0, 5, size=160)
    categorical = np.column_stack([category, continuous])
    labels = (continuous[:, 0] + 0.75 * (category - 2) > 0).astype(np.int64)
    friedman = make_friedman1(n_samples=240, noise=1.0, random_state=SEED)
    datasets = {
        "breast_cancer": load_breast_cancer(return_X_y=True),
        "iris": load_iris(return_X_y=True),
        "diabetes": load_diabetes(return_X_y=True),
        "friedman1": friedman,
        "friedman1_missing": friedman,
        "categorical_clean": (categorical, labels),
        "categorical_missing": (categorical, labels),
        "ecoc_12": make_classification(
            n_samples=240,
            n_features=12,
            n_informative=8,
            n_redundant=0,
            n_classes=12,
            n_clusters_per_class=1,
            flip_y=0,
            random_state=SEED,
        ),
    }
    if digits:
        datasets["digits"] = load_digits(return_X_y=True)
    data = {}
    for name, (x, y) in datasets.items():
        classification = STOCK_CASES[name][0] == "classification"
        train, query = train_test_split(
            np.arange(len(y)),
            test_size=0.3,
            random_state=0,
            stratify=y if classification else None,
        )
        x_train, x_query = (
            x[train].astype(np.float32),
            x[query].astype(np.float32),
        )
        if name == "friedman1_missing":
            x_train[::7, 0] = np.nan
            x_query[::5, 0] = np.nan
        if name == "categorical_missing":
            x_train[::9, 0] = np.nan
            x_query[::5, 0] = np.nan
            x_query[2::5, 0] = 5
        dtype = np.int64 if classification else np.float32
        data[f"{name}_x_train"] = x_train
        data[f"{name}_x_query"] = x_query
        data[f"{name}_y_train"] = y[train].astype(dtype)
        data[f"{name}_y_query"] = y[query].astype(dtype)
        data[f"{name}_query_rows"] = query
    save = np.savez_compressed if digits else np.savez
    save(run_dir / "inputs.npz", **data)


def _inputs(
    data: Mapping[str, np.ndarray], name: str
) -> tuple[np.ndarray | DataFrame, np.ndarray | DataFrame, np.ndarray]:
    x_train = data[f"{name}_x_train"]
    x_query = data[f"{name}_x_query"]
    if name.startswith("categorical_"):
        import pandas as pd

        columns = [
            "category",
            *[f"num_{i}" for i in range(x_train.shape[1] - 1)],
        ]
        x_train = pd.DataFrame(x_train, columns=columns).astype(
            {"category": "category"}
        )
        x_query = pd.DataFrame(x_query, columns=columns).astype(
            {"category": "category"}
        )
    return x_train, x_query, data[f"{name}_y_train"]


def _upstream(
    run_dir: Path,
    cases: dict[str, tuple[str, tuple[int, ...]]],
    device: str,
    resume: bool,
) -> None:
    from causilo import CausiloClassifier, CausiloRegressor  # noqa: PLC0415

    data = np.load(run_dir / "inputs.npz")
    output_path = run_dir / "upstream.npz"
    outputs = _resume_outputs(output_path, resume)
    for name, (task, counts) in cases.items():
        x_train, x_query, y = _inputs(data, name)
        classification = task == "classification"
        estimator = CausiloClassifier if classification else CausiloRegressor
        checkpoint = (
            ROOT
            / "weights"
            / ("classifier" if classification else "regressor")
        )
        for count in counts:
            key = f"{name}_{count}"
            if f"{key}_values" in outputs:
                continue
            model = estimator(
                n_estimators=count,
                random_state=SEED,
                device=device,
                checkpoint_path=checkpoint,
            ).fit(x_train, y)
            if classification:
                outputs[f"{key}_values"] = model.predict_proba(x_query)
                outputs[f"{key}_columns"] = model.classes_.astype(str)
                if len(model.classes_) <= 10:
                    outputs[f"{key}_raw"] = model.predict_logits(x_query)
            else:
                outputs[f"{key}_values"] = model.predict(
                    x_query, output_type="raw"
                )
            print("upstream", key, outputs[f"{key}_values"].shape, flush=True)
            np.savez_compressed(output_path, **outputs)


def _resume_outputs(path: Path, resume: bool) -> dict[str, np.ndarray]:
    if resume and path.exists():
        with np.load(path) as saved:
            return dict(saved)
    return {}


def _sdm(
    run_dir: Path,
    cases: dict[str, tuple[str, tuple[int, ...]]],
    device: str,
    resume: bool,
    autocast: bool,
) -> None:
    from sdm import Stype, TableTensor  # noqa: PLC0415
    from sdm.models.causilov1_5 import CausiloV1_5  # noqa: PLC0415
    from sdm.processing import AverageEstimators  # noqa: PLC0415

    data = np.load(run_dir / "inputs.npz")
    output_path = run_dir / ("sdm_amp.npz" if autocast else "sdm.npz")
    outputs = _resume_outputs(output_path, resume)
    weights = ROOT / "weights"
    with patch(
        "sdm.models.causilov1_5.model.download_checkpoint",
        side_effect=lambda *, filename, **kwargs: weights / filename,
    ):
        model = CausiloV1_5(
            pretrained=True, accept_license=True, device=device
        )

    for name, (task, counts) in cases.items():
        x_train, x_query, y = _inputs(data, name)
        if name.startswith("categorical_"):
            stypes = {
                col: Stype.categorical
                if col == "category"
                else Stype.numerical
                for col in x_train.columns
            }
            x_train = TableTensor.from_pandas(x_train, stypes, device=device)
            x_query = TableTensor.from_pandas(x_query, stypes, device=device)
        else:
            x_train = torch.from_numpy(x_train).to(device)
            x_query = torch.from_numpy(x_query).to(device)
        y = torch.from_numpy(y).to(device).unsqueeze(-1)
        reverse = torch.arange(len(x_query) - 1, -1, -1, device=device)
        for count in counts:
            key = f"{name}_{count}"
            if f"{key}_values" in outputs:
                continue
            print("sdm", key, "running", flush=True)
            with torch.autocast(device, dtype=torch.float16, enabled=autocast):
                serial = model(
                    x_train,
                    y,
                    x_query,
                    num_estimators=count,
                    generator=torch.Generator(device=device).manual_seed(SEED),
                )
                outputs[f"{key}_values"] = (
                    serial.numerical.float().cpu().numpy()
                )
                outputs[f"{key}_columns"] = np.asarray(
                    serial.numerical_columns
                )
                model.fit(
                    x_train,
                    y,
                    num_estimators=count,
                    generator=torch.Generator(device=device).manual_seed(SEED),
                )
                cached = model.predict(x_query[reverse])
                assert cached.numerical_columns == serial.numerical_columns
                outputs[f"{key}_cached"] = (
                    cached.numerical.flip(0).float().cpu().numpy()
                )
                model.clear()
                if task == "classification" and serial.size(-1) <= 10:
                    logits_recipe = model.default_recipe()
                    logits_recipe.output = AverageEstimators()
                    logits = model(
                        x_train,
                        y,
                        x_query,
                        num_estimators=count,
                        recipe=logits_recipe,
                        generator=torch.Generator(device=device).manual_seed(
                            SEED
                        ),
                    )
                    torch.testing.assert_close(
                        logits.numerical.float().softmax(-1),
                        serial.numerical.float(),
                        atol=1e-6,
                        rtol=1e-4,
                    )
                    outputs[f"{key}_raw"] = (
                        logits.numerical.float().cpu().numpy()
                    )
            print("sdm", key, serial.numerical.shape, flush=True)
            np.savez_compressed(output_path, **outputs)


def _report(
    run_dir: Path,
    cases: dict[str, tuple[str, tuple[int, ...]]],
    autocast: bool,
) -> None:
    data = np.load(run_dir / "inputs.npz")
    upstream_outputs = np.load(run_dir / "upstream.npz")
    sdm_outputs = np.load(run_dir / ("sdm_amp.npz" if autocast else "sdm.npz"))
    print(
        "name,requested,rows,raw_mae,raw_max,probability_mae,probability_max,upstream_score,sdm_score,label_changes,cached_max"
    )
    for name, (task, counts) in cases.items():
        y = data[f"{name}_y_query"]
        for count in counts:
            key = f"{name}_{count}"
            ref = upstream_outputs[f"{key}_values"]
            actual = sdm_outputs[f"{key}_values"]
            cached = sdm_outputs[f"{key}_cached"]
            assert ref.shape == actual.shape == cached.shape
            assert all(
                np.isfinite(values).all() for values in (ref, actual, cached)
            )
            raw_mae = raw_max = prob_mae = prob_max = label_changes = ""
            if task == "classification":
                labels = upstream_outputs[f"{key}_columns"]
                np.testing.assert_array_equal(
                    labels, sdm_outputs[f"{key}_columns"]
                )
                for values in (ref, actual, cached):
                    np.testing.assert_allclose(
                        values.sum(axis=-1), 1, atol=1e-6
                    )
                old, new = (
                    labels[values.argmax(axis=-1)].astype(y.dtype)
                    for values in (ref, actual)
                )
                scores = (np.mean(old == y), np.mean(new == y))
                label_changes = np.count_nonzero(old != new)
                prob_delta = np.abs(ref - actual)
                prob_mae, prob_max = prob_delta.mean(), prob_delta.max()
                if f"{key}_raw" in upstream_outputs:
                    delta = np.abs(
                        upstream_outputs[f"{key}_raw"]
                        - sdm_outputs[f"{key}_raw"]
                    )
                    raw_mae, raw_max = delta.mean(), delta.max()
            else:
                np.testing.assert_array_equal(
                    sdm_outputs[f"{key}_columns"],
                    [f"q{i:03d}" for i in range(1, 1000)],
                )
                assert (np.diff(actual, axis=-1) >= 0).all()
                delta = np.abs(ref - actual)
                raw_mae, raw_max = delta.mean(), delta.max()
                scores = tuple(
                    np.sqrt(np.mean((values[:, 499] - y) ** 2))
                    for values in (ref, actual)
                )
            row = (
                name,
                count,
                len(y),
                raw_mae,
                raw_max,
                prob_mae,
                prob_max,
                *scores,
                label_changes,
                np.abs(cached - actual).max(),
            )
            print(
                ",".join(
                    f"{v:.9g}"
                    if isinstance(v, (float, np.floating))
                    else str(v)
                    for v in row
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "upstream", "sdm", "report")
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument(
        "--digits",
        action="store_true",
        help="Include Digits in the prepared inputs",
    )
    parser.add_argument(
        "--autocast", action="store_true", help="Use SDM CUDA FP16 autocast"
    )
    options = parser.parse_args()
    options.run_dir.mkdir(parents=True, exist_ok=True)
    cases = PRIMARY_CASES if options.primary_only else CASES
    if options.command == "prepare":
        _prepare(options.run_dir, digits=options.digits)
    elif options.command == "upstream":
        _upstream(options.run_dir, cases, options.device, options.resume)
    elif options.command == "sdm":
        _sdm(
            options.run_dir,
            cases,
            options.device,
            options.resume,
            options.autocast,
        )
    else:
        _report(options.run_dir, cases, options.autocast)
