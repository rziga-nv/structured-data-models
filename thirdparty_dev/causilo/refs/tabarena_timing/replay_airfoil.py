"""Measure uncached validation forwards and TabArena wall time on airfoil r0f0."""

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import tabarena
import torch
from autogluon.core.metrics import get_metric
from autogluon.core.models import AbstractModel
from tabarena.benchmark.exec_models.autogluon import AGModelWrapper, AGSingleBagWrapper
from tabarena.benchmark.validation_protocol import TABARENA_V0PT1_VALIDATION_PROTOCOL
from torch.profiler import ProfilerActivity, profile, record_function


def model_config(path: str) -> tuple[type[AbstractModel], dict[str, Any]]:
    if path in {"repo-outer", "repo-bagged"}:
        from benchmark.tabular.model import SDMKumoTabularMediumModel

        if path == "repo-outer":
            return SDMKumoTabularMediumModel, {}
        return SDMKumoTabularMediumModel, {
            "kv_cache": False,
            "ag.refit_hyperparameters": {"kv_cache": True},
            "ag_args_ensemble": {"refit_folds": True},
        }

    # Load the pinned model adapter without importing the leaderboard simulator.
    package = "causilo" if path == "upstream" else "kumo_tabular"
    package_name = f"tabarena.models.{package}"
    spec = ModuleSpec(package_name, loader=None, is_package=True)
    spec.submodule_search_locations = [
        str(Path(tabarena.__file__).parent / "models" / package)
    ]
    sys.modules[package_name] = module_from_spec(spec)

    if path == "upstream":
        from tabarena.models.causilo.model import Causilo15Model

        return Causilo15Model, {"n_estimators": 8}

    from tabarena.models.kumo_tabular import _estimators
    from tabarena.models.kumo_tabular.model import KumoTabularMediumModel

    if path == "kumo":
        return KumoTabularMediumModel, {
            "num_estimators": 8,
            "cache_context": False,
            "ag.refit_hyperparameters": {"cache_context": True},
        }

    # Current SDM removed this private keyword. The airfoil columns remain
    # numerical under both versions' low-cardinality rules.
    import sdm

    infer_stypes = sdm.infer_stypes

    def infer_current_stypes(
        table: pd.DataFrame, *, _low_cardinality: str = "infer", **kwargs: Any
    ) -> dict:
        return infer_stypes(table, **kwargs)

    sdm.infer_stypes = infer_current_stypes

    if path == "kumo-current":
        # The historical adapter loads checkpoint keys directly. Current SDM's
        # public loader remaps keys moved by attention backend changes.
        from sdm.models import KumoTabular

        def load_kumo(task: str, size: str, device: str) -> torch.nn.Module:
            return KumoTabular(task=task, size=size, device=device).models[task]

        _estimators.load_network = load_kumo
        return KumoTabularMediumModel, {
            "num_estimators": 8,
            "cache_context": False,
            "ag.refit_hyperparameters": {"cache_context": True},
        }

    from sdm.models.causilov1_5 import CausiloV1_5

    def load_causilo(task: str, size: str, device: str) -> torch.nn.Module:
        return CausiloV1_5(
            task=task, device=device, accept_license=True
        ).models[task]

    def build_causilo(
        task: str, size: str, network: torch.nn.Module
    ) -> CausiloV1_5:
        estimator = CausiloV1_5(task=task, pretrained=False, device="meta")
        estimator.models[task] = network
        return estimator.eval()

    # The Kumo wrapper still handles preprocessing, context storage,
    # estimator construction, device transfers and quantile readout.
    _estimators.load_network = load_causilo
    _estimators.build_estimator = build_causilo
    # AutoGluon persists model classes by module and name.
    return KumoTabularMediumModel, {
        "num_estimators": 8,
        "cache_context": False,
        # Kumo's memory estimator depends on Kumo-specific attention modules.
        # Kumo's auto policy uses all eight members on this dataset.
        "estimator_batch_size": 8,
    }


def row_id(frame: pd.DataFrame) -> str:
    rows = frame.index.to_numpy(dtype="int64", copy=False)
    return hashlib.sha256(rows.tobytes()).hexdigest()[:16]


def replay(
    model_class: type[AbstractModel],
    params: dict[str, Any],
    path: str,
    split: tuple,
    *,
    warm: bool,
    breakdown: bool,
    trace_file: Path | None = None,
    trace_fold: int = 1,
) -> dict[str, Any]:
    _, x, y, q, truth = split
    phases = []
    repository_model = path in {"repo-outer", "repo-bagged"}
    original_fit = model_class._fit
    original_predict = model_class._predict_proba
    if path == "upstream":
        from causilo.v1_5.execution.runner import ModelRunner

        upstream_forward = ModelRunner._predict_direct

    def timed_fit(
        child: AbstractModel, X: pd.DataFrame, y: pd.Series, *args: Any, **kwargs: Any
    ) -> Any:
        torch.cuda.synchronize()
        start = perf_counter()
        result = original_fit(child, X, y, *args, **kwargs)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        phase = "refit" if len(X) == len(x) else "validation_fit"
        if path == "repo-outer":
            phase = "fit"
        phases.append({
            "phase": phase,
            "rows": len(X),
            "rows_id": row_id(X),
            "seconds": seconds,
        })
        return result

    def timed_predict(child: AbstractModel, X: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        is_validation = len(X) < len(q)
        measure_network = is_validation or repository_model
        fold = 1 + sum(phase["phase"] == "validation_predict" for phase in phases)
        capture_trace = (is_validation or path == "repo-outer") and trace_file is not None and fold == trace_fold
        calls = []
        component_times = {}
        active_component = "other"
        gc_times: dict[str, float] = defaultdict(float)
        gc_starts = {}
        gc_scopes = {}
        core_scopes = []

        def span(name: str):
            return record_function(name) if capture_trace else nullcontext()

        def record_collection(phase: str, info: dict[str, int]) -> None:
            generation = info["generation"]
            if phase == "start":
                gc_starts[generation] = (perf_counter(), active_component)
                if capture_trace:
                    scope = span(f"Python garbage collection (generation {generation})")
                    scope.__enter__()
                    gc_scopes[generation] = scope
            elif generation in gc_starts:
                if capture_trace:
                    gc_scopes.pop(generation).__exit__(None, None, None)
                start, component = gc_starts.pop(generation)
                gc_times[component] += perf_counter() - start

        def measure_component(
            label: str, function: Callable[..., Any], sync: bool
        ) -> Callable[..., Any]:
            def timed(*args: Any, **kwargs: Any) -> Any:
                nonlocal active_component
                if sync:
                    torch.cuda.synchronize()
                start = perf_counter()
                previous_component = active_component
                active_component = label
                try:
                    with span(label):
                        output = function(*args, **kwargs)
                        if sync:
                            torch.cuda.synchronize()
                finally:
                    active_component = previous_component
                component_times[label] = component_times.get(label, 0.0) + perf_counter() - start
                return output

            return timed

        def start_core(table: torch.Tensor, targets: torch.Tensor) -> torch.cuda.Event:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            calls.append((begin, end, list(table.shape), list(targets.shape), str(table.dtype)))
            return end

        def forward_pre(
            _: torch.nn.Module, args: tuple, kwargs: dict[str, Any]
        ) -> None:
            table, targets = args[:2] if len(args) >= 2 else (kwargs["x"], kwargs["y"])
            if capture_trace:
                scope = span("network forward")
                scope.__enter__()
                core_scopes.append(scope)
            start_core(table, targets)

        def forward_post(*_: Any) -> None:
            calls[-1][1].record()
            if capture_trace:
                core_scopes.pop().__exit__(None, None, None)

        def forward_upstream(
            runner: Any, table: torch.Tensor, targets: torch.Tensor, **kwargs: Any
        ) -> torch.Tensor:
            with span("network forward"):
                end = start_core(table, targets)
                output = upstream_forward(runner, table, targets, **kwargs)
                end.record()
            return output

        # Hook setup is outside the wall timer. Events bracket the core on
        # the active CUDA stream. The wall timer includes synchronization.
        with ExitStack() as hooks:
            if measure_network and (breakdown or capture_trace):
                gc.callbacks.append(record_collection)
                hooks.callback(gc.callbacks.remove, record_collection)
                if path == "upstream":
                    from causilo.v1_5.data.dataset import PreparedDataset
                    from causilo.v1_5.execution import prediction

                    components = (
                        ("dataframe_preprocess", model_class, "preprocess", False),
                        ("query_prepare", PreparedDataset, "query_table", False),
                        ("join_context", prediction, "join_context", False),
                        ("output_reduction", prediction, "trimmed_regression_predictions", True),
                    )
                else:
                    from sdm import TableTensor
                    from sdm.processing.execution import RecipeExecution

                    components = (
                        ("query_tensorization", TableTensor, "from_pandas", True),
                        ("recipe_context", RecipeExecution, "fit_transform", True),
                        ("recipe_query", RecipeExecution, "transform", True),
                        ("recipe_output", RecipeExecution, "transform_output", True),
                        ("inverse_target", RecipeExecution, "inverse_transform_target", True),
                    )
                    if not repository_model:
                        from tabarena.models.kumo_tabular._estimators import FittedNetwork

                        components += (
                            ("wrapper_construction", FittedNetwork, "estimator", False),
                            ("context_transfer", model_class, "_uncached_context", True),
                        )
                for label, cls, method, sync in components:
                    hooks.enter_context(patch.object(
                        cls, method, measure_component(label, getattr(cls, method), sync)
                    ))
            if is_validation and path == "upstream":
                hooks.enter_context(patch.object(ModelRunner, "_predict_direct", forward_upstream))
            elif measure_network:
                network = (
                    child.model.models["regression"]
                    if repository_model
                    else child.model.network
                )
                pre = network.register_forward_pre_hook(forward_pre, with_kwargs=True)
                post = network.register_forward_hook(forward_post)
                hooks.callback(pre.remove)
                hooks.callback(post.remove)
            torch.cuda.synchronize()
            profiler = (
                profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
                if capture_trace else nullcontext()
            )
            with profiler, span("validation prediction" if is_validation else "test prediction"):
                start = perf_counter()
                result = original_predict(child, X, **kwargs)
                torch.cuda.synchronize()
                seconds = perf_counter() - start

        if capture_trace:
            profiler.export_chrome_trace(str(trace_file))

        if is_validation:
            assert len(calls) == 1 and calls[0][2][0] == 8, calls
            assert calls[0][2][1] == len(x) and calls[0][3][1] == len(x) - len(X), calls
        phases.append({
            "phase": "validation_predict" if is_validation else "test_predict",
            "rows": len(X),
            "rows_id": row_id(X),
            "seconds": seconds,
            "components_s": component_times,
            "python_gc_s": sum(gc_times.values()),
            "python_gc_by_component_s": dict(gc_times),
            "network_calls": [
                {"seconds": begin.elapsed_time(end) / 1000, "shape": shape,
                 "target_shape": target_shape, "input_dtype": dtype}
                for begin, end, shape, target_shape, dtype in calls
            ],
        })
        return result

    with tempfile.TemporaryDirectory() as output_dir:
        wrapper_kwargs = {
            "model_cls": model_class,
            "problem_type": "regression",
            "eval_metric": get_metric("rmse", problem_type="regression"),
            "fit_kwargs": {"num_cpus": 8, "num_gpus": 1},
        }
        if path == "repo-outer":
            wrapper = AGModelWrapper(hyperparameters=params, **wrapper_kwargs)
        else:
            wrapper = AGSingleBagWrapper(
                model_hyperparameters=params,
                validation_protocol=TABARENA_V0PT1_VALIDATION_PROTOCOL,
                init_kwargs={"path": output_dir, "verbosity": 2},
                **wrapper_kwargs,
            )
        if warm:
            report = wrapper.warmup_fn()
            print("Warm-up", report.status, flush=True)
            assert report.status == "ok", report

        with (
            patch.object(model_class, "_fit", timed_fit),
            patch.object(model_class, "_predict_proba", timed_predict),
        ):
            result = wrapper.fit_custom(X=x, y=y, X_test=q, split_seed=0)
        if path == "repo-outer":
            child = wrapper.model
        else:
            bag = wrapper._load_model()
            assert wrapper.predictor._trainer.k_fold == 8 and len(bag.models) == 1
            child = bag.load_child(bag.models[0])
        if repository_model:
            assert child._kv_cache and child.model._cache is not None
        elif path in {"kumo", "kumo-current"}:
            assert child.model.cache is not None
        elif path == "sdm-causilo":
            assert child.model.cache is None
        else:
            assert not child.model.use_kv_cache

        prediction = np.asarray(result["predictions"], dtype="float64")
        assert prediction.shape == (len(q),) and np.isfinite(prediction).all()
        validation = [phase for phase in phases if phase["phase"] == "validation_predict"]
        if path == "repo-outer":
            assert not validation and sum(phase["phase"] == "fit" for phase in phases) == 1
        else:
            assert len(validation) == 8 and sum(phase["rows"] for phase in validation) == len(x)
            assert sum(phase["phase"] == "refit" for phase in phases) == 1
        assert sum(phase["phase"] == "test_predict" for phase in phases) == 1
        wrapper.cleanup()
        return {
            "fit_s": result["time_train_s"],
            "test_predict_s": result["time_infer_s"],
            "rmse": float(np.mean((prediction - truth.to_numpy(dtype="float64")) ** 2) ** 0.5),
            "phases": phases,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", choices=("kumo", "upstream", "sdm-causilo", "kumo-current", "repo-outer", "repo-bagged")
    )
    parser.add_argument("split_pickle", type=Path, help="Local pickle of the OpenML r0f0 split")
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--breakdown", action="store_true")
    parser.add_argument("--trace-file", type=Path, help="Export one separate Chrome profiler trace")
    parser.add_argument("--trace-fold", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()

    split = pd.read_pickle(args.split_pickle)
    name, x, _, q, _ = split
    assert (name, x.shape, q.shape) == ("airfoil_self_noise", (1002, 5), (501, 5))
    torch.set_num_threads(8)
    print(args.path, torch.cuda.get_device_name(), torch.__version__, flush=True)
    model_class, params = model_config(args.path)
    if args.path != "repo-outer":
        params.setdefault("ag_args_ensemble", {}).update(
            model_random_seed=0, vary_seed_across_folds=True
        )
    if args.path in {"repo-outer", "repo-bagged"}:
        os.environ["SDM_ENABLE_CATEGORY_CHECKS"] = "0"

    runs = []
    for repeat in range(args.repeats):
        run = replay(
            model_class, params, args.path, split,
            warm=repeat == 0, breakdown=args.breakdown,
            trace_file=args.trace_file if repeat == 0 else None, trace_fold=args.trace_fold,
        )
        runs.append(run)
        args.output.write_text(json.dumps(runs, indent=2) + "\n")
        print(repeat + 1, "fit", run["fit_s"], "predict", run["test_predict_s"], "RMSE", run["rmse"], flush=True)


if __name__ == "__main__":
    main()
