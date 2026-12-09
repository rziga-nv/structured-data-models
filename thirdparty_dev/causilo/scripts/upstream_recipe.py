"""Standalone SDM processors for Causilo 1.5's native prediction recipe."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from causilo.v1_5.data.columns import CanonicalColumns
from causilo.v1_5.data.encoding import FeatureEncoder
from causilo.v1_5.data.ensemble import EnsemblePlan, make_ensemble_plan
from causilo.v1_5.data.feature_views import FeatureViews
from causilo.v1_5.execution.outputs import classification_probabilities
from sklearn.preprocessing import StandardScaler

import sdm.processing as sp
from sdm import CategoricalTensor, EnsembleTable, Recipe, Stype, TableTensor
from sdm.processing import (
    EnsembleInvertibleMixin,
    EnsembleProcessor,
    Processor,
)


@dataclass
class _Features:
    columns: CanonicalColumns | None = None
    plan: EnsemblePlan | None = None


def _members(table: TableTensor) -> EnsembleTable:
    return EnsembleTable(
        groups=(table,), locations=tuple((0, i) for i in range(table.size(0)))
    )


def _numerical(values: np.ndarray, table: TableTensor) -> TableTensor:
    values = np.require(values, requirements="W")
    return TableTensor.from_tensor(torch.from_numpy(values).to(table.device))


class _EncodeFeatures(EnsembleProcessor):
    handles_stypes = (Stype.numerical, Stype.categorical)
    requires_fit = True

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self._fit_encode(ensemble_table)

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        values = self._fit_encode(ensemble_table)
        return EnsembleTable.from_table(
            _numerical(values, ensemble_table[0]),
            num_members=len(ensemble_table),
        )

    def _fit_encode(self, ensemble_table: EnsembleTable) -> np.ndarray:
        table = self._shared_table(ensemble_table)
        self._encoder, values = FeatureEncoder.fit(table.to_pandas())
        return values

    def _transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        table = self._shared_table(ensemble_table)
        values = self._encoder.transform(table.to_pandas())
        return EnsembleTable.from_table(
            _numerical(values, table), num_members=len(ensemble_table)
        )

    @staticmethod
    def _shared_table(ensemble_table: EnsembleTable) -> TableTensor:
        table = ensemble_table[0]
        if len(set(ensemble_table._locations)) != 1 or table.dim() != 2:
            raise ValueError(
                "The upstream recipe requires one shared feature table"
            )
        return table


class _CanonicalizeColumns(EnsembleProcessor):
    handles_stypes = (Stype.numerical,)
    requires_fit = True

    def __init__(self, features: _Features) -> None:
        super().__init__()
        self._features = features

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        values = ensemble_table[0].numerical.cpu().numpy()
        self._features.columns = CanonicalColumns.fit(
            values, effective_rows=len(values)
        )

    def _transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        columns = self._features.columns
        assert columns is not None
        table = ensemble_table[0]
        values = columns.transform(table.numerical.cpu().numpy())
        return EnsembleTable.from_table(
            _numerical(values, table), num_members=len(ensemble_table)
        )


class _NormalizeFeatureViews(sp.TargetAwareEnsembleProcessor):
    handles_stypes = (Stype.numerical,)
    requires_fit = True

    def __init__(self, features: _Features, random_state: int) -> None:
        super().__init__()
        self._features = features
        self._random_state = random_state

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self._fit_views(ensemble_table, generator=generator, retain=False)

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        views = self._fit_views(
            ensemble_table, generator=generator, retain=True
        )
        assert views is not None
        return self._route_views(views, ensemble_table)

    def _fit_views(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None,
        retain: bool,
    ) -> tuple[np.ndarray, ...] | None:
        assert self._target is not None
        assert self._features.columns is not None
        categorical = self._target[0].categorical
        classes = (
            int((categorical.code.unique() >= 0).sum())
            if categorical.size(-1)
            else None
        )
        plan = make_ensemble_plan(
            n_features=self._features.columns.n_groups,
            n_classes=classes,
            n_estimators=len(ensemble_table),
            random_state=self._random_state
            if generator is None
            else generator.initial_seed(),
        )
        self._features.plan = plan
        values = ensemble_table[0].numerical.cpu().numpy()
        self._normalizer, views = FeatureViews.fit_transform(
            values, view_count=max(plan.feature_views) + 1, retain=retain
        )
        return views

    def _transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        values = ensemble_table[0].numerical.cpu().numpy()
        return self._route_views(
            self._normalizer.transform(values), ensemble_table
        )

    def _route_views(
        self, views: tuple[np.ndarray, ...], ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        plan = self._features.plan
        assert plan is not None
        # SDM allocates slots before preprocessing. Reuse views for excess
        # slots and discard those predictions on output.
        view_ids = tuple(
            plan.feature_views[i % len(plan.feature_views)]
            for i in range(len(ensemble_table))
        )
        return EnsembleTable.from_tables(
            [_numerical(view, ensemble_table[0]) for view in views], view_ids
        )


class _FlipFeatures(EnsembleProcessor):
    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def __init__(self, features: _Features) -> None:
        super().__init__()
        self._features = features

    def _transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        plan, columns = self._features.plan, self._features.columns
        assert plan is not None
        assert columns is not None
        signs = plan.feature_signs[:, columns.groups]
        signs = signs[np.arange(len(ensemble_table)) % len(signs)]
        table = torch.stack(tuple(ensemble_table), dim=0)
        values = table.numerical * torch.from_numpy(signs).to(
            table.device
        ).unsqueeze(-2)
        return _members(table.replace_blocks(numerical=values))


class _ShiftClasses(EnsembleProcessor):
    handles_stypes = (Stype.categorical,)
    requires_fit = True

    def __init__(self, random_state: int) -> None:
        super().__init__()
        self._random_state = random_state

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        classes = ensemble_table[0].categorical.categories[0].numel()
        rng = random.Random(
            self._random_state
            if generator is None
            else generator.initial_seed()
        )
        self._shifts = (0, *rng.sample(range(1, classes), classes - 1))

    def _transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        tables = []
        for i, table in enumerate(ensemble_table):
            categorical = table.categorical
            classes = categorical.categories[0]
            shift = self._shifts[i % len(self._shifts)]
            code = (categorical.code - shift) % classes.numel()
            code = torch.where(categorical.code >= 0, code, categorical.code)
            indices = (
                torch.arange(classes.numel(), device=table.device) + shift
            ) % classes.numel()
            tables.append(
                table.replace_blocks(
                    categorical=CategoricalTensor(
                        code=code, categories=(classes[indices],)
                    )
                )
            )
        return EnsembleTable.from_tables(tables, range(len(tables)))


class _StandardizeTargets(EnsembleInvertibleMixin, EnsembleProcessor):
    handles_stypes = (Stype.numerical,)
    requires_fit = True

    def __init__(self, scaler: StandardScaler) -> None:
        super().__init__()
        self._scaler = scaler

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self._scaler.fit(ensemble_table[0].numerical.double().cpu().numpy())

    def _transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        table = ensemble_table[0]
        values = self._scaler.transform(table.numerical.double().cpu().numpy())
        transformed = table.replace_blocks(
            numerical=torch.from_numpy(values.astype(np.float32)).to(
                table.device
            )
        )
        return EnsembleTable.from_table(
            transformed, num_members=len(ensemble_table)
        )

    def _inverse_transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        # Restore target units once, after the float64 reduction.
        return ensemble_table


class _FlipTargets(EnsembleInvertibleMixin, EnsembleProcessor):
    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def _transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        table = torch.stack(tuple(ensemble_table), dim=0)
        signs = 1 - 2 * (
            torch.arange(len(ensemble_table), device=table.device) % 2
        )
        return _members(
            table.replace_blocks(
                numerical=table.numerical * signs[:, None, None]
            )
        )

    def _inverse_transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        # Sorting the negated values gives the complementary quantiles.
        return self._transform_ensemble(ensemble_table)


class _ReduceMembers(EnsembleProcessor):
    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def __init__(self, features: _Features) -> None:
        super().__init__()
        self._features = features

    def _transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        stacked = torch.stack(tuple(ensemble_table), dim=0)
        return EnsembleTable.from_table(
            self._transform(stacked), num_members=1
        )

    def _transform(self, table: TableTensor) -> TableTensor:
        plan = self._features.plan
        assert plan is not None
        outputs = table.numerical[: len(plan.feature_views)].cpu().numpy()
        values = self._reduce(outputs, plan)
        return TableTensor.from_tensor(
            torch.from_numpy(values).to(table.device),
            columns=table.numerical_columns,
        )

    def _reduce(self, values: np.ndarray, plan: EnsemblePlan) -> np.ndarray:
        raise NotImplementedError


class _ReduceProbabilities(_ReduceMembers):
    def _reduce(self, values: np.ndarray, plan: EnsemblePlan) -> np.ndarray:
        # SDM has already aligned class columns to the first member.
        orders = np.broadcast_to(
            np.arange(values.shape[-1]), (len(values), values.shape[-1])
        )
        return classification_probabilities(values, orders)


class _ReduceQuantiles(_ReduceMembers):
    def _reduce(self, values: np.ndarray, plan: EnsemblePlan) -> np.ndarray:
        trim = plan.trim_count
        if trim:
            values = np.sort(values, axis=0)[trim:-trim]
        return values.mean(axis=0, dtype=np.float64)


class _RestoreTargetScale(Processor):
    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def __init__(self, scaler: StandardScaler) -> None:
        super().__init__()
        self._scaler = scaler

    def _transform(self, table: TableTensor) -> TableTensor:
        values = table.numerical.cpu().numpy()
        restored = self._scaler.inverse_transform(values.reshape(-1, 1))
        return table.replace_blocks(
            numerical=torch.from_numpy(restored.reshape(values.shape)).to(
                table.device
            )
        )


def upstream_recipe(*, random_state: int = 42) -> Recipe:
    """Build a Causilo recipe for any shared context with native targets.

    Args:
        random_state: Ensemble seed used when SDM receives no generator.
    """
    features = _Features()
    scaler = StandardScaler()
    return Recipe(
        features=[
            _EncodeFeatures(),
            _CanonicalizeColumns(features),
            _NormalizeFeatureViews(features, random_state),
            _FlipFeatures(features),
        ],
        target=sp.StypeDispatch(
            categorical=[
                sp.AlignCategories(sort_by="value"),
                _ShiftClasses(random_state),
            ],
            numerical=[_StandardizeTargets(scaler), _FlipTargets()],
        ),
        output=sp.TaskDispatch(
            classification=_ReduceProbabilities(features),
            regression=[
                sp.SortQuantiles(),
                _ReduceQuantiles(features),
                _RestoreTargetScale(scaler),
            ],
        ),
    )
