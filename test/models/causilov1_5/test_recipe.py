# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm import EnsembleTable, TableTensor
from sdm.models.causilov1_5.recipe import default_recipe
from sdm.processing.execution import RecipeExecution


@pytest.mark.parametrize(
    "views",
    [
        (0,),
        (0, 0, 1, 1),
        (0, 0, 0, 1, 1),
        (0, 0, 0, 0, 1, 1, 2, 2),
    ],
)
def test_default_recipe_assigns_feature_views(views: tuple[int, ...]) -> None:
    context = TableTensor.from_tensor(
        torch.tensor(
            [0.0, -1.0, 0.7, 2.0, 2.0, 4.0, -3.0, 0.7, 9.0],
            dtype=torch.float64,
        ).unsqueeze(-1)
    )
    query = TableTensor.from_tensor(torch.tensor([[3.0]], dtype=torch.float64))
    features = default_recipe().features.fit_ensemble(
        EnsembleTable.from_table(context, num_members=len(views))
    )
    output = features.transform_ensemble(
        EnsembleTable.from_table(query, num_members=len(views))
    )

    # Base, robust, and rank views of the query from the pinned reference.
    expected = torch.tensor([0.43566012, 1.07380807, 0.72981292])
    actual = torch.stack(
        [output[i].numerical.squeeze() for i in range(len(output))]
    )
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual.abs(), expected[list(views)])


def test_default_recipe_aligns_shifted_class_logits() -> None:
    execution = RecipeExecution(default_recipe())
    members = execution.fit_transform(
        x=torch.arange(3.0).unsqueeze(-1),
        y=torch.tensor([[20], [10], [30]]),
        related_tables=None,
        num_members=4,
    )
    orders = [
        tuple(member.y.categorical.categories[0].tolist())
        for member in members
    ]
    assert orders[0] == (10, 20, 30)
    assert len(set(orders)) == 3

    logits = [
        TableTensor.from_tensor(
            torch.tensor([order], dtype=torch.float32) / 10,
            columns=tuple(map(str, order)),
        )
        for order in orders
    ]
    output = execution.transform_output(logits)

    assert output.numerical_columns == ("10", "20", "30")
    torch.testing.assert_close(
        output.numerical, torch.tensor([[1.0, 2.0, 3.0]]).softmax(dim=-1)
    )


def test_default_recipe_restores_flipped_quantiles_before_averaging() -> None:
    execution = RecipeExecution(default_recipe())
    members = execution.fit_transform(
        x=torch.tensor([[0.0], [1.0]]),
        y=torch.tensor([[1.0], [3.0]]),
        related_tables=None,
        num_members=2,
    )
    standardized = torch.tensor([[-1.0], [1.0]])
    torch.testing.assert_close(members[0].y.numerical, standardized)
    torch.testing.assert_close(members[1].y.numerical, -standardized)

    predictions = (
        TableTensor.from_tensor(torch.tensor([[0.0, 3.0, 1.0]])),
        TableTensor.from_tensor(torch.tensor([[-4.0, -2.0, -1.0]])),
    )
    output = execution.transform_output(
        execution.inverse_transform_target(predictions)
    )

    torch.testing.assert_close(
        output.numerical, torch.tensor([[2.5, 3.5, 5.5]])
    )


@pytest.mark.parametrize(
    ("predictions", "expected"),
    [
        ((-100.0, 1.0, 3.0, 20.0), 2.0),
        ((-100.0, -80.0, 1.0, 2.0, 3.0, 4.0, 20.0, 30.0), 2.5),
    ],
)
def test_default_recipe_trims_regression_quantiles(
    predictions: tuple[float, ...], expected: float
) -> None:
    execution = RecipeExecution(default_recipe())
    execution.fit_transform(
        x=torch.tensor([[0.0], [1.0]]),
        y=torch.tensor([[1.0], [3.0]]),
        related_tables=None,
        num_members=len(predictions),
    )
    quantiles = [
        TableTensor.from_tensor(torch.tensor([[value, value + 1.0]]))
        for value in predictions
    ]

    output = execution.transform_output(quantiles)

    torch.testing.assert_close(
        output.numerical, torch.tensor([[expected, expected + 1.0]])
    )
