# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm import EnsembleTable, TableTensor
from sdm.models.causilov1_5.recipe import default_recipe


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
