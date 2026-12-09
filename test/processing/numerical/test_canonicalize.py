# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import TableTensor
from sdm.processing import CanonicalizeColumns
from sdm.testing import withCUDA


@withCUDA
def test_canonicalize_columns_with_duplicates(device: torch.device) -> None:
    columns = ("a", "duplicate_z", "b", "duplicate_a")
    context = torch.tensor(
        [
            [1.0, -0.0, 2.0, 0.0],
            [5.0, 3.0, 7.0, 3.0],
            [6.0, torch.nan, 8.0, torch.nan],
        ],
        device=device,
    )
    query = context.new_tensor(
        [
            [10.0, 9.0, 20.0, 1.0],
            [40.0, 1.0, 30.0, torch.nan],
            [50.0, -0.0, 60.0, 0.0],
        ]
    )
    indices = [2, 3, 0, 1]
    reordered = tuple(columns[i] for i in indices)
    expected = query.new_tensor(
        [
            [1.0, 9.0, 20.0, 10.0],
            [1.0, torch.nan, 30.0, 40.0],
            [0.0, 0.0, 60.0, 50.0],
        ]
    )

    for fitted in (
        TableTensor.from_tensor(context, columns=columns),
        TableTensor.from_tensor(context[:, indices], columns=reordered),
    ):
        processor = CanonicalizeColumns().fit(fitted)
        out = processor.transform(
            TableTensor.from_tensor(query[:, indices], columns=reordered)
        )
        assert out.numerical_columns == (
            "duplicate_a",
            "duplicate_z",
            "b",
            "a",
        )
        torch.testing.assert_close(out.numerical, expected, equal_nan=True)
        assert not out.numerical[-1, :2].signbit().any()


def test_canonicalize_columns_fits_one_layout_for_a_batched_table() -> None:
    columns = ("a", "b")
    context = torch.tensor(
        [[[0.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [2.0, 3.0]]]
    )
    query = TableTensor.from_tensor(
        torch.tensor([[[8.0, 2.0]], [[9.0, 1.0]]]), columns=columns
    )
    processor = CanonicalizeColumns().fit(
        TableTensor.from_tensor(context, columns=columns)
    )
    assert processor.transform(query).equal(query)
