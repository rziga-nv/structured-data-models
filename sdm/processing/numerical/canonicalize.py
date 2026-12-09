# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from itertools import accumulate, pairwise
from typing import cast

import torch

from sdm import EnsembleTable, Stype, TableTensor
from sdm.processing import EnsembleProcessor

_Layout = tuple[tuple[str, ...], tuple[tuple[int, int], ...]]


class CanonicalizeColumns(EnsembleProcessor):
    """Order numerical columns by their fitted values.

    Columns are compared lexicographically by their little-endian float64
    bytes, with a common representation for NaNs and signed zeros. Ties are
    ordered by column name. Columns that tie remain present, and their values
    are sorted within each row at transform time.

    Batch elements in one table share a column layout fitted across all rows.
    Transform inputs can supply the fitted numerical columns in any order.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    def __init__(self) -> None:
        super().__init__()
        self._layouts: tuple[_Layout, ...] = ()

    def get_extra_state(self) -> tuple[_Layout, ...]:
        r""":meta private:"""  # noqa: D415
        return self._layouts

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        self._layouts = cast(tuple[_Layout, ...], state)

    @staticmethod
    def _fit_layout(table: TableTensor) -> _Layout:
        columns = table.numerical_columns
        if len(columns) < 2:
            return columns, ()
        if table.numerical.numel() == 0:
            return tuple(sorted(columns)), ((0, len(columns)),)

        # Sort names first so the stable content sort also orders exact ties.
        by_name = sorted(range(len(columns)), key=columns.__getitem__)
        x = table.numerical.detach()
        device = "cpu" if x.device.type == "mps" else x.device
        keys = x.movedim(-1, 0).to(
            device=device,
            dtype=torch.float64,
            memory_format=torch.contiguous_format,
            copy=True,
        )
        keys.masked_fill_(keys.isnan(), torch.nan)
        keys.masked_fill_(keys == 0, 0.0)
        # [C, *B, N] -> [C, prod(B) * N * 8] byte keys.
        keys = keys.flatten(1).view(torch.uint8)
        _, groups, counts = torch.unique(
            keys, dim=0, return_inverse=True, return_counts=True
        )
        order = groups[by_name].argsort(stable=True).tolist()
        stops = accumulate(counts.tolist(), initial=0)
        ties = tuple(
            (start, stop)
            for start, stop in pairwise(stops)
            if stop - start > 1
        )
        return tuple(columns[by_name[i]] for i in order), ties

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        layouts: dict[tuple[int, int], _Layout] = {}
        for member_id, location in enumerate(ensemble_table._locations):
            if location not in layouts:
                layouts[location] = self._fit_layout(ensemble_table[member_id])
        self._layouts = tuple(
            layouts[loc] for loc in ensemble_table._locations
        )

    @staticmethod
    def _apply_layout(table: TableTensor, layout: _Layout) -> TableTensor:
        columns, ties = layout
        source = table.numerical_columns
        if columns == source and not ties:
            return table
        if set(columns) != set(source):
            raise ValueError("Expected the fitted numerical columns")

        indices = {name: i for i, name in enumerate(source)}
        order = torch.tensor(
            [indices[name] for name in columns], device=table.device
        )
        numerical = table.numerical.index_select(-1, order)
        for start, stop in ties:
            block = numerical[..., start:stop]
            block.copy_(block.sort(dim=-1).values.add_(0.0))

        blocks = dict(table.blocks)
        blocks[Stype.numerical] = numerical
        return table.__class__(
            columns={**table.columns, Stype.numerical: columns}, **blocks
        )

    def _transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        table_ids: dict[tuple[tuple[int, int], _Layout], int] = {}
        tables: list[TableTensor] = []
        member_table_ids: list[int] = []
        for member_id, (location, layout) in enumerate(
            zip(ensemble_table._locations, self._layouts, strict=True)
        ):
            key = (location, layout)
            if key not in table_ids:
                table_ids[key] = len(tables)
                tables.append(
                    self._apply_layout(ensemble_table[member_id], layout)
                )
            member_table_ids.append(table_ids[key])
        return ensemble_table.replace_tables(tables, member_table_ids)
