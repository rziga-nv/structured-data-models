# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

import sdm.processing as sp


def default_recipe() -> sp.Recipe:  # noqa: D103
    return sp.Recipe(
        features=[
            sp.StypeDispatch(
                categorical=[
                    sp.AlignCategories(sort_by="value"),
                    sp.AddCategoryCounts(min_cardinality=50),
                    sp.ToNumerical(),
                ],
            ),
            sp.Cast(torch.float64),
            sp.CanonicalizeColumns(),
            sp.DropConstantColumns(),
            sp.Standardize(eps=1e-6),
            sp.ClipSigma(method="asinh"),
            sp.Cast(torch.float32),
        ],
        target=sp.StypeDispatch(
            categorical=sp.AlignCategories(sort_by="value"),
            numerical=sp.Standardize(),
        ),
        output=[
            sp.AverageEstimators(),
            sp.TaskDispatch(classification=sp.Softmax()),
        ],
    )
