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
            sp.Choice(
                sp.Standardize(eps=1e-6),
                [
                    sp.Standardize(eps=1e-6),
                    sp.RobustScale(),
                    sp.Clip(-3.0, 3.0, method="saturate"),
                ],
                [sp.RankGaussian(), sp.Standardize()],
                method="round_robin",
            ),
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
