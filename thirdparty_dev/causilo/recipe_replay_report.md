# Causilo v1.5 recipe-only comparison

Upstream (`9507adc`) and SDM (`d5e88bb`) ran the same fixed 70/30 splits using split seed 0, the pinned weights and ensemble seed 42.

Digits uses all 1,797 rows, with 1,257 context rows, 540 query rows, and 64 input features. The split is stratified by digit. The original tables use their saved predictions. Digits CPU runs used six threads for the stock models and four for SDM with the replayed recipe. [scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

The only change to the SDM model call is the `recipe=` argument. The same standalone recipe matched upstream's transformed context, query and targets exactly, and produced the same outputs from identical synthetic head tensors. These checks passed on CPU and CUDA for all 32 benchmark combinations and two additional tables, one with high-cardinality and unseen categories and one that exercises the estimator cap. The 12-class ECOC table is outside this comparison because the models execute different ECOC subproblems.

Both models run in FP32 on CPU. On the NVIDIA L4, upstream Causilo hard-codes FP16 autocast with explicit FP32 paths and BF16 feed-forward output projections. For each table and estimator count, SDM runs in FP32 without autocast, FP16 autocast, and BF16 autocast against those same upstream CUDA predictions. Both CPU and CUDA test 1, 2, 4 and 8 estimators.

## What the results show

Each row summarizes 8 tables at four requested estimator counts. Label changes are summed across configurations. Other columns show the largest difference in either direction. Raw max absolute uses the corresponding table's output units.

| SDM setting | Label changes | Accuracy change (pp) | Median RMSE change | Probability shift (pp) | Raw max absolute | Raw max relative | Raw relative L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU FP32 | 0 | 0 | 8.03e-05% | 0.000417 | 0.000699 | 0.0171% | 5.56e-05% |
| CUDA FP32 | 0 | 0 | 0.177% | 0.93 | 0.772 | 35.6% | 0.127% |
| CUDA FP16 autocast | 0 | 0 | 0.186% | 1.27 | 0.868 | 56.5% | 0.12% |
| CUDA BF16 autocast | 1 | 2.08 | 0.427% | 1.5 | 5.3 | 208% | 0.598% |

Raw errors measure public probabilities and quantiles after the recipe's output transformation.

![Raw-output relative L2 error](refs/recipe_only/relative_error.png)

![Accuracy loss and median RMSE increase](refs/recipe_only/score_changes.png)

Positive values in the score chart mean worse SDM scores. Classification uses percentage points; regression uses relative percent change in RMSE. The two panels have separate color scales.

## CPU FP32 · per-table results

Classification scores are accuracy. Regression scores are RMSE of the median prediction, in the original target units.

| Table | Estimators | Score, upstream → SDM | Changed labels | Raw MAE | Raw P95 abs | Raw max abs | Raw max relative | Raw rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breast cancer | 1 | 95.91% → 95.91% | 0 | 1.24e-07 | 8.91e-07 | 2.52e-06 | 0.00153% | 5.56e-05% |
| Breast cancer | 2 | 96.49% → 96.49% | 0 | 9.46e-08 | 6.4e-07 | 1.82e-06 | 0.00162% | 3.8e-05% |
| Breast cancer | 4 | 96.49% → 96.49% | 0 | 4.89e-08 | 2.38e-07 | 1.46e-06 | 0.00081% | 2.61e-05% |
| Breast cancer | 8 | 96.49% → 96.49% | 0 | 7.84e-08 | 4.61e-07 | 2.32e-06 | 0.00113% | 4.11e-05% |
| Iris | 1 | 100.00% → 100.00% | 0 | 8.69e-08 | 7.75e-07 | 1.28e-06 | 0.00124% | 4.56e-05% |
| Iris | 2 | 100.00% → 100.00% | 0 | 4.78e-08 | 3.96e-07 | 8.64e-07 | 0.000786% | 2.71e-05% |
| Iris | 4 | 100.00% → 100.00% | 0 | 2.02e-08 | 1.19e-07 | 2.38e-07 | 0.000667% | 9.02e-06% |
| Iris | 8 | 100.00% → 100.00% | 0 | 1.44e-08 | 5.66e-08 | 2.98e-07 | 0.000953% | 9.93e-06% |
| Diabetes | 1 | 57.2168 → 57.2168 | — | 6.7e-05 | 0.00018 | 0.000699 | 0.000638% | 5.35e-05% |
| Diabetes | 2 | 56.8102 → 56.8102 | — | 6.16e-05 | 0.000175 | 0.000359 | 0.0023% | 4.7e-05% |
| Diabetes | 4 | 57.1578 → 57.1578 | — | 6.27e-05 | 0.00017 | 0.000331 | 0.00116% | 4.75e-05% |
| Diabetes | 8 | 57.0278 → 57.0278 | — | 5.95e-05 | 0.000161 | 0.000413 | 0.00312% | 4.63e-05% |
| Friedman1 | 1 | 0.8491 → 0.8491 | — | 3.37e-06 | 9.02e-06 | 2.42e-05 | 0.000839% | 2.98e-05% |
| Friedman1 | 2 | 0.8916 → 0.8916 | — | 3.41e-06 | 9.3e-06 | 3.83e-05 | 0.000554% | 3.09e-05% |
| Friedman1 | 4 | 0.8539 → 0.8539 | — | 2.89e-06 | 8.05e-06 | 6.09e-05 | 0.000969% | 2.69e-05% |
| Friedman1 | 8 | 0.8553 → 0.8553 | — | 2.29e-06 | 6e-06 | 1.68e-05 | 0.000544% | 2e-05% |
| Friedman1 with NaNs | 1 | 1.4454 → 1.4454 | — | 6.08e-06 | 1.71e-05 | 3.93e-05 | 0.0136% | 5.4e-05% |
| Friedman1 with NaNs | 2 | 1.4455 → 1.4455 | — | 4.77e-06 | 1.29e-05 | 3.24e-05 | 0.00885% | 4.24e-05% |
| Friedman1 with NaNs | 4 | 1.4602 → 1.4602 | — | 4.2e-06 | 1.06e-05 | 4.32e-05 | 0.0171% | 4.1e-05% |
| Friedman1 with NaNs | 8 | 1.4219 → 1.4219 | — | 3.64e-06 | 9.34e-06 | 2.72e-05 | 0.00437% | 3.34e-05% |
| Categorical clean | 1 | 100.00% → 100.00% | 0 | 1.29e-08 | 1.19e-07 | 2.38e-07 | 0.000773% | 6.21e-06% |
| Categorical clean | 2 | 100.00% → 100.00% | 0 | 2.08e-08 | 1.19e-07 | 4.77e-07 | 0.00106% | 1.23e-05% |
| Categorical clean | 4 | 100.00% → 100.00% | 0 | 4.92e-09 | 2.39e-09 | 2.38e-07 | 0.000468% | 4.22e-06% |
| Categorical clean | 8 | 100.00% → 100.00% | 0 | 1.91e-09 | 2.53e-09 | 1.19e-07 | 0.000381% | 1.8e-06% |
| Categorical missing and unseen | 1 | 87.50% → 87.50% | 0 | 8.93e-08 | 3.58e-07 | 7.15e-07 | 0.000562% | 2.71e-05% |
| Categorical missing and unseen | 2 | 89.58% → 89.58% | 0 | 1.1e-07 | 4.84e-07 | 7.75e-07 | 0.000618% | 3.46e-05% |
| Categorical missing and unseen | 4 | 87.50% → 87.50% | 0 | 7.56e-08 | 4.84e-07 | 7.15e-07 | 0.000794% | 2.69e-05% |
| Categorical missing and unseen | 8 | 87.50% → 87.50% | 0 | 4.96e-08 | 2.38e-07 | 5.36e-07 | 0.000482% | 1.73e-05% |
| Digits | 1 | 99.81% → 99.81% | 0 | 6.82e-09 | 5.24e-10 | 4.17e-06 | 0.00306% | 3.88e-05% |
| Digits | 2 | 99.81% → 99.81% | 0 | 2.07e-09 | 3.24e-10 | 1.79e-06 | 0.0021% | 1.25e-05% |
| Digits | 4 | 99.63% → 99.63% | 0 | 2.93e-09 | 2.33e-10 | 1.85e-06 | 0.00162% | 1.65e-05% |
| Digits | 8 | 99.81% → 99.81% | 0 | 1.22e-09 | 1.68e-10 | 8.64e-07 | 0.00111% | 6.11e-06% |

## CUDA · per-table results

### Breast cancer

398 context rows, 171 query rows, and 30 input features. Raw output is probabilities.

| SDM mode | Estimators | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Max relative | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 95.91% → 95.91% | 0 | 0 | 0.773 | 0.000255 | 0.00118 | 0.00773 | 3.67% | 0.127% |
| FP32 | 2 | 96.49% → 96.49% | 0 | 0 | 0.475 | 0.000179 | 0.000967 | 0.00475 | 2.7% | 0.0857% |
| FP32 | 4 | 96.49% → 96.49% | 0 | 0 | 0.323 | 0.000156 | 0.00107 | 0.00323 | 1.84% | 0.0716% |
| FP32 | 8 | 96.49% → 96.49% | 0 | 0 | 0.179 | 7.26e-05 | 0.000458 | 0.00179 | 1.72% | 0.0325% |
| FP16 autocast | 1 | 95.91% → 95.91% | 0 | 0 | 0.634 | 0.000263 | 0.00144 | 0.00634 | 3.65% | 0.12% |
| FP16 autocast | 2 | 96.49% → 96.49% | 0 | 0 | 0.619 | 0.000193 | 0.00105 | 0.00619 | 2.79% | 0.0959% |
| FP16 autocast | 4 | 96.49% → 96.49% | 0 | 0 | 0.397 | 0.000153 | 0.00116 | 0.00397 | 1.81% | 0.0708% |
| FP16 autocast | 8 | 96.49% → 96.49% | 0 | 0 | 0.128 | 6.8e-05 | 0.000463 | 0.00128 | 2.03% | 0.0273% |
| BF16 autocast | 1 | 95.91% → 95.91% | 0 | 0 | 1.5 | 0.000795 | 0.00472 | 0.015 | 11.4% | 0.319% |
| BF16 autocast | 2 | 96.49% → 96.49% | 0 | 0 | 1.28 | 0.000768 | 0.00571 | 0.0128 | 11.9% | 0.311% |
| BF16 autocast | 4 | 96.49% → 96.49% | 0 | 0 | 0.617 | 0.000337 | 0.00224 | 0.00617 | 6.64% | 0.141% |
| BF16 autocast | 8 | 96.49% → 96.49% | 0 | 0 | 0.772 | 0.0004 | 0.00366 | 0.00772 | 4.18% | 0.177% |

Largest raw absolute difference was **0.015** at BF16 autocast with 1 requested estimators, original source row 290, column `0`. Upstream 0.32 → SDM 0.335.

### Iris

105 context rows, 45 query rows, and 4 input features. Raw output is probabilities.

| SDM mode | Estimators | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Max relative | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 100.00% → 100.00% | 0 | 0 | 0.0802 | 6.42e-05 | 0.000549 | 0.000802 | 3.44% | 0.0308% |
| FP32 | 2 | 100.00% → 100.00% | 0 | 0 | 0.122 | 5.45e-05 | 0.000337 | 0.00122 | 1.3% | 0.0334% |
| FP32 | 4 | 100.00% → 100.00% | 0 | 0 | 0.0777 | 3.83e-05 | 0.000164 | 0.000777 | 0.858% | 0.0199% |
| FP32 | 8 | 100.00% → 100.00% | 0 | 0 | 0.0921 | 4.65e-05 | 0.000264 | 0.000921 | 0.732% | 0.0263% |
| FP16 autocast | 1 | 100.00% → 100.00% | 0 | 0 | 0.279 | 0.000167 | 0.00144 | 0.00279 | 5.59% | 0.0938% |
| FP16 autocast | 2 | 100.00% → 100.00% | 0 | 0 | 0.152 | 7.18e-05 | 0.000517 | 0.00152 | 2.96% | 0.0407% |
| FP16 autocast | 4 | 100.00% → 100.00% | 0 | 0 | 0.105 | 5.96e-05 | 0.000322 | 0.00105 | 1.1% | 0.0313% |
| FP16 autocast | 8 | 100.00% → 100.00% | 0 | 0 | 0.107 | 6.02e-05 | 0.000251 | 0.00107 | 1.07% | 0.0327% |
| BF16 autocast | 1 | 100.00% → 100.00% | 0 | 0 | 0.982 | 0.000565 | 0.00386 | 0.00982 | 7.97% | 0.31% |
| BF16 autocast | 2 | 100.00% → 100.00% | 0 | 0 | 0.699 | 0.000373 | 0.00267 | 0.00699 | 5.47% | 0.203% |
| BF16 autocast | 4 | 100.00% → 100.00% | 0 | 0 | 0.827 | 0.000307 | 0.00105 | 0.00827 | 5.9% | 0.203% |
| BF16 autocast | 8 | 100.00% → 100.00% | 0 | 0 | 0.399 | 0.000154 | 0.000464 | 0.00399 | 3.27% | 0.11% |

Largest raw absolute difference was **0.00982** at BF16 autocast with 1 requested estimators, original source row 68, column `2`. Upstream 0.317 → SDM 0.307.

### Diabetes

309 context rows, 133 query rows, and 10 input features. Raw output is 999 native quantiles.

| SDM mode | Estimators | median RMSE, upstream → SDM | Score loss (%) | Raw MAE | P95 abs | Max abs | Max relative | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 57.2210 → 57.2168 | -0.0073 | 0.105 | 0.288 | 0.772 | 3.06% | 0.079% |
| FP32 | 2 | 56.8061 → 56.8102 | 0.00711 | 0.0773 | 0.222 | 0.519 | 5.06% | 0.0601% |
| FP32 | 4 | 57.1688 → 57.1578 | -0.0193 | 0.0778 | 0.206 | 0.482 | 2.18% | 0.0583% |
| FP32 | 8 | 57.0292 → 57.0278 | -0.00248 | 0.0527 | 0.134 | 0.317 | 4.71% | 0.0386% |
| FP16 autocast | 1 | 57.2210 → 57.2234 | 0.00417 | 0.116 | 0.317 | 0.868 | 3.65% | 0.0882% |
| FP16 autocast | 2 | 56.8061 → 56.8120 | 0.0104 | 0.0821 | 0.23 | 0.705 | 6.21% | 0.0644% |
| FP16 autocast | 4 | 57.1688 → 57.1570 | -0.0206 | 0.0809 | 0.214 | 0.575 | 3.47% | 0.0597% |
| FP16 autocast | 8 | 57.0292 → 57.0217 | -0.0132 | 0.0557 | 0.146 | 0.383 | 5.91% | 0.0421% |
| BF16 autocast | 1 | 57.2210 → 57.0885 | -0.232 | 0.479 | 1.27 | 5.3 | 16.1% | 0.362% |
| BF16 autocast | 2 | 56.8061 → 56.7700 | -0.0636 | 0.298 | 0.796 | 2.77 | 11.5% | 0.227% |
| BF16 autocast | 4 | 57.1688 → 57.1239 | -0.0786 | 0.329 | 0.903 | 3.01 | 19.8% | 0.249% |
| BF16 autocast | 8 | 57.0292 → 56.9907 | -0.0676 | 0.33 | 0.873 | 1.94 | 29.1% | 0.25% |

Largest raw absolute difference was **5.3** at BF16 autocast with 1 requested estimators, original source row 405, column `q997`. Upstream 410 → SDM 405.

### Friedman1

168 context rows, 72 query rows, and 10 input features. Raw output is 999 native quantiles.

| SDM mode | Estimators | median RMSE, upstream → SDM | Score loss (%) | Raw MAE | P95 abs | Max abs | Max relative | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 0.8506 → 0.8491 | -0.177 | 0.00678 | 0.0173 | 0.0555 | 1.7% | 0.0598% |
| FP32 | 2 | 0.8928 → 0.8916 | -0.134 | 0.0066 | 0.0169 | 0.0597 | 1.39% | 0.0565% |
| FP32 | 4 | 0.8541 → 0.8539 | -0.0204 | 0.00555 | 0.0139 | 0.0694 | 1.12% | 0.0476% |
| FP32 | 8 | 0.8562 → 0.8553 | -0.112 | 0.00448 | 0.0107 | 0.0353 | 1.14% | 0.0382% |
| FP16 autocast | 1 | 0.8506 → 0.8490 | -0.184 | 0.00724 | 0.0197 | 0.0463 | 1.84% | 0.0631% |
| FP16 autocast | 2 | 0.8928 → 0.8912 | -0.186 | 0.00668 | 0.0179 | 0.0628 | 1.38% | 0.0589% |
| FP16 autocast | 4 | 0.8541 → 0.8539 | -0.0271 | 0.00538 | 0.0138 | 0.101 | 1.63% | 0.0472% |
| FP16 autocast | 8 | 0.8562 → 0.8550 | -0.145 | 0.00459 | 0.0115 | 0.0301 | 1.47% | 0.0389% |
| BF16 autocast | 1 | 0.8506 → 0.8470 | -0.427 | 0.0254 | 0.0593 | 0.14 | 5.52% | 0.211% |
| BF16 autocast | 2 | 0.8928 → 0.8895 | -0.375 | 0.0185 | 0.0494 | 0.118 | 6.09% | 0.161% |
| BF16 autocast | 4 | 0.8541 → 0.8530 | -0.124 | 0.0165 | 0.0423 | 0.116 | 3.81% | 0.143% |
| BF16 autocast | 8 | 0.8562 → 0.8559 | -0.0378 | 0.0117 | 0.0302 | 0.0797 | 4.04% | 0.1% |

Largest raw absolute difference was **0.14** at BF16 autocast with 1 requested estimators, original source row 220, column `q005`. Upstream 3.39 → SDM 3.53.

### Friedman1 with NaNs

168 context rows, 72 query rows, and 10 input features. Raw output is 999 native quantiles.

| SDM mode | Estimators | median RMSE, upstream → SDM | Score loss (%) | Raw MAE | P95 abs | Max abs | Max relative | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 1.4476 → 1.4454 | -0.153 | 0.00813 | 0.0213 | 0.0545 | 35.6% | 0.0703% |
| FP32 | 2 | 1.4462 → 1.4455 | -0.0495 | 0.00732 | 0.0182 | 0.0408 | 3.56% | 0.0623% |
| FP32 | 4 | 1.4614 → 1.4602 | -0.0784 | 0.00674 | 0.017 | 0.0608 | 21.7% | 0.0616% |
| FP32 | 8 | 1.4229 → 1.4219 | -0.0763 | 0.00494 | 0.0113 | 0.0378 | 4.13% | 0.0433% |
| FP16 autocast | 1 | 1.4476 → 1.4468 | -0.0548 | 0.00915 | 0.0233 | 0.0487 | 56.5% | 0.0773% |
| FP16 autocast | 2 | 1.4462 → 1.4465 | 0.0199 | 0.0077 | 0.018 | 0.0491 | 4.22% | 0.066% |
| FP16 autocast | 4 | 1.4614 → 1.4604 | -0.0659 | 0.00746 | 0.0195 | 0.0444 | 19.3% | 0.0648% |
| FP16 autocast | 8 | 1.4229 → 1.4222 | -0.051 | 0.00501 | 0.0119 | 0.0382 | 10.7% | 0.0436% |
| BF16 autocast | 1 | 1.4476 → 1.4442 | -0.236 | 0.031 | 0.0764 | 0.346 | 208% | 0.291% |
| BF16 autocast | 2 | 1.4462 → 1.4439 | -0.158 | 0.0222 | 0.0551 | 0.179 | 58.6% | 0.199% |
| BF16 autocast | 4 | 1.4614 → 1.4633 | 0.13 | 0.0212 | 0.055 | 0.185 | 39.8% | 0.19% |
| BF16 autocast | 8 | 1.4229 → 1.4215 | -0.0986 | 0.014 | 0.0398 | 0.141 | 33% | 0.126% |

Largest raw absolute difference was **0.346** at BF16 autocast with 1 requested estimators, original source row 12, column `q017`. Upstream 7.93 → SDM 7.58.

### Categorical clean

112 context rows, 48 query rows, and 5 input features. Raw output is probabilities.

| SDM mode | Estimators | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Max relative | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 100.00% → 100.00% | 0 | 0 | 0.284 | 8.73e-05 | 0.000518 | 0.00284 | 1.38% | 0.0605% |
| FP32 | 2 | 100.00% → 100.00% | 0 | 0 | 0.0967 | 4.17e-05 | 1.99e-05 | 0.000967 | 1.28% | 0.0278% |
| FP32 | 4 | 100.00% → 100.00% | 0 | 0 | 0.107 | 4.44e-05 | 4.84e-06 | 0.00107 | 1.62% | 0.0302% |
| FP32 | 8 | 100.00% → 100.00% | 0 | 0 | 0.0177 | 7.53e-06 | 1.44e-05 | 0.000177 | 0.433% | 0.00448% |
| FP16 autocast | 1 | 100.00% → 100.00% | 0 | 0 | 0.454 | 0.000118 | 0.000246 | 0.00454 | 1.85% | 0.0943% |
| FP16 autocast | 2 | 100.00% → 100.00% | 0 | 0 | 0.103 | 2.99e-05 | 2.33e-05 | 0.00103 | 1.11% | 0.022% |
| FP16 autocast | 4 | 100.00% → 100.00% | 0 | 0 | 0.171 | 5.77e-05 | 1.28e-05 | 0.00171 | 1.51% | 0.0406% |
| FP16 autocast | 8 | 100.00% → 100.00% | 0 | 0 | 0.0261 | 1.22e-05 | 1.53e-05 | 0.000261 | 0.652% | 0.00742% |
| BF16 autocast | 1 | 100.00% → 100.00% | 0 | 0 | 0.215 | 9.33e-05 | 0.00055 | 0.00215 | 7.97% | 0.0478% |
| BF16 autocast | 2 | 100.00% → 100.00% | 0 | 0 | 0.283 | 0.000103 | 0.000267 | 0.00283 | 5.15% | 0.0638% |
| BF16 autocast | 4 | 100.00% → 100.00% | 0 | 0 | 0.203 | 6.96e-05 | 0.000131 | 0.00203 | 5.3% | 0.0438% |
| BF16 autocast | 8 | 100.00% → 100.00% | 0 | 0 | 0.156 | 5.62e-05 | 0.000159 | 0.00156 | 3.79% | 0.0344% |

Largest raw absolute difference was **0.00454** at FP16 autocast with 1 requested estimators, original source row 18, column `0`. Upstream 0.69 → SDM 0.686.

### Categorical missing and unseen

112 context rows, 48 query rows, and 5 input features. Raw output is probabilities.

| SDM mode | Estimators | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Max relative | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 87.50% → 87.50% | 0 | 0 | 0.0508 | 0.00011 | 0.000447 | 0.000508 | 1.15% | 0.0288% |
| FP32 | 2 | 89.58% → 89.58% | 0 | 0 | 0.158 | 0.000125 | 0.000619 | 0.00158 | 2.01% | 0.0464% |
| FP32 | 4 | 87.50% → 87.50% | 0 | 0 | 0.0761 | 6.42e-05 | 0.000295 | 0.000761 | 1.03% | 0.0229% |
| FP32 | 8 | 87.50% → 87.50% | 0 | 0 | 0.0971 | 8.33e-05 | 0.000357 | 0.000971 | 1.18% | 0.0287% |
| FP16 autocast | 1 | 87.50% → 87.50% | 0 | 0 | 0.253 | 0.000355 | 0.00192 | 0.00253 | 1.24% | 0.111% |
| FP16 autocast | 2 | 89.58% → 89.58% | 0 | 0 | 0.148 | 0.000186 | 0.00121 | 0.00148 | 1.88% | 0.0625% |
| FP16 autocast | 4 | 87.50% → 87.50% | 0 | 0 | 0.109 | 0.00014 | 0.000853 | 0.00109 | 1.48% | 0.0466% |
| FP16 autocast | 8 | 87.50% → 87.50% | 0 | 0 | 0.0913 | 7.2e-05 | 0.000372 | 0.000913 | 1.11% | 0.0265% |
| BF16 autocast | 1 | 87.50% → 89.58% | -2.08 | 1 | 1.49 | 0.00184 | 0.0102 | 0.0149 | 5.91% | 0.598% |
| BF16 autocast | 2 | 89.58% → 89.58% | 0 | 0 | 0.885 | 0.00127 | 0.00623 | 0.00885 | 4.4% | 0.383% |
| BF16 autocast | 4 | 87.50% → 87.50% | 0 | 0 | 0.904 | 0.000876 | 0.0031 | 0.00904 | 3.27% | 0.271% |
| BF16 autocast | 8 | 87.50% → 87.50% | 0 | 0 | 0.379 | 0.000372 | 0.00199 | 0.00379 | 2.6% | 0.125% |

Largest raw absolute difference was **0.0149** at BF16 autocast with 1 requested estimators, original source row 58, column `0`. Upstream 0.454 → SDM 0.469.

### Digits

1,257 context rows, 540 query rows, and 64 input features. Raw output is probabilities.

| SDM mode | Estimators | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Max relative | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 99.81% → 99.81% | 0 | 0 | 0.93 | 1.48e-05 | 2.75e-06 | 0.0093 | 8.49% | 0.0827% |
| FP32 | 2 | 99.81% → 99.81% | 0 | 0 | 0.622 | 8.93e-06 | 2.03e-06 | 0.00622 | 6.12% | 0.0516% |
| FP32 | 4 | 99.63% → 99.63% | 0 | 0 | 0.337 | 5.7e-06 | 1.06e-06 | 0.00337 | 2.77% | 0.0316% |
| FP32 | 8 | 99.81% → 99.81% | 0 | 0 | 0.233 | 3.69e-06 | 9.68e-07 | 0.00233 | 2.48% | 0.0198% |
| FP16 autocast | 1 | 99.81% → 99.81% | 0 | 0 | 1.27 | 1.69e-05 | 3.4e-06 | 0.0127 | 8.21% | 0.106% |
| FP16 autocast | 2 | 99.81% → 99.81% | 0 | 0 | 0.568 | 9.1e-06 | 2.13e-06 | 0.00568 | 5.62% | 0.0548% |
| FP16 autocast | 4 | 99.63% → 99.63% | 0 | 0 | 0.313 | 5.66e-06 | 1.23e-06 | 0.00313 | 2.83% | 0.0281% |
| FP16 autocast | 8 | 99.81% → 99.81% | 0 | 0 | 0.283 | 3.64e-06 | 8.96e-07 | 0.00283 | 2.42% | 0.0219% |
| BF16 autocast | 1 | 99.81% → 99.81% | 0 | 0 | 1.42 | 2.7e-05 | 1.04e-05 | 0.0142 | 33.3% | 0.123% |
| BF16 autocast | 2 | 99.81% → 99.81% | 0 | 0 | 1 | 1.48e-05 | 5.34e-06 | 0.01 | 24.6% | 0.0726% |
| BF16 autocast | 4 | 99.63% → 99.63% | 0 | 0 | 0.72 | 1.14e-05 | 3.51e-06 | 0.0072 | 10.9% | 0.0556% |
| BF16 autocast | 8 | 99.81% → 99.81% | 0 | 0 | 0.68 | 1.25e-05 | 3.03e-06 | 0.0068 | 8.08% | 0.0644% |

Largest raw absolute difference was **0.0142** at BF16 autocast with 1 requested estimators, original source row 129, column `8`. Upstream 0.879 → SDM 0.894.

## Public APIs and metric definitions

- One standalone recipe composes feature encoding, column canonicalization, view normalization, sign flips, target transforms, and output reduction. The same processors fit the context of every table. Preserve the original numerical values when constructing the input `TableTensor`, since rounding before the recipe changes the input being compared. [Standalone recipe and processors](scripts/upstream_recipe.py)
- Regression RMSE uses the median prediction (`q500`) for both models.
- The pinned upstream CUDA runtime hard-codes FP16 autocast around the neural stages after feature embedding. The feature embedding and prediction head explicitly run in FP32. On the L4, feed-forward layers use BF16 output projections and cast the result back to FP32.
- Both runs use the same pinned weights. Torch is 2.14.0 upstream and 2.15.0 in SDM. SDM uses its default estimator batching and both models use their own execution paths.
- Raw MAE, P95 abs, and max abs aggregate absolute errors across all query rows and output columns. Relative L2 is `100 * norm(SDM - upstream) / norm(upstream)`. Classification raw errors use probabilities on a 0-to-1 scale. The max probability shift column expresses the same maximum in percentage points.
- Max relative is the largest `100 * abs(SDM - upstream) / abs(upstream)` across all query rows and output columns. Equal zeros contribute zero. A nonzero SDM value paired with an upstream zero contributes infinity. Small upstream values can yield large relative differences.

### SDM one-shot versus fit/predict

Maximum absolute output difference between the two SDM public call paths, on the same query order.

| SDM setting | Probabilities | Quantiles |
|---|---:|---:|
| CPU FP32 | 0 | 0 |
| CUDA FP32 | 3.4e-06 | 0.00031 |
| CUDA FP16 autocast | 0.002 | 0.155 |
| CUDA BF16 autocast | 0.0152 | 2.48 |

Checked all 128 configurations for shape, ordered columns and finite values. Non-finite output positions observed across paired arrays: 0.

From the Causilo directory, run `python scripts/recipe_replay.py <device> <inputs> <scratch>` for CPU and CUDA. Render with `python scripts/recipe_replay_report.py <scratch> <inputs> refs/recipe_only --upstream-raw <stock-scratch>`, using the stock upstream archives for the same inputs. [Frozen inputs](refs/public_comparison/inputs_with_digits.npz) · [Stock runner](scripts/stock_comparison.py)
