# Causilo v1.5 as-is prediction comparison

Upstream (`9507adc`) and SDM (`d5e88bb`) ran the same fixed 70/30 splits using split seed 0, the pinned weights and ensemble seed 42.

Digits uses all 1,797 rows, with 1,257 context rows, 540 query rows, and 64 input features. The split is stratified by digit. The original tables use their saved predictions. Digits CPU runs used six threads for the stock models and four for SDM with the replayed recipe. [scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

The main comparison uses the stock public APIs and their default inference policies. No model code, inference kernels, checkpoint loader, or recipe was patched. Both CPU FP32 and CUDA on an NVIDIA L4 test 1, 2, 4 and 8 requested estimators. The SDM FP16 and BF16 columns are separate, opt-in PyTorch autocast runs against the same stock upstream CUDA baseline.

## What the results show

- **Single-estimator FP32.** The highest relative L2 error across 7 tables was 6.25e-05% on CPU. The missing-category and ECOC tables show 10.5% and 4.58% raw error on CPU FP32.
- **Primary CPU tables.** Largest accuracy loss 0 percentage points (Breast cancer, DEFAULT, 1 requested, 95.91% → 95.91%). Largest RMSE increase 2.57% (Friedman1, DEFAULT, 4 requested, 0.8539 → 0.8759).
- **Primary CPU tables, numerical differences.** Largest probability shift 14.7 percentage points (Breast cancer, DEFAULT, 2 requested, source row 514, class `1`, 41.35% → 26.69%). Highest raw relative L2 error 2.3% (Breast cancer, DEFAULT, 2 requested).
- **Primary CUDA tables.** Largest accuracy loss 0 percentage points (Breast cancer, DEFAULT, 1 requested, 95.91% → 95.91%). Largest RMSE increase 0.44% (Friedman1, DEFAULT, 4 requested, 0.8541 → 0.8579).
- **Primary CUDA tables, numerical differences.** Largest probability shift 25.1 percentage points (Breast cancer, DEFAULT, 2 requested, source row 514, class `0`, 58.18% → 83.30%). Highest raw relative L2 error 3.8% (Breast cancer, DEFAULT, 2 requested).
- **CUDA missing-value and ECOC probes.** Largest accuracy loss 0 percentage points (Categorical clean, DEFAULT, 1 requested, 100.00% → 100.00%). Largest RMSE increase 0.893% (Friedman1 with NaNs, DEFAULT, 8 requested, 1.4229 → 1.4356).
- **CUDA missing-value and ECOC probes, numerical differences.** Largest probability shift 22.4 percentage points (Categorical missing and unseen, DEFAULT, 1 requested, source row 22, class `1`, 63.19% → 85.59%). Highest raw relative L2 error 10.5% (Categorical missing and unseen, DEFAULT, 1 requested).

Score changes measure the held-out task result. The raw-error tables show the output differences a caller would see, including probability shifts on rows where the predicted label stays the same. The headline CPU and CUDA numbers above use default inference on both sides.

![Raw-output relative L2 error](refs/public_as_is_comparison/relative_error.png)

![Accuracy loss and median RMSE increase](refs/public_as_is_comparison/score_changes.png)

Positive values in the score chart mean worse SDM scores. Classification uses percentage points; regression uses relative percent change in RMSE. The two panels have separate color scales.

## CPU FP32 · per-table results

Classification scores are accuracy. Regression scores are RMSE of the median prediction, in the original target units.

| Table | E requested | E up/SDM | Score, upstream → SDM | Changed labels | Raw MAE | Raw P95 abs | Raw max abs | Raw rel L2 | Upstream default mean RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Breast cancer | 1 | 1/1 | 95.91% → 95.91% | 0 | 1.38e-07 | 9.75e-07 | 2.68e-06 | 6.25e-05% | — |
| Breast cancer | 2 | 2/2 | 96.49% → 96.49% | 0 | 0.0048 | 0.0293 | 0.147 | 2.3% | — |
| Breast cancer | 4 | 4/4 | 96.49% → 96.49% | 0 | 0.00257 | 0.0184 | 0.0645 | 1.17% | — |
| Breast cancer | 8 | 8/8 | 96.49% → 96.49% | 0 | 0.0033 | 0.0219 | 0.09 | 1.6% | — |
| Iris | 1 | 1/1 | 100.00% → 100.00% | 0 | 6.71e-08 | 3.73e-07 | 8.94e-07 | 3.39e-05% | — |
| Iris | 2 | 2/2 | 100.00% → 100.00% | 0 | 0.00227 | 0.0147 | 0.0243 | 1.06% | — |
| Iris | 4 | 4/4 | 100.00% → 100.00% | 0 | 0.00147 | 0.00685 | 0.0293 | 0.836% | — |
| Iris | 8 | 8/8 | 100.00% → 100.00% | 0 | 0.000967 | 0.00665 | 0.015 | 0.562% | — |
| Diabetes | 1 | 1/1 | 57.2168 → 57.2168 | — | 7.33e-05 | 0.000192 | 0.000633 | 5.76e-05% | 55.8 |
| Diabetes | 2 | 2/2 | 56.8102 → 56.8446 | — | 1.62 | 4.61 | 10.8 | 1.27% | 55.8 |
| Diabetes | 4 | 4/4 | 57.1578 → 57.2334 | — | 1.38 | 3.98 | 11.5 | 1.11% | 56.1 |
| Diabetes | 8 | 8/8 | 57.0278 → 57.1019 | — | 0.904 | 2.4 | 4.07 | 0.673% | 55.8 |
| Friedman1 | 1 | 1/1 | 0.8491 → 0.8491 | — | 3.64e-06 | 8.79e-06 | 3.88e-05 | 3.15e-05% | 0.873 |
| Friedman1 | 2 | 2/2 | 0.8916 → 0.8779 | — | 0.0421 | 0.098 | 0.734 | 0.361% | 0.911 |
| Friedman1 | 4 | 4/4 | 0.8539 → 0.8759 | — | 0.0509 | 0.145 | 0.787 | 0.463% | 0.874 |
| Friedman1 | 8 | 8/8 | 0.8553 → 0.8451 | — | 0.0391 | 0.108 | 0.408 | 0.358% | 0.871 |
| Friedman1 with NaNs | 1 | 1/1 | 1.4454 → 1.4454 | — | 4.95e-06 | 1.37e-05 | 2.63e-05 | 4.44e-05% | 1.5 |
| Friedman1 with NaNs | 2 | 2/2 | 1.4455 → 1.4249 | — | 0.0664 | 0.205 | 0.723 | 0.646% | 1.51 |
| Friedman1 with NaNs | 4 | 4/4 | 1.4602 → 1.4434 | — | 0.0826 | 0.24 | 0.837 | 0.758% | 1.52 |
| Friedman1 with NaNs | 8 | 8/8 | 1.4219 → 1.4216 | — | 0.0684 | 0.164 | 0.593 | 0.587% | 1.49 |
| Categorical clean | 1 | 1/1 | 100.00% → 100.00% | 0 | 2.96e-08 | 1.19e-07 | 1.07e-06 | 2.18e-05% | — |
| Categorical clean | 2 | 2/2 | 100.00% → 100.00% | 0 | 0.000684 | 0.00208 | 0.0178 | 0.43% | — |
| Categorical clean | 4 | 4/4 | 100.00% → 100.00% | 0 | 0.00039 | 0.000564 | 0.0144 | 0.3% | — |
| Categorical clean | 8 | 8/8 | 100.00% → 100.00% | 0 | 0.000165 | 0.00017 | 0.00456 | 0.104% | — |
| Categorical missing and unseen | 1 | 1/1 | 87.50% → 87.50% | 0 | 0.0446 | 0.144 | 0.224 | 10.5% | — |
| Categorical missing and unseen | 2 | 2/2 | 89.58% → 91.67% | 1 | 0.0281 | 0.103 | 0.13 | 6.96% | — |
| Categorical missing and unseen | 4 | 4/4 | 87.50% → 91.67% | 2 | 0.0275 | 0.097 | 0.157 | 7.03% | — |
| Categorical missing and unseen | 8 | 8/8 | 87.50% → 91.67% | 2 | 0.0379 | 0.124 | 0.177 | 8.89% | — |
| 12-class ECOC | 1 | 1/1 | 72.22% → 72.22% | 2 | 0.00396 | 0.0191 | 0.0915 | 4.58% | — |
| 12-class ECOC | 2 | 1/2 | 72.22% → 73.61% | 3 | 0.00553 | 0.0285 | 0.124 | 6.48% | — |
| 12-class ECOC | 4 | 1/4 | 72.22% → 73.61% | 3 | 0.00537 | 0.0282 | 0.109 | 6.06% | — |
| 12-class ECOC | 8 | 1/8 | 72.22% → 70.83% | 1 | 0.0049 | 0.0284 | 0.0908 | 5.28% | — |
| Digits | 1 | 1/1 | 99.81% → 99.81% | 0 | 1.15e-08 | 1.19e-07 | 3.81e-06 | 2.96e-05% | — |
| Digits | 2 | 2/2 | 99.81% → 99.81% | 0 | 0.000176 | 4.19e-05 | 0.116 | 0.906% | — |
| Digits | 4 | 4/4 | 99.63% → 99.63% | 0 | 0.000155 | 3.62e-05 | 0.108 | 0.903% | — |
| Digits | 8 | 8/8 | 99.81% → 99.81% | 0 | 0.000151 | 4.47e-05 | 0.126 | 0.904% | — |

## CUDA · per-table results

### Breast cancer

398 context rows, 171 query rows, and 30 input features. Raw output is probabilities.

| Mode | E requested | E up/SDM | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEFAULT | 1 | 1/1 | 95.91% → 95.91% | 0 | 0 | 0.773 | 0.000255 | 0.00118 | 0.00773 | 0.127% |
| DEFAULT | 2 | 2/2 | 96.49% → 96.49% | 0 | 0 | 25.1 | 0.00832 | 0.0463 | 0.251 | 3.8% |
| DEFAULT | 4 | 4/4 | 96.49% → 96.49% | 0 | 0 | 11 | 0.00339 | 0.0195 | 0.11 | 1.78% |
| DEFAULT | 8 | 8/8 | 96.49% → 96.49% | 0 | 0 | 10.1 | 0.00308 | 0.0203 | 0.101 | 1.56% |
| FP16 | 1 | 1/1 | 95.91% → 95.91% | 0 | 0 | 0.634 | 0.000273 | 0.0019 | 0.00634 | 0.125% |
| FP16 | 2 | 2/2 | 96.49% → 96.49% | 0 | 0 | 24.9 | 0.00825 | 0.0473 | 0.249 | 3.76% |
| FP16 | 4 | 4/4 | 96.49% → 96.49% | 0 | 0 | 11 | 0.00338 | 0.019 | 0.11 | 1.77% |
| FP16 | 8 | 8/8 | 96.49% → 96.49% | 0 | 0 | 10 | 0.00308 | 0.02 | 0.1 | 1.55% |
| BF16 | 1 | 1/1 | 95.91% → 95.91% | 0 | 0 | 2.29 | 0.000837 | 0.00395 | 0.0229 | 0.39% |
| BF16 | 2 | 2/2 | 96.49% → 96.49% | 0 | 0 | 24 | 0.0083 | 0.049 | 0.24 | 3.71% |
| BF16 | 4 | 4/4 | 96.49% → 96.49% | 0 | 0 | 11.3 | 0.0034 | 0.021 | 0.113 | 1.8% |
| BF16 | 8 | 8/8 | 96.49% → 96.49% | 0 | 0 | 10.4 | 0.00312 | 0.02 | 0.104 | 1.59% |

Largest raw absolute difference was **0.251** at DEFAULT with 2 requested estimators, original source row 514, column `0`. Upstream 0.582 → SDM 0.833.

### Iris

105 context rows, 45 query rows, and 4 input features. Raw output is probabilities.

| Mode | E requested | E up/SDM | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEFAULT | 1 | 1/1 | 100.00% → 100.00% | 0 | 0 | 0.0802 | 6.42e-05 | 0.00055 | 0.000802 | 0.0308% |
| DEFAULT | 2 | 2/2 | 100.00% → 100.00% | 0 | 0 | 5.73 | 0.0035 | 0.0321 | 0.0573 | 1.97% |
| DEFAULT | 4 | 4/4 | 100.00% → 100.00% | 0 | 0 | 2.73 | 0.00188 | 0.0148 | 0.0273 | 1% |
| DEFAULT | 8 | 8/8 | 100.00% → 100.00% | 0 | 0 | 1.65 | 0.00101 | 0.0104 | 0.0165 | 0.607% |
| FP16 | 1 | 1/1 | 100.00% → 100.00% | 0 | 0 | 0.279 | 0.000174 | 0.00144 | 0.00279 | 0.0965% |
| FP16 | 2 | 2/2 | 100.00% → 100.00% | 0 | 0 | 5.84 | 0.00357 | 0.0327 | 0.0584 | 2.02% |
| FP16 | 4 | 4/4 | 100.00% → 100.00% | 0 | 0 | 2.71 | 0.00187 | 0.0148 | 0.0271 | 0.997% |
| FP16 | 8 | 8/8 | 100.00% → 100.00% | 0 | 0 | 1.65 | 0.00101 | 0.0104 | 0.0165 | 0.607% |
| BF16 | 1 | 1/1 | 100.00% → 100.00% | 0 | 0 | 0.982 | 0.000507 | 0.00386 | 0.00982 | 0.286% |
| BF16 | 2 | 2/2 | 100.00% → 100.00% | 0 | 0 | 6.08 | 0.00361 | 0.0292 | 0.0608 | 2.05% |
| BF16 | 4 | 4/4 | 100.00% → 100.00% | 0 | 0 | 2.67 | 0.00196 | 0.0143 | 0.0267 | 1.05% |
| BF16 | 8 | 8/8 | 100.00% → 100.00% | 0 | 0 | 1.61 | 0.00109 | 0.0104 | 0.0161 | 0.65% |

Largest raw absolute difference was **0.0608** at BF16 with 2 requested estimators, original source row 68, column `2`. Upstream 0.349 → SDM 0.288.

### Diabetes

309 context rows, 133 query rows, and 10 input features. Raw output is 999 native quantiles.

| Mode | E requested | E up/SDM | median RMSE, upstream → SDM | Score loss (%) | Raw MAE | P95 abs | Max abs | Rel L2 | Upstream default mean RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEFAULT | 1 | 1/1 | 57.2210 → 57.2168 | -0.0073 | 0.105 | 0.288 | 0.772 | 0.079% | 55.8 |
| DEFAULT | 2 | 2/2 | 56.8061 → 56.9011 | 0.167 | 1.82 | 4.52 | 12.1 | 1.34% | 55.8 |
| DEFAULT | 4 | 4/4 | 57.1688 → 57.1325 | -0.0635 | 1.68 | 4.93 | 11 | 1.34% | 56.1 |
| DEFAULT | 8 | 8/8 | 57.0292 → 56.9777 | -0.0904 | 0.817 | 2.39 | 6.7 | 0.633% | 55.8 |
| FP16 | 1 | 1/1 | 57.2210 → 57.2129 | -0.0142 | 0.111 | 0.317 | 0.882 | 0.0842% | 55.8 |
| FP16 | 2 | 2/2 | 56.8061 → 56.9003 | 0.166 | 1.82 | 4.51 | 12.1 | 1.34% | 55.8 |
| FP16 | 4 | 4/4 | 57.1688 → 57.1250 | -0.0767 | 1.67 | 4.94 | 11 | 1.34% | 56.1 |
| FP16 | 8 | 8/8 | 57.0292 → 56.9801 | -0.0861 | 0.818 | 2.38 | 6.71 | 0.633% | 55.8 |
| BF16 | 1 | 1/1 | 57.2210 → 57.2695 | 0.0847 | 0.406 | 1.06 | 2.72 | 0.301% | 55.8 |
| BF16 | 2 | 2/2 | 56.8061 → 56.8928 | 0.153 | 1.85 | 4.6 | 13.2 | 1.38% | 55.8 |
| BF16 | 4 | 4/4 | 57.1688 → 57.1053 | -0.111 | 1.67 | 4.73 | 12.9 | 1.32% | 56.1 |
| BF16 | 8 | 8/8 | 57.0292 → 56.9591 | -0.123 | 0.875 | 2.46 | 5.6 | 0.666% | 55.8 |

Largest raw absolute difference was **13.2** at BF16 with 2 requested estimators, original source row 76, column `q495`. Upstream 162 → SDM 175.

### Friedman1

168 context rows, 72 query rows, and 10 input features. Raw output is 999 native quantiles.

| Mode | E requested | E up/SDM | median RMSE, upstream → SDM | Score loss (%) | Raw MAE | P95 abs | Max abs | Rel L2 | Upstream default mean RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEFAULT | 1 | 1/1 | 0.8506 → 0.8491 | -0.178 | 0.00678 | 0.0173 | 0.0555 | 0.0598% | 0.874 |
| DEFAULT | 2 | 2/2 | 0.8928 → 0.8644 | -3.18 | 0.0729 | 0.215 | 1.33 | 0.699% | 0.912 |
| DEFAULT | 4 | 4/4 | 0.8541 → 0.8579 | 0.44 | 0.0528 | 0.148 | 0.397 | 0.477% | 0.874 |
| DEFAULT | 8 | 8/8 | 0.8562 → 0.8567 | 0.053 | 0.034 | 0.0975 | 0.375 | 0.304% | 0.871 |
| FP16 | 1 | 1/1 | 0.8506 → 0.8492 | -0.162 | 0.00732 | 0.0182 | 0.0463 | 0.064% | 0.874 |
| FP16 | 2 | 2/2 | 0.8928 → 0.8640 | -3.23 | 0.0728 | 0.215 | 1.31 | 0.7% | 0.912 |
| FP16 | 4 | 4/4 | 0.8541 → 0.8581 | 0.472 | 0.0524 | 0.148 | 0.384 | 0.474% | 0.874 |
| FP16 | 8 | 8/8 | 0.8562 → 0.8567 | 0.052 | 0.0338 | 0.0965 | 0.372 | 0.302% | 0.871 |
| BF16 | 1 | 1/1 | 0.8506 → 0.8541 | 0.417 | 0.0251 | 0.0599 | 0.183 | 0.212% | 0.874 |
| BF16 | 2 | 2/2 | 0.8928 → 0.8670 | -2.89 | 0.074 | 0.215 | 1.44 | 0.697% | 0.912 |
| BF16 | 4 | 4/4 | 0.8541 → 0.8612 | 0.836 | 0.0515 | 0.147 | 0.421 | 0.473% | 0.874 |
| BF16 | 8 | 8/8 | 0.8562 → 0.8590 | 0.326 | 0.0355 | 0.0982 | 0.278 | 0.313% | 0.871 |

Largest raw absolute difference was **1.44** at BF16 with 2 requested estimators, original source row 12, column `q001`. Upstream 5.81 → SDM 4.37.

### Friedman1 with NaNs

168 context rows, 72 query rows, and 10 input features. Raw output is 999 native quantiles.

| Mode | E requested | E up/SDM | median RMSE, upstream → SDM | Score loss (%) | Raw MAE | P95 abs | Max abs | Rel L2 | Upstream default mean RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEFAULT | 1 | 1/1 | 1.4476 → 1.4454 | -0.153 | 0.00813 | 0.0213 | 0.0545 | 0.0703% | 1.5 |
| DEFAULT | 2 | 2/2 | 1.4462 → 1.4372 | -0.625 | 0.106 | 0.328 | 1.05 | 1.06% | 1.51 |
| DEFAULT | 4 | 4/4 | 1.4614 → 1.4621 | 0.0487 | 0.138 | 0.418 | 1.34 | 1.4% | 1.52 |
| DEFAULT | 8 | 8/8 | 1.4229 → 1.4356 | 0.893 | 0.0609 | 0.172 | 0.44 | 0.545% | 1.49 |
| FP16 | 1 | 1/1 | 1.4476 → 1.4464 | -0.0856 | 0.00869 | 0.0225 | 0.0521 | 0.0743% | 1.5 |
| FP16 | 2 | 2/2 | 1.4462 → 1.4374 | -0.611 | 0.106 | 0.329 | 1.05 | 1.06% | 1.51 |
| FP16 | 4 | 4/4 | 1.4614 → 1.4625 | 0.0744 | 0.138 | 0.417 | 1.35 | 1.4% | 1.52 |
| FP16 | 8 | 8/8 | 1.4229 → 1.4357 | 0.896 | 0.0608 | 0.17 | 0.442 | 0.544% | 1.49 |
| BF16 | 1 | 1/1 | 1.4476 → 1.4492 | 0.114 | 0.0371 | 0.0986 | 0.208 | 0.327% | 1.5 |
| BF16 | 2 | 2/2 | 1.4462 → 1.4404 | -0.406 | 0.109 | 0.353 | 0.925 | 1.08% | 1.51 |
| BF16 | 4 | 4/4 | 1.4614 → 1.4616 | 0.0137 | 0.134 | 0.409 | 1.39 | 1.37% | 1.52 |
| BF16 | 8 | 8/8 | 1.4229 → 1.4376 | 1.03 | 0.0639 | 0.175 | 0.416 | 0.561% | 1.49 |

Largest raw absolute difference was **1.39** at BF16 with 4 requested estimators, original source row 5, column `q065`. Upstream 21.2 → SDM 19.9.

### Categorical clean

112 context rows, 48 query rows, and 5 input features. Raw output is probabilities.

| Mode | E requested | E up/SDM | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEFAULT | 1 | 1/1 | 100.00% → 100.00% | 0 | 0 | 0.284 | 8.73e-05 | 0.000518 | 0.00284 | 0.0605% |
| DEFAULT | 2 | 2/2 | 100.00% → 100.00% | 0 | 0 | 1.1 | 0.000482 | 0.000389 | 0.011 | 0.298% |
| DEFAULT | 4 | 4/4 | 100.00% → 100.00% | 0 | 0 | 2.68 | 0.000718 | 0.00237 | 0.0268 | 0.555% |
| DEFAULT | 8 | 8/8 | 100.00% → 100.00% | 0 | 0 | 1.13 | 0.000369 | 0.00108 | 0.0113 | 0.245% |
| FP16 | 1 | 1/1 | 100.00% → 100.00% | 0 | 0 | 0.454 | 0.000131 | 0.000605 | 0.00454 | 0.0957% |
| FP16 | 2 | 2/2 | 100.00% → 100.00% | 0 | 0 | 1.04 | 0.000468 | 0.000377 | 0.0104 | 0.288% |
| FP16 | 4 | 4/4 | 100.00% → 100.00% | 0 | 0 | 2.69 | 0.000739 | 0.00274 | 0.0269 | 0.559% |
| FP16 | 8 | 8/8 | 100.00% → 100.00% | 0 | 0 | 1.13 | 0.000367 | 0.00113 | 0.0113 | 0.244% |
| BF16 | 1 | 1/1 | 100.00% → 100.00% | 0 | 0 | 1.13 | 0.000305 | 0.00055 | 0.0113 | 0.235% |
| BF16 | 2 | 2/2 | 100.00% → 100.00% | 0 | 0 | 0.793 | 0.000329 | 0.000371 | 0.00793 | 0.199% |
| BF16 | 4 | 4/4 | 100.00% → 100.00% | 0 | 0 | 2.77 | 0.000745 | 0.00254 | 0.0277 | 0.574% |
| BF16 | 8 | 8/8 | 100.00% → 100.00% | 0 | 0 | 1.21 | 0.000431 | 0.00223 | 0.0121 | 0.267% |

Largest raw absolute difference was **0.0277** at BF16 with 4 requested estimators, original source row 18, column `0`. Upstream 0.874 → SDM 0.901.

### Categorical missing and unseen

112 context rows, 48 query rows, and 5 input features. Raw output is probabilities.

| Mode | E requested | E up/SDM | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEFAULT | 1 | 1/1 | 87.50% → 87.50% | 0 | 0 | 22.4 | 0.0446 | 0.143 | 0.224 | 10.5% |
| DEFAULT | 2 | 2/2 | 89.58% → 91.67% | -2.08 | 1 | 12.1 | 0.0291 | 0.105 | 0.121 | 7.01% |
| DEFAULT | 4 | 4/4 | 87.50% → 91.67% | -4.17 | 2 | 12.5 | 0.0269 | 0.0961 | 0.125 | 6.7% |
| DEFAULT | 8 | 8/8 | 87.50% → 91.67% | -4.17 | 2 | 17.1 | 0.0373 | 0.125 | 0.171 | 8.77% |
| FP16 | 1 | 1/1 | 87.50% → 87.50% | 0 | 0 | 22.5 | 0.0445 | 0.143 | 0.225 | 10.4% |
| FP16 | 2 | 2/2 | 89.58% → 91.67% | -2.08 | 1 | 12 | 0.029 | 0.104 | 0.12 | 6.98% |
| FP16 | 4 | 4/4 | 87.50% → 91.67% | -4.17 | 2 | 12.4 | 0.0269 | 0.0962 | 0.124 | 6.69% |
| FP16 | 8 | 8/8 | 87.50% → 91.67% | -4.17 | 2 | 17.1 | 0.0373 | 0.125 | 0.171 | 8.77% |
| BF16 | 1 | 1/1 | 87.50% → 89.58% | -2.08 | 1 | 22 | 0.0448 | 0.15 | 0.22 | 10.5% |
| BF16 | 2 | 2/2 | 89.58% → 91.67% | -2.08 | 1 | 12.3 | 0.0296 | 0.108 | 0.123 | 7.15% |
| BF16 | 4 | 4/4 | 87.50% → 91.67% | -4.17 | 2 | 12.2 | 0.0268 | 0.0976 | 0.122 | 6.62% |
| BF16 | 8 | 8/8 | 87.50% → 91.67% | -4.17 | 2 | 16.9 | 0.0372 | 0.125 | 0.169 | 8.73% |

Largest raw absolute difference was **0.225** at FP16 with 1 requested estimators, original source row 22, column `1`. Upstream 0.632 → SDM 0.857.

### 12-class ECOC

168 context rows, 72 query rows, and 12 input features. Raw output is probabilities.

| Mode | E requested | E up/SDM | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEFAULT | 1 | 1/1 | 72.22% → 73.61% | -1.39 | 1 | 7.26 | 0.00369 | 0.0191 | 0.0726 | 3.95% |
| DEFAULT | 2 | 1/2 | 72.22% → 72.22% | 0 | 4 | 11.2 | 0.00634 | 0.0379 | 0.112 | 7.04% |
| DEFAULT | 4 | 1/4 | 72.22% → 72.22% | 0 | 2 | 13.2 | 0.00577 | 0.0321 | 0.132 | 6.49% |
| DEFAULT | 8 | 1/8 | 72.22% → 73.61% | -1.39 | 1 | 9.73 | 0.00502 | 0.0282 | 0.0973 | 5.41% |
| FP16 | 1 | 1/1 | 72.22% → 73.61% | -1.39 | 1 | 7.25 | 0.00368 | 0.0193 | 0.0725 | 3.94% |
| FP16 | 2 | 1/2 | 72.22% → 72.22% | 0 | 4 | 11.2 | 0.00634 | 0.0378 | 0.112 | 7.04% |
| FP16 | 4 | 1/4 | 72.22% → 72.22% | 0 | 2 | 13.2 | 0.00576 | 0.032 | 0.132 | 6.48% |
| FP16 | 8 | 1/8 | 72.22% → 73.61% | -1.39 | 1 | 9.71 | 0.00501 | 0.0283 | 0.0971 | 5.4% |
| BF16 | 1 | 1/1 | 72.22% → 73.61% | -1.39 | 1 | 7.39 | 0.00374 | 0.0197 | 0.0739 | 4.02% |
| BF16 | 2 | 1/2 | 72.22% → 72.22% | 0 | 4 | 11.2 | 0.00632 | 0.0369 | 0.112 | 6.98% |
| BF16 | 4 | 1/4 | 72.22% → 72.22% | 0 | 2 | 13.3 | 0.0058 | 0.032 | 0.133 | 6.5% |
| BF16 | 8 | 1/8 | 72.22% → 73.61% | -1.39 | 1 | 9.73 | 0.00505 | 0.0282 | 0.0973 | 5.43% |

Largest raw absolute difference was **0.133** at BF16 with 4 requested estimators, original source row 209, column `7`. Upstream 0.511 → SDM 0.644.

### Digits

1,257 context rows, 540 query rows, and 64 input features. Raw output is probabilities.

| Mode | E requested | E up/SDM | accuracy, upstream → SDM | Score loss (pp) | Changed labels | Max Δprob (pp) | Raw MAE | P95 abs | Max abs | Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEFAULT | 1 | 1/1 | 99.81% → 99.81% | 0 | 0 | 0.93 | 1.48e-05 | 2.83e-06 | 0.0093 | 0.0827% |
| DEFAULT | 2 | 2/2 | 99.81% → 99.81% | 0 | 0 | 21.3 | 0.000276 | 7.6e-05 | 0.213 | 1.65% |
| DEFAULT | 4 | 4/4 | 99.63% → 99.81% | -0.185 | 1 | 13 | 0.000225 | 5.2e-05 | 0.13 | 1.14% |
| DEFAULT | 8 | 8/8 | 99.81% → 99.81% | 0 | 0 | 3.67 | 9.96e-05 | 3.88e-05 | 0.0367 | 0.412% |
| FP16 | 1 | 1/1 | 99.81% → 99.81% | 0 | 0 | 1.06 | 1.59e-05 | 2.68e-06 | 0.0106 | 0.0952% |
| FP16 | 2 | 2/2 | 99.81% → 99.81% | 0 | 0 | 21.3 | 0.000277 | 7.72e-05 | 0.213 | 1.66% |
| FP16 | 4 | 4/4 | 99.63% → 99.81% | -0.185 | 1 | 13.1 | 0.000225 | 5.09e-05 | 0.131 | 1.14% |
| FP16 | 8 | 8/8 | 99.81% → 99.81% | 0 | 0 | 3.7 | 0.0001 | 3.84e-05 | 0.037 | 0.415% |
| BF16 | 1 | 1/1 | 99.81% → 99.81% | 0 | 0 | 1.27 | 3.12e-05 | 9.98e-06 | 0.0127 | 0.135% |
| BF16 | 2 | 2/2 | 99.81% → 99.81% | 0 | 0 | 22.1 | 0.000277 | 7.55e-05 | 0.221 | 1.67% |
| BF16 | 4 | 4/4 | 99.63% → 99.81% | -0.185 | 1 | 13.7 | 0.000227 | 4.65e-05 | 0.137 | 1.16% |
| BF16 | 8 | 8/8 | 99.81% → 99.81% | 0 | 0 | 3.75 | 0.000101 | 3.6e-05 | 0.0375 | 0.424% |

Largest raw absolute difference was **0.221** at BF16 with 2 requested estimators, original source row 1038, column `9`. Upstream 0.559 → SDM 0.779.

## Public APIs and metric definitions

- Upstream uses `CausiloClassifier.predict_proba()` for classification and `CausiloRegressor.predict(output_type="raw")` for quantile comparison. SDM uses `CausiloV1_5` with its default recipe. These calls return the probability and 999-quantile tensors compared here.
- Upstream's default regression `predict()` returns a scalar mean. SDM returns a quantile table, so there is no default SDM scalar to compare directly. The two median RMSE columns score q500 for both systems. The upstream mean RMSE column separately reports the upstream default scalar score.
- CUDA uses upstream's built-in mixed precision throughout. SDM default runs without caller autocast. The FP16 and BF16 columns apply ordinary PyTorch autocast around SDM only. Both models choose their own kernels. The optional modes reuse the same upstream results.
- Upstream reads the local weights through its public `checkpoint_path`. SDM resolves the same files from a standard offline Hugging Face cache. Torch is 2.14.0 upstream and 2.15.0 in SDM. Both use their shipped preprocessing and ensemble assignments. ECOC uses one fitted upstream estimator for every requested count.
- Raw MAE, P95 abs, and max abs aggregate absolute errors across all query rows and output columns. Relative L2 is `100 * norm(SDM - upstream) / norm(upstream)`. Classification raw errors use probabilities on a 0-to-1 scale. The max probability shift column expresses the same maximum in percentage points.

### SDM one-shot versus fit/predict

Maximum absolute output difference between the two SDM public call paths, on the same query order.

| SDM setting | Probabilities | Quantiles |
|---|---:|---:|
| CPU DEFAULT | 0 | 0 |
| CUDA DEFAULT | 2.68e-06 | 0.000397 |
| CUDA FP16 | 0.00185 | 0.155 |
| CUDA BF16 | 0.0172 | 2.48 |

Checked all 144 configurations for shape, ordered columns and finite values. Non-finite output positions observed across paired arrays: 0.

From the Causilo directory, run `python scripts/stock_comparison.py <implementation> <device> <inputs> <scratch>` for both implementations and devices. Render with `python scripts/precision_report.py <scratch> <inputs> refs/public_as_is_comparison --stock`. [Frozen inputs](refs/public_comparison/inputs_with_digits.npz) · [Archived original runs](refs/public_as_is_comparison/)
