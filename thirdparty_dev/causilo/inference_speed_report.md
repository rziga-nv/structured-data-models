# Causilo v1.5 inference speed

Uncached public regression inference on an NVIDIA L4 with one estimator. The same nine row counts are measured at 8 and 64 features, with approximately 80% context and 20% query rows. Upstream uses its stock CUDA precision policy. SDM uses FP16 autocast.

## Runtime by row count

![End-to-end wall time versus total rows](refs/inference_speed/cuda_runtime_by_rows.png)

## Peak VRAM by row count

![Peak allocated VRAM versus total rows](refs/inference_speed/cuda_vram_by_rows.png)

VRAM is peak PyTorch allocation during the timed calls, including loaded weights. The allocator's reserved but unused memory is excluded.

## Stage runtime by row count

![GPU time by stage versus total rows](refs/inference_speed/cuda_stage_runtime_by_rows.png)

## Runtime ratios

![SDM time divided by upstream time for every input size and stage](refs/inference_speed/cuda_latency_ratios.png)

Ratios below 1x favor SDM. Colors saturate outside 0.25x to 4x, with the measured ratios printed in each cell. The row encoder includes cell embedding, row interaction, column interaction, and readout. ICL includes the prediction head.

Upstream used its stock memory-bounded recomputation path at 98,304 rows at 64 features. The stage timings include the repeated GPU work.

## Whole model and peak GPU memory

Latency is in seconds. Brackets show the interquartile range for repeated calls. Memory is peak PyTorch allocation in GiB, including the model weights.

### 8 features

| Total rows | Upstream (s) | SDM (s) | SDM ÷ upstream | Upstream (GiB) | SDM (GiB) |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.087 [0.082, 0.087] | 0.090 [0.090, 0.091] | 1.04x | 1.16 | 1.05 |
| 512 | 0.075 [0.075, 0.076] | 0.089 [0.088, 0.090] | 1.18x | 1.18 | 1.06 |
| 2,048 | 0.110 [0.109, 0.110] | 0.123 [0.123, 0.123] | 1.12x | 1.29 | 1.15 |
| 4,096 | 0.217 [0.217, 0.218] | 0.240 [0.239, 0.240] | 1.11x | 1.44 | 1.28 |
| 8,192 | 0.512 [0.510, 0.514] | 0.544 [0.543, 0.545] | 1.06x | 1.75 | 1.52 |
| 16,384 | 1.218 [1.217, 1.222] | 1.334 [1.332, 1.335] | 1.09x | 2.36 | 2.01 |
| 32,768 | 3.089 [3.086, 3.090] | 3.330 [3.328, 3.332] | 1.08x | 3.58 | 2.44 |
| 65,536 | 8.948 [8.946, 8.949] | 9.378 [9.371, 9.387] | 1.05x | 6.27 | 2.83 |
| 98,304 | 17.645 [17.600, 17.676] | 18.430 [18.400, 18.482] | 1.04x | 8.27 | 3.71 |

### 64 features

| Total rows | Upstream (s) | SDM (s) | SDM ÷ upstream | Upstream (GiB) | SDM (GiB) |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.078 [0.078, 0.078] | 0.087 [0.087, 0.089] | 1.12x | 1.27 | 1.13 |
| 512 | 0.127 [0.127, 0.128] | 0.122 [0.122, 0.123] | 0.96x | 1.43 | 1.22 |
| 2,048 | 0.428 [0.427, 0.428] | 0.395 [0.394, 0.395] | 0.92x | 2.23 | 1.75 |
| 4,096 | 0.825 [0.824, 0.826] | 0.754 [0.754, 0.755] | 0.91x | 3.31 | 2.41 |
| 8,192 | 1.670 [1.667, 1.672] | 1.555 [1.555, 1.556] | 0.93x | 5.47 | 2.68 |
| 16,384 | 3.513 [3.509, 3.515] | 3.347 [3.344, 3.347] | 0.95x | 9.78 | 3.19 |
| 32,768 | 7.778 [7.776, 7.784] | 7.386 [7.384, 7.389] | 0.95x | 12.67 | 4.20 |
| 65,536 | 18.244 [18.227, 18.277] | 17.456 [17.423, 17.458] | 0.96x | 14.81 | 6.36 |
| 98,304 | 92.642 [92.613, 92.938] | 29.606 [29.603, 29.608] | 0.32x | 8.17 | 9.02 |

## CUDA stage timings

<details>
<summary>8 features · GPU time in milliseconds</summary>

| Total rows | Stage | Upstream (ms) | SDM (ms) | SDM ÷ upstream |
|---:|---|---:|---:|---:|
| 128 | Cell embedding | 0.130 | 0.116 | 0.89x |
| 128 | Row encoder | 5.403 | 5.430 | 1.00x |
| 128 | Row interaction | 2.391 | 2.785 | 1.16x |
| 128 | Column interaction | 2.855 | 2.508 | 0.88x |
| 128 | ICL | 7.500 | 8.194 | 1.09x |
| 512 | Cell embedding | 0.177 | 0.139 | 0.79x |
| 512 | Row encoder | 9.968 | 10.422 | 1.05x |
| 512 | Row interaction | 5.455 | 6.505 | 1.19x |
| 512 | Column interaction | 4.283 | 3.747 | 0.87x |
| 512 | ICL | 11.927 | 12.943 | 1.09x |
| 2,048 | Cell embedding | 0.509 | 0.255 | 0.50x |
| 2,048 | Row encoder | 42.064 | 42.728 | 1.02x |
| 2,048 | Row interaction | 26.244 | 30.075 | 1.15x |
| 2,048 | Column interaction | 14.896 | 12.303 | 0.83x |
| 2,048 | ICL | 33.564 | 35.761 | 1.07x |
| 4,096 | Cell embedding | 1.173 | 0.538 | 0.46x |
| 4,096 | Row encoder | 106.817 | 112.991 | 1.06x |
| 4,096 | Row interaction | 69.848 | 82.961 | 1.19x |
| 4,096 | Column interaction | 34.733 | 29.228 | 0.84x |
| 4,096 | ICL | 76.807 | 84.378 | 1.10x |
| 8,192 | Cell embedding | 2.419 | 1.128 | 0.47x |
| 8,192 | Row encoder | 251.564 | 267.086 | 1.06x |
| 8,192 | Row interaction | 159.991 | 191.966 | 1.20x |
| 8,192 | Column interaction | 85.786 | 72.916 | 0.85x |
| 8,192 | ICL | 219.752 | 235.106 | 1.07x |
| 16,384 | Cell embedding | 4.735 | 2.240 | 0.47x |
| 16,384 | Row encoder | 528.596 | 582.710 | 1.10x |
| 16,384 | Row interaction | 340.263 | 427.449 | 1.26x |
| 16,384 | Column interaction | 176.067 | 150.514 | 0.85x |
| 16,384 | ICL | 643.696 | 714.934 | 1.11x |
| 32,768 | Cell embedding | 10.247 | 5.288 | 0.52x |
| 32,768 | Row encoder | 1070.027 | 1178.771 | 1.10x |
| 32,768 | Row interaction | 691.651 | 870.396 | 1.26x |
| 32,768 | Column interaction | 353.033 | 298.108 | 0.84x |
| 32,768 | ICL | 1965.202 | 2110.902 | 1.07x |
| 65,536 | Cell embedding | 21.866 | 11.840 | 0.54x |
| 65,536 | Row encoder | 2200.489 | 2388.065 | 1.09x |
| 65,536 | Row interaction | 1441.469 | 1754.029 | 1.22x |
| 65,536 | Column interaction | 704.711 | 611.999 | 0.87x |
| 65,536 | ICL | 6632.036 | 6942.259 | 1.05x |
| 98,304 | Cell embedding | 33.184 | 17.896 | 0.54x |
| 98,304 | Row encoder | 3327.905 | 3633.032 | 1.09x |
| 98,304 | Row interaction | 2186.443 | 2675.622 | 1.22x |
| 98,304 | Column interaction | 1059.516 | 924.416 | 0.87x |
| 98,304 | ICL | 14317.879 | 14687.066 | 1.03x |

</details>

<details>
<summary>64 features · GPU time in milliseconds</summary>

| Total rows | Stage | Upstream (ms) | SDM (ms) | SDM ÷ upstream |
|---:|---|---:|---:|---:|
| 128 | Cell embedding | 0.213 | 0.149 | 0.70x |
| 128 | Row encoder | 23.945 | 18.060 | 0.75x |
| 128 | Row interaction | 5.002 | 4.630 | 0.93x |
| 128 | Column interaction | 18.678 | 13.252 | 0.71x |
| 128 | ICL | 7.445 | 8.212 | 1.10x |
| 512 | Cell embedding | 1.138 | 0.402 | 0.35x |
| 512 | Row encoder | 80.605 | 63.485 | 0.79x |
| 512 | Row interaction | 31.103 | 27.766 | 0.89x |
| 512 | Column interaction | 47.778 | 35.242 | 0.74x |
| 512 | ICL | 12.627 | 13.300 | 1.05x |
| 2,048 | Cell embedding | 4.643 | 2.076 | 0.45x |
| 2,048 | Row encoder | 361.407 | 320.310 | 0.89x |
| 2,048 | Row interaction | 165.460 | 160.567 | 0.97x |
| 2,048 | Column interaction | 188.360 | 156.693 | 0.83x |
| 2,048 | ICL | 36.602 | 38.502 | 1.05x |
| 4,096 | Cell embedding | 10.165 | 5.034 | 0.50x |
| 4,096 | Row encoder | 708.780 | 625.776 | 0.88x |
| 4,096 | Row interaction | 330.784 | 318.130 | 0.96x |
| 4,096 | Column interaction | 361.888 | 300.641 | 0.83x |
| 4,096 | ICL | 81.160 | 83.355 | 1.03x |
| 8,192 | Cell embedding | 21.777 | 11.372 | 0.52x |
| 8,192 | Row encoder | 1407.891 | 1266.290 | 0.90x |
| 8,192 | Row interaction | 668.712 | 653.667 | 0.98x |
| 8,192 | Column interaction | 704.658 | 597.153 | 0.85x |
| 8,192 | ICL | 219.285 | 239.745 | 1.09x |
| 16,384 | Cell embedding | 44.153 | 22.237 | 0.50x |
| 16,384 | Row encoder | 2810.461 | 2560.337 | 0.91x |
| 16,384 | Row interaction | 1351.420 | 1326.284 | 0.98x |
| 16,384 | Column interaction | 1388.658 | 1203.267 | 0.87x |
| 16,384 | ICL | 644.426 | 716.596 | 1.11x |
| 32,768 | Cell embedding | 89.740 | 45.064 | 0.50x |
| 32,768 | Row encoder | 5718.371 | 5143.850 | 0.90x |
| 32,768 | Row interaction | 2974.917 | 2659.099 | 0.89x |
| 32,768 | Column interaction | 2600.628 | 2422.563 | 0.93x |
| 32,768 | ICL | 1989.630 | 2139.751 | 1.08x |
| 65,536 | Cell embedding | 175.629 | 94.311 | 0.54x |
| 65,536 | Row encoder | 11454.735 | 10290.526 | 0.90x |
| 65,536 | Row interaction | 5918.244 | 5319.155 | 0.90x |
| 65,536 | Column interaction | 5215.263 | 4842.633 | 0.93x |
| 65,536 | ICL | 6569.778 | 6969.119 | 1.06x |
| 98,304 | Cell embedding | 3626.459 | 143.897 | 0.04x |
| 98,304 | Row encoder | 78429.700 | 15363.817 | 0.20x |
| 98,304 | Row interaction | 37667.423 | 7965.847 | 0.21x |
| 98,304 | Column interaction | 35000.523 | 7202.717 | 0.21x |
| 98,304 | ICL | 14721.840 | 14011.711 | 0.95x |

</details>

## Measurement

- Upstream calls `fit()` followed by `predict(output_type="raw")` with its default uncached policy. SDM uses the public one-shot API with its default recipe. Both start from the same seeded CPU arrays and return predictions to the CPU.
- Each case ran in a fresh process with 2 PyTorch CPU threads and 1 warm-up at the benchmark size. This run used 3 timed calls per case, with CUDA synchronization before and after each call. Times include preprocessing and transfers.
- Stage times sum GPU kernels, copies, and zero fills attributed to their Python call frames in 1 separate CUDA profiler trace per case. The stage figures use the same row counts as the end-to-end figure.
- To reproduce an individual case, pass `--size CONTEXT QUERY FEATURES` to the benchmark runner. Use `QUERY = ROWS // 5` and `CONTEXT = ROWS - QUERY`, and write both implementations to `RAW/ROWS_FEATURES` before rendering `RAW`.
- Upstream commit `9507adc` uses PyTorch 2.14.0+cu130. SDM uses PyTorch 2.15.0+cu132. [Benchmark runner](scripts/inference_speed.py) · [Report renderer](scripts/inference_speed_report.py)
