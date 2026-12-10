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

SwiGLU sums the feed-forward GPU time across row interaction, column interaction, and ICL. It includes the input and output projections, so the comparison reflects both kernel fusion and projection precision. The parent stages also include this work.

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
| 128 | Cell embedding | 0.130 | 0.117 | 0.90x |
| 128 | Row encoder | 5.403 | 5.437 | 1.01x |
| 128 | Row interaction | 2.390 | 2.789 | 1.17x |
| 128 | Column interaction | 2.856 | 2.511 | 0.88x |
| 128 | ICL | 7.499 | 8.208 | 1.09x |
| 128 | SwiGLU | 4.299 | 4.782 | 1.11x |
| 512 | Cell embedding | 0.177 | 0.139 | 0.78x |
| 512 | Row encoder | 9.974 | 10.450 | 1.05x |
| 512 | Row interaction | 5.464 | 6.524 | 1.19x |
| 512 | Column interaction | 4.279 | 3.755 | 0.88x |
| 512 | ICL | 11.930 | 12.982 | 1.09x |
| 512 | SwiGLU | 6.849 | 7.488 | 1.09x |
| 2,048 | Cell embedding | 0.506 | 0.256 | 0.50x |
| 2,048 | Row encoder | 41.925 | 42.480 | 1.01x |
| 2,048 | Row interaction | 26.152 | 29.890 | 1.14x |
| 2,048 | Column interaction | 14.847 | 12.240 | 0.82x |
| 2,048 | ICL | 33.182 | 35.485 | 1.07x |
| 2,048 | SwiGLU | 19.890 | 18.650 | 0.94x |
| 4,096 | Cell embedding | 1.143 | 0.538 | 0.47x |
| 4,096 | Row encoder | 107.369 | 112.629 | 1.05x |
| 4,096 | Row interaction | 70.336 | 82.691 | 1.18x |
| 4,096 | Column interaction | 34.815 | 29.137 | 0.84x |
| 4,096 | ICL | 76.999 | 84.713 | 1.10x |
| 4,096 | SwiGLU | 39.061 | 37.523 | 0.96x |
| 8,192 | Cell embedding | 2.352 | 1.118 | 0.48x |
| 8,192 | Row encoder | 251.270 | 266.611 | 1.06x |
| 8,192 | Row interaction | 159.826 | 191.515 | 1.20x |
| 8,192 | Column interaction | 85.719 | 72.898 | 0.85x |
| 8,192 | ICL | 218.167 | 235.324 | 1.08x |
| 8,192 | SwiGLU | 86.473 | 85.277 | 0.99x |
| 16,384 | Cell embedding | 4.707 | 2.210 | 0.47x |
| 16,384 | Row encoder | 527.856 | 580.772 | 1.10x |
| 16,384 | Row interaction | 339.628 | 425.529 | 1.25x |
| 16,384 | Column interaction | 175.966 | 150.566 | 0.86x |
| 16,384 | ICL | 638.620 | 707.792 | 1.11x |
| 16,384 | SwiGLU | 182.962 | 175.295 | 0.96x |
| 32,768 | Cell embedding | 10.236 | 5.275 | 0.52x |
| 32,768 | Row encoder | 1067.116 | 1171.765 | 1.10x |
| 32,768 | Row interaction | 688.958 | 864.156 | 1.25x |
| 32,768 | Column interaction | 352.818 | 297.331 | 0.84x |
| 32,768 | ICL | 1950.903 | 2094.173 | 1.07x |
| 32,768 | SwiGLU | 359.592 | 341.158 | 0.95x |
| 65,536 | Cell embedding | 21.857 | 11.817 | 0.54x |
| 65,536 | Row encoder | 2202.678 | 2373.620 | 1.08x |
| 65,536 | Row interaction | 1444.845 | 1740.301 | 1.20x |
| 65,536 | Column interaction | 703.591 | 611.315 | 0.87x |
| 65,536 | ICL | 6566.262 | 6879.552 | 1.05x |
| 65,536 | SwiGLU | 721.028 | 689.885 | 0.96x |
| 98,304 | Cell embedding | 33.064 | 17.871 | 0.54x |
| 98,304 | Row encoder | 3308.818 | 3594.293 | 1.09x |
| 98,304 | Row interaction | 2169.081 | 2640.186 | 1.22x |
| 98,304 | Column interaction | 1058.075 | 921.143 | 0.87x |
| 98,304 | ICL | 14067.506 | 14400.350 | 1.02x |
| 98,304 | SwiGLU | 1096.741 | 1057.728 | 0.96x |

</details>

<details>
<summary>64 features · GPU time in milliseconds</summary>

| Total rows | Stage | Upstream (ms) | SDM (ms) | SDM ÷ upstream |
|---:|---|---:|---:|---:|
| 128 | Cell embedding | 0.212 | 0.149 | 0.70x |
| 128 | Row encoder | 23.752 | 18.079 | 0.76x |
| 128 | Row interaction | 4.930 | 4.638 | 0.94x |
| 128 | Column interaction | 18.560 | 13.263 | 0.71x |
| 128 | ICL | 7.414 | 8.216 | 1.11x |
| 128 | SwiGLU | 9.365 | 9.190 | 0.98x |
| 512 | Cell embedding | 1.124 | 0.401 | 0.36x |
| 512 | Row encoder | 80.815 | 63.585 | 0.79x |
| 512 | Row interaction | 31.183 | 27.814 | 0.89x |
| 512 | Column interaction | 47.910 | 35.294 | 0.74x |
| 512 | ICL | 12.428 | 13.689 | 1.10x |
| 512 | SwiGLU | 18.906 | 18.731 | 0.99x |
| 2,048 | Cell embedding | 4.640 | 2.072 | 0.45x |
| 2,048 | Row encoder | 361.191 | 320.087 | 0.89x |
| 2,048 | Row interaction | 165.413 | 160.437 | 0.97x |
| 2,048 | Column interaction | 188.185 | 156.597 | 0.83x |
| 2,048 | ICL | 36.824 | 38.301 | 1.04x |
| 2,048 | SwiGLU | 68.074 | 64.034 | 0.94x |
| 4,096 | Cell embedding | 10.147 | 5.063 | 0.50x |
| 4,096 | Row encoder | 709.016 | 626.003 | 0.88x |
| 4,096 | Row interaction | 331.259 | 318.056 | 0.96x |
| 4,096 | Column interaction | 361.712 | 300.886 | 0.83x |
| 4,096 | ICL | 80.686 | 82.947 | 1.03x |
| 4,096 | SwiGLU | 129.654 | 118.985 | 0.92x |
| 8,192 | Cell embedding | 21.795 | 11.336 | 0.52x |
| 8,192 | Row encoder | 1407.409 | 1265.772 | 0.90x |
| 8,192 | Row interaction | 667.839 | 653.327 | 0.98x |
| 8,192 | Column interaction | 705.076 | 597.000 | 0.85x |
| 8,192 | ICL | 217.245 | 238.534 | 1.10x |
| 8,192 | SwiGLU | 255.675 | 241.025 | 0.94x |
| 16,384 | Cell embedding | 44.138 | 22.215 | 0.50x |
| 16,384 | Row encoder | 2808.709 | 2557.048 | 0.91x |
| 16,384 | Row interaction | 1349.872 | 1324.986 | 0.98x |
| 16,384 | Column interaction | 1388.374 | 1201.301 | 0.87x |
| 16,384 | ICL | 639.451 | 710.558 | 1.11x |
| 16,384 | SwiGLU | 514.161 | 485.525 | 0.94x |
| 32,768 | Cell embedding | 89.458 | 45.082 | 0.50x |
| 32,768 | Row encoder | 5702.861 | 5128.534 | 0.90x |
| 32,768 | Row interaction | 2964.954 | 2652.776 | 0.89x |
| 32,768 | Column interaction | 2595.627 | 2413.568 | 0.93x |
| 32,768 | ICL | 1955.889 | 2099.751 | 1.07x |
| 32,768 | SwiGLU | 924.334 | 961.418 | 1.04x |
| 65,536 | Cell embedding | 175.640 | 94.242 | 0.54x |
| 65,536 | Row encoder | 11469.843 | 10279.988 | 0.90x |
| 65,536 | Row interaction | 5926.674 | 5316.666 | 0.90x |
| 65,536 | Column interaction | 5221.717 | 4834.651 | 0.93x |
| 65,536 | ICL | 6635.354 | 6934.411 | 1.05x |
| 65,536 | SwiGLU | 1850.984 | 1927.673 | 1.04x |
| 98,304 | Cell embedding | 3645.926 | 144.546 | 0.04x |
| 98,304 | Row encoder | 78653.387 | 15378.269 | 0.20x |
| 98,304 | Row interaction | 37840.682 | 7968.026 | 0.21x |
| 98,304 | Column interaction | 35029.741 | 7214.301 | 0.21x |
| 98,304 | ICL | 14699.815 | 14173.343 | 0.96x |
| 98,304 | SwiGLU | 13861.430 | 2906.992 | 0.21x |

</details>

## Measurement

- Upstream calls `fit()` followed by `predict(output_type="raw")` with its default uncached policy. SDM uses the public one-shot API with its default recipe. Both start from the same seeded CPU arrays and return predictions to the CPU.
- Each case ran in a fresh process with 2 PyTorch CPU threads and 1 warm-up at the benchmark size. This run used 3 timed calls per case, with CUDA synchronization before and after each call. Times include preprocessing and transfers.
- Stage times sum GPU kernels, copies, and zero fills attributed to their Python call frames in 1 separate CUDA profiler trace per case. The stage figures use the same row counts as the end-to-end figure.
- To reproduce an individual case, pass `--size CONTEXT QUERY FEATURES` to the benchmark runner. Use `QUERY = ROWS // 5` and `CONTEXT = ROWS - QUERY`, and write both implementations to `RAW/ROWS_FEATURES` before rendering `RAW`.
- Upstream commit `9507adc` uses PyTorch 2.14.0+cu130. SDM uses PyTorch 2.15.0+cu132. [Benchmark runner](scripts/inference_speed.py) · [Report renderer](scripts/inference_speed_report.py)
