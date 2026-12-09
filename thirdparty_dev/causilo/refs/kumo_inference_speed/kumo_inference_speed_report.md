# Kumo Tabular Large and Causilo v1.5 inference speed

Uncached regression on NVIDIA L4 using the pretrained SDM models, the default recipe for each model, one estimator, and FP16 autocast.

## Whole model and peak GPU memory

![End-to-end wall time and peak GPU allocation](whole_model.png)

Wall time includes preprocessing, data transfers, and output processing. Brackets show the interquartile range. Peak GPU allocation includes loaded weights. Ratios below 1 favor Kumo.

| Context / query / input features | Causilo (ms) | Kumo (ms) | Kumo ÷ Causilo | Causilo (GiB) | Kumo (GiB) |
|---|---:|---:|---:|---:|---:|
| 103 / 25 / 8 | 90.073 [89.913, 91.768] | 82.124 [81.822, 83.128] | 0.91x | 1.046 | 0.814 |
| 103 / 25 / 64 | 104.773 [104.707, 104.991] | 95.800 [95.607, 95.960] | 0.91x | 1.128 | 0.872 |
| 103 / 25 / 500 | 299.559 [299.074, 300.189] | 167.881 [167.720, 168.232] | 0.56x | 1.772 | 1.327 |
| 410 / 102 / 8 | 104.632 [104.524, 104.759] | 95.801 [95.708, 95.884] | 0.92x | 1.065 | 0.836 |
| 410 / 102 / 64 | 134.503 [134.402, 134.513] | 97.464 [97.006, 101.659] | 0.72x | 1.224 | 0.991 |
| 410 / 102 / 500 | 773.083 [772.778, 773.239] | 421.399 [421.203, 421.752] | 0.55x | 2.506 | 2.160 |
| 1,639 / 409 / 8 | 128.997 [128.796, 129.061] | 95.589 [95.532, 95.627] | 0.74x | 1.154 | 0.933 |
| 1,639 / 409 / 64 | 401.049 [400.846, 401.140] | 227.793 [227.589, 228.386] | 0.57x | 1.747 | 1.536 |
| 1,639 / 409 / 500 | 2639.266 [2639.001, 2639.493] | 1409.265 [1409.048, 1410.623] | 0.53x | 3.254 | 2.688 |
| 3,277 / 819 / 8 | 243.722 [242.967, 248.166] | 140.402 [139.525, 140.542] | 0.58x | 1.276 | 1.063 |
| 3,277 / 819 / 64 | 761.966 [761.670, 762.947] | 436.540 [436.147, 436.953] | 0.57x | 2.409 | 2.269 |
| 3,277 / 819 / 500 | 5038.968 [5037.486, 5039.999] | 2719.038 [2718.453, 2719.485] | 0.54x | 4.241 | 3.192 |
| 6,554 / 1,638 / 8 | 551.496 [550.201, 552.287] | 333.661 [331.684, 335.900] | 0.61x | 1.521 | 1.324 |
| 6,554 / 1,638 / 64 | 1564.148 [1563.939, 1564.298] | 900.733 [900.163, 901.177] | 0.58x | 2.680 | 2.458 |
| 6,554 / 1,638 / 500 | 10048.432 [10047.257, 10058.589] | 5432.364 [5431.342, 5432.716] | 0.54x | 6.234 | 4.201 |
| 13,108 / 3,276 / 8 | 1334.755 [1334.373, 1335.378] | 865.921 [865.208, 866.335] | 0.65x | 2.009 | 1.843 |
| 13,108 / 3,276 / 64 | 3348.818 [3348.229, 3348.997] | 1985.897 [1985.781, 1988.259] | 0.59x | 3.185 | 2.735 |
| 13,108 / 3,276 / 500 | 20244.454 [20230.824, 20266.641] | 11092.356 [11088.530, 11100.076] | 0.55x | 10.184 | 6.220 |
| 26,215 / 6,553 / 8 | 3330.150 [3328.802, 3330.587] | 2405.093 [2401.473, 2405.918] | 0.72x | 2.443 | 2.389 |
| 26,215 / 6,553 / 64 | 7397.314 [7390.002, 7398.154] | 4642.480 [4640.435, 4644.425] | 0.63x | 4.195 | 3.286 |
| 26,215 / 6,553 / 500 | 41296.306 [41237.648, 41392.646] | 23164.205 [23091.094, 23249.466] | 0.56x | 18.086 | 10.254 |

## CUDA stage timings

![GPU time by stage](stages.png)

Stage times sum GPU kernels, copies, and zero fills attributed to the stage in separate CUDA profiler runs. The row encoder includes cell embedding, row and column interaction, and readout. ICL includes the prediction head.

<details>
<summary>8 input features · GPU time in milliseconds</summary>

| Context / query | Stage | Causilo (ms) | Kumo (ms) | Kumo ÷ Causilo |
|---|---|---:|---:|---:|
| 103 / 25 | Cell embedding | 0.116 | 0.105 | 0.91x |
| 103 / 25 | Row encoder | 5.429 | 2.613 | 0.48x |
| 103 / 25 | Row interaction | 2.781 | 1.074 | 0.39x |
| 103 / 25 | Column interaction | 2.511 | 1.417 | 0.56x |
| 103 / 25 | ICL | 8.208 | 8.243 | 1.00x |
| 410 / 102 | Cell embedding | 0.138 | 0.122 | 0.88x |
| 410 / 102 | Row encoder | 10.395 | 4.871 | 0.47x |
| 410 / 102 | Row interaction | 6.495 | 2.523 | 0.39x |
| 410 / 102 | Column interaction | 3.730 | 2.203 | 0.59x |
| 410 / 102 | ICL | 12.953 | 11.491 | 0.89x |
| 1,639 / 409 | Cell embedding | 0.282 | 0.240 | 0.85x |
| 1,639 / 409 | Row encoder | 43.358 | 18.062 | 0.42x |
| 1,639 / 409 | Row interaction | 30.474 | 11.748 | 0.39x |
| 1,639 / 409 | Column interaction | 12.504 | 6.021 | 0.48x |
| 1,639 / 409 | ICL | 36.142 | 28.520 | 0.79x |
| 3,277 / 819 | Cell embedding | 0.601 | 0.479 | 0.80x |
| 3,277 / 819 | Row encoder | 114.441 | 43.555 | 0.38x |
| 3,277 / 819 | Row interaction | 84.146 | 29.622 | 0.35x |
| 3,277 / 819 | Column interaction | 29.429 | 13.339 | 0.45x |
| 3,277 / 819 | ICL | 86.456 | 74.328 | 0.86x |
| 6,554 / 1,638 | Cell embedding | 1.155 | 1.219 | 1.05x |
| 6,554 / 1,638 | Row encoder | 270.086 | 110.314 | 0.41x |
| 6,554 / 1,638 | Row interaction | 194.570 | 75.381 | 0.39x |
| 6,554 / 1,638 | Column interaction | 73.278 | 33.360 | 0.46x |
| 6,554 / 1,638 | ICL | 240.819 | 199.618 | 0.83x |
| 13,108 / 3,276 | Cell embedding | 2.292 | 3.228 | 1.41x |
| 13,108 / 3,276 | Row encoder | 586.128 | 236.877 | 0.40x |
| 13,108 / 3,276 | Row interaction | 430.570 | 156.832 | 0.36x |
| 13,108 / 3,276 | Column interaction | 150.777 | 75.775 | 0.50x |
| 13,108 / 3,276 | ICL | 715.465 | 605.169 | 0.85x |
| 26,215 / 6,553 | Cell embedding | 5.346 | 6.444 | 1.21x |
| 26,215 / 6,553 | Row encoder | 1178.794 | 476.661 | 0.40x |
| 26,215 / 6,553 | Row interaction | 870.004 | 316.005 | 0.36x |
| 26,215 / 6,553 | Column interaction | 298.405 | 151.832 | 0.51x |
| 26,215 / 6,553 | ICL | 2113.214 | 1903.411 | 0.90x |

</details>

<details>
<summary>64 input features · GPU time in milliseconds</summary>

| Context / query | Stage | Causilo (ms) | Kumo (ms) | Kumo ÷ Causilo |
|---|---|---:|---:|---:|
| 103 / 25 | Cell embedding | 0.148 | 0.192 | 1.30x |
| 103 / 25 | Row encoder | 18.010 | 10.057 | 0.56x |
| 103 / 25 | Row interaction | 4.606 | 2.665 | 0.58x |
| 103 / 25 | Column interaction | 13.227 | 7.177 | 0.54x |
| 103 / 25 | ICL | 8.205 | 8.273 | 1.01x |
| 410 / 102 | Cell embedding | 0.407 | 0.460 | 1.13x |
| 410 / 102 | Row encoder | 63.885 | 32.669 | 0.51x |
| 410 / 102 | Row interaction | 27.833 | 14.590 | 0.52x |
| 410 / 102 | Column interaction | 35.571 | 17.560 | 0.49x |
| 410 / 102 | ICL | 13.714 | 12.252 | 0.89x |
| 1,639 / 409 | Cell embedding | 2.084 | 3.238 | 1.55x |
| 1,639 / 409 | Row encoder | 320.420 | 172.324 | 0.54x |
| 1,639 / 409 | Row interaction | 160.691 | 89.673 | 0.56x |
| 1,639 / 409 | Column interaction | 156.665 | 78.917 | 0.50x |
| 1,639 / 409 | ICL | 38.808 | 36.542 | 0.94x |
| 3,277 / 819 | Cell embedding | 5.036 | 6.439 | 1.28x |
| 3,277 / 819 | Row encoder | 626.415 | 339.697 | 0.54x |
| 3,277 / 819 | Row interaction | 318.628 | 179.135 | 0.56x |
| 3,277 / 819 | Column interaction | 300.811 | 153.142 | 0.51x |
| 3,277 / 819 | ICL | 86.548 | 76.490 | 0.88x |
| 6,554 / 1,638 | Cell embedding | 11.463 | 12.742 | 1.11x |
| 6,554 / 1,638 | Row encoder | 1268.089 | 676.280 | 0.53x |
| 6,554 / 1,638 | Row interaction | 655.024 | 358.513 | 0.55x |
| 6,554 / 1,638 | Column interaction | 597.513 | 303.007 | 0.51x |
| 6,554 / 1,638 | ICL | 243.533 | 204.811 | 0.84x |
| 13,108 / 3,276 | Cell embedding | 22.355 | 25.294 | 1.13x |
| 13,108 / 3,276 | Row encoder | 2562.026 | 1351.053 | 0.53x |
| 13,108 / 3,276 | Row interaction | 1328.068 | 719.310 | 0.54x |
| 13,108 / 3,276 | Column interaction | 1203.046 | 602.197 | 0.50x |
| 13,108 / 3,276 | ICL | 718.635 | 615.656 | 0.86x |
| 26,215 / 6,553 | Cell embedding | 45.307 | 50.617 | 1.12x |
| 26,215 / 6,553 | Row encoder | 5140.149 | 2701.832 | 0.53x |
| 26,215 / 6,553 | Row interaction | 2655.534 | 1438.864 | 0.54x |
| 26,215 / 6,553 | Column interaction | 2421.992 | 1203.635 | 0.50x |
| 26,215 / 6,553 | ICL | 2134.709 | 1920.979 | 0.90x |

</details>

<details>
<summary>500 input features · GPU time in milliseconds</summary>

| Context / query | Stage | Causilo (ms) | Kumo (ms) | Kumo ÷ Causilo |
|---|---|---:|---:|---:|
| 103 / 25 | Cell embedding | 0.932 | 1.985 | 2.13x |
| 103 / 25 | Row encoder | 239.101 | 131.750 | 0.55x |
| 103 / 25 | Row interaction | 67.253 | 37.581 | 0.56x |
| 103 / 25 | Column interaction | 170.447 | 92.030 | 0.54x |
| 103 / 25 | ICL | 9.172 | 10.960 | 1.19x |
| 410 / 102 | Cell embedding | 4.820 | 7.027 | 1.46x |
| 410 / 102 | Row encoder | 684.983 | 379.255 | 0.55x |
| 410 / 102 | Row interaction | 289.923 | 166.568 | 0.57x |
| 410 / 102 | Column interaction | 388.429 | 204.770 | 0.53x |
| 410 / 102 | ICL | 14.325 | 15.537 | 1.08x |
| 1,639 / 409 | Cell embedding | 21.767 | 25.941 | 1.19x |
| 1,639 / 409 | Row encoder | 2506.067 | 1350.246 | 0.54x |
| 1,639 / 409 | Row interaction | 1156.278 | 672.613 | 0.58x |
| 1,639 / 409 | Column interaction | 1320.905 | 648.171 | 0.49x |
| 1,639 / 409 | ICL | 39.140 | 38.732 | 0.99x |
| 3,277 / 819 | Cell embedding | 43.837 | 51.265 | 1.17x |
| 3,277 / 819 | Row encoder | 4840.277 | 2614.391 | 0.54x |
| 3,277 / 819 | Row interaction | 2306.271 | 1336.189 | 0.58x |
| 3,277 / 819 | Column interaction | 2475.967 | 1219.819 | 0.49x |
| 3,277 / 819 | ICL | 88.307 | 79.447 | 0.90x |
| 6,554 / 1,638 | Cell embedding | 92.654 | 101.765 | 1.10x |
| 6,554 / 1,638 | Row encoder | 9607.407 | 5203.180 | 0.54x |
| 6,554 / 1,638 | Row interaction | 4613.416 | 2688.615 | 0.58x |
| 6,554 / 1,638 | Column interaction | 4872.703 | 2398.455 | 0.49x |
| 6,554 / 1,638 | ICL | 249.212 | 209.606 | 0.84x |
| 13,108 / 3,276 | Cell embedding | 192.406 | 204.216 | 1.06x |
| 13,108 / 3,276 | Row encoder | 19114.839 | 10453.820 | 0.55x |
| 13,108 / 3,276 | Row interaction | 9243.821 | 5388.042 | 0.58x |
| 13,108 / 3,276 | Column interaction | 9621.221 | 4832.471 | 0.50x |
| 13,108 / 3,276 | ICL | 747.087 | 631.828 | 0.85x |
| 26,215 / 6,553 | Cell embedding | 412.345 | 408.587 | 0.99x |
| 26,215 / 6,553 | Row encoder | 38171.481 | 21509.106 | 0.56x |
| 26,215 / 6,553 | Row interaction | 18464.883 | 10991.688 | 0.60x |
| 26,215 / 6,553 | Column interaction | 19179.439 | 10050.324 | 0.52x |
| 26,215 / 6,553 | ICL | 2107.807 | 2008.091 | 0.95x |

</details>

## Measurement

- PyTorch 2.15.0+cu132 with 2 CPU threads. Each case runs 1 warm-up, 3 timed, and 1 profiled calls. CUDA synchronization brackets each timed call.
- Both models receive the same seeded synthetic tables with numerical features and return predictions to the CPU. Kumo uses its released Large configuration, including two KV heads for prediction rows.
- Run `kumo_inference_speed.py` once per model with the same output directory, then pass that directory and a report destination to `kumo_inference_speed_report.py`. Use `--size CONTEXT QUERY FEATURES` to select individual cases.
- At 500 input features, both models process all 500 columns with one estimator. This is the column limit of Kumo's default recipe per estimator.
