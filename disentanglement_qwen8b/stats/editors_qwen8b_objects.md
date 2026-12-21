# Cheap editors at layer 16 (stage 2): qwen8b on objects

300 cluttered and 75 clean validation pictures from 75 scenes. Each editor sees only the cluttered notes and removes its predicted leak from all 256 image tokens at the edit layer. A is the plain cluttered picture, clean the plain clean one. Ranges: 95%, scene resamples.

## Gate G2 (RULES section 6, fixed before any data)

MLP denoiser against A: accuracy 27.0 [21.7, 32.3] points (point estimate must be above 0), log p 3.79 [3.00, 4.66] nats (range must be above 0) -> **pass**

## Settings chosen on validation (rule 9.4)

448,000 training pairs from 350 scenes; type weights object 6.95, background 0.454, clutter 1.53; a quiet edit stays below 2.271 on clean tokens; MLP stopped at epoch 32.

| editor | setting | validation leak loss | mean edit on clean tokens | quiet | chosen |
|---|---|---|---|---|---|
| lin_a | k=1 | 0.6573 | 10.33 | False | yes |
| lin_a | k=4 | 0.7097 | 21.72 | False |  |
| lin_a | k=16 | 0.8861 | 31.71 | False |  |
| lin_a | k=64 | 1.0459 | 39.32 | False |  |
| lin_b | rank=16 strength=0.001 | 0.4337 | 8.073 | False |  |
| lin_b | rank=64 strength=0.001 | 0.3779 | 10.62 | False |  |
| lin_b | rank=256 strength=0.001 | 0.3413 | 13.13 | False |  |
| lin_b | rank=16 strength=0.01 | 0.4333 | 7.798 | False |  |
| lin_b | rank=64 strength=0.01 | 0.3770 | 10.33 | False |  |
| lin_b | rank=256 strength=0.01 | 0.3401 | 12.82 | False |  |
| lin_b | rank=16 strength=0.1 | 0.4360 | 7.654 | False | yes |
| lin_b | rank=64 strength=0.1 | 0.3812 | 10.27 | False |  |
| lin_b | rank=256 strength=0.1 | 0.3455 | 12.58 | False |  |
| mlp | epochs=32 | 0.2954 | 8.252 | False | yes |

## Leak at the edit layer by square type (training scenes)

| version | type | tokens | mean squared leak | mean 1 − cos | share of the squared leak % |
|---|---|---|---|---|---|
| clean | object | 14,572 | 0 | -0.0000 | 0.0 |
| clean | background | 75,028 | 0 | -0.0000 | 0.0 |
| random_objects | object | 14,502 | 432.3 | 0.0380 | 0.7 |
| random_objects | background | 67,968 | 2390 | 0.2086 | 18.2 |
| random_objects | clutter | 7,130 | 5277 | 0.4487 | 4.2 |
| lookalikes | object | 14,497 | 519.6 | 0.0458 | 0.8 |
| lookalikes | background | 67,377 | 2410 | 0.2116 | 18.2 |
| lookalikes | clutter | 7,726 | 5015 | 0.4335 | 4.3 |
| text_traps | object | 14,511 | 534.9 | 0.0484 | 0.9 |
| text_traps | background | 70,869 | 1959 | 0.1831 | 15.6 |
| text_traps | clutter | 4,220 | 5027 | 0.4821 | 2.4 |
| everything | object | 14,366 | 1475 | 0.1312 | 2.4 |
| everything | background | 56,233 | 3381 | 0.3059 | 21.3 |
| everything | clutter | 19,001 | 5083 | 0.4562 | 10.8 |

## Cluttered pictures, pooled

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 60.7 [55.3, 66.0] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 97.7 [95.0, 99.7] | 37.0 [31.3, 42.7] | 3.2e-31 | 4.87 [3.95, 5.85] | 100.9 [94.9, 109.2] |
| lin_a | 52.7 [46.3, 59.0] | -8.0 [-11.3, -5.0] | 8e-07 | -1.12 [-1.47, -0.80] | -21.8 [-33.3, -12.7] |
| lin_b | 65.0 [59.3, 70.7] | 4.3 [0.3, 8.3] | 0.047 | 0.92 [0.32, 1.54] | 11.8 [0.9, 22.7] |
| mlp | 87.7 [83.7, 91.7] | 27.0 [21.7, 32.3] | 8.3e-21 | 3.79 [3.00, 4.66] | 73.6 [61.6, 87.6] |
| mlp_random | 62.7 [57.7, 67.7] | 2.0 [-1.7, 5.7] | 0.36 | 1.18 [0.76, 1.61] | 5.5 [-5.2, 14.9] |

## Cluttered pictures, random_objects

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 94.7 [89.3, 98.7] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 97.3 [93.3, 100.0] | 2.7 [-2.7, 8.0] | 0.62 | 0.07 [-0.20, 0.31] | 100.0 [-100.0, nan] |
| lin_a | 88.0 [80.0, 94.7] | -6.7 [-13.3, -1.3] | 0.062 | -0.49 [-0.95, -0.12] | -250.0 [nan, 600.0] |
| lin_b | 98.7 [96.0, 100.0] | 4.0 [-1.3, 10.7] | 0.38 | 0.09 [-0.15, 0.33] | 150.0 [-300.0, nan] |
| mlp | 97.3 [93.3, 100.0] | 2.7 [-4.0, 9.3] | 0.69 | 0.10 [-0.11, 0.32] | 100.0 [nan, nan] |
| mlp_random | 96.0 [90.7, 100.0] | 1.3 [-2.7, 6.7] | 1 | -0.05 [-0.32, 0.20] | 50.0 [nan, nan] |

## Cluttered pictures, lookalikes

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 40.0 [29.3, 50.7] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 96.0 [90.7, 100.0] | 56.0 [44.0, 68.0] | 5.1e-12 | 7.78 [5.83, 9.86] | 97.7 [92.3, 100.0] |
| lin_a | 30.7 [20.0, 41.3] | -9.3 [-16.0, -2.7] | 0.016 | -1.59 [-2.20, -0.99] | -16.3 [-33.3, -5.0] |
| lin_b | 41.3 [30.7, 52.0] | 1.3 [-9.3, 12.0] | 1 | 1.08 [-0.33, 2.51] | 2.3 [-17.5, 18.8] |
| mlp | 86.7 [78.7, 93.3] | 46.7 [34.7, 58.7] | 5.5e-10 | 6.38 [4.55, 8.30] | 81.4 [66.7, 95.6] |
| mlp_random | 33.3 [22.7, 44.0] | -6.7 [-14.7, 1.3] | 0.18 | 0.71 [-0.02, 1.45] | -11.6 [-28.9, 1.9] |

## Cluttered pictures, text_traps

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 82.7 [73.3, 90.7] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 100.0 [100.0, 100.0] | 17.3 [9.3, 26.7] | 0.00024 | 1.43 [0.63, 2.37] | 118.2 [100.0, 180.0] |
| lin_a | 69.3 [58.7, 80.0] | -13.3 [-22.7, -5.3] | 0.0063 | -1.31 [-2.00, -0.71] | -90.9 [-283.3, -26.7] |
| lin_b | 85.3 [77.3, 93.3] | 2.7 [-4.0, 10.7] | 0.73 | -0.01 [-0.78, 0.77] | 18.2 [-44.4, 66.7] |
| mlp | 98.7 [96.0, 100.0] | 16.0 [8.0, 25.3] | 0.00049 | 1.40 [0.62, 2.31] | 109.1 [81.8, 175.0] |
| mlp_random | 89.3 [82.6, 96.0] | 6.7 [0.0, 13.3] | 0.12 | 0.79 [0.35, 1.29] | 45.5 [0.0, 87.5] |

## Cluttered pictures, everything

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 25.3 [16.0, 34.7] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 97.3 [93.3, 100.0] | 72.0 [61.3, 81.3] | 1.1e-16 | 10.21 [8.09, 12.39] | 100.0 [94.7, 105.6] |
| lin_a | 22.7 [13.3, 32.0] | -2.7 [-6.7, 0.0] | 0.5 | -1.10 [-1.70, -0.54] | -3.7 [-10.0, 0.0] |
| lin_b | 34.7 [24.0, 45.3] | 9.3 [2.7, 17.3] | 0.039 | 2.54 [1.04, 4.06] | 13.0 [3.6, 23.5] |
| mlp | 68.0 [57.3, 78.7] | 42.7 [30.7, 54.7] | 4.1e-09 | 7.29 [5.38, 9.35] | 59.3 [45.3, 73.1] |
| mlp_random | 32.0 [21.3, 42.7] | 6.7 [-1.3, 16.0] | 0.23 | 3.27 [2.09, 4.50] | 9.3 [-2.0, 20.8] |

## Clean pictures (an edit must not make them worse)

| run | accuracy % | minus plain clean (points) | McNemar p | log p minus plain clean (nats) |
|---|---|---|---|---|
| nothing | 97.3 [93.3, 100.0] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| lin_a | 94.7 [89.3, 98.7] | -2.7 [-6.7, 0.0] | 0.5 | -0.24 [-0.53, -0.01] |
| lin_b | 100.0 [100.0, 100.0] | 2.7 [0.0, 6.7] | 0.5 | 0.05 [-0.00, 0.12] |
| mlp | 100.0 [100.0, 100.0] | 2.7 [0.0, 6.7] | 0.5 | 0.05 [0.00, 0.13] |
