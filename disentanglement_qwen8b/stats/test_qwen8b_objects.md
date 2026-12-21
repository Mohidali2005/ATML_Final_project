# The test (stage 4): qwen8b on objects, edit at layer 16

1700 cluttered and 425 clean pictures from 425 scenes outside validation, each edited only by its own fold's editors (5-fold cross-fit). Ranges: 95%, 10,000 scene resamples.

## Primary test (RULES section 2)

Gap closed by the SAE edit: **33.8 [28.6, 38.8] %** -> **success** (the range must be above 0).

## Required comparison (RULES section 3)

SAE minus the norm-matched random edit: 11.7 [9.5, 13.9] points -> **pass** (range above 0).

## Reading (RULES section 5)

- SAE minus lin_a: 20.9 [18.5, 23.3] points; SAE minus lin_b: 9.8 [7.9, 11.7] points
- ceiling on the same pictures, cut16_all minus A: 40.8 [38.4, 43.2] points

**Gap closed above 0, beats the random edit, beats the linear editors: sparse clutter slots untangle the clutter. RQ3: yes.**

## Reported alongside (RULES section 4)

- Share of the ceiling reached: SAE against `cut16_all` 34.0 [28.8, 39.2] %; untouched-only edit against `cut16_U` -10.4 [-24.7, 1.3] %.
- Clean pictures: the upper end of the accuracy drop's range is 0.7 points for the SAE edit (must stay below 2) -> **pass**.

### Cluttered pictures, pooled

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 57.2 [54.8, 59.6] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 71.1 [68.6, 73.5] | 13.9 [11.5, 16.2] | 2.7e-36 | 2.66 [2.33, 3.00] | 33.8 [28.6, 38.8] |
| sae_random | 59.4 [57.2, 61.6] | 2.2 [0.7, 3.6] | 0.0025 | 1.16 [0.98, 1.35] | 5.3 [1.8, 8.7] |
| sae_random_slots | 71.2 [68.7, 73.5] | 13.9 [11.6, 16.3] | 1.7e-36 | 2.66 [2.33, 3.00] | 33.9 [28.7, 39.0] |
| lin_a | 50.2 [47.8, 52.6] | -7.0 [-8.4, -5.7] | 1.3e-31 | -1.19 [-1.33, -1.05] | -17.0 [-20.8, -13.7] |
| lin_b | 61.4 [59.1, 63.6] | 4.1 [2.0, 6.2] | 2.1e-05 | 0.89 [0.63, 1.15] | 10.0 [5.1, 14.6] |
| plain_sae | 53.1 [50.9, 55.2] | -4.2 [-6.2, -2.2] | 7.4e-06 | -0.14 [-0.41, 0.13] | -10.2 [-15.6, -5.2] |
| mlp | 87.0 [85.1, 88.9] | 29.8 [27.2, 32.4] | 4.1e-110 | 4.42 [4.00, 4.84] | 72.4 [67.5, 77.3] |
| sae_untouched | 55.7 [53.4, 58.1] | -1.5 [-3.3, 0.2] | 0.08 | -0.40 [-0.65, -0.17] | -3.7 [-8.3, 0.5] |

### Cluttered pictures, random_objects (McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 92.5 [89.9, 94.8] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 92.9 [90.4, 95.3] | 0.5 [-1.9, 2.8] | 0.85 | 0.19 [-0.00, 0.39] | 8.0 [-44.4, 41.9] |
| sae_random | 92.5 [89.9, 94.8] | 0.0 [-1.2, 1.2] | 1 | 0.05 [-0.06, 0.16] | 0.0 [-26.3, 20.8] |
| sae_random_slots | 92.9 [90.4, 95.3] | 0.5 [-1.9, 2.8] | 0.85 | 0.19 [-0.00, 0.39] | 8.0 [-44.4, 41.9] |
| lin_a | 86.6 [83.3, 89.9] | -5.9 [-8.2, -3.5] | 4.2e-07 | -0.49 [-0.70, -0.31] | -100.0 [-186.7, -53.8] |
| lin_b | 93.4 [90.8, 95.8] | 0.9 [-1.2, 3.1] | 0.5 | 0.11 [-0.04, 0.26] | 16.0 [-23.5, 44.8] |
| plain_sae | 93.6 [91.3, 96.0] | 1.2 [-1.2, 3.5] | 0.44 | 0.11 [-0.12, 0.34] | 20.0 [-26.3, 51.4] |
| mlp | 96.2 [94.4, 97.9] | 3.8 [0.9, 6.6] | 0.014 | 0.25 [-0.01, 0.51] | 64.0 [21.7, 96.8] |
| sae_untouched | 93.2 [90.6, 95.5] | 0.7 [-1.4, 2.8] | 0.66 | 0.14 [-0.05, 0.35] | 12.0 [-30.0, 41.9] |

### Cluttered pictures, lookalikes (McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 34.6 [30.1, 39.1] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 49.2 [44.2, 53.9] | 14.6 [9.9, 19.3] | 6.4e-09 | 3.20 [2.47, 3.94] | 22.9 [15.8, 29.5] |
| sae_random | 29.9 [25.6, 34.4] | -4.7 [-7.5, -2.1] | 0.0012 | 0.18 [-0.14, 0.50] | -7.4 [-12.2, -3.2] |
| sae_random_slots | 49.4 [44.5, 54.1] | 14.8 [10.1, 19.5] | 4.2e-09 | 3.20 [2.47, 3.94] | 23.2 [16.2, 30.0] |
| lin_a | 27.5 [23.3, 31.8] | -7.1 [-9.6, -4.5] | 6.9e-08 | -1.33 [-1.62, -1.05] | -11.1 [-15.8, -6.9] |
| lin_b | 36.2 [31.8, 40.7] | 1.6 [-2.4, 5.6] | 0.48 | 0.63 [0.04, 1.21] | 2.6 [-3.7, 8.6] |
| plain_sae | 24.5 [20.2, 28.7] | -10.1 [-14.1, -6.4] | 4.1e-07 | -0.87 [-1.36, -0.39] | -15.9 [-23.1, -9.5] |
| mlp | 83.3 [79.5, 86.8] | 48.7 [43.3, 53.9] | 2.2e-50 | 7.79 [6.88, 8.71] | 76.4 [70.5, 82.0] |
| sae_untouched | 26.8 [22.6, 31.1] | -7.8 [-11.5, -4.0] | 8.8e-05 | -1.84 [-2.44, -1.24] | -12.2 [-18.9, -6.2] |

### Cluttered pictures, text_traps (McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 79.3 [75.5, 83.1] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 91.3 [88.5, 93.9] | 12.0 [8.5, 15.8] | 4.6e-10 | 1.38 [0.91, 1.86] | 63.0 [48.6, 76.4] |
| sae_random | 86.8 [83.5, 89.9] | 7.5 [4.7, 10.4] | 4.4e-07 | 1.11 [0.81, 1.42] | 39.5 [26.7, 52.3] |
| sae_random_slots | 91.3 [88.5, 93.9] | 12.0 [8.5, 15.8] | 4.6e-10 | 1.38 [0.91, 1.86] | 63.0 [48.6, 76.4] |
| lin_a | 71.3 [67.1, 75.5] | -8.0 [-10.6, -5.4] | 1.2e-10 | -0.98 [-1.24, -0.73] | -42.0 [-62.0, -27.4] |
| lin_b | 85.4 [82.1, 88.7] | 6.1 [2.1, 9.9] | 0.0034 | 0.80 [0.38, 1.22] | 32.1 [12.8, 48.7] |
| plain_sae | 75.3 [71.1, 79.3] | -4.0 [-7.8, -0.2] | 0.05 | -0.35 [-0.80, 0.11] | -21.0 [-46.0, -1.2] |
| mlp | 95.3 [93.2, 97.2] | 16.0 [12.0, 20.0] | 3.3e-14 | 1.68 [1.20, 2.17] | 84.0 [71.6, 95.5] |
| sae_untouched | 77.6 [73.6, 81.4] | -1.6 [-4.7, 1.4] | 0.36 | -0.07 [-0.36, 0.22] | -8.6 [-27.1, 6.7] |

### Cluttered pictures, everything (McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 22.6 [18.6, 26.6] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 51.1 [46.4, 55.8] | 28.5 [23.3, 33.6] | 1.3e-23 | 5.87 [5.19, 6.56] | 37.6 [31.4, 43.6] |
| sae_random | 28.5 [24.2, 32.9] | 5.9 [2.4, 9.2] | 0.0013 | 3.33 [2.85, 3.81] | 7.8 [3.2, 12.1] |
| sae_random_slots | 51.1 [46.4, 55.8] | 28.5 [23.3, 33.6] | 1.3e-23 | 5.87 [5.19, 6.56] | 37.6 [31.4, 43.6] |
| lin_a | 15.5 [12.2, 19.1] | -7.1 [-9.6, -4.7] | 1.5e-08 | -1.94 [-2.22, -1.68] | -9.3 [-13.2, -5.9] |
| lin_b | 30.4 [25.9, 34.8] | 7.8 [3.1, 12.5] | 0.0012 | 2.02 [1.43, 2.63] | 10.2 [4.1, 16.0] |
| plain_sae | 18.8 [15.3, 22.6] | -3.8 [-8.0, 0.5] | 0.093 | 0.54 [-0.03, 1.10] | -5.0 [-10.9, 0.6] |
| mlp | 73.2 [68.9, 77.4] | 50.6 [45.2, 56.0] | 1.3e-50 | 7.97 [7.14, 8.78] | 66.8 [61.1, 72.3] |
| sae_untouched | 25.2 [21.2, 29.2] | 2.6 [-1.4, 6.4] | 0.24 | 0.16 [-0.36, 0.68] | 3.4 [-1.9, 8.4] |

### The official 75-scene test split alone

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 59.0 [53.7, 64.3] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 71.0 [65.7, 76.3] | 12.0 [6.7, 17.3] | 3.2e-06 | 2.56 [1.68, 3.52] | 29.3 [17.1, 40.5] |
| sae_random | 60.0 [55.0, 65.0] | 1.0 [-2.7, 5.0] | 0.68 | 1.24 [0.81, 1.71] | 2.4 [-6.7, 11.4] |
| sae_random_slots | 71.3 [66.0, 76.7] | 12.3 [7.0, 18.0] | 2e-06 | 2.56 [1.68, 3.52] | 30.1 [17.6, 41.7] |
| lin_a | 54.7 [49.3, 60.0] | -4.3 [-7.7, -1.3] | 0.0044 | -1.09 [-1.42, -0.78] | -10.6 [-19.7, -3.1] |
| lin_b | 61.0 [56.0, 65.7] | 2.0 [-2.3, 6.7] | 0.44 | 0.67 [-0.02, 1.38] | 4.9 [-6.3, 15.1] |
| plain_sae | 51.3 [46.7, 56.0] | -7.7 [-12.0, -3.3] | 0.00061 | -0.59 [-1.22, 0.03] | -18.7 [-32.3, -7.6] |
| mlp | 87.0 [82.7, 91.0] | 28.0 [22.0, 34.0] | 2.5e-20 | 4.58 [3.58, 5.63] | 68.3 [57.8, 77.9] |
| sae_untouched | 55.7 [50.3, 61.0] | -3.3 [-7.3, 0.7] | 0.14 | -0.88 [-1.41, -0.34] | -8.1 [-19.6, 1.5] |

### Clean pictures (an edit must not make them worse)

| run | accuracy % | minus plain clean (points) | McNemar p | log p minus plain clean (nats) |
|---|---|---|---|---|
| nothing | 98.4 [96.9, 99.5] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| sae | 98.4 [96.9, 99.5] | 0.0 [-0.7, 0.7] | 1 | -0.00 [-0.03, 0.03] |
| sae_random | 98.6 [97.4, 99.5] | 0.2 [0.0, 0.7] | 1 | -0.01 [-0.03, 0.01] |
| sae_random_slots | 98.4 [96.9, 99.5] | 0.0 [-0.7, 0.7] | 1 | -0.00 [-0.03, 0.03] |
| lin_a | 96.9 [95.3, 98.6] | -1.4 [-2.8, -0.2] | 0.07 | -0.13 [-0.25, -0.03] |
| lin_b | 98.8 [97.6, 99.8] | 0.5 [-0.7, 1.6] | 0.69 | 0.03 [-0.03, 0.09] |
| plain_sae | 98.8 [97.6, 99.8] | 0.5 [-0.7, 1.9] | 0.73 | -0.00 [-0.08, 0.07] |
| mlp | 99.1 [98.1, 99.8] | 0.7 [-0.5, 1.9] | 0.45 | -0.00 [-0.11, 0.10] |

### Over- and under-counting (cluttered pictures)

| row | over-count % | under-count % |
|---|---|---|
| cluttered | 42.4 | 0.4 |
| clean | 1.6 | 0.0 |
| nothing | 42.4 | 0.4 |
| sae | 27.2 | 1.2 |
| sae_random | 40.2 | 0.4 |
| sae_random_slots | 27.2 | 1.2 |
| lin_a | 49.5 | 0.2 |
| lin_b | 37.9 | 0.6 |
| plain_sae | 45.9 | 0.8 |
| mlp | 9.0 | 3.6 |
| sae_untouched | 42.7 | 1.0 |

## Mechanism checks (RULES section 8; offline, from the saved activations)

| square type | 1 − cos(h, h_c) before | 1 − cos(h′, h_c) after |
|---|---|---|
| object | 0.0669 | 0.0420 |
| background | 0.2264 | 0.1870 |
| clutter | 0.4535 | 0.3051 |

- Probe 2 (which clutter version, from the change on untouched squares; chance 25%): 99.6% on h − h_c, 99.9% on h′ − h_c (1700 pictures).
- Clutter-block activity on the clean pictures' tokens: mean L1 1.84, share of tokens with any clutter slot active 34.7%.
