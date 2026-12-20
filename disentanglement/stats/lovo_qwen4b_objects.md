# Leave one version out: qwen4b on objects

1700 cluttered and 425 clean pictures from 425 scenes, every scene outside validation edited once by editors trained on the other 4 folds without text_traps and everything. A is the plain cluttered picture and D the plain clean one. Ranges: 95%, 10,000 bootstrap resamples over scenes.

## Primary test (RULES section 13, fixed before any leave out data)

Gap closed on the 425 text_traps pictures by the SAE trained without them: **3.4 [-1.2, 8.2]%**; accuracy 57.4 [52.7, 62.1]% against A 56.0 [51.5, 60.7]%. Success needs the range above 0: **not shown**.

Against its norm matched random edit: 1.2 [-0.9, 3.3] points (log p 0.40 [0.28, 0.53] nats), range above 0: **no**.

**Reading: The clutter slots do not carry over; they are specific to the clutter they were trained on.**

## Transfer: the leave out gain as a share of the test's gain on the same pictures

The test's editors were trained on every version (Kaggle version 26). Each run is read against its own plain cluttered row.

| pictures | leave out sae gain (points) | test sae gain (points) | sae keeps % | leave out mlp gain (points) | test mlp gain (points) | mlp keeps % |
|---|---|---|---|---|---|---|
| text_traps | 1.4 [-0.5, 3.3] | 33.6 [28.9, 38.4] | 4.2 [-1.5, 9.9] | 8.2 [4.5, 11.8] | 39.1 [34.4, 43.8] | 21.1 [12.2, 29.2] |
| everything | 4.5 [0.7, 8.2] | 28.2 [23.3, 33.2] | 15.8 [2.8, 27.2] | 26.1 [21.6, 30.8] | 52.9 [48.0, 57.9] | 49.3 [41.7, 57.0] |
| held out pooled | 2.9 [0.8, 4.9] | 30.9 [27.6, 34.4] | 9.5 [2.9, 15.7] | 17.2 [14.1, 20.2] | 46.0 [42.5, 49.5] | 37.3 [31.1, 43.5] |
| lookalikes | 4.9 [0.0, 9.9] | 10.1 [4.9, 15.3] | 48.8 [0.0, 76.4] | 46.1 [40.2, 52.0] | 46.8 [40.9, 52.7] | 98.5 [93.5, 103.6] |
| random_objects | 0.2 [-2.8, 3.3] | 1.4 [-1.4, 4.2] | 16.7 [nan, nan] | 8.0 [4.9, 11.3] | 8.2 [5.2, 11.3] | 97.1 [85.7, 107.4] |

## The sparse edit against the dense one on text_traps

Leave out SAE minus leave out MLP: -6.8 [-10.4, -3.3] points (log p -0.73 [-1.12, -0.36] nats). The sparse edit carries over worse than the dense one.

## Cluttered pictures, all four pooled (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 47.5 [45.1, 49.9] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 50.2 [47.8, 52.6] | 2.8 [0.8, 4.6] | 0.0036 | 1.31 [1.01, 1.61] | 5.6 [1.7, 9.3] |
| sae_random | 44.4 [42.1, 46.8] | -3.1 [-4.2, -2.0] | 2.1e-08 | 0.06 [-0.07, 0.18] | -6.2 [-8.6, -3.9] |
| mlp | 69.6 [67.1, 72.0] | 22.1 [19.5, 24.7] | 7.5e-72 | 4.00 [3.61, 4.38] | 44.7 [40.0, 49.5] |

## Cluttered pictures, text_traps (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 56.0 [51.5, 60.7] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 57.4 [52.7, 62.1] | 1.4 [-0.5, 3.3] | 0.24 | 0.44 [0.31, 0.57] | 3.4 [-1.2, 8.2] |
| sae_random | 56.2 [51.5, 61.2] | 0.2 [-0.9, 1.4] | 1 | 0.03 [-0.03, 0.09] | 0.6 [-2.4, 3.7] |
| mlp | 64.2 [59.5, 68.7] | 8.2 [4.5, 11.8] | 1.6e-05 | 1.17 [0.78, 1.57] | 20.1 [11.6, 28.0] |

## Cluttered pictures, everything (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 13.2 [10.1, 16.5] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 17.6 [14.1, 21.4] | 4.5 [0.7, 8.2] | 0.027 | 2.05 [1.46, 2.63] | 5.3 [0.9, 9.7] |
| sae_random | 11.1 [8.2, 14.1] | -2.1 [-4.2, 0.0] | 0.078 | 0.40 [0.12, 0.68] | -2.5 [-5.2, 0.0] |
| mlp | 39.3 [34.8, 44.0] | 26.1 [21.6, 30.8] | 6.5e-26 | 6.12 [5.39, 6.84] | 31.2 [26.0, 36.4] |

## Cluttered pictures, held out pooled (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 34.6 [31.4, 37.9] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 37.5 [34.1, 40.9] | 2.9 [0.8, 4.9] | 0.0088 | 1.24 [0.94, 1.54] | 4.7 [1.4, 8.0] |
| sae_random | 33.6 [30.6, 36.8] | -0.9 [-2.1, 0.2] | 0.18 | 0.21 [0.08, 0.36] | -1.5 [-3.5, 0.4] |
| mlp | 51.8 [47.8, 55.6] | 17.2 [14.1, 20.2] | 2.7e-28 | 3.65 [3.21, 4.08] | 27.5 [22.7, 32.3] |

## Cluttered pictures, lookalikes (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 31.3 [26.8, 35.8] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 36.2 [31.5, 40.7] | 4.9 [0.0, 9.9] | 0.069 | 2.66 [1.89, 3.44] | 7.5 [0.0, 14.6] |
| sae_random | 23.5 [19.5, 27.5] | -7.8 [-10.8, -4.9] | 1e-07 | -0.18 [-0.53, 0.17] | -11.8 [-16.9, -7.3] |
| mlp | 77.4 [73.4, 81.2] | 46.1 [40.2, 52.0] | 1.5e-39 | 8.07 [7.15, 9.01] | 70.3 [63.4, 76.7] |

## Cluttered pictures, random_objects (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 89.4 [86.4, 92.2] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| sae | 89.6 [86.6, 92.5] | 0.2 [-2.8, 3.3] | 1 | 0.09 [-0.14, 0.32] | 3.1 [-52.0, 38.7] |
| sae_random | 86.8 [83.5, 90.1] | -2.6 [-4.7, -0.7] | 0.019 | -0.03 [-0.16, 0.10] | -34.4 [-83.3, -7.5] |
| mlp | 97.4 [95.8, 98.8] | 8.0 [4.9, 11.3] | 1.2e-06 | 0.62 [0.36, 0.89] | 106.2 [79.4, 142.9] |

## Clean pictures (against section 4's 2 point rule, which does not change the reading here)

| run | accuracy % | minus plain clean (points) | McNemar p | log p minus plain clean (nats) |
|---|---|---|---|---|
| nothing | 96.9 [95.3, 98.4] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| sae | 96.9 [95.3, 98.4] | 0.0 [-0.9, 0.9] | 1 | 0.01 [-0.02, 0.05] |
| mlp | 98.4 [96.9, 99.5] | 1.4 [-0.2, 3.1] | 0.15 | 0.04 [-0.09, 0.16] |

- sae: drop -0.0 [-0.9, 0.9] points, upper end below 2 points: yes
- mlp: drop -1.4 [-3.1, 0.2] points, upper end below 2 points: yes

## Per fold (cluttered pictures)

| fold | scenes | A % | D % | sae % | mlp % | sae share of the gap on text_traps % |
|---|---|---|---|---|---|---|
| 0 | 85 | 47.6 | 98.8 | 52.4 | 67.1 | -2.9 |
| 1 | 85 | 46.8 | 96.5 | 48.5 | 71.8 | -2.9 |
| 2 | 85 | 51.5 | 92.9 | 50.9 | 70.6 | 15.6 |
| 3 | 85 | 45.6 | 98.8 | 47.9 | 69.1 | 2.7 |
| 4 | 85 | 45.9 | 97.6 | 51.5 | 69.4 | 5.6 |

## Editors trained per fold (validation numbers, reported only)

| fold | training scenes | training versions | training pairs | SAE epochs | SAE mean edit on clean tokens (quiet below) | quiet | SAE clutter active on clean % | MLP leak loss |
|---|---|---|---|---|---|---|---|---|
| 0 | 340 | clean, random_objects, lookalikes | 261,120 | 41 | 0.8294 (1.364) | yes | 36.2 | 0.2940 |
| 1 | 340 | clean, random_objects, lookalikes | 261,120 | 41 | 0.8281 (1.364) | yes | 35.9 | 0.2974 |
| 2 | 340 | clean, random_objects, lookalikes | 261,120 | 41 | 0.8648 (1.364) | yes | 37.1 | 0.2969 |
| 3 | 340 | clean, random_objects, lookalikes | 261,120 | 41 | 0.78 (1.364) | yes | 34.9 | 0.2979 |
| 4 | 340 | clean, random_objects, lookalikes | 261,120 | 41 | 0.8169 (1.364) | yes | 35.7 | 0.2959 |

