# Layer sweep (stage 1a): qwen8b on objects

300 cluttered validation pictures from 75 scenes, scored without answering. Each row gives clean notes at one decoder layer only: `cutL_all` to all 256 image tokens (ranks the layers), `cutL_U` to the untouched squares (reported). Share = (row − A) / (clean − A) in log p of the correct answer; 95% ranges from 10,000 scene resamples.

## Choice (README note 2, fixed before any data)

Deepest layer whose `cutL_all` range starts at or above 0.90: **L1 = 16**; next sweep layer deeper: **L2 = 20**. Qualifying layers: [2, 4, 6, 8, 10, 12, 16].

| layer | share, all squares % | share, untouched squares % |
|---|---|---|
| 2 | 99.8 [98.9, 100.6] | -8.8 [-28.3, 6.9] |
| 4 | 100.2 [99.8, 100.7] | -0.7 [-20.0, 15.5] |
| 6 | 100.2 [99.8, 100.7] | -1.3 [-20.9, 15.1] |
| 8 | 100.1 [99.6, 100.7] | -0.9 [-20.8, 15.9] |
| 10 | 99.9 [98.8, 100.8] | -4.3 [-24.8, 12.8] |
| 12 | 99.6 [98.1, 100.8] | 0.1 [-19.6, 16.7] |
| 16 | 98.8 [96.0, 100.5] | 38.8 [25.2, 51.6] |
| 20 | 75.1 [66.5, 83.7] | 39.8 [31.6, 49.0] |
| 24 | 18.3 [14.0, 23.4] | 12.2 [9.7, 15.2] |
| 28 | 5.9 [2.9, 9.3] | 3.5 [1.8, 5.5] |
