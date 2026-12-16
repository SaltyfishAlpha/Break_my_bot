# RGB-ice evaluation

run `logs/rgb_ice/2026-12-12_20-17-16_w9_rgb_r3` (augmentation A), TinySeg threshold 0.600 (val; val memory F1 at 0.75-1.2 m 0.684), colour box {'hc': 0.7083333333333333, 'hw': 0.08, 's_min': 0.05, 'v_min': 0.4}

baseline (round 1): `logs/rgb_ice/2026-12-12_00-12-09_w9_rgb` at threshold 0.450

also reported: `round2=logs/rgb_ice/2026-12-12_19-13-31_w9_rgb_r2_A@0.5` (name=run@threshold)

## r3_test (34896 frames)

| decision rule (this run vs round 1) | this run | round 1 | diff | 95 % CI | pass |
|---|---:|---:|---:|---|---|
| 1. false-slowdown rate (CI upper < 0) | 0.070 | 0.145 | -0.075 | -0.091 .. -0.057 | yes |
| 2. privileged slowdowns kept (CI lower > -0.05) | 0.918 | 0.934 | -0.016 | -0.039 .. +0.006 | yes |
| 3. memory F1 at 0.75-1.2 m, this run - colour (CI lower > 0) | | | +0.472 | +0.437 .. +0.508 | yes |
| 4. per style: false not above round 1, kept within 0.05 (point estimates) | | | | | yes |

All rules: **pass**

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.391 | 0.455 | 0.735 |
| round1 | 0.288 | 0.325 | 0.717 |
| round2 | 0.404 | 0.511 | 0.658 |
| colour | 0.051 | 0.086 | 0.110 |

| BEV band (m ahead) | ice share | observed now | tinyseg F1 now | tinyseg F1 memory | tinyseg AUROC memory | round1 F1 now | round1 F1 memory | round1 AUROC memory | round2 F1 now | round2 F1 memory | round2 AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.058 | 0.01 | 0.623 | 0.539 | 0.778 | 0.461 | 0.394 | 0.761 | 0.610 | 0.525 | 0.773 | 0.087 |
| 0.75-1.2 | 0.069 | 0.48 | 0.645 | 0.571 | 0.818 | 0.449 | 0.416 | 0.794 | 0.637 | 0.558 | 0.812 | 0.099 |
| 1.2-2.0 | 0.069 | 0.80 | 0.632 | 0.588 | 0.867 | 0.461 | 0.440 | 0.840 | 0.606 | 0.565 | 0.860 | 0.104 |
| 2.0-3.3 | 0.061 | 0.74 | 0.541 | 0.488 | 0.788 | 0.419 | 0.392 | 0.771 | 0.508 | 0.460 | 0.779 | 0.086 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.472 (95 % CI +0.437 .. +0.508, 486 episodes). Second-observation memory (ablation): 0.590

| slowdown (deployed rule) | rate | false-slowdown rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|---:|
| privileged | 0.183 | 0 | 1 | 1 |
| tinyseg | 0.238 | 0.070 | 0.915 | 0.918 |
| colour | 0.193 | 0.085 | 0.841 | 0.592 |
| none | 0.102 | 0.003 | 0.913 | 0.541 |
| tinyseg_2obs | 0.214 | 0.048 | 0.935 | 0.908 |
| round1 | 0.315 | 0.145 | 0.843 | 0.934 |
| round2 | 0.229 | 0.065 | 0.917 | 0.900 |

Agreement, TinySeg - colour: +0.075 (95 % CI +0.048 .. +0.102)

| style (walking frames) | frames | privileged rate | tinyseg false / kept | colour false / kept | round1 false / kept | round2 false / kept | rule 4 |
|---|---:|---:|---|---|---|---|---|
| r1 | 16862 | 0.188 | 0.073 / 0.920 | 0.100 / 0.604 | 0.154 / 0.950 | 0.072 / 0.904 | yes |
| r2 | 17034 | 0.177 | 0.067 / 0.916 | 0.070 / 0.579 | 0.135 / 0.917 | 0.057 / 0.896 | yes |

| light (walking frames) | frames | privileged rate | tinyseg false / kept | colour false / kept | round1 false / kept | round2 false / kept |
|---|---:|---:|---|---|---|---|
| dim | 8656 | 0.161 | 0.061 / 0.883 | 0.026 / 0.532 | 0.103 / 0.872 | 0.055 / 0.853 |
| normal | 25240 | 0.190 | 0.073 / 0.928 | 0.105 / 0.609 | 0.159 / 0.951 | 0.068 / 0.914 |

| pixels by family / frame kind | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| bricks / posed | 500 | 0.443 / 0.552 / 0.691 | 0.322 / 0.383 / 0.669 | 0.336 / 0.489 / 0.517 | 0.003 / 0.224 / 0.003 |
| bricks / walk | 16810 | 0.362 / 0.426 / 0.709 | 0.245 / 0.272 / 0.715 | 0.363 / 0.457 / 0.637 | 0.052 / 0.080 / 0.126 |
| marble / posed | 500 | 0.412 / 0.571 / 0.596 | 0.411 / 0.532 / 0.645 | 0.371 / 0.521 / 0.562 | 0.075 / 0.341 / 0.088 |
| marble / walk | 17086 | 0.419 / 0.482 / 0.764 | 0.343 / 0.395 / 0.721 | 0.452 / 0.570 / 0.685 | 0.050 / 0.093 / 0.097 |

| pixels by style | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| r1 | 17362 | 0.413 / 0.496 / 0.712 | 0.296 / 0.330 / 0.742 | 0.404 / 0.528 / 0.633 | 0.047 / 0.078 / 0.105 |
| r2 | 17534 | 0.371 / 0.421 / 0.758 | 0.279 / 0.320 / 0.690 | 0.403 / 0.495 / 0.685 | 0.055 / 0.096 / 0.114 |

| pixels by ice_contrast (frame) | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| no ice | 4676 | 0.002 / 0.002 / 0.354 | 0.001 / 0.001 / 0.235 | 0.003 / 0.003 / 0.328 | 0.000 / 0.000 / 0.016 |
| <5 | 6108 | 0.142 / 0.173 / 0.437 | 0.096 / 0.109 / 0.435 | 0.130 / 0.179 / 0.320 | 0.028 / 0.035 / 0.123 |
| 5-12 | 7400 | 0.308 / 0.391 / 0.593 | 0.232 / 0.270 / 0.617 | 0.299 / 0.432 / 0.493 | 0.028 / 0.047 / 0.065 |
| 12-25 | 8065 | 0.435 / 0.521 / 0.725 | 0.309 / 0.367 / 0.662 | 0.443 / 0.583 / 0.649 | 0.032 / 0.070 / 0.057 |
| >=25 | 8647 | 0.601 / 0.656 / 0.878 | 0.485 / 0.522 / 0.871 | 0.609 / 0.701 / 0.823 | 0.110 / 0.234 / 0.173 |

| pixels by light | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| dim | 9156 | 0.376 / 0.431 / 0.745 | 0.288 / 0.345 / 0.637 | 0.413 / 0.515 / 0.675 | 0.040 / 0.109 / 0.060 |
| normal | 25740 | 0.396 / 0.464 / 0.731 | 0.288 / 0.320 / 0.742 | 0.401 / 0.509 / 0.653 | 0.053 / 0.083 / 0.126 |

