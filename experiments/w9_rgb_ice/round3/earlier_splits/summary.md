# RGB-ice evaluation

run `logs/rgb_ice/2026-12-12_20-17-16_w9_rgb_r3` (augmentation A), TinySeg threshold 0.600 (val; val memory F1 at 0.75-1.2 m 0.684), colour box {'hc': 0.7083333333333333, 'hw': 0.08, 's_min': 0.05, 'v_min': 0.4}

baseline (round 1): `logs/rgb_ice/2026-12-12_00-12-09_w9_rgb` at threshold 0.450

also reported: `round2=logs/rgb_ice/2026-12-12_19-13-31_w9_rgb_r2_A@0.5` (name=run@threshold)

## r2_test_appearance2 (11198 frames)

| decision rule (this run vs round 1) | this run | round 1 | diff | 95 % CI | pass |
|---|---:|---:|---:|---|---|
| 1. false-slowdown rate (CI upper < 0) | 0.054 | 0.120 | -0.066 | -0.093 .. -0.040 | yes |
| 2. privileged slowdowns kept (CI lower > -0.05) | 0.934 | 0.917 | +0.017 | -0.028 .. +0.061 | yes |
| 3. memory F1 at 0.75-1.2 m, this run - colour (CI lower > 0) | | | +0.525 | +0.461 .. +0.578 | yes |

All rules: **pass**

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.437 | 0.558 | 0.667 |
| round1 | 0.337 | 0.440 | 0.592 |
| round2 | 0.433 | 0.592 | 0.617 |
| colour | 0.037 | 0.106 | 0.053 |

| BEV band (m ahead) | ice share | observed now | tinyseg F1 now | tinyseg F1 memory | tinyseg AUROC memory | round1 F1 now | round1 F1 memory | round1 AUROC memory | round2 F1 now | round2 F1 memory | round2 AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.070 | 0.01 | 0.717 | 0.596 | 0.758 | 0.565 | 0.466 | 0.740 | 0.721 | 0.571 | 0.755 | 0.071 |
| 0.75-1.2 | 0.085 | 0.47 | 0.740 | 0.610 | 0.793 | 0.563 | 0.486 | 0.769 | 0.718 | 0.586 | 0.789 | 0.086 |
| 1.2-2.0 | 0.083 | 0.78 | 0.661 | 0.578 | 0.822 | 0.513 | 0.465 | 0.790 | 0.631 | 0.548 | 0.816 | 0.100 |
| 2.0-3.3 | 0.063 | 0.71 | 0.520 | 0.451 | 0.741 | 0.409 | 0.371 | 0.718 | 0.481 | 0.418 | 0.733 | 0.071 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.525 (95 % CI +0.461 .. +0.578, 148 episodes). Second-observation memory (ablation): 0.614

| slowdown (deployed rule) | rate | false-slowdown rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|---:|
| privileged | 0.229 | 0 | 1 | 1 |
| tinyseg | 0.268 | 0.054 | 0.931 | 0.934 |
| colour | 0.177 | 0.052 | 0.843 | 0.543 |
| none | 0.111 | 0.000 | 0.881 | 0.483 |
| tinyseg_2obs | 0.255 | 0.043 | 0.939 | 0.923 |
| round1 | 0.330 | 0.120 | 0.861 | 0.917 |
| round2 | 0.267 | 0.060 | 0.919 | 0.905 |

Agreement, TinySeg - colour: +0.087 (95 % CI +0.045 .. +0.135)

| light (walking frames) | frames | privileged rate | tinyseg false / kept | colour false / kept | round1 false / kept | round2 false / kept |
|---|---:|---:|---|---|---|---|
| dim | 5761 | 0.249 | 0.049 / 0.957 | 0.030 / 0.561 | 0.088 / 0.928 | 0.057 / 0.936 |
| normal | 4437 | 0.203 | 0.061 / 0.897 | 0.081 / 0.515 | 0.161 / 0.900 | 0.063 / 0.857 |

| pixels by family / frame kind | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| hex / posed | 600 | 0.235 / 0.321 / 0.467 | 0.158 / 0.225 / 0.347 | 0.163 / 0.283 / 0.277 | 0.016 / 0.083 / 0.019 |
| hex / walk | 5229 | 0.451 / 0.580 / 0.669 | 0.357 / 0.451 / 0.632 | 0.446 / 0.614 / 0.619 | 0.050 / 0.143 / 0.072 |
| planks / posed | 400 | 0.477 / 0.557 / 0.768 | 0.279 / 0.390 / 0.495 | 0.399 / 0.496 / 0.671 | 0.006 / 0.062 / 0.007 |
| planks / walk | 4969 | 0.439 / 0.557 / 0.675 | 0.335 / 0.447 / 0.572 | 0.444 / 0.595 / 0.636 | 0.026 / 0.072 / 0.038 |

| pixels by ice_contrast (frame) | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| no ice | 1379 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| <5 | 1880 | 0.435 / 0.539 / 0.693 | 0.324 / 0.402 / 0.623 | 0.404 / 0.543 / 0.613 | 0.011 / 0.036 / 0.015 |
| 5-12 | 2418 | 0.398 / 0.596 / 0.545 | 0.240 / 0.393 / 0.382 | 0.396 / 0.631 / 0.516 | 0.007 / 0.032 / 0.009 |
| 12-25 | 2626 | 0.477 / 0.571 / 0.742 | 0.349 / 0.431 / 0.647 | 0.472 / 0.616 / 0.669 | 0.023 / 0.056 / 0.037 |
| >=25 | 2895 | 0.539 / 0.689 / 0.712 | 0.471 / 0.584 / 0.709 | 0.537 / 0.733 / 0.667 | 0.078 / 0.231 / 0.106 |

| pixels by light | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| dim | 6561 | 0.423 / 0.592 / 0.598 | 0.329 / 0.459 / 0.536 | 0.416 / 0.618 / 0.561 | 0.033 / 0.163 / 0.039 |
| normal | 4637 | 0.456 / 0.518 / 0.790 | 0.350 / 0.415 / 0.691 | 0.458 / 0.559 / 0.716 | 0.041 / 0.081 / 0.078 |

## r2_test_dim (5037 frames)

| decision rule (this run vs round 1) | this run | round 1 | diff | 95 % CI | pass |
|---|---:|---:|---:|---|---|
| 1. false-slowdown rate (CI upper < 0) | 0.045 | 0.107 | -0.063 | -0.112 .. -0.011 | yes |
| 2. privileged slowdowns kept (CI lower > -0.05) | 0.950 | 0.952 | -0.002 | -0.023 .. +0.023 | yes |
| 3. memory F1 at 0.75-1.2 m, this run - colour (CI lower > 0) | | | +0.545 | +0.438 .. +0.634 | yes |

All rules: **pass**

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.401 | 0.471 | 0.729 |
| round1 | 0.265 | 0.315 | 0.623 |
| round2 | 0.412 | 0.528 | 0.651 |
| colour | 0.013 | 0.048 | 0.017 |

| BEV band (m ahead) | ice share | observed now | tinyseg F1 now | tinyseg F1 memory | tinyseg AUROC memory | round1 F1 now | round1 F1 memory | round1 AUROC memory | round2 F1 now | round2 F1 memory | round2 AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.053 | 0.01 | 0.757 | 0.573 | 0.767 | 0.460 | 0.393 | 0.732 | 0.730 | 0.558 | 0.766 | 0.016 |
| 0.75-1.2 | 0.064 | 0.47 | 0.689 | 0.565 | 0.779 | 0.443 | 0.410 | 0.735 | 0.661 | 0.530 | 0.774 | 0.019 |
| 1.2-2.0 | 0.054 | 0.78 | 0.568 | 0.511 | 0.803 | 0.389 | 0.369 | 0.754 | 0.526 | 0.462 | 0.795 | 0.026 |
| 2.0-3.3 | 0.046 | 0.71 | 0.475 | 0.421 | 0.779 | 0.364 | 0.336 | 0.754 | 0.443 | 0.397 | 0.778 | 0.035 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.545 (95 % CI +0.438 .. +0.634, 70 episodes). Second-observation memory (ablation): 0.556

| slowdown (deployed rule) | rate | false-slowdown rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|---:|
| privileged | 0.236 | 0 | 1 | 1 |
| tinyseg | 0.270 | 0.045 | 0.943 | 0.950 |
| colour | 0.166 | 0.016 | 0.898 | 0.636 |
| none | 0.151 | 0.001 | 0.913 | 0.636 |
| tinyseg_2obs | 0.261 | 0.040 | 0.945 | 0.937 |
| round1 | 0.333 | 0.107 | 0.881 | 0.952 |
| round2 | 0.277 | 0.053 | 0.935 | 0.948 |

Agreement, TinySeg - colour: +0.045 (95 % CI -0.009 .. +0.101)

| light (walking frames) | frames | privileged rate | tinyseg false / kept | colour false / kept | round1 false / kept | round2 false / kept |
|---|---:|---:|---|---|---|---|
| dim | 5037 | 0.236 | 0.045 / 0.950 | 0.016 / 0.636 | 0.107 / 0.952 | 0.053 / 0.948 |

| pixels by family / frame kind | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| checker / walk | 1440 | 0.419 / 0.487 / 0.750 | 0.274 / 0.305 / 0.732 | 0.410 / 0.511 / 0.675 | 0.006 / 0.048 / 0.007 |
| noise / walk | 1242 | 0.434 / 0.498 / 0.773 | 0.262 / 0.309 / 0.634 | 0.459 / 0.567 / 0.707 | 0.018 / 0.042 / 0.032 |
| speckle / walk | 1198 | 0.407 / 0.507 / 0.672 | 0.305 / 0.457 / 0.479 | 0.436 / 0.621 / 0.594 | 0.005 / 0.032 / 0.006 |
| tiles / walk | 1157 | 0.319 / 0.365 / 0.715 | 0.217 / 0.244 / 0.662 | 0.313 / 0.394 / 0.605 | 0.022 / 0.109 / 0.027 |

| pixels by ice_contrast (frame) | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| no ice | 913 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| <5 | 824 | 0.475 / 0.590 / 0.708 | 0.246 / 0.352 / 0.449 | 0.468 / 0.650 / 0.625 | 0.005 / 0.034 / 0.006 |
| 5-12 | 1204 | 0.342 / 0.429 / 0.628 | 0.240 / 0.304 / 0.532 | 0.380 / 0.526 / 0.577 | 0.018 / 0.071 / 0.024 |
| 12-25 | 1212 | 0.429 / 0.504 / 0.745 | 0.294 / 0.343 / 0.669 | 0.392 / 0.504 / 0.638 | 0.012 / 0.055 / 0.016 |
| >=25 | 884 | 0.601 / 0.658 / 0.874 | 0.426 / 0.457 / 0.865 | 0.571 / 0.663 / 0.803 | 0.015 / 0.064 / 0.019 |

| pixels by light | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| dim | 5037 | 0.401 / 0.471 / 0.729 | 0.265 / 0.315 / 0.623 | 0.412 / 0.528 / 0.651 | 0.013 / 0.048 / 0.017 |

## test (7736 frames)

| decision rule (this run vs round 1) | this run | round 1 | diff | 95 % CI | pass |
|---|---:|---:|---:|---|---|
| 1. false-slowdown rate (CI upper < 0) | 0.014 | 0.063 | -0.049 | -0.078 .. -0.024 | yes |
| 2. privileged slowdowns kept (CI lower > -0.05) | 0.916 | 0.946 | -0.031 | -0.079 .. +0.001 | NO |
| 3. memory F1 at 0.75-1.2 m, this run - colour (CI lower > 0) | | | +0.593 | +0.538 .. +0.649 | yes |

All rules: **fail**

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.456 | 0.567 | 0.700 |
| round1 | 0.377 | 0.458 | 0.680 |
| round2 | 0.247 | 0.296 | 0.597 |
| colour | 0.050 | 0.056 | 0.294 |

| BEV band (m ahead) | ice share | observed now | tinyseg F1 now | tinyseg F1 memory | tinyseg AUROC memory | round1 F1 now | round1 F1 memory | round1 AUROC memory | round2 F1 now | round2 F1 memory | round2 AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.054 | 0.01 | 0.722 | 0.633 | 0.774 | 0.512 | 0.535 | 0.771 | 0.400 | 0.388 | 0.747 | 0.088 |
| 0.75-1.2 | 0.064 | 0.49 | 0.769 | 0.678 | 0.829 | 0.621 | 0.587 | 0.824 | 0.395 | 0.404 | 0.788 | 0.085 |
| 1.2-2.0 | 0.062 | 0.84 | 0.758 | 0.692 | 0.887 | 0.673 | 0.626 | 0.878 | 0.466 | 0.441 | 0.847 | 0.086 |
| 2.0-3.3 | 0.064 | 0.79 | 0.648 | 0.573 | 0.812 | 0.544 | 0.495 | 0.780 | 0.512 | 0.462 | 0.785 | 0.079 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.593 (95 % CI +0.538 .. +0.649, 95 episodes). Second-observation memory (ablation): 0.682

| slowdown (deployed rule) | rate | false-slowdown rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|---:|
| privileged | 0.174 | 0 | 1 | 1 |
| tinyseg | 0.174 | 0.014 | 0.971 | 0.916 |
| colour | 0.343 | 0.222 | 0.725 | 0.696 |
| none | 0.104 | 0.001 | 0.928 | 0.590 |
| tinyseg_2obs | 0.168 | 0.011 | 0.973 | 0.906 |
| round1 | 0.228 | 0.063 | 0.927 | 0.946 |
| round2 | 0.254 | 0.096 | 0.888 | 0.910 |

Agreement, TinySeg - colour: +0.246 (95 % CI +0.177 .. +0.321)

| light (walking frames) | frames | privileged rate | tinyseg false / kept | colour false / kept | round1 false / kept | round2 false / kept |
|---|---:|---:|---|---|---|---|
| normal | 6736 | 0.174 | 0.014 / 0.916 | 0.222 / 0.696 | 0.063 / 0.946 | 0.096 / 0.910 |

| pixels by family / frame kind | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| checker / walk | 397 | 0.417 / 0.631 / 0.551 | 0.307 / 0.497 / 0.445 | 0.371 / 0.723 / 0.432 | 0.000 / 0.315 / 0.000 |
| noise / posed | 1000 | 0.339 / 0.408 / 0.664 | 0.295 / 0.350 / 0.650 | 0.249 / 0.304 / 0.577 | 0.206 / 0.380 / 0.310 |
| noise / walk | 963 | 0.618 / 0.692 / 0.853 | 0.543 / 0.589 / 0.876 | 0.572 / 0.704 / 0.753 | 0.075 / 0.076 / 0.908 |
| speckle / walk | 2529 | 0.308 / 0.413 / 0.547 | 0.218 / 0.277 / 0.503 | 0.108 / 0.120 / 0.504 | 0.002 / 0.043 / 0.002 |
| tiles / walk | 2847 | 0.620 / 0.731 / 0.804 | 0.574 / 0.671 / 0.800 | 0.536 / 0.757 / 0.648 | 0.035 / 0.037 / 0.342 |

## test_appearance (7943 frames)

| decision rule (this run vs round 1) | this run | round 1 | diff | 95 % CI | pass |
|---|---:|---:|---:|---|---|
| 1. false-slowdown rate (CI upper < 0) | 0.042 | 0.154 | -0.112 | -0.163 .. -0.070 | yes |
| 2. privileged slowdowns kept (CI lower > -0.05) | 0.941 | 0.967 | -0.026 | -0.049 .. -0.007 | yes |
| 3. memory F1 at 0.75-1.2 m, this run - colour (CI lower > 0) | | | +0.460 | +0.361 .. +0.560 | yes |

All rules: **pass**

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.384 | 0.457 | 0.708 |
| round1 | 0.257 | 0.284 | 0.728 |
| round2 | 0.359 | 0.484 | 0.582 |
| colour | 0.046 | 0.056 | 0.216 |

| BEV band (m ahead) | ice share | observed now | tinyseg F1 now | tinyseg F1 memory | tinyseg AUROC memory | round1 F1 now | round1 F1 memory | round1 AUROC memory | round2 F1 now | round2 F1 memory | round2 AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.045 | 0.01 | 0.600 | 0.510 | 0.763 | 0.350 | 0.379 | 0.749 | 0.513 | 0.496 | 0.758 | 0.083 |
| 0.75-1.2 | 0.048 | 0.47 | 0.620 | 0.544 | 0.843 | 0.425 | 0.378 | 0.816 | 0.617 | 0.522 | 0.835 | 0.084 |
| 1.2-2.0 | 0.054 | 0.77 | 0.571 | 0.519 | 0.847 | 0.414 | 0.386 | 0.822 | 0.546 | 0.494 | 0.842 | 0.085 |
| 2.0-3.3 | 0.060 | 0.70 | 0.505 | 0.438 | 0.773 | 0.405 | 0.378 | 0.756 | 0.434 | 0.376 | 0.760 | 0.081 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.460 (95 % CI +0.361 .. +0.560, 96 episodes). Second-observation memory (ablation): 0.558

| slowdown (deployed rule) | rate | false-slowdown rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|---:|
| privileged | 0.194 | 0 | 1 | 1 |
| tinyseg | 0.225 | 0.042 | 0.946 | 0.941 |
| colour | 0.310 | 0.170 | 0.775 | 0.720 |
| none | 0.131 | 0.000 | 0.936 | 0.671 |
| tinyseg_2obs | 0.217 | 0.035 | 0.953 | 0.938 |
| round1 | 0.342 | 0.154 | 0.839 | 0.967 |
| round2 | 0.233 | 0.055 | 0.929 | 0.918 |

Agreement, TinySeg - colour: +0.171 (95 % CI +0.095 .. +0.251)

| light (walking frames) | frames | privileged rate | tinyseg false / kept | colour false / kept | round1 false / kept | round2 false / kept |
|---|---:|---:|---|---|---|---|
| normal | 6943 | 0.194 | 0.042 / 0.941 | 0.170 / 0.720 | 0.154 / 0.967 | 0.055 / 0.918 |

| pixels by family / frame kind | frames | tinyseg IoU / P / R | round1 IoU / P / R | round2 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|---|
| cells+light / walk | 5156 | 0.355 / 0.409 / 0.728 | 0.255 / 0.275 / 0.780 | 0.370 / 0.479 / 0.618 | 0.050 / 0.057 / 0.300 |
| stripes+light / posed | 1000 | 0.539 / 0.717 / 0.685 | 0.496 / 0.672 / 0.654 | 0.482 / 0.755 / 0.571 | 0.036 / 0.045 / 0.146 |
| stripes+light / walk | 1787 | 0.402 / 0.504 / 0.665 | 0.187 / 0.210 / 0.629 | 0.264 / 0.371 / 0.478 | 0.010 / 0.152 / 0.010 |

