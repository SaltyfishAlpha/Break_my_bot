# RGB-ice evaluation

run `logs/rgb_ice/2026-12-12_19-13-31_w9_rgb_r2_A` (augmentation A), TinySeg threshold 0.500 (val; val memory F1 at 0.75-1.2 m 0.623), colour box {'hc': 0.0, 'hw': 0.08, 's_min': 0.05, 'v_min': 0.4}

baseline (round 1): `logs/rgb_ice/2026-12-12_00-12-09_w9_rgb` at threshold 0.450

## r2_test_appearance2 (11198 frames)

| decision rule (this run vs round 1) | this run | round 1 | diff | 95 % CI | pass |
|---|---:|---:|---:|---|---|
| 1. false-slowdown rate (CI upper < 0) | 0.060 | 0.120 | -0.060 | -0.087 .. -0.034 | yes |
| 2. privileged slowdowns kept (CI lower > -0.03) | 0.905 | 0.917 | -0.012 | -0.065 .. +0.038 | NO |
| 3. memory F1 at 0.75-1.2 m, this run - colour (CI lower > 0) | | | +0.441 | +0.376 .. +0.503 | yes |

All three: **fail**

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.433 | 0.592 | 0.617 |
| round1 | 0.337 | 0.440 | 0.592 |
| colour | 0.092 | 0.166 | 0.170 |

| BEV band (m ahead) | ice share | observed now | tinyseg F1 now | tinyseg F1 memory | tinyseg AUROC memory | round1 F1 now | round1 F1 memory | round1 AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.070 | 0.01 | 0.721 | 0.571 | 0.755 | 0.565 | 0.466 | 0.740 | 0.129 |
| 0.75-1.2 | 0.085 | 0.47 | 0.718 | 0.586 | 0.789 | 0.563 | 0.486 | 0.769 | 0.145 |
| 1.2-2.0 | 0.083 | 0.78 | 0.631 | 0.548 | 0.816 | 0.513 | 0.465 | 0.790 | 0.133 |
| 2.0-3.3 | 0.063 | 0.71 | 0.481 | 0.418 | 0.733 | 0.409 | 0.371 | 0.718 | 0.114 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.441 (95 % CI +0.376 .. +0.503, 148 episodes). Second-observation memory (ablation): 0.580

| slowdown (deployed rule) | rate | false-slowdown rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|---:|
| privileged | 0.229 | 0 | 1 | 1 |
| tinyseg | 0.267 | 0.060 | 0.919 | 0.905 |
| colour | 0.233 | 0.094 | 0.816 | 0.606 |
| none | 0.111 | 0.000 | 0.881 | 0.483 |
| tinyseg_2obs | 0.260 | 0.055 | 0.920 | 0.894 |
| round1 | 0.330 | 0.120 | 0.861 | 0.917 |

Agreement, TinySeg - colour: +0.103 (95 % CI +0.060 .. +0.151)

| light (walking frames) | frames | privileged rate | tinyseg false / kept | round1 false / kept | colour false / kept |
|---|---:|---:|---|---|---|
| dim | 5761 | 0.249 | 0.057 / 0.936 | 0.088 / 0.928 | 0.017 / 0.585 |
| normal | 4437 | 0.203 | 0.063 / 0.857 | 0.161 / 0.900 | 0.194 / 0.639 |

| pixels by family / frame kind | frames | tinyseg IoU / P / R | round1 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|
| hex / posed | 600 | 0.163 / 0.283 / 0.277 | 0.158 / 0.225 / 0.347 | 0.020 / 0.167 / 0.022 |
| hex / walk | 5229 | 0.446 / 0.614 / 0.619 | 0.357 / 0.451 / 0.632 | 0.089 / 0.153 / 0.173 |
| planks / posed | 400 | 0.399 / 0.496 / 0.671 | 0.279 / 0.390 / 0.495 | 0.000 / 0.000 / 0.000 |
| planks / walk | 4969 | 0.444 / 0.595 / 0.636 | 0.335 / 0.447 / 0.572 | 0.100 / 0.181 / 0.184 |

| pixels by ice_contrast (frame) | frames | tinyseg IoU / P / R | round1 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|
| no ice | 1379 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| <5 | 1880 | 0.404 / 0.543 / 0.613 | 0.324 / 0.402 / 0.623 | 0.127 / 0.206 / 0.250 |
| 5-12 | 2418 | 0.396 / 0.631 / 0.516 | 0.240 / 0.393 / 0.382 | 0.066 / 0.120 / 0.130 |
| 12-25 | 2626 | 0.472 / 0.616 / 0.669 | 0.349 / 0.431 / 0.647 | 0.071 / 0.127 / 0.137 |
| >=25 | 2895 | 0.537 / 0.733 / 0.667 | 0.471 / 0.584 / 0.709 | 0.133 / 0.311 / 0.189 |

| pixels by light | frames | tinyseg IoU / P / R | round1 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|
| dim | 6561 | 0.416 / 0.618 / 0.561 | 0.329 / 0.459 / 0.536 | 0.077 / 0.265 / 0.098 |
| normal | 4637 | 0.458 / 0.559 / 0.716 | 0.350 / 0.415 / 0.691 | 0.103 / 0.137 / 0.298 |

## r2_test_dim (5037 frames)

| decision rule (this run vs round 1) | this run | round 1 | diff | 95 % CI | pass |
|---|---:|---:|---:|---|---|
| 1. false-slowdown rate (CI upper < 0) | 0.053 | 0.107 | -0.055 | -0.105 .. -0.006 | yes |
| 2. privileged slowdowns kept (CI lower > -0.03) | 0.948 | 0.952 | -0.004 | -0.029 .. +0.023 | yes |
| 3. memory F1 at 0.75-1.2 m, this run - colour (CI lower > 0) | | | +0.456 | +0.343 .. +0.552 | yes |

All three: **pass**

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.412 | 0.528 | 0.651 |
| round1 | 0.265 | 0.315 | 0.623 |
| colour | 0.039 | 0.080 | 0.069 |

| BEV band (m ahead) | ice share | observed now | tinyseg F1 now | tinyseg F1 memory | tinyseg AUROC memory | round1 F1 now | round1 F1 memory | round1 AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.053 | 0.01 | 0.730 | 0.558 | 0.766 | 0.460 | 0.393 | 0.732 | 0.078 |
| 0.75-1.2 | 0.064 | 0.47 | 0.661 | 0.530 | 0.774 | 0.443 | 0.410 | 0.735 | 0.074 |
| 1.2-2.0 | 0.054 | 0.78 | 0.526 | 0.462 | 0.795 | 0.389 | 0.369 | 0.754 | 0.072 |
| 2.0-3.3 | 0.046 | 0.71 | 0.443 | 0.397 | 0.778 | 0.364 | 0.336 | 0.754 | 0.093 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.456 (95 % CI +0.343 .. +0.552, 70 episodes). Second-observation memory (ablation): 0.522

| slowdown (deployed rule) | rate | false-slowdown rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|---:|
| privileged | 0.236 | 0 | 1 | 1 |
| tinyseg | 0.277 | 0.053 | 0.935 | 0.948 |
| colour | 0.199 | 0.039 | 0.884 | 0.676 |
| none | 0.151 | 0.001 | 0.913 | 0.636 |
| tinyseg_2obs | 0.258 | 0.037 | 0.947 | 0.935 |
| round1 | 0.333 | 0.107 | 0.881 | 0.952 |

Agreement, TinySeg - colour: +0.051 (95 % CI -0.005 .. +0.113)

| light (walking frames) | frames | privileged rate | tinyseg false / kept | round1 false / kept | colour false / kept |
|---|---:|---:|---|---|---|
| dim | 5037 | 0.236 | 0.053 / 0.948 | 0.107 / 0.952 | 0.039 / 0.676 |

| pixels by family / frame kind | frames | tinyseg IoU / P / R | round1 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|
| checker / walk | 1440 | 0.410 / 0.511 / 0.675 | 0.274 / 0.305 / 0.732 | 0.062 / 0.114 / 0.121 |
| noise / walk | 1242 | 0.459 / 0.567 / 0.707 | 0.262 / 0.309 / 0.634 | 0.055 / 0.213 / 0.069 |
| speckle / walk | 1198 | 0.436 / 0.621 / 0.594 | 0.305 / 0.457 / 0.479 | 0.024 / 0.052 / 0.043 |
| tiles / walk | 1157 | 0.313 / 0.394 / 0.605 | 0.217 / 0.244 / 0.662 | 0.008 / 0.014 / 0.021 |

| pixels by ice_contrast (frame) | frames | tinyseg IoU / P / R | round1 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|
| no ice | 913 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| <5 | 824 | 0.468 / 0.650 / 0.625 | 0.246 / 0.352 / 0.449 | 0.008 / 0.018 / 0.013 |
| 5-12 | 1204 | 0.380 / 0.526 / 0.577 | 0.240 / 0.304 / 0.532 | 0.010 / 0.028 / 0.015 |
| 12-25 | 1212 | 0.392 / 0.504 / 0.638 | 0.294 / 0.343 / 0.669 | 0.058 / 0.115 / 0.104 |
| >=25 | 884 | 0.571 / 0.663 / 0.803 | 0.426 / 0.457 / 0.865 | 0.093 / 0.190 / 0.155 |

| pixels by light | frames | tinyseg IoU / P / R | round1 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|
| dim | 5037 | 0.412 / 0.528 / 0.651 | 0.265 / 0.315 / 0.623 | 0.039 / 0.080 / 0.069 |

## test (7736 frames)

| decision rule (this run vs round 1) | this run | round 1 | diff | 95 % CI | pass |
|---|---:|---:|---:|---|---|
| 1. false-slowdown rate (CI upper < 0) | 0.096 | 0.063 | +0.033 | +0.005 .. +0.066 | NO |
| 2. privileged slowdowns kept (CI lower > -0.03) | 0.910 | 0.946 | -0.037 | -0.073 .. -0.008 | NO |
| 3. memory F1 at 0.75-1.2 m, this run - colour (CI lower > 0) | | | +0.201 | +0.088 .. +0.328 | yes |

All three: **fail**

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.247 | 0.296 | 0.597 |
| round1 | 0.377 | 0.458 | 0.680 |
| colour | 0.091 | 0.111 | 0.334 |

| BEV band (m ahead) | ice share | observed now | tinyseg F1 now | tinyseg F1 memory | tinyseg AUROC memory | round1 F1 now | round1 F1 memory | round1 AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.054 | 0.01 | 0.400 | 0.388 | 0.747 | 0.512 | 0.535 | 0.771 | 0.187 |
| 0.75-1.2 | 0.064 | 0.49 | 0.395 | 0.404 | 0.788 | 0.621 | 0.587 | 0.824 | 0.203 |
| 1.2-2.0 | 0.062 | 0.84 | 0.466 | 0.441 | 0.847 | 0.673 | 0.626 | 0.878 | 0.203 |
| 2.0-3.3 | 0.064 | 0.79 | 0.512 | 0.462 | 0.785 | 0.544 | 0.495 | 0.780 | 0.207 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.201 (95 % CI +0.088 .. +0.328, 95 episodes). Second-observation memory (ablation): 0.399

| slowdown (deployed rule) | rate | false-slowdown rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|---:|
| privileged | 0.174 | 0 | 1 | 1 |
| tinyseg | 0.254 | 0.096 | 0.888 | 0.910 |
| colour | 0.243 | 0.103 | 0.863 | 0.805 |
| none | 0.104 | 0.001 | 0.928 | 0.590 |
| tinyseg_2obs | 0.243 | 0.087 | 0.894 | 0.895 |
| round1 | 0.228 | 0.063 | 0.927 | 0.946 |

Agreement, TinySeg - colour: +0.026 (95 % CI -0.047 .. +0.100)

| light (walking frames) | frames | privileged rate | tinyseg false / kept | round1 false / kept | colour false / kept |
|---|---:|---:|---|---|---|
| normal | 6736 | 0.174 | 0.096 / 0.910 | 0.063 / 0.946 | 0.103 / 0.805 |

| pixels by family / frame kind | frames | tinyseg IoU / P / R | round1 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|
| checker / walk | 397 | 0.371 / 0.723 / 0.432 | 0.307 / 0.497 / 0.445 | 0.097 / 0.099 / 0.844 |
| noise / posed | 1000 | 0.249 / 0.304 / 0.577 | 0.295 / 0.350 / 0.650 | 0.034 / 0.039 / 0.219 |
| noise / walk | 963 | 0.572 / 0.704 / 0.753 | 0.543 / 0.589 / 0.876 | 0.000 / 0.000 / 0.000 |
| speckle / walk | 2529 | 0.108 / 0.120 / 0.504 | 0.218 / 0.277 / 0.503 | 0.073 / 0.080 / 0.444 |
| tiles / walk | 2847 | 0.536 / 0.757 / 0.648 | 0.574 / 0.671 / 0.800 | 0.311 / 0.913 / 0.320 |

## test_appearance (7943 frames)

| decision rule (this run vs round 1) | this run | round 1 | diff | 95 % CI | pass |
|---|---:|---:|---:|---|---|
| 1. false-slowdown rate (CI upper < 0) | 0.055 | 0.154 | -0.099 | -0.151 .. -0.054 | yes |
| 2. privileged slowdowns kept (CI lower > -0.03) | 0.918 | 0.967 | -0.048 | -0.087 .. -0.018 | NO |
| 3. memory F1 at 0.75-1.2 m, this run - colour (CI lower > 0) | | | +0.452 | +0.368 .. +0.532 | yes |

All three: **fail**

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.359 | 0.484 | 0.582 |
| round1 | 0.257 | 0.284 | 0.728 |
| colour | 0.053 | 0.066 | 0.206 |

| BEV band (m ahead) | ice share | observed now | tinyseg F1 now | tinyseg F1 memory | tinyseg AUROC memory | round1 F1 now | round1 F1 memory | round1 AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.045 | 0.01 | 0.513 | 0.496 | 0.758 | 0.350 | 0.379 | 0.749 | 0.093 |
| 0.75-1.2 | 0.048 | 0.47 | 0.617 | 0.522 | 0.835 | 0.425 | 0.378 | 0.816 | 0.070 |
| 1.2-2.0 | 0.054 | 0.77 | 0.546 | 0.494 | 0.842 | 0.414 | 0.386 | 0.822 | 0.097 |
| 2.0-3.3 | 0.060 | 0.70 | 0.434 | 0.376 | 0.760 | 0.405 | 0.378 | 0.756 | 0.122 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.452 (95 % CI +0.368 .. +0.532, 96 episodes). Second-observation memory (ablation): 0.537

| slowdown (deployed rule) | rate | false-slowdown rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|---:|
| privileged | 0.194 | 0 | 1 | 1 |
| tinyseg | 0.233 | 0.055 | 0.929 | 0.918 |
| colour | 0.286 | 0.137 | 0.819 | 0.772 |
| none | 0.131 | 0.000 | 0.936 | 0.671 |
| tinyseg_2obs | 0.221 | 0.042 | 0.943 | 0.921 |
| round1 | 0.342 | 0.154 | 0.839 | 0.967 |

Agreement, TinySeg - colour: +0.110 (95 % CI +0.057 .. +0.168)

| light (walking frames) | frames | privileged rate | tinyseg false / kept | round1 false / kept | colour false / kept |
|---|---:|---:|---|---|---|
| normal | 6943 | 0.194 | 0.055 / 0.918 | 0.154 / 0.967 | 0.137 / 0.772 |

| pixels by family / frame kind | frames | tinyseg IoU / P / R | round1 IoU / P / R | colour IoU / P / R |
|---|---:|---|---|---|
| cells+light / walk | 5156 | 0.370 / 0.479 / 0.618 | 0.255 / 0.275 / 0.780 | 0.054 / 0.065 / 0.245 |
| stripes+light / posed | 1000 | 0.482 / 0.755 / 0.571 | 0.496 / 0.672 / 0.654 | 0.175 / 0.396 / 0.238 |
| stripes+light / walk | 1787 | 0.264 / 0.371 / 0.478 | 0.187 / 0.210 / 0.629 | 0.014 / 0.019 / 0.057 |

