# Experiment 1 (unity, unity_ice)

Ice / geo terrain: seeds [0, 1, 2]; falls per 100 m over the whole run; Δ vs none relative, 95 % bootstrap CI over envs.

| policy | arm | falls | falls/100 m | Δ vs none | no ice | visible ice | hidden ice | speed | cautious |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| v1 | none | 113 | 3.59 | – | 1.71 | 1.05 | 0.83 | 0.49 | 0.0 % |
| v1 | colour | 100 | 3.28 | -8 % [-24, +12] | 1.71 | 0.92 | 0.66 | 0.47 | 5.3 % |
| v1 | privileged | 83 | 3.07 | -14 % [-35, +8] | 1.92 | 0.63 | 0.52 | 0.42 | 22.1 % |
| v1 | rgb | 109 | 4.22 | +18 % [-7, +46] | 2.59 | 0.93 | 0.70 | 0.40 | 31.6 % |
| v2 | none | 50 | 1.80 | – | 1.15 | 0.40 | 0.25 | 0.43 | 27.4 % |
| v2 | colour | 46 | 1.66 | -8 % [-32, +21] | 1.19 | 0.29 | 0.18 | 0.43 | 28.8 % |
| v2 | privileged | 33 | 1.20 | -33 % [-54, -6] | 0.91 | 0.15 | 0.15 | 0.42 | 31.7 % |
| v2 | rgb | 38 | 1.40 | -22 % [-47, +10] | 0.81 | 0.33 | 0.26 | 0.42 | 32.5 % |
