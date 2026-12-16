# RGB ice closed loop (Unity): rule 3

Written by `rule3.py` from `unity/runs/` (12 runs: 4 arms × seeds 0-2). Falls per 100 m = 100 × falls / distance over the robots; differences with 95 % paired bootstrap CIs (4000 resamples) over robots, and over levels as a check.

## v1 (tested): 324 robots on 18 levels

**Rule 3 (falls on ice, visible + hidden):**

- recovered fraction of privileged's reduction: 0.34 (needs ≥ 0.50): **not met**
- rgb − colour: +0.05 [-0.55, +0.67] (needs CI upper < 0): **not met**
- **rule 3: fails**

**falls on ice (visible + hidden)**

| arm | falls | distance (m) | per 100 m |
|---|---:|---:|---:|
| none | 59 | 3151 | 1.87 |
| privileged | 31 | 2705 | 1.15 |
| rgb | 42 | 2583 | 1.63 |
| colour | 48 | 3045 | 1.58 |

| difference | per 100 m [CI over robots] | [CI over levels] |
|---|---|---|
| privileged-none | -0.73 [-1.33, -0.11] | [-1.21, -0.31] |
| rgb-none | -0.25 [-0.88, +0.39] | [-0.73, +0.24] |
| colour-none | -0.30 [-0.85, +0.24] | [-0.72, +0.17] |
| rgb-colour | +0.05 [-0.55, +0.67] | [-0.51, +0.53] |
| rgb-privileged | +0.48 [-0.04, +1.00] | [+0.14, +0.86] |

Recovered fraction (none − rgb) / (none − privileged): 0.34 [-1.42, +1.07]; privileged reduces the rate in 99 % of the resamples.

**falls on visible ice**

| arm | falls | distance (m) | per 100 m |
|---|---:|---:|---:|
| none | 33 | 3151 | 1.05 |
| privileged | 17 | 2705 | 0.63 |
| rgb | 24 | 2583 | 0.93 |
| colour | 28 | 3045 | 0.92 |

| difference | per 100 m [CI over robots] | [CI over levels] |
|---|---|---|
| privileged-none | -0.42 [-0.86, +0.02] | [-0.90, +0.01] |
| rgb-none | -0.12 [-0.62, +0.39] | [-0.59, +0.39] |
| colour-none | -0.13 [-0.60, +0.34] | [-0.57, +0.32] |
| rgb-colour | +0.01 [-0.50, +0.53] | [-0.57, +0.50] |
| rgb-privileged | +0.30 [-0.14, +0.76] | [-0.13, +0.78] |

Recovered fraction (none − rgb) / (none − privileged): 0.28 [-2.79, +1.57]; privileged reduces the rate in 97 % of the resamples.

**all falls**

| arm | falls | distance (m) | per 100 m |
|---|---:|---:|---:|
| none | 113 | 3151 | 3.59 |
| privileged | 83 | 2705 | 3.07 |
| rgb | 109 | 2583 | 4.22 |
| colour | 100 | 3045 | 3.28 |

| difference | per 100 m [CI over robots] | [CI over levels] |
|---|---|---|
| privileged-none | -0.52 [-1.34, +0.26] | [-1.03, +0.02] |
| rgb-none | +0.63 [-0.27, +1.54] | [-0.13, +1.45] |
| colour-none | -0.30 [-1.02, +0.41] | [-0.97, +0.45] |
| rgb-colour | +0.94 [+0.00, +1.87] | [+0.34, +1.49] |
| rgb-privileged | +1.15 [+0.29, +2.04] | [+0.43, +1.84] |

Recovered fraction (none − rgb) / (none − privileged): -1.22 [-19.46, +0.35]; privileged reduces the rate in 90 % of the resamples.

## v2 (reported, not tested): 324 robots on 18 levels

**falls on ice (visible + hidden)**

| arm | falls | distance (m) | per 100 m |
|---|---:|---:|---:|
| none | 18 | 2771 | 0.65 |
| privileged | 8 | 2746 | 0.29 |
| rgb | 16 | 2713 | 0.59 |
| colour | 13 | 2763 | 0.47 |

| difference | per 100 m [CI over robots] | [CI over levels] |
|---|---|---|
| privileged-none | -0.36 [-0.74, +0.04] | [-0.69, +0.04] |
| rgb-none | -0.06 [-0.45, +0.32] | [-0.36, +0.24] |
| colour-none | -0.18 [-0.53, +0.15] | [-0.41, +0.04] |
| rgb-colour | +0.12 [-0.20, +0.46] | [-0.13, +0.38] |
| rgb-privileged | +0.30 [+0.01, +0.61] | [+0.01, +0.59] |

Recovered fraction (none − rgb) / (none − privileged): 0.17 [-3.57, +0.92]; privileged reduces the rate in 96 % of the resamples.

**falls on visible ice**

| arm | falls | distance (m) | per 100 m |
|---|---:|---:|---:|
| none | 11 | 2771 | 0.40 |
| privileged | 4 | 2746 | 0.15 |
| rgb | 9 | 2713 | 0.33 |
| colour | 8 | 2763 | 0.29 |

| difference | per 100 m [CI over robots] | [CI over levels] |
|---|---|---|
| privileged-none | -0.25 [-0.57, +0.04] | [-0.53, +0.04] |
| rgb-none | -0.07 [-0.38, +0.26] | [-0.36, +0.26] |
| colour-none | -0.11 [-0.41, +0.18] | [-0.35, +0.15] |
| rgb-colour | +0.04 [-0.23, +0.33] | [-0.22, +0.33] |
| rgb-privileged | +0.19 [-0.04, +0.46] | [+0.00, +0.41] |

Recovered fraction (none − rgb) / (none − privileged): 0.26 [-3.49, +1.29]; privileged reduces the rate in 95 % of the resamples.

**all falls**

| arm | falls | distance (m) | per 100 m |
|---|---:|---:|---:|
| none | 50 | 2771 | 1.80 |
| privileged | 33 | 2746 | 1.20 |
| rgb | 38 | 2713 | 1.40 |
| colour | 46 | 2763 | 1.66 |

| difference | per 100 m [CI over robots] | [CI over levels] |
|---|---|---|
| privileged-none | -0.60 [-1.11, -0.10] | [-1.05, -0.11] |
| rgb-none | -0.40 [-0.93, +0.12] | [-0.80, -0.01] |
| colour-none | -0.14 [-0.63, +0.36] | [-0.39, +0.10] |
| rgb-colour | -0.26 [-0.81, +0.23] | [-0.67, +0.11] |
| rgb-privileged | +0.20 [-0.21, +0.59] | [-0.25, +0.64] |

Recovered fraction (none − rgb) / (none − privileged): 0.67 [-0.36, +1.68]; privileged reduces the rate in 99 % of the resamples.
