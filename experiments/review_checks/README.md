# Review checks (Linux, 2026-12-14)

These are the three checks that `docs/review_checks_linux.md` asks for.
- Every script here is new. No deployed file or number was changed: not `export/models/`, not the yaml, and not the
  outputs of `isaac/closed_loop_summary.py`.
- The deployed world model is `logs/wm/2026-11-07_22-45-27_w4_wm_nominal/model_fall.pt` (iteration 102 000). The
  metadata of `export/models/go2_wm.onnx` names this run and checkpoint.
- Run each script from the repo root with
  `env -u PYTHONPATH PYTHONPATH=. ~/miniforge3/envs/env_isaaclab/bin/python experiments/review_checks/<script>`. Only
  one GPU job ran at a time.

| task | script | outputs |
|---|---|---|
| 1. fall-head calibration | `fall_calibration.py` (GPU, about 6 min) | `fall_calibration.json`, `fall_calibration.png` |
| 2. bootstrap robustness, experiment 1 | `closed_loop_robustness.py` (CPU, 2 s); `isaac_tile_map.py` rebuilds the env → tile map (a few seconds of small CUDA `randint` calls) | `task2_bootstrap.md`, `task2_bootstrap.json`, `isaac_events_test_tiles.json` |
| 3. quoted numbers | `quoted_numbers.py` (GPU, about 8 min) | `quoted_numbers.json` |

## Task 1. Probability calibration of the fall head

**Probability used.** The fall probability is the mean of the 5 members' sigmoid outputs. PyTorch computes it this way
in `ensemble.WorldModel.predictive` (`torch.sigmoid(fall).mean(0)`). The ONNX export computes it the same way in
`export_wm_onnx.py` (`torch.stack(sigmoids).mean(0)`).

**Masks and splits.**
- The masks are those of `evaluate.py::fall_eval`:
  - the label is known;
  - censored labels and noisy-action envs are excluded (`dataset.py`);
  - the episode step is at least 1.
- Val is every 23rd env of `w4_train`.
- The script asserts that it reproduces the counts, the positives and the AUROC of `experiments/w5_surprisal/results.json`
  for all four splits and both horizons. All of them pass.

**Metric definitions.**
- ECE uses 15 bins.
- Precision is the share of steps with P > 0.5 that are followed by a fall within the horizon.
- Recall is the share of fall steps that have P > 0.5.

| split | horizon | steps | falls | base rate | mean P | Brier | ECE equal-width | ECE equal-mass | AUROC | steps P > 0.5 | precision | recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val (full randomization) | 0.5 s | 194,382 | 875 | 0.0045 | 0.0322 | 0.0119 | 0.0277 | 0.0277 | 0.997 | 3,738 | 0.222 | 0.946 |
| val (full randomization) | 1 s | 187,932 | 1,735 | 0.0092 | 0.0956 | 0.0358 | 0.0864 | 0.0864 | 0.972 | 10,016 | 0.154 | 0.888 |
| `w4_clean` | 0.5 s | 2,969,472 | 4,800 | 0.0016 | 0.0190 | 0.0064 | 0.0174 | 0.0174 | 0.995 | 24,604 | 0.172 | 0.880 |
| `w4_clean` | 1 s | 2,869,189 | 9,600 | 0.0033 | 0.0704 | 0.0230 | 0.0671 | 0.0671 | 0.978 | 83,030 | 0.099 | 0.856 |
| `w4_events` | 0.5 s | 2,355,261 | 5,975 | 0.0025 | 0.0218 | 0.0077 | 0.0193 | 0.0193 | 0.997 | 27,603 | 0.206 | 0.951 |
| `w4_events` | 1 s | 2,253,889 | 11,950 | 0.0053 | 0.0749 | 0.0251 | 0.0696 | 0.0696 | 0.973 | 76,365 | 0.133 | 0.849 |
| `w4_events_pits` (OOD) | 0.5 s | 1,177,619 | 14,200 | 0.0121 | 0.0591 | 0.0278 | 0.0470 | 0.0487 | 0.888 | 39,862 | 0.162 | 0.455 |
| `w4_events_pits` (OOD) | 1 s | 1,127,813 | 28,345 | 0.0251 | 0.1376 | 0.0689 | 0.1124 | 0.1124 | 0.827 | 110,733 | 0.129 | 0.505 |
| pooled, v1 | 0.5 s | 2,231,286 | 12,075 | 0.0054 | 0.0446 | 0.0176 | 0.0392 | 0.0392 | 0.954 | 53,398 | 0.161 | 0.711 |
| pooled, v2 | 0.5 s | 4,465,448 | 13,775 | 0.0031 | 0.0188 | 0.0074 | 0.0158 | 0.0158 | 0.961 | 42,409 | 0.203 | 0.625 |
| pooled, v1 | 1 s | 2,145,851 | 24,121 | 0.0112 | 0.1293 | 0.0502 | 0.1180 | 0.1180 | 0.907 | 149,883 | 0.114 | 0.708 |
| pooled, v2 | 1 s | 4,292,972 | 27,509 | 0.0064 | 0.0621 | 0.0231 | 0.0557 | 0.0557 | 0.917 | 130,261 | 0.132 | 0.623 |

"Pooled" means the four splits together, split by policy.

**Findings.**

**1. The head over-predicts by a large factor.**
- In distribution, the mean predicted probability is 7–21 times the observed fall rate. For example, at 1 s on
  `w4_clean` it is 0.070 against 0.0033.
- The equal-mass ECE at 1 s is 0.067–0.086, against the brief's 0.02 limit. At 0.5 s it is 0.017–0.028.
- The reliability curves in `fall_calibration.png` lie one to two decades below the diagonal over the whole range.
  They only meet it near the top bin.
- On the deep pits (out of distribution) the head is closer to calibrated at low P, and at 0.5 s it is even below
  calibration there. Its ranking is much weaker on that split.

**2. Which ECE to quote.** Quote the equal-mass one.
- Here the two binnings agree to 4 decimals, except on the pits split at 0.5 s.
- The reason is that every bin over-predicts. Both ECEs then reduce to mean P − base rate.

**3. At the veto threshold of 0.5, most flagged steps are not followed by a fall.**
- In distribution, only 10–22 % of the steps with P > 0.5 are followed by a fall within the horizon.
- 85–95 % of the falls are flagged.
- On the deep pits, 13–16 % of flagged steps are followed by a fall, and 45–51 % of the falls are flagged.

**4. Cause: `pos_weight` = 100 in the fall BCE.**
- `pos_weight` = 100 is used both in joint training and in the refit (`run_info.json`, `fall_refit.pos_weight`).
- The minimizer of that loss is the odds multiplied by 100. So a raw P of 0.5 corresponds to a calibrated probability
  of 1/101 ≈ 0.01.
- Dividing the odds by 100 is the analytic prior shift. It involves no fit, and it brings the in-distribution ECE to
  ≤ 0.002 (table below).
- **For the paper:** the veto's "P(fall within 1 s) > 0.5" means "a calibrated fall risk of about 1 % or more".
  It does not mean "more likely than not".

**5. The training note is not confirmed.** `experiments/w4_wm_ensemble/README.md` says the early-stopped refit "fixes
the probability calibration as well". The numbers show the opposite.
- The jointly trained head (`model.pt`) is better calibrated than the refit head:
  - 1 s ECE (equal-mass): 0.020 val / 0.013 clean / 0.018 events / 0.041 pits;
  - 0.5 s ECE: 0.009 / 0.0035 / 0.0074 / 0.022.
- The refit head is 4–5 times worse at 1 s in distribution, and 2.7 times worse on the pits: 0.086 / 0.067 / 0.070 / 0.112.
- What the refit improved is the ranking. AUROC at 1 s:
  - val 0.957 → 0.972;
  - events 0.944 → 0.973;
  - pits 0.791 → 0.827.
- Its early stopping watched the `pos_weight`-weighted BCE, and that loss rewards the inflated odds.

**Recalibration.** ECE was above 0.02, so Platt scaling and isotonic regression were fitted, on the val envs only.
Neither is deployed.
- Platt is p' = σ(a·logit p + b). The fit gives a = 0.923, b = −3.946 at 0.5 s and a = 0.962, b = −4.001 at 1 s.
  This is close to the analytic shift (a = 1, b = −ln 100 = −4.61).

Each cell below is equal-mass ECE / Brier / steps with P > 0.5 / precision / recall at 0.5.

| split | horizon | raw | Platt | isotonic | prior shift (odds / 100, no fit) |
|---|---|---|---|---|---|
| val (fit split) | 1 s | 0.0864 / 0.0358 / 10,016 / 0.15 / 0.89 | 0.0009 / 0.0051 / 979 / 0.79 / 0.44 | 0.0003 / 0.0050 / 946 / 0.80 / 0.44 | 0.0022 / 0.0052 / 826 / 0.83 / 0.40 |
| `w4_clean` | 0.5 s | 0.0174 / 0.0064 / 24,604 / 0.17 / 0.88 | 0.0002 / 0.0009 / 3,251 / 0.74 / 0.50 | 0.0002 / 0.0009 / 3,467 / 0.72 / 0.52 | 0.0002 / 0.0009 / 2,945 / 0.76 / 0.47 |
| `w4_clean` | 1 s | 0.0671 / 0.0230 / 83,030 / 0.10 / 0.86 | 0.0012 / 0.0020 / 5,697 / 0.75 / 0.45 | 0.0011 / 0.0020 / 5,572 / 0.76 / 0.44 | 0.0003 / 0.0020 / 4,871 / 0.79 / 0.40 |
| `w4_events` | 0.5 s | 0.0193 / 0.0077 / 27,603 / 0.21 / 0.95 | 0.0002 / 0.0010 / 4,455 / 0.83 / 0.62 | 0.0003 / 0.0010 / 4,720 / 0.81 / 0.64 | 0.0004 / 0.0010 / 3,965 / 0.86 / 0.57 |
| `w4_events` | 1 s | 0.0696 / 0.0251 / 76,365 / 0.13 / 0.85 | 0.0007 / 0.0027 / 7,051 / 0.83 / 0.49 | 0.0007 / 0.0028 / 6,881 / 0.84 / 0.48 | 0.0009 / 0.0028 / 5,984 / 0.88 / 0.44 |
| `w4_events_pits` | 0.5 s | 0.0487 / 0.0278 / 39,862 / 0.16 / 0.45 | 0.0071 / 0.0102 / 2,537 / 0.74 / 0.13 | 0.0070 / 0.0102 / 2,788 / 0.72 / 0.14 | 0.0085 / 0.0103 / 2,173 / 0.78 / 0.12 |
| `w4_events_pits` | 1 s | 0.1124 / 0.0689 / 110,733 / 0.13 / 0.51 | 0.0139 / 0.0213 / 5,091 / 0.71 / 0.13 | 0.0134 / 0.0212 / 4,936 / 0.72 / 0.13 | 0.0172 / 0.0216 / 4,097 / 0.76 / 0.11 |

- After recalibration, a threshold of 0.5 is a different operating point. Precision is 0.72–0.88 and recall
  0.40–0.64 in distribution.
- The deployed veto works on the raw scale (raw P > 0.5). On that scale it is the high-recall point of the first
  table.

**Open loop (the veto's actual input), `w4_events`, 1 s head.**
- What was compared, on the same (env, step) targets and the same labels:
  - the head along an imagined rollout, which replays the recorded actions and scans as `evaluate.multi_step` and the
    ghost do;
  - the head on the recorded history.
- Windows start at every 5th step that has K valid transitions ahead.

| after K imagined steps | steps | falls | mean P, imagined / recorded | ECE (equal-mass), imagined / recorded | AUROC | steps P > 0.5 | precision | recall |
|---|---:|---:|---|---|---|---|---|---|
| K = 1, the first imagined step | 445,497 | 2,388 | 0.069 / 0.074 | 0.063 / 0.068 | 0.970 / 0.973 | 12,972 / 15,009 | 0.150 / 0.135 | 0.817 / 0.848 |
| K = 50, the end of a 1 s rollout | 396,509 | 2,357 | 0.202 / 0.078 | 0.196 / 0.072 | 0.877 / 0.973 | 63,341 / 14,686 | 0.029 / 0.135 | 0.778 / 0.840 |

- The first imagined step behaves like the recorded state.
- After 1 s of imagination the head is about 2.6 times more inflated, and its ranking is worse.
  - About 4.3 times as many steps exceed 0.5.
  - Only 2.9 % of those steps are followed by a fall.
- The veto takes the maximum of this head over the first imagined second (`ClaudePilot.Risk`, index 2 of the
  per-horizon maxima). So the veto is conservative: it fires much more often than the recorded-state numbers suggest.
- **Caveats:**
  - Replaying the recorded actions is optimistic.
  - A window needs K valid transitions, so no fall happens inside the rollout. A fall can only happen inside the label
    window.

**Figure.** `fall_calibration.png` is 3.3 in wide.
- It shows the reliability curves at 0.5 s and 1 s for the four splits.
- The x axis uses log-spaced bins, 4 per decade. A bin is plotted only if it has at least 20 steps.
- Bins without a fall are drawn as open triangles on the bottom axis.
- The histogram below shows the steps per bin.

## Task 2. Robustness of the bootstrap intervals in experiment 1

The same text is in `task2_bootstrap.md`, which `closed_loop_robustness.py` writes. That run takes 2 s on the CPU and reproduces byte for byte.

Written by `closed_loop_robustness.py` (tile map: `isaac_tile_map.py` → `isaac_events_test_tiles.json`). Survival differences in pp, 95 % percentile CIs, 4000 resamples; Holm over the 8 pre-registered tests within each scheme; `*` = significant after Holm at 0.05.

### Summary

- **Isaac: no Holm conclusion changes** under tile clusters, 2 × 2-tile blocks, or seeds + envs.
  - A cell has 126–171 distinct spawn tiles, with at most 6 envs on one. So the tile clusters barely move the CIs: their width is 0.91–1.05× the original, and 0.90–1.13× for blocks.
  - Seeds + envs widens them 0.96–2.56×. The largest is v2 μ 0.1 vs yoked, where the seeds give +6.9 / -3.6 / -1.6 pp.
  - The one Holm-significant test, v1 μ 0.05 vs none, stays significant under every scheme (Holm p 0.0020 / 0.0040 / 0.0020 / 0.0020 for envs / tiles / blocks / seeds + envs). All three seeds agree: +9.7 [+2.1, +17.4] / +8.9 [+2.1, +15.7] / +10.9 [+2.6, +19.2].
- **Unity: a summary row is a robot slot, not a tile.** Within a seed a slot keeps its tile and draws in every arm and event. The arena and the slot-to-tile order are redrawn for each seed, so the seed average covers three terrain draws. Clustering the slots that share a tile (e mod 36, 36 clusters) gives 0.81–1.06× the width, and no conclusion changes.
  - Seeds + robots (1.12–1.29×) makes the one significant Unity test, v2 μ 0.05 vs none, not significant after Holm: raw p 0.0145, Holm 0.1160, against 0.0160 originally.
  - Its seeds agree in sign: +3.2 [-4.8, +11.1] / +9.4 [+0.8, +18.0] / +9.4 [+0.8, +18.9].
- **The two-level bootstrap is crude with 3 seeds.** Drawing 3 seeds with replacement gives only 10 distinct multisets, and 1/9 of the resamples draw one seed three times, so it is conservative. Its point estimate (mean of the seed means) differs from the original by at most 0.27 pp.
- **Noise floor:** see the last section. It comes from `surprisal-reset` vs `none` on v1, not from `determinism/`, which is an exact repeat (identical).

### Isaac (`experiments/w8_closed_loop/isaac`, events_test, 4095 envs, seeds 0-2)

**Check:** the re-implemented env bootstrap reproduces every Δ, CI, p and Holm p of `summary.json` and `summary_events_test.md` exactly (asserted).

**Tile map.** The runs do not record tiles. Isaac Lab assigns them once at scene creation: column = floor(i / (N / 20)), row = `torch.randint(0, 10, (N,))` on the CUDA generator after `configure_seed(310)`. Falls keep the env on its tile, and the rollout seed is applied after the draw, so env i has the same spawn tile in every seed and arm. The generator's Philox offset at the draw (152) was found on the collector run of the same split (`logs/wm_data/w7_events_test`, 4096 envs, terrain seed 310): it reproduces 4096/4096 recorded t = 0 tiles. The 4095-env draw is the prefix of the 4096 one. Checked on experiment 1's own data: the per-tile walking speed correlates 0.416 with the collector's, against at most 0.306 (mean 0.108) for 1000 random row maps.

The tile is the spawn tile. Robots walk off it during the 20 s episode, so 2 × 2-tile blocks (50 clusters in all) are a coarser check.

| policy | event | vs | envs Δ [CI] | envs p Holm | tiles Δ [CI] | tiles p Holm | 2×2 blocks Δ [CI] | 2×2 blocks p Holm | seeds+envs Δ [CI] | seeds+envs p Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | mu_0.1 | none | +5.8 [+1.6, +10.0] | 0.0665 | +5.8 [+1.5, +10.1] | 0.0595 | +5.8 [+1.2, +10.6] | 0.0960 | +5.7 [+0.2, +11.1] | 0.2850 |
| v1 | mu_0.1 | yoked-hold | +1.2 [-3.1, +5.7] | 1.0000 | +1.2 [-3.2, +5.4] | 1.0000 | +1.2 [-3.2, +5.2] | 1.0000 | +1.2 [-3.7, +6.4] | 1.0000 |
| v1 | mu_0.05 | none | +9.6 [+4.9, +14.4] | 0.0020 * | +9.6 [+4.6, +14.6] | 0.0040 * | +9.6 [+4.7, +14.2] | 0.0020 * | +9.8 [+5.4, +14.4] | 0.0020 * |
| v1 | mu_0.05 | yoked-hold | +5.2 [+0.8, +9.6] | 0.1230 | +5.2 [+0.7, +9.7] | 0.1200 | +5.2 [+1.3, +9.2] | 0.0560 | +5.3 [+0.7, +10.2] | 0.1820 |
| v2 | mu_0.1 | none | -1.2 [-3.5, +1.1] | 1.0000 | -1.2 [-3.6, +1.2] | 1.0000 | -1.2 [-3.6, +1.2] | 1.0000 | -1.3 [-4.3, +1.6] | 1.0000 |
| v2 | mu_0.1 | yoked-hold | +0.6 [-1.5, +2.8] | 1.0000 | +0.6 [-1.4, +2.6] | 1.0000 | +0.6 [-1.5, +2.7] | 1.0000 | +0.6 [-4.4, +6.6] | 1.0000 |
| v2 | mu_0.05 | none | +0.0 [-2.5, +2.4] | 1.0000 | +0.0 [-2.5, +2.6] | 1.0000 | +0.0 [-2.5, +2.4] | 1.0000 | -0.0 [-3.7, +4.4] | 1.0000 |
| v2 | mu_0.05 | yoked-hold | +0.7 [-1.6, +3.1] | 1.0000 | +0.7 [-1.7, +3.0] | 1.0000 | +0.7 [-1.7, +3.2] | 1.0000 | +0.7 [-2.1, +3.9] | 1.0000 |

Envs and clusters per cell (envs alive at the event in every arm, at least one seed):

| policy | event | vs | envs | distinct tiles | max envs per tile | 2×2 blocks |
|---|---|---|---:|---:|---:|---:|
| v1 | mu_0.1 | none | 194 | 126 | 3 | 48 |
| v1 | mu_0.1 | yoked-hold | 194 | 126 | 3 | 48 |
| v1 | mu_0.05 | none | 195 | 132 | 4 | 50 |
| v1 | mu_0.05 | yoked-hold | 195 | 132 | 4 | 50 |
| v2 | mu_0.1 | none | 390 | 171 | 5 | 50 |
| v2 | mu_0.1 | yoked-hold | 390 | 171 | 5 | 50 |
| v2 | mu_0.05 | none | 390 | 170 | 6 | 50 |
| v2 | mu_0.05 | yoked-hold | 390 | 170 | 6 | 50 |

CI width relative to the original: tiles 0.91–1.05, blocks 0.90–1.13, seeds + envs 0.96–2.56.

**Conclusions that change after Holm:** none.

**Per seed** (env bootstrap inside each seed):

| policy | event | vs | seed 0 | seed 1 | seed 2 | signs agree |
|---|---|---|---|---|---|---|
| v1 | mu_0.1 | none | +4.7 [-2.6, +12.0] | +9.9 [+3.1, +17.2] | +2.6 [-5.2, +10.4] | yes |
| v1 | mu_0.1 | yoked-hold | -0.5 [-7.9, +7.3] | +4.2 [-3.1, +11.5] | +0.0 [-7.8, +8.3] | no |
| v1 | mu_0.05 | none | +9.7 [+2.1, +17.4] | +8.9 [+2.1, +15.7] | +10.9 [+2.6, +19.2] | yes |
| v1 | mu_0.05 | yoked-hold | +7.7 [+0.5, +14.9] | +3.7 [-3.7, +11.5] | +4.7 [-3.6, +13.5] | yes |
| v2 | mu_0.1 | none | +0.5 [-2.8, +3.8] | -3.6 [-7.4, +0.5] | -0.8 [-4.7, +3.1] | no |
| v2 | mu_0.1 | yoked-hold | +6.9 [+3.1, +10.8] | -3.6 [-7.2, +0.0] | -1.6 [-5.4, +2.1] | no |
| v2 | mu_0.05 | none | +4.1 [+0.0, +8.2] | -1.8 [-6.4, +2.6] | -2.3 [-6.2, +1.6] | no |
| v2 | mu_0.05 | yoked-hold | +3.1 [-1.0, +7.2] | -0.3 [-4.4, +3.8] | -0.8 [-4.7, +3.1] | no |

### Unity (`experiments/w8_closed_loop/unity`, 128 robots per policy, seeds 0-2)

**Check:** the re-implemented env bootstrap reproduces `summary.json` / `summary_unity_flat_rough.md` exactly (asserted).

**Robots and tiles** (`unity/Assets/Scripts/Editor/ClosedLoopEval.cs`, `UnityEval.TileLayout` / `TileOrder`):
- Every (seed, event, arm) is one headless world, a 6 × 6 arena of 8 m tiles. `TileLayout(6, seed)` draws each tile's type (half flat, the rest random rough at difficulty 0–0.5) from `System.Random(seed)`.
- Robot e of each policy stands on `tiles[TileOrder(36, seed)[e % 36]]`, a shuffle seeded by seed + 7. Its spawn offset, yaw, dynamics, command and push come from `EnvDraw.Sample(seed, e)`.
- Within a seed, robot e is on the same tile in every arm and event. **Across seeds it is not**: the arena and the order are redrawn. So a row of the summary is a robot slot, and its seed average mixes three terrain draws.
- Slots with the same e mod 36 share a tile in every seed (3–4 per policy). They are the cluster used below (36 clusters per cell). With the tile ids, "same tile" across seeds is not defined, so this is the natural cluster.
- Check that the grouping is real: within each seed and policy, the groups explain this share of the event-centred post-event speed (none arm), against random partitions of the same sizes:

| seed | policy | between-group share | null mean | null max | p |
|---|---|---:|---:|---:|---:|
| 0 | v1 | 0.329 | 0.069 | 0.135 | 0.000 |
| 0 | v2 | 0.314 | 0.070 | 0.125 | 0.000 |
| 1 | v1 | 0.303 | 0.069 | 0.123 | 0.000 |
| 1 | v2 | 0.263 | 0.069 | 0.143 | 0.000 |
| 2 | v1 | 0.420 | 0.069 | 0.120 | 0.000 |
| 2 | v2 | 0.302 | 0.070 | 0.124 | 0.000 |

| policy | event | vs | robot slots Δ [CI] | robot slots p Holm | tile groups Δ [CI] | tile groups p Holm | seeds+robots Δ [CI] | seeds+robots p Holm |
|---|---|---|---|---|---|---|---|---|
| v1 | mu_0.1 | none | -3.1 [-8.7, +2.7] | 1.0000 | -3.1 [-9.3, +2.9] | 1.0000 | -2.9 [-9.5, +3.4] | 1.0000 |
| v1 | mu_0.1 | yoked-hold | +1.0 [-4.4, +6.5] | 1.0000 | +1.0 [-4.8, +6.6] | 1.0000 | +1.0 [-5.2, +7.1] | 1.0000 |
| v1 | mu_0.05 | none | +0.8 [-5.2, +6.8] | 1.0000 | +0.8 [-4.4, +5.8] | 1.0000 | +0.8 [-6.3, +7.6] | 1.0000 |
| v1 | mu_0.05 | yoked-hold | -0.3 [-6.0, +6.0] | 1.0000 | -0.3 [-5.6, +5.3] | 1.0000 | -0.3 [-7.3, +6.3] | 1.0000 |
| v2 | mu_0.1 | none | +1.0 [-2.9, +4.9] | 1.0000 | +1.0 [-2.6, +4.9] | 1.0000 | +1.0 [-3.4, +5.8] | 1.0000 |
| v2 | mu_0.1 | yoked-hold | -0.7 [-4.4, +3.0] | 1.0000 | -0.7 [-4.1, +2.7] | 1.0000 | -0.8 [-5.5, +3.4] | 1.0000 |
| v2 | mu_0.05 | none | +7.2 [+2.6, +11.7] | 0.0160 * | +7.2 [+2.6, +11.5] | 0.0160 * | +7.3 [+1.5, +13.3] | 0.1160 |
| v2 | mu_0.05 | yoked-hold | +0.9 [-3.9, +5.5] | 1.0000 | +0.9 [-2.8, +4.8] | 1.0000 | +1.0 [-4.5, +6.3] | 1.0000 |

Robots per cell: 128–128; tile groups per cell: 36–36. CI width relative to the original: tile groups 0.81–1.06, seeds + robots 1.12–1.29.

**Conclusions that change after Holm:** v2 mu_0.05 vs none: two_level not significant (Holm p 0.1160, original 0.0160)

**Per seed:**

| policy | event | vs | seed 0 | seed 1 | seed 2 | signs agree |
|---|---|---|---|---|---|---|
| v1 | mu_0.1 | none | -2.4 [-12.6, +7.9] | -1.6 [-12.5, +9.4] | -4.7 [-16.5, +7.1] | yes |
| v1 | mu_0.1 | yoked-hold | -0.8 [-11.0, +9.4] | +0.0 [-9.4, +9.4] | +3.9 [-5.5, +13.4] | no |
| v1 | mu_0.05 | none | +0.8 [-9.4, +11.0] | +4.7 [-4.7, +14.8] | -3.1 [-14.2, +8.7] | no |
| v1 | mu_0.05 | yoked-hold | -1.6 [-11.8, +8.7] | +3.9 [-5.5, +13.3] | -3.1 [-14.2, +7.9] | no |
| v2 | mu_0.1 | none | -0.8 [-9.5, +7.9] | +0.0 [-5.5, +5.5] | +3.9 [-3.1, +11.0] | no |
| v2 | mu_0.1 | yoked-hold | -3.2 [-10.3, +4.0] | +0.8 [-5.5, +7.8] | +0.0 [-6.3, +6.3] | no |
| v2 | mu_0.05 | none | +3.2 [-4.8, +11.1] | +9.4 [+0.8, +18.0] | +9.4 [+0.8, +18.9] | yes |
| v2 | mu_0.05 | yoked-hold | -1.6 [-11.1, +7.1] | +3.9 [-3.9, +11.7] | +0.8 [-7.9, +8.7] | no |

### GPU-solver noise floor (Isaac)

- **Exact repeat** (`isaac/determinism/runs/ev_none_s0_repeat` vs `runs/ev_none_s0`): 4095 of 4095 rows are identical. Repeating a run with the same scene gives no noise.
- **The ±0.5 pp is not measured in `determinism/`.** It comes from `surprisal-reset` vs `none` on the v1 envs (the history reset is a no-op for v1, but the v2 envs in the same scene move differently, which changes the contact ordering of the GPU solver; `experiments/w8_closed_loop/README.md`, "Cross-env noise floor"):

| seed | v1 envs | fall step differs | distance (whole run / after the event) differs | Δ survival, 7 events pooled (pp) | max \|Δ survival\| in one event (pp) |
|---|---:|---:|---:|---:|---:|
| 0 | 1365 | 21 | 290 / 126 | -0.15 | 0.52 |
| 1 | 1365 | 18 | 310 / 117 | -0.22 | 1.03 |
| 2 | 1365 | 30 | 295 / 129 | +0.07 | 0.52 |

- Per (seed, event) cell of about 194 v1 envs, the net change is at most one env (|Δ| ≤ 0.52 pp) in 20 of 21 cells. The largest is seed 1 mu_0.1: -1.03 pp (2 discordant envs).
- Averaged over the 3 seeds, as the paper's paired differences are: foot_0.05 +0.17, mu_0.05 -0.52, mu_0.1 -0.34, mu_0.3 -0.00, none +0.00, push_0.5 +0.00, push_1.0 +0.00 pp.
- So "about ±0.5 pp for paired differences" holds for the 3-seed averages. It was measured on v1 only, on events_test, 1365 v1 envs per seed.

## Task 3. Numbers the paper quotes

All numbers below come from `quoted_numbers.py` and `quoted_numbers.json`.

**Dynamics training** (`run_info.json`, `history.json`, and the `train_ok` masks recomputed from the recorded
arrays):

| quantity | paper | value | verdict |
|---|---|---|---|
| data | `w4_train_nominal`, 4096 envs × 1500 steps = 6.1 M | 4096 × 1500 = 6,144,000 recorded steps | correct |
| held out | every 23rd env (4 %) | 179 envs, 4.37 % | correct |
| training windows | | 5,859,294 (recomputed from the masks: equal) | |
| validation windows | | 50,000, drawn at random (seed 0) from the 267,758 valid windows of the 179 val envs. The log line reads `train windows 5859294, val 50000` | |
| total iterations | | 114,420 = 20 epochs × 5,721 | |
| passes | | 20.0 per member (19.997). Each of the 5 members draws 1024 windows per iteration, with replacement | |
| learning rate | | AdamW, peak 1e-3, 500 warm-up iterations, cosine to 0. The last update used 1.9e-13, so the final rate is about 0 | |
| weight decay | 1e-5 | 1e-5 | correct (the refit uses 1e-4) |
| best checkpoint | 102,000? | 102,000: the minimum of val NLL + fall BCE, checked every 2,000 iterations (58 validations) | correct |
| wall time | 37 min | 36.97 min (training loop only, data loading not counted) | correct |
| fall-head refit | on `w4_train` (same size), early-stopped on val BCE | `w4_train`, 4096 × 1500. Early stopping on the `pos_weight`-weighted BCE of its val envs (every 23rd), checked every 1,000 iterations with patience 5. Stopped at 7,000; best 2,000. lr 1e-3, batch 1024 per member | correct; say the BCE is weighted |

**Key-event detection within 2 s.** This uses the deployed model and the yaml detector exactly: the rounded per-policy
`m0`, `s0`, `k`, `h`, `spike_z`, the yaml `var_floor`, and `norm` / `joints` / clip 25. The full-precision values of
`w5_surprisal/results.json` give the same alarms everywhere.

| split | paper | value |
|---|---|---|
| `w4_events` (selection) | 0.829 | 0.8290: correct |
| `w7_events_test` (fresh copy) | 0.833 | 0.8328: **correct for the deployed model and detector** |

- `report_A_pipeline_check.json` gives the same 0.8328 because it ran the same model and detector, with identical
  per-policy parameters.
- The 3-seed mean in `w7_acov` is 0.825; it should not be confused with this number.
- Per event on `w7_events_test` (v1 / v2):
  - μ 0.3: 0.287 / 0.057;
  - μ 0.1: 0.933 / 0.813;
  - μ 0.05: 0.944 / 0.936;
  - one foot 0.05: 0.472 / 0.283;
  - push 0.5: 0.964 / 0.990;
  - push 1.0: 1.000 / 0.995;
  - none: 0.005 / 0.000.

**False alarms, Isaac.** These are alarm steps of the combined stream, per 10 min = per 30,000 scored steps, with
exact (Garwood) Poisson 95 % intervals.

| split | policy | alarm steps | scored steps | per 10 min (× target) | 95 % CI | spike / CUSUM-only alarms |
|---|---|---:|---:|---:|---|---|
| `w4_clean` half B (check) | v1 | 21 | 493,600 | **1.276** | [0.790, 1.951] | 10 / 11 |
| `w4_clean` half B (check) | v2 | 20 | 989,477 | **0.606** | [0.370, 0.937] | 11 / 9 |
| `w4_clean` half A (calibration) | v1 | 16 | 493,931 | 0.972 | [0.555, 1.578] | 9 / 7 |
| `w4_clean` half A (calibration) | v2 | 31 | 989,825 | 0.940 | [0.638, 1.334] | 17 / 14 |
| `w4_clean`, both halves | v1 | 37 | 987,531 | 1.124 | [0.791, 1.549] | 19 / 18 |
| `w4_clean`, both halves | v2 | 51 | 1,979,302 | 0.773 | [0.576, 1.016] | 28 / 23 |
| `w6_geo_test` (unseen terrain, deep pits) | v1 | 123 | 987,210 | 3.738 | [3.106, 4.460] | 52 / 71 |
| `w6_geo_test` (unseen terrain, deep pits) | v2 | 98 | 1,977,846 | **1.486** | [1.207, 1.812] | 63 / 35 |

- **1.28× and 0.61× are correct.**
  - The paper could add that v1's half-B rate is not distinguishable from the target: its CI includes 1, and it rests
    on 21 alarms.
  - v1 has a third of the scored steps because of the policy pattern v2, v2, v1.
- **"Full terrain mix."** `w4_clean` is already Isaac's full mix: all 7 tile types of the 10 × 20 grid, difficulty
  0–1. Its pooled rate (both halves) is 1.12× for v1 and 0.77× for v2.
  - Half A is the calibration half, so the pooled rate is not independent of the calibration.
  - If the sentence meant Unity's run on Isaac's terrain (`experiments/unity_wm/calibration_isaac_terrain.md`), its
    raw counts are on the Windows machine (`logs/unity_wm`).
- **"About 1.5 alarms per ten minutes for v2" on `w6_geo_test`: correct, 1.486.**
  - It is the deployed model and detector: this table reproduces `report_A_pipeline_check.json` (v1 3.7378,
    v2 1.4865).
  - v1 is 3.74 (123 alarms).
  - The 3-seed means in `w7_acov` are v1 3.26 and v2 1.62.

**Spike threshold and counting rule.**
- **Spike threshold:** correct. `spike_z` is the 1 − 1/60,000 quantile of the spike statistic. The statistic is the
  max |z| of base_lin_vel x and y. The quantile is taken on the clean half-A scored steps that are not within 50 steps
  before a fall: 16.125 for v1 (492,331 steps) and 16.346 for v2 (987,375 steps). It matches the yaml.
- **Spike share of the budget:** about half, as the paper says. On half A, the spike detector produces 9 of v1's 16
  alarm steps and 17 of v2's 31 (0.55 and 0.52 per 10 min).
- **Combined stream:** the description is correct. The code counts alarm steps of the combined stream:
  - a step is an alarm if it is scored and either the spike is over threshold or the CUSUM statistic g > h;
  - g is reset to 0 after any alarm;
  - a step is scored only from episode step 25 on, and only if the transition from the previous step is valid (both
    after every reset);
  - alarm steps with a fall within the next 50 steps (t … t+49) are excluded from the count.
- **Two details the paper may want:**
  - The denominator counts every scored step, including the pre-fall steps whose alarms are excluded (v1 half B:
    2,550 of 493,600).
  - Steps and onsets are nearly the same. They differ only on v2 `w6_geo_test`, with 98 steps and 96 onsets. CUSUM
    resets after an alarm, so back-to-back alarm steps are rare.
