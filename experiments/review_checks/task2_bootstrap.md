# Task 2: robustness of experiment 1's bootstrap intervals

Written by `closed_loop_robustness.py` (tile map: `isaac_tile_map.py` → `isaac_events_test_tiles.json`). Survival differences in pp, 95 % percentile CIs, 4000 resamples; Holm over the 8 pre-registered tests within each scheme; `*` = significant after Holm at 0.05.

## Summary

- **Isaac: no Holm conclusion changes** under tile clusters, 2 × 2-tile blocks, or seeds + envs.
  - A cell has 126–171 distinct spawn tiles, with at most 6 envs on one. So the tile clusters barely move the CIs: their width is 0.91–1.05× the original, and 0.90–1.13× for blocks.
  - Seeds + envs widens them 0.96–2.56×. The largest is v2 μ 0.1 vs yoked, where the seeds give +6.9 / -3.6 / -1.6 pp.
  - The one Holm-significant test, v1 μ 0.05 vs none, stays significant under every scheme (Holm p 0.0020 / 0.0040 / 0.0020 / 0.0020 for envs / tiles / blocks / seeds + envs). All three seeds agree: +9.7 [+2.1, +17.4] / +8.9 [+2.1, +15.7] / +10.9 [+2.6, +19.2].
- **Unity: a summary row is a robot slot, not a tile.** Within a seed a slot keeps its tile and draws in every arm and event. The arena and the slot-to-tile order are redrawn for each seed, so the seed average covers three terrain draws. Clustering the slots that share a tile (e mod 36, 36 clusters) gives 0.81–1.06× the width, and no conclusion changes.
  - Seeds + robots (1.12–1.29×) makes the one significant Unity test, v2 μ 0.05 vs none, not significant after Holm: raw p 0.0145, Holm 0.1160, against 0.0160 originally.
  - Its seeds agree in sign: +3.2 [-4.8, +11.1] / +9.4 [+0.8, +18.0] / +9.4 [+0.8, +18.9].
- **The two-level bootstrap is crude with 3 seeds.** Drawing 3 seeds with replacement gives only 10 distinct multisets, and 1/9 of the resamples draw one seed three times, so it is conservative. Its point estimate (mean of the seed means) differs from the original by at most 0.27 pp.
- **Noise floor:** see the last section. It comes from `surprisal-reset` vs `none` on v1, not from `determinism/`, which is an exact repeat (identical).

## Isaac (`experiments/w8_closed_loop/isaac`, events_test, 4095 envs, seeds 0-2)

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

## Unity (`experiments/w8_closed_loop/unity`, 128 robots per policy, seeds 0-2)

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

## GPU-solver noise floor (Isaac)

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
