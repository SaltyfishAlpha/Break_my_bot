# RGB ice, closed loop in Unity (docs/unity_handoff.md §14.7; rule 3 of `experiments/w9_rgb_ice/README.md`)

Run: `BMB/Eval/RGB ice` (`unity/Assets/Scripts/Editor/RgbIceEval.cs`), 2026-12-13, Unity 6000.3.8f1, PGS solver.
Git of the code: `b77af4a` (unity-game). **Complete: 12 of 12 runs** (4 arms × seeds 0-2), no interruption.

**Formal analysis (Linux, 2026-12-13): `rule3.md` (`../rule3.py`). Rule 3 fails for v1.** On falls on ice, `rgb` recovers
0.34 of the privileged reduction (the rule needs 0.50), and `rgb` − `colour` is +0.05 [−0.55, +0.67]. The quick bootstrap below
used all falls; the rule's metric is falls on ice.

## What was run
- **Terrain-risk slowdown** (§12.2, yaml `terrain_risk.slowdown`) on every robot: every 0.2 s cast the 47 × 37 window, build the ice channel
  from the arm's source, run `go2_terrain_risk.onnx` (twice for v1's `ice_excess`), take the max risk over the corridor of the robot's own
  command and, above the policy's threshold (v1 0.00799, v2 0.0125), hold the cautious gait for 1 s.
- **Arms** (the ice channel source):
  - `none`: all zeros, so the slowdown sees geometry only (for v1, whose trigger is `ice_excess`, this is never slowing);
  - `privileged`: 1 where the ray hits visible ice (the level's own ice map);
  - `rgb`: front camera → `go2_rgb_ice.onnx` (round 3, threshold 0.60) → projection and memory (`RgbIceSensor`);
  - `colour`: the same pipeline with the HSV box of `experiments/w9_rgb_ice/results.json` instead of the model (memory P > 0.5).
- **Levels:** 6 × 6 IsaacTiles (`IsaacTiles.V2Mix`, difficulty 0-1), per tile no ice with probability 0.2 else Poisson(6) rectangles
  (side 0.4-2.5 m, μ × 0.1), **half of the ice hidden**, round-2 hard negatives; appearance = round 2's style (`Apply2`, wide light) with the
  held-out families `hex` and `planks`, alternating by level. 6 levels per seed.
- **Robots:** 36 per level (one per tile), 216 per seed; even env = v1, odd = v2 (108 per policy per seed, **324 per policy and arm over the
  3 seeds**). One command per episode (vx U(0.3, 1.0), vy U(-0.2, 0.2), heading mode, |wz| ≤ 0.5), 1000 policy steps (20 s),
  payload / COM / gains / spawn as `UnityEval.EnvDraw` seeded by (seed, env): **paired across arms** (same level, tile and draws).
- **Falls:** base contact. A fall resets the robot to its spawn and the run goes on, so falls per 100 m is comparable to Isaac's. A fall is
  attributed to visible / hidden ice if a foot was on it within the last second (the more recent kind wins, visible on a tie; Isaac's rule).
- Output (`runs/unity_ice_<arm>_s<seed>/`): `per_env.csv` (columns of `isaac/closed_loop_summary.py`; `mode` = arm, `terrain` = `unity_ice`,
  `event` = none) and `args.json` (risk updates and triggers of the run). `timing/` is a one-level timing run (rgb, seed 0).
- Summary (Linux): `python isaac/closed_loop_summary.py experiments/w9_rgb_ice/closed_loop/unity`.

## Descriptive results (all seeds pooled; falls per 100 m = falls / distance)
| policy | arm | falls | distance (m) | falls / 100 m | falls on visible / hidden ice | cautious steps |
|---|---|---:|---:|---:|---:|---:|
| v1 | none | 113 | 3151 | 3.59 | 33 / 26 | 0.0 % |
| v1 | privileged | 83 | 2705 | 3.07 | 17 / 14 | 22.1 % |
| v1 | rgb | 109 | 2583 | 4.22 | 24 / 18 | 31.6 % |
| v1 | colour | 100 | 3045 | 3.28 | 28 / 20 | 5.3 % |
| v2 | none | 50 | 2771 | 1.80 | 11 / 7 | 27.4 % |
| v2 | privileged | 33 | 2746 | 1.20 | 4 / 4 | 31.7 % |
| v2 | rgb | 38 | 2713 | 1.40 | 9 / 7 | 32.5 % |
| v2 | colour | 46 | 2763 | 1.66 | 8 / 5 | 28.8 % |

Share of slowdown updates that triggered: none 11.8 %, privileged 23.8 %, rgb 26.8 %, colour 14.6 % (v1 and v2 pooled).

Paired bootstrap over robots, 4000 resamples, difference in falls per 100 m (95 % interval). This is a quick check, not the pre-registered
analysis; the Linux summary replaces it.

| policy | comparison | difference |
|---|---|---|
| v1 | privileged − none | −0.52 [−1.28, +0.29] |
| v1 | rgb − none | +0.63 [−0.29, +1.57] |
| v1 | colour − none | −0.30 [−1.01, +0.39] |
| v1 | rgb − colour | +0.94 [+0.03, +1.90] |
| v1 | rgb − privileged | +1.15 [+0.30, +2.03] |
| v2 | privileged − none | −0.60 [−1.13, −0.09] |
| v2 | rgb − none | −0.40 [−0.93, +0.12] |
| v2 | rgb − colour | −0.26 [−0.79, +0.24] |

## Reading (descriptive; the decision belongs to the Linux analysis)
- **Rule 3 for v1 is not met on these numbers.** `rgb` has to recover at least half of `privileged`'s reduction relative to `none` and beat
  `colour`. Here `privileged` lowers v1's falls per 100 m by 0.52 (not significant at 324 robots), `rgb` raises them by 0.63, and `rgb` is
  worse than `colour` (+0.94, interval just above 0) and than `privileged`.
- **A likely cause:** `rgb` slows far more than `privileged` (31.6 % vs 22.1 % of v1's steps), which fits the offline finding that the model
  fires on some ground it should not. W6 showed that v1 falls more when slowed on geometry, and v1's trigger (`ice_excess`) turns every
  false visible-ice cell into a slowdown. This is a hypothesis; it was not tested here.
- **v2** gains from the privileged flag (−0.60, interval below 0) and `rgb` recovers about two thirds of it (−0.40, interval includes 0).
  v2 is reported only, as the rule says.
- **Power:** v1 had 83-113 falls per arm. The privileged effect itself is not significant, so every "not met" above is also "not shown either
  way". More robots (more seeds with `BMB/Eval/RGB ice`, which skips finished runs) would narrow the intervals.
- Differences from Isaac's protocol: a level holds one appearance (Isaac's ice terrain has none); `none` is the ice-off slowdown, not the
  absence of the slowdown (identical for v1, whose trigger is `ice_excess`); Unity's gait and friction differ (`experiments/w3_unity`).
