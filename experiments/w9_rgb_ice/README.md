# W9: RGB visible-ice model (front camera → terrain-risk ice input)

**Status (2026-12-13).**
- **Round 1:**
  - Unity data (§14.1–14.5): 41.5k frames, checked against the Linux conventions;
  - training: 33 min on CPU;
  - offline evaluation, the threshold (written to the yaml), ONNX export and the Unity reference.
  - [Results](#results-2026-12-12).
- **Round 1's primary rule (offline):** passes. On held-out appearances, memory BEV F1 at 0.75–1.2 m is 0.378 for `rgb` and 0.084
  for `colour`: +0.294 [+0.214, +0.380].
- **Round 1's weak point:** on held-out appearances the model over-fires on ground. It slows 34 % of the time where the
  privileged flag slows 19 %, though it keeps 97 % of the privileged slowdowns.
- **Round 2** (data §14.8; [results](#round-2-results-2026-12-12)) failed its rule. Its kept-slowdown test had too
  little power, and the model was worse on round 1's renders.
- **Round 3, deployed** (both rounds' training data; [results](#round-3-results-2026-12-12-passes-replaces-round-1)):
  - It passes all four rules on the fresh `r3_test`. False slowdowns are 0.070 vs 0.145, and kept slowdowns are
    −0.016 [−0.039, +0.006] against a −0.05 margin.
  - `go2_rgb_ice.onnx` is now round 3, and yaml `rgb_ice.threshold` is 0.60.
- **Closed loop in Unity (rule 3; [results](#closed-loop-in-unity-rule-3-fails-analysed-2026-12-13)): fails for v1.** On v1's
  falls on ice per 100 m, `rgb` recovers 0.34 of the privileged flag's reduction; the rule needs 0.50. Against
  `colour` it is +0.05 [−0.55, +0.67]. Over all falls `rgb` is v1's worst arm, because of extra falls off ice.
- **Design and sources:** `docs/rgb_model_design.md`. **Spec:** yaml `rgb_ice`.

## Question
Can a small camera model replace the terrain-risk model's privileged visible-ice flag, and keep the slowdown
decisions and fall reductions that the flag gives?
- With the flag, W6's visible-ice fall AUROC is 0.91; without it, 0.75–0.79.
- With the flag, v1's `ice_excess` slowdown cut its ice falls by 32 %.

The model must also beat a colour threshold. Otherwise "vision" here is only colour matching, which is all the
current Unity overlay would need.

## Arms
| arm | ice input of the terrain-risk model |
|---|---|
| B0 `none` | all zero (height only) |
| B1 `privileged` | `KindAt == visible` at each ray hit: the upper bound |
| B2 `colour` | memory of an HSV box fitted on the training split (`ColourThreshold`) |
| `rgb` | memory of TinySeg's P(visible ice) > threshold (`models/rgb_ice/project.py`) |

## Data (Unity, handoff §14.5)
- **Posed frames:** 20 000 train and 2 000 val. The base poses come from Isaac walking statistics (below).
- **Walking episodes** (15 s at 5 Hz): 40 train, 30 val, 120 `test` (new levels, half of the ice hidden), and 120
  `test_appearance` (held-out texture families and light).
- **Ice layout** as `isaac/ice.py` `IceSpec`.

**Pose statistics** (`models/rgb_ice/pose_stats.py` on `w6_geo_train`, `pose_stats.json`). Frames are at least 1 s
from the episode start and from a fall, under a forward command of at least 0.3 m/s:

| policy | frames | base height above terrain (5 / 50 / 95 %) | roll (5 / 50 / 95 %) | pitch (5 / 50 / 95 %) |
|---|---:|---|---|---|
| v1 | 63 572 | 0.197 / 0.371 / 0.404 m | −18.7 / −1.8 / 13.4° | −8.5 / −0.7 / 17.5° |
| v2 | 125 087 | 0.265 / 0.364 / 0.405 m | −9.8 / 0.5 / 11.5° | −18.8 / 0.4 / 15.2° |

The wide tails come from stairs, boxes and pits, where the terrain directly below the base is not the terrain under
the feet, and from slopes, where roll and pitch are measured against the world. They are kept on purpose, for
robustness.

## Decision rule (fixed before any Unity data)
1. **Offline, primary.** On `test_appearance`, the memory BEV F1 at 0.75–1.2 m ahead (the slowdown corridor) for
   `rgb` − `colour`. The 95 % paired bootstrap CI over walking episodes must have a lower bound > 0.
2. **Offline, downstream.** On `test` and `test_appearance`, report the agreement of the deployed slowdown decision with
   `privileged`'s, for `rgb`, `colour` and `none`, with episode-bootstrap CIs. This is descriptive; there is no
   threshold.
3. **Closed loop** (Unity, handoff §14.7, after §12 and §14.6). v1 falls on ice per 100 m: `rgb` must recover at least
   half of `privileged`'s reduction relative to `none`, and beat `colour` with a paired CI over robots. v2 is reported
   but not tested: its ice risk changes only 2–4 × with the flag.
4. **If the closed loop cannot be done in time,** the offline results (1–2) are the result, and the report says so.

The threshold is chosen on `val` only (maximum memory F1 at 0.75–1.2 m), then frozen and written to yaml
`rgb_ice.threshold`.

## Run (after the Unity data is on this machine)
```
PY="env -u PYTHONPATH ~/miniforge3/envs/env_isaaclab/bin/python"
$PY -m models.rgb_ice.train --data logs/rgb_data/train --val logs/rgb_data/val --name w9_rgb       # ~30 min, CPU
$PY -m models.rgb_ice.evaluate --run logs/rgb_ice/<run> --train logs/rgb_data/train --val logs/rgb_data/val \
    --test logs/rgb_data/test logs/rgb_data/test_appearance --out experiments/w9_rgb_ice
$PY export/export_rgb_onnx.py --run logs/rgb_ice/<run> --reference_split logs/rgb_data/test
$PY -m pytest -k rgb -v
```

## Checks done (2026-12-10, CPU only; the GPU was busy with experiment 1)
- **Tests:** `models/rgb_ice/test_rgb_ice.py` (11) and `export/test_rgb_parity.py` (1 run, 3 skipped until a tracked
  model exists). They cover:
  - camera round trip (pixel rays ↔ projection), Unity's vertical FOV of 88.51°;
  - the ground entering the image between 0.73 and 0.77 m ahead at walking height;
  - the half-pixel map reads;
  - window points equal to terrain-risk's `grid_xy`;
  - occlusion and view masks;
  - the memory rules;
  - the split-format round trip;
  - **label pixels agreeing with projected ice points** (more than 95 %; this checks the renderer and the projection
    use one convention);
  - model size (< 50 k parameters);
  - training reducing the loss;
  - colour box and slowdown pieces;
  - untrained ONNX = PyTorch (1e-5).
- **Synthetic end-to-end smoke** (`models/rgb_ice/synthetic.py`). Splits: 600 posed frames + 6 episodes for train,
  100 + 4 for val, and two test splits of 6 episodes each. Then 4 epochs of training (16 s on CPU), evaluate, export,
  reference, and a reference reproduction check.
  - Every stage ran and every metric was produced.
  - The numbers mean nothing: the renderer is a toy and the training was tiny.

## Results (2026-12-12)
### Data (Unity §14.5, made on the Windows machine, copied as `rgb_data.zip` to `logs/rgb_data/`)
| split | posed | walking frames (episodes × 75) | hidden ice | appearance families |
|---|---:|---:|---:|---|
| `train` | 20 000 | 2 213 | 0 | checker, noise, speckle, tiles |
| `val` | 2 000 | 1 516 | 0 | noise, speckle, tiles (walking: tiles only) |
| `test` | 1 000 | 6 736 | 0.5 | training families, new levels |
| `test_appearance` | 1 000 | 6 943 | 0.5 | held out: cells+light, stripes+light |
| `check` | 60 | 75 | 0.5 | noise (the §14.5 pre-check split) |

The manifests record the generator commit `65eaaa4` (Windows; not yet on GitHub when this was written).
Their yaml sha256 is the current yaml with CRLF line endings, so the content is the same.

**Checks** (`models/rgb_ice/check_data.py`, 400 frames per split):
- No missing files. Images are 320 × 180. Label codes are 0 / 1 / 2 only: about 46 % ground, 3–6 % visible ice,
  49 % other (mostly sky).
- **Camera = base × yaml mount** on walking frames: max error 1.3e-5 m and 3e-6°.
- **Labels agree with the projection.** Window points projected with `camera.project` land on label pixels of their
  ice code:

  | window code | label code | overall | 0.75–1.2 m corridor |
  |---|---|---:|---:|
  | visible ice | ice | 95 % | 99 % |
  | ground | ground | 97–99.5 % | 99.7–99.9 % |
  | hidden ice | ground | 99 % | 99.7–100 % |

- **Rendering of hidden ice.** It is not rendered: the trained model fires on it as often as on ground (6.2 vs 6.4 %
  of points above threshold on `test`).
- Sample frames were inspected by eye. The blue non-slippery distractors are labelled ground.

### Training
`python -m models.rgb_ice.train --data logs/rgb_data/train --val logs/rgb_data/val --name w9_rgb`
- Run `logs/rgb_ice/2026-12-12_00-12-09_w9_rgb`: CPU with 8 threads, 30 epochs, 20 824 iterations, 33 min, seed 0.
- Best val pixel ice IoU 0.553 (P 0.69, R 0.73) at iteration 11 798.
- **Threshold:** 0.45, the maximum val memory F1 at 0.75–1.2 m. It is written to yaml `rgb_ice.threshold`.
- Export: `export/models/go2_rgb_ice.onnx` (174 kB), reference `experiments/w3_reference/go2_rgb_ice.json`.
  - `pytest models/rgb_ice export/test_rgb_parity.py`: 16 passed.
  - The reference now computes its projections from the float32 points it stores. Before, one value differed by
    1.2e-6 against the 1e-6 tolerance.

### Offline results (`results.json`, `summary.md`)
**Memory BEV F1 by distance ahead** (TinySeg at 0.45; colour = HSV box fitted on `train`, its train pixel IoU is
0.12):

| band | `test`: rgb | `test`: colour | `test`: rgb AUROC | `test_appearance`: rgb | `test_appearance`: colour | `test_appearance`: rgb AUROC |
|---|---:|---:|---:|---:|---:|---:|
| behind 0.75 m | 0.535 | 0.088 | 0.77 | 0.379 | 0.083 | 0.75 |
| **0.75–1.2 m** | **0.587** | 0.085 | 0.82 | **0.378** | 0.084 | 0.82 |
| 1.2–2.0 m | 0.626 | 0.086 | 0.88 | 0.386 | 0.085 | 0.82 |
| 2.0–3.3 m | 0.495 | 0.079 | 0.78 | 0.378 | 0.081 | 0.76 |

- **Rule 1 (primary): passes.** On `test_appearance`, rgb − colour = **+0.294 [+0.214, +0.380]** (96 episodes). On
  `test` it is +0.502 [+0.425, +0.574].
- **Pixels** (ice IoU / precision / recall):

  | split | rgb | colour |
  |---|---|---|
  | val | 0.553 / 0.69 / 0.73 | |
  | `test` | 0.377 / 0.46 / 0.68 | 0.050 |
  | `test_appearance` | 0.257 / 0.28 / 0.73 | 0.046 |

  Recall holds up. Precision is what falls on new levels and new appearances.
- **Window points** (600 walking frames per split; share above 0.45):

  | split | visible ice | ground | hidden ice |
  |---|---:|---:|---:|
  | `test` | 81 % | 6.4 % | 6.2 % |
  | `test_appearance` | 83 % | 12.2 % | 15.1 % |

**Rule 2 (descriptive): slowdown decisions of the deployed rule** (v1 `ice_excess`, v2 `total`), against
`privileged`:

| split | arm | slowdown rate | agreement | privileged slowdowns kept |
|---|---|---:|---:|---:|
| `test` | privileged | 17.4 % | 1 | 1 |
| | **rgb** | 22.8 % | **0.928** | **94.6 %** |
| | colour | 34.3 % | 0.725 | 69.6 % |
| | none | 10.4 % | 0.928 | 59.0 % |
| `test_appearance` | privileged | 19.4 % | 1 | 1 |
| | **rgb** | 34.2 % | 0.839 | **96.7 %** |
| | colour | 31.0 % | 0.775 | 72.0 % |
| | none | 13.1 % | **0.936** | 67.1 % |

- rgb − colour agreement: +0.202 [+0.122, +0.285] on `test`, and +0.064 [−0.032, +0.157] on `test_appearance`.
- **How to read it.** Slowdowns are a minority, so plain agreement favours never slowing for ice (`none`). The useful
  pair of numbers is the slowdowns kept and the extra slowdowns.
  - rgb keeps nearly all the privileged slowdowns, 95–97 %, where `none` keeps 59–67 %.
  - It adds extra slowdowns: 23 % vs 17 % on training appearances, but 34 % vs 19 % on held-out ones. About 45 % of its
    slowdowns there are ones the privileged flag would not make.

**Per appearance family** (`per_family.py`, `per_family.json`; pixel ice IoU / precision):

| split | family, frame kind | IoU / P |
|---|---|---|
| val | tiles, walking | 0.58 / 0.81 |
| val | speckle, posed | 0.67 / 0.82 |
| `test` | tiles, walking | 0.57 / 0.67 |
| `test` | noise, walking | 0.54 / 0.59 |
| `test` | speckle, walking | 0.22 / 0.28 |
| `test` | checker, walking | 0.31 / 0.50 |
| `test_appearance` | cells+light, walking | 0.26 / 0.28 |
| `test_appearance` | stripes+light, walking | 0.19 / 0.21 |
| `test_appearance` | stripes+light, posed | 0.50 / 0.67 |

The false positives concentrate in some families' walking frames, held-out and training families alike. Val's
walking frames were all `tiles`, so model selection never saw that weakness.

### Conclusion so far
- **The camera model does what the colour box cannot.** It finds the ice in the slowdown corridor (BEV F1 0.38–0.59
  vs 0.08), and it keeps 95–97 % of the privileged flag's slowdowns.
- **Its cost is extra slowdowns under unseen appearances**: 34 % of the time vs 19 %.
- **Rule 3, the closed loop, decides whether that trade is worth it.** It needs Unity §12 (terrain-risk runner) and
  §14.6–14.7.
- **Improvements, untested.** Neither has been tried yet:
  1. more appearance families and walking frames in train and val (val walks were one family);
  2. requiring two observations before a memory cell counts as ice.

## Round 2 (plan and decision rule fixed 2026-12-12, before its data)
**Why.** See round 1's results and the sample sheets: `samples_train.png`, and `samples_test_appearance.png` (round 1's
held-out split, now inspected).
- The false positives come from dark, shadowed ground and from pale sand or whitish ground.
- Some visible ice is barely visible under strong light.
- Training walking frames covered 2 families, and val's walking frames 1 family.

**Data:** `docs/unity_handoff.md` §14.8.
- Wider and dimmer light; pale-matte and dark-glossy hard negatives; a contrast floor for visible ice; walking
  episodes balanced over all training families.
- New splits `r2_train`, `r2_val`, `r2_test_dim` (training families, dim tail) and `r2_test_appearance2` (new held-out
  families `hex`, `planks`, uninspected).
- Per-frame `light` and `ice_contrast` fields.

**Why a new held-out split.** Round 1's `test_appearance` was inspected to design round 2, so it is no longer a clean
test. It stays as a secondary comparison.

**Training (Linux).**
- Two candidates on `r2_train`: **A**, round 1's augmentation; **B**, a stronger photometric augmentation (gamma,
  brightness down to 0.4 ×, colour casts, random shadow polygons).
- One of them is chosen on `r2_val` only: corridor memory F1 at its own val threshold.
- The chosen model gets its threshold from `r2_val`, as in round 1.

**Decision rule.** Round 2 replaces round 1's ONNX and `rgb_ice.threshold` only if all of these hold on
`r2_test_appearance2`. The comparison is round 2 at its threshold vs round 1 at 0.45, paired over walking episodes
with a 95 % bootstrap CI.
1. **False slowdowns** fall: the per-frame rate of the deployed slowdown rule slowing where `privileged` does not.
   Round 2 − round 1: the CI upper bound must be < 0.
2. **Privileged slowdowns kept** do not drop. Round 2 − round 1: the CI lower bound must be > −0.03 (non-inferiority,
   3 points).
3. **Rule 1 still holds:** corridor memory BEV F1, round 2 − colour (the box refit on `r2_train`), CI lower bound > 0.

**Reported, not decisive:**
- the same metrics on `r2_test_dim`, round 1's `test`, and `test_appearance` (secondary, inspected);
- pixel IoU per family;
- results binned by `ice_contrast` and by light;
- memory with a second-observation rule (a cell counts as ice only after two observations above threshold), as an
  offline ablation.

If round 2 fails rule 1 or 2, round 1 stays deployed and the report says so. The closed loop (rule 3 of round 1,
§14.7) runs with whichever model is deployed, on `hex` / `planks`.

## Round 2 data (generated 2026-12-12, handoff §14.8)
Unity generator commit `4bcd9b1` (`BMB/RGB/Round 2/...`); one archive, `rgb_round2.zip` (2.9 GB, not in git; it is a tar
file despite the name, extracted with `tar -xf` into `logs/rgb_data/r2_*`).

| split | frames | walking episodes (counted / started) | families |
|---|---:|---|---|
| `r2_train` | 36 811 | 50 per family (200 / 302) | checker, noise, tiles, speckle |
| `r2_val` | 5 554 | 10 per family (40 / 74) | same |
| `r2_test_dim` | 5 037 | 15 per family (60 / 83), light = dim tail | same |
| `r2_test_appearance2` | 11 198 | 60 per family (120 / 186) | hex, planks |
| `r2_check` | 397 | 1 per family (4 / 6) | same as train |

- Frames include the part of an episode before a fall: a fall or leaving the arena does not count towards the quota (the
  episode is redone with a new level), so the frame counts are above the table's `posed + 75 x episodes`.
- Every episode has its own level and appearance, one walker; the policy alternates v1 / v2 within a family.
- New per-frame fields: `light` {elevation_deg, azimuth_deg, intensity, kelvin, ambient}, `ice_contrast`; manifests add
  `round`, `light_mode`, `episodes_by_family`, `walks_started`, `walks_ended_early`.
- Assumptions to know when reading the data:
  - ice-tinted ground tiles (20 %) are a same-texture patch with a colour from the ice range, labelled ground;
  - the ΔE >= 12 rule uses the texture mean of the ground (plain and tinted), so the per-frame `ice_contrast` is the
    real check (mean over frames with ice: about 15 in `r2_check`, some frames near 0 where little ice is in view).
- `r2_test_appearance2` images were not opened on the Unity side.

## Round 2 results (2026-12-12)
Outputs in `round2/`: `summary.md` and `results.json` (`models.rgb_ice.evaluate` with `--baseline_run`),
`select_*.json` (the candidate choice), and the post-hoc `operating_curve.{py,md,json}`.

### Data checks (`check_data`, all five splits)
- Files complete, 320 × 180. The yaml hash differs only by CRLF, as in round 1.
- Camera = base × mount within 1.3e-5 m and 3e-6°.
- Window vs label: visible ice → ice 95–96 % (97.5–99.4 % at 0.75–1.2 m), hidden ice → ground 99.5–100 %, ground →
  ground 98 %.
- Light (one draw per level), as §14.8 asks:
  - `r2_train`: 293 draws, elevation 5–80° (26 % ≤ 20°), intensity 0.25–1.49 (26 % ≤ 0.5), 2700–9000 K;
  - every `r2_test_dim` draw is in the dim tail.
- `ice_contrast` on frames with ice: median 13.7 (`r2_train`) and 14.0 (`r2_test_appearance2`); 19 % of frames are
  below 5.
- Walking episodes with frames:
  - train 243: 200 full, 43 ending in a fall or an exit;
  - val 53; test_dim 70;
  - test_appearance2 148 (hex 77, planks 71);
  - about half are v1.

### Training and selection
Both candidates trained on the GPU (8–9.5 min each; round 1 trained on the CPU) with round 1's settings: 30 epochs,
batch 32, lr 2e-3, seed 0.

| candidate | run | best val pixel ice IoU | val threshold | val corridor memory F1 |
|---|---|---:|---:|---:|
| **A** (round 1's augmentation) | `logs/rgb_ice/2026-12-12_19-13-31_w9_rgb_r2_A` | 0.475 | 0.50 | **0.623** |
| B (stronger augmentation) | `logs/rgb_ice/2026-12-12_19-21-57_w9_rgb_r2_B` | 0.462 | 0.56 | 0.591 |

A is chosen. The stronger augmentation did not help on `r2_val`.

### Decision (`r2_test_appearance2`, 148 episodes; round 2 = A at 0.50, round 1 at 0.45)
| rule | round 2 | round 1 | difference [95 % CI] | holds |
|---|---:|---:|---|---|
| 1. false-slowdown rate falls (CI upper < 0) | 0.060 | 0.120 | −0.060 [−0.087, −0.034] | yes |
| 2. privileged slowdowns kept (CI lower > −0.03) | 0.905 | 0.917 | −0.012 [−0.065, +0.038] | **no** |
| 3. corridor memory F1, round 2 − colour (CI lower > 0) | 0.586 | | +0.441 [+0.376, +0.503] | yes |

**Round 2 fails rule 2, so round 1 stays deployed.** The yaml threshold (0.45) and `go2_rgb_ice.onnx` are unchanged.

### All splits (reported, not decisive)
| split | false slowdowns, r2 / r1 | privileged kept, r2 / r1 | pixel ice IoU, r2 / r1 | corridor memory F1, r2 / r1 / colour | rules 1 / 2 / 3 |
|---|---|---|---|---|---|
| `r2_test_appearance2` | 0.060 / 0.120 | 0.905 / 0.917 | 0.433 / 0.337 | 0.586 / 0.486 / 0.145 | yes / no / yes |
| `r2_test_dim` | 0.053 / 0.107 | 0.948 / 0.952 | 0.412 / 0.265 | 0.530 / 0.410 / 0.074 | yes / yes / yes |
| `test` (round 1's families and light) | 0.096 / 0.063 | 0.910 / 0.946 | 0.247 / 0.377 | 0.404 / 0.587 / 0.203 | no / no / yes |
| `test_appearance` (round 1's, inspected) | 0.055 / 0.154 | 0.918 / 0.967 | 0.359 / 0.257 | 0.522 / 0.378 / 0.070 | yes / no / yes |

On `r2_test_appearance2`:
- **Light.** Round 1's false slowdowns are 0.088 in dim light and 0.161 in normal light; round 2's are 0.057 and 0.063.
- **Contrast.** Round 2's pixel IoU is higher in every `ice_contrast` bin: 0.40 vs 0.32 below 5, 0.54 vs 0.47 at 25 and
  above.
- **Families.** Walking-frame pixel IoU: hex 0.446 vs 0.357, planks 0.444 vs 0.335.
- **Second-observation memory** (ablation, all four splits): corridor F1 changes by −0.008 to +0.015, false slowdowns
  by −0.016 to −0.005, privileged kept by −0.015 to +0.003. No clear gain, so it is not pursued.

### Post-hoc, after the decision: threshold sweep (`round2/operating_curve.md`)
Both models are swept over thresholds 0.2–0.8 on the same walking frames.
- **On round-2 data, round 2 is better at every threshold.** It keeps about as many privileged slowdowns with about
  half the false slowdowns.
  - On `r2_test_appearance2`, at the same threshold of 0.45: kept 0.922 vs 0.917, false 0.067 vs 0.120.
  - Paired, false slowdowns −0.053 [−0.080, −0.027] and kept +0.004 [−0.042, +0.051].
- **So rule 2 failed for lack of power, not because of an effect.**
  - With 148 episodes the CI of the kept difference is about ±4.5 points, wider than the 3-point margin. Even a model
    with an equal kept rate fails it.
  - The margin should have been sized from round 1's episode variance; that was a design error in the rule.
- **On round 1's `test`, round 2 is worse at every threshold.**
  - False slowdowns are 0.099 vs 0.063 at 0.45, and speckle walking pixel IoU is 0.108 vs 0.218.
  - Round 2 never saw round 1's rendering (light, ice materials, no contrast floor), and it does not cover it.
- **On `test_appearance`, round 2 trades.** It has fewer false slowdowns but keeps 3–6 points fewer slowdowns at every
  threshold.

### Conclusion
- **Round 1 stays deployed, per the rule.**
- **On its own distribution, round 2 is the better model.** False slowdowns halve on the new held-out families and in
  dim light, at about the same kept rate.
- **But round 2 loses round 1's distribution.** Neither model covers both.
- **A round 3 would need** (its rule fixed before its data):
  1. one model trained on both rounds (`train` + `r2_train`, selected on `val` + `r2_val`);
  2. a fresh held-out split, because `r2_test_appearance2` has now made a decision;
  3. rule 2 sized from round 2's episode variance: about 400 walking episodes for a 3-point margin, or a 5-point margin
     at about 150 episodes.

## Round 3 (plan and decision rule fixed 2026-12-12, before its test data)
**Why.** Round 2 is better on round-2 renders and worse on round 1's, and its rule-2 test was too small to decide.
Round 3 trains **one model on both rounds' training data**. Its test split is new, larger, and covers both rendering
styles.

**Data:** `docs/unity_handoff.md` §14.9.
- `r3_test`: new held-out families `bricks` and `marble`, 1 000 posed frames and 400 walking episodes. Half are
  rendered in round 1's style and half in round 2's (per-frame `style`). It stays uninspected.
- No new training data.

**Training (Linux).** There is no candidate selection.
- One TinySeg on `train` + `r2_train`: augmentation A, seed 0, 30 epochs, batch 32, lr 2e-3.
- The checkpoint is chosen by pixel ice IoU on `val` + `r2_val`.
- The threshold is the maximum corridor memory F1 on the pooled walking frames of `val` + `r2_val`.

**Decision rule.** Round 3 replaces round 1's ONNX and `rgb_ice.threshold` only if all of these hold on `r3_test`.
The comparison is round 3 at its threshold vs round 1 at 0.45, paired over walking episodes, with a 95 % bootstrap CI.
1. **False slowdowns fall:** round 3 − round 1, CI upper bound < 0.
2. **Privileged slowdowns kept** are non-inferior: round 3 − round 1, CI lower bound > −0.05.
   - Round 2's episode variance (SD 0.026 at 148 episodes) puts the expected CI half-width at about 0.031 with 400
     episodes.
   - So a model that keeps as many slowdowns as round 1 passes. Round 2's 3-point margin with 148 episodes could not be
     passed (round 2 results).
3. **Better than the colour box:** corridor memory BEV F1, round 3 − colour (the box refit on `train` + `r2_train`), CI
   lower bound > 0.
4. **Both styles:** within each style half (`r1`, `r2`), by point estimate:
   - round 3's false-slowdown rate is not above round 1's;
   - its kept rate is not more than 0.05 below round 1's.

**Reported, not decisive:**
- the same metrics on the earlier, already-used splits (`r2_test_appearance2`, `r2_test_dim`, `test`,
  `test_appearance`);
- round 2's model on `r3_test`;
- results by family, contrast and light.

If round 3 fails, round 1 stays deployed and the report says so. This is the last RGB round before the Unity runtime
(§14.6–14.7).

### Round 3 training (2026-12-12) and the earlier splits (reported only)
- **Run:** `logs/rgb_ice/2026-12-12_20-17-16_w9_rgb_r3` (GPU, 13 min, 59k frames).
  - Best pooled-val pixel ice IoU 0.545, at iteration 47 944.
  - Pooled-val threshold **0.60** (val corridor memory F1 0.684).
- **Outputs:** `round3/earlier_splits/` (`summary.md`, `results.json`). Round 1 at 0.45 is the baseline; round 2 at
  0.50 is reported. The colour box is refit on `train` + `r2_train`.
- **None of these splits decides round 3.** They have all been used before; `r3_test` decides.

| split | false slowdowns r3 / r1 / r2 | privileged kept r3 / r1 / r2 | corridor memory F1 r3 / r1 / r2 | kept r3 − r1 [95 % CI] |
|---|---|---|---|---|
| `r2_test_appearance2` | 0.054 / 0.120 / 0.060 | 0.934 / 0.917 / 0.905 | 0.610 / 0.486 / 0.586 | +0.017 [−0.028, +0.061] |
| `r2_test_dim` | 0.045 / 0.107 / 0.053 | 0.950 / 0.952 / 0.948 | 0.565 / 0.410 / 0.530 | −0.002 [−0.023, +0.023] |
| `test` (round 1's) | 0.014 / 0.063 / 0.096 | 0.916 / 0.946 / 0.910 | 0.678 / 0.587 / 0.404 | −0.031 [−0.079, +0.001] |
| `test_appearance` (round 1's) | 0.042 / 0.154 / 0.055 | 0.941 / 0.967 / 0.918 | 0.544 / 0.378 / 0.522 | −0.026 [−0.049, −0.007] |

- **Both rounds' data removes round 2's regression.** Round 3 has the best corridor F1 and the fewest false slowdowns
  on every split. On round 1's own `test`, false slowdowns are 0.014 vs 0.063.
- **The cost is kept slowdowns on round 1's splits:** 2.6–3.1 points fewer.
- **Still open:** the decision on `r3_test` (§14.9).

## Round 3 results (2026-12-12): passes, replaces round 1
**Data.** `r3_test` (handoff §14.9, generator `66db35f`) arrived as `rgb_round3.tar`.
- Its file times are about 7 h in the future (a Windows clock / time-zone offset), so `frames.jsonl` was `touch`ed to keep
  the image cache valid.
- `check_data` (numbers only; no `r3_test` image was opened):
  - 34 896 frames, 486 walking episodes: 400 full, 100 per family × style, plus 86 that end in a fall.
  - No episode mixes styles.
  - Window vs label: visible → ice 96 % (99 % at 0.75–1.2 m), hidden → ground 99.5 %.
  - The `r1` half has round 1's training light (elevation 21–80°, intensity 0.60–1.50, 4000–7500 K); the `r2` half has
    round 2's wide range.
  - One frame that is almost all ice has `ice_contrast` −1, because no ground pixel is near its ice.

**Decision** (`round3/summary.md`, `results.json`). Round 3 at 0.60 vs round 1 at 0.45, 486 episodes.

| rule | round 3 | round 1 | difference [95 % CI] | holds |
|---|---:|---:|---|---|
| 1. false-slowdown rate falls (CI upper < 0) | 0.070 | 0.145 | −0.075 [−0.091, −0.057] | yes |
| 2. privileged slowdowns kept (CI lower > −0.05) | 0.918 | 0.934 | −0.016 [−0.039, +0.006] | yes |
| 3. corridor memory F1, round 3 − colour (CI lower > 0) | 0.571 | | +0.472 [+0.437, +0.508] | yes |
| 4. per style, point estimates: `r1` false 0.073 vs 0.154, kept 0.920 vs 0.950; `r2` false 0.067 vs 0.135, kept 0.916 vs 0.917 | | | | yes |

**All four hold, so round 3 replaces round 1:**
- `export/models/go2_rgb_ice.onnx` is now the round-3 run, iteration 47 944;
- yaml `rgb_ice.threshold` is 0.60;
- the Unity reference `experiments/w3_reference/go2_rgb_ice.json` is regenerated (its fixed reference threshold stays
  0.5);
- the parity tests pass.

**Reported** (round 2 at 0.50 for reference):
- Corridor memory F1: 0.571 for round 3, 0.416 for round 1, 0.558 for round 2.
- Pixel ice IoU: 0.391 / 0.288 / 0.404.
- Slowdown rate: round 3 0.238, round 1 0.315, round 2 0.229; privileged 0.183.
- Dim light: false slowdowns 0.061 vs 0.103 for round 1; kept 0.883 vs 0.872.
- Second-observation memory (ablation): corridor F1 0.590 vs 0.571, false 0.048 vs 0.070, kept 0.908 vs 0.918. This
  is the first split where it helps a little. Not deployed, because it was not part of the rule.

**What the three rounds show.**
- Round 2's data fixed round 1's false positives on the looks it covered but lost round 1's.
- Training on both keeps both: round 3 halves round 1's false slowdowns on new families in both rendering styles, and
  keeps the slowdowns within 2 points.
- The closed loop (rule 3 of round 1, §14.6–14.7) ran with round 3's model and fails; see the next section.

## Closed loop in Unity: rule 3 fails (analysed 2026-12-13)
**Run (Windows):** `BMB/Eval/RGB ice`, 12 runs = 4 arms × seeds 0-2. Each arm has 324 v1 and 324 v2 robots on 18 levels.
The levels use the held-out families `hex` / `planks`, and half the ice is hidden. Protocol:
`closed_loop/unity/README.md`.

**Analysis (Linux):**
- `closed_loop/rule3.py` writes `closed_loop/unity/rule3.md` / `.json`. The bootstrap is paired over robots
  (seed, env), 4000 resamples, with a level-cluster bootstrap as a check.
- `isaac/closed_loop_summary.py` writes the generic table to `closed_loop/unity/summary_unity_ice.md`. It now treats a
  terrain whose only event is `none` as a rate terrain; experiment 1's summaries reproduce byte for byte.
- How the rule is read:
  - "falls on ice" = visible + hidden (a foot on that kind of ice in the second before the fall);
  - "half" is a point estimate;
  - "beat colour" needs the CI upper end < 0.

**v1, falls on ice per 100 m (the rule's metric):**

| arm | falls | per 100 m | vs none [95 % CI over robots] |
|---|---:|---:|---|
| none | 59 | 1.87 | |
| privileged | 31 | 1.15 | −0.73 [−1.33, −0.11] |
| rgb | 42 | 1.63 | −0.25 [−0.88, +0.39] |
| colour | 48 | 1.58 | −0.30 [−0.85, +0.24] |

- `rgb` recovers 0.34 of `privileged`'s reduction. The rule needs 0.50: **not met**.
- `rgb` − `colour` = +0.05 [−0.55, +0.67]. The rule needs the CI upper end below 0: **not met**.
- **Rule 3 fails.** The camera model does not replace the privileged flag in v1's closed loop.
- The test had enough power to see the flag itself work: in Unity the privileged flag cuts v1's ice falls by 39 %, and
  the CI excludes 0.
- The level-cluster CIs agree.

**Reported, not part of the rule:**
- **v1, all falls:** `rgb` is the worst arm. Its rate is 4.22 per 100 m, against 3.59 for `none`, 3.07 for
  `privileged` and 3.28 for `colour`.
  - `rgb` − `colour` is +0.94 [+0.00, +1.87] per 100 m.
  - `rgb` − `privileged` is +1.15 [+0.29, +2.04].
  - The extra falls happen off ice: 2.59 per 100 m with no ice under the feet, against 1.71 for `none` and `colour`.
  - `rgb` holds v1 in the cautious gait 31.6 % of the time; `privileged` does so 22.1 % of the time.
  - Offline, round 3 slowed 0.238 of the time against 0.183 for the flag. W6 showed that v1 falls more when it is
    slowed on geometry.
  - Over-slowing is therefore a likely cause of the extra off-ice falls, but it was not tested here.
- **v2, all falls:**
  - `privileged` −0.60 [−1.11, −0.10];
  - `rgb` −0.40 [−0.93, +0.12], about two thirds of the flag's effect;
  - `rgb` − `colour` −0.26 [−0.81, +0.23].
  - On ice alone, `rgb` recovers only 0.17 of the flag's effect, but there are few falls (18 / 8 / 16 / 13).
- **Why `rgb` prevents fewer ice falls than the flag while slowing more** is not known. Neither of these hypotheses
  was tested:
  - the memory only holds cells the camera has seen;
  - the slowdowns may come at different times.

**Consequences:**
- The offline rules (round 3) pass, and the closed-loop rule fails. The report states both.
- Rule 3 is decided on these 12 runs. Extra seeds would be reported only; they would not reopen the test.
- Whether the game uses the camera as the slowdown's ice source is the user's call. The recommendation is to keep the
  privileged map as the default for the slowdown. The RGB path can stay as a visible option (HUD, camera mode); it
  must not be presented as a safety gain.
