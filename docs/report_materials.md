# Report materials: outline, numbers, figures

Working file for the course paper (target 5-6 pages plus references; template: course Overleaf, not yet in the repo).
Every number below is copied from the experiment README named next to it. Status 2026-12-13: all experiments on the
Unity side are done except the ones listed under "Not run" in CLAUDE.md; what is left is the report, the demo video and the README.

Writing rules from the assignment: "we" or impersonal voice, never "I" / "me" / "my", no "you" for the reader.

## Thesis (one paragraph the paper must defend)
A locomotion policy that is robust to physics changes is not enough for an interactive game: the system must also
*know* when the world stopped behaving as expected. We build a learned world model that runs beside the policy, flags
physics changes (surprisal + CUSUM), predicts falls, and imagines the next 0.5 s; we verify the whole stack in a second
physics engine; and we test honestly whether acting on the alarm helps. Main finding: detection works and transfers,
but the simple response (cautious gait) is a weak lever in Isaac and its value depends on the policy and the engine.

## Page budget and outline
| # | Section | Pages | Main claim | Evidence (file) |
|---|---|---:|---|---|
| 1 | Introduction | 0.75 | Game + robustness need a robot that notices change; contributions list | README.md, CLAUDE.md |
| 2 | Related work | 0.5 | World models, surprise/anomaly detection, RMA-style adaptation, sim-to-sim, LLM pilots | `experiments/claude_pilot/README.md` ("How it relates") + own reading; **citations still to be collected** |
| 3 | System | 1.0 | Isaac Lab -> ONNX -> Unity; one yaml; layered parity tests | `docs/unity_handoff.md`, `experiments/w3_unity/`, `experiments/unity_wm/` |
| 4 | World model, surprisal, terrain risk | 1.25 | Ensemble predicts, calibrates, detects | `experiments/w5_surprisal/`, `w6_*` |
| 4.4 | RGB visible-ice model | 0.25 | Offline passes, closed loop fails for v1 | `experiments/w9_rgb_ice/` |
| 5 | Experiments | 1.5 | Exp 1 closed loop, Exp 2 foresight, Exp 3 transfer | below |
| 6 | Game and LLM pilot | 0.5 | World model as the pilot's safety layer | `experiments/claude_pilot/` |
| 7 | Discussion, limits | 0.5 | Negative results are results | below |
| 8 | Conclusion | 0.25 | | |

Tell which parts are the author's own: the paper may "focus more heavily on the parts you personally developed", so
decide which of Sections 3, 4, 5, 6 get the most space (open question for the author).

## Section 3: system facts
- Robot: Unitree Go2, same URDF in both engines. Physics 200 Hz, policy 50 Hz (decimation 4).
- Single source of truth `configs/robot_interface.yaml` (obs order, action scale, PD gains, dt). Isaac tasks inject it,
  Unity reads it.
- v1 = stock Isaac Lab rough PPO (235-d obs). v2 = teacher-student: teacher PPO sees privileged state (friction,
  payload, COM, motor gains, contact forces); student distilled DAgger-style onto standard obs + 0.5 s proprioceptive
  history (25 steps), 1360-d input. Training: friction curriculum to mu 0.05, mid-episode friction changes, pushes,
  pits under a deceptive height scan.
- Parity verification chain (`unity_handoff.md` §8, `experiments/w3_unity/`): ONNX <= 2.2e-6, obs <= 3.6e-7, kinematics
  <= 0.006 mm. World model (`experiments/unity_wm/`): ONNX 7.6e-6, wm_in 2.4e-7, surprisal 3e-7, identical alarms.
- Unity runs ONNX through Inference Engine on CPU: world model 0.83 ms per call.
- Unity physics: PGS 4/1 iterations; Isaac uses TGS 4/0. Switching to TGS changed success by -14 to +12 points with no
  consistent sign (mean +1.6 v1, -1.4 v2): the solver is not the cause of the gap (`unity_eval`).

## Section 4: world model
Model: ensemble of 5 Gaussian MLPs (3 x 512, 4.3M params). Input: 6-frame history, action, height scan. Output: mean
and variance of next-state change, base displacement, P(fall) within 0.2/0.5/1 s. Loss: 1-step NLL + 5-step open-loop
rollout loss + fall BCE. **Dynamics trained on normal physics only** so ice and pushes stay surprising; the fall head is
refit on the full randomization.

One-step (`w5_surprisal` §1): base_lin_vel RMSE 0.0143 vs 0.0320 for "state stays"; joint_pos 0.0099 vs 0.0628.
Residuals peaked/heavy-tailed (z std about 0.9; 1-sigma coverage 79-85 %). On ice (mu < 0.3) z std 1.59 (by design).

Open-loop (ghost): base xy error 0.4 cm at 10 steps, 2.4 cm at 25 (0.5 s), 10.7 cm at 50 (1 s; 18 % of distance).
Unity 0.5 s ghost: 0.3 cm base error while the robot moved 22 cm (`unity_wm`).

Fall prediction (`w5_surprisal` §3), AUROC model vs tilt baseline: h=0.5 s 0.997 vs 0.947; h=1 s 0.972 vs 0.900
(full-randomization val); events 0.997/0.955; out-of-distribution deep pits 0.888/0.770. At 1 % false positives, 99-100 %
of falls flagged beforehand, median lead 43-50 steps (50 = horizon cap); deep hidden pits 61 %.

Surprisal + CUSUM (`w5_surprisal` §4): two detectors (spike for pushes, CUSUM for persistent change), shared budget of
1 false alarm per 30 000 scored steps (10 min). 64-config grid, threshold set on clean half A, checked on half B.
Chosen: norm statistic, joint weights, clip 25, k=1; h 33.3 (v1), 68.2 (v2). Detection <= 2 s:

| event | v1 | v2 |
|---|---:|---:|
| none (control) | 0.0 % | 0.0 % |
| all feet mu 0.3 | 22.7 % | 4.4 % |
| all feet mu 0.1 | 90.3 % | 80.7 % |
| all feet mu 0.05 | 96.4 % | 95.9 % |
| one foot mu 0.05 | 48.2 % | 20.9 % |
| push 0.5 m/s | 97.4 % | 99.2 % |
| push 1.0 m/s | 100 % | 100 % |

Pit alarms: deceived scan 0.24 / 0.17 alarms/s (v1/v2) vs truthful 0.05 / 0.02.

Ablation (key design argument): dynamics trained with ice in the data: mu 0.1 detection v1 3.6 %, v2 0.5 %;
key-event mean 0.42 vs 0.83 deployed. A model that has learned ice is not surprised by it.

Terrain risk (`w6_terrain_risk`, `w6_ice_risk`; ~30k-param fully convolutional net, 17x17 receptive field, 1.6 m):
AUROC 0.906 on unseen terrain vs 0.84 geometric rules vs 0.98 world-model fall head (which sees robot state). With the
visible-ice flag: 0.91 vs 0.75-0.79 without it. Closed-loop risk slowdown: v2 falls per 100 m -36 to -46 % (height only)
for 14-24 % less speed; random slowdown did not help. On ice terrain v2 -32 to -33 %.

### 4.4 RGB visible-ice model (W9; `experiments/w9_rgb_ice/`, design `docs/rgb_model_design.md`)
TinySeg (42k params) segments visible ice in the Go2 front camera (320 x 180, 120 deg). Its output replaces
terrain-risk's privileged visible-ice flag (AUROC 0.91 with the flag, 0.75-0.79 without). Training data come from Unity
(procedural appearances, light, hard negatives); the decision rules were fixed before each round.
- **Round 1** (41.5k frames): offline rule passes (corridor memory F1 0.378 vs 0.084 for an HSV colour box, +0.294
  [+0.214, +0.380]), but it over-fires on unseen appearances (slows 34 % of the time vs 19 % privileged).
- **Round 2** (new light range, hard negatives, hex / planks held out): fails its pre-registered rule (false slowdowns
  0.060 vs 0.120, but non-inferiority on kept slowdowns not shown; too little power). Round 1 stays deployed.
- **Round 3** (both rounds' data, threshold 0.60, deployed as `go2_rgb_ice.onnx`): passes all four rules on fresh
  `bricks` / `marble` tests (486 episodes): false slowdowns 0.070 vs 0.145 (-0.075 [-0.091, -0.057]); kept -0.016
  [-0.039, +0.006] (margin -0.05); corridor F1 vs colour box +0.47.
- **Closed loop in Unity, rule 3 fails for v1** (`closed_loop/unity/rule3.md`; 12 runs, 324 robots per policy and arm):
  falls on ice per 100 m: none 1.87, privileged 1.15 (-0.73 [-1.33, -0.11]), rgb 1.63, colour 1.58. The camera recovers
  0.34 of the flag's reduction (needs 0.50); rgb - colour +0.05 [-0.55, +0.67]. Offline passes, closed loop fails: say
  both. Decision 2026-12-13: the slowdown keeps the privileged ice map; the CAMERA source stays a demo.
## Section 5: experiments

### Exp 3 transfer (`experiments/unity_eval`, 10 scenarios, 64 envs per policy in Unity vs 512 in Isaac; SE about +-3.7 pt)
| scenario | v1 Isaac | v1 Unity | v2 Isaac | v2 Unity |
|---|---:|---:|---:|---:|
| mu 1.0 | 97.1 | 78.1 | 98.0 | 96.9 |
| mu 0.5 | 97.7 | 71.9 | 97.7 | 92.2 |
| mu 0.2 | 82.0 | 45.3 | 95.1 | 95.3 |
| mu 0.1 | 52.0 | 26.6 | 90.4 | 73.4 |
| mu 0.05 | 33.8 | 17.2 | 83.0 | 60.9 |
| mu drop 1.0 -> 0.1 | 63.9 | 31.2 | 89.8 | 76.6 |
| push (1.0 m/s) | 94.7 | 65.6 | 94.7 | 92.2 |
| pits clean / deceived | 87.1 / 88.5 | 84.4 / 79.7 | 87.7 / 87.7 | 84.4 / 90.6 |
| mu 0.1 + cautious cap | 73.0 | 28.1 | 88.9 | 89.1 |

Claims: v2 loses 1-6 pt at mu 1.0/0.5 and with pushes, v1 loses 19-29; v2's randomization also carries it across physics
engines. v1's normal-ground falls sit on stairs/boxes (11 of 14 at mu 1.0). Low friction is harder in Unity for both.
Unity unique: cautious cap lifts v2 at mu 0.1 from 73.4 % to 89.1 % (in Isaac 90.4 -> 88.9, no effect).
Detection transfer (`unity_wm`): Isaac thresholds give 6-13x the false alarms in Unity (flat/rough); recalibrated
(32 per 10^6 steps target 33) detection mu <= 0.1 stays 89-96 %, pushes 100 %. On stairs/boxes/pits walking is as
surprising as ice (calibrating there loses ice: v1 0 %, v2 32 %).

### Exp 2 foresight
Use Section 4 fall-prediction numbers (AUROC, lead time) plus terrain-risk AUROC. Also: W5 surprisal fires within 1 s
before about 45 % of ice falls vs 11 % before other falls (`w6_ice_risk`).

### Exp 1 closed loop (`experiments/w8_closed_loop`, Isaac and Unity both done)
Design: arms none / always / oracle-latch / surprisal-hold / surprisal-latch / yoked-hold / surprisal-reset;
`events_test` terrain, 4095 envs, 3 seeds, event at step 250, paired bootstrap, Holm over 8 pre-registered tests.
Usefulness rule (all three): beats none; beats yoked; falls per 100 m not worse.

| policy | event | vs | delta survival (pp) | 95 % CI | Holm p |
|---|---|---|---:|---|---:|
| v1 | mu 0.1 | none | +5.8 | [+1.6, +10.0] | 0.067 |
| v1 | mu 0.1 | yoked | +1.2 | [-3.1, +5.7] | 1.0 |
| v1 | mu 0.05 | none | +9.6 | [+4.9, +14.4] | 0.002 |
| v1 | mu 0.05 | yoked | +5.2 | [+0.8, +9.6] | 0.12 |
| v2 | mu 0.1 | none | -1.2 | [-3.5, +1.1] | 1.0 |
| v2 | mu 0.05 | none | +0.0 | [-2.5, +2.4] | 1.0 |

Findings: detection is not the bottleneck (median 0.2-0.75 s; falls before first alarm 3/188 and 7/320 for v1);
oracle gives +9.9 at mu 0.05 (alarm gets 97 % of it); `always` +14.3 but costs 3.3 pp clean and +65 % falls/100 m on
ice; yoked shows most of the mu 0.1 gain is from slowing at all; falls per 100 m at mu 0.1 rise 9.7 -> 12.3 (criterion
fails); v2 no effect; **history reset hurts v2 (-3.0 pp at mu 0.1)**; on ice terrain reactive slowing does not help
(oracle +18 % falls for v2), proactive risk slowdown does (v2 -32 %, surprisal on top -28 %).
Verdict: pre-registered criterion not met. Report this plainly.
**Unity arms** (`experiments/w8_closed_loop/unity/summary_unity_flat_rough.md`; 60 runs, 128 robots per policy and cell,
3 seeds, flat + rough tiles, event at step 250):
- v2, mu 0.05: surprisal-hold +7.2 pp vs none (Holm p 0.016), but yoked-hold gets +6.2 of it (+0.9 vs yoked, CI
  [-3.9, +5.5]). Every other pre-registered test is null.
- v1: the instant clamp after a push or a mu drop hurts at first (push 1.0: -5.3 to -5.6 pp in every post-event arm);
  `always` gives +24 / +30 pp at mu 0.1 / 0.05 but costs speed (0.28 vs 0.56 m/s).
- Detection: 72-99.5 % within 2 s, 0-1 falls before the first alarm.
- Verdict, both engines: the alarm-triggered cautious gait never beat yoked alarms. What helps is being slow *before*
  the change, so prevention must be proactive (terrain risk, RGB). The world model's role is foresight and feedback.
- Decisions 2026-12-13: no history reset; no reflex by default (AUTO-CAUTION is a player toggle); the pilot's 2 s guard
  acts on v2 only (it cost v1 after pushes).

### Optional comparison (A_cov, `w7_acov`)
Whitened-residual detector: key detection 0.839 vs 0.825 (+1.4 pp, CI [+0.7, +2.1]), passes the pre-set rule, but at a
matched 1 false alarm per 10 min the gain is about 0 (v1 -0.3, v2 +1.0 pp); not deployed. JEPA latent model dropped
(0.29 vs 0.83 key detection at 20k iterations). Good for a short "what did not work" paragraph.

## Section 6: game and pilot
- Playground: 7 disturbance tools (push, drag, ball, payload, friction zones, obstacles, deceptive terrain), every
  disturbance clamped by `DisturbanceLimits` and logged; HUD with live surprisal, ghost 0.5 s ahead, WORLD MODEL card.
- Pilot (`claude_pilot`): high-level MCP tools; world model as veto (P(fall within 1 s) > 0.5), running lookahead, guard
  (cautious gait 2 s after alarm). Imagined vs real base position 2.0-9.1 cm at 2 s. 40 cm pit: veto reads 0.66 at 1 s
  walking in, 0.03 walking away; lookahead halts 0.47-0.5 m short; with it off the robot fell in.
- Play test n = 4 rounds, one scripted player: 4/4 reached; 1 fall (safety layer off). A demo, not a statistic: say so.
- Known limit: the world model sees geometry, not friction, so it cannot foresee ice.
- In-game Claude agent, route B (`experiments/claude_pilot/README.md`, `vision/README.md`): the Messages API streamed
  into the same `PilotToolbox`, with `VISION: MAP` (the level's own lists) or `CAMERA` (only the Go2's front camera).
  Haiku 5.5, low effort. Gauntlet (8 layouts x 2): MAP 15/16, CAMERA 5/16 (paired p 0.006). Ten-level ladder (3 seeds
  per level): MAP 22/30, CAMERA 15/30; levels 1-5 equal (13/15 each), levels 6-10 MAP 9/15, CAMERA 2/15. The Gauntlet
  ran in training mode, so its walls and pits were 16 cm. Not run: Sonnet 5.5 / Opus 5.5 on the ladder.
- HUD restyled 2026-12-13 (one accent colour, soft pills); screenshots for the report: `report/material/levels/`.

## Section 7: honest limits to state
- Pre-registered closed-loop criterion not met in either engine.
- Single-foot ice and mu 0.3 are weakly detected (21-48 %, 4-23 %).
- Unity calibration needed (6-13x false alarms) and thresholds are terrain-dependent.
- Pit/deceptive-scan test does not discriminate (blocks <= 16 cm cross blind).
- Unity eval uses 64 envs (SE +-3.7 pt); pilot demo n = 4.
- Pushes: v2 not better than v1 in Isaac (94.7 vs 94.7 at 1.0 m/s).
- RGB: offline rules pass, closed-loop rule 3 fails for v1; the CAMERA pilot is much weaker than MAP on levels 6-10.
- Everything is simulation; no hardware.

## Figures already in the repo
- `experiments/w5_surprisal/surprisal_events.png` (surprisal over time per event), `multi_step.png` (open-loop error)
- `experiments/w6_terrain_risk/heatmap_test.png`, `experiments/w6_ice_risk/heatmap_ice_test.png`
- `experiments/w8_closed_loop/isaac/events_test_survival_curves.png`, `events_test_survival_vs_speed.png`
- `experiments/w7_acov/detection_vs_false_alarms.png`, `event_traces.png`
- Still to make: pipeline diagram (mermaid in README.md can be redrawn in TikZ), HUD / ghost screenshot from Unity
  (needs the Windows editor), Exp 3 Isaac-vs-Unity bar chart.

## Open items before drafting
1. Overleaf template (documentclass, bib style) and the official page limit (assignment says 6-8, author said 5-6).
2. Which parts are the author's own work, to weight the sections.
3. Not run: larger models on the ladder, Unity side of Exp 2, more RGB closed-loop seeds (CLAUDE.md).
4. Reference list: only the sources named in `claude_pilot/README.md` exist in the repo; the rest (RMA, DreamerV3,
   CUSUM, Isaac Lab, Inference Engine, etc.) must be looked up and verified, not written from memory.
