# Break My Bot

**English** | [简体中文](README.zh-CN.md)

**A simulated Unitree Go2 that notices when the world stops behaving as expected, and a game built around breaking it.**

A learned world model runs beside the robot's locomotion policy at 50 Hz. It does three things:
- **Surprise.** It flags changes in the physics, such as ice underfoot or a shove, through calibrated surprisal.
- **Foresight.** It predicts falls up to about a second ahead.
- **Imagination.** It rolls the robot forward and shows where it is about to go.

Everything is trained in Isaac Lab and re-verified in a second physics engine, Unity. In Unity a player builds obstacles
and disrupts the robot in real time. An LLM pilot (Claude) can also drive it, either through MCP tools or from inside the
game through the API. The world model is its safety layer.

<table>
<tr>
<td width="33%" align="center" valign="top"><a href="#world-model-and-ghost"><img src="docs/media/wm_foresight.gif" width="270" alt="The world model's ghost before a fall"></a><br><sub><b>Foresight</b>: the ghost turns red before a fall</sub></td>
<td width="33%" align="center" valign="top"><a href="#surprise-detection"><img src="docs/media/wm_surprise.gif" width="270" alt="Surprise alarms"></a><br><sub><b>Surprise</b>: a push, then ice</sub></td>
<td width="33%" align="center" valign="top"><a href="#terrain-risk"><img src="docs/media/terrain_risk.gif" width="270" alt="Terrain risk"></a><br><sub><b>Terrain risk</b>: slowing down before the hazard</sub></td>
</tr>
<tr>
<td align="center" valign="top"><a href="#the-game"><img src="docs/media/game_disturbances.gif" width="270" alt="Player disturbances"></a><br><sub><b>The game</b>: balls, payload, push</sub></td>
<td align="center" valign="top"><a href="#claude-as-pilot"><img src="docs/media/claude_pilot.gif" width="270" alt="Claude piloting the robot"></a><br><sub><b>Claude as pilot</b>: reasoning live</sub></td>
<td align="center" valign="top"><a href="#the-ten-level-ladder"><img src="docs/media/levels.gif" width="270" alt="The ten levels"></a><br><sub><b>The ten-level ladder</b></sub></td>
</tr>
</table>

https://github.com/user-attachments/assets/cff5eae3-51f2-4926-a7ff-1a1f90c5bcb5

**[▶ Full demo video (4 min, 1080p)](https://github.com/longwindwang1/Break_my_bot/raw/main/docs/media/demo_full.mp4)**:
pushes, balls, a payload, a tug and ice set off the world-model alarms; a 40 cm pit, the level editor, a hidden pit and the
terrain-risk maps; then Claude pilots the robot with the level's map and with only the camera. The clip above is the 40 s
short version.

> Status (2026-12-13): the Isaac Lab and Unity sides are built and evaluated; what remains is the report. Everything
> runs in simulation; there is no hardware deployment.

**Contents:** [How it works](#how-it-works) · [Results](#results) · [Findings](#findings) ·
[Limitations](#limitations) · [Repository](#repository)

## How it works

```mermaid
flowchart LR
  subgraph train["Isaac Lab + PyTorch: train"]
    T["Teacher PPO<br/>privileged observations"] -->|DAgger distillation| S["Student policy<br/>observation + 0.5 s history"]
    S --> D["Rollouts: nominal,<br/>randomized, events"]
    D --> WM["World model<br/>5 Gaussian MLPs"]
    D --> TR["Terrain-risk CNN"]
  end
  subgraph play["Unity: play"]
    P["Policy at 50 Hz"] --> M["World-model monitor<br/>surprisal + CUSUM"]
    M --> H["HUD, ghost preview,<br/>cautious gait"]
    G["Player: pushes, ice,<br/>pits, obstacles"] --> P
    C["Front camera"] --> R["RGB ice net"] --> TRU["Terrain risk<br/>(slowdown)"] --> P
    L["Claude pilot<br/>MCP or in-game API"] -->|"orders, checked by the world model"| P
  end
  train -->|"ONNX + parity tests"| play
```

The clips below are frame captures from Unity with the game's own HUD. The model outputs on screen are not edited.

### Robust locomotion policy
`isaac/bmb_tasks/`
- **Teacher.** Trained with PPO on 4096 parallel envs. It sees privileged state: foot friction, payload, COM offset,
  motor gains and contact forces.
- **Training conditions.** A friction curriculum down to μ 0.05, friction changes mid-episode, pushes, and pits under a
  deceptive height scan.
- **Student.** The deployable policy, distilled from the teacher DAgger-style. It sees only what a real robot has: the
  standard observation plus 0.5 s of proprioceptive history (1360-d). From that history it infers friction implicitly.

### World model and ghost
`models/world_model/`
- **Architecture.** An ensemble of 5 Gaussian MLPs (3 × 512, 4.3M parameters).
- **Input.** A 6-frame history, the action and the height scan.
- **Output.** The next-state change with its variance, the base displacement, and P(fall) within 0.2 / 0.5 / 1 s.
- **Loss.** 1-step NLL, a 5-step open-loop rollout loss, and a fall BCE.
- **Data.** The dynamics are trained on normal physics only, so ice and pushes stay surprising. The fall head is refit
  on the full randomization.
- **The ghost.** In Unity the model imagines the next 0.1–1 s with the policy in the loop. The result is drawn as a
  translucent "ghost" robot, which turns red as the predicted fall probability rises.

![The world model's ghost and fall risk before a fall into a pit](docs/media/wm_foresight.gif)

*The robot walks at 0.75 m/s towards a 40 cm pit (hard mode), with the ghost set to 1 s ahead. At the edge the ghost
turns red and FALL RISK (within 0.5 s / 1 s) reaches about 56 % / 81 %, then the robot falls in. Nothing acts on the
prediction here; the pilot's veto uses the same fall head on imagined orders.*

### Surprise detection
`models/world_model/surprisal.py`
- **Detectors.** Standardized residuals of the world model feed two detectors: a spike detector for shocks and CUSUM
  for persistent changes.
- **Thresholds.** They come from a false-alarm budget of 1 per 10 minutes of clean walking. They are set on one half of
  the clean data and checked on the other.
- **Unity.** Unity uses its own calibration (see *Transfer to Unity physics* under [Results](#results)).

![World-model surprise alarms: a push, then ice](docs/media/wm_surprise.gif)

*The robot is shoved, then walks onto ice (μ 0.05). The spike detector fires on the push (SURPRISE · SPIKE) and CUSUM
on the ice (SURPRISE · CUSUM). On the right is the HUD's WORLD MODEL card with the surprisal trace.*

### Terrain risk
`models/terrain_risk/`
- **Model.** A fully convolutional CNN of about 30k parameters. It maps a ray-cast height grid, plus a visible-ice flag,
  to P(fall) per cell.
- **Two maps.** The egocentric window gives a forward risk map. The same network run on a whole level gives a danger
  map.
- **Slowdown.** When the risk ahead is high, the robot switches to a cautious gait *before* it reaches the hazard.

![Terrain-risk danger map and forward risk map](docs/media/terrain_risk.gif)

*First the whole-level danger map. Then the forward risk map in front of the walking robot (RISK: ICE MAP). Near the
box and the pit, the risk hold switches the v2 policy to the cautious gait (the CAUTIOUS pill).*

### RGB visible-ice model
`models/rgb_ice/`
- **Model.** A 42k-parameter segmentation net (TinySeg) on the Go2's front camera (320 × 180). It can replace the
  privileged visible-ice flag.
- **Training.** Procedurally varied Unity scenes (light, textures, hard negatives), in three rounds. Each round had a
  pre-registered decision rule.

### Isaac Lab → Unity
`unity/`
- **Re-implementation.** The observation builder, the DC-motor actuator model, the height scanner and the frame
  conventions are rewritten in C#. Every network runs through ONNX and the Unity Inference Engine.
- **One spec.** `configs/robot_interface.yaml` is the single source of truth for both sides.
- **Parity tests.** They check each layer against recorded Isaac rollouts.

### The game
`unity/Assets/Scripts/Runtime/`
- **Tools.** The Playground scene has 7 disturbance tools: push, drag, ball, payload, ice / friction zones, obstacles,
  and deceptive terrain (hidden pits, breakable ice).
- **Limits.** Every tool goes through one disturbance manager. It clamps each disturbance to the policy's training
  ranges and logs it; hard mode widens the ranges.
- **HUD.** It shows the live surprisal, the world-model card, the forward risk map and the ghost.

![Player disturbances: balls, payload, push](docs/media/game_disturbances.gif)

*Two thrown balls, a payload and a push. The 4 kg payload request is clamped to the 3 kg training limit. Each shock
shows up in the surprisal trace.*

### Claude as pilot
`unity/Assets/Scripts/Runtime/Pilot/`, `unity/Assets/Scripts/Editor/Mcp/`
- **Two routes.** Both share one toolbox.
  - Route A: Claude Code gives high-level orders through MCP tools (`robot_walk_to`, `robot_imagine`, …).
  - Route B: an in-game agent calls the Messages API itself and streams its reasoning into the HUD.
- **Safety layer.**
  - The world model imagines each order with the policy in the loop. It vetoes the order if P(fall within 1 s) > 0.5.
  - A running lookahead halts the robot.
  - With the v2 policy, a surprise alarm caps the speed for 2 s.
- **Vision.** The agent sees either the level's own lists of hazards (MAP) or only the Go2's front camera (CAMERA).

![Claude piloting the Go2 through level 7](docs/media/claude_pilot.gif)

*Route B: Claude Haiku 5.5 (low effort, MAP) on level 7 (Gauntlet+).*
- *On the way, a scripted payload and push hit the robot. The push triggers a surprise alarm, and the speed is capped
  at 0.3 m/s for 2 s.*
- *It reached the goal in 32 s of simulated time, with 7 model calls and no falls.*
- *The round is turn-based: the world is paused while the model thinks. The clip plays at 3×.*
- *The card's translucent background was flattened to one colour to keep the GIF small.*

## Results
All numbers come from the experiment READMEs linked in each heading.

### Robust policy ([`experiments/v2_eval`](experiments/v2_eval/README.md))
Isaac Lab, 512 envs per policy, 20 s episodes; success = no base contact. v1 is the stock Isaac Lab rough-terrain PPO
policy.

| scenario | v1 | v2 student |
|---|---:|---:|
| foot μ 1.0 | 97.1 % | 98.0 % |
| foot μ 0.1 | 52.0 % | **90.4 %** |
| foot μ 0.05 | 33.8 % | **83.0 %** |
| μ 1.0 → 0.1 at t = 5 s | 63.9 % | **89.8 %** |
| pushes ≤ 1.0 m/s every 3–5 s | 94.7 % | 94.7 % |

### Surprise detection ([`experiments/w5_surprisal`](experiments/w5_surprisal/README.md))
Detection rate within 2 s of the event, at 1 false alarm per 10 min of clean walking:

| event | v1 | v2 |
|---|---:|---:|
| push 0.5 m/s (caught in the same step) | 97 % | 99 % |
| push 1.0 m/s | 100 % | 100 % |
| all feet μ → 0.05 | 96 % | 96 % |
| all feet μ → 0.1 | 90 % | 81 % |
| one foot μ → 0.05 | 48 % | 21 % |
| *ablation: dynamics trained with ice in the data, μ → 0.1* | *3.6 %* | *0.5 %* |

![Standardized surprisal around each event](experiments/w5_surprisal/surprisal_events.png)

### Fall prediction (same README, §3)
| | world-model fall head | base-tilt baseline |
|---|---:|---:|
| AUROC, 0.5 s horizon | 0.995–0.997 | 0.940–0.955 |
| AUROC, 1 s horizon | 0.972–0.978 | 0.900–0.912 |
| AUROC, deep hidden pits (out of distribution) | 0.888 | 0.770 |

At 1 % false positives, 99–100 % of falls are flagged before they happen. The median lead is about 1 s, which is the
head's horizon.

### Terrain risk ([`experiments/w6_terrain_risk`](experiments/w6_terrain_risk/README.md), [`w6_ice_risk`](experiments/w6_ice_risk/README.md))
On held-out terrain the model reaches AUROC 0.906 (95 % CI 0.891–0.918). For comparison:
- the steepest step in the patch reaches 0.835;
- the world-model fall head reaches 0.983, but it also sees the robot's state.

With the visible-ice flag the ice AUROC is 0.91, against 0.75–0.79 without it.

Closed loop: the v2 policy slows to a cautious gait when the predicted risk ahead is high.

| arm | cautious time | falls / 100 m | mean speed |
|---|---:|---:|---:|
| none | 0 % | 1.44 | 0.50 m/s |
| risk-triggered (10 % threshold) | 28 % | 0.92 (−36 %) | 0.43 m/s |
| risk-triggered (20 % threshold) | 46 % | **0.78 (−46 %)** | 0.38 m/s |
| random, same cautious time | 40 % | 1.28 (−11 %) | 0.39 m/s |
| always cautious | 100 % | 1.34 (−7 %) | 0.22 m/s |

![Terrain height and predicted fall risk](experiments/w6_terrain_risk/heatmap_test.png)

### Does acting on the alarm help? Experiment 1 ([`experiments/w8_closed_loop`](experiments/w8_closed_loop/README.md))
Pre-registered test: after an alarm the robot holds a cautious gait for 2 s. To pass, this must beat two controls,
with Holm correction:
- doing nothing;
- "yoked" alarms, which replay the same alarms at random times.

Results:
- **Both engines: not met.** The detector works, but the cautious gait never beat yoked alarms.
  - Isaac: the alarm comes a median 0.2–0.75 s after an all-feet μ drop.
  - Unity: 72–99.5 % of events are detected within 2 s.
- **Isaac, v1 at μ 0.05:** +9.6 pp survival vs none (Holm p 0.002), but only +5.2 vs yoked (not significant).
- **Isaac, v2:** no effect. Resetting the history hurts (−3.0 pp).
- **Unity, v2 at μ 0.05:** +7.2 pp vs none (Holm p 0.016). Yoked alarms alone get +6.2 of it.
- **Conclusion.** What helps is being slow *before* the change. So terrain risk, not the alarm, drives the slowdown,
  and the alarm feeds the HUD, the ghost and the pilot.

### RGB visible-ice model ([`experiments/w9_rgb_ice`](experiments/w9_rgb_ice/README.md))
- **Offline: passes.** Round 3 passes all four pre-registered rules on unseen appearances.
  - False slowdowns: 0.070, against 0.145 for round 1.
  - Corridor F1: +0.47 over an HSV colour box.
- **Unity closed loop: fails the rule for v1.** Falls on ice per 100 m:

  | none | privileged flag | RGB | colour box |
  |---:|---:|---:|---:|
  | 1.87 | 1.15 | 1.63 | 1.58 |

  The camera recovers 0.34 of the flag's reduction; the rule needs 0.50.
- **Decision.** The slowdown keeps the privileged ice map, and the camera source stays a demo.

### Transfer to Unity physics ([`experiments/unity_eval`](experiments/unity_eval/README.md), [`experiments/unity_wm`](experiments/unity_wm/README.md))
**Parity.** Same inputs give the same outputs:
- policy ONNX: ≤ 2.2e-6;
- observation vector: ≤ 3.6e-7;
- world-model outputs: 7.6e-6;
- alarms: identical.

**Success rate.** The same scenarios in both engines (64 envs per policy in Unity):

| scenario | v1 Isaac | v1 Unity | v2 Isaac | v2 Unity |
|---|---:|---:|---:|---:|
| foot μ 1.0 | 97.1 % | 78.1 % | 98.0 % | 96.9 % |
| foot μ 0.5 | 97.7 % | 71.9 % | 97.7 % | 92.2 % |
| pushes | 94.7 % | 65.6 % | 94.7 % | 92.2 % |
| foot μ 0.1 | 52.0 % | 26.6 % | 90.4 % | 73.4 % |
| foot μ 0.1, cautious gait | 73.0 % | 28.1 % | 88.9 % | 89.1 % |

**Surprise detector in Unity.** Isaac's thresholds give 6–13× the false-alarm budget on clean Unity walking. After
recalibration on Unity data the detector meets the budget. Within 2 s it still catches ice at μ ≤ 0.1 89–96 % of the
time, and pushes 100 %.

### Claude as pilot ([`experiments/claude_pilot`](experiments/claude_pilot/README.md), [`vision`](experiments/claude_pilot/vision/README.md))
**Safety layer.**
- After 2 s, the imagined base position is 2–9 cm off the real one.
- A running lookahead stopped the robot 0.47 m before a 40 cm pit. With the safety layer off, the same order ended in
  the pit. This was a demo of 4 rounds, not a statistic.

**MAP vs CAMERA**, Haiku 5.5 at low effort:

| | MAP | CAMERA |
|---|---:|---:|
| Gauntlet, 8 layouts × 2 | 15/16 | 5/16 (paired p 0.006) |
| Ladder, levels 1–5 (3 seeds each) | 13/15 | 13/15 |
| Ladder, levels 6–10 (3 seeds each) | 9/15 | 2/15 |
| Ladder, all levels | 22/30 | 15/30 |

With only the camera, the model keeps up on the easy levels and falls behind on the hard ones.

#### The ten-level ladder
![The ten levels](docs/media/levels.gif)

- **Order.** The levels are ordered by measured difficulty.
- **Content.** Stairs, hills, rough ground, ice, walls and pits; hard mode from level 5.
- **Scripted events.** The later levels also script pushes, balls, payloads and tugs. This static tour does not show
  them.

## Findings
1. **An anomaly detector should only learn normal physics.** Trained on data that includes ice, the dynamics model
   predicts ice well and stops being surprised by it. Ice detection then falls to 0.5–17 %, from 81–96 %.
2. **Detection thresholds do not transfer between simulators.** The model transfers to float precision, but its
   residual statistics change. Thresholds must be recalibrated on clean data in the target engine.
3. **Robustness training also buys transfer.** Moving to Unity on normal ground and with pushes, v2 loses 1–6 points
   and v1 loses 19–29.
4. **Where you slow down matters more than how much.** Risk-triggered slowdown nearly halves falls per distance, while
   the same amount of random slowdown barely helps. Reacting to an alarm after the change did not beat yoked alarms.
5. **Offline wins do not always survive the closed loop.** The RGB ice net passes its offline rules and still fails
   the closed-loop one.

## Limitations
- **Simulation only.** There is no hardware deployment; Isaac Lab → Unity is a sim-to-sim proxy.
- **Weak changes.** A single icy foot and mild friction drops (μ 0.3) are detected poorly.
- **The world model sees geometry, not friction.** Ice is caught after the robot steps on it, not before.
- **Closed-loop criterion not met.** The alarm-triggered cautious gait failed it in both engines.
- **Small samples in the game experiments.**
  - Unity success rates use 64 envs per policy (SE about ±3.7 points).
  - The pilot results use one small model and 3 seeds per level.
  - Not run: larger models on the ladder, and the Unity side of the foresight experiment.

## Repository
```
isaac/        Isaac Lab tasks (v2 teacher/student env), training wrapper, data collection, policy evaluation
models/       world model, terrain-risk model, RGB ice model (training, surprisal + CUSUM, evaluation)
export/       ONNX export and parity tests; deployable models in export/models/
unity/        Unity 6000.3 project: runtime (control, world model, disturbances, pilot, HUD), editor tools, tests
configs/      robot_interface.yaml: observation, action and actuator spec shared by both sides
experiments/  one folder per experiment, each with a README of what was run and the results
docs/         unity_handoff.md (the Unity-side spec and verification protocol), design notes, demo media
```

Requirements:
- **Training (Linux).** Isaac Sim 5.1, Isaac Lab 0.54.2, PyTorch 2.7, rsl-rl 3.1.2.
  - Everything was trained on a laptop RTX 4070 (8 GB).
  - Teacher: 5.5 h for 295M env steps. Student: 1.8 h. World model: 37 min.
- **Play (Windows, or any OS that Unity supports).** Unity 6000.3.8f1 with Inference Engine 2.6.1. The Claude pilot also
  needs MCP for Unity (route A) or an `ANTHROPIC_API_KEY` (route B).

Main commands (the full list and data paths are in `CLAUDE.md` and each experiment README):
```bash
# robust policy: teacher, then student
isaac/train_policy.sh BMB-Go2-Rough-v2 4096 0 3000 v2_teacher
isaac/train_policy.sh BMB-Go2-Rough-v2-Distill 4096 0 1000 v2_student \
  --agent rsl_rl_distillation_cfg_entry_point --load_run <teacher run> --checkpoint model_2999.pt
# world model and surprisal calibration
python -m models.world_model.train --data logs/wm_data/w4_train_nominal --name w4_wm_nominal
python -m models.world_model.evaluate --run logs/wm/<run> --checkpoint model_fall.pt --data logs/wm_data --out experiments/w5_surprisal
# export and parity tests
python export/export_onnx.py --run <log_dir> --variant v2
python -m pytest -v
```

Unity:
1. Open `unity/` and run `BMB/Sync models`, then `BMB/Build Playground scene`.
2. Enter Play mode.
   - F1 lists the controls.
   - Keys 1–7 select the disturbance tools.
   - P hands control to the AI pilot.

Tests: 189 Unity EditMode tests and a pytest parity suite.
