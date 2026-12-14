# Break My Bot

**English** | [简体中文](README.zh-CN.md)

**A simulated Unitree Go2 quadruped that notices when the world stops behaving as expected.**

A learned world model watches a locomotion policy at 50 Hz. It does three things:
- it flags physics changes, such as ice underfoot or a shove, through calibrated surprisal;
- it predicts falls up to about a second ahead;
- it imagines where the robot is about to go.

The stack is trained in Isaac Lab and re-verified in a second physics engine, Unity. In Unity a human player builds
obstacles and disrupts the robot in real time, and an LLM pilot (Claude) can drive it, either through MCP tools or
from inside the game through the API, with the world model acting as its safety layer.

https://github.com/user-attachments/assets/cff5eae3-51f2-4926-a7ff-1a1f90c5bcb5



**[▶ Demo video (40 s, 1080p)](https://github.com/longwindwang1/Break_my_bot/raw/main/docs/media/demo.mp4)**: a push and an ice patch trigger the world-model alarms, then Claude pilots the robot to a goal.

> Status (2026-12-13): the Isaac Lab and Unity sides are built and evaluated; what remains is the report. Everything
> runs in simulation; there is no hardware deployment.

## Demo clips

These are short loops recorded in Unity with the game's own HUD, about 10 s each. They are frame captures; the model
outputs on screen are not edited.

**1. World model: surprise.** The robot is shoved, then walks onto ice (μ 0.05).
- The spike detector fires on the push (SURPRISE · SPIKE).
- CUSUM fires on the ice (SURPRISE · CUSUM).
- On the right is the HUD's WORLD MODEL card with the standardized surprisal trace.

![World-model surprise alarms: a push, then ice](docs/media/wm_surprise.gif)

**2. World model: foresight.** The translucent ghost is the world model's rollout imagined 1 s ahead, with the policy
in the loop.
- The robot walks at 0.75 m/s towards a 40 cm pit (hard mode).
- At the edge the ghost turns red and FALL RISK (within 0.5 s / 1 s) reaches about 56 % / 81 %. Then the robot falls in.
- Nothing acts on the prediction here. The pilot's veto uses the same fall head on imagined orders.

![The world model's ghost and fall risk before a fall into a pit](docs/media/wm_foresight.gif)

**3. Terrain risk.** First the whole-level danger map from the terrain-risk CNN (height plus the level's ice map).
Then the forward risk map in front of the walking robot (RISK: ICE MAP). Near the box and the pit, the risk hold
switches the v2 policy to the cautious gait (the CAUTIOUS pill).

![Terrain-risk danger map and forward risk map](docs/media/terrain_risk.gif)

**4. The game.** The player throws two balls, adds a payload, then pushes the robot.
- Every tool goes through one manager that clamps it to the policy's training ranges. Here the 4 kg payload request
  became 3 kg; hard mode widens the ranges.
- Each shock shows up in the surprisal trace.

![Player disturbances: balls, payload, push](docs/media/game_disturbances.gif)

**5. Claude as pilot (route B).** Claude Haiku 5.5 (low effort) drives level 7 (Gauntlet+) through the in-game API
agent, with MAP vision (the level's own list of hazards).
- Its reasoning streams into the CLAUDE · LIVE card (top). Each order is imagined by the world model before it runs.
- A scripted payload and push hit the robot on the way. The push triggers a surprise alarm, and the guard caps the
  speed at 0.3 m/s for 2 s.
- It reached the goal in 32 s of simulated time, with 7 model calls and no falls.
- The overview below is a fixed camera. The clip plays 3× faster than recorded, and the round is turn-based: the world
  is paused while the model thinks.
- The card's translucent background was flattened to one colour so that the GIF stays small.

![Claude piloting the Go2 through level 7](docs/media/claude_pilot.gif)

**6. The ten-level ladder.** The levels of the MAP vs CAMERA experiment, ordered by measured difficulty. They contain
stairs, hills, rough ground, ice, walls and pits. The later levels also script pushes, balls, payloads and tugs, which
this static tour does not show.

![The ten levels](docs/media/levels.gif)

## Pipeline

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

## Components
1. **Robust locomotion policy** (`isaac/bmb_tasks/`).
   - The teacher is trained with PPO on 4096 parallel envs. It sees privileged state: foot friction, payload, COM
     offset, motor gains and contact forces.
   - Its training includes a friction curriculum down to μ 0.05, mid-episode friction changes, pushes and pits under a
     deceptive height scan.
   - The deployable student is distilled from it DAgger-style. It only sees what a robot has: the standard observation
     plus 0.5 s of proprioceptive history (1360-d), from which it infers friction implicitly.
2. **World model** (`models/world_model/`).
   - An ensemble of 5 Gaussian MLPs (3 × 512, 4.3M parameters).
   - Input: a 6-frame history, the action and the height scan.
   - Output: the next-state change with its variance, base displacement, and P(fall) within 0.2 / 0.5 / 1 s.
   - Loss: 1-step NLL, plus a 5-step open-loop rollout loss, plus fall BCE. The dynamics see normal physics only, so ice
     and pushes stay surprising; the fall head is refit on the full randomization.
3. **Surprise detection** (`models/world_model/surprisal.py`). Standardized residuals feed two detectors, a spike
   detector for shocks and CUSUM for persistent changes. Thresholds come from a false-alarm budget of 1 per 10 minutes
   of clean walking, set on one half of the clean data and checked on the other.
4. **Terrain-risk model** (`models/terrain_risk/`). A fully convolutional CNN (about 30k parameters) maps a ray-cast
   height grid, plus a visible-ice flag, to P(fall) per cell. The egocentric window gives a forward risk map, and a
   whole level gives a danger map.
5. **RGB visible-ice model** (`models/rgb_ice/`). A 42k-parameter segmentation net (TinySeg) on the Go2's front camera
   (320 × 180) can replace the privileged visible-ice flag. It is trained on procedurally varied Unity scenes (light,
   textures, hard negatives) in three rounds, each with a pre-registered decision rule.
6. **Isaac Lab → Unity** (`unity/`).
   - The observation builder, the DC-motor actuator model, the height scanner and the frame conventions are
     re-implemented in C#. All networks run through ONNX and the Unity Inference Engine.
   - `configs/robot_interface.yaml` is the single source of truth for both sides. Parity tests check each layer
     against recorded Isaac rollouts.
7. **Game** (`unity/Assets/Scripts/Runtime/`). The Playground scene has 7 disturbance tools: push, drag, ball, payload,
   ice / friction zones, obstacles, and deceptive terrain (hidden pits, breakable ice). The HUD shows live surprisal,
   the world-model card, the forward risk map and a "ghost" of the robot 0.5 s ahead.
8. **Claude as pilot** (`Runtime/Pilot/`, `Editor/Mcp/`).
   - Route A: Claude Code issues high-level orders through MCP tools. Route B: an in-game agent calls the Messages API
     and streams its reasoning into the HUD.
   - The world model imagines each order with the policy in the loop and vetoes it if a fall is predicted.
   - The agent sees either the level's own lists (MAP) or only the Go2's camera (CAMERA).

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
On held-out terrain the model reaches AUROC 0.906 (95 % CI 0.891–0.918), against 0.835 for the steepest step in the
patch and 0.983 for the world-model fall head, which also sees the robot's state. With the visible-ice flag the ice
AUROC is 0.91, against 0.75–0.79 without it.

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
Pre-registered test: after an alarm the robot holds a cautious gait for 2 s. It must beat doing nothing *and* beat
"yoked" alarms (the same alarms replayed at random times), with Holm correction.

- **Result, both engines: not met.** The detector works (alarm a median 0.2–0.75 s after an all-feet μ drop in Isaac;
  72–99.5 % within 2 s in Unity), but the cautious gait never beat yoked alarms.
- Isaac, v1 at μ 0.05: +9.6 pp survival vs none (Holm p 0.002) but +5.2 vs yoked (not significant). v2: no effect, and
  resetting the history hurts (−3.0 pp).
- Unity, v2 at μ 0.05: +7.2 pp vs none (Holm p 0.016), of which yoked alarms get +6.2.
- What helps is being slow *before* the change, which is why terrain risk, not the alarm, drives the slowdown. The
  alarm feeds the HUD, the ghost and the pilot.

### RGB visible-ice model ([`experiments/w9_rgb_ice`](experiments/w9_rgb_ice/README.md))
- Offline, round 3 passes all four pre-registered rules on unseen appearances: false slowdowns 0.070 vs 0.145 for
  round 1, and corridor F1 +0.47 over an HSV colour box.
- In the Unity closed loop it fails the rule for v1: falls on ice per 100 m are 1.87 (none), 1.15 (privileged flag),
  1.63 (RGB), 1.58 (colour box). The camera recovers 0.34 of the flag's reduction, and the rule needs 0.50.
- Decision: the slowdown keeps the privileged ice map; the camera source stays a demo.

### Transfer to Unity physics ([`experiments/unity_eval`](experiments/unity_eval/README.md), [`experiments/unity_wm`](experiments/unity_wm/README.md))
**Parity.** Same inputs, same outputs: policy ONNX ≤ 2.2e-6, observation vector ≤ 3.6e-7, world-model outputs 7.6e-6,
identical alarms.

**Success rate**, the same scenarios in both engines (64 envs per policy in Unity):

| scenario | v1 Isaac | v1 Unity | v2 Isaac | v2 Unity |
|---|---:|---:|---:|---:|
| foot μ 1.0 | 97.1 % | 78.1 % | 98.0 % | 96.9 % |
| foot μ 0.5 | 97.7 % | 71.9 % | 97.7 % | 92.2 % |
| pushes | 94.7 % | 65.6 % | 94.7 % | 92.2 % |
| foot μ 0.1 | 52.0 % | 26.6 % | 90.4 % | 73.4 % |
| foot μ 0.1, cautious gait | 73.0 % | 28.1 % | 88.9 % | 89.1 % |

**Surprise detector in Unity.** Isaac's thresholds give 6–13× the false-alarm budget on clean Unity walking.
Recalibrated on Unity data, the detector meets the budget and still catches ice at μ ≤ 0.1 89–96 % of the time within
2 s, and pushes 100 %.

### Claude as pilot ([`experiments/claude_pilot`](experiments/claude_pilot/README.md), [`vision`](experiments/claude_pilot/vision/README.md))
- Imagined vs real base position is off by 2–9 cm after 2 s. A running lookahead stopped the robot 0.47 m before a
  40 cm pit; with the safety layer off, the same order ended in the pit (a demo of 4 rounds, not a statistic).
- **MAP vs CAMERA** (Haiku 5.5, low effort). Gauntlet, 8 layouts × 2: MAP 15/16, CAMERA 5/16 (paired p 0.006).
  Ten-level ladder, 3 seeds per level: MAP 22/30, CAMERA 15/30. Levels 1–5 are equal (13/15 each); on levels 6–10 MAP
  gets 9/15 and CAMERA 2/15.

## Findings
1. **An anomaly detector should only learn normal physics.** Trained on data that includes ice, the dynamics model
   predicts ice well and stops being surprised by it (ice detection 0.5–17 % instead of 81–96 %).
2. **Detection thresholds do not transfer between simulators.** The model transfers to float precision, but its
   residual statistics change, and thresholds must be recalibrated on clean data in the target engine.
3. **Robustness training also buys transfer.** v2 loses 1–6 points moving to Unity on normal ground and with pushes;
   v1 loses 19–29.
4. **Where you slow down matters, not how much.** Risk-triggered slowdown nearly halves falls per distance; the same
   amount of random slowdown barely helps. Reacting to an alarm after the change did not beat yoked alarms.
5. **Offline wins do not always survive the closed loop.** The RGB ice net passes its offline rules and still fails
   the closed-loop one.

## Limitations
- **Simulation only.** No hardware deployment; Isaac Lab → Unity is used as a sim-to-sim proxy.
- **Weak changes.** A single icy foot and mild friction drops (μ 0.3) are detected poorly.
- **The world model sees geometry, not friction.** Ice is caught after the robot steps on it, not before.
- **Closed-loop criterion not met** for the alarm-triggered cautious gait, in either engine.
- **Small samples in the game experiments.** Unity success rates use 64 envs per policy (SE about ±3.7 points); the pilot
  results use one small model and 3 seeds per level. Larger models on the ladder and the Unity side of the foresight
  experiment were not run.

## Repository
```
isaac/        Isaac Lab tasks (v2 teacher/student env), training wrapper, data collection, policy evaluation
models/       world model, terrain-risk model, RGB ice model (training, surprisal + CUSUM, evaluation)
export/       ONNX export and parity tests; deployable models in export/models/
unity/        Unity 6000.3 project: runtime (control, world model, disturbances, pilot, HUD), editor tools, tests
configs/      robot_interface.yaml: observation, action and actuator spec shared by both sides
experiments/  one folder per experiment, each with a README of what was run and the results
docs/         unity_handoff.md (the Unity-side spec and verification protocol), design notes
```

Requirements:
- **Training (Linux):** Isaac Sim 5.1, Isaac Lab 0.54.2, PyTorch 2.7, rsl-rl 3.1.2. Everything was trained on a laptop
  RTX 4070 (8 GB): teacher 5.5 h for 295M env steps, student 1.8 h, world model 37 min.
- **Play (Windows or any OS Unity supports):** Unity 6000.3.8f1 with Inference Engine 2.6.1. The Claude pilot also needs
  MCP for Unity (route A) or an `ANTHROPIC_API_KEY` (route B).

Main commands (full list and data paths in `CLAUDE.md` and each experiment README):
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
2. Enter Play. F1 lists the controls; keys 1–7 select the disturbance tools; P hands control to the AI pilot.

Tests: 189 Unity EditMode tests and a pytest parity suite.
