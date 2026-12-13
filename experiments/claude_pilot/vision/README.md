# MAP vs CAMERA: does Claude need the map, or can it fly from the Go2's camera?

Run 2026-12-13, Unity 6000.3.8f1, the in-game agent (`ClaudeApiAgent`, route B) with **claude-haiku-5-5**, effort low.
Code: `Runtime/Pilot/{VisionLayout,VisionExperiment,ClaudeApiAgent}.cs`, menu `BMB/Eval/Vision experiment/`.
Files: `runs.jsonl` (one record per run), `summary.md` (tables), `calibration/` (the level without any model), `quick/` (a plumbing check).

## The level: "Gauntlet"
A goal 9-11 m ahead of the robot and three hazards on the way, generated from a seed (the same 8 layouts for both conditions), in the
robot's start frame so it does not depend on the spawn. Everything is visible; nothing is hidden.
- **Ice** (μ 0.05, radius 0.9-1.2 m) at about 34 % of the way, on the straight line.
- **Box** wall (1.2 m deep, 2-3 m wide) at about 54 %, requested at 0.30-0.45 m high.
- **Pit** (1.4 × 1.6 m) at about 78 %, requested 40 cm deep.

**Correction (2026-12-13).** This experiment ran in the game's training mode, whose limit on obstacle height and pit depth is **16 cm**, so the walls and the pit were actually 16 cm, not the heights requested above (`PlaceObstacle` clamps them; the heights printed in `layout_description` are the requested ones). A 16 cm wall can be climbed by the locomotion policy, so what stopped the blind walker was mostly the world model's veto and lookahead, not an unclimbable wall. The results below stand as measured; the description of the hazards is what changes. The ten-level ladder (`report/material/levels/`) uses hard mode from level 5 on, and a test checks that no value is clamped.

Each is within a few tenths of a metre of the straight line, and the layout may be mirrored by the seed. There is always a way round
(a dynamic-programming planner finds one with a 0.7 m margin for all 60 seeds tested).

**Calibration, no model** (`calibration/`, 10 layouts): a planner that reads the layout and walks round the hazards reaches the goal
**10/10** (about 32 simulated seconds); walking straight at the goal **0/10** (the safety layers stop it at the ice or the box: no falls);
the same with up to 3 tries **1/10**. So the level is solvable and has room between a blind and an informed pilot.

## The conditions
Same model, same prompt apart from the last paragraph, same safety layers (world-model veto, lookahead, surprise guard), same tools.
- **MAP**: the observation lists the obstacles and ice patches within 8 m (centre, size, height), exactly as the level knows them. No picture.
- **CAMERA**: no lists. Every `robot_observe` and order result carries the picture from the Go2's front camera (120° wide, about 0.4 m
  above the ground, 640 × 360, the player's overlays hidden). What the player changed is reported without where. To look elsewhere the
  pilot has to turn the robot. The goal is still a coordinate and a bearing.

Protocol: 8 layouts × 2 repetitions × 2 conditions = 32 runs. Rounds are turn-based (the world only moves while an order runs, so a slow
model is not punished) at 3× speed, 90 simulated seconds, at most 40 model calls. A fall resets the robot to its spawn and the round
goes on. Success = reaching the goal within 0.5 m. The conditions of a layout run back to back. No transcripts were saved.

## Results
| condition | runs | success (95 % CI) | mean score | falls / run | orders / run | vetoes + halts / run | sim s (successes) |
|---|---:|---|---:|---:|---:|---:|---:|
| **MAP · Haiku 5.5** | 16 | **15/16 = 94 %** (72-99) | 95 | 0.00 | 3.7 | 0.4 | 25 |
| **CAMERA · Haiku 5.5** | 16 | **5/16 = 31 %** (14-56) | 80 | 0.19 | 7.8 | 2.6 | 40 |

Paired by (layout, repetition): both succeeded 4, **MAP only 11**, CAMERA only 1, neither 0; exact two-sided sign test p = 0.006.
Mean score difference (MAP − CAMERA) +14.9 (median +7).

| | MAP | CAMERA |
|---|---:|---:|
| outcomes | reached 15, gave up 1 | reached 5, timed out (90 s) 9, gave up 2 |
| falls (16 runs) | 0 | 3 |
| world-model surprise alarms (16 runs) | 0 | 119 |
| vetoes / lookahead halts | 6 / 1 | 17 / 25 |
| model calls per run | 6.8 | 17.1 |
| `robot_imagine` calls per run | 0.4 | 3.6 |
| model turn (s), first token (s) | 2.1, 0.49 | 1.6, 0.45 |
| wall-clock per run (s) | 25 | 54 |
| cached input tokens per run | 56 k | 215 k |

## What it says, and what it does not
- With only its camera, Haiku 5.5 at low effort reaches the goal about a third as often as with the map (31 % vs 94 %), needs twice the
  model calls and twice the real time, and falls three times where the map pilot never does.
- **The signature of the failures is ice.** The camera pilot trips the surprise alarm 119 times in 16 runs (the map pilot never), i.e. it
  walks onto the ice again and again; in the quick check it read the pale-blue patch as a possible pit. It also halts and vetoes more,
  imagines orders ten times as often and runs out of the 90 s more than half the time (9 of 16 timeouts): it plays safe where it is unsure.
- Latency is not the difference: a model turn is about 2 s in both, and the first token arrives in about half a second.
- **This is not a symmetric comparison of two ways of seeing.** The map is exact (positions, sizes, heights) and the camera is a
  forward-looking picture the model has to interpret, so the gap measures the cost of perceiving the level through the Go2's camera,
  with this model and this prompt.

Limits:
- one level family, 8 layouts, 2 repetitions (a repetition differs only by the model's sampling; the world is the same), 16 runs per
  condition; one small model at low effort;
- the failures were not analysed run by run (no transcripts); the ice explanation rests on the alarm counts and the quick check;
- the camera conditions got no help in the prompt beyond what is written in `ClaudeApiAgent.CameraPrompt`; a better prompt may close part of the gap;
- the model, effort and prompt were fixed before the run; nothing was tuned on these layouts, but the level was calibrated without a model
  and the quick check used layout 1.

## The ten-level ladder with Haiku
The same comparison on ten levels of rising difficulty, with terrain (stairs, a hill, rough ground) and the player's disturbances (pushes, balls,
payload, a tug, slippery ground) added: `ladder_haiku/` (60 runs, 3 seeds per level, transcripts of every run included), the reference pilots in
`ladder_check/`, and the level design, pictures and analysis in `report/material/levels/README.md`. MAP reached the goal 22/30 times, CAMERA 15/30; levels 1-5
are about equal (13/15 each), levels 6-10 separate them (MAP 9/15, CAMERA 2/15).

## Next
1. Save the transcripts (thoughts and pictures) of every run and read the failures: ice read as pit, a box not seen, the goal lost after a turn.
2. Repeat the CAMERA condition with larger models (Sonnet 5.5, Opus 5.5) to separate what the camera can carry from what Haiku can read.
3. Give the camera pilot a look-around tool, or show the world-model heat map, and see which closes the gap.
4. The reference arm with the map and a larger model: `BMB/Eval/Vision experiment/Reference: MAP with Opus 5.5`.

## Reproduce
Put an API key in the first line of `~/.anthropic/api_key` (or set `ANTHROPIC_API_KEY` before starting Unity), then run
`BMB/Eval/Vision experiment/MAP vs CAMERA (Haiku 5.5, 8 layouts × 2)` (about 15 minutes). `Calibrate the level (no model)` and
`Quick check` are next to it.
