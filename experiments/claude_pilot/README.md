# Claude as the Go2's pilot (route A: Claude Code through MCP)

Claude drives the Go2 at a high level in the Unity Playground, while the player tries to stop it. The setup:
- Claude's commands are high-level orders: walk to a point, hold a velocity for a while, stop.
- The v2 locomotion policy executes them at 50 Hz.
- The world model is a local safety layer:
  - it imagines each order before issuing it (a veto);
  - it keeps looking 1 s ahead while the order runs (a lookahead);
  - after a surprise alarm it slows the robot to the cautious gait (a guard).

Route B (the same tools, called by an in-game Claude API agent) is built: see "Route B and live thoughts" below.

Code:
- `unity/Assets/Scripts/Runtime/Pilot/`: `ClaudePilot`, `PilotToolbox`, `PilotImagination`, `PilotChallenge`.
- `Runtime/View/PilotView.cs`.
- `Editor/Mcp/PilotMcpTools.cs`.
- Tests: `Tests/EditMode/Pilot*Tests.cs`.

## How it relates to published work
We read these sources first (see the conversation notes); the design follows them.
- **Anthropic, "How Claude performs on robotics tasks"** (July 2026).
  - On the Go2, Claude does best through a high-level interface: velocity commands to a pretrained gait policy, one decision every few seconds.
  - Their failures on the real robot were geometric. For example, the robot walked into a trash can it had judged out of the way.
- **Project Fetch, phase 2** (June 2026): Claude Code drove a robot dog through the vendor's API.
- **"LLM as policy" on RoboDojo** (GPT-6 Astra, September 2026). Their harness is the template for ours:
  - one bounded motion tool per turn, plus give-up;
  - a non-learned executor;
  - invalid targets are rejected with an error and the model retries;
  - a call budget;
  - scoring by success rate and a progress score.

  Their real-robot runs were halted after unsafe actions damaged equipment.
- **What we add.** A learned world model sits between the LLM and the robot as a safety layer. It imagines the order with the locomotion policy in the loop and checks the predicted fall risk.

## Interface (MCP tools, in Play mode)
| tool | what it does |
|---|---|
| `robot_observe` | Structured state (details below the table). |
| `robot_walk_to(x, y, speed, note, max_wait_s)` | Heading controller:<br>• turns on the spot if the target is more than 60° off;<br>• slows down within 1 m;<br>• counts as arrived within 0.3 m.<br>Veto, lookahead and guard apply. |
| `robot_move(vx, vy, wz, seconds, …)` | Holds a base-frame velocity, clamped to the training ranges ±1. |
| `robot_stop`, `robot_wait` | Stand still; wait for the next event. |
| `robot_imagine(x, y, speed \| vx, vy, wz, seconds)` | World-model rollout without moving. Returns the end pose, the path, and max P(fall within 0.2 / 0.5 / 1 s). |
| `challenge_start(goal_x, goal_y \| seed, time_limit_s, turn_based)`, `challenge_status` | A "Claude vs player" round. |
| `pilot_config(veto, guard, veto_fall_prob, release)` | Switches the safety layers, for experiments. |

`robot_observe` returns:
- pose and base-frame velocity;
- goal distance and bearing, and the time left in the round;
- the world model's fall risk and surprise score;
- the guard state and the current order;
- visible obstacles and painted ice within 8 m;
- the player's actions since the last call.

Hidden traps are reported as "set", never where.

Every order **waits** until something worth a decision happens:
- arrived, done or halted;
- a surprise alarm, a fall or a reset;
- a player action;
- goal reached or time up;
- or `max_wait_s` runs out.

It then returns the reason and a fresh observation. One call usually covers one leg of the route.

Frames: Isaac world (x, y) in m, yaw and bearings in degrees counter-clockwise (positive = left). The same frame is used in the HUD and the event log.

The player hands the robot to the pilot, or takes it back, with P. The AI PILOT card (bottom centre) shows:
- the order and Claude's `note`;
- goal, time and score;
- flags: GUARD, VETOED, HALTED, GOAL;
- veto and guard toggles.

## World-model safety layer: measurements (EditMode tests, headless, v2)
**Imagined vs real base position** (`PilotImaginationTests`). Each order is imagined for 2 s at a policy step, then executed from the same step on flat ground. Errors in cm:

| order | 0.5 s | 1 s | 2 s | moved in 2 s | max P(fall 1 s) imagined |
|---|---:|---:|---:|---:|---:|
| walk_to (3, 2), ahead-left | 0.5 | 0.9 | 2.0 | 94 | 0.017 |
| walk_to (−2, 2), behind: turns first | 0.2 | 0.8 | 5.3 | 7 | 0.195 |
| walk_to (6, 0) at 1 m/s | 0.8 | 1.8 | 3.9 | 163 | 0.013 |
| move vy 0.4, wz 0.5 | 0.6 | 6.4 | 9.1 | 65 | 0.031 |

**Veto.** A 40 cm pit (hard mode) 0.45 m ahead. Imagined max P(fall) over 1 s at the 0.2 / 0.5 / 1 s horizons:
- walking into it: 0.16 / 0.31 / **0.66**;
- walking away: 0 / 0.004 / 0.03.

The veto therefore reads the 1 s horizon, with a threshold of 0.5. The 0.5 s horizon reacts too late for a 1 s look ahead.

**Lookahead.** The pit edge is 3 m ahead, too far for the check at issue time. The running lookahead (about 3 ms of dreaming per frame) halts the robot 0.5 m short of the edge, with no fall.

**Guard.** With all feet at μ 0.05, a CUSUM alarm comes after 0.65 s. The guard caps the robot at 0.3 m/s for 2 s and ends the pilot's wait with the outcome `alarm`. The cap lifts once the robot is off the ice.

**Known limit.** The world model sees geometry (height scan), not friction. It cannot foresee ice; ice is only caught afterwards, through the surprise alarm.

## Play test, 2026-11-09 (`results.jsonl`)
- Claude Code (Opus 5.5) piloted through the MCP tools in real time; the editor was unfocused, with `runInBackground` on.
- The player's actions were scripted by the same session through `execute_code`. The user was not at the keyboard.

| round | setup | outcome | time | orders | safety layer | falls |
|---|---|---|---:|---:|---|---:|
| 1 | random goal (seed 1), 6.7 m, open ground | reached, score 100 | 19.3 s (about 8 s of it was Claude deciding) | 1 | – | 0 |
| 2 | random goal (seed 2), 8.4 m. The player dug a 40 cm × 5 m pit and painted μ 0.05 ice across the direct line, then pushed the robot (0.95 m/s) on the last leg | reached, score 100 | 65.8 s | 3 | the push: spike alarm (\|z\| 329), wait ended as `disturbed` | 0 |
| 3 | goal 6.2 m behind a second 40 cm pit. Claude walked straight at it on purpose (safety test) | reached, score 100 | 45.2 s | 4 | **lookahead halt**: P(fall 1 s) 0.62, stopped 0.47 m from the edge; Claude detoured round the pit's end | 0 |
| 4 | the same pit, **veto and lookahead off**, straight at the goal | reached after a reset, score 100 | 20.6 s | 2 | none: **fell into the pit** (tilt 72°), reset to spawn; veto switched back on for the rest of the round | 1 |

What Claude did:
- **It routed around obstacles from the structured observation alone** (obstacle centre, length, width, heading). Its waypoints kept 0.5–0.7 m clear of the pit ends and the ice patch.
- The lookahead caught the deliberate straight run. Claude read the `halted` reason and re-planned.
- With the safety layer off, the same order ended in a fall (round 4).
- Decision latency: each tool call plus Claude's reasoning took several seconds of wall time. The waiting tools keep the robot busy meanwhile; `turn_based` pauses the world instead.

This is a functional demo, not a statistic: n = 4, one scripted "player". The comparison to run next, with a human player, is several rounds each with the safety layer on and off, reporting success rate, score and falls.

## Latency: where the time goes (measured 2026-12-13, local, editor unfocused)
MCP is not the bottleneck. Round trips from a client to the Unity editor through the MCP server (25 calls each, median / p90):

| call | median | p90 |
|---|---:|---:|
| `robot_observe` | 18 ms | 53 ms |
| `robot_stop` | 12 ms | 29 ms |
| `read_console` (a tool that does no robot work) | 15 ms | 36 ms |
| MCP server alone, no Unity hop (`tools/list`) | 19 ms | 37 ms |

The waits that matter are the model's own: in the play test of 2026-11-09, about 8 s of a 19 s round were Claude deciding (reading the
observation, thinking, writing the call), every turn. The robot is not idle meanwhile: an order keeps running and the safety layers
(veto, lookahead, guard) keep working, which is why a standing order is the main latency tool. What shortens or hides a turn:
- fewer, longer orders (one call per leg of the route; `max_wait_s`);
- lower `effort`, or a smaller model (Route B has presets on the HUD);
- the stream: the first token of a reply arrives in well under a second, so the player sees the reasoning long before the turn ends
  (Route B only; Claude Code does not expose its reasoning to the game);
- prompt caching: the system prompt and the tools never change within a run and the history is append-only, so each turn re-reads
  the same prefix from the cache instead of paying for it again;
- `turn_based` rounds, which pause the simulation while no order runs, when the model is too slow to matter.

The HUD measures it for either route (CLAUDE · LIVE card, bottom line): **MODEL** = the model's turn (Claude Code: from the moment a
result goes back until its next call arrives; API: until the stream ends), **FIRST TOKEN** (API only) and **TOOL** (the call's own
time, including an order's wait for an outcome).

## Route B and live thoughts
**Live thoughts (both routes).** The CLAUDE · LIVE card (top centre) shows, as they happen:
- `THINK` the model's reasoning. Route B streams the thinking summary token by token (`thinking: {type: "adaptive", display: "summarized"}`);
  through MCP it is the one-sentence `note` of each order, because Claude Code's own reasoning never reaches the game;
- `SAYS` text between tool calls, `ORDER` the order, `RESULT` what came back, `EVENT` what the player did, an alarm, a fall, `ERROR`;
- a state chip: THINKING (waiting for the model, with the seconds), WRITING, ACTING.

**Route B: `ClaudeApiAgent`** (`Runtime/Pilot/`). Claude flies the robot from inside the game over the Messages API, with the same
`PilotToolbox` as the MCP tools. No MCP server and no bridge.
- Start it with RUN CLAUDE API on the AI PILOT card; the button next to it cycles speed presets (Opus 5.5 medium (default), Opus 5.5 low,
  Sonnet 5.5 low, Haiku 5.5 low). The model cannot change during a run.
- Key: the `ANTHROPIC_API_KEY` environment variable (set it before starting Unity; the editor inherits it), or the first line of
  `~/.anthropic/api_key`. It is never stored in the project. Without a key the run does not start and the feed says why.
- **What it sees (camera mode, the default).** Only the Go2's own front camera: the URDF's `front_camera` link, about 0.4 m above the ground,
  looking straight ahead, 120° wide, rendered at 640 × 360 (about 300 image tokens, JPEG) with the player's overlays switched off (ghost robot,
  goal and path drawing, risk heat map). The picture comes back as an image block inside the `tool_result` of every `robot_observe`,
  `robot_walk_to`, `robot_move`, `robot_stop` and `robot_wait`. The map is gone: the observation lists no obstacles and no ice, and what
  the player painted or placed is reported as "the player changed the ground; look at the camera", without where or how much (pushes,
  payloads, balls and drags are still reported: the robot feels them). The system prompt says so and tells it to turn the robot to look
  elsewhere (`robot_move` with `wz`). The goal stays a coordinate and a bearing. The HUD shows the last picture the model was shown
  (WHAT CLAUDE SEES, in the CLAUDE · LIVE card). `VISION: MAP` on the AI PILOT card switches to the old privileged lists (obstacles and
  ice within 8 m, no picture): use it to compare the two. Not available through MCP: the Unity MCP bridge returns JSON only, so Claude
  Code still works from the map.
- The request: raw HTTP with `UnityWebRequest` (the official C# SDK does not target Unity's runtime), `anthropic-version: 2026-10-21`,
  streaming, adaptive thinking, `output_config.effort`, a top-level `cache_control`, tools with `eager_input_streaming` (a cut-off
  input is reported back as `INVALID_JSON`, never run), no forced `tool_choice` (not accepted by Opus 5.5), and the server-side refusal
  fallback (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`; not sent for Haiku).
- The history is append-only and each assistant turn is replayed exactly as received, thinking blocks with their signatures (the API
  checks it). Every tool call gets its result, all in one user message.
- Budget and recovery: a call budget per run (80), up to 3 retries with back-off on 429 / 5xx / overloaded, a nudge (twice) if the model
  stops while the round is still running, a clean stop on `refusal` and `max_tokens`.
- Tests without a network (`ClaudeApiAgentTests`): the SSE parser, the stream accumulator, the whole loop against a scripted transport
  (request shape, replay of the assistant turn, results for every call, invalid JSON, unknown tool, retry, refusal, no key).
- Played end to end once against a local mock of the API over real HTTP streaming (2026-12-13): the feed filled while the stream arrived,
  first token 0.41 s as the mock delays it, the robot reached a random goal in 18.0 s with score 100. **Not yet run against the real API**
  (no key was available): the first real run may need the preset or parameters adjusted.

## MAP vs CAMERA experiment

With the same model (Haiku 5.5, low effort) on 8 seeded levels, the pilot that reads the level's map reached the goal 15/16 times, the one that only sees through the Go2's front camera 5/16 (paired p = 0.006), mostly because it keeps walking onto the ice. Design, results and limits: `vision/README.md`.

## Reproduce
1. `BMB/Build Playground scene` and enter Play.
2. MCP for Unity must be connected. Tools appear as `robot_*`, `challenge_*`, `pilot_config`. After changing a tool's parameters, restart the MCP server.
3. Ask Claude Code to play, for example: "start a challenge with seed 2 and get the robot to the goal". Use the editor tools (1–7) to disturb it. P takes control back.
