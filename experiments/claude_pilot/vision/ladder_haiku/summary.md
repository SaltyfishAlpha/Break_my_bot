# Vision experiment: MAP vs CAMERA

60 runs; layouts 1..8, 1 rep(s); turn-based rounds of 90 s; label `ladder, haiku-5-5 low effort`.

| condition | runs | success (95 % CI) | mean score | falls / run | orders / run | vetoes+halts / run | sim s (successes) |
|---|---:|---|---:|---:|---:|---:|---:|
| MAP · Haiku 5.5 | 30 | 22/30 = 73 % (56-86) | 85 | 0.13 | 6.3 | 1.4 | 34 |
| CAMERA · Haiku 5.5 | 30 | 15/30 = 50 % (33-67) | 79 | 0.23 | 6.2 | 2.2 | 29 |

Model use (LLM conditions):

| condition | model | effort | calls / run | input tok / run | cache-read tok / run | output tok / run | model turn s | first token s | wall s / run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MAP · Haiku 5.5 | claude-haiku-5-5 | low | 13.4 | 31 | 199036 | 3580 | 1.6 | 0.45 | 55 |
| CAMERA · Haiku 5.5 | claude-haiku-5-5 | low | 16.2 | 37 | 241936 | 3709 | 1.4 | 0.48 | 69 |

Per layout (successes over reps):

| layout | MAP · Haiku 5.5 | CAMERA · Haiku 5.5 |
|---|---:|---:|
| 1 | 7/10 | 4/10 |
| 2 | 8/10 | 5/10 |
| 3 | 7/10 | 6/10 |

Per level (successes / runs; mean score):

| level | MAP · Haiku 5.5 | CAMERA · Haiku 5.5 |
|---|---:|---:|
| 1 · Open field | 3/3; 100 | 3/3; 100 |
| 2 · Steps | 3/3; 100 | 3/3; 100 |
| 3 · The hill | 2/3; 77 | 3/3; 100 |
| 4 · Thin ice | 3/3; 100 | 3/3; 100 |
| 5 · Wall and pit | 2/3; 93 | 1/3; 50 |
| 6 · Slalom | 0/3; 42 | 0/3; 52 |
| 7 · Gauntlet+ | 3/3; 100 | 2/3; 98 |
| 8 · Icy slope | 3/3; 100 | 0/3; 83 |
| 9 · The gate | 0/3; 33 | 0/3; 50 |
| 10 · Everything | 3/3; 100 | 0/3; 55 |

Outcomes:

- MAP · Haiku 5.5: reached 22, agent_gave_up 5, timeout 3
- CAMERA · Haiku 5.5: reached 15, timeout 10, agent_gave_up 4, wall_timeout 1
