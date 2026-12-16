# Vision experiment: MAP vs CAMERA

100 runs; layouts 1..8, 1 rep(s); turn-based rounds of 90 s; label `ladder check, no model`.

| condition | runs | success (95 % CI) | mean score | falls / run | orders / run | vetoes+halts / run | sim s (successes) |
|---|---:|---|---:|---:|---:|---:|---:|
| planner | 50 | 37/50 = 74 % (60-84) | 88 | 0.14 | 11.8 | 1.3 | 32 |
| straight | 50 | 0/50 = 0 % (0-7) | 31 | 0.00 | 1.0 | 0.0 | - |

Per layout (successes over reps):

| layout | planner | straight |
|---|---:|---:|
| 1 | 7/10 | 0/10 |
| 2 | 9/10 | 0/10 |
| 3 | 7/10 | 0/10 |
| 4 | 7/10 | 0/10 |
| 5 | 7/10 | 0/10 |

Per level (successes / runs; mean score):

| level | planner | straight |
|---|---:|---:|
| 1 · Open field | 5/5; 100 | 0/5; 53 |
| 2 · Steps | 5/5; 100 | 0/5; 66 |
| 3 · The hill | 4/5; 90 | 0/5; 44 |
| 4 · Thin ice | 5/5; 100 | 0/5; 27 |
| 5 · Wall and pit | 5/5; 100 | 0/5; 26 |
| 6 · Slalom | 5/5; 100 | 0/5; 16 |
| 7 · Gauntlet+ | 3/5; 92 | 0/5; 18 |
| 8 · Icy slope | 2/5; 59 | 0/5; 29 |
| 9 · The gate | 1/5; 64 | 0/5; 16 |
| 10 · Everything | 2/5; 79 | 0/5; 13 |

Outcomes:

- planner: reached 37, agent_gave_up 10, timeout 3
- straight: agent_gave_up 50
