# Vision experiment: MAP vs CAMERA

30 runs; layouts 1..10, 1 rep(s); turn-based rounds of 90 s; label `calibration, no model`.

| condition | runs | success (95 % CI) | mean score | falls / run | orders / run | vetoes+halts / run | sim s (successes) |
|---|---:|---|---:|---:|---:|---:|---:|
| planner | 10 | 10/10 = 100 % (72-100) | 100 | 0.00 | 10.5 | 0.0 | 32 |
| straight | 10 | 0/10 = 0 % (0-28) | 30 | 0.00 | 1.0 | 0.0 | - |
| straight_x3 | 10 | 1/10 = 10 % (2-40) | 47 | 0.00 | 2.6 | 0.6 | 22 |

Per layout (successes over reps):

| layout | planner | straight | straight_x3 |
|---|---:|---:|---:|
| 1 | 1/1 | 0/1 | 0/1 |
| 2 | 1/1 | 0/1 | 0/1 |
| 3 | 1/1 | 0/1 | 0/1 |
| 4 | 1/1 | 0/1 | 0/1 |
| 5 | 1/1 | 0/1 | 0/1 |
| 6 | 1/1 | 0/1 | 1/1 |
| 7 | 1/1 | 0/1 | 0/1 |
| 8 | 1/1 | 0/1 | 0/1 |
| 9 | 1/1 | 0/1 | 0/1 |
| 10 | 1/1 | 0/1 | 0/1 |

Outcomes:

- planner: reached 10
- straight: agent_gave_up 10
- straight_x3: agent_gave_up 9, reached 1
