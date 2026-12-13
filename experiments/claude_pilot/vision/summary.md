# Vision experiment: MAP vs CAMERA

32 runs; layouts 1..8, 2 rep(s); turn-based rounds of 90 s; label `haiku-5-5 low effort`.

| condition | runs | success (95 % CI) | mean score | falls / run | orders / run | vetoes+halts / run | sim s (successes) |
|---|---:|---|---:|---:|---:|---:|---:|
| MAP · Haiku 5.5 | 16 | 15/16 = 94 % (72-99) | 95 | 0.00 | 3.7 | 0.4 | 25 |
| CAMERA · Haiku 5.5 | 16 | 5/16 = 31 % (14-56) | 80 | 0.19 | 7.8 | 2.6 | 40 |

Model use (LLM conditions):

| condition | model | effort | calls / run | input tok / run | cache-read tok / run | output tok / run | model turn s | first token s | wall s / run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MAP · Haiku 5.5 | claude-haiku-5-5 | low | 6.8 | 16 | 56057 | 1953 | 2.1 | 0.49 | 25 |
| CAMERA · Haiku 5.5 | claude-haiku-5-5 | low | 17.1 | 37 | 215402 | 4343 | 1.6 | 0.45 | 54 |

Per layout (successes over reps):

| layout | MAP · Haiku 5.5 | CAMERA · Haiku 5.5 |
|---|---:|---:|
| 1 | 2/2 | 1/2 |
| 2 | 2/2 | 0/2 |
| 3 | 1/2 | 1/2 |
| 4 | 2/2 | 0/2 |
| 5 | 2/2 | 2/2 |
| 6 | 2/2 | 1/2 |
| 7 | 2/2 | 0/2 |
| 8 | 2/2 | 0/2 |

Outcomes:

- MAP · Haiku 5.5: reached 15, agent_gave_up 1
- CAMERA · Haiku 5.5: timeout 9, reached 5, agent_gave_up 2
