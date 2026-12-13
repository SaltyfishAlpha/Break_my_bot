# Vision experiment: MAP vs CAMERA

2 runs; layouts 1..1, 1 rep(s); turn-based rounds of 90 s; label `quick check`.

| condition | runs | success (95 % CI) | mean score | falls / run | orders / run | vetoes+halts / run | sim s (successes) |
|---|---:|---|---:|---:|---:|---:|---:|
| MAP · Haiku 5.5 | 1 | 1/1 = 100 % (21-100) | 100 | 0.00 | 4.0 | 0.0 | 28 |
| CAMERA · Haiku 5.5 | 1 | 1/1 = 100 % (21-100) | 100 | 1.00 | 4.0 | 0.0 | 56 |

Model use (LLM conditions):

| condition | model | effort | calls / run | input tok / run | cache-read tok / run | output tok / run | model turn s | first token s | wall s / run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MAP · Haiku 5.5 | claude-haiku-5-5 | low | 5.0 | 10 | 11804 | 1463 | 2.0 | 0.00 | 16 |
| CAMERA · Haiku 5.5 | claude-haiku-5-5 | low | 7.0 | 14 | 25269 | 1697 | 1.7 | 0.00 | 26 |

Per layout (successes over reps):

| layout | MAP · Haiku 5.5 | CAMERA · Haiku 5.5 |
|---|---:|---:|
| 1 | 1/1 | 1/1 |

Outcomes:

- MAP · Haiku 5.5: reached 1
- CAMERA · Haiku 5.5: reached 1
