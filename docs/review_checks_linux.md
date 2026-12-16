# Review checks to run on the Linux machine (2026-12-14)

A reviewer read the course paper and asked for three checks that need the Isaac data, the checkpoints in `logs/`
or the per-env run files. The Windows side has already rewritten the paper text for everything else. Do the three tasks
below, put everything in `experiments/review_checks/` (one README with the numbers, scripts next to it), and commit.
Do **not** change `export/models/`, `configs/robot_interface.yaml`, `isaac/closed_loop_summary.py` outputs or any
deployed number; new scripts only. Report back only what is asked, with the exact numbers.

Environment: `PY=~/miniforge3/envs/env_isaaclab/bin/python`, run from the repo root, one GPU job at a time.

## Task 1. Probability calibration of the fall head (required)

**Why.** The paper reports AUROC (0.97–0.997) for the fall head, and the safety layer uses a threshold on its
probability (the pilot's veto rejects an order if P(fall within 1 s) > 0.5). AUROC says nothing about whether the
probabilities are right. The reviewer asks for a reliability plot or an expected calibration error (ECE).

**What.**
- Model: the deployed one, `logs/wm/2026-11-07_22-45-27_w4_wm_nominal/model_fall.pt` (ensemble mean of the 5 members'
  fall probabilities, as in `models/world_model/evaluate.py` and the ONNX export; check which one the export uses and
  say so).
- Horizons: 25 steps (0.5 s) and 50 steps (1 s). The veto uses the 1 s one.
- Splits, exactly as `evaluate.py` builds the AUROC table (same masks: censored labels and noisy-action envs excluded):
  full-randomization val envs of `w4_train` (every 23rd env), `w4_clean`, `w4_events`, `w4_events_pits` (out of
  distribution, half deceived). Also report by policy (v1 / v2) on the pooled set.
- Metrics per split and horizon: base rate, Brier score, ECE with 15 equal-width bins and with 15 equal-mass bins
  (state which one the paper should quote; equal-mass is the safer one because falls are rare), and the numbers at the
  decision threshold 0.5: precision (share of steps with P > 0.5 that are followed by a fall within the horizon), recall
  (share of fall steps with P > 0.5), and how many steps are above 0.5.
- Figure: reliability diagram (predicted vs observed frequency, log or linear axis, whichever shows the low range, with
  the bin counts or a histogram below), 0.5 s and 1 s, the four splits as lines. A single clean panel pair, readable at
  one column width (3.3 in). `experiments/review_checks/fall_calibration.png`.
- If the ECE is not small (say above 0.02 on the in-distribution splits), also fit Platt scaling and isotonic
  regression on the val envs only, and report the ECE of both on the other splits. **Do not deploy either**; just report.
- The training run's own note says the early-stopped refit "fixes the probability calibration as well"
  (`experiments/w4_wm_ensemble/README.md`): say whether the numbers confirm that.
- One caveat to measure if it is cheap: the veto uses the probability along the model's *imagined* rollout, not along the
  recorded states. If `models/world_model` can roll the model open-loop over the recorded actions (the ghost path does),
  compute the same ECE for the 1 s head at the first imagined step and at the end of a 50-step open-loop rollout on
  `w4_events`. If that is more than a short script, skip it and say so.

## Task 2. Robustness of the bootstrap intervals in experiment 1 (required for the Isaac data, best effort for Unity)

**What the paper now says.** For each environment the survival difference between two arms is averaged over the 3 seeds;
environments are then resampled with replacement (4000 resamples, per policy and event); percentile 95 % CI and a
two-sided bootstrap p; Holm over the 8 pre-registered tests. Seeds are not a resampling level, and environments on the
same terrain tile are treated as independent. The reviewer asks whether the intervals account for variation between
seeds and for environments that share a terrain set-up.

**What to run** (new script, e.g. `isaac/closed_loop_robustness.py`, importing from `isaac/closed_loop_summary.py` so the
pairing and the "alive at the event in every arm" rule are identical; first assert that its plain env bootstrap
reproduces the CIs and p values in `experiments/w8_closed_loop/isaac/summary_events_test.md` bit for bit):
1. **Cluster bootstrap by terrain tile.** Resample tiles (the 8 m tiles of the 10 × 20 grid; map env index → tile from the
   run's terrain table / `meta.json`; say how you got it) with replacement, then take all the environments of the chosen
   tiles. Same 4000 resamples, same Holm family.
2. **Two-level bootstrap over seeds and environments.** Resample the 3 seeds, then environments inside; report how much
   wider it is. With only 3 seeds this is crude, so also give:
3. **Per-seed estimates.** For each of the 8 tests, the effect (hold vs none, hold vs yoked) of each seed separately
   with its own env-bootstrap CI, so that the paper can say whether the three seeds agree in sign and size.
4. A table: for the 8 pre-registered tests, point estimate, CI and Holm p under the original, (1) and (2); and whether
   any conclusion (significant after Holm / not) changes. Also say how many distinct tiles each cell has (the effective
   number of clusters).
5. **Unity** (`experiments/w8_closed_loop/unity`): first check how robots map to terrain tiles and slots across the 3
   seeds (the summary pairs row i across arms, and averages row i over seeds). State whether row i is the same tile in
   every seed in Unity as it is in Isaac ("env i sits on the same tile in every rollout seed" in the docstring). If
   tiles are recoverable, repeat 1 and 3; if not, do 3 only and say so. This decides one sentence of the paper
   ("Unity uses the same scheme over robot slots").
6. Also report the GPU-solver noise floor the paper quotes (about ±0.5 points for paired differences, from
   `experiments/w8_closed_loop/isaac/determinism`): confirm the number and what it was measured on.

## Task 3. Numbers the paper quotes; confirm or correct (required, quick)

The paper text (Windows side) now says the following. Check each against the run files and `logs/` and correct me if a
number is off; do not just agree.
- Dynamics training data: `w4_train_nominal`, 4096 envs × 1500 steps = 6.1 M recorded steps; every 23rd env held out
  (4 %); fall head refit on `w4_train` (same size), early-stopped on the val-env BCE. From the run's `run_info.json` /
  `history.json` give: number of training windows and validation windows (the `[wm] ... train windows` line), total
  iterations, passes, final learning rate, weight decay (1e-5), best-checkpoint iteration (102 000?), wall time (37 min),
  and the refit's best iteration (2 000?).
- The 64-configuration selection used the `events` split for detection; the paper says the chosen detector scores
  **0.829** mean key-event detection on `events` (`experiments/w5_surprisal/results.json`
  `surprisal.best.key_detect_mean`) and **0.833** on a fresh copy, `w7_events_test`. Reproduce the second number for the
  deployed detector (the single deployed model, seed 0, **not** the 3-seed mean in `experiments/w7_acov/`; the 0.833 in
  `experiments/w7_acov/README.md` is from the November one-model pipeline check, `w7_jepa_wm/pilots/report_A_pipeline_check.json`).
  If it is not 0.833 for exactly that model and detector, give the right number.
- False-alarm budget, Isaac, half B of `w4_clean`: the paper says 1.28× the target for v1 and 0.61× for v2. Give the raw
  alarm counts and scored-step counts behind them, and the exact Poisson 95 % intervals. Same for the full terrain mix.
- "About 1.5 alarms per ten minutes for v2 on a held-out terrain set with deep pits": this is `w6_geo_test`, A, in the
  `experiments/w7_acov/README.md` table (1.49). Confirm it is the deployed model and detector, and give the v1 value
  and the counts as well.
- Also confirm: the spike threshold is the 1 − 1/60 000 quantile of the clean residuals (16.1 for v1, 16.3 for v2), so
  the spike detector alone uses half the budget, and the false alarms are counted on the **combined** alarm stream
  (an alarm step from either detector, excluding alarms within 50 steps before a fall and the first 25 steps of an
  episode). Say if the code does anything different (for example counting alarm onsets instead of alarm steps).

## Report back

A short summary (numbers, file paths, anything that contradicts the list above) so that the Windows side can finish
the paper text. Commit with a message such as `Review checks: fall-head calibration, bootstrap robustness, quoted
numbers`; do not push unless asked.
