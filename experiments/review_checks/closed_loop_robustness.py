"""Review check, task 2 of docs/review_checks_linux.md: how robust are experiment 1's bootstrap intervals?

Original scheme (isaac/closed_loop_summary.py): per env, the survival difference between two arms is averaged over the
seeds; envs are resampled with replacement (4000 resamples per policy and event); percentile 95 % CI; two-sided
bootstrap p; Holm over the 8 pre-registered tests. This script reuses that module's loading, pairing and
"alive at the event in every arm" rule (event_tables), and adds:
  0. a re-implementation of the plain env bootstrap, asserted equal to summary.json / summary_events_test.md;
  1. a cluster bootstrap by terrain tile (Isaac: spawn tile from isaac_events_test_tiles.json, written by
     isaac_tile_map.py; Unity: the robot slots that share a tile in every seed, e mod 36), and, Isaac only, a coarser
     2 x 2-tile block cluster (robots walk off their spawn tile during the 20 s episode);
  2. a two-level bootstrap: seeds with replacement, then envs with replacement inside each drawn seed;
  3. per-seed estimates with their own env-bootstrap CIs;
  6. the GPU-solver noise floor (v1 envs of surprisal-reset vs none, a no-op for v1) and the determinism repeat.
Pure numpy; writes task2_bootstrap.md / task2_bootstrap.json next to this file.

  env -u PYTHONPATH PYTHONPATH=. python experiments/review_checks/closed_loop_robustness.py
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np

import isaac.closed_loop_summary as cls
from isaac.closed_loop_summary import PRIMARY, PRIMARY_EVENTS, event_tables, holm, key_seed

HERE = Path(__file__).parent
ISAAC = Path("experiments/w8_closed_loop/isaac")
UNITY = Path("experiments/w8_closed_loop/unity")
B = 4000
ALPHA = 0.05
UNITY_TILES = 36  # ClosedLoopEval.Options.TilesPerSide = 6 -> 6 x 6 arena; robot e on tiles[order[e % 36]]


# --- bootstraps ---------------------------------------------------------------------------------------------
def _ci_p(bs: np.ndarray) -> tuple[float, float, float]:
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return float(lo), float(hi), max(p, 1.0 / len(bs))


def env_boot(x: np.ndarray, seed: int) -> dict:
    """The original scheme, written out again (must equal closed_loop_summary.boot_ci)."""
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    lo, hi, p = _ci_p(bs)
    return {"diff": float(x.mean()), "ci": [lo, hi], "p": p, "n": int(len(x))}


def cluster_boot(x: np.ndarray, clusters: np.ndarray, seed: int) -> dict:
    """Resample clusters with replacement, take all their envs; statistic = mean over the envs drawn."""
    ok = ~np.isnan(x)
    x, c = x[ok], clusters[ok]
    uc, inv = np.unique(c, return_inverse=True)
    sums, cnt = np.bincount(inv, weights=x), np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uc), size=(B, len(uc)))
    bs = sums[pick].sum(1) / cnt[pick].sum(1)
    lo, hi, p = _ci_p(bs)
    return {"diff": float(x.mean()), "ci": [lo, hi], "p": p, "n": int(len(x)), "clusters": int(len(uc)),
            "envs_per_cluster_max": int(cnt.max())}


def two_level_boot(d: np.ndarray, seed: int) -> dict:
    """d [S, n]: per-seed differences (NaN = not in that seed's comparison set). Draw S seeds with replacement, then
    the envs of each drawn seed with replacement; statistic = mean over the drawn seeds of their env means."""
    vals = [row[~np.isnan(row)] for row in d]
    S = len(vals)
    rng = np.random.default_rng(seed)
    seed_pick = rng.integers(0, S, size=(B, S))
    env_means = np.empty((B, S))
    for j in range(S):  # the j-th draw of every resample
        for s in range(S):
            k = seed_pick[:, j] == s
            if k.any():
                v = vals[s]
                env_means[k, j] = v[rng.integers(0, len(v), size=(int(k.sum()), len(v)))].mean(1)
    bs = env_means.mean(1)
    lo, hi, p = _ci_p(bs)
    return {"diff": float(np.mean([v.mean() for v in vals])), "ci": [lo, hi], "p": p,
            "seed_means": [float(v.mean()) for v in vals]}


# --- data -----------------------------------------------------------------------------------------------------
def load_with_env_ids(root: Path) -> tuple[list[dict], dict]:
    """load_runs, plus each merged run's original env ids (Unity merges one run per event; ids repeat per policy)."""
    real = cls.merge_event_runs
    cls.merge_event_runs = lambda runs: runs
    try:
        raw = cls.load_runs(root)
    finally:
        cls.merge_event_runs = real
    groups: dict = {}
    for r in raw:
        groups.setdefault((r["terrain"], r["label"], r["seed"]), []).append(r)
    env_ids = {k: np.concatenate([r["cols"]["env"] for r in sorted(rs, key=lambda r: r["cols"]["event"][0])])
               for k, rs in groups.items()}
    return real(raw), env_ids


def per_seed_diff(ev: dict, a: str, b: str, m: np.ndarray) -> np.ndarray:
    """[S, n] survival differences a - b per seed on the cell m, NaN outside that seed's comparison set."""
    arms, common = ev["_arms"], ev["_common"]
    out = []
    for s in ev["seeds"]:
        sa = 1.0 - (arms[a][s]["cols"]["fell_after_event"] == 1)
        sb = 1.0 - (arms[b][s]["cols"]["fell_after_event"] == 1)
        out.append(np.where(common[s], sa - sb, np.nan)[m])
    return np.array(out)


def analyse(ev: dict, clusters: dict[str, np.ndarray], label: str) -> list[dict]:
    """The 8 pre-registered tests under every scheme. clusters: scheme name -> cluster id per row."""
    per_env, policy, event = ev["_per_env"], ev["_policy"], ev["_event"]
    rows = []
    for p in ("v1", "v2"):
        for e in PRIMARY_EVENTS:
            m = (policy == p) & (event == e)
            for a, b in PRIMARY:
                x = per_env(a, "survival", b)[m]
                ks = key_seed(p, e, a, b, "test")
                r = {"engine": label, "policy": p, "event": e, "arm": a, "vs": b, "original": env_boot(x, ks)}
                for name, cl in clusters.items():
                    r[name] = cluster_boot(x, cl[m], key_seed(p, e, a, b, "test", name))
                d = per_seed_diff(ev, a, b, m)
                r["two_level"] = two_level_boot(d, key_seed(p, e, a, b, "test", "two_level"))
                r["per_seed"] = []
                for i, s in enumerate(ev["seeds"]):
                    r["per_seed"].append({"seed": s, **env_boot(d[i], key_seed(p, e, a, b, "test", "seed", s))})
                signs = {int(np.sign(q["diff"])) for q in r["per_seed"]}
                r["seeds_agree_in_sign"] = len(signs) == 1
                rows.append(r)
    for scheme in ["original", *clusters, "two_level"]:
        for r, adj in zip(rows, holm([r[scheme]["p"] for r in rows])):
            r[scheme]["p_holm"] = adj
            r[scheme]["sig_holm"] = bool(adj < ALPHA)
    return rows


def check_original(rows: list[dict], ev: dict, summary_json: Path, summary_md: Path, terrain: str):
    """The re-implemented env bootstrap must equal event_tables and the saved summary, bit for bit."""
    saved = json.loads(summary_json.read_text())[terrain]["tests"]
    md = summary_md.read_text()
    assert len(saved) == len(rows) == len(ev["tests"]) == 8
    for r, t, s in zip(rows, ev["tests"], saved):
        o = r["original"]
        for ref in (t, s):
            assert (ref["policy"], ref["event"], ref["arm"], ref["vs"]) == (r["policy"], r["event"], r["arm"], r["vs"])
            assert ref["diff"] == o["diff"] and list(ref["ci"]) == o["ci"] and ref["p"] == o["p"], (ref, o)
            assert ref["p_holm"] == o["p_holm"], (ref["p_holm"], o["p_holm"])
        line = (f"| {r['policy']} | {r['event']} | {r['arm']} | {r['vs']} | {100 * o['diff']:+.1f} | "
                f"[{100 * o['ci'][0]:+.1f}, {100 * o['ci'][1]:+.1f}] | {o['p']:.4f} | {o['p_holm']:.4f} |")
        assert line in md, line


def unity_group_check(ev: dict, groups: np.ndarray) -> dict:
    """Do the slots that share a tile (e mod 36) walk alike? Between-group share of the variance of post-event speed
    (none arm, per seed and policy, residual after the event means), against random partitions of the same sizes."""
    arms, policy, event = ev["_arms"], ev["_policy"], ev["_event"]
    rng = np.random.default_rng(0)
    out = []
    for s in ev["seeds"]:
        c = arms["none"][s]["cols"]
        speed = np.where(c["post_steps"] > 50, c["dist_post_m"] / np.maximum(c["post_steps"], 1) / 0.02, np.nan)
        for p in ("v1", "v2"):
            k = (policy == p) & np.isfinite(speed)
            v = speed[k].copy()
            for e in np.unique(event[k]):
                v[event[k] == e] -= v[event[k] == e].mean()
            g = groups[k]

            def share(gr):
                means = np.array([v[gr == u].mean() for u in np.unique(gr)])
                sizes = np.array([(gr == u).sum() for u in np.unique(gr)])
                return float((sizes * means ** 2).sum() / (v ** 2).sum())

            obs = share(g)
            null = [share(rng.permutation(g)) for _ in range(500)]
            out.append({"seed": s, "policy": p, "between_share": obs, "null_mean": float(np.mean(null)),
                        "null_max": float(np.max(null)), "p_perm": float(np.mean(np.array(null) >= obs))})
    return {"rows": out}


def noise_floor() -> dict:
    """v1 envs, surprisal-reset vs none (reset is a no-op for v1), per seed; and the exact repeat of none seed 0."""
    def read(path: Path) -> list[dict]:
        with gzip.open(path, "rt") as fh:
            return list(csv.DictReader(fh))

    out = {"per_seed": []}
    for s in (0, 1, 2):
        a = read(ISAAC / f"runs/ev_none_s{s}/per_env.csv.gz")
        b = read(ISAAC / f"runs/ev_surprisal-reset_s{s}/per_env.csv.gz")
        assert [r["env"] for r in a] == [r["env"] for r in b]
        v1 = [(ra, rb) for ra, rb in zip(a, b) if ra["policy"] == "v1"]
        n_fall = sum(ra["fall_step"] != rb["fall_step"] for ra, rb in v1)
        n_dist = sum(ra["dist_post_m"] != rb["dist_post_m"] for ra, rb in v1)
        n_dist_total = sum(ra["dist_total_m"] != rb["dist_total_m"] for ra, rb in v1)
        both = [(ra, rb) for ra, rb in v1 if ra["alive_at_event"] == rb["alive_at_event"] == "1"]
        pooled = float(np.mean([rb["fell_after_event"] == "0" for _, rb in both]) - np.mean([ra["fell_after_event"] == "0" for ra, _ in both]))
        per_event = {}
        for e in sorted({ra["event"] for ra, _ in v1}):
            pair = [(ra, rb) for ra, rb in v1 if ra["event"] == e and ra["alive_at_event"] == rb["alive_at_event"] == "1"]
            sa = np.mean([ra["fell_after_event"] == "0" for ra, _ in pair])
            sb = np.mean([rb["fell_after_event"] == "0" for _, rb in pair])
            per_event[e] = {"n": len(pair), "survival_none": float(sa), "survival_reset": float(sb), "diff": float(sb - sa),
                            "discordant_envs": int(sum(ra["fell_after_event"] != rb["fell_after_event"] for ra, rb in pair))}
        out["per_seed"].append({"seed": s, "v1_envs": len(v1), "fall_step_differs": n_fall, "dist_post_differs": n_dist,
                                "dist_total_differs": n_dist_total, "pooled_diff": pooled, "per_event": per_event,
                                "max_abs_diff_pp": 100 * max(abs(q["diff"]) for q in per_event.values())})
    out["seed_mean_diff_pp"] = {e: 100 * float(np.mean([q["per_event"][e]["diff"] for q in out["per_seed"]]))
                                for e in out["per_seed"][0]["per_event"]}
    a = read(ISAAC / "runs/ev_none_s0/per_env.csv.gz")
    r = read(ISAAC / "determinism/runs/ev_none_s0_repeat/per_env.csv.gz")
    cols = [k for k in a[0] if k != "run_id"]
    out["repeat_none_s0"] = {"envs": len(a), "rows_identical_except_run_id": sum(all(x[k] == y[k] for k in cols) for x, y in zip(a, r))}
    return out


# --- output ---------------------------------------------------------------------------------------------------
def fmt(t: dict) -> str:
    return f"{100 * t['diff']:+.1f} [{100 * t['ci'][0]:+.1f}, {100 * t['ci'][1]:+.1f}]"


def table(rows: list[dict], schemes: list[tuple[str, str]]) -> list[str]:
    head = "| policy | event | vs | " + " | ".join(f"{t} Δ [CI] | {t} p Holm" for _, t in schemes) + " |"
    L = [head, "|" + "---|" * (3 + 2 * len(schemes))]
    for r in rows:
        cells = []
        for key, _ in schemes:
            t = r[key]
            cells += [fmt(t), f"{t['p_holm']:.4f}{' *' if t['sig_holm'] else ''}"]
        L.append(f"| {r['policy']} | {r['event']} | {r['vs']} | " + " | ".join(cells) + " |")
    return L


def changes(rows: list[dict], schemes: list[str]) -> list[str]:
    out = []
    for r in rows:
        for s in schemes:
            if r[s]["sig_holm"] != r["original"]["sig_holm"]:
                out.append(f"{r['policy']} {r['event']} vs {r['vs']}: {s} "
                           f"{'significant' if r[s]['sig_holm'] else 'not significant'} (Holm p {r[s]['p_holm']:.4f}, "
                           f"original {r['original']['p_holm']:.4f})")
    return out


def width_ratio(rows: list[dict], scheme: str) -> list[float]:
    return [(r[scheme]["ci"][1] - r[scheme]["ci"][0]) / (r["original"]["ci"][1] - r["original"]["ci"][0]) for r in rows]


def per_seed_table(rows: list[dict]) -> list[str]:
    L = ["| policy | event | vs | seed 0 | seed 1 | seed 2 | signs agree |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['policy']} | {r['event']} | {r['vs']} | " + " | ".join(fmt(q) for q in r["per_seed"])
                 + f" | {'yes' if r['seeds_agree_in_sign'] else 'no'} |")
    return L


def main():
    res = {}
    L = ["# Task 2: robustness of experiment 1's bootstrap intervals", "",
         "Written by `closed_loop_robustness.py` (tile map: `isaac_tile_map.py` → `isaac_events_test_tiles.json`). "
         f"Survival differences in pp, 95 % percentile CIs, {B} resamples; Holm over the 8 pre-registered tests within each "
         "scheme; `*` = significant after Holm at 0.05.", ""]

    # ---- Isaac
    runs, _ = load_with_env_ids(ISAAC)
    ev = event_tables([r for r in runs if r["terrain"] == "events_test"])
    tm = json.loads((HERE / "isaac_events_test_tiles.json").read_text())
    tile = np.array(tm["tile"])
    assert len(tile) == len(ev["_policy"])
    nc = tm["num_cols"]
    block = (tile // nc // 2) * (nc // 2) + (tile % nc) // 2
    rows = analyse(ev, {"tile": tile, "block": block}, "isaac")
    check_original(rows, ev, ISAAC / "summary.json", ISAAC / "summary_events_test.md", "events_test")
    res["isaac"] = {"tests": rows, "tile_map": {k: v for k, v in tm.items() if k not in ("tile", "tile_type")}}
    sc = [("original", "envs"), ("tile", "tiles"), ("block", "2×2 blocks"), ("two_level", "seeds+envs")]
    L += ["## Isaac (`experiments/w8_closed_loop/isaac`, events_test, 4095 envs, seeds 0-2)", "",
          "**Check:** the re-implemented env bootstrap reproduces every Δ, CI, p and Holm p of `summary.json` and "
          "`summary_events_test.md` exactly (asserted).", "",
          "**Tile map.** The runs do not record tiles. Isaac Lab assigns them once at scene creation: column "
          "= floor(i / (N / 20)), row = `torch.randint(0, 10, (N,))` on the CUDA generator after `configure_seed(310)`. Falls "
          "keep the env on its tile, and the rollout seed is applied after the draw, so env i has the same spawn tile in every "
          f"seed and arm. The generator's Philox offset at the draw ({tm['philox_offset']}) was found on the collector run of "
          "the same split (`logs/wm_data/w7_events_test`, 4096 envs, terrain seed 310): it reproduces "
          f"{tm['collector_rows_reproduced']} recorded t = 0 tiles. The 4095-env draw is the prefix of the 4096 one. Checked "
          f"on experiment 1's own data: the per-tile walking speed correlates {tm['speed_check']['tile_speed_corr']:.3f} with "
          f"the collector's, against at most {tm['speed_check']['null_max']:.3f} (mean "
          f"{tm['speed_check']['null_mean']:.3f}) for {tm['speed_check']['null_n']} random row maps.", "",
          "The tile is the spawn tile. Robots walk off it during the 20 s episode, so 2 × 2-tile blocks (50 clusters in all) "
          "are a coarser check.", ""]
    L += table(rows, sc)
    L += ["", "Envs and clusters per cell (envs alive at the event in every arm, at least one seed):", "",
          "| policy | event | vs | envs | distinct tiles | max envs per tile | 2×2 blocks |", "|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['policy']} | {r['event']} | {r['vs']} | {r['original']['n']} | {r['tile']['clusters']} | "
                 f"{r['tile']['envs_per_cluster_max']} | {r['block']['clusters']} |")
    wt, wb, w2 = width_ratio(rows, "tile"), width_ratio(rows, "block"), width_ratio(rows, "two_level")
    ch = changes(rows, ["tile", "block", "two_level"])
    L += ["", f"CI width relative to the original: tiles {min(wt):.2f}–{max(wt):.2f}, blocks {min(wb):.2f}–{max(wb):.2f}, "
          f"seeds + envs {min(w2):.2f}–{max(w2):.2f}.", "",
          "**Conclusions that change after Holm:** " + ("; ".join(ch) if ch else "none."), "",
          "**Per seed** (env bootstrap inside each seed):", ""]
    L += per_seed_table(rows)
    res["isaac"]["width_ratio"] = {"tile": wt, "block": wb, "two_level": w2}
    res["isaac"]["holm_changes"] = ch

    # ---- Unity
    runs_u, env_ids = load_with_env_ids(UNITY)
    ru = [r for r in runs_u if r["terrain"] == "unity_flat_rough"]
    ev_u = event_tables(ru)
    ids = None
    for r in ru:
        e_ids = env_ids[(r["terrain"], r["label"], r["seed"])]
        if ids is None:
            ids = e_ids
        assert np.array_equal(ids, e_ids), "robot ids differ between arms or seeds at the same row"
    groups = ids % UNITY_TILES
    rows_u = analyse(ev_u, {"slot_group": groups}, "unity")
    check_original(rows_u, ev_u, UNITY / "summary.json", UNITY / "summary_unity_flat_rough.md", "unity_flat_rough")
    gc = unity_group_check(ev_u, groups)
    res["unity"] = {"tests": rows_u, "group_check": gc}
    L += ["", "## Unity (`experiments/w8_closed_loop/unity`, 128 robots per policy, seeds 0-2)", "",
          "**Check:** the re-implemented env bootstrap reproduces `summary.json` / `summary_unity_flat_rough.md` exactly "
          "(asserted).", "",
          "**Robots and tiles** (`unity/Assets/Scripts/Editor/ClosedLoopEval.cs`, `UnityEval.TileLayout` / `TileOrder`):",
          "- Every (seed, event, arm) is one headless world, a 6 × 6 arena of 8 m tiles. `TileLayout(6, seed)` draws each "
          "tile's type (half flat, the rest random rough at difficulty 0–0.5) from `System.Random(seed)`.",
          "- Robot e of each policy stands on `tiles[TileOrder(36, seed)[e % 36]]`, a shuffle seeded by seed + 7. Its spawn "
          "offset, yaw, dynamics, command and push come from `EnvDraw.Sample(seed, e)`.",
          "- Within a seed, robot e is on the same tile in every arm and event. **Across seeds it is not**: the arena and the "
          "order are redrawn. So a row of the summary is a robot slot, and its seed average mixes three terrain draws.",
          "- Slots with the same e mod 36 share a tile in every seed (3–4 per policy). They are the cluster used below "
          "(36 clusters per cell). With the tile ids, \"same tile\" across seeds is not defined, so this is the natural cluster.",
          "- Check that the grouping is real: within each seed and policy, the groups explain this share of the "
          "event-centred post-event speed (none arm), against random partitions of the same sizes:", ""]
    L += ["| seed | policy | between-group share | null mean | null max | p |", "|---|---|---:|---:|---:|---:|"]
    L += [f"| {g['seed']} | {g['policy']} | {g['between_share']:.3f} | {g['null_mean']:.3f} | {g['null_max']:.3f} | {g['p_perm']:.3f} |"
          for g in gc["rows"]]
    sc_u = [("original", "robot slots"), ("slot_group", "tile groups"), ("two_level", "seeds+robots")]
    L += [""] + table(rows_u, sc_u)
    wg, w2u = width_ratio(rows_u, "slot_group"), width_ratio(rows_u, "two_level")
    chu = changes(rows_u, ["slot_group", "two_level"])
    L += ["", f"Robots per cell: {min(r['original']['n'] for r in rows_u)}–{max(r['original']['n'] for r in rows_u)}; "
          f"tile groups per cell: {min(r['slot_group']['clusters'] for r in rows_u)}–{max(r['slot_group']['clusters'] for r in rows_u)}. "
          f"CI width relative to the original: tile groups {min(wg):.2f}–{max(wg):.2f}, seeds + robots {min(w2u):.2f}–{max(w2u):.2f}.", "",
          "**Conclusions that change after Holm:** " + ("; ".join(chu) if chu else "none."), "", "**Per seed:**", ""]
    L += per_seed_table(rows_u)
    res["unity"]["width_ratio"] = {"slot_group": wg, "two_level": w2u}
    res["unity"]["holm_changes"] = chu

    # ---- noise floor
    nf = noise_floor()
    res["noise_floor"] = nf
    L += ["", "## GPU-solver noise floor (Isaac)", "",
          f"- **Exact repeat** (`isaac/determinism/runs/ev_none_s0_repeat` vs `runs/ev_none_s0`): "
          f"{nf['repeat_none_s0']['rows_identical_except_run_id']} of {nf['repeat_none_s0']['envs']} rows are identical. "
          "Repeating a run with the same scene gives no noise.",
          "- **The ±0.5 pp is not measured in `determinism/`.** It comes from `surprisal-reset` vs `none` on the v1 envs "
          "(the history reset is a no-op for v1, but the v2 envs in the same scene move differently, which changes the "
          "contact ordering of the GPU solver; `experiments/w8_closed_loop/README.md`, \"Cross-env noise floor\"):", "",
          "| seed | v1 envs | fall step differs | distance (whole run / after the event) differs | Δ survival, 7 events pooled (pp) | max \\|Δ survival\\| in one event (pp) |",
          "|---|---:|---:|---:|---:|---:|"]
    for q in nf["per_seed"]:
        L.append(f"| {q['seed']} | {q['v1_envs']} | {q['fall_step_differs']} | {q['dist_total_differs']} / {q['dist_post_differs']} | "
                 f"{100 * q['pooled_diff']:+.2f} | {q['max_abs_diff_pp']:.2f} |")
    sm = nf["seed_mean_diff_pp"]
    worst = max(((q["seed"], e, v) for q in nf["per_seed"] for e, v in q["per_event"].items()), key=lambda t: abs(t[2]["diff"]))
    cells = [v for q in nf["per_seed"] for v in q["per_event"].values()]
    small = sum(abs(v["diff"]) * v["n"] <= 1 + 1e-9 for v in cells)
    L += ["", f"- Per (seed, event) cell of about 194 v1 envs, the net change is at most one env (|Δ| ≤ 0.52 pp) in {small} of "
          f"{len(cells)} cells. The largest is seed {worst[0]} {worst[1]}: {100 * worst[2]['diff']:+.2f} pp "
          f"({worst[2]['discordant_envs']} discordant envs).",
          "- Averaged over the 3 seeds, as the paper's paired differences are: "
          + ", ".join(f"{e} {v:+.2f}" for e, v in sm.items()) + " pp.",
          "- So \"about ±0.5 pp for paired differences\" holds for the 3-seed averages. It was measured on v1 only, "
          "on events_test, 1365 v1 envs per seed."]
    # ---- summary at the top
    def rng_(xs):
        return f"{min(xs):.2f}–{max(xs):.2f}"

    v1s = [r for r in rows if r["policy"] == "v1" and r["event"] == "mu_0.05" and r["vs"] == "none"][0]
    iso = [r for r in rows if r["policy"] == "v2" and r["event"] == "mu_0.1" and r["vs"] == "yoked-hold"][0]
    uv = [r for r in rows_u if r["policy"] == "v2" and r["event"] == "mu_0.05" and r["vs"] == "none"][0]
    dpt = max(abs(r["two_level"]["diff"] - r["original"]["diff"]) for r in rows + rows_u)
    summ = ["## Summary", "",
            f"- **Isaac: no Holm conclusion changes** under tile clusters, 2 × 2-tile blocks, or seeds + envs.",
            f"  - A cell has {min(r['tile']['clusters'] for r in rows)}–{max(r['tile']['clusters'] for r in rows)} distinct "
            f"spawn tiles, with at most {max(r['tile']['envs_per_cluster_max'] for r in rows)} envs on one. So the tile "
            f"clusters barely move the CIs: their width is {rng_(wt)}× the original, and {rng_(wb)}× for blocks.",
            f"  - Seeds + envs widens them {rng_(w2)}×. The largest is v2 μ 0.1 vs yoked, where the seeds give "
            + " / ".join(f"{100 * q['diff']:+.1f}" for q in iso["per_seed"]) + " pp.",
            "  - The one Holm-significant test, v1 μ 0.05 vs none, stays significant under every scheme (Holm p "
            + " / ".join(f"{v1s[k]['p_holm']:.4f}" for k in ("original", "tile", "block", "two_level"))
            + " for envs / tiles / blocks / seeds + envs). All three seeds agree: "
            + " / ".join(fmt(q) for q in v1s["per_seed"]) + ".",
            "- **Unity: a summary row is a robot slot, not a tile.** Within a seed a slot keeps its tile and draws in every "
            "arm and event. The arena and the slot-to-tile order are redrawn for each seed, so the seed average covers three "
            f"terrain draws. Clustering the slots that share a tile (e mod 36, 36 clusters) gives {rng_(wg)}× the width, and no "
            "conclusion changes.",
            f"  - Seeds + robots ({rng_(w2u)}×) makes the one significant Unity test, v2 μ 0.05 vs none, not significant "
            f"after Holm: raw p {uv['two_level']['p']:.4f}, Holm {uv['two_level']['p_holm']:.4f}, against "
            f"{uv['original']['p_holm']:.4f} originally.",
            "  - Its seeds agree in sign: " + " / ".join(fmt(q) for q in uv["per_seed"]) + ".",
            "- **The two-level bootstrap is crude with 3 seeds.** Drawing 3 seeds with replacement gives only 10 distinct "
            "multisets, and 1/9 of the resamples draw one seed three times, so it is conservative. Its point estimate (mean "
            f"of the seed means) differs from the original by at most {100 * dpt:.2f} pp.",
            "- **Noise floor:** see the last section. It comes from `surprisal-reset` vs `none` on v1, not from `determinism/`, "
            "which is an exact repeat (identical).", ""]
    L[4:4] = summ
    res["summary_md"] = summ
    (HERE / "task2_bootstrap.md").write_text("\n".join(L) + "\n")
    (HERE / "task2_bootstrap.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
