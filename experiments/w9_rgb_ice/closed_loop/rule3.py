"""Rule 3 of experiments/w9_rgb_ice/README.md on the Unity closed loop (BMB/Eval/RGB ice).

Rule (fixed before any closed-loop data): "v1 falls on ice per 100 m: `rgb` must recover at least half of
`privileged`'s reduction relative to `none`, and beat `colour` with a paired CI over robots. v2 is reported but not
tested."

Reading used here:
- falls on ice = falls_ice_visible + falls_ice_hidden (a foot on either kind in the second before the fall);
  per 100 m = 100 * sum(falls) / sum(distance) over the robots (a ratio of sums, as everywhere else in the project);
- "recover at least half": point estimate (none - rgb) >= 0.5 * (none - privileged);
- "beat colour": the upper end of the 95 % paired bootstrap CI of rgb - colour is below 0;
- the bootstrap unit is the robot, (seed, env): same level, tile, spawn and draws in every arm.
Also reported, not part of the rule: all falls and visible-ice falls; a level-cluster bootstrap (robots on one level
share its appearance and ice layout), as a check on the robot-level CI.

  PYTHONPATH=. python experiments/w9_rgb_ice/closed_loop/rule3.py [--root experiments/w9_rgb_ice/closed_loop/unity]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from isaac.closed_loop_summary import load_runs

ARMS = ("none", "privileged", "rgb", "colour")
METRICS = {"ice": ("falls_ice_visible", "falls_ice_hidden"), "visible_ice": ("falls_ice_visible",),
           "all": ("falls_total",)}
PAIRS = [("privileged", "none"), ("rgb", "none"), ("colour", "none"), ("rgb", "colour"), ("rgb", "privileged")]


def stack(runs: list[dict], policy: str, robots_per_level: int) -> dict:
    """Per arm: falls per metric and distance per robot, rows aligned on (seed, env) across arms."""
    by = {(r["label"], r["seed"]): r["cols"] for r in runs}
    seeds = sorted({s for a, s in by if a in ARMS})
    for a in ARMS:
        missing = [s for s in seeds if (a, s) not in by]
        if missing:
            raise SystemExit(f"arm {a} lacks seeds {missing}")
    out, keys = {}, None
    for a in ARMS:
        parts = {m: [] for m in METRICS} | {"dist": [], "key": [], "level": []}
        for s in seeds:
            c = by[(a, s)]
            i = np.nonzero(c["policy"] == policy)[0]
            for m, cols in METRICS.items():
                parts[m].append(np.sum([c[k][i] for k in cols], axis=0).astype(float))
            parts["dist"].append(c["dist_total_m"][i])
            parts["key"].append(np.stack([np.full(len(i), s), c["env"][i]], 1))
            parts["level"].append(s * 1000 + c["env"][i] // robots_per_level)
        arm = {k: np.concatenate(v) for k, v in parts.items()}
        if keys is None:
            keys = arm["key"]
        elif not np.array_equal(keys, arm["key"]):
            raise SystemExit(f"arm {a}: robots are not paired with arm {ARMS[0]}")
        out[a] = arm
    return out


def rate(d: dict, m: str, idx: np.ndarray) -> np.ndarray:
    """Falls per 100 m for each row of a resample index [B, n] (or one index [n])."""
    return 100 * d[m][idx].sum(-1) / d["dist"][idx].sum(-1)


def analyse(arms: dict, B: int, seed: int) -> dict:
    n = len(arms["none"]["dist"])
    rng = np.random.default_rng(seed)
    robot_idx = rng.integers(0, n, size=(B, n))
    levels = arms["none"]["level"]
    ulev = np.unique(levels)
    members = [np.nonzero(levels == u)[0] for u in ulev]
    pick = rng.integers(0, len(ulev), size=(B, len(ulev)))
    # level-cluster resamples have different sizes: compute the ratio of sums per resample directly
    res = {"robots": int(n), "levels": int(len(ulev)), "metrics": {}}
    full = np.arange(n)
    for m in METRICS:
        point = {a: float(rate(arms[a], m, full)) for a in ARMS}
        boot = {a: rate(arms[a], m, robot_idx) for a in ARMS}
        cl = {a: np.array([100 * sum(arms[a][m][members[j]].sum() for j in row)
                           / sum(arms[a]["dist"][members[j]].sum() for j in row) for row in pick]) for a in ARMS}
        r = {"per_100m": point, "falls": {a: int(arms[a][m].sum()) for a in ARMS},
             "distance_m": {a: float(arms[a]["dist"].sum()) for a in ARMS}, "diff": {}}
        for a, b in PAIRS:
            r["diff"][f"{a}-{b}"] = {"est": point[a] - point[b],
                                     "ci_robot": np.percentile(boot[a] - boot[b], [2.5, 97.5]).tolist(),
                                     "ci_level": np.percentile(cl[a] - cl[b], [2.5, 97.5]).tolist()}
        red_p, red_r = point["none"] - point["privileged"], point["none"] - point["rgb"]
        frac = red_r / red_p if red_p > 0 else float("nan")
        with np.errstate(divide="ignore", invalid="ignore"):
            fb = (boot["none"] - boot["rgb"]) / (boot["none"] - boot["privileged"])
        ok = np.isfinite(fb) & ((boot["none"] - boot["privileged"]) > 0)
        r["recovered_fraction"] = {"est": frac, "ci_robot": np.percentile(fb[ok], [2.5, 97.5]).tolist() if ok.any() else None,
                                   "resamples_with_privileged_reduction": float(ok.mean())}
        r["rule"] = {"half_recovered": bool(frac >= 0.5), "beats_colour": bool(r["diff"]["rgb-colour"]["ci_robot"][1] < 0)}
        r["rule"]["pass"] = r["rule"]["half_recovered"] and r["rule"]["beats_colour"]
        res["metrics"][m] = r
    return res


def fmt(d: dict, key: str = "ci_robot") -> str:
    lo, hi = d[key]
    return f"{d['est']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def write_md(res: dict, path: Path, B: int):
    L = ["# RGB ice closed loop (Unity): rule 3", "",
         "Written by `rule3.py` from `unity/runs/` (12 runs: 4 arms × seeds 0-2). Falls per 100 m = 100 × falls / distance "
         f"over the robots; differences with 95 % paired bootstrap CIs ({B} resamples) over robots, and over levels as a check.", ""]
    for p in ("v1", "v2"):
        r0 = res[p]
        L += [f"## {p}{' (tested)' if p == 'v1' else ' (reported, not tested)'}: {r0['robots']} robots on {r0['levels']} levels", ""]
        if p == "v1":
            m = r0["metrics"]["ice"]
            L += ["**Rule 3 (falls on ice, visible + hidden):**", "",
                  f"- recovered fraction of privileged's reduction: {m['recovered_fraction']['est']:.2f} "
                  f"(needs ≥ 0.50): **{'met' if m['rule']['half_recovered'] else 'not met'}**",
                  f"- rgb − colour: {fmt(m['diff']['rgb-colour'])} (needs CI upper < 0): "
                  f"**{'met' if m['rule']['beats_colour'] else 'not met'}**",
                  f"- **rule 3: {'passes' if m['rule']['pass'] else 'fails'}**", ""]
        for mname, title in (("ice", "falls on ice (visible + hidden)"), ("visible_ice", "falls on visible ice"),
                             ("all", "all falls")):
            m = r0["metrics"][mname]
            L += [f"**{title}**", "", "| arm | falls | distance (m) | per 100 m |", "|---|---:|---:|---:|"]
            L += [f"| {a} | {m['falls'][a]} | {m['distance_m'][a]:.0f} | {m['per_100m'][a]:.2f} |" for a in ARMS]
            L += ["", "| difference | per 100 m [CI over robots] | [CI over levels] |", "|---|---|---|"]
            L += [f"| {k} | {fmt(v)} | [{v['ci_level'][0]:+.2f}, {v['ci_level'][1]:+.2f}] |" for k, v in m["diff"].items()]
            rf = m["recovered_fraction"]
            ci = f" [{rf['ci_robot'][0]:+.2f}, {rf['ci_robot'][1]:+.2f}]" if rf["ci_robot"] else ""
            L += ["", f"Recovered fraction (none − rgb) / (none − privileged): {rf['est']:.2f}{ci}; privileged reduces the "
                  f"rate in {100 * rf['resamples_with_privileged_reduction']:.0f} % of the resamples.", ""]
    path.write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="experiments/w9_rgb_ice/closed_loop/unity")
    ap.add_argument("--B", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = Path(args.root)
    runs = [r for r in load_runs(root) if r["terrain"] == "unity_ice"]
    rpl = {json.loads((root / "runs" / r["run_id"] / "args.json").read_text())["robots_per_level"] for r in runs}
    if len(rpl) != 1:
        raise SystemExit(f"runs disagree on robots_per_level: {rpl}")
    (robots_per_level,) = rpl
    res = {p: analyse(stack(runs, p, robots_per_level), args.B, args.seed) for p in ("v1", "v2")}
    (root / "rule3.json").write_text(json.dumps(res, indent=1))
    write_md(res, root / "rule3.md", args.B)
    print((root / "rule3.md").read_text())


if __name__ == "__main__":
    main()
