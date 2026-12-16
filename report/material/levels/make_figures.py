"""Figures for the ten-level ladder (report/material/levels).

Reads  levels.json                       (written by VisionShots in Unity: the layout of each level, one seed)
       ../../../experiments/claude_pilot/vision/ladder_check/runs.jsonl   (reference pilots, no model)
       ../../../experiments/claude_pilot/vision/ladder_haiku/runs.jsonl   (Haiku 5.5, MAP and CAMERA), if present
Writes images/level_XX_schematic.png, images/overview.png, images/difficulty_curve.png and results.json.
Run:  python make_figures.py
"""
import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2] / "experiments" / "claude_pilot" / "vision"
IMG = HERE / "images"
IMG.mkdir(exist_ok=True)

STYLE = {
    "ice": dict(fc="#bfe6ff", ec="#4aa3d8", hatch=None),
    "box": dict(fc="#8d8d8d", ec="#444444", hatch=None),
    "pit": dict(fc="#1b1b1b", ec="#000000", hatch=None),
    "stairs": dict(fc="#d9b38c", ec="#8a5a2b", hatch="---"),
    "ramp": dict(fc="#b7d9a8", ec="#4c8a3a", hatch="///"),
    "rough": dict(fc="#e8dcc0", ec="#9a8a5a", hatch="..."),
}
LABEL = {"ice": "ice", "box": "wall", "pit": "pit", "stairs": "stairs", "ramp": "hill", "rough": "rough ground"}


def load(path):
    p = Path(path)
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def hazard_text(h):
    k = h["kind"]
    if k == "ice":
        return f"ice (μ {h['mu']:.2f}, r {h['radius']:.1f} m)"
    if k == "box":
        return f"wall {h['height'] * 100:.0f} cm high, {h['size'][1]:.1f} m wide"
    if k == "pit":
        return f"pit {h['height'] * 100:.0f} cm deep, {h['size'][1]:.1f} × {h['size'][0]:.1f} m"
    if k == "stairs":
        return f"stairs {h['steps']} × {h['height'] * 100:.0f} cm, {h['size'][1]:.1f} m wide"
    if k == "ramp":
        return f"hill {h['slope_deg']:.0f}°, rise {h['height'] * 100:.0f} cm"
    return f"rough ground, up to {h['height'] * 100:.0f} cm"


def draw_level(ax, lv, compact=False):
    gx, gy = lv["goal"]
    for h in lv["hazards"]:
        cx, cy = h["centre"]            # x forward, y left; the picture has forward up and left on the left
        st = STYLE[h["kind"]]
        if h["kind"] == "ice":
            ax.add_patch(Circle((-cy, cx), h["radius"], fc=st["fc"], ec=st["ec"], lw=1.2, alpha=0.9, zorder=2))
            ax.text(-cy, cx, "ice", ha="center", va="center", fontsize=6 if compact else 8, color="#1f5f8a", zorder=5)
        else:
            lx, ly = h["size"]          # length along forward, width across
            ax.add_patch(Rectangle((-cy - ly / 2, cx - lx / 2), ly, lx, fc=st["fc"], ec=st["ec"], lw=1.2, hatch=st["hatch"], zorder=2))
            if not compact:
                ax.text(-cy, cx, LABEL[h["kind"]], ha="center", va="center", fontsize=7,
                        color="white" if h["kind"] in ("pit", "box") else "black", zorder=5)
    # goal and start
    ax.add_patch(Circle((-gy, gx), 0.5, fc="#6fd18a", ec="#1d7a3a", lw=1.5, zorder=3))
    ax.text(-gy, gx + 0.85, "goal", ha="center", fontsize=6 if compact else 8, color="#1d7a3a")
    ax.add_patch(Polygon([[-0.28, -0.3], [0.28, -0.3], [0, 0.4]], fc="#2b6cb0", ec="black", zorder=4))
    ax.text(0, -0.85, "start", ha="center", fontsize=6 if compact else 8, color="#2b6cb0")
    # positional events as arrows along the way; timed events in the text box
    n, norm = (gx * gx + gy * gy) ** 0.5, None
    dx, dy = gx / n, gy / n
    timed = []
    for e in lv["events"]:
        if e["by_time"]:
            timed.append(e["text"])
            continue
        px, py = dx * e["at"], dy * e["at"]
        ex, ey = -py, px                # picture coordinates of the point on the way
        k = e["kind"]
        if k in ("push", "tug"):
            vy = e["vec"][1]
            sgn = -1 if vy > 0 else 1   # a push to the left goes to the left of the picture
            col = "#d9480f" if k == "push" else "#7048e8"
            ax.add_patch(FancyArrowPatch((ex - sgn * 1.6, ey), (ex - sgn * 0.5, ey), arrowstyle="-|>", mutation_scale=12, color=col, lw=2, zorder=6))
            if not compact:
                ax.text(ex - sgn * 1.7, ey + 0.35, "push" if k == "push" else "tug", fontsize=7, color=col, ha="center")
        elif k == "friction":
            ax.plot([-4.6, 4.6], [ey, ey], ls="--", color="#c2255c", lw=1.2, zorder=1)
            if not compact:
                ax.text(4.5, ey + 0.2, f"ground μ {e['value']:.1f}", fontsize=7, color="#c2255c", ha="right")
    top = max(gx, max([h["centre"][0] + (h["radius"] if h["kind"] == "ice" else h["size"][0] / 2) for h in lv["hazards"]] + [gx])) + 1.6
    ax.set_xlim(-5, 5)
    ax.set_ylim(-1.5, top)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.5, zorder=0)
    ax.set_xticks(range(-4, 5, 2))
    ax.set_yticks(range(0, int(top) + 1, 2))
    ax.tick_params(labelsize=6)
    return timed


def level_figure(lv):
    fig, (ax, tx) = plt.subplots(1, 2, figsize=(9.2, 8), gridspec_kw=dict(width_ratios=[1.45, 1]))
    timed = draw_level(ax, lv)
    ax.set_xlabel("← left   across (m)   right →", fontsize=8)
    ax.set_ylabel("along the way to the goal (m)", fontsize=8)
    ax.set_title(f"Level {lv['level']} · {lv['name']}" + ("   [hard mode]" if lv["hard_mode"] else ""), fontsize=11)
    tx.axis("off")
    rows = [("On the ground", [hazard_text(h) for h in lv["hazards"]] or ["nothing"]),
            ("Along the way", [e["text"] for e in lv["events"] if not e["by_time"]] or ["-"]),
            ("At a time", timed or ["-"])]
    y = 0.99
    for head, items in rows:
        tx.text(0.0, y, head, fontsize=9, fontweight="bold", va="top", transform=tx.transAxes)
        y -= 0.045
        for it in items:
            tx.text(0.02, y, "• " + it, fontsize=7.5, va="top", transform=tx.transAxes, wrap=True)
            y -= 0.052
        y -= 0.03
    tx.text(0.0, 0.02, f"goal {lv['goal'][0]:.1f} m ahead, {abs(lv['goal'][1]):.1f} m {'left' if lv['goal'][1] > 0 else 'right'}\nseed {lv['seed']}",
            fontsize=7.5, color="#555555", transform=tx.transAxes)
    fig.tight_layout()
    fig.savefig(IMG / f"level_{lv['level']:02d}_schematic.png", dpi=150)
    plt.close(fig)


def overview(levels):
    fig, axes = plt.subplots(2, 5, figsize=(16, 9))
    for ax, lv in zip(axes.flat, levels):
        draw_level(ax, lv, compact=True)
        ax.set_title(f"{lv['level']} · {lv['name']}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("The ten levels (top view; start at the bottom, goal at the top; arrows are pushes and tugs, timed events not drawn)", fontsize=11)
    fig.tight_layout()
    fig.savefig(IMG / "overview.png", dpi=130)
    plt.close(fig)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def results():
    out = {"reference": {}, "haiku": {}}
    ref = load(EXP / "ladder_check" / "runs.jsonl")
    by = collections.defaultdict(list)
    for r in ref:
        by[(r["level"], r["condition"])].append(r)
    for L in range(1, 11):
        p, s = by[(L, "planner")], by[(L, "straight")]
        if p:
            out["reference"][L] = dict(
                planner_ok=sum(x["success"] for x in p), planner_n=len(p), planner_sim_s=sum(x["sim_time_s"] for x in p) / len(p),
                planner_falls=sum(x["falls"] for x in p), blind_progress=sum(x["score"] for x in s) / max(1, len(s)), blind_n=len(s))
    hk = load(EXP / "ladder_haiku" / "runs.jsonl")
    by = collections.defaultdict(list)
    for r in hk:
        by[(r["level"], r["condition"].split(" ")[0])].append(r)
    for L in range(1, 11):
        for c in ("MAP", "CAMERA"):
            rs = by.get((L, c), [])
            if rs:
                out["haiku"].setdefault(L, {})[c] = dict(
                    ok=sum(x["success"] for x in rs), n=len(rs), score=sum(x["score"] for x in rs) / len(rs),
                    falls=sum(x["falls"] for x in rs), calls=sum(x["model_calls"] for x in rs) / len(rs),
                    sim_s=sum(x["sim_time_s"] for x in rs) / len(rs), alarms=sum(x["alarms"] for x in rs))
    (HERE / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def curve(res):
    L = list(range(1, 11))
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ref = res["reference"]
    if ref:
        ax.plot(L, [ref[l]["planner_ok"] / ref[l]["planner_n"] for l in L if l in ref], "o-", color="#2b8a3e", label="planner that reads the map (reference, no model)")
        ax.plot(L, [ref[l]["blind_progress"] / 100 for l in L if l in ref], "s--", color="#868e96", label="blind straight walk: progress to the goal")
    hk = res["haiku"]
    for c, col, mk in (("MAP", "#1c7ed6", "^"), ("CAMERA", "#e8590c", "v")):
        ls = [l for l in L if l in hk and c in hk[l]]
        if ls:
            ps = [hk[l][c]["ok"] / hk[l][c]["n"] for l in ls]
            ax.plot(ls, ps, mk + "-", color=col, label=f"Haiku 5.5 with {c.lower()}: success")
            lo = [wilson(hk[l][c]["ok"], hk[l][c]["n"])[0] for l in ls]
            hi = [wilson(hk[l][c]["ok"], hk[l][c]["n"])[1] for l in ls]
            ax.fill_between(ls, lo, hi, color=col, alpha=0.10)
    ax.set_xticks(L)
    ax.set_xticklabels([f"{l}" for l in L])
    ax.set_xlabel("level")
    ax.set_ylabel("success rate (blind walk: progress)")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, color="#e5e5e5")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Measured difficulty of the ten levels")
    fig.tight_layout()
    fig.savefig(IMG / "difficulty_curve.png", dpi=150)
    plt.close(fig)


def bands(res):
    """Success by group of levels: 1-3, 4-6, 7-10 (and 1-5 / 6-10 for the text), with Wilson intervals."""
    groups = [("levels 1-3\n(footing, one hazard)", range(1, 4)), ("levels 4-6\n(blockers, hard mode)", range(4, 7)), ("levels 7-10\n(everything together)", range(7, 11))]
    series = []
    ref = res["reference"]
    if ref:
        series.append(("planner that reads the map", "#2b8a3e",
                       [(sum(ref[l]["planner_ok"] for l in g if l in ref), sum(ref[l]["planner_n"] for l in g if l in ref)) for _, g in groups]))
    hk = res["haiku"]
    for c, col in (("MAP", "#1c7ed6"), ("CAMERA", "#e8590c")):
        if hk:
            series.append((f"Haiku 5.5, {c.lower()}", col,
                           [(sum(hk[l][c]["ok"] for l in g if l in hk and c in hk[l]), sum(hk[l][c]["n"] for l in g if l in hk and c in hk[l])) for _, g in groups]))
    fig, ax = plt.subplots(figsize=(9.5, 5))
    w = 0.8 / max(1, len(series))
    for i, (name, col, vals) in enumerate(series):
        xs = [j + (i - (len(series) - 1) / 2) * w for j in range(len(groups))]
        ps = [k / n if n else 0 for k, n in vals]
        err = [[p - wilson(k, n)[0] for p, (k, n) in zip(ps, vals)], [wilson(k, n)[1] - p for p, (k, n) in zip(ps, vals)]]
        ax.bar(xs, ps, w * 0.92, color=col, label=name, yerr=err, capsize=3, error_kw=dict(lw=1))
        for x, p, (k, n) in zip(xs, ps, vals):
            ax.text(x, p + 0.02, f"{k}/{n}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("reached the goal (95 % Wilson interval)")
    ax.set_title("Success by group of levels")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, axis="y", color="#e5e5e5")
    fig.tight_layout()
    fig.savefig(IMG / "difficulty_bands.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    levels = json.load(open(HERE / "levels.json", encoding="utf-8"))
    for lv in levels:
        level_figure(lv)
    overview(levels)
    res = results()
    curve(res)
    bands(res)
    print("figures written:", len(list(IMG.glob("*schematic.png"))), "schematics; results for", len(res["reference"]), "levels (reference),", len(res["haiku"]), "levels (Haiku)")
