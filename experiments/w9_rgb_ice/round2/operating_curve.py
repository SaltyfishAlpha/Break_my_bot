"""Post-hoc (after the round-2 decision, not part of it): false slowdowns vs privileged slowdowns kept for round 1
and round 2 over a threshold sweep, on the same walking frames, to tell a threshold choice from a model difference.
The memory keeps P values, so thresholding after the memory pass equals the deployed channel at that threshold.

  PYTHONPATH=. ~/miniforge3/envs/env_isaaclab/bin/python experiments/w9_rgb_ice/round2/operating_curve.py
-> experiments/w9_rgb_ice/round2/operating_curve.json / .md
"""

import json
from pathlib import Path

import numpy as np

from isaac.interface import load_interface
from models.rgb_ice.camera import load_camera
from models.rgb_ice.data import RgbSplit
from models.rgb_ice.evaluate import RISK_RUN, boot_episodes, slowdown, walk_bev
from models.rgb_ice.model import load_model
from models.rgb_ice.train import predict
from models.terrain_risk.model import load_risk_model
from models.terrain_risk.patches import load_risk_layout

RUNS = {"round1": "logs/rgb_ice/2026-12-12_00-12-09_w9_rgb", "round2": "logs/rgb_ice/2026-12-12_19-13-31_w9_rgb_r2_A"}
DEPLOYED = {"round1": 0.45, "round2": 0.5}
SPLITS = ["logs/rgb_data/r2_test_appearance2", "logs/rgb_data/r2_test_dim", "logs/rgb_data/test", "logs/rgb_data/test_appearance"]
THRS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8]
OUT = Path(__file__).parent


def main():
    itf = load_interface()
    cam, lay, mem = load_camera(itf), load_risk_layout(itf), itf["rgb_ice"]["memory"]
    models = {k: load_model(Path(v) / "model.pt", "cuda")[0] for k, v in RUNS.items()}
    risk, _ = load_risk_model(Path(RISK_RUN) / "model.pt", "cpu")
    res = {}
    for d in SPLITS:
        s = RgbSplit(d)
        rgb, _ = s.images()
        walk = [n for e in s.walk_episodes() for n in e]
        maps = {m: {} for m in models}
        for a in range(0, len(walk), 2048):
            w = walk[a:a + 2048]
            x = np.asarray(rgb[np.asarray(w)])
            for m, mdl in models.items():
                maps[m].update(zip(w, predict(mdl, x, "cuda")[:, 1].copy()))
        bev = walk_bev(s, maps, cam, lay, mem)
        dec = lambda ice: slowdown(risk, bev["height"], ice.astype(np.float32), bev["cmd"], bev["policy"], lay)  # noqa: E731
        priv = dec(bev["gt"])
        ep = bev["episode"]
        r = {"privileged_rate": float(priv.mean()), "curve": {}}
        decs = {}
        for m in models:
            p = np.nan_to_num(bev[m]["mem"], nan=0.0)
            for t in sorted(set(THRS) | {DEPLOYED[m]}):
                dd = dec(p > t)
                decs[(m, t)] = dd
                r["curve"].setdefault(m, {})[str(t)] = {"false": float((dd & ~priv).mean()), "kept": float((dd & priv).sum() / priv.sum())}
        # matched kept: round 2's threshold whose kept rate is closest to round 1's at 0.45, then the paired false-slowdown diff
        k1 = r["curve"]["round1"]["0.45"]["kept"]
        t2 = min(THRS, key=lambda t: abs(r["curve"]["round2"][str(t)]["kept"] - k1))
        d1, d2 = decs[("round1", 0.45)], decs[("round2", t2)]
        fd = lambda idx: float((d2[idx] & ~priv[idx]).mean() - (d1[idx] & ~priv[idx]).mean())  # noqa: E731
        kd = lambda idx: float((d2[idx] & priv[idx]).sum() / max(1, priv[idx].sum()) - (d1[idx] & priv[idx]).sum() / max(1, priv[idx].sum()))  # noqa: E731
        allf = np.arange(len(ep))
        r["matched_kept"] = {"round2_threshold": t2, "false_diff": fd(allf), "false_ci95": boot_episodes(ep, fd),
                             "kept_diff": kd(allf), "kept_ci95": boot_episodes(ep, kd)}
        res[Path(d).name] = r
        print(Path(d).name, json.dumps(r["matched_kept"]), flush=True)
    (OUT / "operating_curve.json").write_text(json.dumps(res, indent=1))
    L = ["# Post-hoc: false slowdowns vs privileged slowdowns kept, threshold sweep\n",
         "Not part of the round-2 decision (run after it). Deployed thresholds: round 1 0.45, round 2 0.50 (r2_val).\n"]
    for name, r in res.items():
        L.append(f"## {name} (privileged slows {r['privileged_rate']:.3f} of walking frames)\n")
        L.append("| threshold | round 1 false / kept | round 2 false / kept |\n|---:|---|---|")
        ts = sorted({float(t) for m in r["curve"] for t in r["curve"][m]})
        for t in ts:
            c = [r["curve"][m].get(str(t)) for m in ("round1", "round2")]
            L.append(f"| {t:.2f} | " + " | ".join(f"{x['false']:.3f} / {x['kept']:.3f}" if x else "" for x in c) + " |")
        mk = r["matched_kept"]
        L.append(f"\nRound 2 at {mk['round2_threshold']} (kept closest to round 1 at 0.45) - round 1 at 0.45: false slowdowns "
                 f"{mk['false_diff']:+.3f} ({mk['false_ci95'][0]:+.3f} .. {mk['false_ci95'][1]:+.3f}), kept {mk['kept_diff']:+.3f} "
                 f"({mk['kept_ci95'][0]:+.3f} .. {mk['kept_ci95'][1]:+.3f})\n")
    (OUT / "operating_curve.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
