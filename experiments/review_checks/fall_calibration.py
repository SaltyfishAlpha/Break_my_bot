"""Review check 1: probability calibration of the world model's fall head (docs/review_checks_linux.md, task 1).

The deployed model (export/models/go2_wm.onnx metadata: logs/wm/2026-11-07_22-45-27_w4_wm_nominal, model_fall.pt,
iteration 102000). Its fall probability is the mean of the 5 members' sigmoids, in PyTorch
(ensemble.WorldModel.predictive) and in the ONNX export (export_wm_onnx.py: torch.stack(sigmoids).mean(0)).

Splits and masks exactly as models/world_model/evaluate.py::fall_eval: label known (censored labels and noisy-action
envs excluded, dataset.py) and episode step >= 1. Val = every 23rd env of w4_train (dataset.val_envs).
The script first reproduces the counts and AUROCs of experiments/w5_surprisal/results.json.

Outputs (experiments/review_checks/): fall_calibration.json, fall_calibration.md, fall_calibration.png.

  env -u PYTHONPATH PYTHONPATH=. ~/miniforge3/envs/env_isaaclab/bin/python experiments/review_checks/fall_calibration.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.world_model.dataset import WMData, val_envs
from models.world_model.ensemble import load_model
from models.world_model.evaluate import auroc

RUN = Path("logs/wm/2026-11-07_22-45-27_w4_wm_nominal")
SPLITS = [("val", "w4_train", "fall_val"), ("clean", "w4_clean", "fall_clean"), ("events", "w4_events", "fall_events"),
          ("events_pits", "w4_events_pits", "fall_pits")]
HORIZONS = {25: 1, 50: 2}  # steps -> index in fall_horizons_steps [10, 25, 50]
NBINS = 15
THR = 0.5


# --- metrics ------------------------------------------------------------------------------------------------
def ece(p: np.ndarray, y: np.ndarray, mass: bool) -> float:
    if mass:
        o = np.argsort(p, kind="mergesort")
        bins = np.array_split(o, NBINS)
    else:
        b = np.minimum((p * NBINS).astype(int), NBINS - 1)
        bins = [np.nonzero(b == i)[0] for i in range(NBINS)]
    return float(sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in bins if len(i)) / len(p))


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    above = p > THR
    return {"count": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()), "mean_p": float(p.mean()),
            "brier": float(np.mean((p - y) ** 2)), "ece_width": ece(p, y, False), "ece_mass": ece(p, y, True),
            "auroc": auroc(p, y), "above_thr": int(above.sum()),
            "precision_at_thr": float(y[above].mean()) if above.any() else float("nan"),
            "recall_at_thr": float(above[y].mean()) if y.any() else float("nan")}


# --- recalibration (fit on val only) ------------------------------------------------------------------------
def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def platt_fit(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """p' = sigmoid(a * logit(p) + b), maximum likelihood (Newton)."""
    x, t = logit(p), y.astype(float)
    a, b = 1.0, 0.0
    for _ in range(100):
        q = 1 / (1 + np.exp(-(a * x + b)))
        g = np.array([np.sum((q - t) * x), np.sum(q - t)])
        w = q * (1 - q)
        H = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]])
        step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return float(a), float(b)


def platt_apply(p: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    return 1 / (1 + np.exp(-(ab[0] * logit(p) + ab[1])))


def isotonic_fit(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators on (p, y): returns block upper edges and block values (non-decreasing)."""
    o = np.argsort(p, kind="mergesort")
    x, v = p[o], y[o].astype(float)
    ux, start = np.unique(x, return_index=True)  # merge ties first
    sums = np.add.reduceat(v, start)
    cnts = np.diff(np.append(start, len(v))).astype(float)
    hi, val, wt = [], [], []
    for xi, s, c in zip(ux, sums, cnts):
        hi.append(xi), val.append(s / c), wt.append(c)
        while len(val) > 1 and val[-2] >= val[-1]:
            w = wt[-2] + wt[-1]
            m = (val[-2] * wt[-2] + val[-1] * wt[-1]) / w
            hi[-2:], val[-2:], wt[-2:] = [hi[-1]], [m], [w]
    return np.array(hi), np.array(val)


def isotonic_apply(p: np.ndarray, fit: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    hi, val = fit
    return val[np.minimum(np.searchsorted(hi, p, side="left"), len(val) - 1)]


def prior_shift(p: np.ndarray, pos_weight: float) -> np.ndarray:
    """Analytic correction for BCE with pos_weight w: the head learns w x the odds, so divide the odds by w."""
    odds = p / np.clip(1 - p, 1e-12, None) / pos_weight
    return odds / (1 + odds)


# --- prediction -----------------------------------------------------------------------------------------------
@torch.no_grad()
def fall_probs(models: dict, d: WMData) -> dict[str, torch.Tensor]:
    n = torch.arange(d.N, device=d.frames.device)
    out = {k: torch.empty(d.N, d.T, 3, device=n.device) for k in models}
    for t in range(d.T):
        x = d.inputs(n, torch.full_like(n, t))
        for k, m in models.items():
            out[k][:, t] = m.predictive(x)["fall_prob"]
    return out


@torch.no_grad()
def open_loop(model, d: WMData, Ks=(1, 50), stride: int = 5, chunk: int = 16384) -> dict:
    """Roll the model open loop over recorded actions and scans (as evaluate.multi_step and the ghost do) from every
    stride-th step t with K valid transitions ahead. The 1 s head after K imagined steps (history ending at the
    imagined frame t + K) is scored against the recorded label at t + K, and compared with the head on the recorded
    history at the same (env, t + K) steps, so both use the same labels. K = 1: the first imagined step; K = 50: the end
    of a 1 s rollout. (The rollout needs K valid transitions, so a fall can only be inside the label window.)"""
    lay = d.layout
    S = lay.state_dim
    ok = d.train_ok.int()
    run = torch.zeros_like(ok)
    for t in range(d.T - 1, -1, -1):
        run[:, t] = ok[:, t] * (1 + (run[:, t + 1] if t + 1 < d.T else 0))
    tt = torch.arange(d.T, device=ok.device)[None].expand(d.N, -1)
    state_idx = torch.as_tensor(lay.state_in_frame, device=ok.device)
    hi = HORIZONS[50]
    out = {"stride": stride}
    for K in Ks:
        elig = (run >= K) & (tt % stride == 0) & (tt + K <= d.T - 1)
        N_, T_ = elig.nonzero(as_tuple=True)
        res = {"imagined": ([], []), "recorded": ([], [])}
        for c in range(0, len(N_), chunk):
            n, t = N_[c : c + chunk], T_[c : c + chunk]
            hist, oh = d.history_frames(n, t), d.onehot(n)
            s = hist[:, -1][:, state_idx]
            for k in range(K):
                a = d.action[n, t + k]
                p = model.predictive(d.assemble(hist, a, d.scan[n, t + k], oh))
                s = s + p["delta_mean"][:, :S]
                frame = torch.empty_like(hist[:, -1])
                frame[:, state_idx] = s
                frame[:, S:] = a
                hist = torch.cat([hist[:, 1:], frame[:, None]], dim=1)
            tk = t + K
            known = d.fall_known[n, tk, hi] & (d.episode_step[n, tk] >= 1)
            y = d.fall_y[n, tk, hi][known].cpu().numpy()
            p_im = model.predictive(d.assemble(hist, d.action[n, tk], d.scan[n, tk], oh))["fall_prob"][known, hi]
            p_rec = model.predictive(d.inputs(n, tk))["fall_prob"][known, hi]
            for key, pp in (("imagined", p_im), ("recorded", p_rec)):
                res[key][0].append(pp.cpu().numpy())
                res[key][1].append(y)
        out[f"K{K}"] = {"windows": int(len(N_)),
                        **{key: metrics(np.concatenate(ps), np.concatenate(ys).astype(bool)) for key, (ps, ys) in res.items()}}
    return out


# --- figure ----------------------------------------------------------------------------------------------------
def figure(store: dict, path: Path):
    """Reliability diagram: log-spaced bins (4 per decade, >= 20 steps per plotted bin); bins with no fall are drawn as
    open triangles on the bottom axis. Below: steps per bin."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    edges = np.logspace(-5, 0, 21)
    floor = 1e-6  # y floor; x starts at edges[0]
    colors = {"val": "#1f77b4", "clean": "#2ca02c", "events": "#ff7f0e", "events_pits": "#d62728"}
    labels = {"val": "train val (full rand.)", "clean": "clean", "events": "events", "events_pits": "deep pits (OOD)"}
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 3.3), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    for j, h in enumerate(HORIZONS):
        ax, axh = axes[0, j], axes[1, j]
        ax.plot([floor, 1], [floor, 1], color="0.6", lw=0.6, ls="--")
        for name, _, _ in SPLITS:
            p, y = store[name][h]
            keep = p >= edges[0]
            b = np.clip(np.digitize(p[keep], edges) - 1, 0, len(edges) - 2)
            yk = y[keep]
            xs, ys, zx = [], [], []
            for i in range(len(edges) - 1):
                m = b == i
                if m.sum() >= 20:
                    f = yk[m].mean()
                    (xs.append(p[keep][m].mean()), ys.append(f)) if f > 0 else zx.append(p[keep][m].mean())
            ax.plot(xs, ys, marker="o", ms=2, lw=0.8, color=colors[name], label=labels[name])
            ax.plot(zx, [floor * 1.25] * len(zx), ls="none", marker="v", ms=2.5, mfc="none", mew=0.6, color=colors[name])
            axh.step(np.sqrt(edges[:-1] * edges[1:]), np.bincount(b, minlength=len(edges) - 1), where="mid",
                     color=colors[name], lw=0.7)
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlim(edges[0], 1), ax.set_ylim(floor, 1)
        ax.set_title(f"P(fall within {h * 0.02:g} s)", fontsize=7)
        axh.set_yscale("log"), axh.set_xlabel("predicted probability")
        ax.axvline(THR, color="0.3", lw=0.5, ls=":")
        if j == 0:
            ax.set_ylabel("observed frequency"), axh.set_ylabel("steps")
            ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    fig.tight_layout(pad=0.3, h_pad=0.2, w_pad=0.4)
    fig.savefig(path, dpi=300)


# --- main ------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="logs/wm_data")
    ap.add_argument("--out", default="experiments/review_checks")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_open_loop", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    out, data = Path(args.out), Path(args.data)
    model, ckpt = load_model(RUN / "model_fall.pt", args.device)
    joint, _ = load_model(RUN / "model.pt", args.device)  # the fall head before the early-stopped refit
    pos_weight = ckpt["fall_refit"]["pos_weight"]
    w5 = json.loads(Path("experiments/w5_surprisal/results.json").read_text())

    res = {"run": str(RUN), "checkpoint": "model_fall.pt", "iter": ckpt["iter"], "fall_refit": ckpt["fall_refit"],
           "bins": NBINS, "threshold": THR, "splits": {}, "joint_head": {}, "reproduces_w5": {}}
    store, pooled = {}, {h: {"p": [], "y": [], "pol": []} for h in HORIZONS}
    for name, split, w5key in SPLITS:
        meta = json.loads((data / split / "meta.json").read_text())
        envs = val_envs(meta["num_envs"]) if name == "val" else None
        d = WMData(data / split, device=args.device, envs=envs)
        P = fall_probs({"refit": model, "joint": joint}, d)
        known = d.fall_known & (d.episode_step >= 1)[..., None]
        pid = d.policy_id[:, None].expand(-1, d.T)
        store[name] = {}
        res["splits"][name], res["joint_head"][name] = {}, {}
        for h, hi in HORIZONS.items():
            m = known[..., hi]
            y = d.fall_y[..., hi][m].cpu().numpy()
            p = P["refit"][..., hi][m].cpu().numpy()
            pj = P["joint"][..., hi][m].cpu().numpy()
            store[name][h] = (p, y)
            ref = w5[w5key][f"h{h}_all"]
            res["reproduces_w5"][f"{name}_h{h}"] = {"count": [int(len(y)), ref["count"]], "positives": [int(y.sum()), ref["positives"]],
                                                    "auroc": [auroc(p, y), ref["auroc"]]}
            assert len(y) == ref["count"] and int(y.sum()) == ref["positives"], (name, h)
            assert abs(auroc(p, y) - ref["auroc"]) < 1e-4, (name, h, auroc(p, y), ref["auroc"])
            res["splits"][name][h] = metrics(p, y)
            res["joint_head"][name][h] = metrics(pj, y)
            pooled[h]["p"].append(p), pooled[h]["y"].append(y), pooled[h]["pol"].append(pid[m].cpu().numpy())
            print(f"[cal] {name} h{h}: {json.dumps({k: round(v, 5) for k, v in res['splits'][name][h].items()})}", flush=True)
        if name == "events" and not args.no_open_loop:
            res["open_loop_events"] = open_loop(model, d)
            print("[cal] open loop:", json.dumps(res["open_loop_events"]), flush=True)
        del d, P
        torch.cuda.empty_cache()

    res["pooled_by_policy"] = {}
    for h in HORIZONS:
        p, y, pol = (np.concatenate(pooled[h][k]) for k in ("p", "y", "pol"))
        res["pooled_by_policy"][h] = {"all": metrics(p, y), **{pn: metrics(p[pol == i], y[pol == i]) for i, pn in enumerate(("v1", "v2"))}}

    # recalibration, fitted on val only; also the analytic pos_weight correction (no fit)
    res["recalibrated"] = {}
    for h, hi in HORIZONS.items():
        pv, yv = store["val"][h]
        ab = platt_fit(pv, yv)
        iso = isotonic_fit(pv, yv)
        r = {"platt_ab": ab, "pos_weight": pos_weight[hi], "splits": {}}
        for name, _, _ in SPLITS:
            p, y = store[name][h]
            r["splits"][name] = {"raw": metrics(p, y), "platt": metrics(platt_apply(p, ab), y),
                                 "isotonic": metrics(isotonic_apply(p, iso), y), "prior_shift": metrics(prior_shift(p, pos_weight[hi]), y)}
        res["recalibrated"][h] = r
    figure(store, out / "fall_calibration.png")
    (out / "fall_calibration.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"[cal] wrote {out}/fall_calibration.json, .png", flush=True)


if __name__ == "__main__":
    main()
