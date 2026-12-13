"""Evaluate the RGB-ice model against the colour-threshold baseline, the privileged ice flag and no ice channel.

  ~/miniforge3/envs/env_isaaclab/bin/python -m models.rgb_ice.evaluate --run logs/rgb_ice/<run> \
      --train logs/rgb_data/train --val logs/rgb_data/val --test logs/rgb_data/test logs/rgb_data/test_appearance \
      --out experiments/w9_rgb_ice

Per test split:
- pixels: ice IoU / precision / recall of TinySeg and of the colour threshold (HSV box fitted on the training split);
- BEV, on walking episodes, terrain_risk window points against the true visible-ice codes, by forward distance:
  "now" = points observed in the current frame (P from the image); "memory" = the fused ice channel the risk model
  gets (models/rgb_ice/project.py; unseen = 0); F1 at the threshold (TinySeg: chosen on the val split, the max F1 at
  0.75-1.2 m of the memory channel; colour: binary), AUROC of TinySeg's P;
- slowdown agreement: the deployed terrain-risk model and rule (yaml terrain_risk.slowdown, v1 ice_excess / v2 total)
  on every walking frame with the ice channel from TinySeg / colour / none, against the privileged channel;
- paired bootstraps over walking episodes: TinySeg - colour (memory F1 at 0.75-1.2 m; slowdown agreement);
- with --baseline_run (round 2: round 1's run at the yaml threshold), the round-2 decision rule of
  experiments/w9_rgb_ice/README.md: false-slowdown rate (slowing where privileged does not) and privileged slowdowns
  kept, this run - baseline, paired over walking episodes;
- reported only: the second-observation memory ablation (CountMemory), pixels by family / frame kind, by the frame's
  ice_contrast and by light (dim tail: elevation <= 20 deg or intensity <= 0.5), slowdowns by light.
--select_only: just the val threshold and the val memory F1 at 0.75-1.2 m (choosing between candidates on val alone).
-> <out>/results.json, <out>/summary.md (or <out>/select_<run>.json)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from isaac.interface import load_interface
from models.terrain_risk.evaluate import corridor_mask
from models.terrain_risk.model import load_risk_model
from models.terrain_risk.patches import cond_vector, load_risk_layout
from models.world_model.dataset import quat_yaw

from .camera import load_camera
from .data import RgbSplit, pose
from .model import load_model
from .project import IceMemory, observe, window_forward_m, window_points
from .train import predict, seg_metrics

BANDS = {"behind_0.75": (-1.31, 0.75), "0.75-1.2": (0.75, 1.2), "1.2-2.0": (1.2, 2.0), "2.0-3.3": (2.0, 3.31)}
KEY_BAND = "0.75-1.2"
RISK_RUN = "logs/terrain_risk/2026-11-08_17-11-33_w6_ice_risk"


# --- colour threshold baseline --------------------------------------------------------------------------------
def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    x = np.asarray(rgb, np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6.0
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return np.stack([h, s, mx], -1)


class ColourThreshold:
    """Ice if the pixel's hue is within hw of hc (circular), saturation >= s_min and value >= v_min."""

    GRID = {"hc": np.linspace(0, 1, 24, endpoint=False), "hw": [0.04, 0.08, 0.12], "s_min": [0.05, 0.15, 0.3, 0.45],
            "v_min": [0.2, 0.4, 0.6, 0.75]}

    def __init__(self, hc=0.58, hw=0.08, s_min=0.15, v_min=0.4):
        self.p = {"hc": hc, "hw": hw, "s_min": s_min, "v_min": v_min}

    @staticmethod
    def _mask(hsv, hc, hw, s_min, v_min):
        dh = np.abs(hsv[..., 0] - hc)
        dh = np.minimum(dh, 1 - dh)
        return (dh <= hw) & (hsv[..., 1] >= s_min) & (hsv[..., 2] >= v_min)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        return self._mask(rgb_to_hsv(rgb), **self.p).astype(np.float32)

    @classmethod
    def fit(cls, rgb: np.ndarray, lab: np.ndarray, pixels: int = 500_000, seed: int = 0) -> ColourThreshold:
        rng = np.random.default_rng(seed)
        fi = np.sort(rng.choice(len(rgb), min(len(rgb), 400), replace=False))
        x, y = np.asarray(rgb[fi]).reshape(-1, 3), np.asarray(lab[fi]).reshape(-1)
        sel = rng.choice(len(y), min(pixels, len(y)), replace=False)
        hsv, ice = rgb_to_hsv(x[sel]), y[sel] == 1
        best, arg = -1.0, None
        for hc in cls.GRID["hc"]:
            for hw in cls.GRID["hw"]:
                for s in cls.GRID["s_min"]:
                    for v in cls.GRID["v_min"]:
                        m = cls._mask(hsv, hc, hw, s, v)
                        iou = (m & ice).sum() / max(1, (m | ice).sum())
                        if iou > best:
                            best, arg = iou, (hc, hw, s, v)
        out = cls(*arg)
        out.p = {k: float(v) for k, v in out.p.items()}
        out.train_iou = float(best)
        return out


# --- BEV ------------------------------------------------------------------------------------------------------
def auroc(score: np.ndarray, y: np.ndarray) -> float:
    y = y.astype(bool)
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s_sorted = score[order]
    _, start, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    for st, c in zip(start, counts):
        if c > 1:
            ranks[order[st:st + c]] = st + (c + 1) / 2
    n1 = y.sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def f1(pred: np.ndarray, y: np.ndarray) -> float:
    tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
    return float(2 * tp / max(1, 2 * tp + fp + fn))


class CountMemory:
    """Offline ablation (round 2, not deployed): per memory cell, the number of frames in which it was observed with
    P > thr. With it a cell counts as ice only if the closest-view memory says so and it was seen above thr in >= 2
    frames (models/rgb_ice/project.py, the deployed rule, is unchanged)."""

    def __init__(self, res: float, thr: float):
        self.res, self.thr, self.n = res, thr, {}

    def _keys(self, pts):
        return np.round(np.asarray(pts)[..., :2] / self.res).astype(np.int64)

    def update(self, pts: np.ndarray, p: np.ndarray, seen: np.ndarray):
        k = self._keys(pts).reshape(-1, 2)
        hit = (np.asarray(seen) & (np.nan_to_num(p, nan=0.0) > self.thr)).reshape(-1)
        for key in {(int(a), int(b)) for a, b in k[hit]}:
            self.n[key] = self.n.get(key, 0) + 1

    def read(self, pts: np.ndarray) -> np.ndarray:
        k = self._keys(pts)
        return np.array([self.n.get((int(a), int(b)), 0) for a, b in k.reshape(-1, 2)]).reshape(k.shape[:-1])


def walk_bev(split: RgbSplit, prob_ice: dict[str, list], cam, lay, mem_cfg: dict, count_thr: dict | None = None) -> dict:
    """Per method: per walking frame, the current observation P and the memory P at every window point.
    prob_ice[method][n]: probability map (any resolution covering the image) of walking frame n.
    count_thr {method: thr}: also count, per window point, the frames its cell was seen above thr (CountMemory).
    -> {"gt": [F, ny, nx] bool, "episode": [F], "frame": [F], method: {"now": [F, ny, nx] (nan unseen), "mem": ...,
        ["count": ...]}}"""
    eps = split.walk_episodes()
    count_thr = count_thr or {}
    out = {"gt": [], "episode": [], "frame": [], "height": [], "cmd": [], "policy": []}
    out.update({m: {"now": [], "mem": [], **({"count": []} if m in count_thr else {})} for m in prob_ice})
    pol_ids = {p: i for i, p in enumerate(load_interface()["world_model"]["policies"])}
    for e, frames in enumerate(eps):
        mems = {m: IceMemory(mem_cfg["res"], mem_cfg["max_age_s"]) for m in prob_ice}
        counts = {m: CountMemory(mem_cfg["res"], t) for m, t in count_thr.items()}
        for n in frames:
            fr = split.frames[n]
            bp, _ = pose(fr["base"])
            yaw = float(quat_yaw(np.asarray(fr["base"]["quat_wxyz"])))
            heights = np.asarray(fr["window"]["height"], np.float64)
            pts = window_points(bp[0], bp[1], yaw, heights, lay)
            cp, cR = pose(fr["camera"])
            occ = np.asarray(fr["window"]["occluded"], bool)
            for m, maps in prob_ice.items():
                p, rng, seen = observe(cam, cp, cR, pts, maps[n], occ)
                mems[m].update(pts, p, rng, seen, float(fr["t_s"]))
                out[m]["now"].append(p)
                out[m]["mem"].append(mems[m].read(pts))
                if m in counts:
                    counts[m].update(pts, p, seen)
                    out[m]["count"].append(counts[m].read(pts))
            out["gt"].append(np.asarray(fr["window"]["ice"]) == 1)
            out["episode"].append(e)
            out["frame"].append(n)
            out["height"].append(heights)
            out["cmd"].append(fr["cmd"])
            out["policy"].append(pol_ids[fr["policy"]])
    res = {k: np.asarray(v) for k, v in out.items() if not isinstance(v, dict)}
    for m in prob_ice:
        res[m] = {k: np.asarray(v) for k, v in out[m].items()}
    return res


def concat_bev(bevs: list[dict]) -> dict:
    """Pool walk_bev outputs of several splits along frames (episode ids kept unique; "frame" stays per split)."""
    bevs = [b for b in bevs if len(b["gt"])]
    if not bevs:
        return {"gt": np.zeros((0,))}
    out, off, eps = {}, 0, []
    for b in bevs:
        eps.append(b["episode"] + off)
        off += int(b["episode"].max()) + 1
    for k, v in bevs[0].items():
        if isinstance(v, dict):
            out[k] = {kk: np.concatenate([b[k][kk] for b in bevs]) for kk in v}
        else:
            out[k] = np.concatenate(eps) if k == "episode" else np.concatenate([b[k] for b in bevs])
    return out


def band_masks(lay) -> dict[str, np.ndarray]:
    fwd = window_forward_m(lay)
    return {b: (fwd >= lo) & (fwd < hi) for b, (lo, hi) in BANDS.items()}


def select_threshold(bev: dict, method: str, lay) -> float:
    band = band_masks(lay)[KEY_BAND][None]
    p, y = bev[method]["mem"], bev["gt"]
    sel = np.broadcast_to(band, y.shape)
    pp, yy = np.nan_to_num(p[sel], nan=0.0), y[sel]
    cands = np.unique(np.round(np.concatenate([np.linspace(0.05, 0.95, 19), np.quantile(pp[pp > 0], np.linspace(0, 1, 21)) if (pp > 0).any() else []]), 4))
    scores = [(f1(pp > t, yy), -abs(t - 0.5), t) for t in cands]
    return float(max(scores)[2])


def bev_metrics(bev: dict, method: str, thr: float, lay) -> dict:
    out = {}
    y = bev["gt"]
    for b, m in band_masks(lay).items():
        sel = np.broadcast_to(m[None], y.shape)
        now, mem = bev[method]["now"][sel], bev[method]["mem"][sel]
        yy = y[sel]
        seen = np.isfinite(now)
        out[b] = {"points": int(sel.sum()), "ice_frac": float(yy.mean()) if len(yy) else float("nan"),
                  "observed_frac_now": float(seen.mean()) if len(seen) else float("nan"),
                  "f1_now": f1(now[seen] > thr, yy[seen]) if seen.any() else float("nan"),
                  "auroc_now": auroc(now[seen], yy[seen]) if seen.any() else float("nan"),
                  "f1_memory": f1(np.nan_to_num(mem, nan=0.0) > thr, yy),
                  "auroc_memory": auroc(np.nan_to_num(mem, nan=0.0), yy)}
    return out


# --- slowdown agreement ---------------------------------------------------------------------------------------
@torch.no_grad()
def slowdown(risk_model, heights: np.ndarray, ice: np.ndarray, cmd: np.ndarray, pid: np.ndarray, lay, chunk: int = 256) -> np.ndarray:
    """Deployed slowdown decisions [F] (yaml terrain_risk.slowdown) for windows heights / ice [F, ny, nx]."""
    slow = load_interface()["terrain_risk"]["slowdown"]
    pols = load_interface()["world_model"]["policies"]
    out = []
    for s in range(0, len(heights), chunk):
        sl = slice(s, s + chunk)
        h = torch.as_tensor(heights[sl] - heights[sl].mean(axis=(1, 2), keepdims=True), dtype=torch.float32)[:, None]
        ic = torch.as_tensor(ice[sl], dtype=torch.float32)[:, None]
        c = torch.as_tensor(cmd[sl], dtype=torch.float32)
        cond = cond_vector(c, torch.as_tensor(pid[sl]))
        r = risk_model(h, cond, ic)[:, 0]
        r0 = risk_model(h, cond, torch.zeros_like(ic))[:, 0]
        m = corridor_mask(c, lay)
        total = torch.where(m, r, 0).amax((1, 2)).numpy()
        excess = torch.where(m, r - r0, 0).amax((1, 2)).numpy()
        for k, p in enumerate(pid[sl]):
            pol = pols[int(p)]
            kind, thr = slow["trigger"][pol], slow["threshold"][pol]
            v = total[k] if kind == "total" else excess[k]
            out.append(bool(thr is not None and v > thr))
    return np.asarray(out)


@torch.no_grad()
def pixel_counts(model, rgb: np.ndarray, lab: np.ndarray, dev: str, batch: int = 64) -> np.ndarray:
    """Per frame ice (tp, fp, fn) [N, 3] at full resolution, argmax as seg_metrics."""
    import torch.nn.functional as F

    from .train import to_tensor

    model.eval()
    out = []
    for s in range(0, len(rgb), batch):
        idx = np.arange(s, min(s + batch, len(rgb)))
        logits = model(to_tensor(rgb, idx, dev))
        pr = F.interpolate(logits, size=lab.shape[1:], mode="bilinear", align_corners=False).argmax(1).cpu().numpy() == 1
        y = np.asarray(lab[idx]) == 1
        out.append(np.stack([(pr & y).sum((1, 2)), (pr & ~y).sum((1, 2)), (~pr & y).sum((1, 2))], 1))
    return np.concatenate(out)


def pooled(c: np.ndarray) -> dict:
    """Pooled ice IoU / precision / recall from per-frame (tp, fp, fn) rows."""
    tp, fp, fn = (int(v) for v in np.asarray(c).reshape(-1, 3).sum(0))
    return {"ice_iou": tp / max(1, tp + fp + fn), "ice_precision": tp / max(1, tp + fp), "ice_recall": tp / max(1, tp + fn),
            "frames": int(np.asarray(c).reshape(-1, 3).shape[0])}


CONTRAST_BINS = {"no ice": (-np.inf, 0), "<5": (0, 5), "5-12": (5, 12), "12-25": (12, 25), ">=25": (25, np.inf)}


def is_dim(light: dict | None) -> bool:
    """Handoff 14.8's dim tail: sun elevation <= 20 deg or intensity <= 0.5."""
    return bool(light) and (light["elevation_deg"] <= 20 or light["intensity"] <= 0.5)


def boot_episodes(ep: np.ndarray, stat, n: int = 2000, seed: int = 0) -> list[float]:
    """95 % CI of stat(sel) over episode resamples; stat takes a boolean/int index array of frames."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(ep)
    rows = {e: np.nonzero(ep == e)[0] for e in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq))
        vals.append(stat(np.concatenate([rows[e] for e in pick])))
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if len(vals) else [float("nan")] * 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--train", nargs="+", default=None, help="splits the colour threshold is fitted on")
    p.add_argument("--val", nargs="+", required=True, help="splits the TinySeg threshold is chosen on")
    p.add_argument("--test", nargs="+", default=[])
    p.add_argument("--risk_run", default=RISK_RUN)
    p.add_argument("--threshold", type=float, default=None, help="override the val-selected threshold")
    p.add_argument("--baseline_run", default=None, help="the deployed model, for the paired comparison (round 2: round 1)")
    p.add_argument("--baseline_threshold", type=float, default=None, help="its threshold (default: yaml rgb_ice.threshold)")
    p.add_argument("--kept_margin", type=float, default=0.03,
                   help="rule 2's non-inferiority margin on privileged slowdowns kept (round 2: 0.03, round 3: 0.05)")
    p.add_argument("--extra_run", default=None,
                   help="one more model, reported only, as name=<run dir>@<threshold> (round 3: round 2's model)")
    p.add_argument("--select_only", action="store_true",
                   help="only the val threshold and the val memory F1 at 0.75-1.2 m (candidate selection) -> <out>/select_<run>.json")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if not args.select_only and not (args.train and args.test):
        p.error("--train and --test are required unless --select_only")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    itf = load_interface()
    cam, lay, mem_cfg = load_camera(itf), load_risk_layout(itf), itf["rgb_ice"]["memory"]
    model, ck = load_model(Path(args.run) / "model.pt", args.device)
    models = {"tinyseg": model}
    bthr = None
    if args.baseline_run:
        models["round1"], _ = load_model(Path(args.baseline_run) / "model.pt", args.device)
        bthr = args.baseline_threshold if args.baseline_threshold is not None else float(itf["rgb_ice"]["threshold"])
    extra = None
    if args.extra_run:
        name, rest = args.extra_run.split("=", 1)
        epath, ethr = rest.rsplit("@", 1)
        extra = (name, float(ethr))
        models[name], _ = load_model(Path(epath) / "model.pt", args.device)

    def model_maps(split: RgbSplit, rgb: np.ndarray, names, chunk: int = 2048) -> dict[str, dict]:
        """P(ice) maps of the walking frames only (the BEV metrics need no others)."""
        walk = [n for e in split.walk_episodes() for n in e]
        res = {m: {} for m in names}
        for s in range(0, len(walk), chunk):
            w = walk[s:s + chunk]
            x = np.asarray(rgb[np.asarray(w)])
            for m in names:
                res[m].update(zip(w, predict(models[m], x, args.device)[:, 1].copy()))
        return res

    # threshold on val
    thr, val_f1 = args.threshold, None
    if thr is None or args.select_only:
        vbevs = []
        for v in args.val:  # pooled over the val splits
            vs = RgbSplit(v)
            vrgb, _ = vs.images()
            vbevs.append(walk_bev(vs, model_maps(vs, vrgb, ["tinyseg"]), cam, lay, mem_cfg))
        vbev = concat_bev(vbevs)
        if thr is None:
            thr = select_threshold(vbev, "tinyseg", lay) if len(vbev["gt"]) else 0.5
        val_f1 = bev_metrics(vbev, "tinyseg", thr, lay)[KEY_BAND]["f1_memory"] if len(vbev["gt"]) else float("nan")
    print(f"[rgb_eval] TinySeg threshold {thr:.4f}, val memory F1 at {KEY_BAND} m {val_f1}", flush=True)
    if args.select_only:
        sel = {"run": str(args.run), "checkpoint_iter": ck.get("iter"), "augment": ck.get("args", {}).get("augment", "A"),
               "val": args.val, "threshold": thr, "val_memory_f1_key_band": val_f1, "val_ice_iou": ck.get("val", {}).get("ice_iou")}
        (out / f"select_{Path(args.run).name}.json").write_text(json.dumps(sel, indent=1, default=float))
        print(f"[rgb_eval] wrote {out / f'select_{Path(args.run).name}.json'}")
        return

    from .train import load_arrays

    risk_model, _ = load_risk_model(Path(args.risk_run) / "model.pt", "cpu")
    trgb, tlab, _ = load_arrays(args.train)
    colour = ColourThreshold.fit(trgb, tlab)
    del trgb, tlab
    print(f"[rgb_eval] colour threshold {colour.p} (train ice IoU {colour.train_iou:.3f})", flush=True)

    results = {"run": str(args.run), "checkpoint_iter": ck.get("iter"), "augment": ck.get("args", {}).get("augment", "A"),
               "threshold": thr, "val": args.val, "val_memory_f1_key_band": val_f1, "baseline_run": args.baseline_run,
               "baseline_threshold": bthr, "kept_margin": args.kept_margin, "extra": args.extra_run,
               "colour": colour.p, "colour_train_iou": colour.train_iou, "bands_m": BANDS, "splits": {}}
    for d in args.test:
        s = RgbSplit(d)
        rgb, lab = s.images()
        r = {"frames": len(s), "pixels": {m: seg_metrics(mdl, rgb, lab, args.device) for m, mdl in models.items()}}
        pc = {m: pixel_counts(mdl, rgb, lab, args.device) for m, mdl in models.items()}
        cc = np.zeros((len(s), 3), np.int64)
        for n in range(len(s)):  # pooled over all pixels, as TinySeg's
            pr, y = colour(np.asarray(rgb[n])) > 0.5, np.asarray(lab[n]) == 1
            cc[n] = (pr & y).sum(), (pr & ~y).sum(), (~pr & y).sum()
        pc["colour"] = cc
        r["pixels"]["colour"] = pooled(cc)
        fam = np.array([fr.get("appearance", "?") for fr in s.frames])
        kind = np.array([fr["kind"] for fr in s.frames])
        contrast = np.array([fr.get("ice_contrast", np.nan) for fr in s.frames], float)
        dim = np.array([is_dim(fr.get("light")) for fr in s.frames])
        style = np.array([fr.get("style", "") for fr in s.frames])
        r["pixels_by_family"] = {f"{f} / {k}": {m: pooled(c[(fam == f) & (kind == k)]) for m, c in pc.items()}
                                 for f in np.unique(fam) for k in np.unique(kind) if ((fam == f) & (kind == k)).any()}
        if np.isfinite(contrast).any():
            r["pixels_by_contrast"] = {b: {m: pooled(c[(contrast >= lo) & (contrast < hi)]) for m, c in pc.items()}
                                       for b, (lo, hi) in CONTRAST_BINS.items() if ((contrast >= lo) & (contrast < hi)).any()}
        if any("light" in fr for fr in s.frames):
            r["pixels_by_light"] = {b: {m: pooled(c[sel]) for m, c in pc.items()} for b, sel in (("dim", dim), ("normal", ~dim)) if sel.any()}
        if (style != "").any():
            r["pixels_by_style"] = {st: {m: pooled(c[style == st]) for m, c in pc.items()} for st in np.unique(style)}

        cm = model_maps(s, rgb, list(models))
        walk = [n for e in s.walk_episodes() for n in e]
        cm["colour"] = {n: colour(np.asarray(rgb[n])).astype(np.uint8) for n in walk}
        bev = walk_bev(s, cm, cam, lay, mem_cfg, count_thr={"tinyseg": thr})
        if len(bev["gt"]):
            r["bev"] = {"tinyseg": bev_metrics(bev, "tinyseg", thr, lay), "colour": bev_metrics(bev, "colour", 0.5, lay)}
            if bthr is not None:
                r["bev"]["round1"] = bev_metrics(bev, "round1", bthr, lay)
            if extra:
                r["bev"][extra[0]] = bev_metrics(bev, extra[0], extra[1], lay)
            band = np.broadcast_to(band_masks(lay)[KEY_BAND][None], bev["gt"].shape)
            ep = bev["episode"]

            def band_f1(method, t):
                def stat(idx):
                    mm = np.nan_to_num(bev[method]["mem"][idx], nan=0.0)[band[idx]]
                    return f1(mm > t, bev["gt"][idx][band[idx]])
                return stat

            diff = lambda idx: band_f1("tinyseg", thr)(idx) - band_f1("colour", 0.5)(idx)  # noqa: E731
            allf = np.arange(len(ep))
            r["paired_memory_f1_key_band"] = {"diff": diff(allf), "ci95": boot_episodes(ep, diff), "episodes": int(len(np.unique(ep)))}
            # slowdown decisions
            mem_ice = lambda m, t: np.nan_to_num(bev[m]["mem"], nan=0.0) > t  # noqa: E731
            ice_ch = {"privileged": bev["gt"], "tinyseg": mem_ice("tinyseg", thr), "colour": mem_ice("colour", 0.5),
                      "none": np.zeros_like(bev["gt"]), "tinyseg_2obs": mem_ice("tinyseg", thr) & (bev["tinyseg"]["count"] >= 2)}
            if bthr is not None:
                ice_ch["round1"] = mem_ice("round1", bthr)
            if extra:
                ice_ch[extra[0]] = mem_ice(extra[0], extra[1])
            r["two_obs_memory_f1_key_band"] = f1(ice_ch["tinyseg_2obs"][band], bev["gt"][band])
            dec = {k: slowdown(risk_model, bev["height"], v.astype(np.float32), bev["cmd"], bev["policy"], lay) for k, v in ice_ch.items()}
            priv = dec["privileged"]
            others = [k for k in dec if k != "privileged"]

            def false_rate(m):
                return lambda idx: float((dec[m][idx] & ~priv[idx]).mean())

            def kept(m):
                return lambda idx: float((dec[m][idx] & priv[idx]).sum() / priv[idx].sum()) if priv[idx].any() else float("nan")

            r["slowdown"] = {"rate": {k: float(v.mean()) for k, v in dec.items()},
                             "agreement_with_privileged": {k: float((dec[k] == priv).mean()) for k in others},
                             "privileged_slow_recall": {k: kept(k)(allf) for k in others},
                             "false_slowdown_rate": {k: false_rate(k)(allf) for k in others}}
            ad = lambda idx: float((dec["tinyseg"][idx] == priv[idx]).mean() - (dec["colour"][idx] == priv[idx]).mean())  # noqa: E731
            r["paired_slowdown_agreement"] = {"diff": ad(allf), "ci95": boot_episodes(ep, ad)}
            wdim = dim[bev["frame"]]
            r["slowdown_by_light"] = {b: {"frames": int(sel.sum()), "privileged_rate": float(priv[sel].mean()),
                                          **{k: {"false_slowdown_rate": false_rate(k)(np.nonzero(sel)[0]),
                                                 "privileged_slow_recall": kept(k)(np.nonzero(sel)[0])} for k in others}}
                                      for b, sel in (("dim", wdim), ("normal", ~wdim)) if sel.any()}
            if bthr is not None:
                fd = lambda idx: false_rate("tinyseg")(idx) - false_rate("round1")(idx)  # noqa: E731
                kd = lambda idx: kept("tinyseg")(idx) - kept("round1")(idx)  # noqa: E731
                cf, ckp, cr = boot_episodes(ep, fd), boot_episodes(ep, kd), r["paired_memory_f1_key_band"]["ci95"]
                vb = {"false_slowdown": {"this": false_rate("tinyseg")(allf), "baseline": false_rate("round1")(allf),
                                         "diff": fd(allf), "ci95": cf, "pass": bool(cf[1] < 0)},
                      "privileged_slowdowns_kept": {"this": kept("tinyseg")(allf), "baseline": kept("round1")(allf),
                                                    "diff": kd(allf), "ci95": ckp, "pass": bool(ckp[0] > -args.kept_margin)},
                      "memory_f1_vs_colour": {"diff": r["paired_memory_f1_key_band"]["diff"], "ci95": cr, "pass": bool(cr[0] > 0)}}
            wstyle = style[bev["frame"]]
            if (wstyle != "").any():
                r["slowdown_by_style"] = {}
                for st in np.unique(wstyle):
                    idx = np.nonzero(wstyle == st)[0]
                    e = {"frames": int(len(idx)), "episodes": int(len(np.unique(ep[idx]))), "privileged_rate": float(priv[idx].mean()),
                         **{k: {"false_slowdown_rate": false_rate(k)(idx), "privileged_slow_recall": kept(k)(idx)} for k in others}}
                    if bthr is not None:  # rule 4 (round 3): point estimates within each style
                        e["pass"] = bool(e["tinyseg"]["false_slowdown_rate"] <= e["round1"]["false_slowdown_rate"]
                                         and e["tinyseg"]["privileged_slow_recall"] >= e["round1"]["privileged_slow_recall"] - args.kept_margin)
                    r["slowdown_by_style"][st] = e
                if bthr is not None:
                    vb["per_style"] = {"pass": all(e["pass"] for e in r["slowdown_by_style"].values())}
            if bthr is not None:
                vb["all_pass"] = all(v["pass"] for v in vb.values())
                r["vs_baseline"] = vb
        results["splits"][Path(d).name] = r
        print(f"[rgb_eval] {Path(d).name}: {json.dumps({k: r[k] for k in r if k in ('pixels', 'paired_memory_f1_key_band', 'vs_baseline')}, default=float)}", flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    write_summary(out / "summary.md", results)
    print(f"[rgb_eval] wrote {out / 'results.json'}")


def write_summary(path: Path, res: dict):
    base = res.get("baseline_run")
    L = [f"# RGB-ice evaluation\n",
         f"run `{res['run']}` (augmentation {res.get('augment', 'A')}), TinySeg threshold {res['threshold']:.3f} (val"
         + (f"; val memory F1 at {KEY_BAND} m {res['val_memory_f1_key_band']:.3f}" if res.get("val_memory_f1_key_band") is not None else "")
         + f"), colour box {res['colour']}\n"]
    if base:
        L.append(f"baseline (round 1): `{base}` at threshold {res['baseline_threshold']:.3f}\n")
    if res.get("extra"):
        L.append(f"also reported: `{res['extra']}` (name=run@threshold)\n")
    margin = res.get("kept_margin", 0.03)
    for name, r in res["splits"].items():
        L.append(f"## {name} ({r['frames']} frames)\n")
        if "vs_baseline" in r:
            vb = r["vs_baseline"]
            L.append("| decision rule (this run vs round 1) | this run | round 1 | diff | 95 % CI | pass |\n|---|---:|---:|---:|---|---|")
            for k, lab in (("false_slowdown", "1. false-slowdown rate (CI upper < 0)"),
                           ("privileged_slowdowns_kept", f"2. privileged slowdowns kept (CI lower > -{margin:g})")):
                x = vb[k]
                L.append(f"| {lab} | {x['this']:.3f} | {x['baseline']:.3f} | {x['diff']:+.3f} | {x['ci95'][0]:+.3f} .. {x['ci95'][1]:+.3f} | {'yes' if x['pass'] else 'NO'} |")
            x = vb["memory_f1_vs_colour"]
            L.append(f"| 3. memory F1 at {KEY_BAND} m, this run - colour (CI lower > 0) | | | {x['diff']:+.3f} | {x['ci95'][0]:+.3f} .. {x['ci95'][1]:+.3f} | {'yes' if x['pass'] else 'NO'} |")
            if "per_style" in vb:
                L.append(f"| 4. per style: false not above round 1, kept within {margin:g} (point estimates) | | | | | {'yes' if vb['per_style']['pass'] else 'NO'} |")
            L.append(f"\nAll rules: **{'pass' if vb['all_pass'] else 'fail'}**\n")
        L.append("| pixels | ice IoU | precision | recall |\n|---|---:|---:|---:|")
        for m in r["pixels"]:
            x = r["pixels"].get(m, {})
            if x:
                L.append(f"| {m} | {x['ice_iou']:.3f} | {x['ice_precision']:.3f} | {x['ice_recall']:.3f} |")
        if "bev" in r:
            ms = [m for m in r["bev"] if m != "colour"]
            L.append("\n| BEV band (m ahead) | ice share | observed now | " + " | ".join(f"{m} F1 now | {m} F1 memory | {m} AUROC memory" for m in ms)
                     + " | colour F1 memory |")
            L.append("|---|---:|---:|" + "---:|" * (3 * len(ms) + 1))
            for b in BANDS:
                t, c = r["bev"]["tinyseg"][b], r["bev"]["colour"][b]
                cells = " | ".join(f"{r['bev'][m][b]['f1_now']:.3f} | {r['bev'][m][b]['f1_memory']:.3f} | {r['bev'][m][b]['auroc_memory']:.3f}" for m in ms)
                L.append(f"| {b} | {t['ice_frac']:.3f} | {t['observed_frac_now']:.2f} | {cells} | {c['f1_memory']:.3f} |")
            pf = r["paired_memory_f1_key_band"]
            L.append(f"\nMemory F1 at {KEY_BAND} m, TinySeg - colour: {pf['diff']:+.3f} (95 % CI {pf['ci95'][0]:+.3f} .. {pf['ci95'][1]:+.3f}, "
                     f"{pf['episodes']} episodes). Second-observation memory (ablation): {r['two_obs_memory_f1_key_band']:.3f}\n")
            sd = r["slowdown"]
            L.append("| slowdown (deployed rule) | rate | false-slowdown rate | agreement with privileged | privileged slowdowns kept |\n|---|---:|---:|---:|---:|")
            L.append(f"| privileged | {sd['rate']['privileged']:.3f} | 0 | 1 | 1 |")
            for k in sd["agreement_with_privileged"]:
                L.append(f"| {k} | {sd['rate'][k]:.3f} | {sd['false_slowdown_rate'][k]:.3f} | {sd['agreement_with_privileged'][k]:.3f} | {sd['privileged_slow_recall'][k]:.3f} |")
            pa = r["paired_slowdown_agreement"]
            L.append(f"\nAgreement, TinySeg - colour: {pa['diff']:+.3f} (95 % CI {pa['ci95'][0]:+.3f} .. {pa['ci95'][1]:+.3f})\n")
            ks = [k for k in sd["rate"] if k not in ("privileged", "none", "tinyseg_2obs")]
            for key, title in (("slowdown_by_style", "style"), ("slowdown_by_light", "light")):
                if r.get(key):
                    L.append(f"| {title} (walking frames) | frames | privileged rate | " + " | ".join(f"{k} false / kept" for k in ks)
                             + (" | rule 4 |" if key == "slowdown_by_style" and base else " |"))
                    L.append("|---|---:|---:|" + "---|" * len(ks) + ("---|" if key == "slowdown_by_style" and base else ""))
                    for b, x in r[key].items():
                        L.append(f"| {b} | {x['frames']} | {x['privileged_rate']:.3f} | "
                                 + " | ".join(f"{x[k]['false_slowdown_rate']:.3f} / {x[k]['privileged_slow_recall']:.3f}" for k in ks)
                                 + (f" | {'yes' if x.get('pass') else 'NO'} |" if key == "slowdown_by_style" and base else " |"))
                    L.append("")
        for key, title in (("pixels_by_family", "family / frame kind"), ("pixels_by_style", "style"),
                           ("pixels_by_contrast", "ice_contrast (frame)"), ("pixels_by_light", "light")):
            if r.get(key):
                ms = list(next(iter(r[key].values())))
                L.append(f"| pixels by {title} | frames | " + " | ".join(f"{m} IoU / P / R" for m in ms) + " |")
                L.append("|---|---:|" + "---|" * len(ms))
                for b, x in r[key].items():
                    L.append(f"| {b} | {x[ms[0]]['frames']} | " + " | ".join(f"{x[m]['ice_iou']:.3f} / {x[m]['ice_precision']:.3f} / {x[m]['ice_recall']:.3f}" for m in ms) + " |")
                L.append("")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
