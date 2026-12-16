"""Review check 3: numbers the paper quotes, recomputed from the run files and logs/ (docs/review_checks_linux.md, task 3).

1. Dynamics training and fall-head refit: from logs/wm/<run>/run_info.json, history.json, the checkpoints, and the
   train_ok masks recomputed from the recorded arrays (models/world_model/dataset.py rules).
2. The deployed detector, exactly as Unity and OnlineMonitor run it: the yaml's world_model.surprisal (rounded
   per-policy m0, s0, k, h, spike_z; var_floor; joints weights, norm, clip 25), on the deployed model
   (model_fall.pt). Key-event detection within 2 s on w4_events (selection split) and w7_events_test (fresh copy);
   false-alarm counts on w4_clean halves and w6_geo_test with exact Poisson 95 % intervals; the spike threshold quantile.
   The same detector with the full-precision values of experiments/w5_surprisal/results.json is also run.

  env -u PYTHONPATH PYTHONPATH=. ~/miniforge3/envs/env_isaaclab/bin/python experiments/review_checks/quoted_numbers.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chi2

from isaac.interface import load_interface
from models.world_model import evaluate as wm_eval
from models.world_model.dataset import WMData, train_envs, val_envs
from models.world_model.ensemble import load_model
from models.world_model.surprisal import weights
from models.world_model_jepa.compare import alarms, event_report

RUN = Path("logs/wm/2026-11-07_22-45-27_w4_wm_nominal")
ARL = 30000.0
POLICIES = ["v1", "v2"]


def poisson_ci(n: int) -> tuple[float, float]:
    """Exact (Garwood) 95 % interval for a Poisson count."""
    lo = 0.0 if n == 0 else chi2.ppf(0.025, 2 * n) / 2
    return float(lo), float(chi2.ppf(0.975, 2 * n + 2) / 2)


# --- 1. training numbers ----------------------------------------------------------------------------------------
def train_ok_count(split: Path, envs: np.ndarray) -> int:
    meta = json.loads((split / "meta.json").read_text())
    T = int(meta["steps_written"])
    ld = lambda n: np.asarray(np.load(split / f"{n}.npy", mmap_mode="r")[:T][:, envs])  # noqa: E731  [T, n]
    term, trunc, es, push = ld("terminated"), ld("truncated"), ld("episode_step"), ld("push")
    t_idx = np.arange(T)[:, None]
    trans_ok = (t_idx < T - 1) & ~(term | trunc)
    return int((trans_ok & (es >= 1) & ~push).sum())


def training_numbers() -> dict:
    info = json.loads((RUN / "run_info.json").read_text())
    hist = json.loads((RUN / "history.json").read_text())
    ck_model = torch.load(RUN / "model.pt", map_location="cpu", weights_only=False)
    ck_fall = torch.load(RUN / "model_fall.pt", map_location="cpu", weights_only=False)
    data = Path(info["data"])
    meta = json.loads((data / "meta.json").read_text())
    N, T = meta["num_envs"], meta["steps_written"]
    va, tr = val_envs(N), train_envs(N)
    a = info["args"]
    total, warmup = info["iters"], min(500, info["iters"] // 10)
    lam = lambda i: min(1.0, (i + 1) / max(1, warmup)) * 0.5 * (1 + np.cos(np.pi * min(1.0, i / max(1, total))))  # noqa: E731
    fr = ck_fall["fall_refit"]
    fmeta = json.loads((Path(fr["data"]) / "meta.json").read_text())
    stop = fr["iters"]
    out = {
        "dynamics": {
            "data": str(data), "num_envs": N, "steps": T, "recorded_steps": N * T,
            "val_envs": int(len(va)), "val_fraction": len(va) / N,
            "train_windows_run_info": info["train_windows"], "train_windows_recomputed": train_ok_count(data, tr),
            "val_windows_available": train_ok_count(data, va), "val_windows_used": 50_000,
            "iters": total, "iters_per_epoch": info["iters_per_epoch"], "epochs_arg": a["epochs"],
            "batch_per_member": a["batch"], "members": a["members"],
            "passes_per_member": total * a["batch"] / info["train_windows"],
            "lr_peak": a["lr"], "lr_schedule": f"linear warmup {warmup} iterations, cosine to 0 at iteration {total}",
            "lr_last_update": a["lr"] * lam(total - 1), "lr_after_last_step": a["lr"] * lam(total),
            "weight_decay": a["weight_decay"], "optimizer": "AdamW",
            "best_iter_run_info": info["best_val"]["iter"], "model_pt_iter": ck_model["iter"],
            "selection": "min over validations (every 2000 iterations) of val nll + fall_bce",
            "validations": len(hist), "wall_min": info["wall_s"] / 60,
        },
        "fall_refit": {
            "data": fr["data"], "num_envs": fmeta["num_envs"], "steps": fmeta["steps_written"],
            "val_every": fr["args"]["val_every"], "patience": fr["args"]["patience"], "max_iters": fr["args"]["iters"],
            "stopped_at": stop, "best_iter": stop - fr["args"]["patience"] * fr["args"]["val_every"],
            "best_val_bce_weighted": fr["best_val_bce"], "pos_weight": fr["pos_weight"],
            "lr": fr["args"]["lr"], "weight_decay": fr["args"]["weight_decay"], "batch_per_member": fr["args"]["batch"],
            "early_stopping_on": "pos_weight-weighted BCE on the val envs (every 23rd) of the refit split",
        },
    }
    assert out["dynamics"]["train_windows_recomputed"] == info["train_windows"]
    return out


# --- 2. detector ----------------------------------------------------------------------------------------------
def fa_counts(sc, al: torch.Tensor, spike: torch.Tensor, env_mask: torch.Tensor) -> dict:
    m = sc.scored & env_mask[:, None]
    fa = al & m & ~sc.prefall
    prev = torch.zeros_like(al)
    prev[:, 1:] = al[:, :-1]
    n, s = int(fa.sum()), int(m.sum())
    lo, hi = poisson_ci(n)
    return {"alarm_steps": n, "scored_steps": s, "per_10min": n / s * ARL, "ci95_per_10min": [lo / s * ARL, hi / s * ARL],
            "spike_alarm_steps": int((fa & spike).sum()), "cusum_only_alarm_steps": int((fa & ~spike).sum()),
            "alarm_onsets": int((fa & ~prev).sum()), "excluded_prefall_alarm_steps": int((al & m & sc.prefall).sum()),
            "scored_steps_prefall": int((m & sc.prefall).sum())}


def key_detect(rep: dict) -> float:
    return float(np.mean([rep[p][e]["detect_2s"] for p in POLICIES for e in wm_eval.KEY_EVENTS]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="logs/wm_data")
    ap.add_argument("--out", default="experiments/review_checks")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    data, out = Path(args.data), Path(args.out)
    res = {"training": training_numbers()}
    print(json.dumps(res["training"], indent=1), flush=True)

    model, _ = load_model(RUN / "model_fall.pt", args.device)
    S = model.state_dim
    s = load_interface()["world_model"]["surprisal"]
    vf_yaml = torch.tensor(s["var_floor"], dtype=torch.float32, device=args.device)
    vf_code = (0.1 * model.out_std[:S]) ** 2
    w5 = json.loads(Path("experiments/w5_surprisal/results.json").read_text())["surprisal"]["best"]
    dets = {"yaml": {"stat": s["statistic"], "weights": s["weights_scheme"], "clip": float(s["clip_z2"]),
                     "per_policy": {p: {k: float(v) for k, v in s["per_policy"][p].items()} for p in POLICIES}},
            "w5_full_precision": {"stat": w5["stat"], "weights": w5["weights"], "clip": float(w5["clip"]),
                                  "per_policy": {p: {k: w5["per_policy"][p][k] for k in ("m0", "s0", "k", "h", "spike_z")} for p in POLICIES}}}
    res["detector"] = {"yaml": dets["yaml"], "weights_match_scheme": bool(np.allclose(weights(s["weights_scheme"]), s["weights"], atol=1e-6)),
                       "var_floor_max_rel_diff_yaml_vs_code": float(((vf_yaml - vf_code).abs() / vf_code).max()),
                       "warmup": s["warmup_steps"], "target_arl_steps": s["target_arl_steps"]}

    def scorer(split: str):
        d = WMData(data / split, device=args.device, extra=True)
        P = wm_eval.predict_split(model, d)
        sc = wm_eval.Scorer(d, P, vf_yaml, int(s["warmup_steps"]))
        del P
        d.scan = d.frames = None
        torch.cuda.empty_cache()
        return d, sc

    def spikes(sc, det):
        sp = sc.spike()
        out_ = torch.zeros_like(sc.scored)
        for i, p in enumerate(POLICIES):
            sel = sc.policy_id == i
            out_[sel] = sp[sel] > det["per_policy"][p]["spike_z"]
        return out_ & sc.scored

    # w4_clean: false alarms per half, spike quantile
    d, sc = scorer("w4_clean")
    half_a = torch.arange(sc.scored.shape[0], device=args.device) % 2 == 0
    sp_raw = sc.spike()
    res["spike_quantile"] = {}
    for i, p in enumerate(POLICIES):
        pa = half_a & (sc.policy_id == i)
        v = sp_raw[pa][sc.scored[pa] & ~sc.prefall[pa]]
        res["spike_quantile"][p] = {"q": 1 - 1 / (2 * ARL), "steps": int(len(v)), "value": float(torch.quantile(v.float(), 1 - 1 / (2 * ARL))),
                                    "yaml_spike_z": s["per_policy"][p]["spike_z"]}
    res["w4_clean"] = {}
    for dn, det in dets.items():
        al, _ = alarms(sc, det, POLICIES)
        spk = spikes(sc, det)
        r = {}
        for i, p in enumerate(POLICIES):
            pol = sc.policy_id == i
            r[p] = {"half_a": fa_counts(sc, al, spk, pol & half_a), "half_b": fa_counts(sc, al, spk, pol & ~half_a),
                    "both_halves": fa_counts(sc, al, spk, pol)}
        res["w4_clean"][dn] = r
    del d, sc, sp_raw
    torch.cuda.empty_cache()

    # detection: w4_events (selection) and w7_events_test (fresh copy)
    for split in ("w4_events", "w7_events_test"):
        d, sc = scorer(split)
        res[split] = {}
        for dn, det in dets.items():
            al, x = alarms(sc, det, POLICIES)
            rep, _ = event_report(sc, al, x, d, POLICIES)
            res[split][dn] = {"key_detect_2s": key_detect(rep),
                              "per_event": {p: {e: {k: rep[p][e][k] for k in ("envs", "detect_1s", "detect_2s", "detect_3s")}
                                                for e in rep[p]} for p in POLICIES}}
        del d, sc
        torch.cuda.empty_cache()

    # w6_geo_test: false alarms on unseen terrain with deep pits
    d, sc = scorer("w6_geo_test")
    res["w6_geo_test"] = {}
    for dn, det in dets.items():
        al, _ = alarms(sc, det, POLICIES)
        spk = spikes(sc, det)
        res["w6_geo_test"][dn] = {p: fa_counts(sc, al, spk, sc.policy_id == i) for i, p in enumerate(POLICIES)}
    del d, sc
    (out / "quoted_numbers.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("spike_quantile", "detector"):
        print(k, json.dumps(res[k]), flush=True)
    for split in ("w4_events", "w7_events_test"):
        print(split, {dn: round(v["key_detect_2s"], 4) for dn, v in res[split].items()})
    for dn in dets:
        for p in POLICIES:
            for h in ("half_a", "half_b", "both_halves"):
                c = res["w4_clean"][dn][p][h]
                print(f"w4_clean {dn} {p} {h}: {c['alarm_steps']} / {c['scored_steps']} = {c['per_10min']:.3f} per 10 min "
                      f"[{c['ci95_per_10min'][0]:.3f}, {c['ci95_per_10min'][1]:.3f}] spike {c['spike_alarm_steps']} onsets {c['alarm_onsets']}")
            c = res["w6_geo_test"][dn][p]
            print(f"w6_geo_test {dn} {p}: {c['alarm_steps']} / {c['scored_steps']} = {c['per_10min']:.3f} "
                  f"[{c['ci95_per_10min'][0]:.3f}, {c['ci95_per_10min'][1]:.3f}] spike {c['spike_alarm_steps']} onsets {c['alarm_onsets']}")
    print(f"[quoted] wrote {out}/quoted_numbers.json", flush=True)


if __name__ == "__main__":
    main()
