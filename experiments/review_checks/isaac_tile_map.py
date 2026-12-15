"""Env -> terrain tile of experiment 1's Isaac events_test runs (4095 envs, terrain seed 310), for the cluster bootstrap.

The runs do not record the tile. Isaac Lab assigns it once, when the scene is built
(TerrainImporter._compute_env_origins_curriculum, curriculum off, max_init_terrain_level None):
  col  = floor(i / (N / num_cols))                      (deterministic)
  row  = torch.randint(0, num_rows, (N,), device=cuda)  (after configure_seed(cfg.seed = 310))
Falls keep the env on its tile (terrain_levels curriculum is None), and the rollout seed (env.reset(seed)) comes after
the draw, so env i sits on the same tile in every seed and arm.

The CUDA generator has already advanced by a fixed Philox offset when the draw happens (other draws during scene
creation). Find it on the collector run of the same split, logs/wm_data/w7_events_test (4096 envs, terrain seed 310,
same env config), whose tile.npy records the tile under every base at t = 0: the draw must reproduce all 4096 rows.
Then apply the same offset to N = 4095 and check it on experiment 1's own data (walking speed per tile against the
collector's, vs random row maps).

Uses the GPU for a few small torch.randint calls (seconds, < 0.5 GB). Writes isaac_events_test_tiles.json next to it.

  env -u PYTHONPATH PYTHONPATH=. python experiments/review_checks/isaac_tile_map.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from isaac.closed_loop_summary import load_runs

OUT = Path(__file__).with_name("isaac_events_test_tiles.json")
COLLECTOR = Path("logs/wm_data/w7_events_test")
RUNS = Path("experiments/w8_closed_loop/isaac")
N_EXP1, TERRAIN_SEED = 4095, 310


def env_cols(n: int, num_cols: int) -> np.ndarray:
    """Isaac Lab's terrain_types, computed the same way (torch, on the sim device): float division at the boundaries."""
    return torch.div(torch.arange(n, device="cuda"), (n / num_cols), rounding_mode="floor").to(torch.long).cpu().numpy()


def draw_rows(gen, seed: int, n: int, rows: int, offset: int) -> np.ndarray:
    torch.cuda.manual_seed(seed)
    gen.set_offset(offset)
    return torch.randint(0, rows, (n,), device="cuda").cpu().numpy()


def main():
    meta = json.loads((COLLECTOR / "meta.json").read_text())
    nr, nc, n_col = meta["terrain"]["num_rows"], meta["terrain"]["num_cols"], meta["num_envs"]
    assert meta["seed"] == TERRAIN_SEED and meta["split"] == "events_test", meta
    t0 = np.load(COLLECTOR / "tile.npy", mmap_mode="r")[0].astype(int)
    assert (t0 >= 0).all()
    torch.cuda.init()
    assert np.array_equal(t0 % nc, env_cols(n_col, nc)), "columns are not Isaac Lab's terrain_types"
    gen = torch.cuda.default_generators[0]
    offset = None
    for off in range(0, 100_000, 4):
        if np.array_equal(draw_rows(gen, TERRAIN_SEED, n_col, nr, off), t0 // nc):
            offset = off
            break
    assert offset is not None, "no Philox offset reproduces the collector's tiles"
    rows = draw_rows(gen, TERRAIN_SEED, N_EXP1, nr, offset)
    assert np.array_equal(rows, draw_rows(gen, TERRAIN_SEED, n_col, nr, offset)[:N_EXP1])  # prefix of the 4096 draw
    cols = env_cols(N_EXP1, nc)
    tile = rows * nc + cols

    # check on experiment 1's own data: per-tile walking speed after the event (all events_test runs) vs the
    # collector's per-tile speed over steps 0-199, against random row maps
    runs = [r for r in load_runs(RUNS) if r["terrain"] == "events_test"]
    sp = [np.where(r["cols"]["post_steps"] > 50, r["cols"]["dist_post_m"] / np.maximum(r["cols"]["post_steps"], 1) / 0.02, np.nan)
          for r in runs]
    x = np.nanmean(sp, 0)
    rp = np.load(COLLECTOR / "root_pos.npy", mmap_mode="r")
    ended = (np.asarray(np.load(COLLECTOR / "terminated.npy", mmap_mode="r")[:200]).any(0)
             | np.asarray(np.load(COLLECTOR / "truncated.npy", mmap_mode="r")[:200]).any(0))
    y = np.where(ended, np.nan, np.linalg.norm(np.asarray(rp[199, :, :2]) - np.asarray(rp[0, :, :2]), axis=1) / (199 * 0.02))

    def tile_means(v, tmap):
        return np.array([np.nanmean(v[tmap == k]) if (tmap == k).any() else np.nan for k in range(nr * nc)])

    b = tile_means(y, t0)

    def corr(tmap):
        a = tile_means(x, tmap)
        ok = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[ok], b[ok])[0, 1])

    rng = np.random.default_rng(0)
    null = [corr(rng.integers(0, nr, N_EXP1) * nc + cols) for _ in range(1000)]
    check = {"tile_speed_corr": corr(tile), "null_mean": float(np.mean(null)), "null_max": float(np.max(null)),
             "null_n": len(null), "p_null": float((np.array(null) >= corr(tile)).mean())}
    types = {r * nc + c: name for r, c, name, _ in meta["terrain"]["tiles"]}
    out = {"how": __doc__.strip().splitlines()[0], "terrain_seed": TERRAIN_SEED, "num_rows": nr, "num_cols": nc,
           "num_envs": N_EXP1, "philox_offset": offset,
           "collector_rows_reproduced": f"{n_col}/{n_col}",
           "exp1_same_tile_as_collector_env": int((tile == t0[:N_EXP1]).sum()),
           "speed_check": check, "tile": tile.tolist(),
           "tile_type": [types[k] for k in tile.tolist()]}
    OUT.write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k not in ("tile", "tile_type")}, indent=1))


if __name__ == "__main__":
    main()
