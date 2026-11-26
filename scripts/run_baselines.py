"""Run baselines under the leakage-safe protocol.

  --stage tune : nested LOSO on Day 1 ONLY. For every IV-2a subject v, train on
                 v's first k Day-1 trials per class and score on v's REMAINING
                 Day-1 trials, for every config in the method's grid.
                 -> results/tune_<method>.csv
  --stage test : for each target u, pick the config with the best mean inner
                 score over the OTHER 8 subjects (u never influences its own
                 config), train on u's calibration trials, score on u's Day 2.
                 -> results/test_<method>.csv

Usage:
  python scripts/run_baselines.py --stage tune --methods B0 B1 B2
  python scripts/run_baselines.py --stage test --methods B0 B1 B2z B2 B3
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calibgen.config import K_VALUES, RESULTS_DIR, SEEDS  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.methods import METHODS  # noqa: E402
from calibgen.splits import make_split  # noqa: E402

TUNE_SEEDS = [0, 1]


def tune(method, d, subjects, k_values):
    fn, grid = METHODS[method]
    rows = []
    for k in k_values:
        for v in subjects:
            sp = make_split(d, v, k)
            inner_eval = np.setdiff1d(sp.full, sp.calib)  # Day 1 only
            assert not np.isin(inner_eval, sp.test).any()
            for ci, cfg in enumerate(grid):
                for seed in TUNE_SEEDS:
                    acc, kap = fn(cfg, d["X"][sp.calib], d["y"][sp.calib],
                                  d["X"][inner_eval], d["y"][inner_eval], seed)
                    rows.append(dict(method=method, k=k, subject=v, config=ci,
                                     cfg=json.dumps(cfg), seed=seed, acc=acc, kappa=kap))
            print(f"  tune {method} k={k} S{v} done", flush=True)
    return pd.DataFrame(rows)


def select_config(tune_df, target, k):
    """Best config by mean inner accuracy over subjects other than `target`."""
    t = tune_df[(tune_df.k == k) & (tune_df.subject != target)]
    return int(t.groupby("config").acc.mean().idxmax())


def test(method, d, subjects, k_values):
    fn, grid = METHODS[method]
    tune_path = RESULTS_DIR / f"tune_{method}.csv"
    tune_df = pd.read_csv(tune_path) if len(grid) > 1 else None
    if len(grid) > 1 and tune_df is None:
        raise SystemExit(f"run --stage tune for {method} first")
    rows = []
    ks = ["full"] if method == "B3" else k_values
    for k in ks:
        for u in subjects:
            sp = make_split(d, u, 5 if k == "full" else k)
            tr = sp.full if k == "full" else sp.calib
            ci = select_config(tune_df, u, k) if tune_df is not None else 0
            for seed in SEEDS:
                acc, kap = fn(grid[ci], d["X"][tr], d["y"][tr], d["X"][sp.test], d["y"][sp.test], seed)
                rows.append(dict(method=method, k=72 if k == "full" else k, subject=u,
                                 config=ci, cfg=json.dumps(grid[ci]), seed=seed, acc=acc, kappa=kap))
            print(f"  test {method} k={k} S{u} acc={np.mean([r['acc'] for r in rows[-len(SEEDS):]]):.3f}",
                  flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "test"], required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--k", nargs="+", type=int, default=K_VALUES)
    args = ap.parse_args()

    d = load("iv2a")
    subjects = [int(s) for s in np.unique(d["subject"])]
    for m in args.methods:
        t0 = time.time()
        if args.stage == "tune":
            if len(METHODS[m][1]) == 1:
                print(f"{m}: single config, nothing to tune")
                continue
            df = tune(m, d, subjects, args.k)
        else:
            df = test(m, d, subjects, args.k)
        out = RESULTS_DIR / f"{args.stage}_{m}.csv"
        df.to_csv(out, index=False)
        print(f"{m} {args.stage} done in {time.time() - t0:.0f}s -> {out}")
