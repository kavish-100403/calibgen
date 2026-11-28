"""Append extra MOABB datasets to the diffusion training file (Exp 17; runs on HPC).
Only datasets that passed the quality rule (scripts/exp17_quality.py) are passed in.
Each subject x session is Euclidean-aligned with all of its own trials (as for OpenBMI in diff_train.npz);
then each subject keeps at most 400 trials (random, class-balanced, seed 0), the OpenBMI maximum, so that
no single dataset dominates (rule fixed in results/EXPERIMENT_LOG.md before any quality check).
  python scripts/extend_diff_train.py wang2026 guttmannflury2025 chang2025 forenzo2023
Writes data/processed/diff_train_plus.npz (validation trials unchanged: held-out PhysioNet only).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import PROC_DIR  # noqa: E402

CAP = 400


def capped(y, subject, rng):
    """Indices keeping at most CAP trials per subject, half per class where possible."""
    keep = []
    for s in np.unique(subject):
        ix = [np.where((subject == s) & (y == c))[0] for c in (0, 1)]
        if sum(map(len, ix)) <= CAP:
            keep.extend(np.concatenate(ix))
            continue
        n = [min(len(ix[0]), CAP // 2), min(len(ix[1]), CAP // 2)]
        n[0], n[1] = min(len(ix[0]), CAP - n[1]), min(len(ix[1]), CAP - n[0])  # fill up if one class is short
        keep.extend(np.concatenate([rng.choice(i, k, replace=False) for i, k in zip(ix, n)]))
    return np.sort(np.array(keep, dtype=np.int64))


if __name__ == "__main__":
    base = np.load(PROC_DIR / "diff_train.npz")
    X, y = [base["X"]], [base["y"]]
    rng = np.random.default_rng(0)
    for name in sys.argv[1:]:
        f = PROC_DIR / f"{name}.npz"
        if not f.exists():
            print(f"{name}: not found, skipped")
            continue
        d = np.load(f, allow_pickle=False)
        grp = d["subject"] * 100 + np.unique(d["session"], return_inverse=True)[1]
        Xa = align_per_subject(d["X"], grp)
        k = capped(d["y"], d["subject"], rng)
        X.append(Xa[k].astype(np.float16))
        y.append(d["y"][k])
        print(f"{name}: {len(np.unique(d['subject']))} subjects, {len(d['y'])} trials -> {len(k)} after the "
              f"{CAP}/subject cap, aligned std {Xa.std():.2f}", flush=True)
    X, y = np.concatenate(X), np.concatenate(y)
    np.savez_compressed(PROC_DIR / "diff_train_plus.npz", X=X, y=y, Xv=base["Xv"], yv=base["yv"])
    print(f"diff_train_plus: {X.shape} (was {base['X'].shape}), class counts {np.bincount(y)}")
