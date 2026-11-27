"""Append extra MOABB datasets to the diffusion training file (Exp 17 data; runs on HPC).
Each subject x session is Euclidean-aligned with its own trials, as for OpenBMI in diff_train.npz.
  python scripts/extend_diff_train.py yang2025 wang2026 guttmannflury2025 chang2025 forenzo2023
Writes data/processed/diff_train_plus.npz (validation trials unchanged: held-out PhysioNet only).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import PROC_DIR  # noqa: E402

base = np.load(PROC_DIR / "diff_train.npz")
X, y = [base["X"]], [base["y"]]
for name in sys.argv[1:]:
    f = PROC_DIR / f"{name}.npz"
    if not f.exists():
        print(f"{name}: not found, skipped")
        continue
    d = np.load(f, allow_pickle=False)
    grp = d["subject"] * 100 + np.unique(d["session"], return_inverse=True)[1]
    Xa = align_per_subject(d["X"], grp)
    X.append(np.clip(Xa, -60000, 60000).astype(np.float16))
    y.append(d["y"])
    print(f"{name}: {len(np.unique(d['subject']))} subjects, {len(d['y'])} trials, aligned std {Xa.std():.2f}")
X, y = np.concatenate(X), np.concatenate(y)
np.savez_compressed(PROC_DIR / "diff_train_plus.npz", X=X, y=y, Xv=base["Xv"], yv=base["yv"])
print(f"diff_train_plus: {X.shape} (was {base['X'].shape})")
