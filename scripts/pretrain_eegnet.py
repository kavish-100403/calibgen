"""B2 pre-training: EEGNet on PhysioNet only (IV-2a is never touched).

Each PhysioNet subject is Euclidean-aligned with its own trials. Subjects are
split 94 train / 15 validation (fixed RNG); early stopping on validation-subject
accuracy. One checkpoint per seed -> results/checkpoints/eegnet_physionet_seed{s}.pt
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import SEEDS  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.methods import PRETRAIN_DIR  # noqa: E402
from calibgen.models import EEGNet  # noqa: E402
from calibgen.train import fit  # noqa: E402


def subject_split(subjects, n_val=15, seed=1234):
    """Held-out = 15 PhysioNet subjects (ids < 1000). Extra pre-training datasets (OpenBMI ids 2000+)
    always go to training, so the held-out set is identical with or without them."""
    subjects = np.asarray(subjects)
    rng = np.random.default_rng(seed)
    val = rng.choice(subjects[subjects < 1000], n_val, replace=False)
    return np.setdiff1d(subjects, val), np.sort(val)


if __name__ == "__main__":
    p = load("physionet")
    X = align_per_subject(p["X"], p["subject"])
    tr_s, va_s = subject_split(np.unique(p["subject"]))
    tr, va = np.isin(p["subject"], tr_s), np.isin(p["subject"], va_s)
    print(f"train {tr.sum()} trials / {len(tr_s)} subj, val {va.sum()} trials / {len(va_s)} subj")
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    log = {}
    for seed in SEEDS:
        m = EEGNet(dropout=0.25)
        h = fit(m, X[tr], p["y"][tr], epochs=150, lr=1e-3, batch_size=64, seed=seed,
                X_val=X[va], y_val=p["y"][va], patience=20)
        best = int(np.argmax(h["val_acc"]))
        print(f"seed {seed}: best val-subject acc {h['val_acc'][best]:.3f} at epoch {best}, "
              f"stopped at {len(h['val_acc'])}")
        torch.save(m.state_dict(), PRETRAIN_DIR / f"eegnet_physionet_seed{seed}.pt")
        log[seed] = h
    (PRETRAIN_DIR / "pretrain_history.json").write_text(json.dumps(log))
