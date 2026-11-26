"""Exp 9c: B2+ = EEGNet pre-trained on PhysioNet (94 train subjects) + all 54 OpenBMI subjects.

Identical recipe to scripts/pretrain_eegnet.py (same 15 held-out PhysioNet subjects for early stopping,
same epochs/lr/patience/seeds 0-2); only the pre-training data changes. EA per subject (per subject+session
for OpenBMI). IV-2a is never touched. -> results/checkpoints/eegnet_physionet+lee2019_seed{s}.pt
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.methods import PRETRAIN_DIR  # noqa: E402
from calibgen.models import EEGNet  # noqa: E402
from calibgen.train import fit  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]  # same seeds as the original B2

if __name__ == "__main__":
    p = load("physionet")
    Xp = align_per_subject(p["X"], p["subject"])
    tr_s, va_s = subject_split(np.unique(p["subject"]))
    tr, va = np.isin(p["subject"], tr_s), np.isin(p["subject"], va_s)
    lee = np.load(Path(__file__).resolve().parents[1] / "data/processed/lee2019.npz", allow_pickle=True)
    key = lee["subject"].astype(np.int64) * 10 + np.unique(lee["session"].astype(str), return_inverse=True)[1]
    Xl = align_per_subject(lee["X"].astype(np.float32), key)
    X = np.concatenate([Xp[tr], Xl])
    y = np.concatenate([p["y"][tr], lee["y"].astype(np.int64)])
    print(f"train {len(y)} trials (PhysioNet {tr.sum()} + OpenBMI {len(Xl)}), val {va.sum()} trials / {len(va_s)} subj",
          flush=True)
    log = {}
    for seed in SEEDS:
        m = EEGNet(dropout=0.25)
        h = fit(m, X, y, epochs=150, lr=1e-3, batch_size=64, seed=seed,
                X_val=Xp[va], y_val=p["y"][va], patience=20)
        best = int(np.argmax(h["val_acc"]))
        print(f"seed {seed}: best val-subject acc {h['val_acc'][best]:.3f} at epoch {best}, "
              f"stopped at {len(h['val_acc'])}", flush=True)
        torch.save(m.state_dict(), PRETRAIN_DIR / f"eegnet_physionet+lee2019_seed{seed}.pt")
        log[seed] = h
    (PRETRAIN_DIR / "pretrain_plus_history.json").write_text(json.dumps(log))
