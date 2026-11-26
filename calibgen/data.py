"""Preprocessing and loading for BCI IV-2a and PhysioNet MI.

Pipeline (identical for both datasets):
  pick the 22 IV-2a channels -> band-pass 4-40 Hz -> epoch 0-4 s after cue
  -> resample to 128 Hz -> keep left/right hand -> convert to microvolts.

Euclidean alignment is NOT applied here: it must be fitted per subject on
training/calibration trials only, so it lives in `alignment.py` and is applied
inside each experiment after the split is made.

Saved arrays (one .npz per dataset in data/processed/):
  X        float32 (n_trials, 22, 512)   microvolts
  y        int64   (n_trials,)           0 = left hand, 1 = right hand
  subject  int64   (n_trials,)
  session  str     (n_trials,)           IV-2a: "day1" / "day2"; PhysioNet: "s0"
  order    int64   (n_trials,)           chronological index within (subject, session)
"""
from __future__ import annotations

import numpy as np
import mne
from moabb.datasets import BNCI2014_001, PhysionetMI
from moabb.paradigms import LeftRightImagery
from moabb.utils import set_download_dir

from .config import (CHANNELS, CLASSES, H_FREQ, L_FREQ, N_TIMES, PROC_DIR,
                     RAW_DIR, SFREQ, TMAX, TMIN)

IV2A_SESSION_NAMES = {"0train": "day1", "1test": "day2"}


def _paradigm() -> LeftRightImagery:
    return LeftRightImagery(
        fmin=L_FREQ, fmax=H_FREQ, tmin=TMIN, tmax=TMAX,
        channels=CHANNELS, resample=SFREQ,
    )


def _to_arrays(X, labels, meta, session_map=None):
    # MOABB paradigms already return microvolts (raw files are in volts).
    X = np.asarray(X, dtype=np.float32)[:, :, :N_TIMES]
    assert X.shape[1:] == (len(CHANNELS), N_TIMES), X.shape
    assert 0.5 < X.std() < 200, f"implausible EEG amplitude {X.std():.3g} uV (unit bug?)"
    y = np.array([CLASSES.index(l) for l in labels], dtype=np.int64)
    subject = meta["subject"].to_numpy().astype(np.int64)
    sess_raw = meta["session"].astype(str).to_numpy()
    session = np.array([session_map.get(s, s) if session_map else "s0" for s in sess_raw])
    # MOABB returns epochs run by run, in time order -> cumulative index per (subject, session)
    order = np.zeros(len(y), dtype=np.int64)
    for key in set(zip(subject, session)):
        idx = np.where((subject == key[0]) & (session == key[1]))[0]
        order[idx] = np.arange(len(idx))
    return dict(X=X, y=y, subject=subject, session=session, order=order)


def preprocess_iv2a():
    set_download_dir(str(RAW_DIR))
    ds = BNCI2014_001()
    X, labels, meta = _paradigm().get_data(ds, subjects=ds.subject_list)
    out = _to_arrays(X, labels, meta, IV2A_SESSION_NAMES)
    assert set(out["session"]) == {"day1", "day2"}, set(out["session"])
    return out


def preprocess_physionet(executed: bool = False):
    set_download_dir(str(RAW_DIR))
    ds = PhysionetMI(imagined=True, executed=executed)
    parts = []
    for s in ds.subject_list:
        try:
            X, labels, meta = _paradigm().get_data(ds, subjects=[s])
        except Exception as e:  # a few PhysioNet subjects have known issues
            print(f"  PhysioNet subject {s} skipped: {e}")
            continue
        arr = _to_arrays(X, labels, meta)
        if executed:
            # MOABB lists the 3 imagined runs first (run 0-2), then the 3 executed runs (3-5)
            # (verified trial-by-trial against the imagery-only file in scripts/preprocess_executed.py)
            arr["kind"] = np.where(meta["run"].astype(int).to_numpy() < 3, "imagined", "executed")
        parts.append(arr)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def save(name: str, arrays: dict):
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    path = PROC_DIR / f"{name}.npz"
    np.savez_compressed(path, **arrays)
    return path


def load(name: str) -> dict:
    with np.load(PROC_DIR / f"{name}.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


mne.set_log_level("WARNING")
