"""Leakage-safe data splits for the leave-one-subject-out protocol.

For a target IV-2a subject u and calibration size k (trials per class):
  calib  : the FIRST k left + first k right trials of u's Day 1 (chronological)
  full   : all of u's Day 1 (B3 ceiling only)
  test   : all of u's Day 2  -> opened only by the final evaluation
  tune   : Day 1 of the OTHER 8 subjects (nested LOSO for hyperparameters)

PhysioNet is a separate dataset used only for pre-training; IV-2a never enters it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import numpy as np

from .config import RESULTS_DIR


@dataclass
class Split:
    target: int
    k: int
    calib: np.ndarray
    full: np.ndarray
    test: np.ndarray
    tune: np.ndarray


def trial_ids(d: dict, dataset: str) -> np.ndarray:
    return np.array([f"{dataset}-S{s:03d}-{ss}-{o:03d}"
                     for s, ss, o in zip(d["subject"], d["session"], d["order"])])


def first_k_per_class(idx: np.ndarray, y: np.ndarray, order: np.ndarray, k: int) -> np.ndarray:
    """Earliest k trials of each class among `idx` (simulates a short recording)."""
    out = []
    for c in np.unique(y[idx]):
        ic = idx[y[idx] == c]
        ic = ic[np.argsort(order[ic], kind="stable")]
        if len(ic) < k:
            raise ValueError(f"only {len(ic)} trials of class {c}, need {k}")
        out.append(ic[:k])
    return np.sort(np.concatenate(out))


def make_split(d: dict, target: int, k: int) -> Split:
    subj, sess = d["subject"], d["session"]
    day1_u = np.where((subj == target) & (sess == "day1"))[0]
    return Split(
        target=target, k=k,
        calib=first_k_per_class(day1_u, d["y"], d["order"], k),
        full=day1_u,
        test=np.where((subj == target) & (sess == "day2"))[0],
        tune=np.where((subj != target) & (sess == "day1"))[0],
    )


def write_manifest(d: dict, k_values, path=None) -> dict:
    """Version-controllable record of exactly which trial IDs go where."""
    ids = trial_ids(d, "iv2a")
    manifest = {}
    for u in np.unique(d["subject"]):
        for k in k_values:
            sp = make_split(d, int(u), k)
            manifest[f"S{int(u)}_k{k}"] = {
                name: ids[getattr(sp, name)].tolist()
                for name in ("calib", "full", "test", "tune")
            }
    path = path or RESULTS_DIR / "split_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1))
    return manifest
