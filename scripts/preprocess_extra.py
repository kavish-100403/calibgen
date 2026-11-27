"""Download + preprocess the extra pre-training datasets (left/right hand imagery):
  Cho2017    (52 subjects, 64 ch, 512 Hz, 3-s imagery; MOABB trial window [-2, 5] s)
  Lee2019_MI (OpenBMI, 54 subjects x 2 sessions, 62 ch, 1000 Hz, 4-s imagery)
Same pipeline as PhysioNet/IV-2a: 22 IV-2a channels, 4-40 Hz, 0-4 s after cue, 128 Hz, microvolts.
  - Lee2019 has no FCz -> spherical-spline interpolation from its neighbours (standard_1005 montage).
  - Cho2017 imagery lasts 3 s, so the last second of the 0-4 s window is early post-imagery rest
    (documented limitation; these data are used for GENERATOR PRE-TRAINING only, never for evaluation).
Decision (2026-11-24, after a 1-subject check): Cho2017 is NOT used - std 136-190 uV vs 10-25 uV for
the other datasets and strong edge artefacts from MOABB's zero-buffer stacking. Lee2019 uses both the
offline (train) and online (test) imagery runs: 4 x 100 trials per subject.
Subject ids are offset (Cho 1000+, Lee 2000+) so they never collide with PhysioNet ids.
  python scripts/preprocess_extra.py --dataset cho2017
  python scripts/preprocess_extra.py --dataset lee2019
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mne  # noqa: E402
import numpy as np  # noqa: E402
import moabb.datasets as MD  # noqa: E402
from moabb.datasets import Cho2017, Dreyer2023, Lee2019_MI  # noqa: E402
from moabb.paradigms import LeftRightImagery  # noqa: E402
from moabb.utils import set_download_dir  # noqa: E402

from calibgen.config import CHANNELS, CLASSES, H_FREQ, L_FREQ, N_TIMES, PROC_DIR, RAW_DIR, SFREQ, TMAX, TMIN  # noqa: E402

DS = {"cho2017": (Cho2017, 1000), "lee2019": (lambda: Lee2019_MI(train_run=True, test_run=True), 2000),
      "dreyer2023": (Dreyer2023, 3000),  # Dreyer2023: EVALUATION only (Exp 11), never used for training
      # extra generator pre-training data (2026-11-26; healthy users, imagined left/right hand, no licence prompt)
      # looked up lazily: older MOABB versions lack some of these classes
      "yang2025": ("Yang2025", 4000), "wang2026": ("Wang2026", 5000),
      "guttmannflury2025": ("GuttmannFlury2025_MI", 6000), "chang2025": ("Chang2025", 7000),
      "forenzo2023": ("Forenzo2023", 8000)}
MAX_INTERP = 6  # more missing channels than this -> subject rejected (interpolation would invent too much)


class Rejected(Exception):
    """The subject's data fail a fixed check (channels, amplitude); not retried on later runs."""


def subject_arrays(ds, s, offset):
    par = LeftRightImagery(fmin=L_FREQ, fmax=H_FREQ, tmin=TMIN, tmax=TMAX, resample=SFREQ)
    epochs, labels, meta = par.get_data(ds, subjects=[s], return_epochs=True)
    missing = [c for c in CHANNELS if c not in epochs.ch_names]
    if len(missing) > MAX_INTERP:
        raise Rejected(f"{len(missing)} of the 22 channels missing: {missing}")
    if missing:
        info = mne.create_info(missing, epochs.info["sfreq"], "eeg")
        zeros = mne.EpochsArray(np.zeros((len(epochs), len(missing), len(epochs.times))), info,
                                tmin=epochs.tmin, verbose=False)
        epochs.add_channels([zeros], force_update_info=True)
        epochs.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")
        epochs.info["bads"] = missing
        epochs.interpolate_bads(reset_bads=True, verbose=False)
    X = epochs.get_data(picks=CHANNELS, units="uV").astype(np.float32)[:, :, :N_TIMES]
    assert X.shape[1:] == (len(CHANNELS), N_TIMES), X.shape
    if not 0.5 < X.std() < 200:
        raise Rejected(f"implausible amplitude {X.std():.3g} uV")
    y = np.array([CLASSES.index(lab) for lab in labels], dtype=np.int64)
    sess = meta["session"].astype(str).to_numpy()
    order = np.zeros(len(y), dtype=np.int64)
    for ss in np.unique(sess):
        ix = np.where(sess == ss)[0]
        order[ix] = np.arange(len(ix))
    return dict(X=X, y=y, subject=np.full(len(y), offset + s, np.int64), session=sess, order=order,
                n_interp=np.full(len(y), len(missing), np.int64))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DS), required=True)
    a = ap.parse_args()
    mne.set_log_level("ERROR")
    set_download_dir(str(RAW_DIR))
    cls, offset = DS[a.dataset]
    if isinstance(cls, str):
        cls = getattr(MD, cls)  # AttributeError here = MOABB too old for this dataset
    ds = cls()
    part_dir = PROC_DIR / f"_{a.dataset}_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    for s in ds.subject_list:
        f = part_dir / f"s{s:03d}.npz"
        bad = part_dir / f"s{s:03d}.rejected"
        if f.exists() or bad.exists():
            continue
        try:
            arr = subject_arrays(ds, s, offset)
        except Rejected as e:  # data check failed (channels/amplitude): never retry
            print(f"subject {s} REJECTED: {type(e).__name__}: {e}", flush=True)
            bad.write_text(f"{type(e).__name__}: {e}\n")
            continue
        except Exception as e:  # e.g. a broken download: report, retried on the next run
            print(f"subject {s} FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        np.savez_compressed(f, **arr)
        print(f"subject {s}: {len(arr['y'])} trials, left/right {np.bincount(arr['y'])}, "
              f"std {arr['X'].std():.1f} uV, interpolated {arr['n_interp'][0]} ch", flush=True)
    parts = [np.load(p, allow_pickle=True) for p in sorted(part_dir.glob("s*.npz"))]  # own files
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    out["session"] = out["session"].astype(str)
    np.savez_compressed(PROC_DIR / f"{a.dataset}.npz", **out)
    print(f"{a.dataset}: {len(parts)}/{len(ds.subject_list)} subjects, {len(out['y'])} trials -> "
          f"{PROC_DIR / (a.dataset + '.npz')}", flush=True)
