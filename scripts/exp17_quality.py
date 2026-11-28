"""Exp 17 data quality rule (fixed in results/EXPERIMENT_LOG.md before any new dataset was inspected):
within-subject CSP(6)+LDA, 5-fold CV on each subject's own aligned 8-30 Hz trials; a dataset is used for
diffusion training only if its median within-subject accuracy is >= .60.
  python scripts/exp17_quality.py wang2026 guttmannflury2025 chang2025 forenzo2023
Writes results/gpt/exp17_quality.json and prints the passing datasets on the last line ("PASS name ...").
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from mne.decoding import CSP  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import PROC_DIR, RESULTS_DIR, SFREQ  # noqa: E402

THRESHOLD = 0.60
SOS = butter(4, [8, 30], btype="bandpass", fs=SFREQ, output="sos")


def subject_accuracy(X, y, sess):
    Xa = align_per_subject(X, np.unique(sess, return_inverse=True)[1])  # per session, as in training
    Xf = sosfiltfilt(SOS, Xa, axis=-1)
    clf = make_pipeline(CSP(n_components=6, log=True), LinearDiscriminantAnalysis())
    return float(cross_val_score(clf, Xf, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean())


if __name__ == "__main__":
    out, passing = {}, []
    for name in sys.argv[1:]:
        f = PROC_DIR / f"{name}.npz"
        if not f.exists():
            print(f"{name}: not found, skipped", flush=True)
            continue
        d = np.load(f, allow_pickle=False)
        acc = {}
        for s in np.unique(d["subject"]):
            m = d["subject"] == s
            if np.bincount(d["y"][m], minlength=2).min() < 10:
                continue
            acc[int(s)] = subject_accuracy(d["X"][m], d["y"][m], d["session"][m])
        med = float(np.median(list(acc.values())))
        ok = med >= THRESHOLD
        out[name] = dict(median=med, n_subjects=len(acc), passed=ok, per_subject=acc)
        if ok:
            passing.append(name)
        print(f"{name}: {len(acc)} subjects, median within-subject CSP+LDA {med:.3f} -> "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
    (RESULTS_DIR / "gpt" / "exp17_quality.json").write_text(json.dumps(out, indent=1))
    print("PASS " + " ".join(passing))
