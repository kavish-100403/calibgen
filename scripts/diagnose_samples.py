"""Why do GPT samples fail TSTR? Two pre-specified diagnostics (held-out PhysioNet subjects).

Exp 1 - band-power TSTR: a simple shrinkage-LDA on log band power, trained ONLY on a sample
  set, tested on the real trials of the 15 held-out subjects.
    full : 22 channels x 5 bands (4-8, 8-13, 13-20, 20-30, 30-40 Hz)
    c3c4 : mu (8-13) + beta (13-30) log power at C3 and C4 (the textbook ERD signal, 4 features)
  If LDA transfers while EEGNet does not, samples carry the right physiological signal and
  EEGNet is learning sample-specific shortcuts.
Exp 2 - shortcut check: EEGNet trained and tested WITHIN a sample set (80/20 split).
  Accuracy far above the real within-set level means the samples contain easy non-physiological cues.

  python scripts/diagnose_samples.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.signal import welch  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import CHANNELS, PROC_DIR, RESULTS_DIR, SFREQ  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.fidelity import band_features  # noqa: E402
from calibgen.methods import PRETRAIN_DIR  # noqa: E402
from calibgen.models import EEGNet  # noqa: E402
from calibgen.tokenizer import VQTokenizer  # noqa: E402
from calibgen.train import accuracy, fit  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

SETS = {
    "t7 GPT": "generated_physionet_all-t7_small_f1.0_s0_T1.0.npz",
    "margin w=0": "generated_physionet_all-t7_small_f1.0_s0_margin0.05_T1.0.npz",
    "margin w=1": "generated_physionet_all-t7_small_f1.0_s0_margin0.05_T1.0_w1.0_s1.npz",
    "margin w=3": "generated_physionet_all-t7_small_f1.0_s0_margin0.05_T1.0_w3.0_s1.npz",
}
C3, C4 = CHANNELS.index("C3"), CHANNELS.index("C4")


def c3c4_features(X):
    f, P = welch(X[:, [C3, C4]], fs=SFREQ, nperseg=128, axis=-1)
    mu = P[..., (f >= 8) & (f < 13)].mean(-1)
    beta = P[..., (f >= 13) & (f < 30)].mean(-1)
    return np.log(np.concatenate([mu, beta], 1) + 1e-12)


def lda_tstr(Ftr, ytr, Fte, yte):
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    clf.fit(Ftr, ytr)
    return float((clf.predict(Fte) == yte).mean())


def within_eegnet(X, y, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    m = EEGNet()
    fit(m, X[idx[:cut]], y[idx[:cut]], epochs=150, batch_size=64, seed=seed)
    return accuracy(m, X[idx[cut:]], y[idx[cut:]])


if __name__ == "__main__":
    p = load("physionet")
    X = align_per_subject(p["X"], p["subject"])
    tr_s, va_s = subject_split(np.unique(p["subject"]))
    tr, va = np.isin(p["subject"], tr_s), np.isin(p["subject"], va_s)
    Xv, yv = X[va], p["y"][va]
    rng = np.random.default_rng(0)
    pick = rng.choice(np.where(tr)[0], 1000, replace=False)  # same reference as tstr_generated.py

    cfg = json.loads((PRETRAIN_DIR / "tokenizer_t7_report.json").read_text())["config"]
    tok = VQTokenizer(**cfg)
    tok.load_state_dict(torch.load(PRETRAIN_DIR / "tokenizer_t7.pt", map_location="cpu", weights_only=True))

    sets = {"real (training subjects)": (X[pick], p["y"][pick]),
            "t7 reconstructions": (tok.detokenize(tok.tokenize(X[pick])), p["y"][pick])}
    for k, f in SETS.items():
        d = np.load(PROC_DIR / f)
        sets[k] = (d["X"], d["y"])

    Fv_full, Fv_c = band_features(Xv).reshape(len(Xv), -1), c3c4_features(Xv)
    rows = {}
    for name, (Xs, ys) in sets.items():
        r = dict(lda_full=lda_tstr(band_features(Xs).reshape(len(Xs), -1), ys, Fv_full, yv),
                 lda_c3c4=lda_tstr(c3c4_features(Xs), ys, Fv_c, yv),
                 within_eegnet=within_eegnet(Xs, ys))
        rows[name] = r
        print(f"{name:26s} LDA-full {r['lda_full']:.3f}  LDA-C3/C4 {r['lda_c3c4']:.3f}  "
              f"EEGNet within-set {r['within_eegnet']:.3f}", flush=True)
    (RESULTS_DIR / "gpt" / "diagnose_samples.json").write_text(json.dumps(rows, indent=1))
