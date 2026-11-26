"""Sample-quality and memorization metrics for any generator (VAE now, transformer later).

All metrics compare synthetic trials against REAL reference trials that the
generator never saw (target's Day-1 trials outside the calibration set), plus the
calibration trials themselves for memorization. Day 2 is never used here.

  spectral_distance : mean |log PSD_syn - log PSD_real| over channels, 4-40 Hz
  band_power_ratio  : mu/beta (8-30 Hz) power of syn / real (1.0 = matched)
  lateralization    : Cohen's d of LI = logP(C4)-logP(C3), right vs left (real is the target)
  tstr_acc          : EEGNet trained on synthetic only, tested on real held-out
  detect_acc        : real-vs-synthetic classifier accuracy (5-fold CV; 0.5 = indistinguishable)
  nn_ratio          : median dist(syn -> nearest calib) / median dist(real held-out -> nearest calib)
                      << 1 means samples sit suspiciously close to calibration trials (copying)
  diversity_ratio   : mean pairwise dist among syn / among real (<< 1 = mode collapse)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from .config import CHANNELS, SFREQ
from .models import EEGNet
from .train import fit, accuracy

C3, C4 = CHANNELS.index("C3"), CHANNELS.index("C4")
BANDS = [(4, 8), (8, 13), (13, 20), (20, 30), (30, 40)]


def _psd(X):
    f, P = welch(X, fs=SFREQ, nperseg=128, axis=-1)
    return f, P


def band_features(X):
    f, P = _psd(X)
    return np.log(np.stack([P[..., (f >= a) & (f < b)].mean(-1) for a, b in BANDS], -1) + 1e-12)


def spectral_distance(Xs, Xr):
    f, Ps = _psd(Xs)
    _, Pr = _psd(Xr)
    m = (f >= 4) & (f <= 40)
    return float(np.mean(np.abs(np.log(Ps[..., m].mean(0) + 1e-12) - np.log(Pr[..., m].mean(0) + 1e-12))))


def band_power_ratio(Xs, Xr):
    f, Ps = _psd(Xs)
    _, Pr = _psd(Xr)
    m = (f >= 8) & (f <= 30)
    return float(Ps[..., m].mean() / Pr[..., m].mean())


def lateralization_d(X, y):
    f, P = _psd(X[:, [C3, C4]])
    m = (f >= 8) & (f <= 30)
    lp = np.log(P[..., m].mean(-1) + 1e-12)
    li = lp[:, 1] - lp[:, 0]
    a, b = li[y == 0], li[y == 1]
    return float((b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-12))


def tstr(Xs, ys, Xr, yr, seed=0, epochs=150):
    m = EEGNet()
    fit(m, Xs, ys, epochs=epochs, batch_size=64, seed=seed)
    return accuracy(m, Xr, yr)


def detectability(Xs, Xr, seed=0):
    n = min(len(Xs), len(Xr))
    rng = np.random.default_rng(seed)
    Xs = Xs[rng.choice(len(Xs), n, replace=False)]
    Xr = Xr[rng.choice(len(Xr), n, replace=False)]
    F = np.concatenate([band_features(Xs), band_features(Xr)]).reshape(2 * n, -1)
    lab = np.r_[np.ones(n), np.zeros(n)]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    return float(cross_val_score(clf, F, lab, cv=5).mean())


def _flat(X):
    X = X.reshape(len(X), -1)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)  # amplitude-invariant


def _nn_dist(A, B):
    A, B = _flat(A), _flat(B)
    return np.sqrt(np.maximum(2 - 2 * A @ B.T, 0)).min(1)


def _mean_pairwise(A, max_n=300, seed=0):
    rng = np.random.default_rng(seed)
    A = _flat(A[rng.choice(len(A), min(len(A), max_n), replace=False)])
    D = np.sqrt(np.maximum(2 - 2 * A @ A.T, 0))
    return D[np.triu_indices(len(A), 1)].mean()


def all_metrics(Xs, ys, X_calib, y_calib, X_ref, y_ref, seed=0, do_tstr=True):
    out = dict(
        spectral_distance=spectral_distance(Xs, X_ref),
        band_power_ratio=band_power_ratio(Xs, X_ref),
        lat_d_syn=lateralization_d(Xs, ys),
        lat_d_real=lateralization_d(X_ref, y_ref),
        detect_acc=detectability(Xs, X_ref, seed),
        nn_ratio=float(np.median(_nn_dist(Xs, X_calib)) / np.median(_nn_dist(X_ref, X_calib))),
        diversity_ratio=float(_mean_pairwise(Xs) / _mean_pairwise(X_ref)),
    )
    if do_tstr:
        out["tstr_acc"] = tstr(Xs, ys, X_ref, y_ref, seed)
    return out
