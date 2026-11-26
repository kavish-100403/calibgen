"""Euclidean alignment (He & Wu, 2020).

R = mean_i (X_i X_i^T / T) over a subject's reference trials; every trial of that
subject is then mapped to R^{-1/2} X, so the reference trials' mean covariance
becomes the identity. Reference trials must be training/calibration trials only.
"""
from __future__ import annotations

import numpy as np


def _inv_sqrtm(R: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    w, V = np.linalg.eigh(R)
    w = np.maximum(w, eps * w.max())
    return (V * (1.0 / np.sqrt(w))) @ V.T


class EuclideanAligner:
    def fit(self, X_ref: np.ndarray) -> "EuclideanAligner":
        X_ref = X_ref.astype(np.float64)
        covs = np.einsum("nct,ndt->ncd", X_ref, X_ref) / X_ref.shape[-1]
        self.R_ = covs.mean(0)
        self.W_ = _inv_sqrtm(self.R_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.einsum("cd,ndt->nct", self.W_, X.astype(np.float64)).astype(np.float32)


def align_per_subject(X: np.ndarray, subject: np.ndarray) -> np.ndarray:
    """Align each subject using all of its own trials (pre-training data only)."""
    out = np.empty_like(X, dtype=np.float32)
    for s in np.unique(subject):
        m = subject == s
        out[m] = EuclideanAligner().fit(X[m]).transform(X[m])
    return out
