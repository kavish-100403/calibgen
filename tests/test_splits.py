"""Leakage tests (Milestone 1 feedback): the target's Day 2 never leaks into
training, tuning, alignment or pre-training.

Runs on synthetic metadata by default; the `real` tests run on the processed
IV-2a file when it exists.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibgen.alignment import EuclideanAligner  # noqa: E402
from calibgen.config import K_VALUES, PROC_DIR  # noqa: E402
from calibgen.splits import make_split, trial_ids  # noqa: E402


def fake_iv2a(n_subj=9, n_per_class=72, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, n_subj + 1):
        for sess in ("day1", "day2"):
            y = rng.permutation(np.repeat([0, 1], n_per_class))
            for o, c in enumerate(y):
                rows.append((s, sess, o, c))
    s, ss, o, y = map(np.array, zip(*rows))
    return dict(subject=s, session=ss, order=o, y=y,
                X=rng.standard_normal((len(y), 4, 32)).astype(np.float32))


def _datasets():
    ds = [("fake", fake_iv2a())]
    if (PROC_DIR / "iv2a.npz").exists():
        from calibgen.data import load
        ds.append(("real", load("iv2a")))
    return ds


@pytest.fixture(params=_datasets(), ids=lambda p: p[0])
def d(request):
    return request.param[1]


@pytest.mark.parametrize("k", K_VALUES)
def test_split_is_leak_free(d, k):
    ids = trial_ids(d, "iv2a")
    for u in np.unique(d["subject"]):
        sp = make_split(d, int(u), k)
        calib, test, tune, full = (set(ids[getattr(sp, n)]) for n in ("calib", "test", "tune", "full"))
        # test set is exactly the target's Day 2
        assert np.all(d["subject"][sp.test] == u) and np.all(d["session"][sp.test] == "day2")
        assert len(sp.test) == np.sum((d["subject"] == u) & (d["session"] == "day2"))
        # nothing used for training/tuning touches the test set
        assert not (calib & test) and not (full & test) and not (tune & test)
        # calibration: target's Day 1 only, k per class, and the EARLIEST k
        assert np.all(d["subject"][sp.calib] == u) and np.all(d["session"][sp.calib] == "day1")
        assert np.all(np.bincount(d["y"][sp.calib]) == k)
        for c in (0, 1):
            day1_c = (d["subject"] == u) & (d["session"] == "day1") & (d["y"] == c)
            cutoff = np.sort(d["order"][day1_c])[k - 1]
            assert d["order"][sp.calib][d["y"][sp.calib] == c].max() == cutoff
        assert calib <= full
        # tuning pool: other subjects, Day 1 only -> target contributes nothing
        assert not np.any(d["subject"][sp.tune] == u)
        assert np.all(d["session"][sp.tune] == "day1")


def test_alignment_uses_only_reference_trials():
    d = fake_iv2a()
    sp = make_split(d, 1, 5)
    a = EuclideanAligner().fit(d["X"][sp.calib])
    X_test = d["X"][sp.test].copy()
    X_test_before = X_test.copy()
    a.transform(X_test)
    assert np.array_equal(X_test, X_test_before)  # transform never mutates test data
    # refitting with test trials appended changes R -> proves fit depends only on what it is given
    b = EuclideanAligner().fit(np.concatenate([d["X"][sp.calib], X_test]))
    assert not np.allclose(a.R_, b.R_)
    # aligned calibration trials have identity mean covariance
    Xa = a.transform(d["X"][sp.calib]).astype(np.float64)
    C = np.einsum("nct,ndt->cd", Xa, Xa) / (Xa.shape[0] * Xa.shape[-1])
    assert np.allclose(C, np.eye(C.shape[0]), atol=1e-4)


def test_pretraining_data_has_no_iv2a():
    path = PROC_DIR / "physionet.npz"
    if not path.exists():
        pytest.skip("physionet not processed yet")
    from calibgen.data import load
    p = load("physionet")
    assert set(p["session"]) == {"s0"}  # PhysioNet only; IV-2a sessions are day1/day2
    assert p["X"].shape[1:] == (22, 512)
