"""Exp 19b: calibration trials saved (analysis of existing runs, no training).

For each regime (scratch: reference B0; pre-trained: reference B2), the reference accuracy curve over k
(trials per class) comes from runs with the same protocol, subjects and seeds. For a method run with k real
trials, the equivalent k* is where the reference curve reaches the method's mean accuracy (linear
interpolation in log k); trials saved = k* - k per class. 95% interval: bootstrap over subjects (2000).
  python scripts/exp19_trials_saved.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from calibgen.config import RESULTS_DIR  # noqa: E402

G = RESULTS_DIR / "gpt"
REF_FILES = ["exp19_dreyer.json", "exp19_baselines.json"]      # B0/B2 at k = 2, 3, 5 and 10, 15, 20, 30, 40
METHOD_FILES = {"exp19_dreyer.json": None, "exp17_dreyer.json": ["10"]}  # G(diff) at k = 2, 3, 5 and at 10
REGIMES = {"B0": ["Classical+B0", "G(same)+B0", "G(diff)+B0"], "B2": ["G(same)+B2", "G(diff)+B2"]}


def per_subject(R):
    return {s: float(np.mean(v)) for s, v in R.items()}


def load(name):
    f = G / name
    return json.loads(f.read_text())["per_subject"] if f.exists() else {}


def k_star(ks, acc, target):
    """k where the (monotone) reference curve reaches target; +-inf outside the measured range."""
    acc = np.maximum.accumulate(acc)
    if target < acc[0]:
        return -np.inf  # below the reference at its smallest k
    if target > acc[-1]:
        return np.inf  # above the reference at its largest k
    return float(np.exp(np.interp(target, acc, np.log(ks))))


ref = {}
for f in REF_FILES:
    for k, R in load(f).items():
        for b in REGIMES:
            if b in R:
                ref.setdefault(b, {})[int(k)] = per_subject(R[b])
meth = []
for f, only in METHOD_FILES.items():
    for k, R in load(f).items():
        if only and k not in only:
            continue
        for b, ms in REGIMES.items():
            for m in ms:
                if m in R:
                    meth.append((b, m, int(k), per_subject(R[m]), f))

rng = np.random.default_rng(0)
out = []
for b, m, k, acc_m, f in meth:
    ks = np.array(sorted(ref.get(b, {})))
    subj = sorted(set(acc_m).intersection(*[ref[b][kk] for kk in ks]))
    if len(ks) < 2 or not subj:
        continue
    A = np.array([[ref[b][kk][s] for kk in ks] for s in subj])  # subjects x k
    a = np.array([acc_m[s] for s in subj])
    est = k_star(ks, A.mean(0), a.mean())
    boots = []
    for _ in range(2000):
        i = rng.integers(0, len(subj), len(subj))
        boots.append(k_star(ks, A[i].mean(0), a[i].mean()))
    lo, hi = np.quantile(boots, [0.025, 0.975], method="nearest")
    ref_k = A[:, list(ks).index(k)].mean() if k in ks else np.nan
    row = dict(regime=b, method=m, k=k, acc=float(a.mean()), ref_at_k=float(ref_k), k_equiv=est,
               saved=est - k, ci=[float(lo) - k, float(hi) - k], n=len(subj), source=f)
    out.append(row)
    fmt = lambda x: (f">{ks[-1] - k:.0f}" if x > 0 else f"<{ks[0] - k:.0f}") if np.isinf(x) else f"{x:+.1f}"  # noqa: E731
    print(f"{b} {m:13s} k={k:2d}: acc {a.mean():.3f} (ref {ref_k:.3f}) = ref at k*={est:.1f} -> "
          f"saved {fmt(est - k)} trials/class, 95% CI [{fmt(lo - k)}, {fmt(hi - k)}] (n={len(subj)})")
print("reference curves:", {b: {int(kk): round(float(np.mean(list(v.values()))), 3) for kk, v in sorted(c.items())}
                            for b, c in ref.items()})
(G / "exp19_trials_saved.json").write_text(json.dumps(
    {"rows": out, "ref": {b: {str(kk): v for kk, v in c.items()} for b, c in ref.items()}}, indent=1,
    default=lambda x: None if not np.isfinite(x) else x))
