"""Sanity check: does the preprocessed data show motor-imagery ERD?

Expected physiology: imagining the LEFT hand lowers mu/beta (8-30 Hz) power over
the RIGHT motor cortex (C4), and vice versa for C3. We compute per-trial log
band power at C3/C4 and a lateralization index

    LI = log P(C4) - log P(C3)

which should be LOWER for left-hand trials than right-hand trials.
Saves results/figures/erd_<dataset>.png and prints per-subject effect sizes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import welch  # noqa: E402

from calibgen.config import CHANNELS, RESULTS_DIR, SFREQ  # noqa: E402
from calibgen.data import load  # noqa: E402

C3, C4 = CHANNELS.index("C3"), CHANNELS.index("C4")


def lateralization(X):
    f, P = welch(X[:, [C3, C4]], fs=SFREQ, nperseg=256, axis=-1)
    band = (f >= 8) & (f <= 30)
    logp = np.log(P[..., band].mean(-1))  # (n, 2)
    return f, P, logp[:, 1] - logp[:, 0]


def run(name, mask_fn=None):
    d = load(name)
    m = mask_fn(d) if mask_fn else np.ones(len(d["y"]), bool)
    X, y, subj = d["X"][m], d["y"][m], d["subject"][m]
    f, P, li = lateralization(X)

    print(f"== {name}: LI = log P(C4) - log P(C3); expect left < right")
    effects = []
    for s in np.unique(subj):
        ms = subj == s
        a, b = li[ms & (y == 0)], li[ms & (y == 1)]
        dz = (b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-12)
        effects.append(dz)
        if len(np.unique(subj)) <= 12:
            print(f"   S{s}: left {a.mean():+.3f}  right {b.mean():+.3f}  d={dz:+.2f}")
    effects = np.array(effects)
    print(f"   subjects with expected sign: {np.sum(effects > 0)}/{len(effects)}, "
          f"median d = {np.median(effects):+.2f}")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    band = (f >= 4) & (f <= 40)
    for j, (ch, title) in enumerate([(0, "C3 (left motor)"), (1, "C4 (right motor)")]):
        for c, lab, col in [(0, "left-hand MI", "tab:blue"), (1, "right-hand MI", "tab:orange")]:
            ax[j].semilogy(f[band], P[y == c, ch][:, band].mean(0), label=lab, color=col)
        ax[j].axvspan(8, 30, color="grey", alpha=0.1)
        ax[j].set(title=title, xlabel="Hz", ylabel="PSD (uV^2/Hz)")
        ax[j].legend()
    ax[2].bar(np.unique(subj), effects, color=["tab:green" if e > 0 else "tab:red" for e in effects])
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set(title="Per-subject LI effect size (>0 = expected)", xlabel="subject", ylabel="Cohen's d")
    fig.suptitle(f"{name}: mu/beta lateralization")
    fig.tight_layout()
    out = RESULTS_DIR / "figures" / f"erd_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print("   saved", out)


if __name__ == "__main__":
    run("iv2a", lambda d: d["session"] == "day1")  # Day 2 is test-only: never inspected
    if (Path(RESULTS_DIR).parent / "data/processed/physionet.npz").exists():
        run("physionet")
