"""Summarize Day-2 test results (results/test_*.csv).

Per method and k: mean +- s.d. accuracy and kappa across the 9 subjects
(each subject first averaged over seeds), "gap closed" toward the B3 ceiling
  gap = (acc - B0) / (B3 - B0),
and paired Wilcoxon signed-rank tests across subjects vs. each reference method,
Holm-corrected within each k. Writes results/summary.md and results/figures/acc_vs_k.png.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from calibgen.config import RESULTS_DIR  # noqa: E402

ORDER = ["B0", "B1", "B2z", "B2", "G0", "B3"]


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main(refs=("B0", "B1", "B2")):
    files = sorted(RESULTS_DIR.glob("test_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files])
    subj = df.groupby(["method", "k", "subject"])[["acc", "kappa"]].mean().reset_index()
    methods = [m for m in ORDER if m in set(df.method)] + sorted(set(df.method) - set(ORDER))
    b3 = subj[subj.method == "B3"].set_index("subject").acc if "B3" in methods else None

    lines = ["# Day-2 test results (BCI IV-2a, 9 subjects x 5 seeds)", ""]
    if b3 is not None:
        lines.append(f"B3 full calibration (72/class): **{b3.mean():.3f} +- {b3.std():.3f}**")
        lines.append("")
    ks = sorted(k for k in subj.k.unique() if k != 72)
    for k in ks:
        lines += [f"## k = {k} trials per class", "",
                  "| method | acc (mean +- sd) | kappa | gap closed to B3 | "
                  + " | ".join(f"p vs {r} (Holm)" for r in refs) + " |",
                  "|---" * (4 + len(refs)) + "|"]
        sk = subj[subj.k == k]
        b0 = sk[sk.method == "B0"].set_index("subject").acc
        tests = []  # (method, ref, p)
        for m in methods:
            for r in refs:
                if m == r or m == "B3" or r not in set(sk.method) or m not in set(sk.method):
                    continue
                a = sk[sk.method == m].set_index("subject").acc
                b = sk[sk.method == r].set_index("subject").acc
                diff = (a - b).dropna()
                p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                tests.append((m, r, p))
        adj = dict(zip([(m, r) for m, r, _ in tests], holm([p for *_, p in tests]))) if tests else {}
        for m in methods:
            if m == "B3" or m not in set(sk.method):
                continue
            a = sk[sk.method == m].set_index("subject")
            gap = ((a.acc - b0) / (b3 - b0)).median() if b3 is not None else np.nan
            ps = []
            for r in refs:
                if (m, r) in adj:
                    raw = dict(((mm, rr), pp) for mm, rr, pp in tests)[(m, r)]
                    sign = "+" if a.acc.mean() > sk[sk.method == r].acc.mean() else "-"
                    ps.append(f"{sign} {adj[(m, r)]:.3f} (raw {raw:.3f})")
                else:
                    ps.append("")
            lines.append(f"| {m} | {a.acc.mean():.3f} +- {a.acc.std():.3f} | {a.kappa.mean():.3f} | "
                         f"{gap:+.0%} | " + " | ".join(ps) + " |")
        lines.append("")

    lines += ["## Per-subject accuracy (seed mean)", "",
              subj.pivot_table(index=["method", "k"], columns="subject", values="acc")
              .round(3).to_markdown(), ""]
    out = RESULTS_DIR / "summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[: lines.index("## Per-subject accuracy (seed mean)")]))

    fig, ax = plt.subplots(figsize=(6, 4))
    for m in methods:
        if m == "B3":
            continue
        s = subj[subj.method == m].groupby("k").acc
        mu, se = s.mean(), s.std() / np.sqrt(s.count())
        ax.errorbar(mu.index, mu.values, yerr=se.values, marker="o", capsize=3, label=m)
    if b3 is not None:
        ax.axhline(b3.mean(), color="k", ls="--", label="B3 (72/class)")
    ax.axhline(0.5, color="grey", ls=":", label="chance")
    ax.set(xlabel="calibration trials per class (k)", ylabel="Day-2 accuracy",
           xticks=ks, title="IV-2a left vs. right, mean +- s.e. over 9 subjects")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figures" / "acc_vs_k.png", dpi=130)


if __name__ == "__main__":
    main()
