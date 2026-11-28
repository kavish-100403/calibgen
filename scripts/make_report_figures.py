"""Figures for the final report (report/final/figures/).
  pipeline.png             system design diagram
  intermediate_vs_down.png (a) generator quality vs downstream effect on B2, (b) gain by regime
  generators_and_k.png     (a) generators added to B2 on Dreyer2023, (b) gain vs calibration size
  trials_saved.png         Exp 19: (a) decoders alone vs real trials, (b) real trials saved by synthetic trials
Numbers are taken from results/EXPERIMENT_LOG.md (Exp 6-9, primary and exploratory Day-2 runs).
    python scripts/make_report_figures.py                 # all figures
    python scripts/make_report_figures.py trials_saved    # only the Exp 19 figure
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "report" / "final" / "figures"
RES = Path(__file__).resolve().parents[1] / "results" / "gpt"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MINUS = "−"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})


def pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 2.0))
    ws, gap, h = [11, 11, 15, 17, 15, 15], 3.4, 10
    xs = [sum(ws[:i]) + gap * i for i in range(len(ws))]
    ax.set_xlim(-.5, xs[-1] + ws[-1] + .5), ax.set_ylim(0, 30), ax.axis("off")
    top = ["$k$ real\ncalibration\ntrials / class", "Euclidean\nalignment\n(calib. only)",
           "VQ tokenizer t7\n8 groups x 4 levels\n512 tokens / trial",
           "GPT, class at every\nposition; prompt =\nsame-class real trial",
           "detokenize:\n100 synthetic\ntrials / class", "left / right\nprediction on\nunseen trials"]
    em = [False, False, True, True, True, False]

    def box(x, y, w, t, e):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc="#e8f1fb" if e else "#f4f3f0", ec=BLUE if e else INK2, lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6, color=INK, linespacing=1.15)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK2))

    for x, w, t, e in zip(xs, ws, top, em):
        box(x, 17, w, t, e)
    for i in range(4):
        arrow((xs[i] + ws[i] + .4, 22), (xs[i + 1] - .4, 22))
    box(xs[4], 1, ws[4], "mix real +\nsynthetic (equal\ntotal weight)", False)
    box(xs[5], 1, ws[5], "EEGNet, trained\nfrom scratch or\npre-trained (B2)", False)
    cx1, cx4, cx5 = xs[1] + ws[1] / 2, xs[4] + ws[4] / 2, xs[5] + ws[5] / 2
    arrow((cx4, 16.6), (cx4, 11.4))
    arrow((xs[4] + ws[4] + .4, 6), (xs[5] - .4, 6))
    arrow((cx5, 11.4), (cx5, 16.6))
    ax.plot([cx1, cx1, xs[4] - 3], [16.6, 6, 6], color=INK2, lw=.8)
    arrow((xs[4] - 3.2, 6), (xs[4] - .4, 6))
    ax.text(cx1 + 1, 7.2, "real trials", fontsize=6, color=INK2, style="italic")
    ax.text((xs[2] + xs[4] + ws[4]) / 2, 28.8, "generator G1, pre-trained on PhysioNet + OpenBMI",
            ha="center", fontsize=6.2, color=BLUE)
    fig.savefig(OUT / "pipeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def intermediate_vs_downstream():
    # (held-out likelihood classification, G+B2 - B2 at k=10 in points, label, +OpenBMI?)
    pts = [(.505, -2.2, "t7", False), (.542, -2.4, "+margin", False), (.542, -2.7, "+margin, w=1", False),
           (.595, -2.2, "every-pos.", False),
           (.632, -2.4, "small", True), (.597, -2.7, "small+margin", True), (.578, -2.9, "medium", True),
           (.584, -2.7, "large", True), (.632, -2.0, "same-class ctx", True)]
    place = {"t7": (.004, .12, "left"), "+margin": (.004, .12, "left"), "+margin, w=1": (-.005, -.06, "right"),
             "every-pos.": (0, .15, "center"), "small": (-.006, -.05, "right"),
             "small+margin": (.005, -.06, "left"), "medium": (0, -.38, "center"),
             "large": (0, .15, "center"), "same-class ctx": (0, .15, "center")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.35))
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_axisbelow(True)
    a.axhline(0, color=INK2, lw=.8)
    a.axhline(-0.1, color=INK2, lw=.8, ls=":")
    a.text(.503, .25, f"classical augmentation (same recipe): {MINUS}0.1", fontsize=6.3, color=INK2)
    a.text(.503, -.55, "no effect", fontsize=6.3, color=INK2)
    for x, y, t, ob in pts:
        a.scatter(x, y, s=34, marker="s" if ob else "o", color=ORANGE if ob else BLUE,
                  edgecolor="white", lw=1, zorder=3)
        dx, dy, ha = place[t]
        a.text(x + dx, y + dy, t, fontsize=6, color=INK2, ha=ha)
    a.set_xlim(.495, .66)
    a.set_ylim(-3.6, .7)
    a.set_xlabel("generator quality: held-out likelihood classification")
    a.set_ylabel("G+B2 $-$ B2, $k{=}10$ (points)")
    a.scatter([], [], s=34, marker="o", color=BLUE, label="PhysioNet only")
    a.scatter([], [], s=34, marker="s", color=ORANGE, label="+ OpenBMI (Exp 7-9)")
    a.legend(loc="upper right", bbox_to_anchor=(1, .8), fontsize=6.3, frameon=False)
    a.set_title("(a) Better generators, same downstream loss", fontsize=8, color=INK, loc="left")

    regimes = ["pre-trained\ndecoder (B2)", "decoder from\nscratch (B0)"]
    series = (([-2.0, 5.0], ["5/8", "9/5"], BLUE, "held-out PhysioNet (15)"),
              ([-1.2, 2.9], ["5/4", "6/3"], ORANGE, "IV-2a Day 2 (9)"))
    w = .34
    for i, (vals, labs, col, name) in enumerate(series):
        xx = [x + (i - .5) * (w + .03) for x in (0, 1)]
        b.bar(xx, vals, w, color=col, label=name, zorder=3)
        for x, v, l in zip(xx, vals, labs):
            b.text(x, v + (.25 if v > 0 else -.25), f"{v:+.1f}".replace("-", MINUS) + f"\n({l})", ha="center",
                   va="bottom" if v > 0 else "top", fontsize=6.2, color=INK)
    b.axhline(0, color=INK2, lw=.8)
    b.set_xticks([0, 1], regimes)
    b.set_ylim(-4.2, 7.8)
    b.set_ylabel("GPT samples: gain vs reference (points)")
    b.legend(loc="upper left", fontsize=6.3, frameon=False)
    b.set_title("(b) Gain depends on the regime ($k{=}10$)", fontsize=8, color=INK, loc="left")
    fig.savefig(OUT / "intermediate_vs_down.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _effects(fname, k, method, ref):
    """Per-subject mean over seeds -> (mean diff in points, 95% bootstrap CI, better, worse)."""
    import json
    import numpy as np
    d = json.loads((RES / f"{fname}.json").read_text())["per_subject"][str(k)]
    subj = sorted(d[ref])
    x = np.array([np.mean(d[method][s]) - np.mean(d[ref][s]) for s in subj]) * 100
    rng = np.random.default_rng(0)
    boot = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)])
    return x.mean(), np.percentile(boot, [2.5, 97.5]), int((x > 0).sum()), int((x < 0).sum())


def generators_and_k():
    """(a) Effect on the pre-trained decoder B2, by generator (Dreyer2023, 86 subjects, k=10).
    (b) Gain vs calibration size (Dreyer2023, laptop runs Exp 11 and 13, same machine for all k)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=.32))
    bars = [("GPT", "exp15_dreyer", "G(same)+B2"), ("GPT\nadapted", "exp14_dreyer", "G(adapt)+B2"),
            ("Diffusion\nnoise .5", "exp15_dreyer", "G(diff)+B2"), ("Diffusion\nnoise .35", "exp16_dreyer", "G(diff)+B2")]
    for i, (lab, f, m) in enumerate(bars):
        mu, ci, bt, wo = _effects(f, 10, m, "B2")
        c = ORANGE if "Diffusion" in lab else BLUE
        a.bar(i, mu, width=.62, color=c, zorder=2)
        a.errorbar(i, mu, yerr=[[mu - ci[0]], [ci[1] - mu]], color=INK, lw=.8, capsize=2.5, zorder=3)
        y = ci[1] + .06 if mu > 0 else ci[0] - .06
        a.text(i, y, f"{mu:+.2f}".replace("-", MINUS) + f"\n{bt}/{wo}", ha="center",
               va="bottom" if mu > 0 else "top", fontsize=6.2, color=INK)
    a.axhline(0, color=INK2, lw=.8)
    a.set_xticks(range(len(bars)), [l for l, _, _ in bars], fontsize=6.4)
    a.set_ylim(-1.35, 1.0)
    a.set_ylabel("change vs B2 (points)")
    a.grid(axis="y", color=GRID, lw=.6, zorder=0)
    a.set_title("(a) Added to the pre-trained decoder", fontsize=8, color=INK, loc="left")

    ks = [2, 3, 5, 10]
    src = {2: "exp13_downstream_laptop", 3: "exp13_downstream_laptop", 5: "exp11_downstream_laptop",
           10: "exp11_downstream_laptop"}
    lines = [("GPT + B0 vs B0", "G(same)+B0", "B0", BLUE, "-", "o"),
             ("Classical + B0 vs B0", "Classical+B0", "B0", INK2, "--", "s"),
             ("GPT + B2 vs B2", "G(same)+B2", "B2", ORANGE, "-", "D")]
    for j, (lab, m, ref, c, ls, mk) in enumerate(lines):
        res = [_effects(src[k], k, m, ref) for k in ks]
        mu = [r[0] for r in res]
        xs = [k + (j - 1) * .12 for k in ks]  # small offsets so the intervals do not overlap
        b.errorbar(xs, mu, yerr=[[r[0] - r[1][0] for r in res], [r[1][1] - r[0] for r in res]], fmt="none",
                   ecolor=c, elinewidth=.8, capsize=2, alpha=.8)
        b.plot(xs, mu, ls=ls, marker=mk, ms=4, lw=1.6, color=c, label=lab, markeredgecolor="white", markeredgewidth=.6)
    b.axhline(0, color=INK2, lw=.8)
    b.set_xticks(ks)
    b.set_xlabel("calibration trials per class ($k$)")
    b.set_ylabel("gain (points), 95% CI")
    b.grid(axis="y", color=GRID, lw=.6, zorder=0)
    b.legend(loc="upper left", fontsize=6.3, frameon=False)
    b.set_title("(b) Gain vs calibration size (GPT generator)", fontsize=8, color=INK, loc="left")
    fig.savefig(OUT / "generators_and_k.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def trials_saved():
    """Exp 19: (a) decoders alone vs real trials per class, (b) real trials saved by synthetic trials (k=10)."""
    import json
    import numpy as np
    T = json.loads((RES / "exp19_trials_saved.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=.85))
    rng = np.random.default_rng(0)
    for reg, col, lab in (("B2", BLUE, "B2 pre-trained + fine-tuned"), ("B0", ORANGE, "B0 from scratch")):
        ks = sorted(int(k) for k in T["ref"][reg])
        A = np.array([[T["ref"][reg][str(k)][s] for k in ks] for s in sorted(T["ref"][reg]["10"])]) * 100
        boot = np.array([A[rng.integers(0, len(A), len(A))].mean(0) for _ in range(2000)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        a.fill_between(ks, lo, hi, color=col, alpha=.18, lw=0)
        a.plot(ks, A.mean(0), marker="o", ms=3.5, lw=1.6, color=col, label=lab,
               markeredgecolor="white", markeredgewidth=.6)
    a.annotate("", xy=(2, 70.6), xytext=(35, 70.6), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=.8))
    a.text(8.4, 67.3, "pre-training $\\approx$ 33 trials/class", fontsize=6.3, color=INK2, ha="center")
    a.set_xscale("log")
    a.set_xticks([2, 3, 5, 10, 20, 40])
    a.set_xticklabels(["2", "3", "5", "10", "20", "40"])
    a.minorticks_off()
    a.set_xlabel("real calibration trials per class ($k$)")
    a.set_ylabel("accuracy (%)")
    a.grid(axis="y", color=GRID, lw=.6, zorder=0)
    a.legend(frameon=False, fontsize=6.3, loc="upper left", bbox_to_anchor=(0, .5))
    a.set_title("(a) Decoders alone, Dreyer2023 (86 subjects)", fontsize=8, color=INK, loc="left")

    order = [("B0", "Classical+B0", "classical augmentation"), ("B0", "G(same)+B0", "GPT samples"),
             ("B0", "G(diff)+B0", "diffusion samples"), ("B2", "G(diff)+B2", "diffusion samples"),
             ("B2", "G(same)+B2", "GPT samples")]
    rows = {(r["regime"], r["method"]): r for r in T["rows"] if r["k"] == 10}
    for i, (reg, m, lab) in enumerate(order):
        r = rows[(reg, m)]
        y, col = len(order) - 1 - i, ORANGE if reg == "B0" else BLUE
        b.barh(y, r["saved"], height=.6, color=col, zorder=2)
        b.errorbar(r["saved"], y, xerr=[[r["saved"] - r["ci"][0]], [r["ci"][1] - r["saved"]]], color=INK,
                   lw=.8, capsize=2.5, zorder=3)
        v = f"{r['saved']:+.1f}".replace("-", MINUS)
        b.text(r["ci"][1] + .3 if r["saved"] > 0 else r["ci"][0] - .3, y, v, va="center",
               ha="left" if r["saved"] > 0 else "right", fontsize=6.3, color=INK)
    b.set_yticks(range(len(order)))
    b.set_yticklabels([f"{lab} + {reg}" for reg, _, lab in order][::-1], fontsize=6.5)
    b.axvline(0, color=INK2, lw=.8)
    b.set_xlim(-8, 6.5)
    b.set_xticks([-6, -4, -2, 0, 2, 4, 6])
    b.set_xticklabels([f"{t:+d}".replace("-", MINUS) if t else "0" for t in (-6, -4, -2, 0, 2, 4, 6)])
    b.set_xlabel("real trials per class saved at $k{=}10$ (95% CI)")
    b.grid(axis="x", color=GRID, lw=.6, zorder=0)
    b.set_title("(b) What 100 synthetic trials/class are worth", fontsize=8, color=INK, loc="left")
    fig.savefig(OUT / "trials_saved.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["trials_saved"]:
        trials_saved()
        raise SystemExit
    pipeline()
    intermediate_vs_downstream()
    generators_and_k()
    trials_saved()
    print("saved to", OUT)
