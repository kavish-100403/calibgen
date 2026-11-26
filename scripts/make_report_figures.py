"""Figures for the final report (report/final/figures/).
  pipeline.png             system design diagram
  intermediate_vs_down.png (a) generator quality vs downstream effect on B2, (b) gain by regime
Numbers are taken from results/EXPERIMENT_LOG.md (Exp 6-9, primary and exploratory Day-2 runs).
    python scripts/make_report_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "report" / "final" / "figures"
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


if __name__ == "__main__":
    pipeline()
    intermediate_vs_downstream()
    print("saved to", OUT)
