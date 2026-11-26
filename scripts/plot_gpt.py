"""Plot GPT pre-training diagnostics from results/gpt/<tokens>_*.json.

  fig 1: train vs held-out-subject loss per epoch (100% data, each size) + unigram line
  fig 2: best held-out loss vs number of training tokens, one line per model size
Prints a table of the summaries.

  python scripts/plot_gpt.py --tokens t1
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from calibgen.config import RESULTS_DIR  # noqa: E402

SIZE_ORDER = ["tiny", "small", "medium"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="t1")
    a = ap.parse_args()
    runs = [json.loads(p.read_text()) for p in sorted((RESULTS_DIR / "gpt").glob(f"{a.tokens}_*.json"))]
    if not runs:
        raise SystemExit("no runs")
    df = pd.DataFrame([r["summary"] for r in runs]).sort_values(["size", "frac"])
    pd.set_option("display.width", 250)
    cols = ["size", "frac", "n_params", "n_train_tokens", "unigram", "best_epoch", "best_val",
            "train_eval_at_best", "final_val", "final_train_eval", "class_effect", "incontext_gain",
            "subject_context_effect"]
    print(df[cols].round(4).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    full = [r for r in runs if r["summary"]["frac"] == 1.0]
    for r in sorted(full, key=lambda r: SIZE_ORDER.index(r["summary"]["size"])):
        s, h = r["summary"], r["hist"]
        ep = [x["epoch"] for x in h]
        l, = ax[0].plot(ep, [x["train_eval"]["loss"] for x in h], ls="--",
                        label=f"{s['size']} ({s['n_params']/1e6:.2f}M) train subj")
        ax[0].plot(ep, [x["val"]["loss"] for x in h], color=l.get_color(), label=f"{s['size']} held-out subj")
    ax[0].axhline(runs[0]["summary"]["unigram"], color="k", ls=":", label="unigram (no learning)")
    ax[0].set(xlabel="epoch (~1 pass over 0.27M tokens)", ylabel="next-token loss (nats)",
              title="Pre-training: train vs held-out subjects")
    ax[0].legend(fontsize=7)
    for size in SIZE_ORDER:
        d = df[df["size"] == size].sort_values("n_train_tokens")
        if len(d):
            ax[1].plot(d.n_train_tokens / 1e6, d.best_val, marker="o", label=f"{size} ({d.n_params.iloc[0]/1e6:.2f}M)")
    ax[1].axhline(runs[0]["summary"]["unigram"], color="k", ls=":", label="unigram")
    ax[1].set(xlabel="training tokens (M)", ylabel="best held-out-subject loss (nats)",
              title="Data scaling (25 / 50 / 100% of PhysioNet subjects)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    out = RESULTS_DIR / "figures" / f"gpt_pretraining_{a.tokens}.png"
    fig.savefig(out, dpi=130)
    print("saved", out)
