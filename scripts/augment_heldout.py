"""Exp 3: does adding GPT samples to a few real trials help? (held-out PhysioNet subjects)

This is the actual use case (G+B2), on the 15 PhysioNet subjects that the tokenizer, GPT and
pre-trained EEGNet never saw. IV-2a Day 2 is NOT touched. All settings fixed in advance:
  calibration : first k=5 trials per class (chronological), test = the remaining trials
  alignment   : Euclidean alignment fitted on the calibration trials only
  B0          : EEGNet from scratch on the 10 trials, 300 epochs
  B2          : PhysioNet-pretrained EEGNet fine-tuned on the 10 trials (50 epochs, lr 1e-4)
  G+B2 (w)    : same pretrained EEGNet fine-tuned on 10 real + 200 GPT samples (100/class),
                real up-weighted to equal total weight, 20 epochs, lr 1e-4, batch 64
                (identical recipe to the VAE G0+B2 method). Samples: margin-tuned t7 GPT,
                context = one calibration trial of the same subject, guidance w in {0, 1}.
  seeds       : 0, 1, 2 (pretrained EEGNet seed = training seed); samples generated once.
  python scripts/augment_heldout.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from calibgen import gpt as G  # noqa: E402
from calibgen.alignment import EuclideanAligner  # noqa: E402
from calibgen.config import RESULTS_DIR  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.methods import PRETRAIN_DIR, _mix, load_pretrained  # noqa: E402
from calibgen.models import EEGNet  # noqa: E402
from calibgen.tokenizer import VQTokenizer  # noqa: E402
from calibgen.train import accuracy, fit  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

K_CAL, M_PER_CLASS, SEEDS, GUIDANCE = 5, 100, [0, 1, 2], [0.0, 1.0]
CKPT = "physionet_all-t7_small_f1.0_s0_margin0.05"

if __name__ == "__main__":
    p = load("physionet")
    _, va_s = subject_split(np.unique(p["subject"]))
    cfg = json.loads((PRETRAIN_DIR / "tokenizer_t7_report.json").read_text())["config"]
    n_q, Kc = cfg["n_q"], cfg["K"]
    tok = VQTokenizer(**cfg)
    tok.load_state_dict(torch.load(PRETRAIN_DIR / "tokenizer_t7.pt", map_location="cpu", weights_only=True))
    tpt = tok.tokens_per_trial
    G.configure(tpt, 2)
    off = Kc * (np.arange(tpt) % n_q)[None]
    gpt = G.EEGGPT(K=Kc * n_q, size="small", dropout=0.0)
    gpt.load_state_dict(torch.load(RESULTS_DIR / "checkpoints" / f"gpt_{CKPT}.pt", map_location="cpu",
                                   weights_only=True))
    gpt.to(G.DEVICE)

    res = {m: {} for m in ["B0", "B2"] + [f"G+B2 w={w:g}" for w in GUIDANCE]}
    for s in va_s:
        m = p["subject"] == s
        Xs, ys, order = p["X"][m], p["y"][m], p["order"][m]
        cal = np.zeros(len(ys), bool)
        for c in (0, 1):
            ix = np.where(ys == c)[0]
            cal[ix[np.argsort(order[ix])[:K_CAL]]] = True
        al = EuclideanAligner().fit(Xs[cal])
        Xc, yc, Xt, yt = al.transform(Xs[cal]), ys[cal], al.transform(Xs[~cal]), ys[~cal]

        # personalized samples: context = one random calibration trial (its own class token)
        codes = tok.tokenize(Xc) + off
        rng = np.random.default_rng(int(s))
        syn = {}
        for w in GUIDANCE:
            torch.manual_seed(int(s))
            n = 2 * M_PER_CLASS
            cls = np.repeat([0, 1], M_PER_CLASS)
            ctx = rng.integers(len(yc), size=n)
            prefix = np.concatenate([(Kc * n_q + yc[ctx])[:, None], codes[ctx]], 1)
            gen = np.concatenate([G.generate(gpt, prefix[i:i + 100], cls[i:i + 100], tpt, level_size=Kc,
                                             n_q=n_q, guidance=w) for i in range(0, n, 100)]) - off
            syn[w] = (tok.detokenize(gen), cls)

        for seed in SEEDS:
            b0 = EEGNet()
            fit(b0, Xc, yc, epochs=300, batch_size=16, seed=seed)
            res["B0"].setdefault(int(s), []).append(accuracy(b0, Xt, yt))
            b2 = load_pretrained(seed)
            fit(b2, Xc, yc, epochs=50, lr=1e-4, batch_size=16, seed=seed)
            res["B2"].setdefault(int(s), []).append(accuracy(b2, Xt, yt))
            for w in GUIDANCE:
                X, y, wt = _mix(Xc, yc, *syn[w])
                g = load_pretrained(seed)
                fit(g, X, y, weight=wt, epochs=20, lr=1e-4, batch_size=64, seed=seed)
                res[f"G+B2 w={w:g}"].setdefault(int(s), []).append(accuracy(g, Xt, yt))
        print(f"subject {s}: " + "  ".join(f"{k} {np.mean(v[int(s)]):.3f}" for k, v in res.items()), flush=True)

    subj = sorted(res["B2"])
    per = {k: np.array([np.mean(v[s]) for s in subj]) for k, v in res.items()}
    summary = {}
    for k, a in per.items():
        d = dict(mean=float(a.mean()), sd=float(a.std()))
        if k != "B2":
            diff = a - per["B2"]
            d.update(diff_vs_B2=float(diff.mean()), better=int((diff > 0).sum()), worse=int((diff < 0).sum()),
                     p_vs_B2=float(wilcoxon(a, per["B2"]).pvalue) if np.any(diff != 0) else 1.0)
        summary[k] = d
        print(f"{k:10s} {d['mean']:.3f} +- {d['sd']:.3f}" +
              (f"  vs B2 {d['diff_vs_B2']:+.3f} ({d['better']} better / {d['worse']} worse, p={d['p_vs_B2']:.3f})"
               if k != "B2" else ""), flush=True)
    (RESULTS_DIR / "gpt" / "augment_heldout.json").write_text(json.dumps({"summary": summary, "per_subject": res},
                                                                        indent=1))
