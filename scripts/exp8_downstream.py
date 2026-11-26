"""Exp 8 (EXPLORATORY, pre-registered in EXPERIMENT_LOG): can the extra-data GPT's samples be made useful?

Same downstream test as Exp 6/7 (G+B2 vs B2, 15 held-out PhysioNet subjects, k in {5, 10}, seeds 0-2).
Generator: PhysioNet+OpenBMI small every-GPT WITHOUT the margin fine-tune, w = 0, 100 samples per class.
  A  plain         : samples mixed as in Exp 6 (real and synthetic carry equal total weight)
  B  filtered      : keep, per class, the samples the calibrated B2 assigns to the intended class
                     (p > .5), at most the 50 most confident; at least the 5 most confident
  C  low weight    : all samples, but synthetic total weight = 0.25 x real total weight
IV-2a is NOT touched.   python scripts/exp8_downstream.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calibgen import gpt as G  # noqa: E402
from calibgen.alignment import EuclideanAligner  # noqa: E402
from calibgen.config import RESULTS_DIR  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.methods import PRETRAIN_DIR, _mix, load_pretrained  # noqa: E402
from calibgen.tokenizer import VQTokenizer  # noqa: E402
from calibgen.train import DEVICE, accuracy, fit  # noqa: E402
from scripts.exp6_downstream import summarize  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

KS, SEEDS, M = [5, 10], [0, 1, 2], 100
CKPT, W = "physionet_all+lee2019-t7_small_f1.0_s0_every", 0.0
KEEP_MAX, KEEP_MIN, LOW_W = 50, 5, 0.25
METHODS = ["A plain", "B filtered", "C low weight"]
OUT = RESULTS_DIR / "gpt" / "exp8_downstream.json"


@torch.no_grad()
def proba(model, X, bs=512):
    model.eval().to(DEVICE)
    return np.concatenate([torch.softmax(model(torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=DEVICE)), 1)
                           .cpu().numpy() for i in range(0, len(X), bs)])


def confidence_filter(b2, Xs, ys):
    p = proba(b2, Xs)[np.arange(len(ys)), ys]  # prob of the intended class
    keep = []
    for c in (0, 1):
        ix = np.where(ys == c)[0]
        ix = ix[np.argsort(-p[ix])]
        n = int(np.clip((p[ix] > 0.5).sum(), KEEP_MIN, KEEP_MAX))
        keep.append(ix[:n])
    keep = np.concatenate(keep)
    return Xs[keep], ys[keep], float((p > 0.5).mean())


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
    gpt = G.load_gpt(RESULTS_DIR / "checkpoints" / f"gpt_{CKPT}.pt", Kc * n_q, "small")

    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    res, passed = data.get("per_subject", {}), data.get("pass_rate", {})
    for k in KS:
        R = res.setdefault(str(k), {})
        for s in va_s:
            key = str(int(s))
            if key in R.get(METHODS[-1], {}):
                continue
            m = p["subject"] == s
            Xs, ys, order = p["X"][m], p["y"][m], p["order"][m]
            cal = np.zeros(len(ys), bool)
            for c in (0, 1):
                ix = np.where(ys == c)[0]
                cal[ix[np.argsort(order[ix])[:k]]] = True
            al = EuclideanAligner().fit(Xs[cal])
            Xc, yc, Xt, yt = al.transform(Xs[cal]), ys[cal], al.transform(Xs[~cal]), ys[~cal]

            torch.manual_seed(int(s))
            rng = np.random.default_rng(int(s))
            cls = np.repeat([0, 1], M)
            ctx = rng.integers(len(yc), size=2 * M)
            codes = tok.tokenize(Xc) + off
            prefix = np.concatenate([(Kc * n_q + yc[ctx])[:, None], codes[ctx]], 1)
            gen = np.concatenate([G.generate(gpt, prefix[i:i + 50], cls[i:i + 50], tpt, level_size=Kc,
                                             n_q=n_q, guidance=W) for i in range(0, 2 * M, 50)]) - off
            Xg, yg = tok.detokenize(gen), cls
            torch.cuda.empty_cache()

            for seed in SEEDS:
                b2 = load_pretrained(seed)
                fit(b2, Xc, yc, epochs=50, lr=1e-4, batch_size=16, seed=seed)
                R.setdefault("B2", {}).setdefault(key, []).append(accuracy(b2, Xt, yt))
                Xf, yf, rate = confidence_filter(b2, Xg, yg)
                passed.setdefault(str(k), {}).setdefault(key, []).append(rate)
                mixes = {"A plain": _mix(Xc, yc, Xg, yg), "B filtered": _mix(Xc, yc, Xf, yf)}
                X, y, wt = _mix(Xc, yc, Xg, yg)
                wt = wt.copy()
                wt[len(yc):] *= LOW_W  # synthetic total weight = 0.25 x real total weight
                mixes["C low weight"] = (X, y, wt)
                for name in METHODS:
                    X, y, wt = mixes[name]
                    g = load_pretrained(seed)
                    fit(g, X, y, weight=wt, epochs=20, lr=1e-4, batch_size=64, seed=seed)
                    R.setdefault(name, {}).setdefault(key, []).append(accuracy(g, Xt, yt))
            for name in R:
                R[name][key] = R[name][key][-len(SEEDS):]
            passed[str(k)][key] = passed[str(k)][key][-len(SEEDS):]
            print(f"k={k} subject {s}: " + "  ".join(f"{n} {np.mean(R[n][key]):.3f}" for n in R)
                  + f"  (B2 agrees with {np.mean(passed[str(k)][key]):.2f} of samples)", flush=True)
            OUT.write_text(json.dumps({"summary": summarize(res), "per_subject": res, "pass_rate": passed}, indent=1))

    summary = summarize(res)
    OUT.write_text(json.dumps({"summary": summary, "per_subject": res, "pass_rate": passed}, indent=1))
    for n, r in summary.items():
        print(f"{n:18s} {r['mean']:.3f} +- {r['sd']:.3f}" + (
            f"  vs B2 {r['diff_vs_B2']:+.3f} ({r['better']}/{r['worse']} better/worse, p={r['p_vs_B2']:.3f})"
            if "diff_vs_B2" in r else ""), flush=True)
    for k in KS:
        print(f"k={k}: B2 assigns {np.mean([np.mean(v) for v in passed[str(k)].values()]):.2f} of samples "
              "to their intended class", flush=True)
