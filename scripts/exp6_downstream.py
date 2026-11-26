"""Exp 6: downstream test of every generator version (pre-registered in EXPERIMENT_LOG).

Does adding synthetic trials to a few real ones improve a pretrained decoder (G+B2 vs B2) on
15 held-out PhysioNet subjects? IV-2a is NOT touched. Same recipe as Exp 3, k in {5, 10}.
  python scripts/exp6_downstream.py            (resumes from results/gpt/exp6_downstream.json)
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
from calibgen.augment import classical_augment  # noqa: E402
from calibgen.config import RESULTS_DIR  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.methods import PRETRAIN_DIR, _mix, load_pretrained, personalized_vae_samples  # noqa: E402
from calibgen.tokenizer import VQTokenizer  # noqa: E402
from calibgen.train import accuracy, fit  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

KS, SEEDS, M = [5, 10], [0, 1, 2], 100
GPTS = {  # name -> (checkpoint, guidance w)
    "t7 GPT w=0": ("physionet_all-t7_small_f1.0_s0", 0.0),
    "margin w=0": ("physionet_all-t7_small_f1.0_s0_margin0.05", 0.0),
    "margin w=1": ("physionet_all-t7_small_f1.0_s0_margin0.05", 1.0),
    "every w=0": ("physionet_all-t7_small_f1.0_s0_every_margin0.05", 0.0),
    "every w=0.5": ("physionet_all-t7_small_f1.0_s0_every_margin0.05", 0.5),
}
VAE_CFG = {"ft_epochs": 100, "M": 200, "mode": "posterior"}  # frozen Day-2 config
OUT = RESULTS_DIR / "gpt" / "exp6_downstream.json"


def summarize(res):
    summary = {}
    for k in KS:
        if "B2" not in res.get(str(k), {}):
            continue
        b2 = res[str(k)]["B2"]
        subj = sorted(b2)
        base = np.array([np.mean(b2[s]) for s in subj])
        for name, d in res[str(k)].items():
            if not all(s in d for s in subj):
                continue
            a = np.array([np.mean(d[s]) for s in subj])
            r = dict(mean=float(a.mean()), sd=float(a.std()))
            if name != "B2":
                diff = a - base
                r.update(diff_vs_B2=float(diff.mean()), better=int((diff > 0).sum()), worse=int((diff < 0).sum()),
                         p_vs_B2=float(wilcoxon(a, base).pvalue) if np.any(diff != 0) else 1.0)
            summary[f"k={k} {name}"] = r
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt", action="append", default=[],
                    help="name|checkpoint|w ; if given, only B2 + these GPTs are run (e.g. HPC models)")
    ap.add_argument("--size", default="small")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    EXTRA = bool(a.gpt)
    if EXTRA:
        GPTS = {g.split("|")[0]: (g.split("|")[1], float(g.split("|")[2])) for g in a.gpt}
        OUT = RESULTS_DIR / "gpt" / (a.out or "exp6_downstream_extra.json")
    p = load("physionet")
    _, va_s = subject_split(np.unique(p["subject"]))
    cfg = json.loads((PRETRAIN_DIR / "tokenizer_t7_report.json").read_text())["config"]
    n_q, Kc = cfg["n_q"], cfg["K"]
    tok = VQTokenizer(**cfg)
    tok.load_state_dict(torch.load(PRETRAIN_DIR / "tokenizer_t7.pt", map_location="cpu", weights_only=True))
    tpt = tok.tokens_per_trial
    G.configure(tpt, 2)
    off = Kc * (np.arange(tpt) % n_q)[None]
    gpts = {ck: G.load_gpt(RESULTS_DIR / "checkpoints" / f"gpt_{ck}.pt", Kc * n_q, a.size if EXTRA else "small")
            for ck, _ in GPTS.values()}

    res = json.loads(OUT.read_text())["per_subject"] if OUT.exists() else {}
    for k in KS:
        R = res.setdefault(str(k), {})
        for s in va_s:
            key = str(int(s))
            if key in R.get(list(GPTS)[-1], {}):
                continue  # subject finished (last method written)
            m = p["subject"] == s
            Xs, ys, order = p["X"][m], p["y"][m], p["order"][m]
            cal = np.zeros(len(ys), bool)
            for c in (0, 1):
                ix = np.where(ys == c)[0]
                cal[ix[np.argsort(order[ix])[:k]]] = True
            al = EuclideanAligner().fit(Xs[cal])
            Xc, yc, Xt, yt = al.transform(Xs[cal]), ys[cal], al.transform(Xs[~cal]), ys[~cal]

            syn = {}
            codes = tok.tokenize(Xc) + off
            for name, (ck, w) in GPTS.items():
                torch.manual_seed(int(s))
                rng = np.random.default_rng(int(s))
                cls = np.repeat([0, 1], M)
                ctx = rng.integers(len(yc), size=2 * M)
                prefix = np.concatenate([(Kc * n_q + yc[ctx])[:, None], codes[ctx]], 1)
                gen = np.concatenate([G.generate(gpts[ck], prefix[i:i + 50], cls[i:i + 50], tpt, level_size=Kc,
                                                 n_q=n_q, guidance=w) for i in range(0, 2 * M, 50)]) - off
                syn[name] = (tok.detokenize(gen), cls)
                torch.cuda.empty_cache()
            if not EXTRA:
                syn["classical aug"] = classical_augment(Xc, yc, M, np.random.default_rng(int(s)))

            for seed in SEEDS:
                b2 = load_pretrained(seed)
                fit(b2, Xc, yc, epochs=50, lr=1e-4, batch_size=16, seed=seed)
                R.setdefault("B2", {}).setdefault(key, []).append(accuracy(b2, Xt, yt))
                srcs = dict(syn)
                if not EXTRA:
                    srcs["VAE G0"] = personalized_vae_samples(VAE_CFG, Xc, yc, seed)
                for name in ([] if EXTRA else ["classical aug", "VAE G0"]) + list(GPTS):
                    X, y, wt = _mix(Xc, yc, *srcs[name])
                    g = load_pretrained(seed)
                    fit(g, X, y, weight=wt, epochs=20, lr=1e-4, batch_size=64, seed=seed)
                    R.setdefault(name, {}).setdefault(key, []).append(accuracy(g, Xt, yt))
            for name in R:  # keep exactly 3 seeds per subject (guards against a crash mid-subject)
                R[name][key] = R[name][key][-len(SEEDS):]
            print(f"k={k} subject {s}: " + "  ".join(f"{n} {np.mean(R[n][key]):.3f}" for n in R), flush=True)
            OUT.write_text(json.dumps({"summary": summarize(res), "per_subject": res}, indent=1))

    summary = summarize(res)
    OUT.write_text(json.dumps({"summary": summary, "per_subject": res}, indent=1))
    for n, r in summary.items():
        print(f"{n:22s} {r['mean']:.3f} +- {r['sd']:.3f}" + (
            f"  vs B2 {r['diff_vs_B2']:+.3f} ({r['better']}/{r['worse']} better/worse, p={r['p_vs_B2']:.3f})"
            if "diff_vs_B2" in r else ""), flush=True)
