"""Exp 9 (pre-registered in EXPERIMENT_LOG): where can the generator help, and does more data help the decoder?

Held-out PhysioNet subjects (15), k in {5, 10}, seeds 0-2, same calibration split as Exp 6-8.
Generator: PhysioNet+OpenBMI small every-GPT (no margin), w = 0, 100 samples/class.
  (a) SAME-CLASS CONTEXT: each sample continues a real calibration trial of the SAME class
      (Exp 6-8 used a random calibration trial of either class as context).
  Pre-trained regime (fine-tune, Exp 6 recipe):
      B2            original PhysioNet-pretrained EEGNet
      G(same)+B2    + same-class-context samples
      B2+           EEGNet pre-trained on PhysioNet + OpenBMI (scripts/pretrain_eegnet_plus.py)
      G(same)+B2+   + same-class-context samples
  Scratch regime (no pre-trained model; where augmentation has room):
      B0            EEGNet from scratch on k real (300 ep, lr 1e-3, batch 16 = frozen IV-2a B0 config)
      Classical+B0  real + 100/class classical augmentation (150 ep, batch 64, equal-weight mix)
      G(same)+B0    real + 100/class same-class-context samples (same recipe as Classical+B0)
IV-2a is NOT touched.   python scripts/exp9_downstream.py
Exp 14 (--adapt-steps N): before generating, a copy of the GPT is fine-tuned for N steps on the subject's own
calibration trials only (same-class pairs [c, trial A, c, trial B], A != B), then generates the same way;
adds G(adapt)+B2 and G(adapt)+B0 (same recipes as the G(same) methods).
Exp 17 (--diff2 NAME): a second diffusion model, sampled with the same settings, starting trials and seeds;
adds G(diff2)+B2 and G(diff2)+B0, so the two diffusion models are compared within one run.
Exp 18 (--diff-adapt-steps N): before generating, the --diff model is fine-tuned for N steps on the subject's own
calibration trials (all of them in every step), samples are drawn with the same settings, starting trials and seeds
as G(diff), then the original weights are restored; adds G(dadapt)+B2 and G(dadapt)+B0.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from calibgen import gpt as G  # noqa: E402
from calibgen.alignment import EuclideanAligner  # noqa: E402
from calibgen.augment import classical_augment  # noqa: E402
from calibgen.config import RESULTS_DIR  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.methods import PRETRAIN_DIR, _mix, load_pretrained  # noqa: E402
from calibgen.models import EEGNet  # noqa: E402
from calibgen.tokenizer import VQTokenizer  # noqa: E402
from calibgen.train import accuracy, fit  # noqa: E402
from scripts import exp6_downstream as E6  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

KS, SEEDS, M = [5, 10], [0, 1, 2], 100
CKPT, W = "physionet_all+lee2019-t7_small_f1.0_s0_every", 0.0
PLUS = "physionet+lee2019"
METHODS = ["B2", "G(same)+B2", "B2+", "G(same)+B2+", "B0", "Classical+B0", "G(same)+B0"]
OUT = RESULTS_DIR / "gpt" / "exp9_downstream.json"


def summarize(res, ref):
    """Each method vs its regime's reference (B2 for B2-family, B2 for B2+, B0 for scratch)."""
    out = {}
    for k in KS:
        R = res.get(str(k), {})
        if not all(m in R for m in METHODS):
            continue
        subj = sorted(R["B2"])
        mean = {m: np.array([np.mean(R[m][s]) for s in subj if s in R[m]]) for m in METHODS}
        if any(len(v) != len(subj) for v in mean.values()):
            continue
        for m in METHODS:
            r = dict(mean=float(mean[m].mean()), sd=float(mean[m].std()))
            if m in ref:
                d = mean[m] - mean[ref[m]]
                from scipy.stats import wilcoxon
                r.update(vs=ref[m], diff=float(d.mean()), better=int((d > 0).sum()), worse=int((d < 0).sum()),
                         p=float(wilcoxon(mean[m], mean[ref[m]]).pvalue) if np.any(d != 0) else 1.0)
            out[f"k={k} {m}"] = r
    return out


REF = {"G(same)+B2": "B2", "B2+": "B2", "G(same)+B2+": "B2+", "Classical+B0": "B0", "G(same)+B0": "B0"}

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="t7")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval", default="physionet", help="physionet (15 held-out subj) or dreyer2023 (Exp 11, all)")
    ap.add_argument("--ks", type=int, nargs="+", default=KS)
    ap.add_argument("--no-plus", action="store_true", help="skip B2+ / G(same)+B2+ (Exp 11)")
    ap.add_argument("--adapt-steps", type=int, default=0, help="Exp 14: per-subject GPT fine-tune steps")
    ap.add_argument("--adapt-lr", type=float, default=1e-4)
    ap.add_argument("--adapt-batch", type=int, default=8)
    ap.add_argument("--diff", default=None, help="Exp 15: diffusion checkpoint name (results/checkpoints)")
    ap.add_argument("--diff-strength", type=float, default=0.6, help="SDEdit noise level from a same-class trial")
    ap.add_argument("--diff-guidance", type=float, default=1.0)
    ap.add_argument("--diff2", default=None, help="Exp 17: second diffusion checkpoint, same settings")
    ap.add_argument("--diff-adapt-steps", type=int, default=0, help="Exp 18: per-subject diffusion fine-tune steps")
    ap.add_argument("--diff-adapt-lr", type=float, default=1e-4)
    ap.add_argument("--subjects", type=int, default=0, help="smoke test: only the first N subjects")
    ap.add_argument("--baselines-only", action="store_true",
                    help="Exp 19: only B2 and B0 (no generation), for the calibration-trials-saved curve")
    a = ap.parse_args()
    CKPT, KS = a.ckpt, a.ks
    if a.baselines_only:
        assert not (a.diff or a.adapt_steps), "--baselines-only runs no generator"
    if a.out:
        OUT = RESULTS_DIR / "gpt" / a.out
    if a.no_plus:
        METHODS = [m for m in METHODS if "B2+" not in m]
        REF = {m: r for m, r in REF.items() if m in METHODS}
    if a.baselines_only:
        METHODS, REF = ["B2", "B0"], {}
    if a.adapt_steps:
        METHODS = METHODS + ["G(adapt)+B2", "G(adapt)+B0"]
        REF = {**REF, "G(adapt)+B2": "B2", "G(adapt)+B0": "B0"}
    if a.eval == "physionet":
        p = load("physionet")
        _, va_s = subject_split(np.unique(p["subject"]))
    else:  # external evaluation set: every subject is a test subject; no model was trained on it
        p = load(a.eval)
        va_s = np.unique(p["subject"])
    if a.diff:
        METHODS = METHODS + ["G(diff)+B2", "G(diff)+B0"]
        REF = {**REF, "G(diff)+B2": "B2", "G(diff)+B0": "B0"}
        from calibgen.diffusion import load_diffusion
        DIFF, _ = load_diffusion(RESULTS_DIR / "checkpoints" / f"{a.diff}.pt", next(iter([torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")])))
        if a.diff_adapt_steps:
            METHODS = METHODS + ["G(dadapt)+B2", "G(dadapt)+B0"]
            REF = {**REF, "G(dadapt)+B2": "B2", "G(dadapt)+B0": "B0"}
            diff_sd = {n: v.detach().clone() for n, v in DIFF.model.state_dict().items()}
        if a.diff2:
            METHODS = METHODS + ["G(diff2)+B2", "G(diff2)+B0"]
            REF = {**REF, "G(diff2)+B2": "B2", "G(diff2)+B0": "B0"}
            DIFF2, _ = load_diffusion(RESULTS_DIR / "checkpoints" / f"{a.diff2}.pt", next(iter([torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")])))
    if a.subjects:
        va_s = va_s[:a.subjects]
    cfg = json.loads((PRETRAIN_DIR / f"tokenizer_{a.tok}_report.json").read_text())["config"]
    n_q, Kc = cfg["n_q"], cfg["K"]
    tok = VQTokenizer(**cfg)
    tok.load_state_dict(torch.load(PRETRAIN_DIR / f"tokenizer_{a.tok}.pt", map_location="cpu", weights_only=True))
    tpt = tok.tokens_per_trial
    G.configure(tpt, 2)
    off = Kc * (np.arange(tpt) % n_q)[None]
    gpt = G.load_gpt(RESULTS_DIR / "checkpoints" / f"gpt_{CKPT}.pt", Kc * n_q, "small")
    base_sd = {n: v.detach().clone() for n, v in gpt.state_dict().items()}
    cmask = torch.as_tensor(G.code_mask(), device=next(gpt.parameters()).device)

    def generate_from(model, prefix, cls):
        model.eval()
        return np.concatenate([G.generate(model, prefix[i:i + 50], cls[i:i + 50], tpt, level_size=Kc,
                                          n_q=n_q, guidance=W) for i in range(0, 2 * M, 50)]) - off

    def adapt(codes, yc, seed):
        """Fine-tune a fresh copy of the base GPT on this subject's calibration trials only."""
        gpt.load_state_dict(base_sd)
        pairs = [(i, j) for i in range(len(yc)) for j in range(len(yc)) if i != j and yc[i] == yc[j]]
        r = np.random.default_rng(seed)
        opt = torch.optim.AdamW(gpt.parameters(), lr=a.adapt_lr, weight_decay=0.1, betas=(0.9, 0.95))
        gpt.train()
        for _ in range(a.adapt_steps):
            b = [pairs[q] for q in r.integers(0, len(pairs), a.adapt_batch)]
            s = torch.as_tensor(np.stack([np.concatenate([[Kc * n_q + yc[i]], codes[i], [Kc * n_q + yc[j]], codes[j]])
                                          for i, j in b]), device=cmask.device)
            logits = gpt(s[:, :-1])
            loss = F.cross_entropy(logits[:, cmask].reshape(-1, logits.shape[-1]), s[:, 1:][:, cmask].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gpt.parameters(), 1.0)
            opt.step()
        return float(loss)

    def diff_adapt(Xc, yc, seed):
        """Exp 18: fine-tune the diffusion model on this subject's calibration trials (restored by the caller)."""
        dev = next(DIFF.model.parameters()).device
        x0 = torch.as_tensor(np.clip(Xc, -10, 10), dtype=torch.float32, device=dev)
        c = torch.as_tensor(yc, dtype=torch.long, device=dev)
        opt = torch.optim.AdamW(DIFF.model.parameters(), lr=a.diff_adapt_lr, weight_decay=0.0)
        amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        torch.manual_seed(seed)
        DIFF.model.train()
        losses = []
        for _ in range(a.diff_adapt_steps):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = DIFF.loss(x0, c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(DIFF.model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss))
        DIFF.model.eval()
        k = max(1, len(losses) // 10)
        return float(np.mean(losses[:k])), float(np.mean(losses[-k:]))

    res = json.loads(OUT.read_text())["per_subject"] if OUT.exists() else {}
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
            ctx = np.array([rng.choice(np.where(yc == c)[0]) for c in cls])  # SAME-class context
            codes = tok.tokenize(Xc) + off
            prefix = np.concatenate([(Kc * n_q + yc[ctx])[:, None], codes[ctx]], 1)
            gpt.load_state_dict(base_sd)
            Xg, yg = (Xc[:0], cls[:0]) if a.baselines_only else (tok.detokenize(generate_from(gpt, prefix, cls)), cls)
            if a.adapt_steps:
                last_loss = adapt(codes, yc, int(s))
                Xad = tok.detokenize(generate_from(gpt, prefix, cls))
                gpt.load_state_dict(base_sd)
            if a.diff:
                Xdf = np.concatenate([DIFF.sample(cls[i:i + 50], (len(cls[i:i + 50]),) + Xc.shape[1:],
                                                  guidance=a.diff_guidance, x_init=np.clip(Xc[ctx[i:i + 50]], -10, 10),
                                                  strength=a.diff_strength, seed=int(s) * 1000 + i)
                                      for i in range(0, 2 * M, 50)])
                if a.diff_adapt_steps:
                    dl0, dl1 = diff_adapt(Xc, yc, int(s))
                    Xda = np.concatenate([DIFF.sample(cls[i:i + 50], (len(cls[i:i + 50]),) + Xc.shape[1:],
                                                      guidance=a.diff_guidance,
                                                      x_init=np.clip(Xc[ctx[i:i + 50]], -10, 10),
                                                      strength=a.diff_strength, seed=int(s) * 1000 + i)
                                          for i in range(0, 2 * M, 50)])
                    DIFF.model.load_state_dict(diff_sd)
                if a.diff2:
                    Xdf2 = np.concatenate([DIFF2.sample(cls[i:i + 50], (len(cls[i:i + 50]),) + Xc.shape[1:],
                                                        guidance=a.diff_guidance,
                                                        x_init=np.clip(Xc[ctx[i:i + 50]], -10, 10),
                                                        strength=a.diff_strength, seed=int(s) * 1000 + i)
                                           for i in range(0, 2 * M, 50)])
            Xa, ya = classical_augment(Xc, yc, M, np.random.default_rng(int(s)))
            torch.cuda.empty_cache()

            for seed in SEEDS:
                for data, b, g in (("physionet", "B2", "G(same)+B2"), (PLUS, "B2+", "G(same)+B2+"))[:1 if a.no_plus else 2]:
                    net = load_pretrained(seed, data)
                    fit(net, Xc, yc, epochs=50, lr=1e-4, batch_size=16, seed=seed)
                    R.setdefault(b, {}).setdefault(key, []).append(accuracy(net, Xt, yt))
                    if a.baselines_only:
                        continue
                    net = load_pretrained(seed, data)
                    X, y, wt = _mix(Xc, yc, Xg, yg)
                    fit(net, X, y, weight=wt, epochs=20, lr=1e-4, batch_size=64, seed=seed)
                    R.setdefault(g, {}).setdefault(key, []).append(accuracy(net, Xt, yt))
                    if a.diff and b == "B2":
                        net = load_pretrained(seed, data)
                        X, y, wt = _mix(Xc, yc, Xdf, yg)
                        fit(net, X, y, weight=wt, epochs=20, lr=1e-4, batch_size=64, seed=seed)
                        R.setdefault("G(diff)+B2", {}).setdefault(key, []).append(accuracy(net, Xt, yt))
                    if a.diff_adapt_steps and b == "B2":
                        net = load_pretrained(seed, data)
                        X, y, wt = _mix(Xc, yc, Xda, yg)
                        fit(net, X, y, weight=wt, epochs=20, lr=1e-4, batch_size=64, seed=seed)
                        R.setdefault("G(dadapt)+B2", {}).setdefault(key, []).append(accuracy(net, Xt, yt))
                    if a.diff2 and b == "B2":
                        net = load_pretrained(seed, data)
                        X, y, wt = _mix(Xc, yc, Xdf2, yg)
                        fit(net, X, y, weight=wt, epochs=20, lr=1e-4, batch_size=64, seed=seed)
                        R.setdefault("G(diff2)+B2", {}).setdefault(key, []).append(accuracy(net, Xt, yt))
                    if a.adapt_steps and b == "B2":
                        net = load_pretrained(seed, data)
                        X, y, wt = _mix(Xc, yc, Xad, yg)
                        fit(net, X, y, weight=wt, epochs=20, lr=1e-4, batch_size=64, seed=seed)
                        R.setdefault("G(adapt)+B2", {}).setdefault(key, []).append(accuracy(net, Xt, yt))
                net = EEGNet(dropout=0.5)
                fit(net, Xc, yc, epochs=300, lr=1e-3, batch_size=16, seed=seed)
                R.setdefault("B0", {}).setdefault(key, []).append(accuracy(net, Xt, yt))
                scratch = [] if a.baselines_only else [("Classical+B0", (Xa, ya)), ("G(same)+B0", (Xg, yg))]
                if a.diff:
                    scratch.append(("G(diff)+B0", (Xdf, yg)))
                if a.diff2:
                    scratch.append(("G(diff2)+B0", (Xdf2, yg)))
                if a.diff_adapt_steps:
                    scratch.append(("G(dadapt)+B0", (Xda, yg)))
                if a.adapt_steps:
                    scratch.append(("G(adapt)+B0", (Xad, yg)))
                for name, (Xs_, ys_) in scratch:
                    net = EEGNet(dropout=0.5)
                    X, y, wt = _mix(Xc, yc, Xs_, ys_)
                    fit(net, X, y, weight=wt, epochs=150, lr=1e-3, batch_size=64, seed=seed)
                    R.setdefault(name, {}).setdefault(key, []).append(accuracy(net, Xt, yt))
            for name in R:
                R[name][key] = R[name][key][-len(SEEDS):]
            print(f"k={k} subject {s}: " + "  ".join(f"{n} {np.mean(R[n][key]):.3f}" for n in METHODS)
                  + (f"  adapt-loss {last_loss:.2f}" if a.adapt_steps else "")
                  + (f"  diff-adapt-loss {dl0:.3f}->{dl1:.3f}" if a.diff_adapt_steps else ""), flush=True)
            OUT.write_text(json.dumps({"summary": summarize(res, REF), "per_subject": res}, indent=1))

    summary = summarize(res, REF)
    OUT.write_text(json.dumps({"summary": summary, "per_subject": res}, indent=1))
    for n, r in summary.items():
        print(f"{n:18s} {r['mean']:.3f} +- {r['sd']:.3f}" + (
            f"  vs {r['vs']} {r['diff']:+.3f} ({r['better']}/{r['worse']} better/worse, p={r['p']:.3f})"
            if "vs" in r else ""), flush=True)
