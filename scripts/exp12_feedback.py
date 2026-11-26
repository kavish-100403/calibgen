"""Exp 12 = option C (pre-registered in EXPERIMENT_LOG): classifier-feedback fine-tuning of the GPT.

Each round: generate N samples (w=0, same-class context from TRAINING subjects only) -> score each with a
CSP(6)+LDA filter trained on real aligned training-subject trials (a different model family than the
EEGNet test decoder) -> keep the top 30% per class by the filter's probability for the intended class ->
fine-tune the GPT for 1 epoch on [context trial, kept sample] sequences mixed 1:1 with real training
sequences (lr 1e-4). The 15 held-out PhysioNet subjects are never used here. Shortcut stop: within-set
EEGNet accuracy on 1,000 samples > .80 -> stop and keep the previous round.
Saves results/checkpoints/gpt_{init}_fb{r}.pt and results/gpt/exp12_feedback.json.
  python scripts/exp12_feedback.py                       # full run (HPC)
  python scripts/exp12_feedback.py --n 200 --rounds 1 --smoke   # quick check (laptop)
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mne  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from mne.decoding import CSP  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

from calibgen import gpt as G  # noqa: E402
from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import PROC_DIR, RESULTS_DIR, SFREQ  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.methods import PRETRAIN_DIR  # noqa: E402
from calibgen.tokenizer import VQTokenizer  # noqa: E402
from calibgen.train import DEVICE, set_seed  # noqa: E402
from scripts.diagnose_samples import within_eegnet  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

INIT = "physionet_all+lee2019-t7_small_f1.0_s0_every"
DS = "physionet_all+lee2019"


def band(X):
    return mne.filter.filter_data(X.astype(np.float64), SFREQ, 8, 30, verbose=False)


def fit_filter(rng, n_max):
    """CSP+LDA on real, aligned training-subject trials (PhysioNet training subjects + OpenBMI)."""
    p = load("physionet_all")
    tr_s, va_s = subject_split(np.unique(load("physionet")["subject"]))
    keep = np.isin(p["subject"], tr_s)
    X, y = align_per_subject(p["X"][keep], p["subject"][keep]), p["y"][keep]
    lee = load("lee2019")
    grp = lee["subject"] * 10 + np.unique(lee["session"], return_inverse=True)[1]
    X, y = np.concatenate([X, align_per_subject(lee["X"], grp)]), np.concatenate([y, lee["y"]])
    pick = rng.choice(len(y), min(n_max, len(y)), replace=False)
    clf = make_pipeline(CSP(n_components=6, log=True), LinearDiscriminantAnalysis())
    clf.fit(band(X[pick]), y[pick])
    # sanity: accuracy on the held-out PhysioNet subjects (reported only)
    v = np.isin(load("physionet")["subject"], va_s)
    pv = load("physionet")
    acc = float((clf.predict(band(align_per_subject(pv["X"][v], pv["subject"][v]))) == pv["y"][v]).mean())
    return clf, acc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=INIT)
    ap.add_argument("--n", type=int, default=4000, help="samples generated per round")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--keep", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch", type=int, default=50)
    ap.add_argument("--csp-trials", type=int, default=12000)
    ap.add_argument("--smoke", action="store_true", help="skip the slow within-set check")
    ap.add_argument("--fit-filter-only", action="store_true")
    a = ap.parse_args()
    set_seed(0)
    rng = np.random.default_rng(0)
    t0 = time.time()

    cfg = json.loads((PRETRAIN_DIR / "tokenizer_t7_report.json").read_text())["config"]
    n_q, Kc = cfg["n_q"], cfg["K"]
    tok = VQTokenizer(**cfg)
    tok.load_state_dict(torch.load(PRETRAIN_DIR / "tokenizer_t7.pt", map_location="cpu", weights_only=True))
    f = np.load(PROC_DIR / f"{DS}_tokens_t7.npz")
    off = Kc * (np.arange(f["tokens"].shape[1]) % n_q)[None]
    tokens, y, subject = f["tokens"].astype(np.int64) + off, f["y"], f["subject"]
    K, tpt = Kc * n_q, tokens.shape[1]
    G.configure(tpt, 2)
    tr_s, va_s = subject_split(np.unique(load("physionet")["subject"]))
    tr = ~np.isin(subject, va_s)  # all OpenBMI + PhysioNet training subjects
    va = np.isin(subject, va_s)
    tr_ix = {c: np.where(tr & (y == c))[0] for c in (0, 1)}

    fpath = PRETRAIN_DIR / "exp12_csp_filter.pkl"  # fitted once on the laptop (HPC has no raw training EEG)
    if fpath.exists() and not a.smoke:
        clf, csp_acc = pickle.loads(fpath.read_bytes())
    else:
        clf, csp_acc = fit_filter(rng, a.csp_trials)
        if not a.smoke:
            fpath.write_bytes(pickle.dumps((clf, csp_acc)))
    if a.fit_filter_only:
        print(f"filter saved: held-out acc {csp_acc:.3f}")
        sys.exit(0)
    print(f"filter CSP+LDA: held-out PhysioNet acc {csp_acc:.3f} ({time.time() - t0:.0f}s)", flush=True)

    model = G.load_gpt(RESULTS_DIR / "checkpoints" / f"gpt_{a.init}.pt", K, "small", dropout=0.1)
    cls_seqs = G.build_sequences(tokens[va], y[va], subject[va], 1000, np.random.default_rng(21), K)
    mask = torch.as_tensor(G.code_mask(), device=DEVICE)

    def sample(n, seed):
        r = np.random.default_rng(seed)
        cls = np.repeat([0, 1], n // 2)
        ctx = np.array([r.choice(tr_ix[c]) for c in cls])  # same-class context, training subjects
        prefix = np.concatenate([(K + y[ctx])[:, None], tokens[ctx]], 1)
        gen = np.concatenate([G.generate(model, prefix[i:i + a.gen_batch], cls[i:i + a.gen_batch], tpt,
                                         level_size=Kc, n_q=n_q) for i in range(0, n, a.gen_batch)])
        return prefix, cls, gen

    def p_intended(gen, cls):
        Xg = tok.detokenize(gen - off)
        return clf.predict_proba(band(Xg))[np.arange(len(cls)), cls], Xg

    def within(Xg, cls):  # balanced 1,000 samples (cls is sorted 0..0 1..1)
        ix = np.concatenate([np.where(cls == c)[0][:500] for c in (0, 1)])
        return float(within_eegnet(Xg[ix], cls[ix]))

    hist = []
    name = a.init
    for r in range(1, a.rounds + 1):
        prefix, cls, gen = sample(a.n, 100 + r)
        p, Xg = p_intended(gen, cls)
        h = dict(round=r, p_intended_mean=float(p.mean()), frac_correct=float((p > .5).mean()))
        model.eval()
        h["lik_acc_heldout"], h["llr_heldout"] = G.likelihood_classify(model, cls_seqs)
        if not a.smoke:
            h["within_set"] = within(Xg, cls)
        print(f"round {r} BEFORE fine-tune: " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in h.items()) + f" ({time.time() - t0:.0f}s)",
              flush=True)
        if h.get("within_set", 0) > .80:
            print("shortcut stop (within-set > .80): keep previous checkpoint", flush=True)
            hist.append(h)
            break
        keep = np.concatenate([np.where(cls == c)[0][np.argsort(-p[cls == c])[:int(a.keep * (cls == c).sum())]]
                               for c in (0, 1)])
        fake = np.concatenate([prefix[keep], (K + cls[keep])[:, None], gen[keep]], 1)
        real = G.build_sequences(tokens[tr], y[tr], subject[tr], len(fake), rng, K)
        seqs = torch.as_tensor(np.concatenate([fake, real])[rng.permutation(2 * len(fake))], device=DEVICE)
        h.update(kept=int(len(keep)), p_kept_mean=float(p[keep].mean()))
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))
        model.train()
        for i in range(0, len(seqs), a.batch_size):
            s = seqs[i:i + a.batch_size]
            logits = model(s[:, :-1])
            loss = F.cross_entropy(logits[:, mask].reshape(-1, logits.shape[-1]), s[:, 1:][:, mask].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        name = f"{a.init}_fb{r}"
        torch.save(model.state_dict(), RESULTS_DIR / "checkpoints" / f"gpt_{name}.pt")
        hist.append(h)
        print(f"round {r} fine-tuned on {len(keep)} kept + {len(keep)} real -> {name} ({time.time() - t0:.0f}s)",
              flush=True)

    # final state after the last round (generator-side only; the decision is the downstream test)
    prefix, cls, gen = sample(min(a.n, 2000), 999)
    p, Xg = p_intended(gen, cls)
    model.eval()
    fin = dict(round="final", ckpt=name, p_intended_mean=float(p.mean()), frac_correct=float((p > .5).mean()))
    fin["lik_acc_heldout"], fin["llr_heldout"] = G.likelihood_classify(model, cls_seqs)
    if not a.smoke:
        fin["within_set"] = within(Xg, cls)
    hist.append(fin)
    print("final: " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in fin.items()),
          flush=True)
    out = RESULTS_DIR / "gpt" / ("exp12_feedback_smoke.json" if a.smoke else "exp12_feedback.json")
    out.write_text(json.dumps(dict(args=vars(a), filter_heldout_acc=csp_acc, hist=hist), indent=1))
    print("FINAL_CKPT", name, flush=True)
