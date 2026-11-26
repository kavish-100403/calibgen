"""Pre-train the EEG GPT on PhysioNet tokens and record the diagnostics that answer
"is 0.31M tokens enough?" and "can it support personalization / class-conditioning?".

Evaluation sets (all fixed, built once):
  val        : 8-trial same-subject sequences from the 15 held-out PhysioNet subjects
  val_flip   : the SAME sequences with every class token flipped
               (loss(val_flip) - loss(val) > 0  <=> the model uses the class label)
  val_mixed  : 8 trials from 8 DIFFERENT held-out subjects
               (loss_trial8(mixed) - loss_trial8(val) > 0 <=> it uses same-subject context)
  train_eval : same-subject sequences from training subjects (train loss without dropout)
  unigram    : cross-entropy of predicting codes by training-set frequency (no learning)

  python scripts/pretrain_gpt.py --tokens t1 --size small --frac 1.0 --epochs 40
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calibgen.config import PROC_DIR, RESULTS_DIR  # noqa: E402
from calibgen import gpt as G  # noqa: E402
from calibgen.gpt import EEGGPT, build_sequences, likelihood_classify, train_gpt  # noqa: E402
from calibgen.methods import PRETRAIN_DIR  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

OUT = RESULTS_DIR / "gpt"


def mixed_sequences(tokens, y, subject, n_seq, rng, K):
    out = np.empty((n_seq, G.SEQ_LEN), dtype=np.int64)
    subs = np.unique(subject)
    for i in range(n_seq):
        ss = rng.choice(subs, G.TRIALS_PER_SEQ, replace=False)
        ix = np.array([rng.choice(np.where(subject == s)[0]) for s in ss])
        out[i] = np.concatenate([(K + y[ix])[:, None], tokens[ix]], 1).reshape(-1)
    return out


def unigram_ce(train_codes, val_codes, K, n_q=1):
    """Code-frequency baseline; with residual VQ, frequencies are per level (position-aware)."""
    p = (np.bincount(train_codes.ravel(), minlength=K) + 1.0).reshape(n_q, -1)
    p = (p / p.sum(1, keepdims=True)).ravel()
    return float(-np.log(p[val_codes.ravel()]).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="t1")
    ap.add_argument("--size", default="small")
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of the 94 training subjects")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="physionet")
    ap.add_argument("--trials-per-seq", type=int, default=None, help="default: 8 (64 tok/trial) or 2")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cond", default="token", choices=["token", "every"],
                    help="every = class embedding added at every position (M3 fix)")
    a = ap.parse_args()

    f = np.load(PROC_DIR / f"{a.dataset}_tokens_{a.tokens}.npz")
    tokens, y, subject = f["tokens"].astype(np.int64), f["y"], f["subject"]
    rep_path = PRETRAIN_DIR / f"tokenizer_{a.tokens}_report.json"
    cfg = json.loads(rep_path.read_text()).get("config", {}) if rep_path.exists() else {}
    n_q, Kc = cfg.get("n_q", 1), cfg.get("K", 512)
    if n_q > 1:  # residual levels share code ids 0..K-1 -> give each level its own id range
        tokens = tokens + Kc * (np.arange(tokens.shape[1]) % n_q)[None]
    K = Kc * n_q
    tpt = tokens.shape[1]
    G.configure(tpt, a.trials_per_seq or (8 if tpt <= 64 else 2))
    print(f"tokens {a.tokens}: {tpt}/trial, n_q={n_q}, vocab {K}+2, {G.TRIALS_PER_SEQ} trials/seq "
          f"({G.SEQ_LEN} positions)", flush=True)
    tr_s, va_s = subject_split(np.unique(subject))
    if a.frac < 1.0:
        tr_s = np.sort(np.random.default_rng(99).choice(tr_s, max(2, int(round(a.frac * len(tr_s)))), replace=False))
    tr, va = np.isin(subject, tr_s), np.isin(subject, va_s)

    erng = np.random.default_rng(12345)
    val = build_sequences(tokens[va], y[va], subject[va], 400, np.random.default_rng(7), K)
    val_sets = {
        "val": val,
        "val_flip": build_sequences(tokens[va], y[va], subject[va], 400, np.random.default_rng(7), K, flip_class=True),
        "val_mixed": mixed_sequences(tokens[va], y[va], subject[va], 400, erng, K),
        "train_eval": build_sequences(tokens[tr], y[tr], subject[tr], 200, np.random.default_rng(8), K),
    }
    model = EEGGPT(K=K, size=a.size, dropout=a.dropout, cond=a.cond)
    n_tok = int(tr.sum()) * tpt
    print(f"GPT {a.size}: {model.n_params()/1e6:.2f}M params; train {len(tr_s)} subj, {tr.sum()} trials, "
          f"{n_tok/1e6:.2f}M tokens ({n_tok/model.n_params():.2f} tokens/param)", flush=True)
    uni = unigram_ce(tokens[tr], tokens[va], K, n_q)
    print(f"  unigram baseline (no learning): {uni:.3f} nats/token; uniform: {np.log(K):.3f}", flush=True)
    hist = train_gpt(model, (tokens[tr], y[tr], subject[tr]), val_sets, epochs=a.epochs, lr=a.lr, seed=a.seed,
                     batch_size=a.batch_size)
    # generative classifier on held-out subjects (model = best-val checkpoint)
    cls_seqs = build_sequences(tokens[va], y[va], subject[va], 1000, np.random.default_rng(21), K)
    lik_acc, lik_llr = likelihood_classify(model, cls_seqs)
    print(f"  likelihood classification of held-out trials: {lik_acc:.3f} (chance 0.5), "
          f"mean LLR {lik_llr:.3f} nats/trial", flush=True)

    best = min(hist, key=lambda h: h["val"]["loss"])
    summary = dict(
        size=a.size, frac=a.frac, n_params=model.n_params(), n_train_subjects=len(tr_s),
        n_train_tokens=n_tok, unigram=uni, best_epoch=best["epoch"], best_val=best["val"]["loss"],
        train_eval_at_best=best["train_eval"]["loss"], final_val=hist[-1]["val"]["loss"],
        final_train_eval=hist[-1]["train_eval"]["loss"],
        class_effect=best["val_flip"]["loss"] - best["val"]["loss"],
        incontext_gain=best["val"]["loss_trial1"] - best["val"]["loss_trial8"],
        subject_context_effect=best["val_mixed"]["loss_trial8"] - best["val"]["loss_trial8"],
        lik_class_acc=lik_acc, lik_llr=lik_llr, tokens_per_trial=tpt, trials_per_seq=G.TRIALS_PER_SEQ,
        n_q=n_q, cond=a.cond,
    )
    print("summary:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}),
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = a.tokens if a.dataset == "physionet" else f"{a.dataset}-{a.tokens}"
    name = f"{prefix}_{a.size}_f{a.frac}_s{a.seed}" + ("_every" if a.cond == "every" else "")
    summary["dataset"] = a.dataset
    (OUT / f"{name}.json").write_text(json.dumps({"summary": summary, "hist": hist}))
    torch.save(model.state_dict(), RESULTS_DIR / "checkpoints" / f"gpt_{name}.pt")
