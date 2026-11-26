"""Hybrid generative/discriminative fine-tuning of the pre-trained GPT (M3 iteration).

Problem: the GPT ignores the class token (likelihood classification 50.5%): one token barely
changes the likelihood of 512 codes, so maximum likelihood gives no incentive to use it.
Fix: loss = mean next-token NLL + lam * softplus(-LLR), where LLR = NLL(last trial | flipped
class token) - NLL(last trial | true class token). Pushes p(trial | true class) above
p(trial | wrong class) while keeping the generative objective.

Fixed a priori (no selection on held-out subjects): lam=0.05, 6 epochs, lr 3e-4.
Held-out-subject metrics are only reported, never used to pick a checkpoint.
  python scripts/finetune_gpt_margin.py --init physionet_all-t7_small_f1.0_s0
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from calibgen import gpt as G  # noqa: E402
from calibgen.config import PROC_DIR, RESULTS_DIR  # noqa: E402
from calibgen.methods import PRETRAIN_DIR  # noqa: E402
from calibgen.train import DEVICE, set_seed  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--tokens", default="t7")
    ap.add_argument("--dataset", default="physionet_all")
    ap.add_argument("--size", default="small")
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    set_seed(0)
    rng = np.random.default_rng(0)

    cfg = json.loads((PRETRAIN_DIR / f"tokenizer_{a.tokens}_report.json").read_text())["config"]
    n_q, Kc = cfg["n_q"], cfg["K"]
    f = np.load(PROC_DIR / f"{a.dataset}_tokens_{a.tokens}.npz")
    tokens = f["tokens"].astype(np.int64)
    tokens = tokens + Kc * (np.arange(tokens.shape[1]) % n_q)[None]
    y, subject = f["y"], f["subject"]
    K = Kc * n_q
    G.configure(tokens.shape[1], 2)
    tr_s, va_s = subject_split(np.unique(subject))
    tr, va = np.isin(subject, tr_s), np.isin(subject, va_s)

    model = G.load_gpt(RESULTS_DIR / "checkpoints" / f"gpt_{a.init}.pt", K, a.size, dropout=0.1)  # cond inferred
    val = G.build_sequences(tokens[va], y[va], subject[va], 400, np.random.default_rng(7), K)
    cls_seqs = G.build_sequences(tokens[va], y[va], subject[va], 1000, np.random.default_rng(21), K)
    tr_cls = G.build_sequences(tokens[tr], y[tr], subject[tr], 500, np.random.default_rng(22), K)

    mask = torch.as_tensor(G.code_mask(), device=DEVICE)
    last = torch.zeros_like(mask)
    last[G.SEQ_LEN - G.TRIAL_LEN:] = True
    sel = mask & last
    c = G.SEQ_LEN - G.TRIAL_LEN

    def evaluate(ep):
        h = dict(epoch=ep, val_loss=G.summarize_eval(G.loss_per_position(model, val))["loss"])
        h["lik_acc_heldout"], h["llr_heldout"] = G.likelihood_classify(model, cls_seqs)
        h["lik_acc_train"], h["llr_train"] = G.likelihood_classify(model, tr_cls)
        print("  " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in h.items()),
              flush=True)
        return h

    hist = [evaluate(0)]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))
    n_seq = int(tr.sum()) // G.TRIALS_PER_SEQ
    for ep in range(1, a.epochs + 1):
        model.train()
        seqs = torch.as_tensor(G.build_sequences(tokens[tr], y[tr], subject[tr], n_seq, rng, K), device=DEVICE)
        for i in range(0, n_seq, a.batch_size):
            s = seqs[i:i + a.batch_size]
            sf = s.clone()
            sf[:, c] = 2 * K + 1 - s[:, c]
            both = torch.cat([s, sf])
            logits = model(both[:, :-1])
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), both[:, 1:].reshape(-1),
                                  reduction="none").view(len(both), -1)
            n_true, n_flip = nll[:len(s)], nll[len(s):]
            gen_loss = n_true[:, mask].mean()
            llr = n_flip[:, sel].sum(1) - n_true[:, sel].sum(1)
            loss = gen_loss + a.lam * F.softplus(-llr).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        hist.append(evaluate(ep))
    name = f"{a.init}_margin{a.lam}"
    torch.save(model.state_dict(), RESULTS_DIR / "checkpoints" / f"gpt_{name}.pt")
    (RESULTS_DIR / "gpt" / f"{name}.json").write_text(json.dumps({"args": vars(a), "hist": hist}))
    print("saved", name, flush=True)
