"""Decoder-only transformer over EEG tokens (Milestone 2 design).

A sequence = 8 trials of ONE subject, each written as [CLASS] + 64 codes
(CLASS = LEFT or RIGHT token) -> 8 x 65 = 520 tokens. Next-token prediction on the
code tokens only (class tokens are given, not predicted). Seeing several trials of
the same subject is what should let the model infer a subject's "style" in context.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .tokenizer import TOKENS_PER_TRIAL
from .train import DEVICE, set_seed

TRIALS_PER_SEQ = 8
TRIAL_LEN = TOKENS_PER_TRIAL + 1
SEQ_LEN = TRIALS_PER_SEQ * TRIAL_LEN  # 520


def configure(tokens_per_trial=TOKENS_PER_TRIAL, trials_per_seq=8):
    """Set sequence geometry (M3: residual-VQ tokenizers have 512 tokens/trial -> 2 trials/seq).
    Must be called before building a model / sequences; all helpers read these globals."""
    global TRIALS_PER_SEQ, TRIAL_LEN, SEQ_LEN
    TRIALS_PER_SEQ, TRIAL_LEN = trials_per_seq, tokens_per_trial + 1
    SEQ_LEN = TRIALS_PER_SEQ * TRIAL_LEN
    return SEQ_LEN

SIZES = {  # name: (layers, d_model, heads)
    "tiny": (2, 64, 2),
    "small": (4, 128, 4),    # ~0.9M  (M2 "tiny transformer")
    "medium": (6, 192, 6),   # ~2.9M  (M2 "small transformer")
    "large": (8, 256, 8),    # ~6.8M  (HPC)
}


class Block(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.h, self.dropout = h, dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + F.dropout(self.proj(a.transpose(1, 2).reshape(B, T, D)), self.dropout, self.training)
        return x + self.mlp(self.ln2(x))

    def step(self, x, past=None):
        """Inference with a KV cache. x: new tokens (B, T, D); past: (k, v) or None."""
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=past is None and T > 1)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x)), (k, v)


class EEGGPT(nn.Module):
    def __init__(self, K=512, size="small", dropout=0.1, cond="token"):
        """cond="token": class given once, as the trial's first token (M2/M3 design).
        cond="every": additionally a learned class embedding is added at EVERY position of the trial,
        so the class signal cannot fade over the 512 codes."""
        super().__init__()
        L, d, h = SIZES[size]
        self.K, self.cond = K, cond
        self.vocab = K + 2  # codes (all residual levels, offset by level) + LEFT + RIGHT
        self.tok = nn.Embedding(self.vocab, d)
        if cond == "every":
            self.cls_emb = nn.Embedding(2, d)
        self.pos = nn.Embedding(SEQ_LEN, d)
        self.blocks = nn.ModuleList([Block(d, h, dropout) for _ in range(L)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, self.vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def n_params(self):
        return sum(p.numel() for p in self.parameters()) - self.pos.weight.numel()

    def _class_ids(self, idx):
        """Class (0/1) of the trial each position belongs to; idx starts at a trial boundary."""
        T = idx.shape[1]
        c = (idx[:, ::TRIAL_LEN] - self.K).clamp(0, 1)
        return c.repeat_interleave(TRIAL_LEN, 1)[:, :T]

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        if self.cond == "every":
            x = x + self.cls_emb(self._class_ids(idx))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))

    def forward_cached(self, idx, caches=None, start=0, cur_cls=None):
        """Logits for new tokens idx at positions start.. given per-layer caches.
        cur_cls (B,): class of the trial being generated (needed for cond="every" when start > 0)."""
        x = self.tok(idx) + self.pos(torch.arange(start, start + idx.shape[1], device=idx.device))
        if self.cond == "every":
            cid = self._class_ids(idx) if start == 0 else cur_cls[:, None].expand(-1, idx.shape[1])
            x = x + self.cls_emb(cid)
        new = []
        for i, b in enumerate(self.blocks):
            x, kv = b.step(x, None if caches is None else caches[i])
            new.append(kv)
        return self.head(self.ln(x[:, -1:])), new  # only the last position is needed


def load_gpt(path, K, size="small", dropout=0.0):
    """Load a checkpoint; the conditioning type is inferred from its weights."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    m = EEGGPT(K=K, size=size, dropout=dropout, cond="every" if "cls_emb.weight" in sd else "token")
    m.load_state_dict(sd)
    return m.to(DEVICE)


def build_sequences(tokens, y, subject, n_seq, rng, K=512, flip_class=False):
    """Random 8-trial same-subject sequences. Returns (n_seq, 520) int64."""
    by_subj = {s: np.where(subject == s)[0] for s in np.unique(subject)}
    subs = [s for s, ix in by_subj.items() if len(ix) >= TRIALS_PER_SEQ]
    out = np.empty((n_seq, SEQ_LEN), dtype=np.int64)
    for i in range(n_seq):
        ix = rng.choice(by_subj[subs[rng.integers(len(subs))]], TRIALS_PER_SEQ, replace=False)
        cls = K + ((1 - y[ix]) if flip_class else y[ix])
        out[i] = np.concatenate([cls[:, None], tokens[ix]], 1).reshape(-1)
    return out


def code_mask(T=None):
    """True where the TARGET (next token) is a code, i.e. predict codes, not class tokens."""
    T = T or SEQ_LEN
    m = np.ones(T, dtype=bool)
    m[np.arange(0, T, TRIAL_LEN)] = False  # class-token positions as targets
    return m[1:]


def loss_per_position(model, seqs, batch_size=32):
    """Mean NLL (nats) per target position, averaged over sequences -> (SEQ_LEN-1,)."""
    model.eval()
    tot = None
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            s = torch.as_tensor(seqs[i:i + batch_size], device=DEVICE)
            logits = model(s[:, :-1])
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), s[:, 1:].reshape(-1),
                                  reduction="none").view(len(s), -1).sum(0)
            tot = nll if tot is None else tot + nll
    return (tot / len(seqs)).cpu().numpy()


def summarize_eval(pos_nll):
    m = code_mask()
    per_trial = [pos_nll[t * TRIAL_LEN:(t + 1) * TRIAL_LEN - 1][m[t * TRIAL_LEN:(t + 1) * TRIAL_LEN - 1]].mean()
                 for t in range(TRIALS_PER_SEQ)]
    return dict(loss=float(pos_nll[m].mean()), loss_trial1=float(per_trial[0]),
                loss_trial8=float(per_trial[-1]), per_trial=[float(v) for v in per_trial])


def trial_nll(model, seqs, batch_size=16):
    """Summed NLL (nats) of the LAST trial's codes in each sequence -> (n,)."""
    model.eval()
    m = torch.as_tensor(code_mask(), device=DEVICE)
    last = torch.zeros_like(m)
    last[SEQ_LEN - TRIAL_LEN:] = True  # targets = codes of the last trial
    sel = m & last
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            s = torch.as_tensor(seqs[i:i + batch_size], device=DEVICE)
            logits = model(s[:, :-1])
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), s[:, 1:].reshape(-1),
                                  reduction="none").view(len(s), -1)
            out.append(nll[:, sel].sum(1).cpu().numpy())
    return np.concatenate(out)


def likelihood_classify(model, seqs):
    """Generative classifier: is the last trial more likely under its true class token than the
    flipped one? seqs have true labels. Returns (accuracy, mean log-likelihood-ratio)."""
    flipped = seqs.copy()
    c = SEQ_LEN - TRIAL_LEN
    flipped[:, c] = (model.K + model.K + 1) - seqs[:, c]  # K <-> K+1
    a, b = trial_nll(model, seqs), trial_nll(model, flipped)
    return float((a < b).mean()), float((b - a).mean())


def train_gpt(model, train_tok, val_sets, *, epochs, lr=1e-3, batch_size=16, wd=0.1, seed=0,
              seq_per_epoch=None, verbose=True):
    """train_tok: (tokens, y, subject). val_sets: dict name -> fixed (n, 520) sequences."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(DEVICE)
    tokens, y, subject = train_tok
    n_seq = seq_per_epoch or len(tokens) // TRIALS_PER_SEQ  # ~one pass over the tokens
    steps_total = epochs * math.ceil(n_seq / batch_size)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0}],
                            lr=lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps_total, pct_start=0.05)
    mask = torch.as_tensor(code_mask(), device=DEVICE)
    hist, best, best_state = [], float("inf"), None
    for ep in range(epochs):
        model.train()
        seqs = torch.as_tensor(build_sequences(tokens, y, subject, n_seq, rng, model.K), device=DEVICE)
        tl = []
        for i in range(0, n_seq, batch_size):
            s = seqs[i:i + batch_size]
            logits = model(s[:, :-1])
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), s[:, 1:].reshape(-1),
                                  reduction="none").view(len(s), -1)
            loss = nll[:, mask].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl.append(loss.item())
        h = {"epoch": ep, "train_loss": float(np.mean(tl))}
        for name, vs in val_sets.items():
            h[name] = summarize_eval(loss_per_position(model, vs))
        hist.append(h)
        if "val" in h and h["val"]["loss"] < best:
            best = h["val"]["loss"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            extra = " ".join(f"{n} {h[n]['loss']:.3f}" for n in val_sets)
            print(f"  ep {ep:3d} train {h['train_loss']:.3f} {extra}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def generate(model, prefix, cls, n_codes, *, level_size=None, n_q=1, temperature=1.0, top_k=None,
             guidance=0.0):
    """Append [cls] + n_codes sampled codes to each prefix row.
    prefix: (B, P) int64 (may have P=0); cls: (B,) class ids 0/1.
    With residual VQ (n_q>1) position j of a trial may only use level (j % n_q)'s id range.
    guidance w > 0: contrastive class guidance, logits = l_c + w * (l_c - l_flipped), where
    l_flipped is the prediction for the same tokens under the opposite class token
    (classifier-free-guidance style, no retraining needed)."""
    model.eval()
    x = torch.as_tensor(prefix, dtype=torch.long, device=DEVICE)
    P = x.shape[1]
    c = torch.as_tensor(cls, dtype=torch.long, device=DEVICE)[:, None] + model.K
    x = torch.cat([x, c], 1)
    assert P + 1 + n_codes <= SEQ_LEN + 1, "sequence longer than the model's context"
    B = len(x)
    if guidance:  # second half of the batch = same tokens under the flipped class token
        xf = x.clone()
        xf[:, P] = 2 * model.K + 1 - x[:, P]
        inp = torch.cat([x, xf])
    else:
        inp = x
    out, caches = model.forward_cached(inp)  # prefill with KV cache
    cur_cls = inp[:, P] - model.K
    pos = inp.shape[1]
    for j in range(n_codes):
        last = out[:, -1, :model.K]
        if guidance:
            lc, lf = last[:B], last[B:]
            logits = (lc + guidance * (lc - lf)) / temperature
        else:
            logits = last / temperature
        if n_q > 1:
            lv = j % n_q
            mask = torch.full_like(logits, float("-inf"))
            mask[:, lv * level_size:(lv + 1) * level_size] = 0
            logits = logits + mask
        if top_k:
            v, _ = logits.topk(top_k, -1)
            logits[logits < v[:, -1:]] = float("-inf")
        nxt = torch.multinomial(F.softmax(logits, -1), 1)
        x = torch.cat([x, nxt], 1)
        if j < n_codes - 1:
            out, caches = model.forward_cached(torch.cat([nxt, nxt]) if guidance else nxt, caches, pos, cur_cls)
            pos += 1
    return x[:, -n_codes:].cpu().numpy()
