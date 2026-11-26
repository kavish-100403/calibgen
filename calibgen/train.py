"""Training / evaluation helpers shared by all decoders."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fit(model, X, y, *, epochs, lr=1e-3, batch_size=16, weight=None, seed=0,
        X_val=None, y_val=None, patience=None, weight_decay=0.0, verbose=False):
    """Train with Adam + cross-entropy.

    weight: optional per-sample weights (e.g. up-weight real vs. synthetic trials).
    If X_val is given, keeps the best-validation-accuracy weights (early stopping);
    otherwise trains for exactly `epochs` (no peeking at any held-out data).
    Returns a history dict.
    """
    set_seed(seed)
    model.to(DEVICE)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    yt = torch.as_tensor(y, dtype=torch.long, device=DEVICE)
    wt = torch.as_tensor(weight if weight is not None else np.ones(len(y)),
                         dtype=torch.float32, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    g = torch.Generator(device="cpu").manual_seed(seed)
    hist = {"train_loss": [], "val_acc": []}
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=g).to(DEVICE)
        tot = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:  # BatchNorm needs >1 sample
                continue
            loss = (loss_fn(model(Xt[idx]), yt[idx]) * wt[idx]).sum() / wt[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if hasattr(model, "apply_max_norm"):
                model.apply_max_norm()
            tot += loss.item() * len(idx)
        hist["train_loss"].append(tot / len(yt))
        if X_val is not None:
            acc = accuracy(model, X_val, y_val)
            hist["val_acc"].append(acc)
            if acc > best:
                best, bad = acc, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if verbose and ep % 5 == 0:
                print(f"  ep {ep:3d} loss {hist['train_loss'][-1]:.3f} val {acc:.3f}")
            if patience and bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def predict(model, X, batch_size=512):
    model.eval().to(DEVICE)
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=DEVICE)
        out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)


def accuracy(model, X, y):
    return float((predict(model, X) == np.asarray(y)).mean())


def kappa(y_true, y_pred):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(y_true, y_pred))
