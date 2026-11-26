"""G0: class-conditional convolutional VAE for EEG trials (22 x 512, EA-aligned).

Pre-trained on PhysioNet (cross-subject prior), then personalized by fine-tuning
on the target's k calibration trials. Loss = time-domain MSE + beta * KL
(+ optional log-STFT-magnitude loss, which keeps oscillatory band power that
plain MSE tends to blur away).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .train import DEVICE, set_seed


class CondVAE(nn.Module):
    def __init__(self, n_ch=22, n_times=512, n_classes=2, latent=64, width=128):
        super().__init__()
        self.n_classes, self.latent = n_classes, latent
        self.t_enc = n_times // 16  # 4 stride-2 convs
        self.width = width
        c = width
        self.enc = nn.Sequential(
            nn.Conv1d(n_ch + n_classes, 64, 7, 2, 3), nn.GELU(),
            nn.Conv1d(64, c, 5, 2, 2), nn.BatchNorm1d(c), nn.GELU(),
            nn.Conv1d(c, c, 5, 2, 2), nn.BatchNorm1d(c), nn.GELU(),
            nn.Conv1d(c, c, 5, 2, 2), nn.BatchNorm1d(c), nn.GELU(),
        )
        self.to_stats = nn.Linear(c * self.t_enc, 2 * latent)
        self.from_z = nn.Linear(latent + n_classes, c * self.t_enc)
        self.dec = nn.Sequential(
            nn.GELU(),
            nn.ConvTranspose1d(c, c, 4, 2, 1), nn.BatchNorm1d(c), nn.GELU(),
            nn.ConvTranspose1d(c, c, 4, 2, 1), nn.BatchNorm1d(c), nn.GELU(),
            nn.ConvTranspose1d(c, 64, 4, 2, 1), nn.BatchNorm1d(64), nn.GELU(),
            nn.ConvTranspose1d(64, 64, 4, 2, 1), nn.GELU(),
            nn.Conv1d(64, n_ch, 7, 1, 3),
        )

    def _onehot(self, y, T=None):
        oh = F.one_hot(y, self.n_classes).float()
        return oh if T is None else oh[:, :, None].expand(-1, -1, T)

    def encode(self, x, y):
        h = self.enc(torch.cat([x, self._onehot(y, x.shape[-1])], 1))
        mu, logvar = self.to_stats(h.flatten(1)).chunk(2, -1)
        return mu, logvar.clamp(-10, 10)

    def decode(self, z, y):
        h = self.from_z(torch.cat([z, self._onehot(y)], -1)).view(-1, self.width, self.t_enc)
        return self.dec(h)

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode(z, y), mu, logvar


def stft_logmag(x, n_fft=64, hop=16):
    B, C, T = x.shape
    S = torch.stft(x.reshape(B * C, T), n_fft, hop, window=torch.hann_window(n_fft, device=x.device),
                   return_complex=True)
    return torch.log(S.abs() + 1e-3)


def vae_loss(model, x, y, beta, spec_weight):
    xh, mu, logvar = model(x, y)
    rec = F.mse_loss(xh, x)
    kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), -1)) / x[0].numel()
    spec = F.l1_loss(stft_logmag(xh), stft_logmag(x)) if spec_weight > 0 else torch.zeros((), device=x.device)
    return rec + beta * kl + spec_weight * spec, dict(rec=rec.item(), kl=kl.item(), spec=spec.item())


def train_vae(model, X, y, *, epochs, lr=1e-3, batch_size=64, beta=1.0, spec_weight=0.0,
              seed=0, X_val=None, y_val=None, verbose=False):
    set_seed(seed)
    model.to(DEVICE)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    yt = torch.as_tensor(y, dtype=torch.long, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    hist = {"train": [], "val": []}
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=g).to(DEVICE)
        agg = []
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:
                continue
            loss, parts = vae_loss(model, Xt[idx], yt[idx], beta, spec_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            agg.append(parts)
        hist["train"].append({k: float(np.mean([a[k] for a in agg])) for k in agg[0]})
        if X_val is not None:
            hist["val"].append(evaluate_vae(model, X_val, y_val, beta, spec_weight))
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            v = f" val rec {hist['val'][-1]['rec']:.3f}" if X_val is not None else ""
            print(f"  ep {ep:3d} rec {hist['train'][-1]['rec']:.3f} kl {hist['train'][-1]['kl']:.4f} "
                  f"spec {hist['train'][-1]['spec']:.3f}{v}", flush=True)
    return hist


@torch.no_grad()
def evaluate_vae(model, X, y, beta=1.0, spec_weight=0.0, batch_size=256):
    model.eval()
    agg = []
    for i in range(0, len(y), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=DEVICE)
        yb = torch.as_tensor(y[i:i + batch_size], dtype=torch.long, device=DEVICE)
        agg.append(vae_loss(model, xb, yb, beta, spec_weight)[1])
    return {k: float(np.mean([a[k] for a in agg])) for k in agg[0]}


@torch.no_grad()
def sample_posterior(model, X_seed, y_seed, n_per_class, seed=0, temperature=1.0):
    """Draw trials around real seed trials: z = mu(x) + temperature * sigma(x) * eps,
    for a random same-class seed trial x. Keeps subject/class structure that prior
    samples lose; memorization risk is checked by the nn_ratio metric."""
    model.eval().to(DEVICE)
    g = torch.Generator(device="cpu").manual_seed(seed)
    mu, logvar = model.encode(torch.as_tensor(X_seed, dtype=torch.float32, device=DEVICE),
                              torch.as_tensor(y_seed, dtype=torch.long, device=DEVICE))
    std = (0.5 * logvar).exp()
    Xs, ys = [], []
    for c in range(model.n_classes):
        idx = np.where(np.asarray(y_seed) == c)[0]
        pick = torch.as_tensor(idx[torch.randint(len(idx), (n_per_class,), generator=g).numpy()], device=DEVICE)
        eps = torch.randn(n_per_class, model.latent, generator=g).to(DEVICE)
        z = mu[pick] + temperature * std[pick] * eps
        yc = torch.full((n_per_class,), c, dtype=torch.long, device=DEVICE)
        Xs.append(model.decode(z, yc).cpu().numpy())
        ys.append(np.full(n_per_class, c))
    return np.concatenate(Xs).astype(np.float32), np.concatenate(ys)


@torch.no_grad()
def sample(model, n_per_class, seed=0, temperature=1.0):
    """Draw n_per_class trials per class from the prior z ~ N(0, temperature^2 I)."""
    model.eval().to(DEVICE)
    g = torch.Generator(device="cpu").manual_seed(seed)
    Xs, ys = [], []
    for c in range(model.n_classes):
        z = torch.randn(n_per_class, model.latent, generator=g).to(DEVICE) * temperature
        yc = torch.full((n_per_class,), c, dtype=torch.long, device=DEVICE)
        Xs.append(model.decode(z, yc).cpu().numpy())
        ys.append(np.full(n_per_class, c))
    return np.concatenate(Xs).astype(np.float32), np.concatenate(ys)
