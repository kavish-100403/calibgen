"""VQ-VAE EEG tokenizer (Milestone 2 design).

A trial (22 ch x 512 samples, EA-aligned) is cut into 0.25-s patches (32 samples)
over 4 channel groups -> 16 x 4 = 64 tokens per trial, each one of K=512 codes.
Left and right motor channels are separate groups, so lateralization lives inside
tokens. Token order is time-major: (t0,g0),(t0,g1),(t0,g2),(t0,g3),(t1,g0),...

Codebook: EMA updates (decay 0.99), commitment 0.25, dead-code restarts.
Loss: patch MSE + log-STFT magnitude loss on the reassembled trial (Day-3 lesson:
pure MSE loses oscillatory power).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .config import CHANNELS
from .train import DEVICE, set_seed
from .vae import stft_logmag

GROUPS = {
    "left_motor": ["FC3", "FC1", "C5", "C3", "C1", "CP3", "CP1"],
    "right_motor": ["FC2", "FC4", "C2", "C4", "C6", "CP2", "CP4"],
    "midline": ["Fz", "FCz", "Cz", "CPz"],
    "parietal": ["P1", "Pz", "P2", "POz"],
}
# Finer split (M3 iteration): each hemisphere's motor strip in 3 rows -> 8 groups.
GROUPS8 = {
    "left_front": ["FC3", "FC1"], "left_central": ["C5", "C3", "C1"], "left_post": ["CP3", "CP1"],
    "right_front": ["FC2", "FC4"], "right_central": ["C2", "C4", "C6"], "right_post": ["CP2", "CP4"],
    "midline": ["Fz", "FCz", "Cz", "CPz"],
    "parietal": ["P1", "Pz", "P2", "POz"],
}
GROUP_SETS = {"g4": GROUPS, "g8": GROUPS8}


def group_index(name="g4"):
    idx = [[CHANNELS.index(c) for c in chs] for chs in GROUP_SETS[name].values()]
    assert sorted(sum(idx, [])) == list(range(len(CHANNELS)))
    return idx


GROUP_IDX = group_index("g4")
PATCH = 32
N_PATCH = 512 // PATCH            # 16
N_GROUP = len(GROUP_IDX)          # 4
TOKENS_PER_TRIAL = N_PATCH * N_GROUP  # 64


class EMAQuantizer(nn.Module):
    def __init__(self, K=512, dim=64, decay=0.99, eps=1e-5):
        super().__init__()
        self.K, self.dim, self.decay, self.eps = K, dim, decay, eps
        self.register_buffer("codebook", torch.randn(K, dim) * 0.1)
        self.register_buffer("ema_count", torch.ones(K))
        self.register_buffer("ema_sum", self.codebook.clone())

    def codes(self, z):  # z: (N, dim)
        d = z.pow(2).sum(1, keepdim=True) - 2 * z @ self.codebook.T + self.codebook.pow(2).sum(1)
        return d.argmin(1)

    def forward(self, z):
        idx = self.codes(z)
        q = self.codebook[idx]
        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx, self.K).type_as(z)
                self.ema_count.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                self.ema_sum.mul_(self.decay).add_(onehot.T @ z, alpha=1 - self.decay)
                n = self.ema_count.sum()
                count = (self.ema_count + self.eps) / (n + self.K * self.eps) * n
                self.codebook.copy_(self.ema_sum / count[:, None])
        commit = F.mse_loss(z, q.detach())
        q = z + (q - z).detach()  # straight-through
        return q, idx, commit

    @torch.no_grad()
    def restart_dead(self, z, min_count=1.0):
        dead = self.ema_count < min_count
        n = int(dead.sum())
        if n:
            pick = z[torch.randint(len(z), (n,), device=z.device)]
            self.codebook[dead] = pick
            self.ema_sum[dead] = pick
            self.ema_count[dead] = 1.0
        return n


class VQTokenizer(nn.Module):
    """groups: "g4" (default, M2 design) or "g8".  n_q: residual-VQ depth (1 = plain VQ).

    With n_q > 1 each latent is quantized by n_q codebooks in sequence, each coding the
    residual the previous ones missed (residual VQ, as in SoundStream/EnCodec). Tokens are
    ordered (time, group, level); tokens per trial = 16 * n_groups * n_q.
    """

    def __init__(self, K=512, dim=64, hidden=256, groups="g4", n_q=1):
        super().__init__()
        self.K, self.groups, self.n_q = K, groups, n_q
        self.group_idx = group_index(groups)
        self.n_group = len(self.group_idx)
        self.tokens_per_trial = N_PATCH * self.n_group * n_q
        self.enc = nn.ModuleList()
        self.dec = nn.ModuleList()
        for idx in self.group_idx:
            n_in = len(idx) * PATCH
            self.enc.append(nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(),
                                          nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, dim)))
            self.dec.append(nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                          nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_in)))
        self.vq = EMAQuantizer(K, dim)
        self.rvq = nn.ModuleList([EMAQuantizer(K, dim) for _ in range(n_q - 1)])

    @property
    def quantizers(self):
        return [self.vq, *self.rvq]

    def config(self):
        return dict(K=self.K, groups=self.groups, n_q=self.n_q)

    def quantize(self, z):
        """z: (N, dim) -> summed quantized latent, codes (N, n_q), total commitment loss."""
        resid, q_sum, codes, commit = z, torch.zeros_like(z), [], 0.0
        for vq in self.quantizers:
            q, idx, c = vq(resid)
            q_sum = q_sum + q
            resid = resid - q.detach()
            codes.append(idx)
            commit = commit + c
        return q_sum, torch.stack(codes, 1), commit

    @torch.no_grad()
    def codes(self, z):
        resid, codes = z, []
        for vq in self.quantizers:
            idx = vq.codes(resid)
            resid = resid - vq.codebook[idx]
            codes.append(idx)
        return torch.stack(codes, 1)  # (N, n_q)

    def _patches(self, x, g):  # x: (B, 22, 512) -> (B, 16, n_ch_g*32)
        xg = x[:, self.group_idx[g]]
        B, C, T = xg.shape
        return xg.view(B, C, N_PATCH, PATCH).permute(0, 2, 1, 3).reshape(B, N_PATCH, C * PATCH)

    def _unpatch(self, p, g, out):
        B = p.shape[0]
        C = len(self.group_idx[g])
        out[:, self.group_idx[g]] = p.view(B, N_PATCH, C, PATCH).permute(0, 2, 1, 3).reshape(B, C, N_PATCH * PATCH)

    def encode_latents(self, x):
        """-> (B, 16, n_groups, dim) continuous latents, time-major/group-minor."""
        return torch.stack([self.enc[g](self._patches(x, g)) for g in range(self.n_group)], 2)

    def forward(self, x):
        z = self.encode_latents(x)
        B = z.shape[0]
        q, idx, commit = self.quantize(z.reshape(-1, z.shape[-1]))
        q = q.view_as(z)
        return self.decode_latents(q), idx.view(B, self.tokens_per_trial), commit, z

    def decode_latents(self, q):
        out = torch.zeros(q.shape[0], len(CHANNELS), N_PATCH * PATCH, device=q.device)
        for g in range(self.n_group):
            self._unpatch(self.dec[g](q[:, :, g]), g, out)
        return out

    @torch.no_grad()
    def tokenize(self, X, batch_size=512):
        self.eval().to(DEVICE)
        out = []
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=DEVICE)
            z = self.encode_latents(xb)
            out.append(self.codes(z.reshape(-1, z.shape[-1])).view(len(xb), -1).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def detokenize(self, tokens, batch_size=512):
        self.eval().to(DEVICE)
        out = []
        for i in range(0, len(tokens), batch_size):
            t = torch.as_tensor(tokens[i:i + batch_size], dtype=torch.long, device=DEVICE)
            t = t.view(len(t), N_PATCH, self.n_group, self.n_q)
            q = sum(vq.codebook[t[..., l]] for l, vq in enumerate(self.quantizers))
            out.append(self.decode_latents(q).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def band_logpower(x, fs=128):
    """Per-channel log power in the mu (8-13 Hz) and beta (13-30 Hz) bands: (B, C, 2)."""
    P = torch.fft.rfft(x, dim=-1).abs() ** 2
    f = torch.fft.rfftfreq(x.shape[-1], 1 / fs).to(x.device)
    bands = [(f >= 8) & (f < 13), (f >= 13) & (f <= 30)]
    return torch.stack([torch.log(P[..., b].mean(-1) + 1e-6) for b in bands], -1)


def train_tokenizer(model, X, *, epochs=60, lr=1e-3, batch_size=128, spec_weight=1.0,
                    commit_weight=0.25, seed=0, X_val=None, verbose=True, band_weight=0.0):
    set_seed(seed)
    model.to(DEVICE)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g).to(DEVICE)
        agg, zs = [], []
        for i in range(0, len(perm), batch_size):
            x = Xt[perm[i:i + batch_size]]
            xh, idx, commit, z = model(x)
            rec = F.mse_loss(xh, x)
            spec = F.l1_loss(stft_logmag(xh), stft_logmag(x))
            loss = rec + spec_weight * spec + commit_weight * commit
            if band_weight:  # Exp 10: keep per-channel mu/beta power (the ERD carrier)
                loss = loss + band_weight * F.mse_loss(band_logpower(xh), band_logpower(x))
            opt.zero_grad()
            loss.backward()
            opt.step()
            agg.append((rec.item(), spec.item()))
            zs.append(z.detach().reshape(-1, z.shape[-1])[::8])
        restarted = 0
        if ep < epochs - 5:
            with torch.no_grad():  # restart each level on the residuals it actually sees
                resid = torch.cat(zs)
                for vq in model.quantizers:
                    restarted += vq.restart_dead(resid)
                    resid = resid - vq.codebook[vq.codes(resid)]
        h = dict(epoch=ep, rec=float(np.mean([a[0] for a in agg])), spec=float(np.mean([a[1] for a in agg])),
                 restarted=restarted)
        if X_val is not None:
            h.update({f"val_{k}": v for k, v in evaluate_tokenizer(model, X_val).items()})
        hist.append(h)
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print("  " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in h.items()),
                  flush=True)
    return hist


@torch.no_grad()
def evaluate_tokenizer(model, X, batch_size=512):
    """Reconstruction R^2 (1 - MSE/var), codebook usage and perplexity."""
    model.eval()
    mse, var, counts = 0.0, 0.0, torch.zeros(model.n_q, model.K, device=DEVICE)
    for i in range(0, len(X), batch_size):
        x = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=DEVICE)
        xh, idx, _, _ = model(x)
        mse += F.mse_loss(xh, x, reduction="sum").item()
        var += (x - x.mean()).pow(2).sum().item()
        lv = idx.view(len(x), -1, model.n_q)
        for l in range(model.n_q):
            counts[l] += torch.bincount(lv[..., l].flatten(), minlength=model.K)
    p = counts / counts.sum(1, keepdim=True)
    ent = -(p * p.clamp_min(1e-12).log()).sum(1)  # per level
    return dict(r2=1 - mse / var, used=int((counts[0] > 0).sum()), perplexity=float(np.exp(ent.mean().item())))
