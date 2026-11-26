"""Exp 15: class-conditional diffusion model on aligned raw EEG trials (22 ch x 512 samples).

No tokenizer: the model works on the continuous (Euclidean-aligned) signal, so it is not capped by the
VQ reconstruction loss. 1-D U-Net over time (EEG channels = input channels), cosine noise schedule,
v-prediction, classifier-free guidance (class dropped 10% of the time in training), DDIM sampling.
Personalisation at generation time = SDEdit: a real same-class calibration trial of the target person is
noised to level `strength` and denoised under the class condition (analogue of the GPT's same-class context).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLS = 2  # class index 2 = "no class" (for classifier-free guidance)


def _cosine_alpha_bar(T):
    s = 0.008
    t = torch.linspace(0, T, T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = (f / f[0])[1:]
    return ab.clamp(1e-5, 1 - 1e-5).float()


def _sincos(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb, dropout):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv1d(cin, cout, 5, padding=2)
        self.e = nn.Linear(emb, 2 * cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv1d(cout, cout, 5, padding=2)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        sc, sh = self.e(e)[:, :, None].chunk(2, 1)
        h = self.n2(h) * (1 + sc) + sh
        h = self.c2(self.drop(F.silu(h)))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n, self.a = nn.GroupNorm(8, c), nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        h = self.n(x).transpose(1, 2)
        return x + self.a(h, h, h, need_weights=False)[0].transpose(1, 2)


class UNet1D(nn.Module):
    def __init__(self, n_ch=22, base=64, mults=(1, 2, 4), emb=256, dropout=0.1):
        super().__init__()
        self.emb_dim = emb
        self.t_mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.c_emb = nn.Embedding(N_CLS + 1, emb)
        self.inp = nn.Conv1d(n_ch, base, 5, padding=2)
        chs, self.down, c = [base], nn.ModuleList(), base
        for i, m in enumerate(mults):
            blk = nn.ModuleList([ResBlock(c, base * m, emb, dropout), ResBlock(base * m, base * m, emb, dropout)])
            c = base * m
            chs.append(c)
            self.down.append(nn.ModuleList([blk, nn.Conv1d(c, c, 4, 2, 1) if i < len(mults) - 1 else nn.Identity()]))
        self.mid1, self.mid_a, self.mid2 = ResBlock(c, c, emb, dropout), Attn(c), ResBlock(c, c, emb, dropout)
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            skip = chs.pop()
            blk = nn.ModuleList([ResBlock(c + skip, base * m, emb, dropout), ResBlock(base * m, base * m, emb, dropout)])
            c = base * m
            self.up.append(nn.ModuleList([blk, nn.ConvTranspose1d(c, c, 4, 2, 1) if i > 0 else nn.Identity()]))
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, n_ch, 5, padding=2))

    def forward(self, x, t, cls):
        e = self.t_mlp(_sincos(t, self.emb_dim)) + self.c_emb(cls)
        h = self.inp(x)
        skips = []
        for blk, ds in self.down:
            for b in blk:
                h = b(h, e)
            skips.append(h)
            h = ds(h)
        h = self.mid2(self.mid_a(self.mid1(h, e)), e)
        for blk, us in self.up:
            h = torch.cat([h, skips.pop()], 1)
            for b in blk:
                h = b(h, e)
            h = us(h)
        return self.out(h)


class Diffusion:
    def __init__(self, model, T=1000, p_uncond=0.1):
        self.model, self.T, self.p_uncond = model, T, p_uncond
        self.ab = _cosine_alpha_bar(T)

    def _ab(self, t, device):
        return self.ab.to(device)[t][:, None, None]

    def loss(self, x0, cls):
        b, dev = len(x0), x0.device
        t = torch.randint(0, self.T, (b,), device=dev)
        cls = torch.where(torch.rand(b, device=dev) < self.p_uncond, torch.full_like(cls, N_CLS), cls)
        eps = torch.randn_like(x0)
        ab = self._ab(t, dev)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        v = ab.sqrt() * eps - (1 - ab).sqrt() * x0
        return F.mse_loss(self.model(xt, t, cls), v)

    @torch.no_grad()
    def sample(self, cls, shape, *, steps=50, guidance=1.0, x_init=None, strength=1.0, seed=0):
        """DDIM (eta=0). guidance = CFG scale (1 = plain conditional). x_init + strength<1 = SDEdit."""
        dev = next(self.model.parameters()).device
        g = torch.Generator(device=dev).manual_seed(seed)
        cls = torch.as_tensor(cls, device=dev)
        t_start = max(1, int(round(strength * self.T))) - 1
        ts = np.unique(np.linspace(0, t_start, max(2, int(round(steps * strength)))).round().astype(int))[::-1]
        x = torch.randn(shape, device=dev, generator=g)
        if x_init is not None and strength < 1:
            x0 = torch.as_tensor(x_init, device=dev, dtype=torch.float32)
            ab = self._ab(torch.full((shape[0],), int(ts[0]), device=dev), dev)
            x = ab.sqrt() * x0 + (1 - ab).sqrt() * x
        self.model.eval()
        for i, t in enumerate(ts):
            tt = torch.full((shape[0],), int(t), device=dev)
            if guidance == 1.0:
                v = self.model(x, tt, cls)
            else:
                v2 = self.model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([cls, torch.full_like(cls, N_CLS)]))
                vc, vu = v2.chunk(2)
                v = vu + guidance * (vc - vu)
            ab = self._ab(tt, dev)
            x0 = ab.sqrt() * x - (1 - ab).sqrt() * v
            eps = (1 - ab).sqrt() * x + ab.sqrt() * v
            if i == len(ts) - 1:
                x = x0
            else:
                ab_n = self._ab(torch.full_like(tt, int(ts[i + 1])), dev)
                x = ab_n.sqrt() * x0 + (1 - ab_n).sqrt() * eps
        return x.float().cpu().numpy()


def load_diffusion(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = UNet1D(**ck["config"], dropout=0.0)
    m.load_state_dict(ck["ema"])
    return Diffusion(m.to(device)), ck
