"""Baseline decoders. Every method has the same signature:

    run(cfg, X_train, y_train, X_eval, y_eval, seed) -> (acc, kappa)

X_train is the target subject's training trials (calibration or full Day 1),
X_eval is whatever is being scored (inner Day-1 hold-out while tuning, Day 2 at
test time). Euclidean alignment is fitted on X_train only, then applied to both.
"""
from __future__ import annotations

import numpy as np
import torch

from .alignment import EuclideanAligner
from .augment import classical_augment
from .config import RESULTS_DIR
from .models import EEGNet
from .train import fit, kappa, predict

PRETRAIN_DIR = RESULTS_DIR / "checkpoints"


def _align(X_train, X_eval):
    a = EuclideanAligner().fit(X_train)
    return a.transform(X_train), a.transform(X_eval)


def _score(model, X_eval, y_eval):
    p = predict(model, X_eval)
    return float((p == y_eval).mean()), kappa(y_eval, p)


def real_only(cfg, Xtr, ytr, Xev, yev, seed):
    """B0 (k trials) and B3 (all Day-1 trials): EEGNet on real data only."""
    Xtr, Xev = _align(Xtr, Xev)
    m = EEGNet(dropout=cfg.get("dropout", 0.5))
    fit(m, Xtr, ytr, epochs=cfg["epochs"], lr=cfg.get("lr", 1e-3), batch_size=16, seed=seed)
    return _score(m, Xev, yev)


def classical_aug(cfg, Xtr, ytr, Xev, yev, seed):
    """B1: real k trials + classical augmentation."""
    Xtr, Xev = _align(Xtr, Xev)
    Xa, ya = classical_augment(Xtr, ytr, cfg["n_aug"], np.random.default_rng(seed))
    X = np.concatenate([Xtr, Xa])
    y = np.concatenate([ytr, ya])
    m = EEGNet(dropout=cfg.get("dropout", 0.5))
    fit(m, X, y, epochs=cfg["epochs"], lr=cfg.get("lr", 1e-3), batch_size=64, seed=seed)
    return _score(m, Xev, yev)


def load_pretrained(seed, data="physionet") -> EEGNet:
    """data='physionet' (original B2) or 'physionet+lee2019' (B2+, Exp 9)."""
    m = EEGNet(dropout=0.25)
    m.load_state_dict(torch.load(PRETRAIN_DIR / f"eegnet_{data}_seed{seed}.pt",
                                 map_location="cpu", weights_only=True))
    return m


def pretrained_zero_shot(cfg, Xtr, ytr, Xev, yev, seed):
    """B2-zero: PhysioNet-pretrained EEGNet, no fine-tuning (uses Xtr only for alignment)."""
    _, Xev = _align(Xtr, Xev)
    return _score(load_pretrained(seed), Xev, yev)


def pretrained_finetune(cfg, Xtr, ytr, Xev, yev, seed):
    """B2: PhysioNet-pretrained EEGNet (EA), all layers fine-tuned on the k trials."""
    Xtr, Xev = _align(Xtr, Xev)
    m = load_pretrained(seed)
    fit(m, Xtr, ytr, epochs=cfg["epochs"], lr=cfg["lr"], batch_size=16, seed=seed)
    return _score(m, Xev, yev)


VAE_TAG = "v2"  # chosen on PhysioNet held-out-subject fidelity only (see EXPERIMENT_LOG)


def personalized_vae_samples(cfg, Xtr, ytr, seed):
    """Load the PhysioNet-pretrained VAE, fine-tune on the (aligned) calibration
    trials for cfg['ft_epochs'] (0 = no personalization), sample cfg['M'] per class."""
    from .vae import CondVAE, sample, sample_posterior, train_vae
    vae = CondVAE()
    vae.load_state_dict(torch.load(PRETRAIN_DIR / f"vae_{cfg.get('vae', VAE_TAG)}_seed0.pt",
                                   map_location="cpu", weights_only=True))
    if cfg["ft_epochs"] > 0:
        train_vae(vae, Xtr, ytr, epochs=cfg["ft_epochs"], lr=1e-4, batch_size=8,
                  spec_weight=cfg.get("spec_weight", 1.0), seed=seed)
    else:
        from .train import DEVICE
        vae.to(DEVICE)
    if cfg.get("mode", "prior") == "posterior":
        return sample_posterior(vae, Xtr, ytr, cfg["M"], seed=seed, temperature=cfg.get("temp", 1.0))
    return sample(vae, cfg["M"], seed=seed, temperature=cfg.get("temp", 1.0))


def _mix(Xtr, ytr, Xs, ys):
    """Real + synthetic, real trials up-weighted so both sets carry equal total weight."""
    X = np.concatenate([Xtr, Xs])
    y = np.concatenate([ytr, ys])
    w = np.r_[np.full(len(ytr), len(ys) / len(ytr)), np.ones(len(ys))]
    return X, y, w


def vae_scratch(cfg, Xtr, ytr, Xev, yev, seed):
    """G0: EEGNet from scratch on real + personalized-VAE samples (compare to B0/B1)."""
    Xtr, Xev = _align(Xtr, Xev)
    X, y, w = _mix(Xtr, ytr, *personalized_vae_samples(cfg, Xtr, ytr, seed))
    m = EEGNet()
    fit(m, X, y, weight=w, epochs=cfg.get("epochs", 100), batch_size=64, seed=seed)
    return _score(m, Xev, yev)


def vae_finetune(cfg, Xtr, ytr, Xev, yev, seed):
    """G0+B2: PhysioNet-pretrained EEGNet fine-tuned on real + VAE samples (compare to B2)."""
    Xtr, Xev = _align(Xtr, Xev)
    X, y, w = _mix(Xtr, ytr, *personalized_vae_samples(cfg, Xtr, ytr, seed))
    m = load_pretrained(seed)
    fit(m, X, y, weight=w, epochs=cfg.get("epochs", 20), lr=1e-4, batch_size=64, seed=seed)
    return _score(m, Xev, yev)


_GPT = {}
GPT_CKPT, GPT_W, GPT_M = "physionet_all-t7_small_f1.0_s0_every_margin0.05", 0.5, 100


def gpt_samples(Xtr, ytr, seed, ckpt=None, w=None, same_class=False):
    """M per class from the frozen GPT (label at every position + margin, guidance w=0.5),
    context = one random (aligned) calibration trial of the subject. Selected on held-out
    PhysioNet subjects only (Exp 6); never tuned on IV-2a."""
    import json as _json
    from . import gpt as G
    from .tokenizer import VQTokenizer
    ckpt = ckpt or GPT_CKPT
    w = GPT_W if w is None else w
    if "tok" not in _GPT:
        cfg = _json.loads((PRETRAIN_DIR / "tokenizer_t7_report.json").read_text())["config"]
        tok = VQTokenizer(**cfg)
        tok.load_state_dict(torch.load(PRETRAIN_DIR / "tokenizer_t7.pt", map_location="cpu", weights_only=True))
        G.configure(tok.tokens_per_trial, 2)
        _GPT.update(tok=tok, n_q=cfg["n_q"], Kc=cfg["K"])
    tok, n_q, Kc = _GPT["tok"], _GPT["n_q"], _GPT["Kc"]
    if ckpt not in _GPT:
        _GPT[ckpt] = G.load_gpt(PRETRAIN_DIR / f"gpt_{ckpt}.pt", Kc * n_q)
    gpt = _GPT[ckpt]
    tpt = tok.tokens_per_trial
    off = Kc * (np.arange(tpt) % n_q)[None]
    codes = tok.tokenize(Xtr) + off
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cls = np.repeat([0, 1], GPT_M)
    if same_class:  # Exp 9: continue a real calibration trial of the sample's own class
        ctx = np.array([rng.choice(np.where(ytr == c)[0]) for c in cls])
    else:
        ctx = rng.integers(len(ytr), size=2 * GPT_M)
    prefix = np.concatenate([(Kc * n_q + ytr[ctx])[:, None], codes[ctx]], 1)
    gen = np.concatenate([G.generate(gpt, prefix[i:i + 50], cls[i:i + 50], tpt, level_size=Kc, n_q=n_q,
                                     guidance=w) for i in range(0, 2 * GPT_M, 50)]) - off
    torch.cuda.empty_cache()
    return tok.detokenize(gen), cls


def gpt_finetune(cfg, Xtr, ytr, Xev, yev, seed):
    """G1+B2: pretrained EEGNet fine-tuned on real + GPT samples (same recipe as G0+B2)."""
    Xtr, Xev = _align(Xtr, Xev)
    X, y, w = _mix(Xtr, ytr, *gpt_samples(Xtr, ytr, seed))
    m = load_pretrained(seed)
    fit(m, X, y, weight=w, epochs=cfg.get("epochs", 20), lr=1e-4, batch_size=64, seed=seed)
    return _score(m, Xev, yev)


GPT_SCRATCH_CKPT = "physionet_all+lee2019-t7_small_f1.0_s0_every"


def gpt_scratch(cfg, Xtr, ytr, Xev, yev, seed):
    """G1+B0 (Exp 9, chosen on held-out PhysioNet only): EEGNet from scratch on real + 100/class samples
    from the PhysioNet+OpenBMI GPT (no margin, w=0, same-class context); equal-weight mix, 150 ep, batch 64."""
    Xtr, Xev = _align(Xtr, Xev)
    X, y, w = _mix(Xtr, ytr, *gpt_samples(Xtr, ytr, seed, ckpt=GPT_SCRATCH_CKPT, w=0.0, same_class=True))
    m = EEGNet(dropout=0.5)
    fit(m, X, y, weight=w, epochs=150, lr=1e-3, batch_size=64, seed=seed)
    return _score(m, Xev, yev)


# method name -> (function, hyperparameter grid). The grid is searched by nested
# LOSO on Day 1 only (scripts/run_baselines.py --stage tune).
METHODS = {
    "B0": (real_only, [{"epochs": e} for e in (100, 300, 600)]),
    "B1": (classical_aug, [{"epochs": e, "n_aug": n} for e in (50, 150) for n in (50, 200)]),
    "B2z": (pretrained_zero_shot, [{}]),
    "B2": (pretrained_finetune, [{"epochs": e, "lr": lr} for e in (50, 150) for lr in (1e-4, 5e-4)]),
    # B3 is the full-calibration ceiling; uses the standard EEGNet recipe, not tuned.
    "B3": (real_only, [{"epochs": 300}]),
    # Personalized VAE (100 fine-tune epochs), prior vs. posterior sampling. ft_epochs=0 was
    # dropped after the Day-1 fidelity check showed personalization made no difference.
    "G0": (vae_scratch, [{"ft_epochs": 100, "M": 200, "mode": m} for m in ("prior", "posterior")]),
    "G0B2": (vae_finetune, [{"ft_epochs": 100, "M": 200, "mode": m} for m in ("prior", "posterior")]),
    # GPT generator: single frozen config chosen on held-out PhysioNet subjects (Exp 6), no IV-2a tuning.
    "G1B2": (gpt_finetune, [{"epochs": 20}]),
    # Exp 9 scratch-regime generator (exploratory Day-2 look, k=10 only).
    "G1B0": (gpt_scratch, [{}]),
}
