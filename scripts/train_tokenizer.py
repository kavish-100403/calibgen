"""Train the VQ tokenizer on PhysioNet (94 train subjects; 15 held-out subjects for checks).

Reports on held-out subjects:
  r2, codebook usage, perplexity         (is the vocabulary used?)
  spectral distance, mu/beta power ratio (do oscillations survive tokenization?)
  class-info probe: PhysioNet-pretrained EEGNet accuracy on original vs reconstructed
                    trials (does left/right information survive tokenization?)
Saves the tokenizer and token sequences for all PhysioNet trials.

  python scripts/train_tokenizer.py --tag t1 [--K 512] [--epochs 60]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import PROC_DIR  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.fidelity import band_power_ratio, lateralization_d, spectral_distance  # noqa: E402
from calibgen.methods import PRETRAIN_DIR, load_pretrained  # noqa: E402
from calibgen.tokenizer import VQTokenizer, evaluate_tokenizer, train_tokenizer  # noqa: E402
from calibgen.train import accuracy  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t1")
    ap.add_argument("--K", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--spec-weight", type=float, default=1.0)
    ap.add_argument("--dataset", default="physionet")
    ap.add_argument("--groups", default="g4", choices=["g4", "g8"])
    ap.add_argument("--n-q", type=int, default=1, help="residual-VQ depth")
    ap.add_argument("--band-weight", type=float, default=0.0, help="Exp 10: mu/beta log-power loss weight")
    a = ap.parse_args()

    p = load(a.dataset)
    X = align_per_subject(p["X"], p["subject"])
    tr_s, va_s = subject_split(np.unique(p["subject"]))
    tr, va = np.isin(p["subject"], tr_s), np.isin(p["subject"], va_s)

    tok = VQTokenizer(K=a.K, groups=a.groups, n_q=a.n_q)
    print(f"tokenizer {a.tag}: K={a.K} groups={a.groups} n_q={a.n_q} "
          f"({tok.tokens_per_trial} tokens/trial), {sum(q.numel() for q in tok.parameters())/1e6:.2f}M params", flush=True)
    hist = train_tokenizer(tok, X[tr], epochs=a.epochs, spec_weight=a.spec_weight, X_val=X[va], band_weight=a.band_weight)
    torch.save(tok.state_dict(), PRETRAIN_DIR / f"tokenizer_{a.tag}.pt")

    Xv, yv = X[va], p["y"][va]
    Xr = tok.detokenize(tok.tokenize(Xv))
    probe = load_pretrained(0)
    report = dict(
        **evaluate_tokenizer(tok, Xv),
        spectral_distance=spectral_distance(Xr, Xv),
        band_power_ratio=band_power_ratio(Xr, Xv),
        lat_d_recon=lateralization_d(Xr, yv), lat_d_orig=lateralization_d(Xv, yv),
        probe_acc_orig=accuracy(probe, Xv, yv), probe_acc_recon=accuracy(probe, Xr, yv),
    )
    print("held-out-subject report:", json.dumps({k: round(v, 3) for k, v in report.items()}), flush=True)

    tokens = tok.tokenize(X)
    np.savez_compressed(PROC_DIR / f"{a.dataset}_tokens_{a.tag}.npz", tokens=tokens.astype(np.int16),
                        y=p["y"], subject=p["subject"], session=p["session"], order=p["order"])
    (PRETRAIN_DIR / f"tokenizer_{a.tag}_report.json").write_text(json.dumps({"hist": hist, "report": report, "config": tok.config(),
                                                                       "spec_weight": a.spec_weight,
                                                                       "band_weight": a.band_weight}))
    print(f"saved {tokens.shape} tokens", flush=True)
