"""Pre-train the class-conditional VAE (G0) on PhysioNet only.

Same 94/15 subject split as the EEGNet pre-training. Tracks train vs.
held-out-subject reconstruction (under/overfitting check), then reports
population-level fidelity of prior samples vs. the held-out subjects.

  python scripts/pretrain_vae.py --tag v1 --spec-weight 0
  python scripts/pretrain_vae.py --tag v2 --spec-weight 1
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.fidelity import all_metrics  # noqa: E402
from calibgen.methods import PRETRAIN_DIR  # noqa: E402
from calibgen.vae import CondVAE, sample, train_vae  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--spec-weight", type=float, default=0.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    p = load("physionet")
    X = align_per_subject(p["X"], p["subject"])
    tr_s, va_s = subject_split(np.unique(p["subject"]))
    tr, va = np.isin(p["subject"], tr_s), np.isin(p["subject"], va_s)

    m = CondVAE()
    print(f"VAE {a.tag}: {sum(q.numel() for q in m.parameters())/1e6:.2f}M params, "
          f"spec_weight={a.spec_weight}, beta={a.beta}", flush=True)
    h = train_vae(m, X[tr], p["y"][tr], epochs=a.epochs, beta=a.beta, spec_weight=a.spec_weight,
                  seed=a.seed, X_val=X[va], y_val=p["y"][va], verbose=True)
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), PRETRAIN_DIR / f"vae_{a.tag}_seed{a.seed}.pt")

    Xs, ys = sample(m, 300, seed=a.seed)
    met = all_metrics(Xs, ys, X[tr][:400], p["y"][tr][:400], X[va], p["y"][va], seed=a.seed)
    print("population fidelity vs held-out PhysioNet subjects:",
          json.dumps({k: round(v, 3) for k, v in met.items()}), flush=True)
    (PRETRAIN_DIR / f"vae_{a.tag}_history.json").write_text(json.dumps({"hist": h, "fidelity": met}))
