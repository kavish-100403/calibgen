"""Control for TSTR: train EEGNet on t7 tokenizer RECONSTRUCTIONS of 1,000 real training-subject
trials (same trials as the real reference in tstr_generated.py), test on real held-out trials.
Separates "tokenizer output domain" from "GPT samples" as the cause of chance-level TSTR.
  python scripts/tstr_recon_control.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import RESULTS_DIR  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.fidelity import detectability, lateralization_d, tstr  # noqa: E402
from calibgen.methods import PRETRAIN_DIR  # noqa: E402
from calibgen.tokenizer import VQTokenizer  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

if __name__ == "__main__":
    p = load("physionet")
    X = align_per_subject(p["X"], p["subject"])
    tr_s, va_s = subject_split(np.unique(p["subject"]))
    tr, va = np.isin(p["subject"], tr_s), np.isin(p["subject"], va_s)
    Xv, yv = X[va], p["y"][va]
    rng = np.random.default_rng(0)
    pick = rng.choice(np.where(tr)[0], 1000, replace=False)  # identical to tstr_generated.py
    out = {}
    for tag in ["t7"]:
        cfg = json.loads((PRETRAIN_DIR / f"tokenizer_{tag}_report.json").read_text())["config"]
        tok = VQTokenizer(**cfg)
        tok.load_state_dict(torch.load(PRETRAIN_DIR / f"tokenizer_{tag}.pt", map_location="cpu", weights_only=True))
        Xr = tok.detokenize(tok.tokenize(X[pick]))
        accs = [tstr(Xr, p["y"][pick], Xv, yv, seed=s) for s in [0, 1, 2]]
        out[f"{tag} reconstructions"] = dict(tstr_mean=float(np.mean(accs)), tstr_seeds=accs,
                                             lat_d=lateralization_d(Xr, p["y"][pick]),
                                             detect_acc=detectability(Xr, Xv))
        r = out[f"{tag} reconstructions"]
        print(f"{tag} reconstructions TSTR {r['tstr_mean']:.3f} {np.round(accs, 3)} lat_d {r['lat_d']:.2f} "
              f"detect {r['detect_acc']:.2f}", flush=True)
    (RESULTS_DIR / "gpt" / "tstr_recon_control.json").write_text(json.dumps(out, indent=1))
