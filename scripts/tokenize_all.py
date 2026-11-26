"""Tokenize physionet_all (imagined + executed) with an existing tokenizer.

Training subjects keep both kinds of trials; the 15 held-out subjects keep ONLY
imagined trials, so validation numbers stay comparable with imagery-only runs.
  python scripts/tokenize_all.py --tag t2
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
from calibgen.methods import PRETRAIN_DIR  # noqa: E402
from calibgen.tokenizer import VQTokenizer  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t2")
    ap.add_argument("--extra", nargs="*", default=[], help="extra pre-training datasets, e.g. lee2019")
    a = ap.parse_args()
    d = load("physionet_all")
    _, va_s = subject_split(np.unique(d["subject"]))
    keep = ~(np.isin(d["subject"], va_s) & (d["kind"] == "executed"))
    d = {k: v[keep] for k, v in d.items()}
    X = align_per_subject(d["X"], d["subject"])
    rp = PRETRAIN_DIR / f"tokenizer_{a.tag}_report.json"
    cfg = json.loads(rp.read_text()).get("config", {}) if rp.exists() else {}
    tok = VQTokenizer(**cfg)
    tok.load_state_dict(torch.load(PRETRAIN_DIR / f"tokenizer_{a.tag}.pt", map_location="cpu", weights_only=True))
    tokens = tok.tokenize(X)
    out = dict(tokens=tokens.astype(np.int16), y=d["y"], subject=d["subject"], session=d["session"].astype(str),
               order=d["order"], kind=d["kind"].astype(str))
    for name in a.extra:  # all extra subjects are training subjects; EA per (subject, session)
        e = load(name)
        grp = e["subject"] * 10 + np.unique(e["session"], return_inverse=True)[1]
        te = tok.tokenize(align_per_subject(e["X"], grp))
        add = dict(tokens=te.astype(np.int16), y=e["y"], subject=e["subject"], session=e["session"].astype(str),
                   order=e["order"], kind=np.full(len(e["y"]), "imagined"))
        out = {k: np.concatenate([out[k], add[k]]) for k in out}
        print(f"+ {name}: {te.shape}", flush=True)
    stem = "physionet_all" + "".join(f"+{n}" for n in a.extra)
    np.savez_compressed(PROC_DIR / f"{stem}_tokens_{a.tag}.npz", **out)
    tokens = out["tokens"]
    print(f"saved {tokens.shape}; executed in train: {(d['kind'] == 'executed').sum()}")
