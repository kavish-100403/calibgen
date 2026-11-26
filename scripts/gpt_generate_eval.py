"""Does the pre-trained GPT generate class-specific EEG?  (held-out PhysioNet subjects)

For each held-out subject: context = one real trial of that subject (with its class token),
then sample a new trial for class LEFT or RIGHT. Decode with the tokenizer and score with the
PhysioNet-pretrained EEGNet probe (the same probe that reads 78.8% on real trials and 71.5%
on t7 reconstructions). Probe accuracy on generated trials = "classification accuracy score":
50% means the generated trial carries no class information.
Also: likelihood classification (generative classifier) of held-out real trials.

  python scripts/gpt_generate_eval.py --ckpt physionet_all-t7_small_f1.0_s0 --tokens t7
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calibgen import gpt as G  # noqa: E402
from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import PROC_DIR, RESULTS_DIR  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.fidelity import band_power_ratio, lateralization_d, spectral_distance  # noqa: E402
from calibgen.methods import PRETRAIN_DIR, load_pretrained  # noqa: E402
from calibgen.tokenizer import VQTokenizer  # noqa: E402
from calibgen.train import accuracy  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", default="t7")
    ap.add_argument("--size", default="small")
    ap.add_argument("--n-per-class", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guidance", type=float, default=0.0)
    ap.add_argument("--gen-batch", type=int, default=50)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    cfg = json.loads((PRETRAIN_DIR / f"tokenizer_{a.tokens}_report.json").read_text()).get(
        "config", {"K": 512, "groups": "g4", "n_q": 1})
    n_q, Kc = cfg["n_q"], cfg["K"]
    tok = VQTokenizer(**cfg)
    tok.load_state_dict(torch.load(PRETRAIN_DIR / f"tokenizer_{a.tokens}.pt", map_location="cpu", weights_only=True))
    tpt = tok.tokens_per_trial
    G.configure(tpt, 8 if tpt <= 64 else 2)
    off = Kc * (np.arange(tpt) % n_q)[None]

    p = load("physionet")
    X = align_per_subject(p["X"], p["subject"])
    _, va_s = subject_split(np.unique(p["subject"]))
    va = np.isin(p["subject"], va_s)
    Xv, yv, sv = X[va], p["y"][va], p["subject"][va]
    codes = tok.tokenize(Xv) + off

    model = G.load_gpt(RESULTS_DIR / "checkpoints" / f"gpt_{a.ckpt}.pt", Kc * n_q, a.size)

    # likelihood classification (same as in pretrain_gpt, recomputed for the report table)
    seqs = G.build_sequences(codes, yv, sv, 1000, np.random.default_rng(21), model.K)
    lik_acc, lik_llr = G.likelihood_classify(model, seqs)

    # generation: context = (G.TRIALS_PER_SEQ - 1) real same-subject trials
    n = 2 * a.n_per_class
    cls = np.repeat([0, 1], a.n_per_class)
    ctx_seqs = G.build_sequences(codes, yv, sv, n, rng, model.K)
    prefix = ctx_seqs[:, :G.SEQ_LEN - G.TRIAL_LEN]
    gen = []
    gb = a.gen_batch
    for i in range(0, n, gb):
        gen.append(G.generate(model, prefix[i:i + gb], cls[i:i + gb], tpt, level_size=Kc, n_q=n_q,
                              temperature=a.temperature, guidance=a.guidance))
    gen = np.concatenate(gen) - off
    Xg = tok.detokenize(gen)
    Xr = tok.detokenize(codes - off)  # reconstruction ceiling

    probe = load_pretrained(0)
    res = dict(ckpt=a.ckpt, tokens=a.tokens, temperature=a.temperature, guidance=a.guidance, seed=a.seed,
               lik_class_acc=lik_acc, lik_llr=lik_llr,
               probe_real=accuracy(probe, Xv, yv), probe_recon=accuracy(probe, Xr, yv),
               probe_generated=accuracy(probe, Xg, cls),
               lat_d_generated=lateralization_d(Xg, cls), lat_d_real=lateralization_d(Xv, yv),
               spectral_distance_gen=spectral_distance(Xg, Xv), band_power_ratio_gen=band_power_ratio(Xg, Xv),
               n_generated=int(n))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    out = RESULTS_DIR / "gpt" / f"gen_{a.ckpt}_T{a.temperature}_w{a.guidance}_s{a.seed}.json"
    out.write_text(json.dumps(res))
    np.savez_compressed(PROC_DIR / f"generated_{a.ckpt}_T{a.temperature}_w{a.guidance}_s{a.seed}.npz", X=Xg.astype(np.float32), y=cls)
