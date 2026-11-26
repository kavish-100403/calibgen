"""Exp 4: weak guidance + probe filtering to remove shortcut cues (pre-registered in EXPERIMENT_LOG).

Sets (1000 trials each, 500/class), margin-tuned t7 GPT, context = one real held-out-subject trial:
  w=0.25, w=0.5, w=0.75            (seed 1)
  filter w=0, filter w=0.5         (pool 2000, seed 2; keep top-500/class by probe p(intended class))
Metrics: probe acc, lateralization d, TSTR (3 seeds), within-set EEGNet, detector.
Gates: within-set <= .70 AND TSTR >= .60.
  python scripts/exp4_weak_guidance.py
  python scripts/exp4_weak_guidance.py --ckpt <name> --tag exp5 --weak 0 0.5 --filter   (Exp 5)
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
from calibgen.fidelity import detectability, lateralization_d, tstr  # noqa: E402
from calibgen.methods import PRETRAIN_DIR, load_pretrained  # noqa: E402
from calibgen.tokenizer import VQTokenizer  # noqa: E402
from calibgen.train import DEVICE, accuracy  # noqa: E402
from scripts.diagnose_samples import within_eegnet  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

CKPT = "physionet_all-t7_small_f1.0_s0_margin0.05"
SEEDS = [0, 1, 2]
WEAK = [0.25, 0.5, 0.75]
FILTER = [0.0, 0.5]


def probe_proba(model, X, bs=512):
    model.eval().to(DEVICE)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=DEVICE)
            out.append(torch.softmax(model(xb), 1).cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--tag", default="exp4")
    ap.add_argument("--weak", type=float, nargs="*", default=WEAK)
    ap.add_argument("--filter", type=float, nargs="*", default=FILTER)
    a = ap.parse_args()
    CKPT, WEAK, FILTER = a.ckpt, a.weak, a.filter
    cfg = json.loads((PRETRAIN_DIR / "tokenizer_t7_report.json").read_text())["config"]
    n_q, Kc = cfg["n_q"], cfg["K"]
    tok = VQTokenizer(**cfg)
    tok.load_state_dict(torch.load(PRETRAIN_DIR / "tokenizer_t7.pt", map_location="cpu", weights_only=True))
    tpt = tok.tokens_per_trial
    G.configure(tpt, 2)
    off = Kc * (np.arange(tpt) % n_q)[None]

    p = load("physionet")
    X = align_per_subject(p["X"], p["subject"])
    tr_s, va_s = subject_split(np.unique(p["subject"]))
    va = np.isin(p["subject"], va_s)
    Xv, yv, sv = X[va], p["y"][va], p["subject"][va]
    codes = tok.tokenize(Xv) + off

    gpt = G.load_gpt(RESULTS_DIR / "checkpoints" / f"gpt_{CKPT}.pt", Kc * n_q)
    probe = load_pretrained(0)

    def sample(w, n_per_class, seed):
        f = PROC_DIR / f"{a.tag}_w{w}_n{n_per_class}_s{seed}.npz"
        if f.exists():
            d = np.load(f)
            return d["X"], d["y"]
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        n = 2 * n_per_class
        cls = np.repeat([0, 1], n_per_class)
        prefix = G.build_sequences(codes, yv, sv, n, rng, gpt.K)[:, :G.SEQ_LEN - G.TRIAL_LEN]
        gen = np.concatenate([G.generate(gpt, prefix[i:i + 50], cls[i:i + 50], tpt, level_size=Kc, n_q=n_q,
                                         guidance=w) for i in range(0, n, 50)]) - off
        Xg = tok.detokenize(gen).astype(np.float32)
        np.savez_compressed(f, X=Xg, y=cls)
        print(f"generated w={w} n={n} seed={seed}", flush=True)
        return Xg, cls

    sets = {}
    for w in WEAK:
        sets[f"w={w}"] = sample(w, 500, 1)
    for w in FILTER:
        Xp, yp = sample(w, 1000, 2)
        pr = probe_proba(probe, Xp)[np.arange(len(yp)), yp]
        keep = np.concatenate([np.where(yp == c)[0][np.argsort(-pr[yp == c])[:500]] for c in (0, 1)])
        sets[f"filter w={w}"] = (Xp[keep], yp[keep])

    out_f = RESULTS_DIR / "gpt" / f"{a.tag}_weak_guidance.json"
    rows = json.loads(out_f.read_text()) if out_f.exists() else {}
    for name, (Xs, ys) in sets.items():
        if name in rows:
            continue
        accs = [tstr(Xs, ys, Xv, yv, seed=s) for s in SEEDS]
        r = dict(probe=accuracy(probe, Xs, ys), lat_d=lateralization_d(Xs, ys), tstr_mean=float(np.mean(accs)),
                 tstr_seeds=accs, within_eegnet=within_eegnet(Xs, ys), detect_acc=detectability(Xs, Xv))
        r["pass"] = bool(r["within_eegnet"] <= 0.70 and r["tstr_mean"] >= 0.60)
        rows[name] = r
        out_f.write_text(json.dumps(rows, indent=1))
        print(f"{name:14s} probe {r['probe']:.3f} lat_d {r['lat_d']:.2f} TSTR {r['tstr_mean']:.3f} "
              f"{np.round(accs, 3)} within {r['within_eegnet']:.3f} detect {r['detect_acc']:.2f} "
              f"PASS={r['pass']}", flush=True)
