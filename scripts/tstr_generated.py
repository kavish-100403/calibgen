"""TSTR + fidelity for GPT-generated PhysioNet trials (held-out subjects).

TSTR: train a fresh EEGNet ONLY on 1,000 generated trials, test on the real trials of the 15
held-out PhysioNet subjects (never seen by tokenizer, GPT, or this EEGNet). 3 seeds.
Reference: the same EEGNet trained on 1,000 random REAL trials of training subjects.
Also: detector accuracy (real vs synthetic, band-power features), diversity ratio, and
memorization ratio = median NN distance(generated -> GPT training trials) /
median NN distance(held-out real -> GPT training trials)  (< 1 would suggest copying).

  python scripts/tstr_generated.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import PROC_DIR, RESULTS_DIR  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.fidelity import _mean_pairwise, _nn_dist, detectability, lateralization_d, tstr  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

SETS = {
    "t2 GPT": "generated_physionet_all-t2_small_f1.0_s0_T1.0.npz",
    "t7 GPT": "generated_physionet_all-t7_small_f1.0_s0_T1.0.npz",
    "t7+margin w=0": "generated_physionet_all-t7_small_f1.0_s0_margin0.05_T1.0.npz",
    "t7+margin w=1": "generated_physionet_all-t7_small_f1.0_s0_margin0.05_T1.0_w1.0_s1.npz",
    "t7+margin w=2": "generated_physionet_all-t7_small_f1.0_s0_margin0.05_T1.0_w2.0_s1.npz",
    "t7+margin w=3": "generated_physionet_all-t7_small_f1.0_s0_margin0.05_T1.0_w3.0_s1.npz",
}
SEEDS = [0, 1, 2]

if __name__ == "__main__":
    p = load("physionet")
    X = align_per_subject(p["X"], p["subject"])
    tr_s, va_s = subject_split(np.unique(p["subject"]))
    tr, va = np.isin(p["subject"], tr_s), np.isin(p["subject"], va_s)
    Xv, yv = X[va], p["y"][va]
    rng = np.random.default_rng(0)
    pick = rng.choice(np.where(tr)[0], 1000, replace=False)
    Xtr_ref, ytr_ref = X[pick], p["y"][pick]
    mem_pool = X[tr][rng.choice(tr.sum(), 1500, replace=False)]
    base_nn = float(np.median(_nn_dist(Xv, mem_pool)))

    rows = {}
    for name, f in [("real (training subjects)", None)] + list(SETS.items()):
        if f is None:
            Xs, ys = Xtr_ref, ytr_ref
        else:
            d = np.load(PROC_DIR / f)
            Xs, ys = d["X"], d["y"]
        accs = [tstr(Xs, ys, Xv, yv, seed=s) for s in SEEDS]
        r = dict(tstr_mean=float(np.mean(accs)), tstr_seeds=accs, lat_d=lateralization_d(Xs, ys),
                 detect_acc=detectability(Xs, Xv), diversity_ratio=float(_mean_pairwise(Xs) / _mean_pairwise(Xv)),
                 mem_ratio=float(np.median(_nn_dist(Xs, mem_pool)) / base_nn), n=int(len(Xs)))
        rows[name] = r
        print(f"{name:26s} TSTR {r['tstr_mean']:.3f} {np.round(accs, 3)}  lat_d {r['lat_d']:.2f}  "
              f"detect {r['detect_acc']:.2f}  diversity {r['diversity_ratio']:.2f}  mem {r['mem_ratio']:.2f}",
              flush=True)
    (RESULTS_DIR / "gpt" / "tstr_generated.json").write_text(json.dumps(rows, indent=1))
