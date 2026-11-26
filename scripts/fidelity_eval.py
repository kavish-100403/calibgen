"""Per-subject sample fidelity + memorization on IV-2a (Day 1 only, never Day 2).

For each subject and k: calibration = first k trials/class of Day 1, reference =
the subject's remaining Day-1 trials (never seen by the generator). Generators:
  aug      : B1 classical augmentation (non-generative reference)
  vae_ft0  : PhysioNet VAE, no personalization
  vae_ft100: PhysioNet VAE fine-tuned on the calibration trials
-> results/fidelity.csv

  python scripts/fidelity_eval.py [--k 10] [--vae v2]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calibgen.alignment import EuclideanAligner  # noqa: E402
from calibgen.augment import classical_augment  # noqa: E402
from calibgen.config import RESULTS_DIR  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.fidelity import all_metrics  # noqa: E402
from calibgen.methods import personalized_vae_samples  # noqa: E402
from calibgen.splits import make_split  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", nargs="+", type=int, default=[10])
    ap.add_argument("--vae", default="v2")
    ap.add_argument("--M", type=int, default=200)
    a = ap.parse_args()

    d = load("iv2a")
    rows = []
    for k in a.k:
        for u in np.unique(d["subject"]):
            sp = make_split(d, int(u), k)
            ref = np.setdiff1d(sp.full, sp.calib)
            al = EuclideanAligner().fit(d["X"][sp.calib])
            Xc, yc = al.transform(d["X"][sp.calib]), d["y"][sp.calib]
            Xr, yr = al.transform(d["X"][ref]), d["y"][ref]
            gens = {
                "aug": lambda: classical_augment(Xc, yc, a.M, np.random.default_rng(0)),
                "vae_ft0": lambda: personalized_vae_samples({"ft_epochs": 0, "M": a.M, "vae": a.vae}, Xc, yc, 0),
                "vae_ft100": lambda: personalized_vae_samples({"ft_epochs": 100, "M": a.M, "vae": a.vae}, Xc, yc, 0),
                "vae_post_ft0": lambda: personalized_vae_samples(
                    {"ft_epochs": 0, "M": a.M, "vae": a.vae, "mode": "posterior"}, Xc, yc, 0),
                "vae_post_ft100": lambda: personalized_vae_samples(
                    {"ft_epochs": 100, "M": a.M, "vae": a.vae, "mode": "posterior"}, Xc, yc, 0),
            }
            for name, gen in gens.items():
                Xs, ys = gen()
                met = all_metrics(Xs, ys, Xc, yc, Xr, yr, seed=0)
                rows.append(dict(generator=name, vae=a.vae, k=k, subject=int(u), **met))
            print(f"  k={k} S{u} done", flush=True)
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / f"fidelity_{a.vae}.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(df.drop(columns=["subject", "vae"]).groupby(["k", "generator"]).mean().round(3).to_string())
    print("saved", out)
