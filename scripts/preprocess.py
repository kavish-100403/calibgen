"""Preprocess both datasets into data/processed/{iv2a,physionet}.npz."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from calibgen import data  # noqa: E402


def summarize(name, d):
    print(f"== {name}: X {d['X'].shape}, subjects {len(np.unique(d['subject']))}, "
          f"sessions {sorted(set(d['session']))}")
    print(f"   class balance {np.bincount(d['y'])}, "
          f"amplitude std {d['X'].std():.2f} uV, NaNs {np.isnan(d['X']).sum()}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["iv2a", "physionet"]
    if "iv2a" in which:
        d = data.preprocess_iv2a()
        summarize("iv2a", d)
        print("   saved", data.save("iv2a", d))
    if "physionet" in which:
        d = data.preprocess_physionet()
        summarize("physionet", d)
        print("   saved", data.save("physionet", d))
