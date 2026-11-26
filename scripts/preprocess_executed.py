"""Build data/processed/physionet_all.npz = imagined + executed left/right fist trials,
with a `kind` array, and verify the imagined part matches physionet.npz exactly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from calibgen import data  # noqa: E402

if __name__ == "__main__":
    d = data.preprocess_physionet(executed=True)
    im = data.load("physionet")
    m = d["kind"] == "imagined"
    # per subject the imagined trials must equal the imagery-only file (same order)
    for s in np.unique(im["subject"]):
        a = d["X"][m & (d["subject"] == s)]
        b = im["X"][im["subject"] == s]
        assert a.shape == b.shape and np.allclose(a, b, atol=1e-3), f"kind mapping wrong for subject {s}"
    print(f"verified: imagined part == physionet.npz for {len(np.unique(im['subject']))} subjects")
    print(f"total {len(d['y'])} trials: imagined {m.sum()}, executed {(~m).sum()}; "
          f"tokens at 64/trial: {len(d['y'])*64/1e6:.2f}M")
    print("saved", data.save("physionet_all", d))
