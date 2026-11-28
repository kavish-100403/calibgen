"""Exp 17 primary comparison: diffusion_v3 (bigger training data) vs diffusion_v1 within one run.
Per-subject means over seeds, two-sided Wilcoxon signed-rank test, k=10.
  python scripts/exp17_compare.py exp17_dreyer.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from calibgen.config import RESULTS_DIR  # noqa: E402

R = json.loads((RESULTS_DIR / "gpt" / sys.argv[1]).read_text())["per_subject"]["10"]
for new, old in (("G(diff2)+B2", "G(diff)+B2"), ("G(diff2)+B0", "G(diff)+B0")):
    subj = sorted(set(R[new]) & set(R[old]))
    d = np.array([np.mean(R[new][s]) - np.mean(R[old][s]) for s in subj])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    print(f"{sys.argv[1]}: v3 vs v1, {new[-2:]}: {100 * d.mean():+.2f} points, "
          f"{(d > 0).sum()}/{(d < 0).sum()} better/worse, p={p:.4f} (n={len(subj)})")
