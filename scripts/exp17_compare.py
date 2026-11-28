"""Compare two generator variants within one downstream run (per-subject means over seeds, k=10,
two-sided Wilcoxon signed-rank test).
  python scripts/exp17_compare.py exp17_dreyer.json                      # Exp 17: v3 (G(diff2)) vs v1 (G(diff))
  python scripts/exp17_compare.py exp18_dreyer.json "G(dadapt)"          # Exp 18: adapted vs unadapted v1
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from calibgen.config import RESULTS_DIR  # noqa: E402

NEW = sys.argv[2] if len(sys.argv) > 2 else "G(diff2)"
LABEL = {"G(diff2)": "v3 vs v1", "G(dadapt)": "adapted vs unadapted"}.get(NEW, f"{NEW} vs G(diff)")
R = json.loads((RESULTS_DIR / "gpt" / sys.argv[1]).read_text())["per_subject"]["10"]
for reg in ("B2", "B0"):
    new, old = f"{NEW}+{reg}", f"G(diff)+{reg}"
    subj = sorted(set(R[new]) & set(R[old]))
    d = np.array([np.mean(R[new][s]) - np.mean(R[old][s]) for s in subj])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    print(f"{sys.argv[1]}: {LABEL}, {reg}: {100 * d.mean():+.2f} points, "
          f"{(d > 0).sum()}/{(d < 0).sum()} better/worse, p={p:.4f} (n={len(subj)})")
