"""Download BCI IV-2a (BNCI2014_001) and PhysioNet MI into ./data/raw via MOABB.

Usage: python scripts/download_data.py [--physionet-executed]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibgen.config import RAW_DIR  # noqa: E402

import mne  # noqa: E402
from moabb.utils import set_download_dir  # noqa: E402
from moabb.datasets import BNCI2014_001, PhysionetMI  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--physionet-executed", action="store_true",
                    help="also download executed-movement runs")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    set_download_dir(str(RAW_DIR))
    mne.set_log_level("WARNING")

    print("== BCI IV-2a (9 subjects)")
    ds = BNCI2014_001()
    for s in ds.subject_list:
        ds.data_path(s)
        print("  subject", s, "ok", flush=True)

    print("== PhysioNet MI (109 subjects)")
    pn = PhysionetMI(imagined=True, executed=args.physionet_executed)
    for s in pn.subject_list:
        try:
            pn.data_path(s)
            print("  subject", s, "ok", flush=True)
        except Exception as e:  # keep going; report failures
            print("  subject", s, "FAILED:", e, flush=True)


if __name__ == "__main__":
    main()
