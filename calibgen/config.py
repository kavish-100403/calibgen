"""Shared constants for CalibGen."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"

# The 22 BCI IV-2a channels (10-20 names). All exist in PhysioNet's 64-channel cap.
CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]

SFREQ = 128          # Hz after resampling
L_FREQ, H_FREQ = 4.0, 40.0
TMIN, TMAX = 0.0, 4.0  # seconds after cue
N_TIMES = int(SFREQ * (TMAX - TMIN))  # 512

CLASSES = ["left_hand", "right_hand"]  # label 0, 1
K_VALUES = [5, 10, 20]               # calibration trials per class
SEEDS = [0, 1, 2, 3, 4]
