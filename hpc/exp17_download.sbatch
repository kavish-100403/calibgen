#!/bin/bash
# Exp 17 data: download + preprocess 5 extra MOABB left/right imagery datasets (public data; the GPU is idle,
# but the only partition requires one), then build data/processed/diff_train_plus.npz.
# CloudBurst kills jobs after ~20-60 min, so everything here survives a cancellation: just resubmit.
#  - the four smaller datasets come first (per-subject files; finished subjects are kept)
#  - Yang2025 is ONE 65.6 GB file: fetched with `wget -c`, which resumes a partial download on resubmit,
#    into the path MOABB expects (MOABB checks the file's hash before using it)
# From /scratch/$USER/calibgen:  sbatch hpc/exp17_download.sbatch   (repeat until "all done")
#SBATCH --job-name=calibgen-dl
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=burst_%j.out
cd "$SLURM_SUBMIT_DIR"
source hpc/burst_env.sh
mkdir -p logs data/raw data/processed
for D in wang2026 guttmannflury2025 chang2025 forenzo2023; do
  [ -f data/processed/$D.npz ] && { echo "=== $D already done"; continue; }
  echo "=== $D $(date)"
  python scripts/preprocess_extra.py --dataset $D > logs/preprocess_$D.log 2>&1 || echo "$D FAILED (see logs/preprocess_$D.log)"
  tail -n 1 logs/preprocess_$D.log
done
if [ ! -f data/processed/yang2025.npz ]; then
  Y=data/raw/MNE-yang2025-data/MNE-yang2025-data/files
  mkdir -p $Y
  echo "=== yang2025 download (resumable) $(date)"
  wget -c -q --show-progress --progress=dot:giga -O $Y/51001884 https://ndownloader.figshare.com/files/51001884 \
    && python scripts/preprocess_extra.py --dataset yang2025 > logs/preprocess_yang2025.log 2>&1
  tail -n 1 logs/preprocess_yang2025.log 2>/dev/null
fi
python scripts/extend_diff_train.py wang2026 guttmannflury2025 chang2025 forenzo2023 yang2025
du -sh data/raw
echo "all done $(date)"
