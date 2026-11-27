#!/bin/bash
# Exp 17 data: download + preprocess 5 extra MOABB left/right imagery datasets (public data; the GPU is idle,
# but the only partition requires one), then build data/processed/diff_train_plus.npz.
# CloudBurst kills jobs after ~20-60 min, so everything here survives a cancellation: just resubmit.
#  - per-subject files: finished subjects are kept, rejected ones (channels/amplitude) are not retried
#  - order: three small datasets, Yang2025, then Wang2026 (largest number of subject files)
#  - Yang2025 is ONE 65.6 GB file: fetched with `wget -c`, which resumes a partial download on resubmit,
#    into the path MOABB expects (MOABB checks the file's hash before using it)
# From /scratch/$USER/calibgen:  sbatch hpc/exp17_download.sbatch   (it resubmits itself, up to 20 rounds)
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
# self-resubmission: queue the next round now (it starts when this one ends, killed or not); max 20 rounds
if [ -f data/processed/diff_train_plus.npz ]; then echo "already complete"; exit 0; fi
N=$(cat logs/dl_round 2>/dev/null || echo 0); N=$((N + 1)); echo $N > logs/dl_round
echo "=== round $N of max 20 (job $SLURM_JOB_ID)"
if [ "$N" -lt 20 ]; then
  sbatch --dependency=afterany:$SLURM_JOB_ID hpc/exp17_download.sbatch
fi
for D in guttmannflury2025 chang2025 forenzo2023; do
  [ -f data/processed/$D.npz ] && { echo "=== $D already done"; continue; }
  echo "=== $D $(date)"
  python scripts/preprocess_extra.py --dataset $D >> logs/preprocess_$D.log 2>&1 || echo "$D FAILED (see logs/preprocess_$D.log)"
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
# Wang2026 last: 39 large subjects, ~6 per round
for D in wang2026; do
  [ -f data/processed/$D.npz ] && { echo "=== $D already done"; continue; }
  echo "=== $D $(date)"
  python scripts/preprocess_extra.py --dataset $D >> logs/preprocess_$D.log 2>&1 || echo "$D FAILED (see logs/preprocess_$D.log)"
  tail -n 1 logs/preprocess_$D.log
done
python scripts/extend_diff_train.py wang2026 guttmannflury2025 chang2025 forenzo2023 yang2025
du -sh data/raw
echo "all done $(date)"
