#!/bin/bash
# Exp 17 data: download + preprocess 5 extra MOABB left/right imagery datasets (public data; the GPU is idle,
# but the only partition requires one),
# then build data/processed/diff_train_plus.npz. Failures are logged per dataset/subject and skipped.
# From /scratch/$USER/calibgen:  tar -xzf exp17_dl.tar.gz && sbatch hpc/exp17_download.sbatch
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
for D in yang2025 wang2026 guttmannflury2025 chang2025 forenzo2023; do
  echo "=== $D $(date)"
  python scripts/preprocess_extra.py --dataset $D > logs/preprocess_$D.log 2>&1 || echo "$D FAILED (see logs/preprocess_$D.log)"
  tail -n 1 logs/preprocess_$D.log
  grep -c FAILED logs/preprocess_$D.log | sed "s/^/  failed subjects: /"
done
python scripts/extend_diff_train.py yang2025 wang2026 guttmannflury2025 chang2025 forenzo2023
du -sh data/raw
echo "all done $(date)"
