#!/bin/bash
# Exp 13 (very low calibration, k=2 primary, k=3): Dreyer2023 Exp 9
# downstream test. Preprocessing is skipped if data/processed/dreyer2023.npz exists. From /scratch/$USER/calibgen:
#   tar -xzf exp13_hpc.tar.gz && sbatch hpc/exp13_job.sbatch
#SBATCH --job-name=calibgen-exp13
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=6:00:00
#SBATCH --output=burst_%j.out
cd "$SLURM_SUBMIT_DIR"
source hpc/burst_env.sh
mkdir -p logs results/gpt data/raw data/processed
set -e
[ -f data/processed/dreyer2023.npz ] || python scripts/preprocess_extra.py --dataset dreyer2023 > logs/preprocess_dreyer2023.log 2>&1
tail -n 2 logs/preprocess_dreyer2023.log 2>/dev/null || true
python scripts/exp9_downstream.py --eval dreyer2023 --no-plus --ks 2 3 --out exp13_downstream.json \
    > results/gpt/exp13_log.txt 2>&1
grep -v subject results/gpt/exp13_log.txt | tail -n 12
echo "all done $(date)"
