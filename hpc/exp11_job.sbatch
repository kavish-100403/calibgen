#!/bin/bash
# Exp 11 (option D): download + preprocess Dreyer2023 (87 subjects, evaluation only), then the Exp 9
# downstream test on all of them. From /scratch/$USER/calibgen:
#   tar -xzf exp11_hpc.tar.gz && sbatch hpc/exp11_job.sbatch
#SBATCH --job-name=calibgen-exp11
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
python scripts/preprocess_extra.py --dataset dreyer2023 > logs/preprocess_dreyer2023.log 2>&1
tail -n 2 logs/preprocess_dreyer2023.log
python scripts/exp9_downstream.py --eval dreyer2023 --no-plus --ks 10 5 --out exp11_downstream.json \
    > results/gpt/exp11_log.txt 2>&1
grep -v subject results/gpt/exp11_log.txt | tail -n 12
echo "all done $(date)"
