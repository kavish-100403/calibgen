#!/bin/bash
# Exp 12 (option C): classifier-feedback GPT fine-tuning -> downstream test on 15 held-out PhysioNet subjects.
# Upload exp12_hpc.tar.gz to /scratch/$USER/calibgen, then from that folder:
#   tar -xzf exp12_hpc.tar.gz && sbatch hpc/exp12_job.sbatch
#SBATCH --job-name=calibgen-exp12
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=5:00:00
#SBATCH --output=burst_%j.out
cd "$SLURM_SUBMIT_DIR"
source hpc/burst_env.sh
mkdir -p logs results/gpt
set -e
python scripts/exp12_feedback.py --gen-batch 200 > results/gpt/exp12_feedback_log.txt 2>&1
CK=$(grep FINAL_CKPT results/gpt/exp12_feedback_log.txt | awk '{print $2}')
echo "final checkpoint: $CK"
python scripts/exp9_downstream.py --ckpt "$CK" --no-plus --out exp12_downstream.json \
    > results/gpt/exp12_downstream_log.txt 2>&1
tail -n 12 results/gpt/exp12_downstream_log.txt
echo "all done $(date)"
