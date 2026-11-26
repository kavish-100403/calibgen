#!/bin/bash
# 2-GPU version (partition c24m170-a100-2). Submit from the project folder:  sbatch hpc/burst_job2.sbatch
# GPU 0 trains the large GPT; GPU 1 trains medium (small already done on the laptop). Each size writes its own files, so they don't clash.
#SBATCH --job-name=calibgen-exp7
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=10:00:00
#SBATCH --output=burst_%j.out
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 bash hpc/burst_pipeline.sh large > logs/burst_gpu0_large.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 bash hpc/burst_pipeline.sh medium > logs/burst_gpu1_medium.out 2>&1 &
wait
echo "all done $(date)"
