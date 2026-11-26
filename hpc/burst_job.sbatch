#!/bin/bash
# Submit from the project folder on CloudBurst:  sbatch hpc/burst_job.sbatch
#SBATCH --job-name=calibgen-exp7
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --output=burst_%j.out
cd "$SLURM_SUBMIT_DIR"
bash hpc/burst_pipeline.sh medium large
