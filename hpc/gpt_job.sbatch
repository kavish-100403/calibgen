#!/bin/bash
# Larger GPT with the class label at every position, judged DOWNSTREAM (G+B2 vs B2).
#   sbatch --account=<ACCOUNT> hpc/gpt_job.sbatch                          (default: medium)
#   sbatch --account=<ACCOUNT> --export=ALL,SIZE=large hpc/gpt_job.sbatch
# <ACCOUNT> = output of `my_slurm_accounts` on Torch (looks like torch_pr_XXX_XXXXX).
#SBATCH --job-name=calibgen-gpt
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/hpc_%x_%j.out

set -e
SIZE=${SIZE:-medium}
cd /scratch/$USER/calibgen
source hpc/paths.sh
module purge
apptainer exec --nv --overlay "$OVL":ro "$IMG" /bin/bash -c "source /ext3/env.sh; bash hpc/pipeline.sh $SIZE"
