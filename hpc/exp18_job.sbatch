#!/bin/bash
# Exp 18 (per-user adaptation of the diffusion model; pre-registered in results/EXPERIMENT_LOG.md):
#  (1) DEV (15 held-out PhysioNet), k=10, diffusion_v1, strength 0.35, guidance 1, adaptation steps {50, 200}
#  (2) choose the step count with the largest mean G(dadapt)+B2 - G(diff)+B2 (tie -> 50)
#  (3) CONFIRM on Dreyer2023 (86 subjects); primary = G(dadapt)+B2 vs G(diff)+B2 (same run)
# Every step resumes where it stopped and the job queues its own next round (max 15).
# From /scratch/$USER/calibgen:  tar -xzf exp18_hpc.tar.gz && sbatch hpc/exp18_job.sbatch
#SBATCH --job-name=calibgen-exp18
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=burst_%j.out
cd "$SLURM_SUBMIT_DIR"
source hpc/burst_env.sh
mkdir -p logs results/gpt
R=results/gpt
[ -f $R/exp18.done ] && { echo "Exp 18 already complete"; exit 0; }
N=$(cat logs/exp18_round 2>/dev/null || echo 0); N=$((N + 1)); echo $N > logs/exp18_round
echo "=== round $N of max 15 (job $SLURM_JOB_ID) $(date)"
[ "$N" -lt 15 ] && sbatch --dependency=afterany:$SLURM_JOB_ID hpc/exp18_job.sbatch
set -e
[ -f results/checkpoints/diffusion_v1.pt ] || { echo "missing diffusion_v1.pt (Exp 15)"; exit 1; }
COMMON="--no-plus --ks 10 --diff diffusion_v1 --diff-strength 0.35 --diff-guidance 1"

for S in 50 200; do
  F=exp18_dev_a$S
  [ -f $R/$F.done ] || { python scripts/exp9_downstream.py $COMMON --diff-adapt-steps $S --out $F.json \
      >> $R/${F}_log.txt 2>&1; touch $R/$F.done; }
  echo "DEV adapt steps=$S"; grep "^k=10 G(d" $R/${F}_log.txt | grep -v subject | tail -n 4
  python scripts/exp17_compare.py $F.json "G(dadapt)"
  grep "diff-adapt-loss" $R/${F}_log.txt | tail -n 2
done
BEST=$(python -c "
import json, numpy as np
def gain(s):
    R = json.load(open(f'results/gpt/exp18_dev_a{s}.json'))['per_subject']['10']
    return np.mean([np.mean(R['G(dadapt)+B2'][k]) - np.mean(R['G(diff)+B2'][k]) for k in R['G(diff)+B2']])
g = {s: gain(s) for s in (50, 200)}
print(g, file=__import__('sys').stderr)
print(200 if g[200] > g[50] else 50)")
echo "CHOSEN adapt steps=$BEST"
python scripts/exp9_downstream.py --eval dreyer2023 $COMMON --diff-adapt-steps $BEST --out exp18_dreyer.json \
    >> $R/exp18_dreyer_log.txt 2>&1
echo "CONFIRM (Dreyer2023, 86 subjects, adapt steps=$BEST)"
grep "^k=10 " $R/exp18_dreyer_log.txt | grep -v subject | tail -n 9
python scripts/exp17_compare.py exp18_dreyer.json "G(dadapt)"
touch $R/exp18.done
echo "all done $(date)"
