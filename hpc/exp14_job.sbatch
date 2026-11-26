#!/bin/bash
# Exp 14 (subject-adapted generator, pre-registered in results/EXPERIMENT_LOG.md). One job:
#  (1) DEV on the 15 held-out PhysioNet subjects, k=10: adapt-steps 50 and 200 (lr 1e-4, batch 8)
#  (2) pick the steps with the larger mean G(adapt)+B2 - B2 (pre-registered rule)
#  (3) CONFIRM on Dreyer2023 (86 subjects), k=10 with the chosen steps; primary = G(adapt)+B2 vs B2.
# From /scratch/$USER/calibgen:  tar -xzf exp14_hpc.tar.gz && sbatch hpc/exp14_job.sbatch
#SBATCH --job-name=calibgen-exp14
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --output=burst_%j.out
cd "$SLURM_SUBMIT_DIR"
source hpc/burst_env.sh
mkdir -p logs results/gpt
set -e
for S in 50 200; do
  python scripts/exp9_downstream.py --no-plus --ks 10 --adapt-steps $S --out exp14_dev_s$S.json \
      > results/gpt/exp14_dev_s${S}_log.txt 2>&1
  echo "DEV steps=$S"; grep -v subject results/gpt/exp14_dev_s${S}_log.txt | grep "k=10" | tail -n 7
done
BEST=$(python -c "
import json
d={s: json.load(open(f'results/gpt/exp14_dev_s{s}.json'))['summary']['k=10 G(adapt)+B2']['diff'] for s in (50, 200)}
print(max(d, key=d.get))")
echo "CHOSEN adapt-steps = $BEST"
python scripts/exp9_downstream.py --eval dreyer2023 --no-plus --ks 10 --adapt-steps $BEST \
    --out exp14_dreyer.json > results/gpt/exp14_dreyer_log.txt 2>&1
echo "CONFIRM (Dreyer2023, k=10, steps=$BEST)"; grep -v subject results/gpt/exp14_dreyer_log.txt | tail -n 8
echo "all done $(date)"
