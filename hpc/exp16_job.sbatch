#!/bin/bash
# Exp 16 (diffusion follow-up, pre-registered in results/EXPERIMENT_LOG.md). One job:
#  (1) train diffusion_v2 (base 128, 26.5M params, 80k steps) on data/processed/diff_train.npz
#  (2) DEV on 15 held-out PhysioNet subjects, k=10: {diffusion_v1, diffusion_v2} x strength {0.2, 0.35}, guidance 1
#  (3) pick the setting with the largest mean G(diff)+B2 - B2 (pre-registered rule)
#  (4) CONFIRM on Dreyer2023 (86 subjects), k=10; primary = G(diff)+B2 vs B2.
# From /scratch/$USER/calibgen:  tar -xzf exp16_hpc.tar.gz && sbatch hpc/exp16_job.sbatch
#SBATCH --job-name=calibgen-exp16
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=14:00:00
#SBATCH --output=burst_%j.out
cd "$SLURM_SUBMIT_DIR"
source hpc/burst_env.sh
mkdir -p logs results/gpt results/checkpoints
set -e
[ -f results/checkpoints/diffusion_v1.pt ] || { echo "missing diffusion_v1.pt (Exp 15)"; exit 1; }
[ -f results/checkpoints/diffusion_v2.pt ] || python scripts/train_diffusion.py --base 128 --steps 80000 \
    --name diffusion_v2 > results/gpt/exp16_train_log.txt 2>&1
tail -n 3 results/gpt/exp16_train_log.txt 2>/dev/null || true
for M in v1 v2; do for S in 0.2 0.35; do
  F=exp16_dev_${M}_s${S}
  [ -f results/gpt/$F.done ] || { python scripts/exp9_downstream.py --no-plus --ks 10 --diff diffusion_$M \
      --diff-strength $S --diff-guidance 1 --out $F.json > results/gpt/${F}_log.txt 2>&1; touch results/gpt/$F.done; }
  echo "DEV model=$M strength=$S"; grep "k=10 G(diff)" results/gpt/${F}_log.txt | tail -n 2
done; done
BEST=$(python -c "
import json
c=[(m,s) for m in ('v1','v2') for s in ('0.2','0.35')]
d={x: json.load(open(f'results/gpt/exp16_dev_{x[0]}_s{x[1]}.json'))['summary']['k=10 G(diff)+B2']['diff'] for x in c}
for x in c: print(x, round(d[x], 5), file=__import__('sys').stderr)
b=max(d, key=d.get); print(b[0], b[1])")
set -- $BEST
echo "CHOSEN model=$1 strength=$2"
python scripts/exp9_downstream.py --eval dreyer2023 --no-plus --ks 10 --diff diffusion_$1 \
    --diff-strength $2 --diff-guidance 1 --out exp16_dreyer.json > results/gpt/exp16_dreyer_log.txt 2>&1
echo "CONFIRM (Dreyer2023, k=10, model=$1, strength=$2)"; grep -v subject results/gpt/exp16_dreyer_log.txt | tail -n 8
echo "all done $(date)"
