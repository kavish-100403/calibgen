#!/bin/bash
# Exp 15 (diffusion generator, pre-registered in results/EXPERIMENT_LOG.md). One job:
#  (1) train calibgen/diffusion.py on data/processed/diff_train.npz (60k steps, batch 128)
#  (2) DEV on the 15 held-out PhysioNet subjects, k=10: SDEdit strength {0.5, 0.8} x guidance {1, 2}
#  (3) pick the config with the largest mean G(diff)+B2 - B2 (pre-registered rule)
#  (4) CONFIRM on Dreyer2023 (86 subjects), k=10; primary = G(diff)+B2 vs B2.
# Needs data/processed/diff_train.npz uploaded. From /scratch/$USER/calibgen:
#   tar -xzf exp15_hpc.tar.gz && sbatch hpc/exp15_job.sbatch
#SBATCH --job-name=calibgen-exp15
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=burst_%j.out
cd "$SLURM_SUBMIT_DIR"
source hpc/burst_env.sh
mkdir -p logs results/gpt results/checkpoints
set -e
[ -f results/checkpoints/diffusion_v1.pt ] || python scripts/train_diffusion.py --steps 60000 > results/gpt/exp15_train_log.txt 2>&1
tail -n 4 results/gpt/exp15_train_log.txt 2>/dev/null || true
for S in 0.5 0.8; do for W in 1 2; do
  F=exp15_dev_s${S}_w${W}
  [ -f results/gpt/$F.done ] || { python scripts/exp9_downstream.py --no-plus --ks 10 --diff diffusion_v1 \
      --diff-strength $S --diff-guidance $W --out $F.json > results/gpt/${F}_log.txt 2>&1; touch results/gpt/$F.done; }
  echo "DEV strength=$S guidance=$W"; grep "k=10 G(diff)" results/gpt/${F}_log.txt | tail -n 2
done; done
BEST=$(python -c "
import json
c=[(s,w) for s in ('0.5','0.8') for w in ('1','2')]
d={x: json.load(open(f'results/gpt/exp15_dev_s{x[0]}_w{x[1]}.json'))['summary']['k=10 G(diff)+B2']['diff'] for x in c}
b=max(d, key=d.get); print(b[0], b[1])")
set -- $BEST
echo "CHOSEN strength=$1 guidance=$2"
python scripts/exp9_downstream.py --eval dreyer2023 --no-plus --ks 10 --diff diffusion_v1 \
    --diff-strength $1 --diff-guidance $2 --out exp15_dreyer.json > results/gpt/exp15_dreyer_log.txt 2>&1
echo "CONFIRM (Dreyer2023, k=10, strength=$1, guidance=$2)"; grep -v subject results/gpt/exp15_dreyer_log.txt | tail -n 8
echo "all done $(date)"
