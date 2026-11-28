#!/bin/bash
# Exp 19 (diffusion at very low calibration; pre-registered in results/EXPERIMENT_LOG.md):
#  CONFIRM on Dreyer2023 (86 subjects), diffusion_v1, strength 0.35, guidance 1, k = 2 (primary), 3, 5
#  primary = G(diff)+B2 vs B2 at k=2 (same run). No training; evaluation only.
#  (b) B2/B0 at k = 10..40 (no generation) -> calibration trials saved (scripts/exp19_trials_saved.py)
# The run resumes where it stopped and the job queues its own next round (max 15).
# From /scratch/$USER/calibgen:  tar -xzf exp19_hpc.tar.gz && sbatch hpc/exp19_job.sbatch
#SBATCH --job-name=calibgen-exp19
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
[ -f $R/exp19.done ] && { echo "Exp 19 already complete"; exit 0; }
N=$(cat logs/exp19_round 2>/dev/null || echo 0); N=$((N + 1)); echo $N > logs/exp19_round
echo "=== round $N of max 15 (job $SLURM_JOB_ID) $(date)"
[ "$N" -lt 15 ] && sbatch --dependency=afterany:$SLURM_JOB_ID hpc/exp19_job.sbatch
set -e
[ -f results/checkpoints/diffusion_v1.pt ] || { echo "missing diffusion_v1.pt (Exp 15)"; exit 1; }
[ -f $R/exp19_dreyer.done ] || { python scripts/exp9_downstream.py --eval dreyer2023 --no-plus --ks 2 3 5 \
    --diff diffusion_v1 --diff-strength 0.35 --diff-guidance 1 --out exp19_dreyer.json \
    >> $R/exp19_dreyer_log.txt 2>&1; touch $R/exp19_dreyer.done; }
echo "CONFIRM (Dreyer2023, 86 subjects, k = 2, 3, 5)"
grep -E "^k=[235] " $R/exp19_dreyer_log.txt | grep -v subject | tail -n 21
# (b) reference curves for the trials-saved analysis: B2 and B0 only, more calibration trials
python scripts/exp9_downstream.py --eval dreyer2023 --no-plus --baselines-only --ks 10 15 20 30 40 \
    --out exp19_baselines.json >> $R/exp19_baselines_log.txt 2>&1
echo "BASELINES (Dreyer2023, k = 10, 15, 20, 30, 40)"
grep -E "^k=[0-9]+ +B" $R/exp19_baselines_log.txt | grep -v subject | tail -n 10
python scripts/exp19_trials_saved.py
touch $R/exp19.done
echo "all done $(date)"
