#!/bin/bash
# Exp 17 (more training data for diffusion; pre-registered in results/EXPERIMENT_LOG.md). One chain of jobs:
#  (1) quality rule on each new dataset (within-subject CSP+LDA, median >= .60) -> results/gpt/exp17_quality.json
#  (2) build data/processed/diff_train_plus.npz from the passing datasets (400 trials/subject cap)
#  (3) train diffusion_v3: the v1 recipe (base 64, 60k steps, batch 128, lr 2e-4) on the bigger data
#  (4) DEV (15 held-out PhysioNet) and CONFIRM (Dreyer2023, 86 subjects): k=10, strength 0.35, guidance 1,
#      diffusion_v1 and diffusion_v3 in the SAME run (same starting trials, seeds and B2)
# CloudBurst stops jobs after 20-60 min, so every step resumes where it stopped and the job queues its own
# next round (max 15 rounds). From /scratch/$USER/calibgen:  sbatch hpc/exp17_job.sbatch
#SBATCH --job-name=calibgen-exp17
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=burst_%j.out
cd "$SLURM_SUBMIT_DIR"
source hpc/burst_env.sh
mkdir -p logs results/gpt results/checkpoints
R=results/gpt
[ -f $R/exp17.done ] && { echo "Exp 17 already complete"; exit 0; }
N=$(cat logs/exp17_round 2>/dev/null || echo 0); N=$((N + 1)); echo $N > logs/exp17_round
echo "=== round $N of max 15 (job $SLURM_JOB_ID) $(date)"
[ "$N" -lt 15 ] && sbatch --dependency=afterany:$SLURM_JOB_ID hpc/exp17_job.sbatch
set -e
[ -f results/checkpoints/diffusion_v1.pt ] || { echo "missing diffusion_v1.pt (Exp 15)"; exit 1; }

# (1) quality rule
[ -f $R/exp17_quality.txt ] || { python scripts/exp17_quality.py wang2026 guttmannflury2025 chang2025 \
    forenzo2023 > $R/exp17_quality.tmp 2>&1; mv $R/exp17_quality.tmp $R/exp17_quality.txt; }
grep -E "PASS|FAIL|skipped" $R/exp17_quality.txt
PASSED=$(tail -n 1 $R/exp17_quality.txt | sed 's/^PASS *//')
if [ -z "$PASSED" ]; then
  echo "no dataset passed the quality rule -> no retraining (pre-registered)"; touch $R/exp17.done; exit 0
fi

# (2) training data
[ -f data/processed/diff_train_plus.npz ] || python scripts/extend_diff_train.py $PASSED > $R/exp17_data_log.txt 2>&1
cat $R/exp17_data_log.txt

# (3) diffusion_v3 (resumable)
[ -f results/checkpoints/diffusion_v3.pt ] || python scripts/train_diffusion.py --data diff_train_plus \
    --name diffusion_v3 --base 64 --steps 60000 >> $R/exp17_train_log.txt 2>&1
grep -E "params|resumed|step 60000|saved" $R/exp17_train_log.txt | tail -n 4

# (4) downstream: v1 (G(diff)) and v3 (G(diff2)) in one run; results are saved per subject
COMMON="--no-plus --ks 10 --diff diffusion_v1 --diff2 diffusion_v3 --diff-strength 0.35 --diff-guidance 1"
[ -f $R/exp17_dev.done ] || { python scripts/exp9_downstream.py $COMMON --out exp17_dev.json \
    >> $R/exp17_dev_log.txt 2>&1; touch $R/exp17_dev.done; }
echo "DEV (15 held-out PhysioNet)"; grep "^k=10 " $R/exp17_dev_log.txt | grep -v subject | tail -n 7
python scripts/exp17_compare.py exp17_dev.json
python scripts/exp9_downstream.py --eval dreyer2023 $COMMON --out exp17_dreyer.json >> $R/exp17_dreyer_log.txt 2>&1
echo "CONFIRM (Dreyer2023, 86 subjects)"; grep "^k=10 " $R/exp17_dreyer_log.txt | grep -v subject | tail -n 7
python scripts/exp17_compare.py exp17_dreyer.json
touch $R/exp17.done
echo "all done $(date)"
