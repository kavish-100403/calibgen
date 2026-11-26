#!/bin/bash
# Runs INSIDE the container (called by gpt_job.sbatch). Arg 1 = GPT size (medium | large).
set -e
SIZE=$1
cd /scratch/$USER/calibgen
nvidia-smi
CK=physionet_all-t7_${SIZE}_f1.0_s0_every

# 1) pre-train (same settings as the laptop run, bigger model; batch 32 fits on HPC GPUs)
python scripts/pretrain_gpt.py --tokens t7 --dataset physionet_all --size $SIZE --epochs 30 --cond every \
    --batch-size 32 > logs/gpt_all_t7_${SIZE}_every.log 2>&1
# 2) same margin fine-tune as the small model
python scripts/finetune_gpt_margin.py --init $CK --size $SIZE > logs/gpt_margin_t7_${SIZE}_every.log 2>&1
# 3) downstream test on the 15 held-out PhysioNet subjects (B2 vs G+B2), w = 0 and 0.5
python scripts/exp6_downstream.py --size $SIZE --out exp6_downstream_${SIZE}.json \
    --gpt "every-${SIZE} w=0|${CK}_margin0.05|0" --gpt "every-${SIZE} w=0.5|${CK}_margin0.05|0.5" \
    > results/gpt/exp6_${SIZE}_log.txt 2>&1
echo finished
