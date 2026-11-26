#!/bin/bash
# Exp 7 on NYU CloudBurst (A100): GPT pre-trained on PhysioNet + OpenBMI tokens (t7 tokenizer, fixed),
# label at every position, sizes small/medium/large -> margin fine-tune -> downstream test
# (B2 vs G+B2 on the 15 held-out PhysioNet subjects, w = 0 and 0.5). Usage: bash hpc/burst_pipeline.sh [sizes...]
set -e
cd "$(dirname "$0")/.."
source hpc/burst_env.sh
mkdir -p logs results/gpt results/checkpoints
nvidia-smi
DS="physionet_all+lee2019"
for SIZE in ${@:-small medium large}; do
  CK=${DS}-t7_${SIZE}_f1.0_s0_every
  echo "=== $SIZE $(date)"
  [ -f results/checkpoints/gpt_${CK}.pt ] || python scripts/pretrain_gpt.py --tokens t7 --dataset "$DS" \
      --size $SIZE --epochs 30 --cond every --batch-size 32 > logs/gpt_${DS}_${SIZE}_every.log 2>&1
  [ -f results/checkpoints/gpt_${CK}_margin0.05.pt ] || python scripts/finetune_gpt_margin.py --init "$CK" \
      --dataset "$DS" --size $SIZE > logs/gpt_margin_${DS}_${SIZE}_every.log 2>&1
  python scripts/exp6_downstream.py --size $SIZE --out exp7_downstream_${SIZE}.json \
      --gpt "openbmi-${SIZE} w=0|${CK}_margin0.05|0" --gpt "openbmi-${SIZE} w=0.5|${CK}_margin0.05|0.5" \
      > results/gpt/exp7_${SIZE}_log.txt 2>&1
  tail -6 results/gpt/exp7_${SIZE}_log.txt
done
echo "finished $(date)"
