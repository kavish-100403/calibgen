#!/bin/bash
# Exp 7, small size, on the laptop (GTX 1650) while CloudBurst has no free A100s.
# Same settings as the PhysioNet-only "every" GPT (30 epochs, batch 16), only the data changes.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
DS="physionet_all+lee2019"; SIZE=small
CK=${DS}-t7_${SIZE}_f1.0_s0_every
echo "start $(date)"
[ -f results/checkpoints/gpt_${CK}.pt ] || $PY scripts/pretrain_gpt.py --tokens t7 --dataset "$DS" \
    --size $SIZE --epochs 30 --cond every > logs/gpt_${DS}_${SIZE}_every.log 2>&1
echo "pretrain done $(date)"
[ -f results/checkpoints/gpt_${CK}_margin0.05.pt ] || $PY scripts/finetune_gpt_margin.py --init "$CK" \
    --dataset "$DS" --size $SIZE > logs/gpt_margin_${DS}_${SIZE}_every.log 2>&1
echo "margin done $(date)"
$PY scripts/exp6_downstream.py --size $SIZE --out exp7_downstream_${SIZE}.json \
    --gpt "openbmi-${SIZE} w=0|${CK}_margin0.05|0" --gpt "openbmi-${SIZE} w=0.5|${CK}_margin0.05|0.5" \
    > results/gpt/exp7_${SIZE}_log.txt 2>&1
tail -8 results/gpt/exp7_${SIZE}_log.txt
echo "finished $(date)"
