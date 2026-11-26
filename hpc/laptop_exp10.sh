#!/bin/bash
# Exp 10 (fix A): tokenizer with mu/beta band-power loss -> re-tokenize -> GPT small (every) -> downstream.
# Pre-registered in results/EXPERIMENT_LOG.md. Stops after the tokenizer step if the gate fails.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
echo "start $(date)"
for BW in 0.1 0.3; do
  TAG=t9; [ "$BW" = "0.3" ] && TAG=t10
  [ -f results/checkpoints/tokenizer_${TAG}.pt ] || $PY scripts/train_tokenizer.py --tag $TAG --groups g8 --n-q 4 \
      --spec-weight 0 --band-weight $BW > logs/tokenizer_${TAG}.log 2>&1
  grep "report" logs/tokenizer_${TAG}.log
done
BEST=$($PY - <<'EOF'
import json
r = {t: json.load(open(f"results/checkpoints/tokenizer_{t}_report.json"))["report"]["probe_acc_recon"] for t in ("t9", "t10")}
best = max(r, key=r.get)
print(best if r[best] >= 0.725 else "NONE")
EOF
)
echo "tokenizer gate (probe >= .725, t7 = .715): $BEST"
[ "$BEST" = "NONE" ] && { echo "gate failed - stop"; exit 0; }
DS="physionet_all+lee2019"
$PY scripts/tokenize_all.py --tag $BEST --extra lee2019 > logs/tokenize_${BEST}.log 2>&1
echo "tokenized $(date)"
CK=${DS}-${BEST}_small_f1.0_s0_every
[ -f results/checkpoints/gpt_${CK}.pt ] || $PY scripts/pretrain_gpt.py --tokens $BEST --dataset "$DS" \
    --size small --epochs 30 --cond every > logs/gpt_${DS}_${BEST}_small_every.log 2>&1
tail -2 logs/gpt_${DS}_${BEST}_small_every.log
echo "gpt done $(date)"
$PY scripts/exp9_downstream.py --tok $BEST --ckpt "$CK" --out exp10_downstream.json > results/gpt/exp10_log.txt 2>&1
grep -v subject results/gpt/exp10_log.txt | grep "k="
echo "finished $(date)"
