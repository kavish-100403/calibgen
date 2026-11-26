#!/bin/bash
# Run on the LAPTOP (Git Bash) from the project folder:  bash hpc/pack.sh
# Makes calibgen_hpc.tar.gz: code + PhysioNet data + t7 tokens (PhysioNet and PhysioNet+OpenBMI)
# + needed checkpoints. IV-2a is deliberately NOT included: the Day-2 test stays on the laptop.
set -e
tar -czf calibgen_hpc.tar.gz \
  calibgen scripts hpc tests requirements.txt \
  data/processed/physionet.npz data/processed/physionet_all_tokens_t7.npz \
  "data/processed/physionet_all+lee2019_tokens_t7.npz" \
  results/checkpoints/eegnet_physionet_seed0.pt results/checkpoints/eegnet_physionet_seed1.pt \
  results/checkpoints/eegnet_physionet_seed2.pt \
  results/checkpoints/tokenizer_t7.pt results/checkpoints/tokenizer_t7_report.json \
  results/checkpoints/gpt_physionet_all-t7_small_f1.0_s0_every_margin0.05.pt
ls -lh calibgen_hpc.tar.gz
