#!/bin/bash
# One-time Python setup on CloudBurst (run in the Jupyter terminal, from the project folder):
#   bash hpc/burst_setup.sh
# Creates a venv next to the project with the laptop's package versions; writes hpc/burst_env.sh.
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=$(command -v python3.12 || command -v python3)
echo "using $PY ($($PY --version))"
if ! $PY -c 'import sys; assert sys.version_info >= (3, 10)'; then
  echo "python too old; installing Miniforge into $ROOT/../miniforge3"
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p "$ROOT/../miniforge3"
  "$ROOT/../miniforge3/bin/conda" create -y -p "$ROOT/../py312" python=3.12
  PY="$ROOT/../py312/bin/python"
fi
$PY -m venv "$ROOT/../calibgen_venv"
source "$ROOT/../calibgen_venv/bin/activate"
pip install --upgrade pip -q
pip install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
grep -v '^torch' requirements.txt > /tmp/req_$USER.txt
pip install -q -r /tmp/req_$USER.txt
echo "source $ROOT/../calibgen_venv/bin/activate" > hpc/burst_env.sh
python -c "import torch; print('torch', torch.__version__, 'GPU:', torch.cuda.is_available() and torch.cuda.get_device_name(0))"
echo "setup done"
