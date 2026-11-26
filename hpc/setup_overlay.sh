#!/bin/bash
# One-time environment setup on NYU Torch, the way NYU recommends (Apptainer + ext3 overlay):
# installing straight into /scratch is extremely slow (many small files); the overlay is ONE file.
# Run on a COMPUTE node (not the login node):
#   srun --account=ACCOUNT --cpus-per-task=4 --mem=16GB --time=02:00:00 --pty /bin/bash
#   bash /scratch/$USER/calibgen/hpc/setup_overlay.sh
set -e
source /scratch/$USER/calibgen/hpc/paths.sh
cd /scratch/$USER
if [ ! -f "$OVL" ]; then
  echo "copying empty 15GB overlay..."
  cp -rp /share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz .
  gunzip overlay-15GB-500K.ext3.gz
  mv overlay-15GB-500K.ext3 "$OVL"
fi
echo "container image: $IMG"
apptainer exec --fakeroot --overlay "$OVL":rw "$IMG" /bin/bash -c '
set -e
if [ ! -d /ext3/miniforge3 ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p /ext3/miniforge3
fi
source /ext3/miniforge3/etc/profile.d/conda.sh
[ -d /ext3/env ] || conda create -y -p /ext3/env python=3.12
cat > /ext3/env.sh <<EOF
#!/bin/bash
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate /ext3/env
EOF
source /ext3/env.sh
pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
grep -v "^torch" /scratch/$USER/calibgen/requirements.txt > /tmp/req.txt
pip install --no-cache-dir -r /tmp/req.txt
python -c "import torch, moabb, sklearn; print(\"OK torch\", torch.__version__)"
'
echo "setup done. Submit with: sbatch --account=ACCOUNT hpc/gpt_job.sbatch"
