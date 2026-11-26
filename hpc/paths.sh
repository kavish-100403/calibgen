# Shared paths for the Torch scripts.
OVL=/scratch/$USER/calibgen_env.ext3
# CUDA base image from the NYU docs; if it is missing, take the newest cuda*.sif in /share/apps/images
IMG=/share/apps/images/cuda-13.3.1-ubuntu-26.04.sif
[ -f "$IMG" ] || IMG=$(ls /share/apps/images/cuda*.sif 2>/dev/null | sort -V | tail -1)
