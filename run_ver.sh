#!/bin/bash
#SBATCH -p l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o ./ver.log
V=/tmp/vf_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir torch==2.7.0 torchvision==0.22.0 open_clip_torch timm pillow numpy scikit-learn pandas scipy huggingface_hub rawpy
python3 --version; nvidia-smi --query-gpu=name,driver_version --format=csv; pip freeze
