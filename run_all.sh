#!/bin/bash
#SBATCH -p l40s
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 12:00:00
#SBATCH -o ./extract.log
ulimit -n $(ulimit -Hn)
V=/tmp/vt_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir torch==2.7.0 torchvision==0.22.0 open_clip_torch pyarrow pillow numpy scikit-learn pandas || { echo PIP_FAIL; exit 1; }
python -c 'import torch;print(torch.__version__,torch.cuda.is_available())'
cd .
python extract.py
