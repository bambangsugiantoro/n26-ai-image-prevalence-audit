#!/bin/bash
#SBATCH -p l40s
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 12:00:00
#SBATCH -o ./p3.log
ulimit -n $(ulimit -Hn)
V=/tmp/vp3_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir torch==2.7.0 torchvision==0.22.0 open_clip_torch pyarrow pillow numpy scikit-learn pandas || { echo PIP_FAIL; exit 1; }
cd .
python extract3.py 90 1.0 1 && python extract3.py 70 0.75 2 && python extract3.py 30 0.5 4 && python analyze3.py
