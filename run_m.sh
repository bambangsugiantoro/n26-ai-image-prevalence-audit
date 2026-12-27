#!/bin/bash
#SBATCH -p l40s
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 12:00:00
#SBATCH -o ./pm.log
ulimit -n $(ulimit -Hn)
V=/tmp/vm_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir torch==2.7.0 torchvision==0.22.0 open_clip_torch pyarrow pillow numpy scikit-learn pandas scipy || { echo PIP_FAIL; exit 1; }
cd .
for pair in "hf-hub:timm/vit_large_patch14_clip_224.openai m1_" "hf-hub:timm/vit_base_patch16_clip_224.laion2b m2_"; do
  set -- $pair; export MODEL=$1 PFX=$2
  echo START_$PFX $(date)
  python extract_m.py 0 1.0 0 && python extract_m.py 90 1.0 1 && python extract_m.py 70 0.75 2 && python extract_m.py 50 0.5 3 && python extract_m.py 30 0.5 4 && python analyze_m.py
  echo END_$PFX $(date)
done
