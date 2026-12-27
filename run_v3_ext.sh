#!/bin/bash
#SBATCH -p l40s
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 12:00:00
#SBATCH -o ./v3_ext.log
ulimit -n $(ulimit -Hn)
V=/tmp/v3e_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir torch==2.7.0 torchvision==0.22.0 open_clip_torch timm pyarrow pillow numpy scikit-learn pandas scipy || { echo PIP_FAIL; exit 1; }
cd ~/deepfake_prev_n26_v3
for spec in "m3_ clip hf-hub:timm/vit_base_patch32_clip_224.openai" "c1_ timm convnext_tiny.in12k_ft_in1k"; do
 set -- $spec; export PFX=$1 KIND=$2 MODEL=$3
 echo START_$PFX $(date); python v3_extract.py; echo END_$PFX $(date)
done
echo ALL_EXT_DONE
