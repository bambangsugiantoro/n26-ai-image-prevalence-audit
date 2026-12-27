#!/bin/bash
#SBATCH -p l40s
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 04:00:00
#SBATCH -o ctrl_raise.log
cd ~/deepfake_prev_n26_v2
python3 -m venv /tmp/n26v2_$SLURM_JOB_ID && . /tmp/n26v2_$SLURM_JOB_ID/bin/activate && pip -q install torch==2.7.0 torchvision==0.22.0 open_clip_torch timm pillow numpy scikit-learn pandas scipy rawpy || echo PIP_FAIL
for spec in "m1_ clip hf-hub:timm/vit_large_patch14_clip_224.openai" "m2_ clip hf-hub:laion/CLIP-ViT-B-16-laion2B-s34B-b88K" "d1_ dino x"; do
  read -r P K M <<< "$spec"; echo START_$P $(date)
  PFX=$P KIND=$K MODEL=$M python n26v2_extract_ctrl.py 2>&1 | grep -v -i warn
  PFX=$P python n26v2_ctrl_fpr.py 2>&1 | grep -v -i warn
  echo END_$P $(date)
done
echo CTRL_RAISE_DONE
