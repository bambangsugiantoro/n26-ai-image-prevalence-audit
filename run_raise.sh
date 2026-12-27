#!/bin/bash
#SBATCH -p l40s
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 10:00:00
#SBATCH -o pra.log
cd ~/deepfake_prev
python3 -m venv /tmp/vr_$SLURM_JOB_ID && . /tmp/vr_$SLURM_JOB_ID/bin/activate && pip -q install torch==2.7.0 torchvision==0.22.0 open_clip_torch timm pillow numpy scikit-learn pandas scipy huggingface_hub rawpy || echo PIP_FAIL
mkdir -p data/raise
cat names.txt | xargs -P 8 -I{} sh -c 'f=data/raise/{}.NEF; [ -s $f ] || wget -q -T 60 -t 3 -O $f http://193.205.194.113/RAISE/NEF/{}.NEF'
find data/raise -size 0 -delete
N=$(ls data/raise/*.NEF 2>/dev/null | wc -l); echo N_IMG $N SIZE $(du -sh data/raise | cut -f1)
if [ "$N" -lt 900 ]; then echo DL_FAIL; exit 1; fi
for spec in "m1_ clip hf-hub:timm/vit_large_patch14_clip_224.openai" "m2_ clip hf-hub:laion/CLIP-ViT-B-16-laion2B-s34B-b88K" "d1_ dino x"; do
  read -r P K M <<< "$spec"; echo START_$P $(date)
  for q in "0 1.0 0" "90 1.0 1" "70 0.75 2" "50 0.5 3" "30 0.5 4"; do set -- $q; SRC=raise PFX=$P KIND=$K MODEL=$M python extract_s.py $1 $2 $3 2>&1 | grep -v -i warn; done
  SRC=raise PFX=$P python ctrl_s.py 2>&1 | grep -v -i warn; echo END_$P $(date)
done
echo RA_DONE
