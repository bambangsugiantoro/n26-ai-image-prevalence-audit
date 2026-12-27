#!/bin/bash
#SBATCH -p l40s
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 08:00:00
#SBATCH -o ./pf.log
ulimit -n $(ulimit -Hn)
V=/tmp/vf_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir torch==2.7.0 torchvision==0.22.0 open_clip_torch timm pillow numpy scikit-learn pandas scipy huggingface_hub || { echo PIP_FAIL; exit 1; }
cd .
mkdir -p data/f30k
if [ ! -f data/f30k/.done ]; then
 python -c "from huggingface_hub import hf_hub_download as h;print(h('nlphuji/flickr30k','flickr30k-images.zip',repo_type='dataset',local_dir='data/f30k_zip'))" || { echo DL_FAIL; exit 1; }
 python -c "import zipfile;zipfile.ZipFile('data/f30k_zip/flickr30k-images.zip').extractall('data/f30k')" && touch data/f30k/.done
fi
echo N_IMG $(find data/f30k -name '*.jpg' | wc -l)
for spec in "m1_ clip hf-hub:timm/vit_large_patch14_clip_224.openai" "m2_ clip hf-hub:laion/CLIP-ViT-B-16-laion2B-s34B-b88K" "d1_ dino x"; do
 set -- $spec; export PFX=$1 KIND=$2 MODEL=$3
 echo START_$PFX $(date)
 python extract_f.py 0 1.0 0 && python extract_f.py 90 1.0 1 && python extract_f.py 70 0.75 2 && python extract_f.py 50 0.5 3 && python extract_f.py 30 0.5 4 && python ctrl_f.py
 echo END_$PFX $(date)
done
