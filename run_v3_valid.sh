#!/bin/bash
#SBATCH -p l40s
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 03:00:00
#SBATCH -o ./v3_valid.log
V=/tmp/v3v_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir numpy scikit-learn pandas scipy || { echo PIP_FAIL; exit 1; }
cd ~/deepfake_prev_n26_v3
for p in m1_ m3_; do PFX=$p python v3_valid.py > v3_valid_$p.log 2>&1 & done; wait
echo ALL_VALID_DONE
