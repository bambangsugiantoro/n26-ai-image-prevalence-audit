#!/bin/bash
#SBATCH -p l40s
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 08:00:00
#SBATCH -o pl.log
cd ~/deepfake_prev
python3 -m venv /tmp/vl_$SLURM_JOB_ID && . /tmp/vl_$SLURM_JOB_ID/bin/activate && pip -q install numpy scikit-learn pandas || echo PIP_FAIL
for p in m1_ m2_ d1_; do echo START_$p $(date); PFX=$p python lofo.py; echo END_$p $(date); done
echo L_DONE
