#!/bin/bash
#SBATCH -p l40s
#SBATCH -c 16
#SBATCH --mem=100G
#SBATCH -t 02:00:00
#SBATCH -o pg.log
cd ~/deepfake_prev
python3 -m venv /tmp/vg_$SLURM_JOB_ID && . /tmp/vg_$SLURM_JOB_ID/bin/activate && pip -q install numpy scikit-learn pandas || echo PIP_FAIL
for p in m1_ m2_ d1_; do echo START_$p; PFX=$p python ctrl_g.py; done
echo G_DONE
