#!/bin/bash
#SBATCH -p l40s
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 03:00:00
#SBATCH -o pl2.log
cd ~/deepfake_prev
python3 -m venv /tmp/vl2_$SLURM_JOB_ID && . /tmp/vl2_$SLURM_JOB_ID/bin/activate && pip -q install numpy scikit-learn pandas || echo PIP_FAIL
for c in 1.0 0.003; do for p in m1_ m2_ d1_; do echo START_$p$c $(date); CC=$c PFX=$p python lofo2.py 2>&1 | grep -v -i warn; echo END_$p$c; done; done
echo L2_DONE
