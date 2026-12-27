#!/bin/bash
#SBATCH -p l40s
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -t 12:00:00
#SBATCH -o ./pr.log
ulimit -n $(ulimit -Hn)
V=/tmp/vm_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir numpy scikit-learn pandas scipy || { echo PIP_FAIL; exit 1; }
cd .
for pair in "x m1_" "x m2_"; do
  set -- $pair; export MODEL=$1 PFX=$2
  echo START_$PFX $(date)
  python analyze_r.py
  echo END_$PFX $(date)
done
