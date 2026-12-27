#!/bin/bash
#SBATCH -p l40s
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o ./p6.log
ulimit -n $(ulimit -Hn)
V=/tmp/vp6_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir numpy pandas scikit-learn scipy || { echo PIP_FAIL; exit 1; }
cd .
python analyze6.py
