#!/bin/bash
#SBATCH -p l40s
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o ./analyze.log
ulimit -n $(ulimit -Hn)
V=/tmp/va_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir numpy pandas scikit-learn || { echo PIP_FAIL; exit 1; }
cd .
python analyze.py
