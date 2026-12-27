#!/bin/bash
#SBATCH -p l40s
#SBATCH -c 4
#SBATCH --mem=20G
#SBATCH -t 00:20:00
#SBATCH -o pn.log
cd ~/deepfake_prev
python3 -m venv /tmp/vn_$SLURM_JOB_ID && . /tmp/vn_$SLURM_JOB_ID/bin/activate && pip -q install numpy
python -c "import numpy as np,collections;g=np.load(\"m1_featL0_fake.npz\")[\"gen\"];print(sorted(collections.Counter(g.tolist()).items()))"
