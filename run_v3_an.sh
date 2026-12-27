#!/bin/bash
#SBATCH -p l40s
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 08:00:00
#SBATCH -o ./v3_an_%j.log
V=/tmp/v3a_$SLURM_JOB_ID; python3 -m venv $V; source $V/bin/activate
pip install -q --no-cache-dir numpy scikit-learn pandas scipy || { echo PIP_FAIL; exit 1; }
cd ~/deepfake_prev_n26_v3
export NREP=${NREP:-100} B=${B:-1000}
for p in ${PFXS:-m1_ m2_ d1_}; do
 ( export PFX=$p
   python v3_gen.py > log_gen_$p.txt 2>&1 &
   CC=1.0 python v3_fam.py > log_fam1_$p.txt 2>&1 &
   CC=0.003 python v3_fam.py > log_fam2_$p.txt 2>&1 &
   python v3_ctrl.py > log_ctrl_$p.txt 2>&1 &
   wait ) &
done
wait
echo ALL_AN_DONE
