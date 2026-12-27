#!/bin/bash
# Step 2: wait for step1, then build training venv (torch 2.7.0 etc.) from AI-GenBench requirements.
cd .
while pgrep -f step1_setup.sh >/dev/null; do sleep 20; done
echo "START $(date)"
python3 -m venv venv_train
source venv_train/bin/activate
pip install -q --upgrade pip
pip install -r AI-GenBench/requirements_train_and_evaluation.txt
python -c 'import torch,lightning,timm;print(torch.__version__)'
echo "END $(date)"
