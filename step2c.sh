#!/bin/bash
cd .
ulimit -n $(ulimit -Hn)
rm -rf venv_train; python3 -m venv venv_train; source venv_train/bin/activate
pip install -q --no-cache-dir torch==2.7.0 torchvision==0.22.0 open_clip_torch pyarrow pillow numpy scikit-learn pandas && python -c 'import torch,open_clip,numpy;print(torch.__version__)' && echo INSTALL_OK && sbatch run_extract.sh
