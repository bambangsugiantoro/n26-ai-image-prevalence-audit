#!/bin/bash
cd .
source venv_train/bin/activate
pip install -q torch==2.7.0 torchvision==0.22.0 open_clip_torch pyarrow pillow numpy scikit-learn pandas && python -c 'import torch,open_clip;print(torch.__version__)' && echo INSTALL_OK
while pgrep -f step3_real.sh >/dev/null; do sleep 15; done
sbatch run_extract.sh
