#!/bin/bash
cd .
while pgrep -f step1_setup.sh >/dev/null; do sleep 20; done
source venv/bin/activate
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='detection-datasets/coco',repo_type='dataset',local_dir='data/real_coco',allow_patterns=['data/train-0000*','data/train-0001*'],max_workers=4)
print('REAL_DONE')
"
