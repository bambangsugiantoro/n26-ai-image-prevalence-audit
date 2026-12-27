#!/bin/bash
# Step 1: clone AI-GenBench, make venv, install deps, download fake part (35 GB) from Hugging Face.
# Run: nohup bash step1_setup.sh > step1.log 2>&1 &
set -u
cd .
echo "START $(date)"
[ -d AI-GenBench ] || git clone https://github.com/MI-BioLab/AI-GenBench.git
python3 -m venv venv
source venv/bin/activate
pip install -q --upgrade pip
pip install -q huggingface_hub
ls AI-GenBench
for f in AI-GenBench/requirements*.txt; do echo "== $f"; head -50 "$f"; done
python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id='lrzpellegrini/AI-GenBench-fake_part', repo_type='dataset', local_dir='./data/fake_part', max_workers=4)
print('DOWNLOADED', p)
PY
du -sh data/fake_part
echo "END $(date)"
