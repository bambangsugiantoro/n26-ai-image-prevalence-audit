Anonymous code archive for review.
Run order: feature extraction (extract*.py; GPU) -> protocols (lofo.py, lofo2.py, diag.py; earlier pilots analyze*.py) -> controls (ctrl_f.py, ctrl_g.py, ctrl_s.py) with the batch files (run_*.sh, step*.sh; SLURM headers show the partition and resources used).
Environment variable PFX selects the detector prefix (m1_ = CLIP ViT-L/14, m2_ = CLIP ViT-B/16 LAION-2B, d1_ = DINOv2 ViT-B/14); SRC selects the control source.
Paths were rewritten to be relative and user names removed; scripts expect the data layout created by step1_setup.sh and step3_real.sh.
requirements_freeze.txt: package versions from a fresh virtual environment built with run_ver.sh on 16 Dec 2026 (Python 3.12.3, NVIDIA L40S). Only torch 2.7.0 and torchvision 0.22.0 were pinned in the original setup; the other packages were installed unpinned, so this freeze documents the current resolution and may differ from the environment of the original runs.
results/: held-out family result tables (m1_, m2_, d1_lofo.csv).
