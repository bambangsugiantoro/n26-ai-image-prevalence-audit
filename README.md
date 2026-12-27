# Code and result tables: prevalence estimates of AI-generated images

Companion archive for the manuscript "When can prevalence estimates of AI-generated images be trusted? An audit of threshold-based estimation under generator, channel and source shift" (Sugiantoro and Solekhudin).

## Contents
All files sit at the top level. Python scripts (`extract*.py`, `lofo*.py`, `analyze*.py`, `diag.py`, `ctrl_*.py`), batch files (`run_*.sh`, `step*.sh`), `requirements_freeze.txt`, `environment.txt` and result tables (`*.csv`). `README_original_run_order.txt` gives the run order. Environment variable `PFX` selects the detector (`m1_` CLIP ViT-L/14, `m2_` CLIP ViT-B/16 LAION-2B, `d1_` DINOv2 ViT-B/14). The RAISE preprocessing control (Section 4.6 and the RAISE control table of the paper) is `run_ctrl_raise.sh` (Slurm job: feature extraction with `n26v2_extract_ctrl.py`, then false-positive rates with `n26v2_ctrl_fpr.py`); `table_IX_raise_control_alpha005.csv` holds the resulting rates at alpha = 0.05.

## Not included
- No images are redistributed. Source datasets (AI-GenBench, COCO, Flickr30k, RAISE) are public under their own terms.
- The result tables of the main protocols are printed in the paper; per-cell result files are not part of this first release.

## Environment
`requirements_freeze.txt` records package versions of a fresh environment built on 16 Dec 2026. Only torch 2.7.0 and torchvision 0.22.0 were pinned in the original setup, so other versions may differ from the original runs.

## How to cite
See `CITATION.cff`. A DOI is created by Zenodo when a release is published.
