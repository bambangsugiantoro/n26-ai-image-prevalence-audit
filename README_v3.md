# N26 v3 analysis scripts

Scripts behind "When can prevalence estimates of AI-generated images be trusted? An audit of threshold-based estimation under generator, channel and source shift" (Sugiantoro and Solekhudin, submitted to Image and Vision Computing).

- v3_extract.py: frozen-backbone feature extraction for five channels (L0 clean to L4 q30 s0.5); detectors m1 (CLIP ViT-L/14), m2 (CLIP ViT-B/16 LAION-2B), d1 (DINOv2 ViT-B/14), m3 (CLIP ViT-B/32), c1 (ConvNeXt-Tiny).
- v3_core.py: detector fit, analytic bootstrap, interval with true-positive-rate bounds.
- v3_gen.py: held-out-generator protocol and labelled-sample baselines (Wilson, PPI).
- v3_fam.py: held-out-family protocol. v3_ctrl.py: cross-source and RAISE controls.
- v3_valid.py: comparison of the analytic bootstrap with an empirical bootstrap.
- run_v3_*.sh: SLURM job scripts used on the UIN Sunan Kalijaga HPC (one L40S node).

Data: AI-GenBench, COCO, Flickr30k, RAISE (public, own licences; not redistributed here). Seeds are fixed in the scripts. Result tables are in the paper.
Contact: bambang.sugiantoro@uin-suka.ac.id
