# VisionAD on VisA (6 classes), few-shot results
# Backbone: DINOv2-reg ViT-L/14 | Protocol: k-shot normal reference, training-free
# 3 seeds per setting (111/222/333), values = mean of seeds, in %

| Shot | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | P-AUPRO |
|---|---|---|---|---|---|---|---|
| 1  | 96.17 | 97.88 | 93.35 | 97.42 | 49.51 | 53.66 | 93.48 |
| 2  | 96.93 | 98.26 | 93.66 | 97.75 | 51.25 | 54.84 | 94.05 |
| 4  | 97.51 | 98.54 | 94.43 | 97.94 | 52.70 | 55.92 | 94.36 |
| 16 | 98.07 | 98.88 | 94.99 | 98.16 | 55.15 | 57.78 | 94.44 |

I-AUROC seed-std: 1-shot 1.97 / 2-shot 0.76 / 4-shot 0.44 / 16-shot 0.20
Per-class details: see run_shot*.log (12 files)
Visualizations: saved_results/shot1_seed111_vis, saved_results/shot4_seed111_vis
