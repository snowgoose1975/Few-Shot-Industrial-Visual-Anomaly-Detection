# Few-shot industrial visual anomaly detection

This repository contains a course study of few-shot industrial anomaly detection on six VisA categories. It follows the course's required progression: a template-difference baseline, an AnomalyDINO reproduction, and one targeted improvement. The final improvement routes computation across resolutions and uses a bounded, unlabeled test-batch memory update.

## Method and results

| Course component | Method | Code and results |
| --- | --- | --- |
| Part 1 baseline | Nearest normal template with smoothed grayscale absolute difference. Calibration uses the first 20 sorted normal training files. | [`course_v2.py`](src/intro_to_cv/experiments/course_v2.py), [`template results`](reports/course_v2/comparison_per_class_seed.csv) |
| Part 2 reproduction | Official AnomalyDINO with DINOv2 ViT-S/14, 448 input, agnostic preprocessing, 1/2/4/8 references, seeds 0/1/2 | [`AnomalyDINO runner`](AnomalyDINO/tools/run_assignment_protocol.py), [`per-class/seed comparison`](reports/course_v2/comparison_per_class_seed.csv), [`mean and standard deviation`](reports/course_v2/comparison_mean_sd.csv) |
| Part 3 improvement | 224 candidate gate, iterative admission capped at one image per class per round, 448 final image decision, 896 maps for alarms | [`adaptive runner`](AnomalyDINO/tools/run_adaptive_resolution.py), [`admission audit`](reports/course_v2/admission_by_shot.csv), [`score ablation`](reports/course_v2/score_ablation.csv) |

The update uses unlabeled test batches. A test image's final score can depend on other images in the same batch. It can admit anomalous samples, so the audit and the fixed admission cap are part of the result. Pixel routing changes localization maps. The 448 score determines the final image decision.

At one shot, macro image/pixel AUROC (mean ± sample SD across seeds 0, 1, and 2) is 0.6266 ± 0.0213 / 0.7503 ± 0.0075 for the template baseline, 0.9466 ± 0.0058 / 0.9767 ± 0.0013 for official AnomalyDINO, and 0.9535 ± 0.0034 / 0.9846 ± 0.0013 for the improvement. The exact results are in [`comparison_mean_sd.csv`](reports/course_v2/comparison_mean_sd.csv). The A6000 timing summary reports 352.5 ms/image and 120.5 MiB peak allocated memory for official AnomalyDINO, and 212.3 ms/image and 304.7 MiB for the improvement. Retrieval backends differ and both timings exclude map restoration and pixel evaluation, so the time values are scoped measurements rather than a controlled speedup claim.

Read [`reports/course_v2/README.md`](reports/course_v2/README.md) for metric definitions, archive provenance, per-shot runtime and memory, and result interpretation. [`REPRODUCE.md`](REPRODUCE.md) covers environment setup, VisA preparation, frozen reference selection, and commands.

## Figures and demo

- [`pipeline.pdf`](paper/figures/pipeline.pdf) — the 224 gate, 448 update and decision, and selective 896 localization.
- [`course_v2_shots.pdf`](paper/figures/course_v2_shots.pdf) — shot-count comparison.
- [`course_v2_cases.pdf`](paper/figures/course_v2_cases.pdf) — representative difficult cases.
- [`Single-image demo`](demo/README.md) — run fixed-resolution AnomalyDINO on an input image and save its score, decision, and heatmap.
- [`Manuscript and submission notes`](paper/).

## Data and citation

VisA is available from the [official dataset repository](https://github.com/amazon-science/spot-diff) under CC BY 4.0. Raw dataset files and pretrained weights are not included. The reproduction guide links the official preparation code and describes the DINOv2 weight setup.

We build on [AnomalyDINO](https://github.com/dammsi/AnomalyDINO) and [DINOv2](https://github.com/facebookresearch/dinov2). The upstream AnomalyDINO license and experiment environment record are in [`AnomalyDINO/`](AnomalyDINO/).
