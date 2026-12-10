# Course v2 results and provenance

These tables summarize the course v2 comparison on the six required VisA categories: candle, capsules, cashew, chewinggum, fryum, and pipe_fryum. All methods use the frozen reference selections in `configs/anomalydino/course_v2_references.json`. That manifest reserves the first 20 sorted normal training files per category for the template alarm and the single-image demo threshold. The reserved files stay out of all support banks. The template, official, and improved methods reuse the same selected support filenames for each category, shot, and seed.

## Main result

The primary metric is image AUROC. Pixel AUROC is also reported, including normal test images with zero masks. `comparison_mean_sd.csv` gives each category and the unweighted six-category macro mean, with mean and sample standard deviation across seeds 0, 1, and 2 for each shot count. `comparison_per_class_seed.csv` contains the underlying method/category/shot/seed metrics.

At one shot, the macro image AUROC is 0.6266 ± 0.0213 for the template baseline, 0.9466 ± 0.0058 for official AnomalyDINO, and 0.9535 ± 0.0034 for the improvement. Corresponding macro pixel AUROC is 0.7503 ± 0.0075, 0.9767 ± 0.0013, and 0.9846 ± 0.0013. Standard deviations are sample SD across three seeds.

## Methods and protocol

- **Template baseline:** resize grayscale images so the shorter edge is 448, select the template with the smallest mean absolute difference, then smooth the difference map. The score is the mean of its largest 1% of pixels. Calibrate each template's image threshold at the 95th percentile (`higher` quantile) on the reserved normal images. The threshold serves the demo decision. AUROC uses continuous scores.
- **Official AnomalyDINO:** DINOv2 ViT-S/14, 448 input, agnostic preprocessing, 1/2/4/8 references, and seeds 0/1/2. The run uses GPU feature extraction and CPU FAISS nearest-neighbor search.
- **Improvement:** a 224-pixel candidate verification gate, iterative normal-memory admission of at most one image per category per round for up to three rounds, 448-pixel final image decisions, and 896-pixel maps for images flagged at 448. It uses Torch nearest-neighbor lookup on GPU. The update uses unlabeled test batches, so decisions can depend on the other items in the evaluated batch. The admission audit is part of the method result.

All three methods share the official 1-class split and frozen support selections. The template and official baseline use full-image pixel evaluation. The course v2 improvement is run with full-frame map restoration as well. AP, FPR/recall, and AUPRO are included as secondary metrics, not as the course's primary metric. AUPRO uses the 0.30 FPR integration limit.

## Runtime and memory scope

`efficiency_by_shot.csv` summarizes the recorded NVIDIA A6000 runs. The official method's reported inference time adds image read/preprocessing, feature extraction, and CPU FAISS scoring. The improvement timing covers prediction batches and uses Torch lookup on the GPU. Both exclude host-side map restoration and pixel-metric evaluation. These times reflect differences in both methods and implementations. We report peak CUDA allocated memory during reference construction and queries for the official method, and during per-category bank construction and prediction for the improvement.

| Method | Shot | Inference (ms/image) | Peak allocated GPU memory (MiB) |
| --- | ---: | ---: | ---: |
| Official AnomalyDINO | 1 | 352.5 | 120.5 |
| Improvement | 1 | 212.3 | 304.7 |
| Official AnomalyDINO | 2 | 691.0 | 120.5 |
| Improvement | 2 | 166.1 | 425.6 |
| Official AnomalyDINO | 4 | 1,299.2 | 120.5 |
| Improvement | 4 | 192.3 | 759.0 |
| Official AnomalyDINO | 8 | 2,002.7 | 120.5 |
| Improvement | 8 | 192.0 | 1,425.8 |

## Files

- `comparison_per_class_seed.csv`: per-method, category, shot, seed AUROC, inference time, and memory.
- `comparison_mean_sd.csv`: category-level and macro means and sample SD across seeds.
- `secondary_metrics.csv`: image FPR/recall/AP, pixel AP, and AUPRO for official and improved methods.
- `efficiency_by_shot.csv`: per-shot runtime and peak GPU memory summary.
- `admission_by_shot.csv`: totals across six categories and three seeds for each shot count. Across all four shot settings, the gate verified 273 candidates (one anomalous). The 213 admitted candidates were all normal.
- `score_ablation.csv`: per-shot macro comparison before and after iterative memory updates, including image AUROC, FPR, and recall.
- `score_ablation_per_class_seed.csv`: per-category/seed score and admission outcomes behind the ablation.
- `test_coverage.csv`: test image counts, class labels, pixel counts, and pixel-crop audit. `archived_pixel_crop` is zero for these course v2 full-frame evaluations.
- `template_cpu_timing_1shot_seed0.csv`: per-category CPU template timing from a separate run restricted to one shot and seed 0.
- `difficult_cases.csv`: selected observed image-level false alarms and misses from the one-shot seed-0 improvement run. Read the paired case figure at [`../../paper/figures/course_v2_cases.pdf`](../../paper/figures/course_v2_cases.pdf).
- Shot comparison figure: [`../../paper/figures/course_v2_shots.pdf`](../../paper/figures/course_v2_shots.pdf).

## Source archives

The local reports were assembled from two received experiment archives. These SHA-256 values identify the exact input archives:

| Archive | SHA-256 | Contents |
| --- | --- | --- |
| `course_v2_report_results.tar.gz` | `8D1D20E3048506B494AE1DECD5008144D7000AC0EC5425086CD6A38D2A88E379` | Condensed report tables and logs, plus the original renderer's case figure. |
| `course_v2_complete_experiments.tar.gz` | `3C096FED148DBA351193A96FD6C785DC2EB5FA0DA85273C79C0709F7C33F10EE` | GPU run configurations, per-image scores, raw anomaly maps, and a snapshot of the runner source. |

Neither archive includes raw VisA images. The course dataset is available from the [official VisA/Spot-the-Difference project](https://github.com/amazon-science/spot-diff). The DINOv2 code path supplies the model weights. The comparison scripts and commands are documented in [`REPRODUCE.md`](../../REPRODUCE.md).
