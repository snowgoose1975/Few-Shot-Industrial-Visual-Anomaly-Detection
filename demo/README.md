# Single-image AnomalyDINO demo

The demo runs the DINOv2 ViT-S/14 backbone at fixed 448 resolution. It builds a patch memory bank from normal training images selected by the frozen manifest at `configs/anomalydino/reference_manifest.json`. The manifest stores the prepared AnomalyDINO view's `data_root` and SHA-256 hashes of every selected support; the demo verifies the same files in the raw VisA tree before use. The category, shot count and seed determine the support images. The default input is `candle/Data/Images/Anomaly/001.JPG`.

The image score is the mean of the largest 1% of patch cosine distances. The alarm threshold is calibrated from the support images only: for each support, held-out patches are scored against the remaining support/rotation bank, and the threshold is the maximum top-1% score across supports. The decision is **NG iff score > threshold**. This is an empirical support-only threshold, not a guaranteed false-positive rate. The plotted heatmap is the restored and smoothed 448 patch-distance map; its colors are normalized for display and are not a separate pixel-level classifier.

## Run

From the `intro-to-cv` project root:

```powershell
python demo/demo_image.py
```

Choose another category and image:

```powershell
python demo/demo_image.py --category cashew --input data/raw/visa/cashew/Data/Images/Anomaly/000.JPG --device cuda:0
```

Use CPU for a small smoke run when no CUDA device is available:

```powershell
python demo/demo_image.py --device cpu
```

Options include `--data-root`, `--reference-manifest`, `--shot`, `--seed`, and `--output-dir`. The output directory receives a PNG containing the input, heatmap, and overlay, plus a JSON record with the score, exact threshold, calibration rule, selected support filenames, and run settings. The JSON stores filenames rather than local absolute paths. Each invocation gets a fresh timestamped output directory; `--output-dir` can override it.

## Requirements

Install the AnomalyDINO dependencies listed in `AnomalyDINO/requirements.txt` in the project's intended Python environment. The first run also needs the DINOv2 hub source and pretrained weights available locally or network access for PyTorch Hub. Set `DINOV2_SOURCE_DIR` to a local DINOv2 checkout to avoid fetching the source; this variable does not provide pretrained weights by itself.

## Recorded outputs

Both examples use one normal reference, seed 0 and the same threshold of 0.180234. The product images come from VisA (Zou et al., ECCV 2022, CC BY 4.0).

| Input | Image score | Decision | Outputs |
| --- | ---: | --- | --- |
| Candle normal 0016 | 0.142305 | OK | [Heatmap](examples/normal.png) · [Run details](examples/normal.json) |
| Candle anomaly 001 | 0.380532 | NG | [Heatmap](examples/anomaly.png) · [Run details](examples/anomaly.json) |
