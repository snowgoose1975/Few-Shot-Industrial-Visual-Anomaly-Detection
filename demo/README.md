# Single-image AnomalyDINO demo

The course v2 demo accepts one product image and saves its anomaly score, OK/NG decision, heatmap, and overlay. It uses DINOv2 ViT-S/14 at 448 pixels and verifies the reference and calibration image hashes against the frozen manifest.

The score is the mean of the largest 1% of patch cosine distances. The threshold is the 95th percentile (higher observed value) of scores from the first 20 sorted normal training files in that category. These files are excluded from the support bank. A score above the threshold produces NG. The heatmap shows the restored, smoothed patch distances.

## Run or record the course demo

From the repository root, prepare VisA and the AnomalyDINO environment following [the reproduction guide](../REPRODUCE.md). Use this command pair to reproduce the recorded candle examples with 1 shot and seed 0:

```bash
MANIFEST=configs/anomalydino/course_v2_references.json
python demo/demo_image.py --device cuda:0 --reference-manifest "$MANIFEST" \
  --input data/raw/visa/candle/Data/Images/Normal/0016.JPG \
  --output-dir demo/runs/course_v2/normal
python demo/demo_image.py --device cuda:0 --reference-manifest "$MANIFEST" \
  --input data/raw/visa/candle/Data/Images/Anomaly/001.JPG \
  --output-dir demo/runs/course_v2/anomaly
python demo/pack_recording.py demo/runs/course_v2/normal demo/runs/course_v2/anomaly \
  --output demo/anomaly_demo.zip
```

Use `--device cpu` on a machine without CUDA. To inspect a different product, set `--category` and `--input`. The script can score images outside the VisA directory. Use `--data-root` if VisA is elsewhere. The first run needs the official DINOv2 Hub source and weights. Point `DINOV2_SOURCE_DIR` to the source checkout and `TORCH_HOME` to the weights cache for an offline run.

The packager produces an MP4 and includes each scene's input, heatmap and JSON. The course recording showed candle normal `0016.JPG` (score 0.155616, OK) and candle anomaly `001.JPG` (score 0.369021, NG) at a threshold of 0.211878. These are VisA images (Zou et al., ECCV 2022, CC BY 4.0).

The original [standalone examples](examples/) used the legacy support-only threshold. Pass the course v2 manifest as above to reproduce the submission recording.
