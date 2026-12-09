# Reproduce the experiments

Run commands from the repository root unless a section changes directory. Use fresh output directories for changed configurations. The tables in `reports/` are the archived study results.

## Prepare VisA

Download the [official VisA archive](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) and extract it at `data/raw/visa`. Part 1 expects `split_csv/1cls.csv` and each category directory at that level. Prepare the AnomalyDINO view with the official Spot-the-Difference utility. Run the utility in a Python environment with NumPy and Pillow, such as the AnomalyDINO environment below.

```bash
git clone https://github.com/amazon-science/spot-diff.git data/spot-diff
python data/spot-diff/utils/prepare_data.py --split-type 1cls \
  --data-folder data/raw/visa --save-folder data/visa_pytorch \
  --split-file data/raw/visa/split_csv/1cls.csv
```

AnomalyDINO reads `data/visa_pytorch/1cls`. The study uses candle, capsules, cashew, chewinggum, fryum and pipe_fryum.

## Part 1

`uv sync --locked` installs the CPU environment for Python 3.12. Freeze a new configuration before training or evaluating a new run. Omit the category and seed filters for the full experiment.

```bash
uv sync --locked
uv run python -m unittest discover -s tests -v
uv run intro-to-cv part1-formal prepare --data-root data/raw/visa \
  --config-output configs/part1/repro_v1.json \
  --integrity-output outputs/part1/repro_integrity.json
uv run intro-to-cv part1-formal run --config configs/part1/repro_v1.json \
  --run-id visa-part1-smoke --categories candle --seeds 0
```

Run `uv run intro-to-cv part1-formal report --config configs/part1/repro_v1.json --run-id <complete-run-id>` after all six classes and three seeds finish. The report reader uses the saved formal outputs from that run.

The report command selects and renders paired failure cases. Open the panels and fill the `visible_phenomenon` and `hypothesized_mechanism` columns in `failures.csv` before marking the annotation item in the completion checklist. Base the first column on what the panel shows and use the second for your interpretation. The [archived case taxonomy](reports/part1/final/visa-part1-formal-v1-20261115/attempt_005/failure_taxonomy.csv) records the categories used in the paper.

## AnomalyDINO environment and smoke run

Use a separate Python 3.10 environment. Install a PyTorch and torchvision pair suited to the machine's CUDA runtime before installing `AnomalyDINO/requirements.txt`. The recorded experiment used PyTorch 2.4.1 and torchvision 0.19.1. FAISS runs on CPU.

DINOv2 loads pretrained ViT-S/14 through PyTorch Hub. For an offline copy, set `DINOV2_SOURCE_DIR` to the official DINOv2 checkout containing `hubconf.py` and set `TORCH_HOME` to the cache holding the weights. Use a fresh output directory if the external Hub checkout or its weights change.

```bash
cd AnomalyDINO
export DATA_ROOT="$PWD/../data/visa_pytorch/1cls"
export REFERENCE_MANIFEST="$PWD/../configs/anomalydino/reference_manifest.json"
python tools/run_assignment_protocol.py --data-root "$DATA_ROOT" \
  --objects candle --shots 1 --seeds 0 --resolutions 448 --stage prepare \
  --output ../outputs/anomalydino/fixed448-smoke
python tools/run_adaptive_resolution.py --stage all --mode threshold_iter \
  --data-root "$DATA_ROOT" --reference-manifest "$REFERENCE_MANIFEST" \
  --objects candle --shot 1 --seed 0 --limit 16 --image-only \
  --max-added-images 2 --output ../outputs/anomalydino/adaptive-smoke
```

Use `--stage predict` for a tiny subset if a subset contains only one class label. AUROC requires both labels in the evaluation subset.

## Full AnomalyDINO runs

Keep the two environment variables from the previous section. Run these commands from `AnomalyDINO/`.

```bash
python tools/run_assignment_protocol.py --data-root "$DATA_ROOT" \
  --shots 1 2 4 8 --seeds 0 1 2 --resolutions 448 --stage all \
  --device cuda:0 --output ../outputs/anomalydino/fixed448

bash tools/run_capacity_sweep.sh ../outputs/anomalydino/capacity

python tools/run_adaptive_resolution.py --stage all --mode mean3 \
  --data-root "$DATA_ROOT" --reference-manifest "$REFERENCE_MANIFEST" \
  --shot 1 --seed 0 --output ../outputs/anomalydino/mean3-1shot-seed0
```

The sweep uses Bash and `flock`. It runs five capacities and saves `capacity_comparison.csv` and the 224 audit beside the run folders. Use `--pixel-variant both` when evaluating a completed adaptive job to produce pure 448 and routed summaries. Runners verify the test-image filenames and content before reusing predictions. Start a fresh output if the input data changes. Use the original code version to reopen older runs without this manifest. Exported paper tables are under `reports/part2/` and `reports/part3/`. The archived wall-clock runs cover one condition and include evaluation. Keep timings from concurrent or resumed runs out of that comparison.

## Demo deliverables

The single-image example uses fixed 448 inference and draws the heatmap at the input image size. See [demo/README.md](demo/README.md) for its score and calibration rules. From the repository root, run the following commands with the AnomalyDINO environment active.

```bash
python demo/demo_image.py --device cpu \
  --input data/raw/visa/candle/Data/Images/Normal/0016.JPG \
  --output-dir demo/output/replay/normal
python demo/demo_image.py --device cpu --output-dir demo/output/replay/anomaly
python demo/pack_recording.py demo/output/replay/normal demo/output/replay/anomaly \
  --output demo/output/replay/anomaly_demo.zip
```
