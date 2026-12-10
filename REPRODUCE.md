# Reproduce the course v2 experiments

Commands below assume the repository root as the working directory. They reproduce the course v2 protocol in `Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf`. Keep the frozen reference manifest and use a fresh output directory for any new run. The recorded GPU results use an NVIDIA A6000.

## 1. Prepare VisA

Download the [official VisA archive](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) and extract it so `data/raw/visa` contains `split_csv/1cls.csv` and the category folders. Then prepare the 1-class directory expected by AnomalyDINO:

```bash
git clone https://github.com/amazon-science/spot-diff.git data/spot-diff
python data/spot-diff/utils/prepare_data.py --split-type 1cls \
  --data-folder data/raw/visa --save-folder data/visa_pytorch \
  --split-file data/raw/visa/split_csv/1cls.csv
```

The resulting AnomalyDINO data root is `data/visa_pytorch/1cls`. The experiments use candle, capsules, cashew, chewinggum, fryum, and pipe_fryum. Do not use test labels for calibration, threshold selection, or method settings.

## 2. Part 1 template baseline

Use Python 3.12 and the locked project environment. The checked-in manifest freezes 1/2/4/8-shot reference selections for seeds 0/1/2 and reserves the first 20 normal training filenames in sorted order for threshold calibration. Those calibration files are not support images.

```bash
uv sync --locked
uv run python src/intro_to_cv/experiments/course_v2.py run \
  --data-root data/raw/visa \
  --manifest configs/anomalydino/course_v2_references.json \
  --output outputs/course_v2_part1
```

The output `per_class_seed.csv` is the Part 1 input used in the final comparisons. To create a new split, run the script's `prepare` stage with a new manifest filename. This starts a new reference-selection experiment.

## 3. Part 2 and Part 3 on GPU

Use a separate Python 3.10 environment for AnomalyDINO. The recorded environment used Python 3.10.22, PyTorch 2.4.1, torchvision 0.19.1, FAISS CPU 1.7.4, and NumPy 1.26.4. Install a PyTorch/torchvision build compatible with the host CUDA driver, then install the remaining packages from `AnomalyDINO/requirements.txt`. On an A6000 GPU, verify CUDA is visible before running the experiment.

The first run downloads or loads the official DINOv2 ViT-S/14 source and pretrained weights through PyTorch Hub. For an offline setup, set `DINOV2_SOURCE_DIR` to a local official DINOv2 checkout and `TORCH_HOME` to the cache containing the weights. These paths must point to the intended source and checkpoint.

From the repository root:

```bash
export DATA_ROOT="$PWD/data/visa_pytorch/1cls"
export OUT="$PWD/outputs/course_v2_gpu"
export DEVICE=cuda:0
export PYTHON_BIN=python
bash AnomalyDINO/tools/run_course_v2.sh smoke "$DATA_ROOT" "$OUT"
bash AnomalyDINO/tools/run_course_v2.sh all "$DATA_ROOT" "$OUT"
python AnomalyDINO/tools/review_course_v2.py \
  --output "$OUT" --data-root "$DATA_ROOT" \
  --part1 outputs/course_v2_part1/per_class_seed.csv
```

The smoke stage runs candle/1-shot/seed 0. The full stage runs six categories, 1/2/4/8 shots, and seeds 0/1/2 for both official AnomalyDINO and the improvement. Set `PYTHON_BIN` to the Python 3.10 environment's executable if that environment is not activated. Set `DEVICE=cpu` for a small smoke check. All reported AnomalyDINO timings and memory measurements use the GPU setup described above.

The official method uses DINOv2 features on the GPU and FAISS nearest-neighbor search on the CPU. The improvement performs nearest-neighbor lookup with Torch on the selected device (GPU in the recorded A6000 run). The observed times reflect both the retrieval backend and the inference procedure. Both timing summaries exclude host-side map restoration and pixel-metric evaluation. The official summary adds image read/preprocessing, feature extraction, and scoring times. The improvement reports its prediction-batch inference time. We report peak CUDA allocated memory. For official AnomalyDINO, the recorded windows cover reference construction and queries. For the improvement, the window spans per-category bank construction and prediction up to host-side map restoration.

## 4. Inspect the archived outputs

The local result bundle is organized under `reports/course_v2/`:

- `comparison_per_class_seed.csv` — method, category, shot, seed, image AUROC, pixel AUROC, timing, and memory.
- `comparison_mean_sd.csv` — per-category and unweighted macro mean and sample standard deviation across the three seeds.
- `efficiency_by_shot.csv` — inference and peak-memory summary.
- `admission_by_shot.csv` — candidate verification and memory-admission audit.
- `score_ablation.csv` — fixed-448 and routed-score ablation.
- `difficult_cases.csv` — selected observed image-level misses and false alarms.
- `README.md` — metric definitions, provenance, and result interpretation.

The source run directories and VisA images are local experiment inputs/outputs and are not included in the public source release. The checked-in report tables and figures are the curated summaries.

## 5. Single-image demo

See [`demo/README.md`](demo/README.md). The demo uses the fixed 448 pipeline and the same frozen reference/calibration manifest. It writes a score, OK/NG decision, and heatmap for one image.
