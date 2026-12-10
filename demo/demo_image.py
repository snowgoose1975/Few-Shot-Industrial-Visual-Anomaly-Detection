from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ANOMALYDINO = ROOT / "AnomalyDINO"
sys.path.insert(0, str(ANOMALYDINO))
sys.path.insert(0, str(ANOMALYDINO / "tools"))

from run_adaptive_resolution import Encoder, build_bank, read_rgb, score  # noqa: E402
from src.backbones import get_model  # noqa: E402
from src.utils import dists2map, get_dataset_info  # noqa: E402

CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
DEFAULT_DATA = ROOT / "data" / "raw" / "visa"
DEFAULT_REFERENCE_MANIFEST = ROOT / "configs" / "anomalydino" / "reference_manifest.json"
DEFAULT_IMAGE = DEFAULT_DATA / "candle" / "Data" / "Images" / "Anomaly" / "001.JPG"


def select_supports(data_root: Path, manifest_path: Path, category: str, shot: int, seed: int) -> list[Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    normal_dir = data_root / category / "Data" / "Images" / "Normal"
    try:
        selected = manifest["references"][f"{category}/{shot}/{seed}"]
    except KeyError as error:
        raise ValueError(f"No frozen reference selection for {category}/{shot}/{seed} in {manifest_path}") from error
    if len(selected) != shot or len(set(selected)) != shot or any(Path(name).name != name for name in selected):
        raise ValueError(f"Invalid frozen reference selection for {category}/{shot}/{seed}")
    paths = [normal_dir / name for name in selected]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Selected support images missing from {normal_dir}: {missing}")
    expected_hashes = manifest.get("support_sha256", {})
    for path in paths:
        expected = expected_hashes.get(f"{category}/{path.name}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected is None or actual != expected:
            raise ValueError(f"Support image content differs from reference manifest: {category}/{path.name}")
    return paths


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score one VisA image using the fixed 448 AnomalyDINO pipeline.")
    parser.add_argument("--input", type=Path, default=DEFAULT_IMAGE,
                        help=f"Input image (default: official VisA sample {DEFAULT_IMAGE.relative_to(ROOT)}).")
    parser.add_argument("--category", choices=CATEGORIES, default="candle")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA,
                        help="VisA category directory root containing <category>/Data/Images/Normal.")
    parser.add_argument("--reference-manifest", type=Path, default=DEFAULT_REFERENCE_MANIFEST,
                        help="Frozen support selection shared with the reported experiments.")
    parser.add_argument("--shot", type=int, default=1, help="Number of normal reference images (default: 1).")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic support selection seed.")
    parser.add_argument("--device", default="cuda:0", help="Inference device, e.g. cuda:0 or cpu.")
    parser.add_argument("--output-dir", type=Path,
                        help="Directory for the heatmap PNG and score JSON (default: a fresh timestamped run folder).")
    return parser


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    if not args.input.is_file():
        raise FileNotFoundError(f"Input image not found: {args.input}")
    if args.shot < 1 or args.seed < 0:
        raise ValueError("shot must be positive and seed non-negative")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise RuntimeError(f"Requested device is unavailable: {device}")

    supports = select_supports(args.data_root, args.reference_manifest, args.category, args.shot, args.seed)
    if args.output_dir is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = ROOT / "demo" / "runs" / f"fixed448_{args.category}_shot{args.shot}_seed{args.seed}_{run_id}"
    support_images = [read_rgb(path) for path in supports]
    query_image = read_rgb(args.input)
    _, _, masks, rotations = get_dataset_info("VisA", "agnostic")
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    model = get_model("dinov2_vits14", str(device), smaller_edge_size=448)
    encoder = Encoder(model, masks[args.category])

    with torch.inference_mode():
        plan = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
        calibration = plan.get("calibration", {}).get(args.category)
        bank, threshold, coverage = build_bank(
            encoder, support_images, 448, rotations[args.category], device, calibrate=calibration is None
        )
        threshold_source = "reference-only rotation and patch holdout"
        if calibration is not None:
            if len(calibration) != 20 or {Path(name).name for name in calibration} & {p.name for p in supports}:
                raise ValueError("Expected 20 reserved calibration images disjoint from support.")
            calibration_scores = []
            for name in calibration:
                path = args.data_root / name
                if hashlib.sha256(path.read_bytes()).hexdigest() != plan["calibration_sha256"][name]:
                    raise ValueError(f"Calibration image differs from the manifest: {name}")
                calibration_scores.append(score(bank.lookup(encoder.extract(read_rgb(path), 448, query=True))))
            threshold = float(np.quantile(calibration_scores, .95, method="higher"))
            coverage = None
            threshold_source = "95th percentile (higher) of 20 sorted held-out normal training images"
        if threshold is None or not np.isfinite(threshold):
            raise RuntimeError("448 calibration did not produce a finite alarm threshold.")
        query = encoder.extract(query_image, 448, query=True)
        patch_distances = bank.lookup(query)
        image_score = score(patch_distances)

    heatmap = dists2map(patch_distances, query_image.shape[:2])
    normalized = np.clip((heatmap - float(heatmap.min())) /
                         max(float(heatmap.max() - heatmap.min()), 1e-12), 0, 1)
    color = cv2.applyColorMap(np.uint8(normalized * 255), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(cv2.cvtColor(query_image, cv2.COLOR_RGB2BGR), 0.58, color, 0.42, 0)
    label = "NG" if image_score > threshold else "OK"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / f"{args.input.stem}_fixed448.png"
    score_path = args.output_dir / f"{args.input.stem}_fixed448.json"

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    axes[0].imshow(query_image); axes[0].set_title("Input image")
    axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Anomaly heatmap")
    axes[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)); axes[2].set_title("Overlay")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"{args.category} | {label} | score {image_score:.6f} | threshold {threshold:.6f}")
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)

    input_copy = args.output_dir / "input" / args.input.name
    input_copy.parent.mkdir(exist_ok=True)
    if args.input.resolve() != input_copy.resolve():
        shutil.copyfile(args.input, input_copy)
    result = {
        "input": input_copy.relative_to(args.output_dir).as_posix(), "category": args.category,
        "decision": label, "image_score": image_score,
        "threshold": threshold, "threshold_rule": "NG iff image_score > threshold",
        "score_rule": "mean of the largest 1% of patch cosine distances at 448 resolution",
        "threshold_source": threshold_source,
        "resolution": 448, "model": "dinov2_vits14", "device": str(device),
        "support_images": [path.name for path in supports],
        "support_seed": args.seed, "support_shot": args.shot,
        "support_calibration_coverage": coverage,
        "calibration_images": [Path(name).name for name in calibration] if calibration else None,
        "heatmap": figure_path.name,
    }
    score_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{label}: score={image_score:.6f}; threshold={threshold:.6f}")
    print(f"Heatmap: {figure_path}")
    print(f"Details: {score_path}")
    return figure_path, score_path


def main() -> None:
    run(make_parser().parse_args())


if __name__ == "__main__":
    main()
