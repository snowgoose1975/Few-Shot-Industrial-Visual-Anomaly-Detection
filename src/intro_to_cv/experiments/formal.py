"""Frozen six-category Part 1 protocol, data audit, and resumable CPU runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from intro_to_cv.baselines.autoencoder.model import Autoencoder
from intro_to_cv.baselines.template.alignment import register_ecc
from intro_to_cv.common.images import gray_float, read_rgb, resize_rgb
from intro_to_cv.common.metrics import image_metrics, localization_metrics
from intro_to_cv.common.scoring import normal_threshold, top_fraction_mean
from intro_to_cv.common.visa import ground_truth, read_split

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SEEDS = [0, 1, 2]
SIZE = 128
CALIBRATION_COUNT = 40
CALIBRATION_SEED = 2026
DEVICE = "cpu"
THREADS = 4
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001
BLUR_KERNEL = 11
IMAGE_FPR = 0.05
PIXEL_FPR = 0.005
PRO_LIMIT = 0.3
EXPLORED = {"cashew/Data/Images/Anomaly/000.JPG", "cashew/Data/Images/Anomaly/001.JPG"}


def canonical_sha256(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint(repository: Path) -> str:
    digest = hashlib.sha256()
    files = sorted((repository / "src/intro_to_cv").rglob("*.py"))
    files += sorted((repository / "tests").rglob("*.py"))
    files += [repository / "pyproject.toml", repository / "uv.lock"]
    for path in files:
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(repository).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _read_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"无法读取异常掩膜：{path}")
    if mask.ndim != 2 or not np.isfinite(mask).all():
        raise ValueError(f"异常掩膜格式或像素值无效：{path}")
    return mask


def _audit_anomaly_mask(root: Path, row: dict, size: int) -> dict:
    image_path = root / row["image"]
    mask_path = root / row["mask"]
    rgb = read_rgb(image_path)
    raw = _read_mask(mask_path)
    if raw.shape != rgb.shape[:2]:
        raise ValueError(f"图片与掩膜原尺寸不匹配：{row['image']} {rgb.shape[:2]} vs {raw.shape}")
    binary = (raw > 0).astype(np.uint8)
    component_count, component_labels = cv2.connectedComponents(binary, connectivity=8)
    resized = cv2.resize(binary, (size, size), interpolation=cv2.INTER_NEAREST)
    # Resizing component IDs with the same nearest-neighbor rule counts original
    # connected regions that no output pixel samples, even when regions merge.
    resized_ids = cv2.resize(component_labels.astype(np.float32), (size, size),
                              interpolation=cv2.INTER_NEAREST)
    kept_ids = set(np.unique(resized_ids).astype(np.int64).tolist()) - {0}
    original_components = component_count - 1
    kept_components = len(kept_ids)
    values, counts = np.unique(raw, return_counts=True)
    return {
        "image": row["image"], "mask": row["mask"],
        "image_shape_hw": list(rgb.shape[:2]), "mask_shape_hw": list(raw.shape),
        "raw_mask_values": {str(int(v)): int(n) for v, n in zip(values, counts, strict=True)},
        "original_positive_pixels": int(binary.sum()),
        "resized_positive_pixels": int(resized.sum()),
        "original_positive_fraction": float(binary.mean()),
        "resized_positive_fraction": float(resized.mean()),
        "original_8_connected_regions": int(original_components),
        "retained_original_regions_after_nearest_resize": int(kept_components),
        "regions_disappeared_after_nearest_resize": int(original_components - kept_components),
        "anomaly_image_disappears_after_nearest_resize": bool(binary.any() and not resized.any()),
    }


def audit_and_build_config(data_root: Path, repository: Path) -> tuple[dict, dict]:
    rows = read_split(data_root)
    if not rows:
        raise ValueError(f"官方划分为空：{data_root / 'split_csv/1cls.csv'}")
    images = [row["image"] for row in rows]
    if len(images) != len(set(images)):
        raise ValueError("官方CSV中存在重复图片路径。")
    by_category = {}
    data_file_checksums = {}
    image_shape_counts = {}
    mask_records = []
    for category in CATEGORIES:
        category_rows = [r for r in rows if r["object"] == category]
        allowed = {("train", "normal"), ("test", "normal"), ("test", "anomaly")}
        if any((r["split"], r["label"]) not in allowed for r in category_rows):
            raise ValueError(f"{category}包含非预期split/label组合。")
        train = sorted(r["image"] for r in category_rows
                       if r["split"] == "train" and r["label"] == "normal")
        normal_test = sorted(r["image"] for r in category_rows
                             if r["split"] == "test" and r["label"] == "normal")
        anomaly_rows = sorted((r for r in category_rows
                               if r["split"] == "test" and r["label"] == "anomaly"),
                              key=lambda r: r["image"])
        if len(train) <= CALIBRATION_COUNT or not normal_test or not anomaly_rows:
            raise ValueError(f"{category}官方数据数量不足或测试缺少标签类别。")
        for path in [r["image"] for r in category_rows]:
            rgb = read_rgb(data_root / path)
            key = f"{rgb.shape[0]}x{rgb.shape[1]}"
            image_shape_counts[key] = image_shape_counts.get(key, 0) + 1
            data_file_checksums[path] = file_sha256(data_root / path)
        row_by_image = {r["image"]: r for r in category_rows}
        for row in anomaly_rows:
            if not row.get("mask"):
                raise ValueError(f"异常样本缺少mask路径：{row['image']}")
            mask_records.append(_audit_anomaly_mask(data_root, row_by_image[row["image"]], SIZE))
            data_file_checksums[row["mask"]] = file_sha256(data_root / row["mask"])

        rng = np.random.default_rng(CALIBRATION_SEED + CATEGORIES.index(category) * 1009)
        chosen_indices = rng.choice(len(train), size=CALIBRATION_COUNT, replace=False)
        calibration = sorted(train[int(i)] for i in chosen_indices)
        calibration_set = set(calibration)
        train_pool = [path for path in train if path not in calibration_set]
        if len(train_pool) < len(SEEDS):
            raise ValueError(f"{category}正常模板候选不足。")
        template_paths = {}
        used = set()
        for seed in SEEDS:
            selector = np.random.default_rng(seed + CATEGORIES.index(category) * 100_003)
            index = int(selector.integers(0, len(train_pool)))
            while train_pool[index] in used:
                index = (index + 1) % len(train_pool)
            reference = train_pool[index]
            used.add(reference)
            template_paths[str(seed)] = reference
        if calibration_set & set(train_pool) or calibration_set & set(normal_test) or set(train_pool) & set(normal_test):
            raise ValueError(f"{category}训练/校准/测试发生路径重叠。")
        by_category[category] = {
            "counts": {"train_normal": len(train), "calibration_normal": len(calibration),
                       "ae_train_normal": len(train_pool), "test_normal": len(normal_test),
                       "test_anomaly": len(anomaly_rows)},
            "calibration_images": calibration,
            "ae_train_images": train_pool,
            "template_by_seed": template_paths,
            "test_images": [{"image": r["image"], "mask": r.get("mask", ""),
                             "label": r["label"]} for r in sorted(category_rows,
                                                                     key=lambda x: x["image"])
                            if r["split"] == "test"],
        }

    source_hash = source_fingerprint(repository)
    config = {
        "protocol_id": "visa_part1_formal_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_root": (data_root.resolve().relative_to(repository).as_posix()
                      if data_root.resolve().is_relative_to(repository) else str(data_root.resolve())),
        "split_csv": "split_csv/1cls.csv",
        "split_csv_sha256": file_sha256(data_root / "split_csv/1cls.csv"),
        "repository_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository,
                                           check=True, capture_output=True, text=True).stdout.strip(),
        "source_sha256": source_hash,
        "data_file_sha256": data_file_checksums,
        "categories": CATEGORIES,
        "seeds": SEEDS,
        "calibration_seed": CALIBRATION_SEED,
        "input": {"size": SIZE, "channels": "RGB", "resize": "direct square resize with INTER_AREA",
                  "mask_resize": "binary raw_mask>0, then INTER_NEAREST"},
        "template": {"references_per_seed": 1, "motion": "ECC Euclidean",
                     "difference": "grayscale absolute difference, Gaussian 11x11",
                     "foreground_mask": False,
                     "ecc_failure": "log and fallback to unaligned difference; retain sample",
                     "invalid_or_uncovered_test_coordinates": "score 0 and include in full-image metrics",
                     "binary_prediction": "3x3 morphological open then close; preserve raw/opened/final"},
        "autoencoder": {"architecture": "existing compact three-layer RGB convolutional autoencoder",
                        "epochs": EPOCHS, "optimizer": "Adam", "learning_rate": LEARNING_RATE,
                        "loss": "RGB MSE", "batch_size": BATCH_SIZE, "device": DEVICE,
                        "threads": THREADS, "pixel_score": "mean RGB absolute reconstruction error",
                        "binary_prediction": "no morphology"},
        "scoring": {"image_score": "mean of highest 1% full-image pixel scores",
                    "image_threshold_quantile": 1.0 - IMAGE_FPR,
                    "image_threshold_method": "higher", "pixel_threshold_quantile": 1.0 - PIXEL_FPR,
                    "pixel_threshold_method": "higher", "decision": "score > threshold",
                    "normal_calibration_images_per_category": CALIBRATION_COUNT,
                    "pixel_threshold_scope": "all pixels of the 40 normal calibration images"},
        "metrics": {"image": ["AUROC", "AP", "TN", "FP", "FN", "TP", "FPR", "FNR"],
                    "pixel": ["AUROC", "AP", "AUPRO", "threshold confusion counts"],
                    "AUPRO": "8-connected regions equal weight; full-image FPR limit 0.3; normalized trapezoidal integration",
                    "normal_test_images_included": True,
                    "macro": "six categories equally weighted per seed, then mean/sample std (ddof=1) across seeds"},
        "development_exposure": {"known_cashew_anomalies": sorted(EXPLORED),
                                 "sensitivity": "repeat cashew metrics excluding only these images; other categories unchanged",
                                 "qualification": "exclusion does not establish complete absence of development exposure"},
        "categories_data": by_category,
    }
    integrity = {
        "split_csv_sha256": config["split_csv_sha256"],
        "source_sha256": source_hash,
        "required_categories": CATEGORIES,
        "image_shape_counts_across_required_train_and_test": image_shape_counts,
        "category_counts": {category: value["counts"] for category, value in by_category.items()},
        "train_calibration_test_disjoint": True,
        "all_anomaly_masks_checked": len(mask_records),
        "normal_masks_are_generated_as_all_zero": True,
        "mask_resize": "nonzero binarization then nearest-neighbor at 128x128",
        "anomaly_images_disappearing_after_resize": [m["image"] for m in mask_records
                                                       if m["anomaly_image_disappears_after_nearest_resize"]],
        "disappeared_image_count": sum(m["anomaly_image_disappears_after_nearest_resize"]
                                       for m in mask_records),
        "original_region_count": sum(m["original_8_connected_regions"] for m in mask_records),
        "disappeared_region_count": sum(m["regions_disappeared_after_nearest_resize"]
                                         for m in mask_records),
        "anomaly_mask_records": mask_records,
    }
    config["config_sha256"] = canonical_sha256(config)
    integrity["config_sha256"] = config["config_sha256"]
    return config, integrity


def _write_json_new(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"拒绝覆盖已有文件：{path}")
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _append_event(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_frozen_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    stated = config.get("config_sha256")
    without_hash = {k: v for k, v in config.items() if k != "config_sha256"}
    if stated != canonical_sha256(without_hash):
        raise ValueError("冻结配置校验和不匹配。")
    return config


def _load_config(path: Path, repository: Path) -> dict:
    config = _load_frozen_config(path)
    current_source = source_fingerprint(repository)
    if current_source != config["source_sha256"]:
        raise ValueError("源码版本已改变；禁止复用此配置或其权重，请保留旧run并冻结新版本。")
    return config


def _load_evaluation_config(path: Path, repository: Path,
                            allow_source_drift: bool) -> tuple[dict, str, bool]:
    """Load a frozen protocol for inference with existing artifacts.

    Changed-source evaluation is opt-in and its evaluator hash is recorded in
    the new run. Training stays strict because changed code cannot silently
    reuse frozen training artifacts.
    """
    config = _load_frozen_config(path)
    current_source = source_fingerprint(repository)
    drift = current_source != config["source_sha256"]
    if drift and not allow_source_drift:
        raise ValueError("评估源码哈希与冻结训练源码不同；若确认这是有记录的评估复核，请显式传入 --allow-source-drift。")
    return config, current_source, drift


def _data_root(config: dict, data_root: Path | None, repository: Path) -> Path:
    root = data_root if data_root is not None else repository / config["data_root"]
    if file_sha256(root / config["split_csv"]) != config["split_csv_sha256"]:
        raise ValueError("官方split CSV已改变，与冻结配置不一致。")
    return root


def _verify_data_hashes(config: dict, root: Path, categories: list[str]) -> None:
    needed = set()
    for category in categories:
        data = config["categories_data"][category]
        needed.update(data["calibration_images"])
        needed.update(data["ae_train_images"])
        needed.update(data["template_by_seed"].values())
        for item in data["test_images"]:
            needed.add(item["image"])
            if item["mask"]:
                needed.add(item["mask"])
    expected = config["data_file_sha256"]
    for relative in sorted(needed):
        if relative not in expected or file_sha256(root / relative) != expected[relative]:
            raise ValueError(f"冻结数据文件缺失或内容改变：{relative}")


def _threshold_record(config: dict, records: dict, calibration_maps: dict) -> dict:
    image_thresholds, pixel_thresholds = {}, {}
    for method in ["template", "autoencoder"]:
        image_scores = [r["image_score"] for r in records[method]]
        pixels = np.concatenate([m.reshape(-1) for m in calibration_maps[method]])
        if not np.isfinite(image_scores).all() or not np.isfinite(pixels).all():
            raise ValueError(f"{method}正常校准产生非有限分数。")
        image_thresholds[method] = normal_threshold(image_scores, IMAGE_FPR)
        pixel_thresholds[method] = normal_threshold(pixels, PIXEL_FPR)
    return {
        "config_sha256": config["config_sha256"],
        "calibration_images": [r["image"] for r in records["template"]],
        "image_thresholds": image_thresholds,
        "pixel_thresholds": pixel_thresholds,
        "image_quantile": 1.0 - IMAGE_FPR, "pixel_quantile": 1.0 - PIXEL_FPR,
        "quantile_method": "higher", "decision": "score > threshold",
        "calibration_records": records,
        "ecc_fallbacks_during_calibration": [r for r in records["template"] if r["ecc_fallback"]],
    }


def _template_map(reference: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, dict]:
    height, width = reference.shape[:2]
    fallback = False
    fallback_reason = None
    correlation = None
    try:
        aligned, valid, warp, correlation = register_ecc(reference, test)
        safe = cv2.erode(valid.astype(np.uint8), np.ones((BLUR_KERNEL, BLUR_KERNEL), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        if not safe.any():
            raise RuntimeError("ECC有效区域不足以支持11x11平滑差分。")
    except RuntimeError as error:
        fallback = True
        fallback_reason = str(error)
        aligned = test
        valid = np.ones((height, width), dtype=bool)
        safe = valid.copy()
        warp = np.eye(2, 3, dtype=np.float32)
    difference = np.abs(gray_float(aligned) - gray_float(reference))
    smoothed = cv2.GaussianBlur(difference, (BLUR_KERNEL, BLUR_KERNEL), 0)
    smoothed[~safe] = 0.0
    anomaly_map = cv2.warpAffine(smoothed, warp, (width, height), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    coverage = cv2.warpAffine(safe.astype(np.uint8), warp, (width, height),
                              flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0).astype(bool)
    anomaly_map[~coverage] = 0.0
    if not np.isfinite(anomaly_map).all():
        raise ValueError("模板差分热图含非有限值。")
    return anomaly_map.astype(np.float32), {
        "ecc_fallback": fallback, "fallback_reason": fallback_reason,
        "ecc_correlation": correlation, "coverage_fraction": float(coverage.mean()),
        "warp_reference_to_test": warp.tolist(),
    }


def _read_small(path: Path, size: int) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    rgb = read_rgb(path)
    resized = resize_rgb(rgb, size)
    return resized, time.perf_counter() - start


def _ae_forward(model: Autoencoder, rgb: np.ndarray) -> tuple[np.ndarray, float]:
    tensor = torch.from_numpy((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()).unsqueeze(0)
    start = time.perf_counter()
    with torch.inference_mode():
        reconstruction = model(tensor)
    elapsed = time.perf_counter() - start
    if tuple(reconstruction.shape) != tuple(tensor.shape) or not torch.isfinite(reconstruction).all():
        raise ValueError("AE输出尺寸异常或包含非有限数。")
    anomaly_map = (tensor - reconstruction).abs().mean(dim=1)[0].numpy()
    if not np.isfinite(anomaly_map).all():
        raise ValueError("AE异常热图含非有限值。")
    return anomaly_map.astype(np.float32), elapsed


def _morphology(prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(prediction.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    final = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return opened, final


def _pixel_threshold_metrics(masks: np.ndarray, predictions: np.ndarray) -> dict:
    gt = masks.astype(bool).ravel()
    pred = predictions.astype(bool).ravel()
    tn = int(np.count_nonzero(~gt & ~pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))
    tp = int(np.count_nonzero(gt & pred))
    return {"pixel_TN": tn, "pixel_FP": fp, "pixel_FN": fn, "pixel_TP": tp,
            "pixel_FPR": fp / (fp + tn) if fp + tn else None,
            "pixel_FNR": fn / (fn + tp) if fn + tp else None}


def _group_metrics(labels: np.ndarray, scores: np.ndarray, thresholds: dict,
                   masks: np.ndarray, maps: dict, predictions: dict, coverages: dict) -> dict:
    result = {}
    for method in ["template", "autoencoder"]:
        image = image_metrics(labels, scores[method], thresholds["image_thresholds"][method])
        pixel = localization_metrics(list(masks), list(maps[method]), pro_limit=PRO_LIMIT)
        pred_counts = _pixel_threshold_metrics(masks, predictions[method])
        result[method] = {**image, **pixel, **pred_counts,
                          "image_threshold": thresholds["image_thresholds"][method],
                          "pixel_threshold": thresholds["pixel_thresholds"][method],
                          "mean_test_coverage": float(np.mean(coverages[method])),
                          "test_images": int(len(labels))}
    return result


def _training_artifact(repository: Path, category: str, seed: int, config: dict) -> Path:
    return repository / "artifacts/part1/final" / category / f"seed_{seed}"


def _next_attempt(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in parent.glob("attempt_*"):
        try:
            numbers.append(int(path.name.split("_")[-1]))
        except ValueError:
            continue
    return parent / f"attempt_{max(numbers, default=0) + 1:03d}"


def _attempt_number(path: Path) -> int:
    try:
        return int(path.name.removeprefix("attempt_"))
    except ValueError:
        return -1


def _completed_artifact(parent: Path, config: dict) -> Path | None:
    for path in sorted(parent.glob("attempt_*"), key=_attempt_number, reverse=True):
        marker = path / "complete.json"
        if not marker.is_file():
            continue
        info = json.loads(marker.read_text(encoding="utf-8"))
        if info.get("config_sha256") == config["config_sha256"] and info.get("source_sha256") == config["source_sha256"]:
            files = {
                "model.pt": "model_sha256",
                "calibration.json": "calibration_sha256",
                "calibration_records.json": "calibration_records_sha256",
                "calibration_maps.npz": "calibration_maps_sha256",
                "training.json": "training_sha256",
            }
            if all((path / filename).is_file()
                   and file_sha256(path / filename) == info.get(hash_key)
                   for filename, hash_key in files.items()):
                return path
    return None


def _train_model(paths: list[str], root: Path, out: Path, category: str, seed: int,
                 config: dict) -> tuple[Autoencoder, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(THREADS)
    read_start = time.perf_counter()
    tensors = []
    for relative in paths:
        rgb = resize_rgb(read_rgb(root / relative), SIZE).astype(np.float32) / 255.0
        tensors.append(torch.from_numpy(rgb.transpose(2, 0, 1).copy()))
    images = torch.stack(tensors)
    load_seconds = time.perf_counter() - read_start
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(images), batch_size=BATCH_SIZE, shuffle=True,
                        generator=generator, num_workers=0)
    model = Autoencoder().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    history = []
    model.train()
    total_start = time.perf_counter()
    for epoch in range(EPOCHS):
        epoch_start = time.perf_counter()
        total_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            if not torch.isfinite(loss):
                raise ValueError(f"AE训练loss非有限：{category} seed={seed} epoch={epoch + 1}")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        history.append({"epoch": epoch + 1, "loss": total_loss / len(images),
                        "seconds": time.perf_counter() - epoch_start})
    train_seconds = time.perf_counter() - total_start
    model.eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "size": SIZE}, out / "model.pt")
    training = {
        "category": category, "seed": seed, "config_sha256": config["config_sha256"],
        "source_sha256": config["source_sha256"], "train_images": paths,
        "train_count": len(paths), "size": SIZE, "epochs": EPOCHS,
        "batch_size": BATCH_SIZE, "threads": THREADS, "device": DEVICE,
        "optimizer": "Adam", "learning_rate": LEARNING_RATE, "loss": "RGB MSE",
        "history": history, "image_decode_resize_seconds": load_seconds,
        "training_loop_seconds": train_seconds,
        "training_total_seconds": load_seconds + train_seconds,
        "model_bytes": (out / "model.pt").stat().st_size,
    }
    (out / "training.json").write_text(json.dumps(training, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    return model, training


def _calibrate(config: dict, root: Path, category: str, seed: int,
               reference: np.ndarray, model: Autoencoder) -> tuple[dict, dict, dict]:
    paths = config["categories_data"][category]["calibration_images"]
    records = {"template": [], "autoencoder": []}
    maps = {"template": [], "autoencoder": []}
    for relative in paths:
        rgb, read_seconds = _read_small(root / relative, SIZE)
        anomaly_map, template_meta = _template_map(reference, rgb)
        score = top_fraction_mean(anomaly_map)
        records["template"].append({"image": relative, "image_score": score,
                                    "ecc_fallback": template_meta["ecc_fallback"],
                                    "fallback_reason": template_meta["fallback_reason"],
                                    "coverage_fraction": template_meta["coverage_fraction"],
                                    "read_resize_seconds": read_seconds})
        maps["template"].append(anomaly_map)
        ae_map, forward_seconds = _ae_forward(model, rgb)
        records["autoencoder"].append({"image": relative, "image_score": top_fraction_mean(ae_map),
                                       "ecc_fallback": False, "fallback_reason": None,
                                       "coverage_fraction": 1.0, "read_resize_seconds": read_seconds,
                                       "forward_seconds": forward_seconds})
        maps["autoencoder"].append(ae_map)
    if [r["image"] for r in records["template"]] != [r["image"] for r in records["autoencoder"]]:
        raise ValueError("两个方法的正常校准清单不一致。")
    thresholds = _threshold_record(config, records, maps)
    arrays = {method: np.stack(values).astype(np.float32) for method, values in maps.items()}
    return thresholds, records, arrays


def _load_model(path: Path) -> Autoencoder:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Autoencoder().cpu()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def _evaluate_group(config: dict, root: Path, category: str, seed: int,
                    artifact: Path, output: Path, run_id: str,
                    evaluator_source_sha256: str) -> dict:
    torch.set_num_threads(THREADS)
    template_path = config["categories_data"][category]["template_by_seed"][str(seed)]
    template, template_read_seconds = _read_small(root / template_path, SIZE)
    model_load_start = time.perf_counter()
    model = _load_model(artifact / "model.pt")
    model_load_seconds = time.perf_counter() - model_load_start
    # Warm-up once per method; warm-up calls are excluded from reported latency.
    warm_image, _ = _read_small(root / config["categories_data"][category]["calibration_images"][0], SIZE)
    warm_template, _ = _template_map(template, warm_image)
    warm_ae, _ = _ae_forward(model, warm_image)
    repeat_ae, _ = _ae_forward(model, warm_image)
    if not np.array_equal(warm_ae, repeat_ae) or not np.isfinite(warm_template).all():
        raise ValueError("热身推理未通过有限性/可复现性检查。")
    thresholds = json.loads((artifact / "calibration.json").read_text(encoding="utf-8"))
    rows = [r for r in read_split(root) if r["object"] == category and r["split"] == "test"]
    rows.sort(key=lambda row: row["image"])
    expected = config["categories_data"][category]["test_images"]
    if [{"image": r["image"], "mask": r.get("mask", ""), "label": r["label"]} for r in rows] != expected:
        raise ValueError(f"{category}测试清单与冻结manifest不一致。")

    all_maps = {"template": [], "autoencoder": []}
    all_masks = []
    predictions = {"template_raw": [], "template_opened": [], "template_final": [], "autoencoder": []}
    coverages = {"template": [], "autoencoder": []}
    scores = {"template": [], "autoencoder": []}
    labels = []
    records = []
    per_image_record = {}
    pixel_thresholds = thresholds["pixel_thresholds"]
    image_thresholds = thresholds["image_thresholds"]
    for index, row in enumerate(rows, start=1):
        rgb, read_seconds = _read_small(root / row["image"], SIZE)
        template_start = time.perf_counter()
        template_map, meta = _template_map(template, rgb)
        template_preprocess_seconds = time.perf_counter() - template_start
        template_score_start = time.perf_counter()
        template_score = top_fraction_mean(template_map)
        template_raw = (template_map > pixel_thresholds["template"]).astype(np.uint8)
        template_opened, template_final = _morphology(template_raw)
        template_score_seconds = time.perf_counter() - template_score_start

        ae_map, ae_forward_seconds = _ae_forward(model, rgb)
        ae_score_start = time.perf_counter()
        ae_score = top_fraction_mean(ae_map)
        ae_prediction = (ae_map > pixel_thresholds["autoencoder"]).astype(np.uint8)
        ae_score_seconds = time.perf_counter() - ae_score_start

        mask = ground_truth(root, row, SIZE)
        if mask.shape != (SIZE, SIZE):
            raise ValueError(f"GT坐标与热图尺寸不符：{row['image']}")
        if not np.isfinite(template_map).all() or not np.isfinite(ae_map).all():
            raise ValueError(f"异常热图含非有限值：{row['image']}")
        is_anomaly = row["label"] == "anomaly"
        labels.append(int(is_anomaly))
        all_masks.append(mask)
        all_maps["template"].append(template_map)
        all_maps["autoencoder"].append(ae_map)
        predictions["template_raw"].append(template_raw)
        predictions["template_opened"].append(template_opened)
        predictions["template_final"].append(template_final)
        predictions["autoencoder"].append(ae_prediction)
        coverages["template"].append(meta["coverage_fraction"])
        coverages["autoencoder"].append(1.0)
        scores["template"].append(template_score)
        scores["autoencoder"].append(ae_score)
        for method, score, image_threshold, pixel_threshold, pixel_prediction, coverage, prep_seconds, forward_seconds, score_seconds in [
            ("template", template_score, image_thresholds["template"], pixel_thresholds["template"],
             template_final, meta["coverage_fraction"], template_preprocess_seconds, 0.0, template_score_seconds),
            ("autoencoder", ae_score, image_thresholds["autoencoder"], pixel_thresholds["autoencoder"],
             ae_prediction, 1.0, 0.0, ae_forward_seconds, ae_score_seconds),
        ]:
            decision = score > image_threshold
            outcome = ("TP" if decision else "FN") if is_anomaly else ("FP" if decision else "TN")
            binary = pixel_prediction.astype(bool)
            gt = mask.astype(bool)
            pix_tn = int(np.count_nonzero(~gt & ~binary))
            pix_fp = int(np.count_nonzero(~gt & binary))
            pix_fn = int(np.count_nonzero(gt & ~binary))
            pix_tp = int(np.count_nonzero(gt & binary))
            total_seconds = read_seconds + prep_seconds + forward_seconds + score_seconds
            records.append({"category": category, "seed": seed, "method": method,
                            "image": row["image"], "label": row["label"],
                            "image_score": score, "image_threshold": image_threshold,
                            "image_decision": "NG" if decision else "OK", "outcome": outcome,
                            "pixel_threshold": pixel_threshold,
                            "pixel_TN": pix_tn, "pixel_FP": pix_fp, "pixel_FN": pix_fn, "pixel_TP": pix_tp,
                            "coverage_fraction": coverage, "ecc_fallback": meta["ecc_fallback"] if method == "template" else False,
                            "ecc_correlation": meta["ecc_correlation"] if method == "template" else "",
                            "read_resize_seconds": read_seconds, "preprocess_registration_seconds": prep_seconds,
                            "model_forward_seconds": forward_seconds, "score_postprocess_seconds": score_seconds,
                            "total_inference_seconds_excluding_io_outputs": total_seconds})
            per_image_record[(method, row["image"])] = records[-1]
        if index % 50 == 0:
            print(f"{category} seed={seed}: {index}/{len(rows)} tests", flush=True)

    lighting_records = []
    lighting_start = time.perf_counter()
    for row in rows:
        if row["label"] != "normal":
            continue
        rgb, _ = _read_small(root / row["image"], SIZE)
        perturbed = np.clip(rgb.astype(np.float32) * 0.8, 0, 255).astype(np.uint8)
        template_map, _ = _template_map(template, perturbed)
        ae_map, _ = _ae_forward(model, perturbed)
        for method, anomaly_map in [("template", template_map), ("autoencoder", ae_map)]:
            score = top_fraction_mean(anomaly_map)
            threshold = image_thresholds[method]
            base = per_image_record[(method, row["image"])]
            lighting_records.append({"category": category, "seed": seed, "method": method,
                                     "image": row["image"], "brightness_factor": 0.8,
                                     "score": score, "image_threshold": threshold,
                                     "false_alarm": score > threshold,
                                     "original_score": base["image_score"],
                                     "original_false_alarm": base["outcome"] == "FP"})
    lighting_seconds = time.perf_counter() - lighting_start

    label_array = np.asarray(labels, dtype=np.uint8)
    masks_array = np.stack(all_masks).astype(np.uint8)
    map_arrays = {name: np.stack(values).astype(np.float32) for name, values in all_maps.items()}
    prediction_arrays = {name: np.stack(values).astype(np.uint8) for name, values in predictions.items()}
    score_arrays = {name: np.asarray(values, dtype=np.float64) for name, values in scores.items()}
    result = _group_metrics(label_array, score_arrays, thresholds, masks_array, map_arrays,
                            {"template": prediction_arrays["template_final"],
                             "autoencoder": prediction_arrays["autoencoder"]}, coverages)
    result["category"] = category
    result["seed"] = seed
    result["method_budget"] = {"template_reference_count": 1,
                               "autoencoder_train_count": len(config["categories_data"][category]["ae_train_images"])}
    result["template_reference"] = template_path
    result["calibration_count"] = CALIBRATION_COUNT
    result["timing"] = _timing_summary(records, artifact, template_read_seconds,
                                       model_load_seconds, (root / template_path).stat().st_size)
    result["ecc_fallback_count"] = sum(r["ecc_fallback"] for r in records if r["method"] == "template")
    result["ecc_fallback_images"] = [r["image"] for r in records
                                     if r["method"] == "template" and r["ecc_fallback"]]
    for method in ["template", "autoencoder"]:
        method_lighting = [r for r in lighting_records if r["method"] == method]
        fpr_08 = float(np.mean([r["false_alarm"] for r in method_lighting]))
        result[method]["brightness_0_8_FPR"] = fpr_08
        result[method]["brightness_0_8_FPR_delta"] = fpr_08 - result[method]["FPR"]
    result["timing"]["brightness_probe_seconds_excluded_from_inference"] = lighting_seconds

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "evaluation.npz", labels=label_array, masks=masks_array,
                        template_maps=map_arrays["template"], autoencoder_maps=map_arrays["autoencoder"],
                        template_prediction_raw=prediction_arrays["template_raw"],
                        template_prediction_opened=prediction_arrays["template_opened"],
                        template_prediction_final=prediction_arrays["template_final"],
                        autoencoder_prediction=prediction_arrays["autoencoder"])
    _write_csv(output / "predictions.csv", records)
    if lighting_records:
        _write_csv(output / "lighting_probe.csv", lighting_records)
    (output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    (output / "thresholds.json").write_text(json.dumps(thresholds, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")
    _write_json_new(output / "complete.json", {
        "category": category, "seed": seed, "run_id": run_id,
        "config_sha256": config["config_sha256"], "source_sha256": config["source_sha256"],
        "evaluation_source_sha256": evaluator_source_sha256,
        "test_count": len(rows), "metrics_sha256": file_sha256(output / "metrics.json"),
        "evaluation_sha256": file_sha256(output / "evaluation.npz"),
        "predictions_sha256": file_sha256(output / "predictions.csv"),
        "thresholds_sha256": file_sha256(output / "thresholds.json"),
        "lighting_probe_sha256": file_sha256(output / "lighting_probe.csv"),
    })
    return result


def _timing_summary(records: list[dict], artifact: Path, template_read_seconds: float,
                    model_load_seconds: float, template_file_bytes: int) -> dict:
    times = {}
    for method in ["template", "autoencoder"]:
        method_records = [r for r in records if r["method"] == method]
        for key in ["read_resize_seconds", "preprocess_registration_seconds", "model_forward_seconds",
                    "score_postprocess_seconds", "total_inference_seconds_excluding_io_outputs"]:
            array = np.asarray([r[key] for r in method_records], dtype=float)
            times[f"{method}_{key}"] = {"mean": float(array.mean()), "median": float(np.median(array)),
                                         "p95": float(np.quantile(array, 0.95))}
    training_path = artifact / "training.json"
    training = json.loads(training_path.read_text(encoding="utf-8")) if training_path.exists() else {}
    return {
        "ae_image_decode_resize_seconds": training.get("image_decode_resize_seconds"),
        "ae_training_loop_seconds": training.get("training_loop_seconds"),
        "ae_training_total_seconds": training.get("training_total_seconds"),
        "template_reference_read_resize_seconds": template_read_seconds,
        "ae_checkpoint_load_seconds": model_load_seconds,
        "inference_components": times,
        "peak_process_rss_bytes": _peak_rss_bytes(),
        "device": "CPU", "gpu_memory": "not applicable (CPU)",
        "batch_size_training": BATCH_SIZE, "batch_size_inference": 1, "threads": THREADS,
        "memory_bank": "not applicable",
        "template_file_bytes": template_file_bytes,
        "template_resized_rgb_bytes": SIZE * SIZE * 3,
        "autoencoder_checkpoint_bytes": (artifact / "model.pt").stat().st_size,
        "timing_boundary": "includes per-image read/resize, method processing, forward pass and scoring; excludes metric aggregation, output writes and plotting. Peak RSS is a process-wide high-water mark and is repeated across units in the same run.",
    }


def _peak_rss_bytes() -> int | None:
    if resource is not None:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value * (1024 if platform.system() != "Darwin" else 1))
    if platform.system() == "Windows":
        try:
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return int(counters.PeakWorkingSetSize)
        except (AttributeError, OSError):
            pass
    return None


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"拒绝写入空CSV：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _prepare(args, repository: Path) -> None:
    data_root = args.data_root.resolve()
    config_path = args.config_output
    if config_path.exists():
        raise FileExistsError(f"拒绝覆盖已有冻结配置：{config_path}")
    report_integrity = args.integrity_output
    if report_integrity.exists():
        raise FileExistsError(f"数据审计报告已存在，拒绝覆盖：{report_integrity}")
    config, integrity = audit_and_build_config(data_root, repository)
    resolved_integrity = report_integrity.resolve()
    if not resolved_integrity.is_relative_to(repository):
        raise ValueError("完整性审计报告必须保存在仓库内，确保随冻结配置可复核。")
    config["integrity_report_path"] = resolved_integrity.relative_to(repository).as_posix()
    config.pop("config_sha256", None)
    config["config_sha256"] = canonical_sha256(config)
    integrity["config_sha256"] = config["config_sha256"]
    _write_json_new(config_path, config)
    _write_json_new(report_integrity, integrity)
    print(json.dumps({"config": str(config_path), "config_sha256": config["config_sha256"],
                      "integrity_report": str(report_integrity),
                      "disappeared_anomaly_images": integrity["disappeared_image_count"],
                      "disappeared_regions": integrity["disappeared_region_count"]},
                     indent=2, ensure_ascii=False))


def _run(args, repository: Path, evaluate_only: bool = False) -> None:
    if evaluate_only:
        config, evaluator_source, source_drift = _load_evaluation_config(
            args.config, repository, args.allow_source_drift)
    else:
        config = _load_config(args.config, repository)
        evaluator_source, source_drift = config["source_sha256"], False
    root = _data_root(config, args.data_root, repository)
    if not args.run_id or Path(args.run_id).name != args.run_id:
        raise ValueError("run-id必须是单一目录名。")
    categories = args.categories or CATEGORIES
    seeds = args.seeds or SEEDS
    if any(category not in CATEGORIES for category in categories) or any(seed not in SEEDS for seed in seeds):
        raise ValueError("请求的类别或seed不在冻结协议内。")
    _verify_data_hashes(config, root, categories)
    run_root = repository / "outputs/part1" / args.run_id
    run_root.mkdir(parents=True, exist_ok=True)
    run_meta = run_root / "run.json"
    identity = {"run_id": args.run_id, "protocol_id": config["protocol_id"],
                "config_sha256": config["config_sha256"], "source_sha256": config["source_sha256"],
                "evaluation_source_sha256": evaluator_source,
                "source_drift_acknowledged": source_drift,
                "repository_head": config["repository_head"], "run_mode": "evaluate_only" if evaluate_only else "train_if_needed",
                "categories": args.categories or CATEGORIES, "seeds": args.seeds or SEEDS}
    if run_meta.exists():
        existing = json.loads(run_meta.read_text(encoding="utf-8"))
        for key in ["run_id", "config_sha256", "source_sha256", "evaluation_source_sha256",
                    "source_drift_acknowledged", "repository_head", "run_mode", "categories", "seeds"]:
            if existing.get(key) != identity.get(key):
                raise ValueError(f"已有run的{key}不匹配，拒绝复用：{run_root}")
    else:
        _write_json_new(run_meta, identity)
    _append_event(run_root / "events.jsonl", {"event": "run_started", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                               "evaluate_only": evaluate_only,
                                               "evaluation_source_sha256": evaluator_source,
                                               "source_drift_acknowledged": source_drift})
    for category in categories:
        for seed in seeds:
            unit_parent = run_root / category / f"seed_{seed}"
            completed = sorted(unit_parent.glob("attempt_*/complete.json"),
                               key=lambda path: _attempt_number(path.parent)) if unit_parent.exists() else []
            if completed:
                marker = json.loads(completed[-1].read_text(encoding="utf-8"))
                if marker.get("config_sha256") == config["config_sha256"] and marker.get("source_sha256") == config["source_sha256"]:
                    directory = completed[-1].parent
                    required_hashes = {
                        "metrics.json": "metrics_sha256", "evaluation.npz": "evaluation_sha256",
                        "predictions.csv": "predictions_sha256", "thresholds.json": "thresholds_sha256",
                        "lighting_probe.csv": "lighting_probe_sha256",
                    }
                    if any(not (directory / filename).is_file()
                           or file_sha256(directory / filename) != marker.get(hash_key)
                           for filename, hash_key in required_hashes.items()):
                        raise ValueError(f"已完成评价组的原始结果校验失败：{directory}")
                    print(f"skip completed {category} seed={seed}", flush=True)
                    continue
            artifact_parent = _training_artifact(repository, category, seed, config)
            artifact = _completed_artifact(artifact_parent, config)
            if artifact is None:
                if evaluate_only:
                    raise FileNotFoundError(f"没有与冻结配置匹配的模型/校准产物：{artifact_parent}")
                artifact = _next_attempt(artifact_parent)
                artifact.mkdir(parents=True, exist_ok=False)
                train_paths = config["categories_data"][category]["ae_train_images"]
                model, training = _train_model(train_paths, root, artifact, category, seed, config)
                reference_path = config["categories_data"][category]["template_by_seed"][str(seed)]
                reference, reference_read_seconds = _read_small(root / reference_path, SIZE)
                thresholds, calibration_records, calibration_maps = _calibrate(
                    config, root, category, seed, reference, model)
                (artifact / "calibration.json").write_text(json.dumps(thresholds, indent=2, ensure_ascii=False) + "\n",
                                                            encoding="utf-8")
                (artifact / "calibration_records.json").write_text(json.dumps(calibration_records, indent=2, ensure_ascii=False) + "\n",
                                                                    encoding="utf-8")
                np.savez_compressed(artifact / "calibration_maps.npz", **calibration_maps)
                marker = {"category": category, "seed": seed, "config_sha256": config["config_sha256"],
                          "source_sha256": config["source_sha256"], "model_sha256": file_sha256(artifact / "model.pt"),
                          "calibration_sha256": file_sha256(artifact / "calibration.json"),
                          "calibration_records_sha256": file_sha256(artifact / "calibration_records.json"),
                          "calibration_maps_sha256": file_sha256(artifact / "calibration_maps.npz"),
                          "training_sha256": file_sha256(artifact / "training.json"),
                          "reference": reference_path, "reference_read_resize_seconds": reference_read_seconds,
                          "training": training}
                _write_json_new(artifact / "complete.json", marker)
            unit_out = _next_attempt(unit_parent)
            try:
                result = _evaluate_group(config, root, category, seed, artifact, unit_out,
                                         args.run_id, evaluator_source)
            except Exception as error:
                unit_out.mkdir(parents=True, exist_ok=True)
                failure_path = _next_attempt(unit_out)
                failure_path.mkdir(parents=True, exist_ok=False)
                _write_json_new(failure_path / "failure.json", {"category": category, "seed": seed,
                                                                  "config_sha256": config["config_sha256"],
                                                                  "error_type": type(error).__name__, "error": str(error)})
                _append_event(run_root / "events.jsonl", {"event": "unit_failed", "category": category,
                                                           "seed": seed, "error": str(error)})
                raise
            _append_event(run_root / "events.jsonl", {"event": "unit_completed", "category": category,
                                                       "seed": seed, "metrics": result})
            print(f"completed {category} seed={seed}", flush=True)
    _append_event(run_root / "events.jsonl", {"event": "run_units_finished", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(f"原始实验输出：{run_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="审计官方数据并写入新的冻结配置")
    prepare.add_argument("--data-root", type=Path, default=Path("data/raw/visa"))
    prepare.add_argument("--config-output", type=Path, default=Path("configs/part1/formal_v1.json"))
    prepare.add_argument("--integrity-output", type=Path, default=Path("reports/part1/final/data_integrity.json"))
    for name in ["run", "evaluate"]:
        sub = commands.add_parser(name, help="训练/校准/评价，或用已冻结权重重新评价")
        sub.add_argument("--config", type=Path, default=Path("configs/part1/formal_v1.json"))
        sub.add_argument("--data-root", type=Path)
        sub.add_argument("--run-id", required=True)
        sub.add_argument("--categories", nargs="*", choices=CATEGORIES)
        sub.add_argument("--seeds", nargs="*", type=int, choices=SEEDS)
        if name == "evaluate":
            sub.add_argument("--allow-source-drift", action="store_true",
                             help="显式接受与冻结源码不同的评估器；实际评估源码哈希会写入新run，不允许用于训练")
    report = commands.add_parser("report", help="从保存的逐图结果重建汇总表和报告素材")
    report.add_argument("--config", type=Path, default=Path("configs/part1/formal_v1.json"))
    report.add_argument("--run-id", required=True)
    args = parser.parse_args()
    repository = Path.cwd().resolve()
    if args.command == "prepare":
        _prepare(args, repository)
    elif args.command == "run":
        _run(args, repository, evaluate_only=False)
    elif args.command == "evaluate":
        _run(args, repository, evaluate_only=True)
    else:
        from intro_to_cv.experiments.formal_report import build_report

        # Report rebuilding is intentionally allowed after a report-only correction:
        # the frozen config, run metadata, and checksummed raw evaluation files remain authoritative.
        config = _load_frozen_config(args.config)
        _verify_data_hashes(config, repository / config["data_root"], config["categories"])
        build_report(config, repository / "outputs/part1" / args.run_id,
                     repository / "reports/part1/final", args.run_id)


if __name__ == "__main__":
    main()
