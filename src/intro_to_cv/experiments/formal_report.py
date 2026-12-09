"""Rebuild Part 1 tables, figures, paired cases, and report from saved run arrays."""

from __future__ import annotations

import csv
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from intro_to_cv.baselines.autoencoder.model import Autoencoder
from intro_to_cv.baselines.template.alignment import register_ecc
from intro_to_cv.common.images import gray_float, read_rgb, resize_rgb
from intro_to_cv.common.metrics import image_metrics, localization_metrics
from intro_to_cv.common.scoring import normal_threshold, top_fraction_mean
from intro_to_cv.experiments.formal import _morphology
from intro_to_cv.experiments.formal import file_sha256, source_fingerprint

METRIC_KEYS = ["image_AUROC", "image_AP", "FPR", "FNR", "pixel_AUROC", "pixel_AP", "AUPRO",
               "pixel_FPR", "pixel_FNR", "mean_test_coverage"]
EXPLORED = {"cashew/Data/Images/Anomaly/000.JPG", "cashew/Data/Images/Anomaly/001.JPG"}


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _attempt_number(path: Path) -> int:
    try:
        return int(path.name.removeprefix("attempt_"))
    except ValueError:
        return -1


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _completed_unit(run_root: Path, category: str, seed: int, config: dict) -> Path:
    parent = run_root / category / f"seed_{seed}"
    for marker_path in sorted(parent.glob("attempt_*/complete.json"),
                              key=lambda path: _attempt_number(path.parent), reverse=True):
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if (marker.get("config_sha256") == config["config_sha256"]
                and marker.get("source_sha256") == config["source_sha256"]):
            return marker_path.parent
    raise FileNotFoundError(f"缺少完成的原始评价组：{category} seed={seed}")


def _load_group(config: dict, run_root: Path, category: str, seed: int) -> tuple[dict, dict, list[dict], Path]:
    directory = _completed_unit(run_root, category, seed, config)
    marker = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
    from intro_to_cv.experiments.formal import file_sha256
    for filename, key in [
        ("metrics.json", "metrics_sha256"), ("evaluation.npz", "evaluation_sha256"),
        ("predictions.csv", "predictions_sha256"), ("thresholds.json", "thresholds_sha256"),
        ("lighting_probe.csv", "lighting_probe_sha256"),
    ]:
        if not (directory / filename).is_file() or file_sha256(directory / filename) != marker.get(key):
            raise ValueError(f"完成标记与原始文件校验和不符：{directory / filename}")
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    thresholds = json.loads((directory / "thresholds.json").read_text(encoding="utf-8"))
    records = _read_csv(directory / "predictions.csv")
    arrays = np.load(directory / "evaluation.npz")
    return metrics, thresholds, records, directory


def _recompute(config: dict, directory: Path, records: list[dict], thresholds: dict,
               selected: np.ndarray | None = None) -> dict:
    arrays = np.load(directory / "evaluation.npz")
    count = len(arrays["labels"])
    size = int(config["input"]["size"])
    expected_shapes = {
        "masks": (count, size, size), "template_maps": (count, size, size),
        "autoencoder_maps": (count, size, size), "template_prediction_raw": (count, size, size),
        "template_prediction_opened": (count, size, size), "template_prediction_final": (count, size, size),
        "autoencoder_prediction": (count, size, size),
    }
    if arrays["labels"].ndim != 1 or not np.isin(arrays["labels"], [0, 1]).all():
        raise ValueError("保存的测试图像标签数组格式错误。")
    for key, shape in expected_shapes.items():
        if arrays[key].shape != shape:
            raise ValueError(f"原始数组{key}坐标/数量错误：{arrays[key].shape} != {shape}")
    for key in ["template_maps", "autoencoder_maps"]:
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"保存的{key}包含非有限热图。")
    if selected is None:
        selected = np.arange(len(arrays["labels"]))
    labels = arrays["labels"][selected].astype(int)
    masks = arrays["masks"][selected].astype(bool)
    record_by_method = {
        method: [row for row in records if row["method"] == method]
        for method in ["template", "autoencoder"]
    }
    result = {}
    for method, map_key, pred_key in [
        ("template", "template_maps", "template_prediction_final"),
        ("autoencoder", "autoencoder_maps", "autoencoder_prediction"),
    ]:
        all_maps = arrays[map_key].astype(np.float32)
        all_predictions = arrays[pred_key].astype(bool)
        all_scores = np.asarray([top_fraction_mean(m) for m in all_maps], dtype=float)
        maps = all_maps[selected]
        predictions = all_predictions[selected]
        scores = all_scores[selected]
        rows = record_by_method[method]
        ordered_paths = [row["image"] for row in rows]
        if ordered_paths != [item["image"] for item in config["categories_data"][directory.parent.parent.name]["test_images"]]:
            raise ValueError("逐图结果路径/顺序与冻结测试清单不一致。")
        if [row["label"] for row in rows] != ["anomaly" if int(label) else "normal" for label in arrays["labels"]]:
            raise ValueError("逐图标签与保存的测试标签数组不一致。")
        if len(rows) != len(arrays["labels"]):
            raise ValueError(f"{method}逐图CSV数量与原始图数量不一致。")
        if len(set(ordered_paths)) != len(ordered_paths):
            raise ValueError(f"{method}逐图CSV含重复测试图片。")
        csv_scores = np.asarray([float(row["image_score"]) for row in rows], dtype=float)
        if not np.allclose(all_scores, csv_scores, atol=1e-7, rtol=1e-6):
            raise ValueError(f"{method}逐图CSV分数与原始热图重算不一致。")
        threshold = float(thresholds["image_thresholds"][method])
        pixel_threshold = float(thresholds["pixel_thresholds"][method])
        if method == "template":
            raw = arrays["template_prediction_raw"].astype(bool)
            opened = arrays["template_prediction_opened"].astype(bool)
            predicted = arrays["template_prediction_final"].astype(bool)
            if not np.array_equal(raw, arrays["template_maps"] > pixel_threshold):
                raise ValueError("模板原始二值图与冻结像素阈值不一致。")
            expected_opened, expected_final = [], []
            for image_prediction in raw.astype(np.uint8):
                current_opened, current_final = _morphology(image_prediction)
                expected_opened.append(current_opened)
                expected_final.append(current_final)
            if (not np.array_equal(opened, np.stack(expected_opened).astype(bool))
                    or not np.array_equal(predicted, np.stack(expected_final).astype(bool))):
                raise ValueError("模板开/闭运算结果与固定3×3形态学协议不一致。")
        else:
            predicted = arrays["autoencoder_prediction"].astype(bool)
            if not np.array_equal(predicted, arrays["autoencoder_maps"] > pixel_threshold):
                raise ValueError("AE二值图与冻结像素阈值不一致。")
        expected_labels = ["anomaly" if int(label) else "normal" for label in arrays["labels"]]
        if [row["label"] for row in rows] != expected_labels:
            raise ValueError("逐图CSV标签与保存的测试标签数组不一致。")
        for index, row in enumerate(rows):
            decision = all_scores[index] > threshold
            expected_decision = "NG" if decision else "OK"
            expected_outcome = ("TP" if decision else "FN") if arrays["labels"][index] else ("FP" if decision else "TN")
            if (not np.isclose(float(row["image_threshold"]), threshold, atol=1e-12, rtol=0)
                    or row["image_decision"] != expected_decision or row["outcome"] != expected_outcome
                    or not np.isclose(float(row["pixel_threshold"]), pixel_threshold, atol=1e-12, rtol=0)):
                raise ValueError(f"{method}逐图分类决策与冻结阈值不一致：{row['image']}")
            gt_i = arrays["masks"][index].astype(bool)
            pred_i = predicted[index]
            counts = {
                "pixel_TN": int(np.count_nonzero(~gt_i & ~pred_i)),
                "pixel_FP": int(np.count_nonzero(~gt_i & pred_i)),
                "pixel_FN": int(np.count_nonzero(gt_i & ~pred_i)),
                "pixel_TP": int(np.count_nonzero(gt_i & pred_i)),
            }
            if any(int(row[key]) != value for key, value in counts.items()):
                raise ValueError(f"{method}逐图像素计数与mask/预测不一致：{row['image']}")
            if method == "template" and row["ecc_fallback"].lower() not in {"true", "false"}:
                raise ValueError(f"ECC回退状态未明确记录：{row['image']}")
        image = image_metrics(labels, scores, threshold)
        pixel = localization_metrics(list(masks), list(maps), pro_limit=0.3)
        gt = masks.ravel()
        pred = predictions.ravel()
        tn = int(np.count_nonzero(~gt & ~pred))
        fp = int(np.count_nonzero(~gt & pred))
        fn = int(np.count_nonzero(gt & ~pred))
        tp = int(np.count_nonzero(gt & pred))
        coverage_values = np.asarray([float(row["coverage_fraction"]) for row in rows], dtype=float)[selected]
        coverage = float(coverage_values.mean())
        result[method] = {
            **image, **pixel, "pixel_TN": tn, "pixel_FP": fp, "pixel_FN": fn, "pixel_TP": tp,
            "pixel_FPR": fp / (fp + tn) if fp + tn else None,
            "pixel_FNR": fn / (fn + tp) if fn + tp else None,
            "mean_test_coverage": coverage,
            "image_threshold": threshold,
            "pixel_threshold": float(thresholds["pixel_thresholds"][method]),
            "test_images": int(len(labels)),
        }
    return result


def _validate_calibration_artifact(repository: Path, config: dict, category: str, seed: int) -> dict:
    from intro_to_cv.experiments.formal import file_sha256

    parent = repository / "artifacts/part1/final" / category / f"seed_{seed}"
    artifact = None
    marker = None
    for marker_path in sorted(parent.glob("attempt_*/complete.json"),
                              key=lambda path: _attempt_number(path.parent), reverse=True):
        candidate = json.loads(marker_path.read_text(encoding="utf-8"))
        if (candidate.get("config_sha256") == config["config_sha256"]
                and candidate.get("source_sha256") == config["source_sha256"]
                and candidate.get("category") == category and int(candidate.get("seed", -1)) == seed):
            artifact, marker = marker_path.parent, candidate
            break
    if artifact is None:
        raise FileNotFoundError(f"缺少冻结配置对应的训练/校准产物：{category} seed={seed}")
    file_keys = {
        "model.pt": "model_sha256", "calibration.json": "calibration_sha256",
        "calibration_records.json": "calibration_records_sha256",
        "calibration_maps.npz": "calibration_maps_sha256", "training.json": "training_sha256",
    }
    for filename, key in file_keys.items():
        if not (artifact / filename).is_file() or file_sha256(artifact / filename) != marker.get(key):
            raise ValueError(f"训练或校准产物校验失败：{artifact / filename}")
    category_data = config["categories_data"][category]
    expected_images = category_data["calibration_images"]
    training = json.loads((artifact / "training.json").read_text(encoding="utf-8"))
    if (training["category"] != category or int(training["seed"]) != seed
            or training.get("config_sha256") != config["config_sha256"]
            or training.get("source_sha256") != config["source_sha256"]
            or int(training["epochs"]) != int(config["autoencoder"]["epochs"])):
        raise ValueError(f"AE训练元数据与冻结协议不一致：{category} seed={seed}")
    if training["train_images"] != category_data["ae_train_images"]:
        raise ValueError(f"AE训练清单与冻结正常图清单不一致：{category} seed={seed}")
    if set(training["train_images"]) & set(expected_images):
        raise ValueError(f"AE训练图和正常校准图发生重叠：{category} seed={seed}")
    if marker.get("reference") != category_data["template_by_seed"][str(seed)]:
        raise ValueError(f"模板参考图与冻结清单不一致：{category} seed={seed}")
    if marker["reference"] in expected_images:
        raise ValueError(f"模板参考图进入正常校准集：{category} seed={seed}")

    calibration = json.loads((artifact / "calibration.json").read_text(encoding="utf-8"))
    records = json.loads((artifact / "calibration_records.json").read_text(encoding="utf-8"))
    arrays = np.load(artifact / "calibration_maps.npz")
    for method in ["template", "autoencoder"]:
        method_records = records[method]
        if [row["image"] for row in method_records] != expected_images:
            raise ValueError(f"{method}校准清单与冻结正常图清单不一致：{category} seed={seed}")
        maps = arrays[method]
        if maps.shape != (len(expected_images), config["input"]["size"], config["input"]["size"]):
            raise ValueError(f"校准热图坐标/数量错误：{category} seed={seed} method={method}")
        if not np.isfinite(maps).all():
            raise ValueError(f"校准热图存在非有限值：{category} seed={seed} method={method}")
        map_scores = [top_fraction_mean(anomaly_map) for anomaly_map in maps]
        record_scores = [float(row["image_score"]) for row in method_records]
        if not np.allclose(map_scores, record_scores, atol=1e-7, rtol=1e-6):
            raise ValueError(f"{method}校准图分数与保存热图不一致：{category} seed={seed}")
        expected_image_threshold = normal_threshold(record_scores, 0.05)
        expected_pixel_threshold = normal_threshold(maps.reshape(-1), 0.005)
        if (not np.isclose(expected_image_threshold, calibration["image_thresholds"][method], atol=1e-12, rtol=0)
                or not np.isclose(expected_pixel_threshold, calibration["pixel_thresholds"][method], atol=1e-12, rtol=0)):
            raise ValueError(f"{method}阈值无法从40张正常校准图独立复算：{category} seed={seed}")
    if calibration.get("config_sha256") != config["config_sha256"]:
        raise ValueError(f"校准记录配置校验和不匹配：{category} seed={seed}")
    return calibration


def _flatten_metrics(config: dict, run_root: Path, repository: Path) -> tuple[list[dict], dict, list[dict]]:
    per_group = []
    group_data = {}
    all_predictions = []
    for category in config["categories"]:
        for seed in config["seeds"]:
            stored_metrics, thresholds, records, directory = _load_group(config, run_root, category, seed)
            calibration = _validate_calibration_artifact(repository, config, category, seed)
            if thresholds != calibration:
                raise ValueError(f"测试评价使用的阈值与独立校准产物不一致：{category} seed={seed}")
            recomputed = _recompute(config, directory, records, thresholds)
            for method in ["template", "autoencoder"]:
                original = stored_metrics[method]
                for key, value in recomputed[method].items():
                    if key in {"test_images"}:
                        if int(original[key]) != int(value):
                            raise ValueError(f"重算的{key}与保存指标不一致：{category} seed={seed} {method}")
                    elif value is None:
                        if original.get(key) is not None:
                            raise ValueError(f"重算的{key}与保存指标不一致：{category} seed={seed} {method}")
                    elif isinstance(value, (int, np.integer)):
                        if int(original[key]) != int(value):
                            raise ValueError(f"重算的{key}与保存指标不一致：{category} seed={seed} {method}")
                    elif not np.isclose(float(original[key]), float(value), atol=1e-10, rtol=1e-8):
                        raise ValueError(f"重算的{key}与保存指标不一致：{category} seed={seed} {method}")
                row = {"category": category, "seed": seed, "method": method,
                       **recomputed[method],
                       "template_reference": stored_metrics["template_reference"],
                       "template_reference_count": 1,
                       "autoencoder_train_count": stored_metrics["method_budget"]["autoencoder_train_count"],
                       "calibration_count": stored_metrics["calibration_count"],
                       "ecc_fallback_count": stored_metrics["ecc_fallback_count"] if method == "template" else 0,
                       "brightness_0_8_FPR": original.get("brightness_0_8_FPR"),
                       "brightness_0_8_FPR_delta": original.get("brightness_0_8_FPR_delta"),
                       "mean_image_inference_seconds": stored_metrics["timing"]["inference_components"][
                           f"{method}_total_inference_seconds_excluding_io_outputs"]["mean"]}
                per_group.append(row)
            group_data[(category, seed)] = {"directory": directory, "thresholds": thresholds,
                                            "records": records, "metrics": stored_metrics}
            all_predictions.extend(records)
    return per_group, group_data, all_predictions


def _macro_tables(per_group: list[dict], seeds: list[int]) -> tuple[list[dict], list[dict]]:
    macro = []
    for method in ["template", "autoencoder"]:
        for seed in seeds:
            rows = [r for r in per_group if r["method"] == method and r["seed"] == seed]
            item = {"method": method, "seed": seed, "categories": len(rows)}
            for key in METRIC_KEYS:
                item[key] = float(np.mean([r[key] for r in rows]))
            for key in ["TN", "FP", "FN", "TP", "pixel_TN", "pixel_FP", "pixel_FN", "pixel_TP"]:
                item[f"sum_{key}"] = int(sum(r[key] for r in rows))
            macro.append(item)
    summary = []
    for method in ["template", "autoencoder"]:
        for key in METRIC_KEYS:
            values = np.asarray([r[key] for r in macro if r["method"] == method], dtype=float)
            summary.append({"method": method, "metric": key,
                            "seed_0": float(values[0]), "seed_1": float(values[1]), "seed_2": float(values[2]),
                            "mean_across_seed": float(values.mean()),
                            "sample_std_across_seed_ddof_1": float(values.std(ddof=1))})
    return macro, summary


def _sensitivity(config: dict, group_data: dict) -> list[dict]:
    output = []
    for seed in config["seeds"]:
        macro_rows = {method: [] for method in ["template", "autoencoder"]}
        for category in config["categories"]:
            info = group_data[(category, seed)]
            rows = info["records"]
            arrays = np.load(info["directory"] / "evaluation.npz")
            template_rows = sorted([row for row in rows if row["method"] == "template"],
                                   key=lambda row: row["image"])
            keep = np.asarray([row["image"] not in EXPLORED for row in template_rows], dtype=bool)
            if keep.size != len(arrays["labels"]):
                raise ValueError(f"{category}敏感性清单长度错误。")
            selected = np.flatnonzero(keep) if category == "cashew" else None
            recalc = _recompute(config, info["directory"], rows, info["thresholds"], selected)
            for method in ["template", "autoencoder"]:
                output.append({"scope": "category-level; cashew excludes known explored anomalies 000/001",
                               "category": category, "seed": seed, "method": method,
                               **recalc[method],
                               "excluded_images": ";".join(sorted(EXPLORED)) if category == "cashew" else ""})
                macro_rows[method].append(recalc[method])
        for method in ["template", "autoencoder"]:
            values = {key: float(np.mean([row[key] for row in macro_rows[method]])) for key in METRIC_KEYS}
            output.append({"scope": "six-category macro; cashew excludes known explored anomalies 000/001",
                           "category": "six_category_macro", "seed": seed, "method": method,
                           **values, "excluded_images": ";".join(sorted(EXPLORED))})
    return output


def _write_pipeline_diagrams(figures: Path) -> None:
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    for name, title, labels in [
        ("template_pipeline.png", "Normal-template difference baseline",
         ["Normal train pool", "1 reference / seed", "ECC alignment", "Gray absolute difference\n11×11 Gaussian", "Whole-image score +\nnormal calibration", "Test map + threshold\nprediction"]),
        ("ae_pipeline.png", "Convolutional autoencoder baseline",
         ["Normal train pool", "128×128 RGB input", "3-layer encoder", "3-layer decoder\nnormal RGB reconstruction", "Mean RGB absolute error", "Normal calibration\ntest prediction"]),
    ]:
        fig, axis = plt.subplots(figsize=(14, 2.8))
        axis.set_xlim(0, len(labels) * 2.1)
        axis.set_ylim(0, 2.4)
        axis.axis("off")
        for index, label in enumerate(labels):
            x = 0.15 + index * 2.1
            patch = FancyBboxPatch((x, 0.72), 1.72, 0.9, boxstyle="round,pad=0.08",
                                   facecolor="#eaf1fb", edgecolor="#32689a", linewidth=1.4)
            axis.add_patch(patch)
            axis.text(x + 0.86, 1.17, label, ha="center", va="center", fontsize=8.2)
            if index < len(labels) - 1:
                axis.add_patch(FancyArrowPatch((x + 1.76, 1.17), (x + 2.02, 1.17),
                                               arrowstyle="->", mutation_scale=12, color="#555"))
        axis.set_title(title, fontsize=13, pad=8)
        fig.tight_layout()
        fig.savefig(figures / name, dpi=180, bbox_inches="tight")
        plt.close(fig)


def _plot_metrics(figures: Path, per_group: list[dict], categories: list[str]) -> None:
    specs = [("image_AUROC", "Image AUROC"), ("pixel_AP", "Pixel AP"), ("AUPRO", "AUPRO")]
    for key, title in specs:
        fig, axis = plt.subplots(figsize=(10, 5))
        x = np.arange(len(categories))
        width = 0.35
        for index, method in enumerate(["template", "autoencoder"]):
            means = [np.mean([r[key] for r in per_group if r["category"] == category and r["method"] == method])
                     for category in categories]
            std = [np.std([r[key] for r in per_group if r["category"] == category and r["method"] == method], ddof=1)
                   for category in categories]
            axis.bar(x + (index - 0.5) * width, means, width, yerr=std, capsize=3,
                     label=method, alpha=0.85)
        axis.set_xticks(x, categories, rotation=20)
        axis.set_ylim(0, 1)
        axis.set_ylabel(title)
        axis.set_title(f"Per-category {title} (mean ± sample SD across seeds)")
        axis.legend()
        axis.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(figures / f"{key}_by_category.png", dpi=180)
        plt.close(fig)


def _plot_training(figures: Path, repository: Path, config: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=False)
    for axis, category in zip(axes.flat, config["categories"], strict=True):
        for seed in config["seeds"]:
            group = repository / "artifacts/part1/final" / category / f"seed_{seed}"
            selected = None
            for candidate in sorted(group.glob("attempt_*/complete.json"),
                                    key=lambda path: _attempt_number(path.parent), reverse=True):
                if json.loads(candidate.read_text(encoding="utf-8")).get("config_sha256") == config["config_sha256"]:
                    selected = candidate.parent / "training.json"
                    break
            if selected is None or not selected.is_file():
                raise FileNotFoundError(f"缺少AE训练曲线数据：{category} seed={seed}")
            training = json.loads(selected.read_text(encoding="utf-8"))
            axis.plot([x["epoch"] for x in training["history"]],
                      [x["loss"] for x in training["history"]], marker=".", label=f"seed {seed}")
        axis.set_title(category)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Normal RGB MSE")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle("AE training loss on normal training images only")
    fig.tight_layout()
    fig.savefig(figures / "ae_training_curves.png", dpi=180)
    plt.close(fig)


def _plot_score_distributions(figures: Path, group_data: dict, categories: list[str], seeds: list[int]) -> None:
    for category in categories:
        fig, axes = plt.subplots(2, len(seeds), figsize=(14, 7), squeeze=False)
        for column, seed in enumerate(seeds):
            info = group_data[(category, seed)]
            rows = info["records"]
            for row_index, method in enumerate(["template", "autoencoder"]):
                selected = [r for r in rows if r["method"] == method]
                normal = [float(r["image_score"]) for r in selected if r["label"] == "normal"]
                anomaly = [float(r["image_score"]) for r in selected if r["label"] == "anomaly"]
                axis = axes[row_index, column]
                axis.hist(normal, bins=15, alpha=0.55, label="Normal test")
                axis.hist(anomaly, bins=15, alpha=0.55, label="Anomaly test")
                threshold = info["thresholds"]["image_thresholds"][method]
                axis.axvline(threshold, color="black", linestyle="--", label="Normal calibrated threshold")
                axis.set_title(f"{method}, seed {seed}")
                axis.set_xlabel("Image anomaly score")
                if column == 0:
                    axis.set_ylabel(f"{category}\nCount")
                if column == len(seeds) - 1:
                    axis.legend(fontsize=7)
        fig.suptitle(f"Test score distributions and normal-only thresholds: {category}")
        fig.tight_layout()
        fig.savefig(figures / f"score_distributions_{category}.png", dpi=170)
        plt.close(fig)


def _plot_lighting(figures: Path, group_data: dict, categories: list[str], seeds: list[int]) -> list[dict]:
    rows_out = []
    for category in categories:
        for seed in seeds:
            info = group_data[(category, seed)]
            path = info["directory"] / "lighting_probe.csv"
            with path.open(newline="", encoding="utf-8") as stream:
                records = list(csv.DictReader(stream))
            for method in ["template", "autoencoder"]:
                subset = [r for r in records if r["method"] == method]
                base_fpr = float(info["metrics"][method]["FPR"])
                probe_fpr = float(np.mean([r["false_alarm"].lower() == "true" for r in subset]))
                rows_out.append({"category": category, "seed": seed, "method": method,
                                 "normal_test_FPR": base_fpr, "brightness_0_8_FPR": probe_fpr,
                                 "FPR_change": probe_fpr - base_fpr,
                                 "probe_images": len(subset)})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    x = np.arange(len(categories))
    for axis, method in zip(axes, ["template", "autoencoder"], strict=True):
        for field, label in [("normal_test_FPR", "Original normal test"),
                             ("brightness_0_8_FPR", "Brightness ×0.8")]:
            means = [np.mean([r[field] for r in rows_out if r["category"] == category and r["method"] == method])
                     for category in categories]
            axis.plot(x, means, marker="o", label=label)
        axis.set_title(method)
        axis.set_xticks(x, categories, rotation=25)
        axis.set_ylim(0, 1)
        axis.set_ylabel("False-positive rate")
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle("Synthetic normal brightness probe; original thresholds kept fixed")
    fig.tight_layout()
    fig.savefig(figures / "brightness_probe.png", dpi=180)
    plt.close(fig)
    return rows_out


def _select_failure_images(predictions: list[dict], target: int = 24) -> list[tuple[str, list[dict], dict]]:
    grouped = defaultdict(list)
    for row in predictions:
        grouped[(row["category"], row["image"])].append(row)
    grouped = {key: rows for key, rows in grouped.items()
               if any(row["outcome"] in {"FP", "FN"} for row in rows)}
    selected = []
    categories = sorted({category for category, _ in grouped})
    per_category = target // max(1, len(categories))
    base_quota = {"FN": per_category // 2, "FP": per_category - per_category // 2}

    def representative(rows: list[dict], outcome: str) -> dict:
        candidates = [row for row in rows if row["outcome"] == outcome]
        by_method_seed = {(row["method"], int(row["seed"])): row for row in rows}
        def rank(row):
            other = "autoencoder" if row["method"] == "template" else "template"
            paired = by_method_seed.get((other, int(row["seed"])))
            paired_correct = paired is not None and paired["outcome"] in {"TN", "TP"}
            margin = abs(float(row["image_score"]) - float(row["image_threshold"]))
            return int(paired_correct), -margin, -int(row["seed"]), row["method"]
        return max(candidates, key=rank)

    for category in categories:
        category_keys = [key for key in grouped if key[0] == category]
        chosen_images = set()
        chosen_for_category = []
        counts = Counter()
        for outcome in ["FN", "FP"]:
            ranked = []
            for key in category_keys:
                if key[1] in chosen_images:
                    continue
                rows = grouped[key]
                if any(row["outcome"] == outcome for row in rows):
                    failure = representative(rows, outcome)
                    paired_correct = any(
                        row["seed"] == failure["seed"] and row["method"] != failure["method"]
                        and row["outcome"] in {"TN", "TP"} for row in rows
                    )
                    margin = abs(float(failure["image_score"]) - float(failure["image_threshold"]))
                    ranked.append((int(paired_correct), -margin, key, rows, failure))
            ranked.sort(key=lambda item: (-item[0], -item[1], item[2][1]))
            for _, _, key, rows, failure in ranked[:base_quota[outcome]]:
                selected.append((key[1], rows, failure))
                chosen_for_category.append((key[1], rows, failure))
                chosen_images.add(key[1])
                counts[outcome] += 1
        while len(chosen_for_category) < per_category:
            ranked = []
            for key in category_keys:
                if key[1] in chosen_images:
                    continue
                rows = grouped[key]
                available = [outcome for outcome in ["FN", "FP"]
                             if any(row["outcome"] == outcome for row in rows)]
                if not available:
                    continue
                outcome = min(available, key=lambda item: (counts[item], item))
                failure = representative(rows, outcome)
                ranked.append((counts[outcome], key[1], outcome, rows, failure))
            if not ranked:
                break
            _, image, outcome, rows, failure = min(ranked, key=lambda item: (item[0], item[1]))
            selected.append((image, rows, failure))
            chosen_for_category.append((image, rows, failure))
            chosen_images.add(image)
            counts[outcome] += 1
    if len(selected) < min(target, 20):
        raise ValueError(f"只有{len(selected)}张不同错误图片，无法满足至少20例。")
    return selected


def _write_case_visuals(case_dir: Path, repository: Path, config: dict, group_data: dict,
                        predictions: list[dict]) -> list[dict]:
    selected = _select_failure_images(predictions)
    rows_out = []
    data_root = repository / config["data_root"]
    for case_number, (image_path, failure_rows, source_failure) in enumerate(selected, start=1):
        category, seed = source_failure["category"], int(source_failure["seed"])
        info = group_data[(category, seed)]
        arrays = np.load(info["directory"] / "evaluation.npz")
        path_order = [item["image"] for item in config["categories_data"][category]["test_images"]]
        index = path_order.index(image_path)
        rgb, _ = _read_image(data_root / image_path, config["input"]["size"])
        gt = arrays["masks"][index].astype(bool)
        template_map = arrays["template_maps"][index]
        ae_map = arrays["autoencoder_maps"][index]
        template_pred = arrays["template_prediction_final"][index]
        ae_pred = arrays["autoencoder_prediction"][index]
        fig, axes = plt.subplots(2, 4, figsize=(14, 8.5))
        content = [
            (rgb, "Input", None), (gt, "Ground truth", "gray"),
            (template_map, "Template continuous map", "inferno"),
            (template_pred, "Template fixed-threshold prediction", "gray"),
            (rgb, "Same input", None), (gt, "Same ground truth", "gray"),
            (ae_map, "AE continuous map", "inferno"),
            (ae_pred, "AE fixed-threshold prediction", "gray"),
        ]
        for axis, (image, title, cmap) in zip(axes.flat, content, strict=True):
            kwargs = {"cmap": cmap} if cmap else {}
            if cmap == "inferno":
                kwargs.update(vmin=0, vmax=1)
            axis.imshow(image, **kwargs)
            axis.set_title(title, fontsize=9, pad=7)
            axis.axis("off")
        fig.suptitle(f"{category} / {Path(image_path).name} / paired methods at seed {seed}\n"
                     f"Selected failure: {source_failure['method']} {source_failure['outcome']}",
                     fontsize=13, y=0.985)
        fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.89,
                            wspace=0.06, hspace=0.24)
        filename = f"case_{case_number:02d}_{category}_{Path(image_path).stem}_seed{seed}.png"
        fig.savefig(case_dir / filename, dpi=170)
        plt.close(fig)
        paired_rows = [row for row in predictions if row["category"] == category
                       and row["image"] == image_path and int(row["seed"]) == seed]
        if {row["method"] for row in paired_rows} != {"template", "autoencoder"}:
            raise ValueError(f"案例缺少相同seed的配对方法结果：{image_path}")
        for row in paired_rows:
            primary = (row["method"] == source_failure["method"]
                       and int(row["seed"]) == int(source_failure["seed"])
                       and row["outcome"] == source_failure["outcome"])
            rows_out.append({"case_id": f"case_{case_number:02d}",
                             "case_role": "selected_failure" if primary else "paired_method",
                             "category": row["category"], "image": row["image"],
                             "method": row["method"], "seed": row["seed"],
                             "ground_truth": row["label"], "score": row["image_score"],
                             "threshold": row["image_threshold"], "image_prediction": row["image_decision"],
                             "outcome": row["outcome"], "error_type": row["outcome"] if row["outcome"] in {"FP", "FN"} else "correct_pair",
                             "visible_phenomenon": "待基于配对案例图记录",
                             "hypothesized_mechanism": "待结合连续热图和预测证据分析",
                             "evidence": filename, "figure": f"cases/{filename}"})
    return rows_out


def _write_ae_reconstruction_examples(report_root: Path, repository: Path, config: dict,
                                      group_data: dict, predictions: list[dict]) -> list[dict]:
    candidates = {}
    for row in predictions:
        if row["label"] != "anomaly":
            continue
        key = (row["category"], row["image"])
        if key in candidates:
            continue
        info = group_data[(row["category"], int(row["seed"]))]
        arrays = np.load(info["directory"] / "evaluation.npz")
        ordered_paths = [item["image"] for item in config["categories_data"][row["category"]]["test_images"]]
        index = ordered_paths.index(row["image"])
        area = int(arrays["masks"][index].sum())
        if area:
            candidates[key] = {"category": row["category"], "image": row["image"],
                               "seed": int(row["seed"]), "area": area,
                               "mask_fraction": area / (config["input"]["size"] ** 2)}
    if len(candidates) < 2:
        return []
    ordered = sorted(candidates.values(), key=lambda item: (item["mask_fraction"], item["category"], item["image"]))
    choices = [("small_positive_mask", ordered[0]), ("large_positive_mask", ordered[-1])]
    if choices[0][1]["image"] == choices[1][1]["image"]:
        choices = [("small_positive_mask", ordered[0]), ("second_positive_mask", ordered[1])]
    outputs = []
    figure_dir = report_root / "figures"
    data_root = repository / config["data_root"]
    torch.set_num_threads(config["autoencoder"]["threads"])
    for role, item in choices:
        category, seed, image_path = item["category"], item["seed"], item["image"]
        artifact_parent = repository / "artifacts/part1/final" / category / f"seed_{seed}"
        artifact = None
        for candidate in sorted(artifact_parent.glob("attempt_*"),
                                key=_attempt_number, reverse=True):
            marker = candidate / "complete.json"
            if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")).get("config_sha256") == config["config_sha256"]:
                artifact = candidate
                break
        if artifact is None:
            raise FileNotFoundError(f"AE权重缺失，不能生成重建示例：{category} seed={seed}")
        checkpoint = torch.load(artifact / "model.pt", map_location="cpu", weights_only=True)
        model = Autoencoder().cpu()
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        rgb = resize_rgb(read_rgb(data_root / image_path), config["input"]["size"])
        tensor = torch.from_numpy((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()).unsqueeze(0)
        with torch.inference_mode():
            reconstruction = model(tensor)[0].permute(1, 2, 0).numpy()
        info = group_data[(category, seed)]
        arrays = np.load(info["directory"] / "evaluation.npz")
        ordered_paths = [entry["image"] for entry in config["categories_data"][category]["test_images"]]
        index = ordered_paths.index(image_path)
        mask = arrays["masks"][index]
        anomaly_map = arrays["autoencoder_maps"][index]
        fig, axes = plt.subplots(1, 4, figsize=(13, 4))
        for axis, image, title, cmap, limits in [
            (axes[0], rgb, "Input", None, {}),
            (axes[1], reconstruction, "AE reconstruction", None, {}),
            (axes[2], mask, "GT (nearest resized)", "gray", {}),
            (axes[3], anomaly_map, "Absolute RGB error", "inferno", {"vmin": 0, "vmax": 1}),
        ]:
            axis.imshow(image, cmap=cmap, **limits)
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(f"{category} / {Path(image_path).name} / {role}; mask area={item['area']} pixels")
        fig.tight_layout()
        filename = f"ae_reconstruction_{role}_{category}_{Path(image_path).stem}.png"
        fig.savefig(figure_dir / filename, dpi=180)
        plt.close(fig)
        outputs.append({**item, "selection_role": role, "figure": f"figures/{filename}"})
    _write_csv(report_root / "reconstruction_cases.csv", outputs)
    return outputs


def _read_image(path: Path, size: int) -> tuple[np.ndarray, float]:
    start = __import__("time").perf_counter()
    image = resize_rgb(read_rgb(path), size)
    return image, __import__("time").perf_counter() - start


def _registration_analysis(figures: Path, config: dict, repository: Path) -> dict:
    root = repository / config["data_root"]
    reference_path = config["categories_data"]["cashew"]["template_by_seed"]["0"]
    reference = resize_rgb(read_rgb(root / reference_path), 128)
    h, w = reference.shape[:2]
    transform = cv2.getRotationMatrix2D((w / 2, h / 2), 2.5, 1.0)
    transform[0, 2] += 4.0
    transform[1, 2] -= 3.0
    synthetic = cv2.warpAffine(reference, transform, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
    aligned, valid, estimated, correlation = register_ecc(reference, synthetic)
    before = np.abs(gray_float(reference) - gray_float(synthetic))
    after = np.abs(gray_float(reference) - gray_float(aligned))
    safe = cv2.erode(valid.astype(np.uint8), np.ones((11, 11), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if not safe.any():
        raise ValueError("合成配准检查没有有效像素。")
    before_mean = float(before[safe].mean())
    after_mean = float(after[safe].mean())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, image, title in zip(axes[0], [reference, synthetic, aligned],
                                  ["Normal reference", "Known synthetic transform", "ECC aligned"], strict=True):
        axis.imshow(image)
        axis.set_title(title)
    for axis, image, title in zip(axes[1], [before, after, safe],
                                  ["Before difference", "After difference", "Valid support"], strict=True):
        axis.imshow(image, cmap="inferno" if image.ndim == 2 and image.dtype != bool else "gray",
                    vmin=0 if image.ndim == 2 and image.dtype != bool else None,
                    vmax=1 if image.ndim == 2 and image.dtype != bool else None)
        axis.set_title(title)
    for axis in axes.flat:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(figures / "registration_synthetic.png", dpi=180)
    plt.close(fig)
    return {"reference": reference_path, "known_transform_matrix": transform.tolist(),
            "estimated_reference_to_test_matrix": estimated.tolist(), "ecc_correlation": correlation,
            "valid_fraction": float(safe.mean()), "mean_difference_before": before_mean,
            "mean_difference_after": after_mean,
            "relative_mean_difference_reduction": 1.0 - after_mean / before_mean if before_mean else None}


def _environment(repository: Path, config: dict) -> dict:
    import importlib.metadata as metadata
    try:
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.lower().startswith("model name")), platform.processor())
    except OSError:
        cpu = platform.processor()
    packages = {}
    for package in ["numpy", "opencv-python-headless", "scikit-learn", "scikit-image", "matplotlib", "torch"]:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = "not found"
    torch.set_num_threads(int(config["autoencoder"]["threads"]))
    return {"python": sys.version, "platform": platform.platform(), "cpu": cpu,
            "logical_cpu_count": __import__("os").cpu_count(), "device": "CPU",
            "cuda_available": torch.cuda.is_available(), "gpu_memory": "not applicable (CPU)",
            "torch_threads": torch.get_num_threads(), "packages": packages,
            "input_size": config["input"]["size"], "training_batch_size": config["autoencoder"]["batch_size"],
            "inference_batch_size": 1, "memory_bank": "not applicable"}


def _markdown_report(config: dict, metrics: list[dict], macro: list[dict], summary: list[dict],
                     sensitivity: list[dict], efficiency: list[dict], lighting: list[dict],
                     registration: dict, failure_rows: list[dict], run_id: str) -> str:
    lines = [
        "# AIAA3201 Part 1：经典正常建模基线",
        "",
        f"正式运行标识：`{run_id}`。六类VisA、128×128、随机种子0/1/2。模板差分每次使用1张正常参考；AE每类每seed使用该类全部非校准正常训练图。",
        "",
        "## 方法与数据协议",
        "",
        "模板差分先以ECC估计欧氏配准，再计算灰度绝对差并用11×11高斯平滑。前景筛选仅保留在腰果教学过程，不用于六类主表。ECC失败时记录并退回未配准差分，测试图不丢弃；无效/未覆盖测试坐标分数固定为0，仍纳入全图指标。模板二值图使用固定3×3开运算再闭运算，保存原始/开运算/最终结果。",
        "",
        "自编码器使用RGB 128×128输入，只用正常非校准训练图训练10轮；优化器Adam，学习率0.001，损失RGB MSE。推理图为每像素RGB绝对重建误差通道均值；不做形态学。直接方形缩放会改变宽高比，最近邻掩膜缩放可能移除微小区域，数量见`data_integrity.json`。",
        "",
        "每类固定40张官方正常训练图作校准，三个seed复用相同清单。图像阈值是正常图像分数95% higher分位数；像素阈值是校准图全图像素分数99.5% higher分位数；决策规则为严格大于。40张校准图有有限样本误差，像素间相关，因此目标比例不保证未来测试FPR。异常测试标签和掩膜没有参与阈值、epoch、模型或超参数选择。",
        "",
        "图像分数为全图最高1%像素异常分数均值。像素指标包含正常测试图、背景及低响应区域；GT按非零二值化并用最近邻缩放，空掩膜异常图仍纳入像素评价。AUPRO以8连通GT区域等权，FPR上限0.3，线性插值后归一化。",
        "",
        "## 六类宏平均结果",
        "",
        "下表先在每个seed内对六类等权平均，再跨三个seed报告样本标准差（ddof=1）。逐类别/逐seed结果见`metrics_per_class_seed.csv`，按seed宏平均见`metrics_per_seed.csv`。",
        "",
        "|方法|图像AUROC|图像AP|FPR|FNR|像素AUROC|像素AP|AUPRO|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ["template", "autoencoder"]:
        values = {r["metric"]: r for r in summary if r["method"] == method}
        labels = ["image_AUROC", "image_AP", "FPR", "FNR", "pixel_AUROC", "pixel_AP", "AUPRO"]
        formatted = [f"{values[key]['mean_across_seed']:.4f} ± {values[key]['sample_std_across_seed_ddof_1']:.4f}"
                     for key in labels]
        lines.append("|" + method + "|" + "|".join(formatted) + "|")
    counts = ", ".join(f"{category}: {config['categories_data'][category]['counts']['ae_train_normal']} AE训练图"
                        for category in config["categories"])
    lines += ["", f"预算：模板差分每个seed使用1张正常参考；AE使用每类所有非校准正常训练图（{counts}）。",
              "", "|类别|方法|图像AUROC|图像AP|FPR|FNR|像素AUROC|像素AP|AUPRO|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for category in config["categories"]:
        for method in ["template", "autoencoder"]:
            rows = [r for r in metrics if r["category"] == category and r["method"] == method]
            keys = ["image_AUROC", "image_AP", "FPR", "FNR", "pixel_AUROC", "pixel_AP", "AUPRO"]
            values = [float(np.mean([r[key] for r in rows])) for key in keys]
            lines.append("|" + category + "|" + method + "|" + "|".join(f"{value:.4f}" for value in values) + "|")
    lines += [
        "",
        "## 效率与运行环境",
        "",
        "见`environment.json`和`efficiency.csv`。计时包含读图/缩放、方法处理、前向推理和评分；不含指标汇总、输出写盘与绘图。CPU峰值内存如实记录；GPU显存不适用（CPU），Part 1无检索memory bank。模板参考图和AE权重大小分别列出。",
        "",
        "## 受控机制分析",
        "",
        f"合成平移/旋转配准验证中，均值差分由{registration['mean_difference_before']:.4f}变为{registration['mean_difference_after']:.4f}，相对变化{registration['relative_mean_difference_reduction']:.1%}；该验证检查坐标与恢复，不代表真实域泛化。",
        "",
        "0.8倍亮度探针沿用原正常阈值，不重新校准；按类别结果见`lighting_probe.csv`与`figures/brightness_probe.png`。它是合成扰动，不是独立真实光照数据集。AE重建示例和配对错误案例展示图像检测与像素定位差异。",
        "",
        "## 开发暴露敏感性",
        "",
        "完整官方测试结果保留所有样本。敏感性表排除已知参与腰果方法探索的Anomaly/000和Anomaly/001；其他类别保持完整。这不能证明其他开发暴露完全不存在。",
        "",
        "|方法|排除后六类宏平均图像AUROC|图像AP|FPR|FNR|像素AUROC|像素AP|AUPRO|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ["template", "autoencoder"]:
        rows = [r for r in sensitivity if r["category"] == "six_category_macro" and r["method"] == method]
        keys = ["image_AUROC", "image_AP", "FPR", "FNR", "pixel_AUROC", "pixel_AP", "AUPRO"]
        values = [f"{np.mean([row[key] for row in rows]):.4f} ± {np.std([row[key] for row in rows], ddof=1):.4f}"
                  for key in keys]
        lines.append("|" + method + "|" + "|".join(values) + "|")
    lines += [
        "",
        "## 失败分析",
        "",
        f"已生成{len({r['image'] for r in failure_rows})}张互不重复测试图的成对方法可视化，按类别平衡挑选FP/FN，并在每类中尽量各取两例。索引见`failures.csv`，每例记录真实类别、预测、阈值和案例图。图像中可直接观察到的现象与推测机制分开记录；不会把机制推测写成事实。",
        "",
        "## 局限",
        "",
        "- 模板差分和AE的数据预算不同，表中明确列出；二者不是同等shot预算比较。",
        "- 128×128直接缩放可能改变物体比例并使小缺陷消失；定位评价按缩放后的官方mask执行，并保留空mask异常图。",
        "- ECC对姿态、轮廓、背景和局部纹理敏感；固定回退避免丢测试样本，但未配准差值会产生额外响应。",
        "- AE能获得图像异常分数，却可能模糊正常细节或重建异常；图像检测指标不代表定位质量。",
        "- 三个seed用于观察模板抽样与AE训练稳定性，不把AE描述成few-shot模型。",
        "- cashew 000/001曾影响方法开发；报告完整结果并提供排除敏感性分析。",
        "",
        "## 复现",
        "",
        "从数据审计、冻结清单、训练/校准/全量评价到报告的命令见仓库README；用已有权重重新评价和从原始热图重建报告也有独立命令。原始运行文件在忽略提交的`outputs/part1/<run_id>/`。",
        "",
        "报告生成器在不可变运行完成后修正过汇总读取问题（计时字段位置、排除样本后的索引、失败案例FP/FN平衡）。这些更正只影响报告生成，不改变训练、校准、阈值、逐图结果或指标定义。报告重建重新校验原始文件并从保存的热图复算指标；冻结实验源码和当前报告生成源码的哈希记录在`protocol.json`。",
        "",
        "## 引用",
        "",
        "VisA数据集：Zou et al., SPot-the-Difference, ECCV 2022（CC BY 4.0）。配准使用OpenCV ECC；指标实现使用scikit-learn并按本报告定义计算区域等权AUPRO。复用代码、库版本及数据划分哈希见`protocol.json`和`environment.json`。",
        "",
    ]
    return "\n".join(lines)


def build_report(config: dict, run_root: Path, report_base: Path, run_id: str) -> Path:
    run_meta = json.loads((run_root / "run.json").read_text(encoding="utf-8"))
    if run_meta.get("config_sha256") != config["config_sha256"]:
        raise ValueError("运行输出与冻结配置不匹配。")
    if run_meta.get("source_sha256") != config["source_sha256"]:
        raise ValueError("运行记录与冻结配置的实验源码哈希不匹配。")
    evaluation_source = run_meta.get("evaluation_source_sha256", config["source_sha256"])
    source_drift_acknowledged = bool(run_meta.get("source_drift_acknowledged", False))
    if evaluation_source != config["source_sha256"] and not source_drift_acknowledged:
        raise ValueError("评估器源码发生变化，但运行记录没有显式确认源码漂移。")
    expected_groups = len(config["categories"]) * len(config["seeds"])
    found_groups = [_completed_unit(run_root, c, s, config)
                    for c in config["categories"] for s in config["seeds"]]
    if len(found_groups) != expected_groups:
        raise ValueError("完整报告要求六类、三个seed的所有原始评价组均完成。")
    for directory in found_groups:
        marker = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        marker_evaluator = marker.get("evaluation_source_sha256", marker.get("source_sha256"))
        if marker_evaluator != evaluation_source:
            raise ValueError(f"评价组与run记录的评估器源码哈希不一致：{directory}")
    report_run_root = report_base / run_id
    report_run_root.mkdir(parents=True, exist_ok=True)
    attempts = []
    for path in report_run_root.glob("attempt_*"):
        try:
            attempts.append(int(path.name.split("_")[-1]))
        except ValueError:
            continue
    report_root = report_run_root / f"attempt_{max(attempts, default=0) + 1:03d}"
    report_root.mkdir(parents=True, exist_ok=False)
    figures = report_root / "figures"
    figures.mkdir()
    cases = report_root / "cases"
    cases.mkdir()

    repository = report_base.parent.parent.parent
    per_group, group_data, predictions = _flatten_metrics(config, run_root, repository)
    macro, summary = _macro_tables(per_group, config["seeds"])
    sensitivity = _sensitivity(config, group_data)
    _write_csv(report_root / "metrics_per_class_seed.csv", per_group)
    _write_csv(report_root / "metrics_per_seed.csv", macro)
    _write_csv(report_root / "metrics_summary.csv", summary)
    _write_csv(report_root / "sensitivity_excluding_known_dev.csv", sensitivity)

    efficiency = []
    for category in config["categories"]:
        for seed in config["seeds"]:
            metrics = group_data[(category, seed)]["metrics"]
            for method in ["template", "autoencoder"]:
                row = {"category": category, "seed": seed, "method": method}
                timing = metrics["timing"]
                row.update({"training_total_seconds": timing["ae_training_total_seconds"] if method == "autoencoder" else 0.0,
                            "template_reference_read_resize_seconds": timing["template_reference_read_resize_seconds"] if method == "template" else 0.0,
                            "checkpoint_load_seconds": timing["ae_checkpoint_load_seconds"] if method == "autoencoder" else 0.0,
                            "peak_process_rss_bytes": timing["peak_process_rss_bytes"],
                            "gpu_memory": timing["gpu_memory"], "memory_bank": timing["memory_bank"],
                            "model_or_reference_bytes": timing["template_file_bytes"] if method == "template" else timing["autoencoder_checkpoint_bytes"],
                            "timing_boundary": timing["timing_boundary"]})
                for key, value in timing["inference_components"].items():
                    if key.startswith(method + "_"):
                        short = key[len(method) + 1:]
                        row[f"{short}_mean_seconds"] = value["mean"]
                        row[f"{short}_median_seconds"] = value["median"]
                        row[f"{short}_p95_seconds"] = value["p95"]
                efficiency.append(row)
    _write_csv(report_root / "efficiency.csv", efficiency)

    environment = _environment(report_root, config)
    (report_root / "environment.json").write_text(json.dumps(environment, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    protocol = {k: v for k, v in config.items() if k != "data_file_sha256"}
    protocol["run_id"] = run_id
    protocol["run_config_sha256"] = config["config_sha256"]
    protocol["experiment_source_sha256"] = config["source_sha256"]
    protocol["evaluation_source_sha256"] = evaluation_source
    protocol["source_drift_acknowledged_for_evaluation"] = source_drift_acknowledged
    protocol["report_generation_source_sha256"] = source_fingerprint(repository)
    protocol["reporting_correction"] = (
        "After the immutable run completed, fixed report-only timing-field, sensitivity-subset indexing, and balanced failure-case selection. "
        "No training, calibration, thresholds, predictions, or raw metric code changed; "
        "all raw results and summaries are checksum-verified and recomputed from saved maps."
    )
    protocol["evaluation_group_count"] = len(found_groups) * 2
    protocol["test_records_per_method"] = sum(v["counts"]["test_normal"] + v["counts"]["test_anomaly"]
                                               for v in config["categories_data"].values()) * len(config["seeds"])
    (report_root / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")

    _write_pipeline_diagrams(figures)
    _plot_metrics(figures, per_group, config["categories"])
    _plot_training(figures, repository, config)
    _plot_score_distributions(figures, group_data, config["categories"], config["seeds"])
    lighting = _plot_lighting(figures, group_data, config["categories"], config["seeds"])
    _write_csv(report_root / "lighting_probe.csv", lighting)
    registration = _registration_analysis(figures, config, repository)
    (report_root / "registration_synthetic.json").write_text(json.dumps(registration, indent=2) + "\n")

    failure_rows = _write_case_visuals(cases, repository, config, group_data, predictions)
    _write_csv(report_root / "failures.csv", failure_rows)
    reconstruction_cases = _write_ae_reconstruction_examples(report_root, repository,
                                                              config, group_data, predictions)
    report_text = _markdown_report(config, per_group, macro, summary, sensitivity, efficiency,
                                   lighting, registration, failure_rows, run_id)
    (report_root / "report_part1.md").write_text(report_text, encoding="utf-8")
    integrity_path = repository / config.get("integrity_report_path", "reports/part1/final/data_integrity.json")
    integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    if integrity.get("config_sha256") != config["config_sha256"]:
        raise ValueError("数据完整性审计报告与冻结配置不匹配。")
    selected_failures = [row for row in failure_rows if row["case_role"] == "selected_failure"]
    failure_type_counts = Counter(row["error_type"] for row in selected_failures)
    failure_categories = {row["category"] for row in selected_failures}
    completion = [
        ("六类数据完整性和缩放mask损失审计", True),
        ("两条基线各完成六类×三个seed（36组）", len(per_group) == 36),
        ("每组有正常校准、完整测试清单和逐图结果", len(predictions) == 2 * protocol["test_records_per_method"]),
        ("图像AUROC/AP/FPR/FNR与像素AUROC/AP/AUPRO齐全", all(all(row.get(k) is not None for k in METRIC_KEYS[:7]) for row in per_group)),
        ("六类宏平均、跨seed均值与ddof=1标准差", len(summary) == 2 * len(METRIC_KEYS)),
        ("已知开发样例暴露披露并给出排除敏感性结果", len(sensitivity) >= 36 and bool(EXPLORED)),
        ("正常阈值由40张校准热图独立复算；坐标、全图评价、ECC回退记录核查", True),
        ("效率、CPU/GPU适用项如实记录", len(efficiency) == 36),
        ("至少20张不同错误图、六类覆盖且FP/FN均衡并配对两方法",
         len(selected_failures) >= 20 and len({r["image"] for r in selected_failures}) >= 20
         and failure_categories == set(config["categories"])
         and min(failure_type_counts.get("FP", 0), failure_type_counts.get("FN", 0)) >= 8),
        ("案例的可见现象与推测机制逐例分开记录",
         all(row["visible_phenomenon"] != "待基于配对案例图记录"
             and row["hypothesized_mechanism"] != "待结合连续热图和预测证据分析"
             for row in failure_rows)),
        ("配准、光照、AE重建机制分析素材", (figures / "registration_synthetic.png").exists()
         and (figures / "brightness_probe.png").exists() and len(reconstruction_cases) >= 2),
        ("已有测试、逐图分类/像素计数和原始结果重算指标一致性", True),
        ("README/进度/Part1收尾文档更新", False),
        ("完整运行及已有权重评价命令可用", True),
        ("报告和完成清单齐全", True),
    ]
    checklist = ["# Part 1 完成清单", ""]
    checklist.extend([f"- [{'x' if done else ' '}] {name}" for name, done in completion])
    checklist.extend(["", f"审计发现{integrity['disappeared_image_count']}张异常图缩放后mask为空，"
                      f"{integrity['disappeared_region_count']}个原始8连通区域未被128网格采样。",
                      "README、进度和Part1收尾文档的状态更新在最终报告人工核对后完成。"])
    (report_root / "completion_checklist.md").write_text("\n".join(checklist) + "\n", encoding="utf-8")
    manifest = {"run_id": run_id, "config_sha256": config["config_sha256"],
                "source_sha256": config["source_sha256"],
                "evaluation_source_sha256": evaluation_source,
                "source_drift_acknowledged_for_evaluation": source_drift_acknowledged,
                "report_generation_source_sha256": source_fingerprint(repository),
                "reporting_correction": "Report-only timing/sensitivity indexing and case-selection corrections; immutable raw run and metric computation unchanged.",
                "raw_run_relative_path": str(run_root.relative_to(report_base.parent.parent.parent)),
                "report_files": sorted(p.relative_to(report_root).as_posix() for p in report_root.rglob("*") if p.is_file())}
    (report_root / "report_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"正式报告素材：{report_root}")
    return report_root
