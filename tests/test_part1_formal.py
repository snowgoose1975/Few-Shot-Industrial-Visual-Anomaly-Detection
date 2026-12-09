"""Contracts for the formal six-category Part 1 protocol."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from intro_to_cv.baselines.autoencoder.model import Autoencoder
from intro_to_cv.experiments.formal import (
    CATEGORIES,
    SEEDS,
    _morphology,
    _load_evaluation_config,
    _pixel_threshold_metrics,
    _template_map,
    audit_and_build_config,
    canonical_sha256,
)


class FormalPart1Contracts(unittest.TestCase):
    def test_existing_weight_evaluation_requires_explicit_source_drift_acknowledgment(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "frozen.json"
            config = {"source_sha256": "frozen-source"}
            config["config_sha256"] = canonical_sha256(config)
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with patch("intro_to_cv.experiments.formal.source_fingerprint",
                       return_value="current-evaluator"):
                with self.assertRaisesRegex(ValueError, "allow-source-drift"):
                    _load_evaluation_config(config_path, Path(directory), allow_source_drift=False)
                loaded, evaluator_hash, drift = _load_evaluation_config(
                    config_path, Path(directory), allow_source_drift=True)
            self.assertEqual(loaded["source_sha256"], "frozen-source")
            self.assertEqual(evaluator_hash, "current-evaluator")
            self.assertTrue(drift)

    def test_identity_template_map_is_finite_and_test_sized(self):
        rng = np.random.default_rng(15)
        image = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        anomaly_map, metadata = _template_map(image, image.copy())
        self.assertEqual(anomaly_map.shape, (128, 128))
        self.assertTrue(np.isfinite(anomaly_map).all())
        self.assertGreaterEqual(metadata["coverage_fraction"], 0.8)
        self.assertLess(float(anomaly_map.max()), 1e-5)

    def test_template_morphology_keeps_pre_and_post_versions(self):
        prediction = np.zeros((15, 15), dtype=np.uint8)
        prediction[7, 7] = 1
        opened, final = _morphology(prediction)
        self.assertEqual(opened.shape, prediction.shape)
        self.assertEqual(final.shape, prediction.shape)
        self.assertEqual(int(opened.sum()), 0)
        self.assertEqual(int(final.sum()), 0)

    def test_fixed_pixel_counts_cover_entire_mask(self):
        masks = np.zeros((2, 4, 4), dtype=np.uint8)
        masks[1, 0, 0] = 1
        predictions = np.zeros_like(masks)
        predictions[1, 0, 0] = 1
        predictions[0, 1, 1] = 1
        result = _pixel_threshold_metrics(masks, predictions)
        self.assertEqual(result["pixel_TP"], 1)
        self.assertEqual(result["pixel_FP"], 1)
        self.assertEqual(result["pixel_FN"], 0)
        self.assertEqual(result["pixel_TN"], 30)

    def test_ae_cpu_inference_is_repeatable_and_finite(self):
        torch.manual_seed(11)
        model = Autoencoder().cpu().eval()
        image = torch.rand(1, 3, 128, 128)
        with torch.inference_mode():
            first = model(image)
            second = model(image)
        self.assertEqual(tuple(first.shape), (1, 3, 128, 128))
        self.assertTrue(bool(torch.isfinite(first).all()))
        self.assertTrue(torch.equal(first, second))

    def test_prepare_selects_disjoint_official_train_calibration_and_seed_templates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "split_csv").mkdir()
            rows = []
            rng = np.random.default_rng(5)
            for category in CATEGORIES:
                for index in range(45):
                    image = f"{category}/train_{index:03d}.png"
                    (root / category).mkdir(exist_ok=True)
                    cv2.imwrite(str(root / image), rng.integers(0, 256, (32, 40, 3), dtype=np.uint8))
                    rows.append({"object": category, "split": "train", "label": "normal",
                                 "image": image, "mask": ""})
                for label, index in [("normal", 0), ("anomaly", 0)]:
                    image = f"{category}/test_{label}.png"
                    cv2.imwrite(str(root / image), rng.integers(0, 256, (32, 40, 3), dtype=np.uint8))
                    mask_path = ""
                    if label == "anomaly":
                        mask_path = f"{category}/mask.png"
                        mask = np.zeros((32, 40), dtype=np.uint8)
                        mask[10:14, 10:14] = 2
                        cv2.imwrite(str(root / mask_path), mask)
                    rows.append({"object": category, "split": "test", "label": label,
                                 "image": image, "mask": mask_path})
            with (root / "split_csv/1cls.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["object", "split", "label", "image", "mask"])
                writer.writeheader()
                writer.writerows(rows)
            repository = Path(__file__).resolve().parents[1]
            config, integrity = audit_and_build_config(root, repository)
            for category in CATEGORIES:
                split = config["categories_data"][category]
                self.assertEqual(len(split["calibration_images"]), 40)
                self.assertEqual(len(split["ae_train_images"]), 5)
                self.assertEqual(len(set(split["template_by_seed"].values())), len(SEEDS))
                self.assertFalse(set(split["calibration_images"]) & set(split["ae_train_images"]))
                self.assertEqual(split["counts"]["test_normal"], 1)
                self.assertEqual(split["counts"]["test_anomaly"], 1)
            self.assertEqual(integrity["all_anomaly_masks_checked"], len(CATEGORIES))
            self.assertTrue(all(m["raw_mask_values"].get("2", 0) > 0 for m in integrity["anomaly_mask_records"]))
            self.assertEqual(config["config_sha256"], integrity["config_sha256"])


if __name__ == "__main__":
    unittest.main()
