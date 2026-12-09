"""Regression tests for label-free routing, normalized search, and batch self-exclusion."""

import unittest
from collections import Counter
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import faiss
import numpy as np
import torch
from PIL import Image

from run_adaptive_resolution import (Bank, Query, admit, bounded_keys, common_shape,
                                     pixel_metrics_fingerprint, predict_batch, route_indices)


class FakeBank:
    device = torch.device('cpu')

    def __init__(self, resolution):
        self.resolution = resolution
        self.added = set()
        self.searches = []

    def lookup(self, query):
        index = int(query.features[0, 0])
        self.searches.append(index)
        if self.resolution == 224:
            return np.array([[9 if index == 1 else 0]])
        if self.resolution == 896:
            return np.array([[.75]])
        if index in self.added:
            raise AssertionError(f'Admission leaked into own final score: {index}')
        return np.array([[index/2 if self.added else index]])

    def extend(self, batches):
        self.added.update(int(batch[0, 0]) for batch in batches)


class FakeEncoder:
    def __init__(self):
        self.calls = Counter()

    def extract(self, index, resolution, query):
        self.calls[index, resolution] += 1
        return Query(np.array([[index]]), np.array([True]), (1, 1))


class AdaptiveResolutionTest(unittest.TestCase):
    def test_pixel_metric_cache_fingerprint_tracks_predictions_and_ground_truth(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/'run'
            data = Path(temporary)/'data'
            output.mkdir(); (data/'toy/ground_truth/bad').mkdir(parents=True)
            (data/'toy/test/bad').mkdir(parents=True)
            prediction = output/'toy.npz'; prediction.write_bytes(b'prediction-v1')
            mask = data/'toy/ground_truth/bad/sample.png'; mask.write_bytes(b'mask-v1')
            image = data/'toy/test/bad/sample.JPG'; Image.new('RGB', (3, 2)).save(image)
            prediction_stat = prediction.stat(); mask_stat = mask.stat(); image_stat = image.stat()
            rows = [{'sample':'bad/sample.JPG', 'label':1, 'pixel_scales':[448]}]
            config = {'mode':'threshold_iter', 'data_root':str(data), 'objects':['toy']}
            first = pixel_metrics_fingerprint(output, config, 'toy', rows, data, use_448=False)
            rows[0]['pixel_scales'] = [224, 448, 896]
            self.assertNotEqual(first, pixel_metrics_fingerprint(output, config, 'toy', rows, data, False))
            rows[0]['pixel_scales'] = [448]
            prediction.write_bytes(b'prediction-v2')
            os.utime(prediction, ns=(prediction_stat.st_atime_ns, prediction_stat.st_mtime_ns))
            self.assertNotEqual(first, pixel_metrics_fingerprint(output, config, 'toy', rows, data, False))
            prediction.write_bytes(b'prediction-v1')
            os.utime(prediction, ns=(prediction_stat.st_atime_ns, prediction_stat.st_mtime_ns))
            mask.write_bytes(b'mask-v2')
            os.utime(mask, ns=(mask_stat.st_atime_ns, mask_stat.st_mtime_ns))
            self.assertNotEqual(first, pixel_metrics_fingerprint(output, config, 'toy', rows, data, False))
            mask.write_bytes(b'mask-v1')
            os.utime(mask, ns=(mask_stat.st_atime_ns, mask_stat.st_mtime_ns))
            Image.new('RGB', (4, 2)).save(image)
            os.utime(image, ns=(image_stat.st_atime_ns, image_stat.st_mtime_ns))
            self.assertNotEqual(first, pixel_metrics_fingerprint(output, config, 'toy', rows, data, False))

    def test_exact_normalized_search_matches_faiss(self):
        rng = np.random.default_rng(0)
        keys = rng.normal(size=(8300, 8)).astype(np.float32)
        queries = rng.normal(size=(520, 8)).astype(np.float32)
        actual = Bank(keys, torch.device('cpu')).distances(queries)
        faiss.normalize_L2(keys)
        faiss.normalize_L2(queries)
        expected = faiss.IndexFlatL2(keys.shape[1])
        expected.add(keys)
        np.testing.assert_allclose(actual, expected.search(queries, 1)[0][:, 0]/2, atol=5e-7)

    def test_stable_ties_and_strict_budget(self):
        self.assertEqual(route_indices([1]*20, .05, .30), ([19], [0, 1, 2, 3, 4, 5]))
        self.assertEqual(route_indices([1]*19, .05, 0), ([], []))
        self.assertEqual(route_indices([3, 1, 2, 5], .5, .5), ([0, 3], [1, 2]))

    def test_gate_and_patch_cap(self):
        query = Query(np.arange(10).reshape(-1, 1), np.arange(10) % 2 == 0, (2, 5))
        np.testing.assert_array_equal(bounded_keys(query, 3).ravel(), [0, 4, 8])
        self.assertTrue(admit(query, .4, .4))
        self.assertFalse(admit(query, .5, .4))
        self.assertFalse(admit(query, 0, None))
        query.usable_for_admission = False
        self.assertFalse(admit(query, 0, .4))

    def test_one_round_only_and_no_self_match(self):
        banks = {resolution: FakeBank(resolution) for resolution in (224, 448, 896)}
        encoder = FakeEncoder()
        args = SimpleNamespace(mode='adaptive', high_fraction=.2, low_fraction=.4,
                               max_added_images=2, patches_per_image=1)
        with patch('run_adaptive_resolution.read_rgb', side_effect=lambda index: index):
            rows, maps, _, _ = predict_batch(encoder, banks, list(range(5)), {224: 1, 448: 1}, args)
        self.assertEqual(banks[224].added, {0})
        self.assertEqual(banks[448].added, {0})
        self.assertEqual(banks[896].added, set())
        self.assertEqual(banks[448].searches, [0, 1, 2, 3, 4, 1, 2, 3])
        self.assertEqual(banks[224].searches, [0, 1])
        self.assertEqual(banks[896].searches, [4])
        self.assertEqual(encoder.calls, Counter({(index, 448): 1 for index in range(5)}
                                                | {(0, 224): 1, (1, 224): 1, (4, 896): 1}))
        self.assertEqual([row['score_final'] for row in rows], [0., .5, 1., 1.5, 4.])
        self.assertEqual([row['route'] for row in rows],
                         ['admitted', 'rejected_224_gate+rescored', 'rescored_448', 'rescored_448', 'refined_896'])
        self.assertEqual(set(maps), {(0, 448), (1, 448), (2, 448), (3, 448), (4, 896)})

    def test_stops_extra_224_forwards_at_capacity(self):
        banks = {resolution: FakeBank(resolution) for resolution in (224, 448, 896)}
        args = SimpleNamespace(mode='adaptive', high_fraction=.2, low_fraction=.4,
                               max_added_images=1, patches_per_image=1)
        with patch('run_adaptive_resolution.read_rgb', side_effect=lambda index: index):
            rows, _, _, _ = predict_batch(FakeEncoder(), banks, list(range(5)), {224: 1, 448: 1}, args)
        self.assertEqual(banks[224].searches, [0])
        self.assertEqual(rows[1]['route'], 'skipped_capacity+rescored')

    def test_all_modes_and_fail_closed(self):
        for mode, expected in [('base448', [448]), ('route896', [896]),
                               ('adaptive', [896]), ('mean3', [224, 448, 896])]:
            with self.subTest(mode=mode):
                banks = {resolution: FakeBank(resolution) for resolution in (224, 448, 896)}
                args = SimpleNamespace(mode=mode, high_fraction=.5, low_fraction=.5,
                                       max_added_images=1, patches_per_image=1)
                with patch('run_adaptive_resolution.read_rgb', side_effect=lambda index: index):
                    rows, _, _, _ = predict_batch(FakeEncoder(), banks, [0, 1], {224: 1, 448: None}, args)
                self.assertEqual(rows[1]['pixel_scales'], expected)
                self.assertFalse(banks[448].added)
                if mode == 'mean3':
                    self.assertAlmostEqual(rows[1]['score_final'], (1+9+.75)/3)
                if mode == 'adaptive':
                    self.assertEqual(rows[0]['route'], 'rejected_448_gate')
                    self.assertFalse(banks[224].searches)

    def test_common_observed_geometry(self):
        self.assertEqual(common_shape((100, 150)), (100, 150))
        self.assertEqual(common_shape((100, 109)), (100, 106))
        self.assertEqual(common_shape((109, 100)), (106, 100))

    def test_threshold_rounds_reuse_features_and_refine_only_final_alarms(self):
        class Initial448(FakeBank):
            keys = torch.zeros((1, 1))

            def lookup(self, query):
                return super().lookup(query).astype(float)

        class Delta:
            def __init__(self, keys, device):
                self.keys = torch.from_numpy(keys)

            def lookup(self, query):
                index = int(query.features[0, 0])
                admitted_now = set(self.keys[:, 0].tolist())
                self_test.assertNotIn(index, admitted_now)
                return np.array([[.25 if 0 in admitted_now and index == 2 else index]], dtype=float)

        self_test = self
        banks = {224: FakeBank(224), 448: Initial448(448), 896: FakeBank(896)}
        encoder = FakeEncoder()
        args = SimpleNamespace(mode='threshold_iter', rounds=3, max_added_images=1, patches_per_image=1)
        audit = {}
        with (patch('run_adaptive_resolution.read_rgb', side_effect=lambda index: index),
              patch('run_adaptive_resolution.Bank', Delta)):
            rows, maps, _, _ = predict_batch(encoder, banks, list(range(4)), {224: 1, 448: 1}, args, audit)
        self.assertEqual([entry['added'] for entry in audit['rounds']], [1, 1, 0])
        self.assertEqual(banks[224].searches, [0, 2, 1])
        self.assertEqual(banks[224].added, {0, 2})
        self.assertEqual(banks[448].searches, [0, 1, 2, 3])
        self.assertEqual(banks[896].searches, [3])
        self.assertEqual([row['alarm'] for row in rows], [False, False, False, True])
        self.assertEqual([row['admission_round'] for row in rows], [1, None, 2, None])
        self.assertEqual([row['verify224_round'] for row in rows], [1, 3, 2, None])
        self.assertEqual([row['passed224'] for row in rows], [True, False, True, None])
        self.assertEqual([row['score_448_at_verify224'] for row in rows], [0, 1, .25, None])
        self.assertEqual([row['score_final'] for row in rows], [0, 1, .25, 3])
        self.assertEqual(encoder.calls, Counter({(index, 448): 1 for index in range(4)}
                                                | {(0, 224): 1, (1, 224): 1, (2, 224): 1, (3, 896): 1}))
        self.assertIn((3, 448), maps)
        self.assertIn((3, 896), maps)

    def test_threshold_zero_capacity_keeps_routing_without_verification(self):
        banks = {res: FakeBank(res) for res in (224, 448, 896)}
        args = SimpleNamespace(mode='threshold_iter', rounds=3, max_added_images=0, patches_per_image=1)
        audit = {}
        with patch('run_adaptive_resolution.read_rgb', side_effect=lambda index: index):
            rows, _, _, _ = predict_batch(FakeEncoder(), banks, list(range(4)), {224: 1, 448: 1}, args, audit)
        self.assertEqual(audit['rounds'], [])
        self.assertFalse(banks[224].searches)
        self.assertEqual(banks[896].searches, [2, 3])
        self.assertEqual([row['score_final'] for row in rows], [0, 1, 2, 3])

    def test_incremental_min_is_full_union(self):
        rng = np.random.default_rng(17)
        device = torch.device('cpu')
        original, additions, features = [rng.normal(size=(15, 8)).astype(np.float32) for _ in range(3)]
        query = Query(features, np.arange(len(features)) % 2 == 0, (3, 5))
        initial = Bank(original, device)
        full = Bank(np.concatenate([original, additions]), device)
        incremental = np.minimum(initial.lookup(query), Bank(additions, device).lookup(query))
        np.testing.assert_allclose(incremental, full.lookup(query), atol=5e-7)


if __name__ == '__main__':
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    unittest.main()
