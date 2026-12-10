"""Run VisA resolution strategies with label-free prediction and separate evaluation."""

import argparse
import hashlib
import json
import math
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_resolution_fusion import CLASSES, RESOLUTIONS, atomic_json, resized_shape, restore, table
from fit_reference_only_calibration import ANGLES, heldout_groups, patch_footprints
from run_assignment_protocol import image_content_manifest, references
from src.backbones import get_model
from src.post_eval import _ranked_pixel_metrics, mean_top1p
from src.utils import dists2map, get_dataset_info, rotate_image

MODES = ('base448', 'route896', 'adaptive', 'mean3', 'threshold_iter')
SCALES = {'base448': (448,), 'route896': (448, 896), 'adaptive': RESOLUTIONS, 'mean3': RESOLUTIONS,
          'threshold_iter': RESOLUTIONS}
FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def score(patch):
    return float(mean_top1p(patch.ravel()))


@dataclass
class Query:
    features: np.ndarray
    mask: np.ndarray
    grid: tuple
    usable_for_admission: bool = True

    @property
    def keys(self):
        return self.features[self.mask]


class Encoder:
    def __init__(self, model, masking):
        self.model = model
        self.masking = masking

    def extract(self, image, resolution, query=False):
        self.model.transform.transforms[0].size = resolution
        tensor, grid = self.model.prepare_image(image)
        features = self.model.extract_features(tensor).astype(np.float32, copy=False)
        mask = np.ones(len(features), dtype=bool)
        usable = True
        if query and self.masking:
            np.random.seed(0)
            mask = self.model.compute_background_mask(features, grid, threshold=10, masking_type=True)
            usable = bool(mask.any())
            if not usable:
                mask = np.ones(len(features), dtype=bool)
        return Query(features, mask, grid, usable)


class Bank:
    def __init__(self, keys, device):
        self.device = device
        self.keys = self.normalize(keys)

    def normalize(self, vectors):
        return torch.nn.functional.normalize(torch.as_tensor(vectors, dtype=torch.float32, device=self.device), dim=1)

    def extend(self, batches):
        if batches:
            self.keys = torch.cat((self.keys, self.normalize(np.concatenate(batches))))

    def distances(self, vectors):
        queries = self.normalize(vectors)
        chunks = []
        for block in queries.split(512):
            best = torch.full((len(block),), -1., device=self.device)
            for keys in self.keys.split(8192):
                best = torch.maximum(best, (block @ keys.T).amax(dim=1))
            chunks.append((1 - best).clamp_(0, 2))
        return torch.cat(chunks).cpu().numpy()

    def lookup(self, query):
        patch = np.zeros(len(query.mask), dtype=np.float64)
        patch[query.mask] = self.distances(query.keys)
        return patch.reshape(query.grid)


def build_bank(encoder, images, resolution, rotation, device, calibrate):
    views = []
    for source, image in enumerate(images):
        for angle in ANGLES if rotation else (0,):
            view = encoder.extract(rotate_image(image, angle) if rotation else image, resolution,
                                   query=calibrate and angle == 0)
            item = {'source': source, 'angle': angle, 'features': view.features,
                    'query_mask': view.mask if view.usable_for_admission else np.zeros_like(view.mask)}
            if calibrate and len(images) == 1:
                item['boxes'], item['valid'] = patch_footprints(image.shape[:2], view.grid, resolution, angle)
            views.append(item)
    features = np.concatenate([view['features'] for view in views])
    threshold, coverage = None, []
    if calibrate:
        original = [view for view in views if view['angle'] == 0]
        held = [np.zeros(len(view['features']), dtype=np.float64) for view in original]
        seen = [np.zeros(len(view['features']), dtype=bool) for view in original]
        for view, query_mask, bank_mask, _ in heldout_groups(views, len(images), images[0].shape[:2], resolution):
            if query_mask.any() and bank_mask.any():
                source = view['source']
                held[source][query_mask] = Bank(features[bank_mask], device).distances(view['features'][query_mask])
                seen[source][query_mask] = True
        coverage = [float(mask.sum()/max(1, view['query_mask'].sum())) for mask, view in zip(seen, original)]
        if all(mask.sum() >= max(1, int(len(mask)*.01)) for mask in seen):
            threshold = max(score(values) for values in held)
    return Bank(features, device), threshold, coverage


def route_indices(values, high_fraction, low_fraction):
    ordered = sorted(range(len(values)), key=lambda index: values[index])
    n_high = math.floor(len(ordered) * high_fraction)
    n_low = min(len(ordered)-n_high, math.floor(len(ordered) * low_fraction))
    return ordered[-n_high:] if n_high else [], ordered[:n_low]


def admit(query, value, threshold):
    return query.usable_for_admission and threshold is not None and np.isfinite(value) and value <= threshold


def bounded_keys(query, count):
    foreground = np.flatnonzero(query.mask)
    selection = np.linspace(0, len(foreground)-1, min(count, len(foreground)), dtype=int)
    return query.features[foreground[selection]]


def iterate_threshold(encoder, banks, files, gates, args, rows, maps, cached, timings, audit):
    admitted, rejected224 = set(), set()
    added224 = []
    rounds = []
    threshold = gates[448]
    if threshold is None:
        raise ValueError('Cannot set an alarm threshold from these held-out 448 references.')
    timings.update(verify224_s=0., update_rescore_s=0.)
    for number in range(1, args.rounds+1):
        if args.max_added_images == 0 or gates[224] is None or len(admitted) == len(rows):
            break
        start = perf_counter()
        candidates = sorted(
            (index for index, row in enumerate(rows)
             if index not in admitted and index not in rejected224 and
             admit(cached[index], row['score_final'], threshold)),
            key=lambda index: rows[index]['score_final'])
        new448 = []
        verified = 0
        for index in candidates:
            if len(new448) >= args.max_added_images:
                break
            check = encoder.extract(read_rgb(files[index]), 224, query=True)
            value = score(banks[224].lookup(check))
            verified += 1
            accepted = admit(check, value, gates[224])
            rows[index].update(score_224=value, verify224_round=number,
                               score_448_at_verify224=rows[index]['score_final'],
                               mask_fallback_224=not check.usable_for_admission,
                               passed224=bool(accepted))
            if not accepted:
                rejected224.add(index)
                continue
            admitted.add(index)
            rows[index].update(route='admitted', admission_round=number)
            added224.append(bounded_keys(check, args.patches_per_image))
            new448.append(bounded_keys(cached[index], args.patches_per_image))
        timings['verify224_s'] += perf_counter()-start
        entry = dict(round=number, eligible=len(candidates), verified224=verified, added=len(new448),
                     rescored448=0)
        rounds.append(entry)
        if not new448:
            break

        start = perf_counter()
        delta = Bank(np.concatenate(new448), banks[448].device)
        added_keys = delta.keys
        for index, row in enumerate(rows):
            if index not in admitted:
                patch = maps[index, 448]
                np.minimum(patch, delta.lookup(cached[index]), out=patch)
                row.update(score_final=score(patch), route='rescored_448',
                           rescore_count=row['rescore_count']+1)
                entry['rescored448'] += 1
        banks[448].keys = torch.cat((banks[448].keys, added_keys))
        synchronize(banks[448].device)
        timings['update_rescore_s'] += perf_counter()-start
    start = perf_counter()
    banks[224].extend(added224)
    synchronize(banks[224].device)
    timings['update_rescore_s'] += perf_counter()-start
    audit['rounds'] = rounds
    audit['alarm_threshold_448'] = threshold
    audit['calibrated_224'] = gates[224] is not None

    for row in rows:
        row['alarm'] = row['score_final'] > threshold
        if row['route'] == 'admitted' and row['alarm']:
            raise AssertionError('An admitted image cannot exceed the fixed 448 gate.')
    alarms = [index for index, row in enumerate(rows) if row['alarm']]
    synchronize(banks[448].device)
    audit['pre_refine_s'] = perf_counter()-audit.pop('test_start')
    print(f'Rounds: {rounds}; 896 calls: {len(alarms)}/{len(rows)}', flush=True)
    start = perf_counter()
    for index in tqdm(alarms, desc='896 after final alarm'):
        query = encoder.extract(read_rgb(files[index]), 896, query=True)
        patch = maps[index, 896] = banks[896].lookup(query)
        rows[index].update(score_896=score(patch), route='refined_896', pixel_scales=[896])
    timings['other_scales_s'] = perf_counter()-start


def predict_batch(encoder, banks, files, gates, args, audit=None):
    if audit is None:
        audit = {}
    if args.mode == 'threshold_iter':
        audit['test_start'] = perf_counter()
    rows, maps, cached = [], {}, {}
    timings = dict(first448_s=0., other_scales_s=0.)
    for index, path in enumerate(tqdm(files, desc='Full 3-scale mean' if args.mode == 'mean3' else '448 first pass')):
        start = perf_counter()
        image = read_rgb(path)
        query = encoder.extract(image, 448, query=True)
        patch = maps[index, 448] = banks[448].lookup(query)
        value = score(patch)
        if not np.isfinite(value):
            raise ValueError(f'Non-finite 448 score: {path}')
        row = dict(score_initial_448=value, score_final=value, route='fixed_448',
                   score_224=None, score_896=None, pixel_scales=[448],
                   mask_fallback_448=not query.usable_for_admission)
        if args.mode in ('adaptive', 'threshold_iter'):
            cached[index] = query
        if args.mode == 'threshold_iter':
            row.update(admission_round=None, rescore_count=0, verify224_round=None,
                       score_448_at_verify224=None, mask_fallback_224=None, passed224=None)
        timings['first448_s'] += perf_counter()-start
        if args.mode == 'mean3':
            start = perf_counter()
            for resolution in (224, 896):
                query = encoder.extract(image, resolution, query=True)
                patch = maps[index, resolution] = banks[resolution].lookup(query)
                row[f'score_{resolution}'] = score(patch)
            row.update(score_final=(row['score_initial_448']+row['score_224']+row['score_896'])/3,
                       route='mean3', pixel_scales=list(RESOLUTIONS))
            timings['other_scales_s'] += perf_counter()-start
        rows.append(row)
    cache_bytes = sum(query.features.nbytes + query.mask.nbytes for query in cached.values())
    if args.mode == 'threshold_iter':
        iterate_threshold(encoder, banks, files, gates, args, rows, maps, cached, timings, audit)
        return rows, maps, timings, cache_bytes

    high, low = [], []
    if args.mode in ('adaptive', 'route896'):
        start = perf_counter()
        high, low = route_indices([row['score_initial_448'] for row in rows], args.high_fraction,
                                  args.low_fraction if args.mode == 'adaptive' else 0)
        for index in tqdm(high, desc='896 refinement'):
            query = encoder.extract(read_rgb(files[index]), 896, query=True)
            patch = maps[index, 896] = banks[896].lookup(query)
            rows[index].update(score_896=score(patch), route='refined_896', pixel_scales=[896])
            del maps[index, 448]
        timings['other_scales_s'] = perf_counter()-start

    start = perf_counter()
    additions = {224: [], 448: []}
    admitted = set()
    for index in tqdm(low, desc='224 verification', disable=not low):
        row = rows[index]
        if len(admitted) >= args.max_added_images:
            row['route'] = 'skipped_capacity'
            continue
        row['route'] = 'rejected_448_gate'
        query = cached[index]
        if not admit(query, row['score_initial_448'], gates[448]):
            continue
        check = encoder.extract(read_rgb(files[index]), 224, query=True)
        row['score_224'] = score(banks[224].lookup(check))
        row['route'] = 'rejected_224_gate'
        if not admit(check, row['score_224'], gates[224]):
            continue
        admitted.add(index)
        row['route'] = 'admitted'
        additions[224].append(bounded_keys(check, args.patches_per_image))
        additions[448].append(bounded_keys(query, args.patches_per_image))
    timings['verify224_s'] = perf_counter()-start

    start = perf_counter()
    if admitted:
        for resolution, batches in additions.items():
            banks[resolution].extend(batches)
        synchronize(banks[448].device)
        excluded = admitted.union(high)
        candidates = set(low)
        for index, row in enumerate(tqdm(rows, desc='Updated 448 lookup')):
            if index not in excluded:
                patch = maps[index, 448] = banks[448].lookup(cached[index])
                row.update(score_final=score(patch), route='rescored_448' if index not in candidates
                           else row['route']+'+rescored')
    timings['update_rescore_s'] = perf_counter()-start
    return rows, maps, timings, cache_bytes


def image_paths(test_dir, limit):
    paths = [path for path in test_dir.glob('*/*') if path.is_file() and path.suffix.lower() in FORMATS]
    paths.sort(key=lambda path: hashlib.sha256(path.relative_to(test_dir).as_posix().encode()).digest())
    return paths[:limit] if limit else paths


def predict(args):
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise SystemExit(f'Device unavailable: {device}. Use an allocated GPU or --device cpu for smoke tests.')
    data = args.data_root.resolve()
    args.objects = list(dict.fromkeys(args.objects))
    plan = (json.loads(args.reference_manifest.read_text()) if args.reference_manifest else
            references(data, args.objects, [args.shot], [args.seed]))
    jobs = {}
    for cls in args.objects:
        chosen = plan['references'][f'{cls}/{args.shot}/{args.seed}']
        if len(chosen) != args.shot or len(set(chosen)) != args.shot or any(Path(name).name != name for name in chosen):
            raise ValueError(f'Invalid reference list for {cls}')
        paths = [data/cls/'train/good'/name for name in chosen]
        files = image_paths(data/cls/'test', args.limit)
        if not all(path.is_file() for path in paths) or not files:
            raise ValueError(f'Missing selected supports or test images: {cls}')
        for name, path in zip(chosen, paths):
            expected = plan.get('support_sha256', {}).get(f'{cls}/{name}')
            if expected is None or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Support image content differs from reference manifest: {cls}/{name}')
        jobs[cls] = (paths, files)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                if key not in ('resume', 'stage', 'image_only', 'pixel_variant')}
    config = dict(settings, data_root=str(data), torch_version=torch.__version__,
                  device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                  protocol='batch-transductive' if args.mode in ('adaptive', 'threshold_iter') else
                  'unlabeled-batch-routing' if args.mode == 'route896' else 'fixed-bank',
                  references={cls: [path.name for path in paths] for cls, (paths, _) in jobs.items()},
                  support_sha256={f'{cls}/{path.name}': plan['support_sha256'][f'{cls}/{path.name}']
                                  for cls, (paths, _) in jobs.items() for path in paths},
                  test_images={cls: image_content_manifest(data/cls/'test', files)
                               for cls, (_, files) in jobs.items()})
    sources = (Path(__file__), ROOT/'src/backbones.py', ROOT/'src/utils.py', ROOT/'src/post_eval.py',
               ROOT/'tools/fit_reference_only_calibration.py', ROOT/'tools/evaluate_resolution_fusion.py',
               ROOT/'tools/run_assignment_protocol.py')
    config['source_sha256'] = hashlib.sha256(b''.join(path.read_bytes() for path in sources)).hexdigest()
    manifest = args.output/'run.json'
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text()) != config:
            raise ValueError(f'Prediction settings differ; choose a fresh output: {args.output}')
    else:
        atomic_json(manifest, config)
    jobs = {cls: job for cls, job in jobs.items() if
            not ((args.output/f'{cls}.json').is_file() and (args.output/f'{cls}.npz').is_file())}
    if not jobs:
        print(f'All class predictions already saved: {args.output}', flush=True)
        return
    torch.set_float32_matmul_precision('highest')
    model = get_model('dinov2_vits14', str(device), smaller_edge_size=448)
    _, _, masks, rotations = get_dataset_info('VisA', 'agnostic')
    for cls, (paths, files) in jobs.items():
        print(f'{cls}: {len(paths)} support, {len(files)} test images, {args.mode}', flush=True)
        encoder = Encoder(model, masks[cls])
        sample = read_rgb(paths[0])
        with torch.inference_mode():
            for _ in range(args.warmup):
                for resolution in SCALES[args.mode]:
                    encoder.extract(sample, resolution)
            synchronize(device)
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            images = [read_rgb(path) for path in paths]
            banks, gates, coverage, scale_bank_s = {}, {}, {}, {}
            for resolution in SCALES[args.mode]:
                scale_start = perf_counter()
                banks[resolution], gates[resolution], coverage[resolution] = build_bank(
                    encoder, images, resolution, rotations[cls], device,
                    args.mode in ('adaptive', 'threshold_iter') and resolution in (224, 448))
                synchronize(device)
                scale_bank_s[resolution] = perf_counter()-scale_start
            build_s = perf_counter()-start
            initial = {res: len(bank.keys) for res, bank in banks.items()}
            start = perf_counter()
            audit = {}
            rows, maps, timings, cache_bytes = predict_batch(encoder, banks, files, gates, args, audit)
            synchronize(device)
            test_s = perf_counter()-start
            final = {res: len(bank.keys) for res, bank in banks.items()}
            peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
            reserved = torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None
            del banks
        for row, path in zip(rows, files):
            row['sample'] = path.relative_to(data/cls/'test').as_posix()
        if any(not np.isfinite(patch).all() for patch in maps.values()):
            raise ValueError(f'Non-finite patch distances: {cls}')
        temporary = args.output/f'{cls}.tmp.npz'
        np.savez(temporary, **{f'{index}_{res}': patch for (index, res), patch in maps.items()})
        temporary.replace(args.output/f'{cls}.npz')
        atomic_json(args.output/f'{cls}.json', dict(rows=rows, gates=gates, coverage=coverage,
                    initial_vectors=initial, final_vectors=final, inference_s=test_s, bank_s=build_s,
                    feature_cache_bytes=cache_bytes, peak_cuda_allocated_bytes=peak,
                    peak_cuda_reserved_bytes=reserved, timings=timings, scale_bank_s=scale_bank_s, **audit))
        print(f'{cls}: support {build_s:.2f}s; test {test_s:.2f}s; peak CUDA bytes {peak}', flush=True)
        del rows, maps


def common_shape(shape):
    retained = []
    for res in RESOLUTIONS:
        resized = resized_shape(*shape, res)
        retained.append(tuple((edge//14*14*original)//edge for edge, original in zip(resized, shape)))
    return tuple(map(min, zip(*retained)))


def evaluate_pixels(data, cls, rows, predictions, use_448=False, full_frame=False):
    shapes, valid = [], []
    for row in rows:
        with Image.open(data/cls/'test'/row['sample']) as image:
            shape = (image.height, image.width)
        shapes.append(shape)
        valid.append(shape if full_frame else common_shape(shape))
    total = sum(height*width for height, width in valid)
    print(f'{cls}: restoring {len(rows)} heatmaps ({"all 448" if use_448 else "selected scales"})',
          flush=True)
    # File-backed arrays let the OS reclaim pages while argsort holds its index.
    with TemporaryFile() as scratch:
        scores = np.memmap(scratch, mode='w+', dtype=np.float64, shape=(total,))
        weights = np.memmap(scratch, mode='r+', dtype=np.float64,
                            offset=scores.nbytes, shape=(total,))
        return rank_pixel_maps(data, cls, rows, predictions, use_448, shapes, valid, scores, weights, full_frame)


def pixel_score_blocks(scores, weights):
    """Partition by score without splitting ties across blocks."""
    block_size = 8_000_000
    if len(scores) <= block_size:
        yield scores, weights
        return
    sample = scores[::max(1, len(scores)//200_000)]
    edges = np.unique(np.quantile(sample, np.linspace(0, 1, 1 + math.ceil(len(scores)/block_size))))
    edges = edges[(edges > sample.min()) & (edges < sample.max())]
    with ExitStack() as stack:
        buckets = [stack.enter_context(TemporaryFile()) for _ in range(len(edges) + 1)]
        for start in range(0, len(scores), 1_000_000):
            stop = start + 1_000_000
            values = scores[start:stop]
            block_weights = weights[start:stop]
            groups = np.searchsorted(edges, values, side='right')
            order = np.argsort(groups, kind='stable')
            stops = np.cumsum(np.bincount(groups, minlength=len(buckets)))
            first = 0
            for bucket, last in zip(buckets, stops):
                if last > first:
                    selection = order[first:last]
                    records = np.column_stack((values[selection], block_weights[selection]))
                    records.tofile(bucket)
                first = last
        for bucket in reversed(buckets):
            count = bucket.tell() // 16
            if count:
                records = np.memmap(bucket, mode='r', dtype=np.float64, shape=(count, 2))
                yield records[:, 0], records[:, 1]
                del records
            bucket.close()


def rank_pixel_maps(data, cls, rows, predictions, use_448, shapes, valid, scores, weights, full_frame=False):
    offset = regions = excluded_gt = 0
    restore_s = 0.
    for index, (row, shape, (height, width)) in enumerate(zip(rows, shapes, valid)):
        scales = (448,) if use_448 else row['pixel_scales']
        patches = [(res, predictions[f'{index}_{res}']) for res in scales]
        start = perf_counter()
        merged = sum(dists2map(patch, shape) if full_frame else restore(patch, shape, res, 'crop_aligned')
                     for res, patch in patches)/len(patches)
        restore_s += perf_counter()-start
        stop = offset + height*width
        scores[offset:stop] = merged[:height, :width].ravel()
        if row['label']:
            path = data/cls/'ground_truth'/Path(row['sample']).with_suffix('.png')
            with Image.open(path) as mask:
                gt = np.asarray(mask) > 0
            if gt.shape != shape or not gt.any():
                raise ValueError(f'Invalid GT: {path}')
            roi = gt[:height, :width]
            excluded_gt += int(gt.sum()-roi.sum())
            components, count = label(roi, structure=np.ones((3, 3), dtype=bool))
            sizes = np.bincount(components.ravel())
            lookup = np.zeros(len(sizes))
            lookup[1:] = 1/sizes[1:]
            weights[offset:stop] = lookup[components.ravel()]
            regions += count
        offset = stop
    scores.flush()
    weights.flush()
    total = len(scores)
    print(f'{cls}: sorting {total:,} pixels (file-backed scores and weights)', flush=True)
    start = perf_counter()
    pro, auc, _, ap = _ranked_pixel_metrics(
        scores, weights, regions, include_ap=True, score_blocks=pixel_score_blocks(scores, weights))
    print(f'{cls}: pixel ranking complete ({perf_counter()-start:.1f} s)', flush=True)
    return dict(P_AUROC=auc, P_AP=ap, AUPRO_0_3=pro, map_restore_s=restore_s,
                evaluated_pixels=total, excluded_gt_pixels=excluded_gt)


def fraction(numerator, denominator):
    return numerator/denominator if denominator else None


def pixel_metrics_fingerprint(output, config, cls, rows, data, use_448):
    """Identify all inputs that affect a cached pixel-metric result."""
    scales = [[448] if use_448 else row['pixel_scales'] for row in rows]
    signature = {
        'schema': 1,
        'config': config,
        'class': cls,
        'rows': [{'sample': row['sample'], 'label': int(row['label']), 'scales': scale}
                 for row, scale in zip(rows, scales)],
        'prediction': _stat_signature(output/f'{cls}.npz'),
        'test_images': [],
        'ground_truth': [],
        'evaluator_sources': {},
    }
    for row in rows:
        image_path = data/cls/'test'/row['sample']
        with Image.open(image_path) as image:
            shape = [image.height, image.width]
        signature['test_images'].append((row['sample'], shape,
                                         _stat_signature(image_path, content=False)))
    for row in rows:
        if row['label']:
            path = data/cls/'ground_truth'/Path(row['sample']).with_suffix('.png')
            signature['ground_truth'].append((row['sample'], _stat_signature(path)))
    for path in (Path(__file__).resolve(), ROOT/'tools/evaluate_resolution_fusion.py',
                 ROOT/'src/post_eval.py'):
        signature['evaluator_sources'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    canonical = json.dumps(signature, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest()


def _stat_signature(path, content=True):
    stat = path.stat()
    signature = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    if content:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        signature['sha256'] = digest.hexdigest()
    return signature


def evaluate(output, image_only, pixel_variant='both'):
    config = json.loads((output/'run.json').read_text())
    data = Path(config['data_root'])
    if 'test_images' not in config:
        raise ValueError('Run has no test-image manifest. Evaluate it with its original code or predict into a fresh output.')
    for cls in config['objects']:
        test_dir = data/cls/'test'
        files = image_paths(test_dir, config['limit'])
        if image_content_manifest(test_dir, files) != config['test_images'][cls]:
            raise ValueError(f'{cls}: test images differ from the prediction run. Choose a fresh output.')
        rows = json.loads((output/f'{cls}.json').read_text())['rows']
        if [row['sample'] for row in rows] != [path.relative_to(test_dir).as_posix() for path in files]:
            raise ValueError(f'{cls}: saved prediction rows differ from the test-image manifest.')
    if config['mode'] == 'threshold_iter' and not image_only:
        for variant in ('448', 'routed') if pixel_variant == 'both' else (pixel_variant,):
            evaluate_variant(output, config, False, variant)
    else:
        if pixel_variant != 'both' and config['mode'] != 'threshold_iter':
            raise ValueError('--pixel-variant applies only to threshold_iter predictions.')
        evaluate_variant(output, config, image_only, None)


def evaluate_variant(output, config, image_only, variant):
    data = Path(config['data_root'])
    metrics, all_rows = [], []
    for cls in config['objects']:
        result = json.loads((output/f'{cls}.json').read_text())
        rows = result['rows']
        for row in rows:
            row.update(object=cls, label=int(Path(row['sample']).parts[0] != 'good'))
        truth = np.array([row['label'] for row in rows], dtype=bool)
        scores = [row['score_final'] for row in rows]
        both_labels = bool(truth.any() and not truth.all())
        routed = np.array([row['route'] == 'refined_896' for row in rows])
        admitted = np.array([row['route'] == 'admitted' for row in rows])
        positive, refined, added = map(int, (truth.sum(), routed.sum(), admitted.sum()))
        tp = int((routed & truth).sum())
        bank_s, inference_s = result['bank_s'], result['inference_s']
        timings = dict(result['timings'])
        if variant == '448':
            bank_s -= result['scale_bank_s']['896']
            inference_s = result['pre_refine_s']
            timings['other_scales_s'] = 0.
        metric = dict(mode=config['mode'], object=cls, images=len(rows),
                      I_AUROC=roc_auc_score(truth, scores) if both_labels else None,
                      I_AP=average_precision_score(truth, scores) if both_labels else None,
                      refined=refined, admitted=added, anomalies=positive,
                      verified224=sum(row['score_224'] is not None for row in rows)
                      if config['mode'] in ('adaptive', 'threshold_iter') else 0,
                      rescored448=sum(bool(row.get('rescore_count')) or row['route'].endswith('rescored')
                                     or row['route'] == 'rescored_448'
                                     for row in rows),
                      initial_448_vectors=result['initial_vectors']['448'],
                      final_448_vectors=result['final_vectors']['448'],
                      feature_cache_bytes=result['feature_cache_bytes'],
                      peak_cuda_allocated_bytes=result['peak_cuda_allocated_bytes'],
                      peak_cuda_reserved_bytes=result.get('peak_cuda_reserved_bytes'),
                      top_budget_recall=fraction(tp, positive) if refined else None,
                      top_budget_precision=fraction(tp, refined), top_budget_F1=fraction(2*tp, refined+positive)
                      if refined else None, admission_contamination=fraction(int((admitted & truth).sum()), added),
                      bank_s=bank_s, inference_s=inference_s,
                      inference_ms_per_image=1000*inference_s/len(rows),
                      **timings)
        if config['mode'] == 'threshold_iter':
            alarm = np.array([row['alarm'] for row in rows], dtype=bool)
            true_positive = int((alarm & truth).sum())
            false_positive = int((alarm & ~truth).sum())
            metric.update(shot=config['shot'], seed=config['seed'], pixel_variant=variant,
                          alarm_threshold_448=result['alarm_threshold_448'],
                          calibrated_224=result['calibrated_224'],
                          rounds_with_growth=sum(entry['added'] > 0 for entry in result['rounds']),
                          alarms=int(alarm.sum()), alarm_rate=float(alarm.mean()),
                          calls896=0 if variant == '448' else refined,
                          call_rate896=0. if variant == '448' else refined/len(rows),
                          TP=true_positive, FP=false_positive, FN=positive-true_positive,
                          TN=len(rows)-positive-false_positive,
                          I_F1_fixed=fraction(2*true_positive, int(alarm.sum())+positive),
                          I_FPR_fixed=fraction(false_positive, len(rows)-positive),
                          I_recall_fixed=fraction(true_positive, positive))
        if not image_only:
            if not both_labels:
                raise ValueError(f'{cls}: pixel evaluation needs both classes; remove --limit or use --image-only.')
            checkpoint = output/'pixel_metrics'/f'{variant or "default"}_{cls}.json'
            fingerprint = pixel_metrics_fingerprint(output, config, cls, rows, data, variant == '448')
            pixel = None
            if variant and checkpoint.is_file():
                cached = json.loads(checkpoint.read_text())
                if cached.get('_fingerprint') == fingerprint:
                    pixel = cached
                    print(f'{cls}: reuse pixel metrics ({variant})', flush=True)
                else:
                    print(f'{cls}: cached pixel metrics are stale ({variant}); recomputing', flush=True)
            if pixel is None:
                counterpart = output/'pixel_metrics'/f'{"routed" if variant == "448" else "448"}_{cls}.json'
                if variant and not refined and counterpart.is_file():
                    cached = json.loads(counterpart.read_text())
                    if cached.get('_fingerprint') == fingerprint:
                        pixel = cached
                        print(f'{cls}: reuse equivalent pixel metrics ({variant})', flush=True)
            if pixel is None:
                with np.load(output/f'{cls}.npz', allow_pickle=False) as predictions:
                    pixel = evaluate_pixels(data, cls, rows, predictions, use_448=variant == '448',
                                            full_frame=config.get('full_frame', False))
            if variant:
                pixel['_fingerprint'] = fingerprint
                atomic_json(checkpoint, pixel)
            metric.update({key:value for key,value in pixel.items() if key != '_fingerprint'})
            metric['inference_with_maps_s'] = metric['inference_s'] + metric['map_restore_s']
            metric['inference_with_maps_ms_per_image'] = 1000*metric['inference_with_maps_s']/len(rows)
            metric['bank_and_inference_with_maps_s'] = metric['bank_s'] + metric['inference_with_maps_s']
        metrics.append(metric)
        all_rows.extend(rows)
    suffix = '_image_only' if image_only else f'_{variant}' if variant else ''
    table(output/f'metrics_per_class{suffix}.csv', metrics)
    table(output/'image_routes.csv', all_rows)
    macro = dict(mode=config['mode'], classes=len(metrics), images=sum(row['images'] for row in metrics))
    if config['mode'] == 'threshold_iter':
        macro.update(shot=config['shot'], seed=config['seed'], pixel_variant=variant,
                     alarm_rate=sum(row['alarms'] for row in metrics)/macro['images'],
                     call_rate896=sum(row['calls896'] for row in metrics)/macro['images'],
                     admitted=sum(row['admitted'] for row in metrics))
    for key in ('I_AUROC', 'I_AP', 'I_F1_fixed', 'I_FPR_fixed', 'I_recall_fixed',
                'P_AUROC', 'P_AP', 'AUPRO_0_3'):
        if key not in metrics[0]:
            continue
        values = [row[key] for row in metrics if row.get(key) is not None]
        macro[key] = float(np.mean(values)) if len(values) == len(metrics) else None
    for key in ('bank_s', 'inference_s', 'inference_with_maps_s', 'bank_and_inference_with_maps_s'):
        if key in metrics[0]:
            macro[key] = sum(row[key] for row in metrics)
    for key in ('inference_s', 'inference_with_maps_s', 'bank_and_inference_with_maps_s'):
        if key in macro:
            macro[key.removesuffix('_s') + '_ms_per_image'] = 1000*macro[key]/macro['images']
    table(output/f'summary{suffix}.csv', [macro])
    print(f'Summary: {macro}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('predict', 'evaluate', 'all'), default='all')
    parser.add_argument('--mode', choices=MODES, default='adaptive')
    parser.add_argument('--data-root', type=Path, default=ROOT.parent/'data/visa_pytorch/1cls')
    parser.add_argument('--objects', nargs='+', choices=CLASSES, default=list(CLASSES))
    parser.add_argument('--reference-manifest', type=Path)
    parser.add_argument('--shot', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--limit', type=int, help='Label-blind deterministic test subset, for smoke only.')
    parser.add_argument('--image-only', action='store_true')
    parser.add_argument('--full-frame', action='store_true', help='Use the official full-image map restoration for pixel evaluation.')
    parser.add_argument('--pixel-variant', choices=('both', '448', 'routed'), default='both')
    parser.add_argument('--resume', action='store_true', help='Resume threshold_iter class predictions in the same output.')
    parser.add_argument('--high-fraction', type=float, default=.05)
    parser.add_argument('--low-fraction', type=float, default=.30)
    parser.add_argument('--max-added-images', type=int,
                        help='Per-class cap per round (default: 2 for threshold_iter, otherwise 8).')
    parser.add_argument('--patches-per-image', type=int, default=256)
    parser.add_argument('--rounds', type=int, default=3, help='Maximum update rounds for threshold_iter.')
    args = parser.parse_args()
    if args.max_added_images is None:
        args.max_added_images = 2 if args.mode == 'threshold_iter' else 8
    if not (0 <= args.high_fraction <= 1 and 0 <= args.low_fraction <= 1):
        parser.error('fractions must be in [0, 1]')
    if args.mode == 'adaptive' and args.high_fraction + args.low_fraction > 1:
        parser.error('adaptive high and low fractions must sum to at most 1')
    if min(args.shot, args.threads, args.patches_per_image) < 1 or min(args.seed, args.warmup, args.max_added_images) < 0:
        parser.error('shot, threads and patches-per-image must be positive; seed, warmup and capacity non-negative')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.rounds < 1:
        parser.error('--rounds must be positive')
    if args.resume and args.mode != 'threshold_iter' and args.stage != 'evaluate':
        parser.error('--resume is supported for threshold_iter predictions only')
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    with threadpool_limits(limits=args.threads):
        if args.stage in ('predict', 'all'):
            predict(args)
        if args.stage in ('evaluate', 'all'):
            evaluate(args.output, args.image_only, args.pixel_variant)


if __name__ == '__main__':
    main()
